from itertools import product
from typing import Dict, Iterator, Optional, Tuple

import torch
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted


def assign_labels(
    spikes: torch.Tensor,
    labels: torch.Tensor,
    n_labels: int,
    rates: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # language=rst
    """
    Assign labels to the neurons based on highest average spiking activity.

    :param spikes: Binary tensor of shape ``(n_samples, time, n_neurons)`` of a single
        layer's spiking activity.
    :param labels: Vector of shape ``(n_samples,)`` with data labels corresponding to
        spiking activity.
    :param n_labels: The number of target labels in the data.
    :param rates: If passed, these represent spike rates from a previous
        ``assign_labels()`` call.
    :param alpha: Rate of decay of label assignments.
    :return: Tuple of class assignments, per-class spike proportions, and per-class
        firing rates. Neurons that never fired are assigned ``-1`` (unassigned) so
        they do not bias predictions toward class ``0``.
    """

    n_neurons = spikes.size(2)

    if rates is None:
        rates = torch.zeros((n_neurons, n_labels), device=spikes.device)

    # Sum over time dimension (spike ordering doesn't matter).
    spikes = spikes.sum(1)

    for i in range(n_labels):
        # Create mask.
        mask = labels == i
        # Count the number of samples with this label.
        n_labeled = mask.sum().float()

        if n_labeled > 0:
            # Get indices of samples with this label.
            label_sum = spikes[mask].sum(0)
            # Update rates.
            rates[:, i] = alpha * rates[:, i] + (label_sum / n_labeled)

    # Compute proportions of spike activity per class.
    total_activity = rates.sum(1, keepdim=True)
    proportions = torch.where(
        total_activity > 0, rates / total_activity, torch.zeros_like(rates)
    )

    # Noise for random tie breaking.
    eps = 1e-6  # Small enough not to distort real decisions
    noise = eps * torch.randn_like(proportions)

    # Neuron assignments are the labels they fire most for.
    assignments = torch.argmax(proportions + noise, dim=1)

    # Neurons that never fired have no class preference; mark them with -1 so
    # they are masked out of downstream voting (issue #736: silent neurons must
    # not default to a vote for class 0). Downstream schemes only match
    # ``assignments == i`` for i >= 0, so -1 neurons are excluded.
    assignments[rates.sum(1) == 0] = -1

    return assignments, proportions, rates


def logreg_fit(
    spikes: torch.Tensor, labels: torch.Tensor, logreg: LogisticRegression
) -> LogisticRegression:
    # language=rst
    """
    (Re)fit logistic regression model to spike data summed over time.

    :param spikes: Summed (over time) spikes of shape ``(n_examples, n_neurons)``,
        on the CPU.
    :param labels: Vector of shape ``(n_samples,)`` with whole numbers as labels,
        corresponding to spiking activity.
    :param logreg: Logistic regression model from previous fits.
    :return: (Re)fitted logistic regression model.
    """
    # (Re)fit logistic regression model.
    logreg.fit(spikes, labels)
    return logreg


def logreg_predict(spikes: torch.Tensor, logreg: LogisticRegression) -> torch.Tensor:
    # language=rst
    """
    Predicts classes according to spike data summed over time.

    :param spikes: Summed (over time) spikes of shape ``(n_examples, n_neurons)``,
        on the CPU.
    :param logreg: Logistic regression model from previous fits, or another classifier of
        scikit-learn, such as a pipeline that scales the spike counts first.
    :return: Predictions per example; ``-1`` for all if the model was not fitted yet.
    """
    try:
        check_is_fitted(logreg)
    except NotFittedError:
        return torch.full((len(spikes),), -1)
    if getattr(logreg, "coef_", 0) is None:
        return torch.full((len(spikes),), -1)

    # Make class label predictions.
    return torch.as_tensor(logreg.predict(spikes)).long()


def all_activity(
    spikes: torch.Tensor, assignments: torch.Tensor, n_labels: int
) -> torch.Tensor:
    # language=rst
    """
    Classify data with the label with highest average spiking activity over all neurons.

    :param spikes: Binary tensor of shape ``(n_samples, time, n_neurons)`` of a layer's
        spiking activity.
    :param assignments: A vector of shape ``(n_neurons,)`` of neuron label assignments.
    :param n_labels: The number of target labels in the data.
    :return: Predictions tensor of shape ``(n_samples,)`` resulting from the "all
        activity" classification scheme. Samples that elicit no activity from any
        assigned neuron are predicted as ``-1`` (abstain) rather than defaulting to
        class ``0``.
    """
    n_samples = spikes.size(0)

    # Sum over time dimension (spike ordering doesn't matter).
    spikes = spikes.sum(1)
    if spikes.is_sparse:
        spikes = spikes.to_dense()

    rates = torch.zeros((n_samples, n_labels), device=spikes.device)
    for i in range(n_labels):
        # Count the number of neurons with this label assignment.
        n_assigns = torch.sum(assignments == i).float()

        if n_assigns > 0:
            # Get indices of samples with this label.
            indices = torch.nonzero(assignments == i).view(-1)

            # Compute layer-wise firing rate for this label.
            rates[:, i] = torch.sum(spikes[:, indices], 1) / n_assigns

    # Predictions are arg-max of layer-wise firing rates.
    predictions = torch.sort(rates, dim=1, descending=True)[1][:, 0]

    # Abstain (-1) on samples with no activity, avoiding a biased vote for class 0.
    predictions[rates.sum(1) == 0] = -1

    return predictions


def proportion_weighting(
    spikes: torch.Tensor,
    assignments: torch.Tensor,
    proportions: torch.Tensor,
    n_labels: int,
) -> torch.Tensor:
    # language=rst
    """
    Classify data with the label with highest average spiking activity over all neurons,
    weighted by class-wise proportion.

    :param spikes: Binary tensor of shape ``(n_samples, time, n_neurons)`` of a single
        layer's spiking activity.
    :param assignments: A vector of shape ``(n_neurons,)`` of neuron label assignments.
    :param proportions: A matrix of shape ``(n_neurons, n_labels)`` giving the per-class
        proportions of neuron spiking activity.
    :param n_labels: The number of target labels in the data.
    :return: Predictions tensor of shape ``(n_samples,)`` resulting from the "proportion
        weighting" classification scheme. Samples that elicit no weighted activity from
        any assigned neuron are predicted as ``-1`` (abstain) rather than defaulting to
        class ``0``.
    """
    n_samples = spikes.size(0)

    # Sum over time dimension (spike ordering doesn't matter).
    spikes = spikes.sum(1)
    if spikes.is_sparse:
        spikes = spikes.to_dense()

    rates = torch.zeros((n_samples, n_labels), device=spikes.device)
    for i in range(n_labels):
        # Count the number of neurons with this label assignment.
        n_assigns = torch.sum(assignments == i).float()

        if n_assigns > 0:
            # Get indices of samples with this label.
            indices = torch.nonzero(assignments == i).view(-1)

            # Compute layer-wise firing rate for this label.
            rates[:, i] += (
                torch.sum((proportions[:, i] * spikes)[:, indices], 1) / n_assigns
            )

    # Predictions are arg-max of layer-wise firing rates.
    predictions = torch.sort(rates, dim=1, descending=True)[1][:, 0]

    # Abstain (-1) on samples with no activity, avoiding a biased vote for class 0.
    predictions[rates.sum(1) == 0] = -1

    return predictions


def _label_with_most(votes: torch.Tensor) -> torch.Tensor:
    # language=rst
    """
    The label with the most votes, the lowest one of several that are equal.

    :param votes: Votes of shape ``(n_samples, n_labels)``, none negative.
    :return: Labels of shape ``(n_samples,)``, ``-1`` where nobody voted.
    """
    predictions = votes.argmax(1)
    predictions[votes.sum(1) == 0] = -1
    return predictions


def _spike_counts(
    spikes: torch.Tensor, assignments: torch.Tensor, n_labels: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    # language=rst
    """
    Spikes of each neuron, and which neuron has which label.

    :param spikes: Spikes of shape ``(n_samples, time, n_neurons)``.
    :param assignments: Labels of the neurons, of shape ``(n_neurons,)``.
    :param n_labels: The number of target labels in the data.
    :return: Counts of shape ``(n_samples, n_neurons)``, and a matrix of shape
        ``(n_neurons, n_labels)`` with 1 at the label of a neuron. The row of a neuron
        without a label is 0.
    """
    counts = spikes.sum(1)
    if counts.is_sparse:
        counts = counts.to_dense()

    labels = torch.arange(n_labels, device=counts.device)
    has_label = assignments.to(counts.device).view(-1, 1) == labels
    return counts.float(), has_label.float()


def most_spiked(
    spikes: torch.Tensor,
    assignments: torch.Tensor,
    n_labels: int,
    n_groups: int = 1,
) -> torch.Tensor:
    # language=rst
    """
    Classify data with the label of the neuron that fired most: the vote "most-spiked" of
    `(Saunders et al. 2018) <https://arxiv.org/abs/1808.08173>`_, Sect. III.F.

    The program of the authors does something else than their text says: the neuron that
    fired most is found in each filter of the convolution, and these winners vote with
    their spikes. ``n_groups=<number of filters>`` does that. The spikes of a
    convolutional layer of shape ``(n_filters, height, width)``, flattened to
    ``(n_samples, time, -1)``, are in the right order.

    :param spikes: Spikes of shape ``(n_samples, time, n_neurons)``.
    :param assignments: A vector of shape ``(n_neurons,)`` of neuron label assignments.
    :param n_labels: The number of target labels in the data.
    :param n_groups: The layer is cut into this many groups of neighbouring neurons, and
        each has a winner, the first one of several that are equal. 1: one winner in the
        whole layer, as in the text of the paper.
    :return: Predictions tensor of shape ``(n_samples,)``. ``-1`` where no winner fired
        and has a label.
    """
    counts, has_label = _spike_counts(spikes, assignments, n_labels)
    n_samples, n_neurons = counts.shape
    if n_groups < 1 or n_neurons % n_groups:
        raise ValueError(f"{n_neurons} neurons do not form {n_groups} equal groups")

    grouped = counts.view(n_samples, n_groups, n_neurons // n_groups)
    winners = grouped.argmax(2, keepdim=True)
    votes = torch.zeros_like(grouped).scatter_(2, winners, grouped.gather(2, winners))
    return _label_with_most(votes.view(n_samples, n_neurons) @ has_label)


def top_percent(
    spikes: torch.Tensor,
    assignments: torch.Tensor,
    n_labels: int,
    percent: float,
    count_neurons: bool = False,
) -> torch.Tensor:
    # language=rst
    """
    Classify data as ``all_activity`` does, but only the most active neurons vote: the
    vote "top percent" of `(Saunders et al. 2018) <https://arxiv.org/abs/1808.08173>`_,
    Sect. III.F.

    A neuron votes if it has more spikes than the percentile ``100 - percent`` of the
    layer. Neurons exactly at that value do not vote. So if more than ``percent`` of the
    neurons share the highest count, nobody votes and the answer is ``-1``; this happens
    when neurons fire only once or twice. If fewer than ``percent`` of the neurons fire at
    all, each of them votes, and the result is that of ``all_activity``, except where two
    labels are equal.

    The program of the authors does something else than their text says: each of these
    neurons has one vote, however often it fired, and the label with the most neurons
    wins. ``count_neurons=True`` does that.

    :param spikes: Spikes of shape ``(n_samples, time, n_neurons)``.
    :param assignments: A vector of shape ``(n_neurons,)`` of neuron label assignments.
    :param n_labels: The number of target labels in the data.
    :param percent: How many percent of the neurons may vote, between 0 and 100. 10 in the
        paper.
    :param count_neurons: ``False``: the label with the highest average number of spikes
        wins, as in the text of the paper. The average is over all neurons with that
        label, voting or not, as in ``all_activity``; the paper does not say which it
        means. ``True``: the label with the most voting neurons wins.
    :return: Predictions tensor of shape ``(n_samples,)``. ``-1`` where no neuron with a
        label votes.
    """
    if not 0 < percent < 100:
        raise ValueError(f"percent must be between 0 and 100, not {percent}")
    counts, has_label = _spike_counts(spikes, assignments, n_labels)

    # A percentile lies between two neighbours in the order of the counts. Being above it
    # is the same as being above the lower neighbour. (torch.quantile stops at 16 million
    # numbers, fewer than 10,000 samples of 2,450 neurons.)
    below = int((counts.size(1) - 1) * (100 - percent) / 100 + 1e-9)
    cut = counts.kthvalue(below + 1, dim=1, keepdim=True).values
    voters = counts > cut

    if count_neurons:
        return _label_with_most(voters.float() @ has_label)
    votes = (counts * voters) @ has_label
    return _label_with_most(votes / has_label.sum(0).clamp(min=1))


def _ngrams(activity: torch.Tensor, n: int) -> Iterator[Tuple[int, ...]]:
    # language=rst
    """
    Lists the n-grams of one example: every way to take one spiking neuron from each of
    ``n`` successive time steps with spikes. Neurons that fire in the same step have no
    order, so they are never in one n-gram. Silent steps are skipped.

    :param activity: Spikes of shape ``(time, n_neurons)``.
    :param n: The size of the n-grams.
    :return: The n-grams as tuples of neuron indices, one for each time it occurs.
    """
    steps = [torch.nonzero(step.reshape(-1)).view(-1).tolist() for step in activity]
    steps = [step for step in steps if step]
    for successive in zip(*(steps[k:] for k in range(n))):
        yield from product(*successive)


def ngram(
    spikes: torch.Tensor,
    ngram_scores: Dict[Tuple[int, ...], torch.Tensor],
    n_labels: int,
    n: int,
) -> torch.Tensor:
    # language=rst
    """
    Predicts between ``n_labels`` using ``ngram_scores``. It reads the same n-grams that
    ``update_ngram_scores`` stores.

    :param spikes: Spikes of shape ``(n_examples, time, n_neurons)``.
    :param ngram_scores: Scores recorded by ``update_ngram_scores``.
    :param n_labels: The number of target labels in the data.
    :param n: The max size of n-gram to use.
    :return: Predictions per example.
    """
    predictions = []
    for activity in spikes:
        score = torch.zeros(n_labels, device=spikes.device)

        for sequence in _ngrams(activity, n):
            if sequence in ngram_scores:
                score += ngram_scores[sequence]

        predictions.append(torch.argmax(score))

    return torch.tensor(predictions, device=spikes.device).long()


def update_ngram_scores(
    spikes: torch.Tensor,
    labels: torch.Tensor,
    n_labels: int,
    n: int,
    ngram_scores: Dict[Tuple[int, ...], torch.Tensor],
) -> Dict[Tuple[int, ...], torch.Tensor]:
    # language=rst
    """
    Updates ngram scores by adding the count of each spike sequence of length n from the
    past ``n_examples``. A sequence has one spiking neuron from each of ``n`` successive
    time steps with spikes.

    :param spikes: Spikes of shape ``(n_examples, time, n_neurons)``.
    :param labels: The ground truth labels of shape ``(n_examples)``.
    :param n_labels: The number of target labels in the data.
    :param n: The max size of n-gram to use.
    :param ngram_scores: Previously recorded scores to update.
    :return: Dictionary mapping n-grams to vectors of per-class spike counts.
    """
    for i, activity in enumerate(spikes):
        for sequence in _ngrams(activity, n):
            if sequence not in ngram_scores:
                ngram_scores[sequence] = torch.zeros(n_labels, device=spikes.device)

            ngram_scores[sequence][int(labels[i])] += 1

    return ngram_scores
