from itertools import product
from typing import Dict, Iterator, Optional, Tuple

import torch
from sklearn.linear_model import LogisticRegression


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

    :param spikes: Summed (over time) spikes of shape ``(n_examples, time, n_neurons)``.
    :param labels: Vector of shape ``(n_samples,)`` with data labels corresponding to
        spiking activity.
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

    :param spikes: Summed (over time) spikes of shape ``(n_examples, time, n_neurons)``.
    :param logreg: Logistic regression model from previous fits.
    :return: Predictions per example.
    """
    # Make class label predictions.
    if not hasattr(logreg, "coef_") or logreg.coef_ is None:
        return -1 * torch.ones(spikes.size(0)).long()

    predictions = logreg.predict(spikes)
    return torch.Tensor(predictions).long()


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
