"""
The votes of Saunders et al. (2018), arXiv 1808.08173, Sect. III.F, against plain loops over
samples and neurons, written from the text of the paper and, where they differ, from what
the program of its authors does.
"""

import numpy as np
import pytest
import torch

from bindsnet.evaluation import all_activity, most_spiked, top_percent

LABELS = 4


def activity(seed, samples=60, time=7, neurons=30):
    # Few spikes and many: silent samples, ties and neurons without a label all occur.
    torch.manual_seed(seed)
    rate = torch.rand(samples, 1, 1) ** 3
    spikes = torch.rand(samples, time, neurons) < rate * torch.rand(neurons)
    spikes[0] = False
    assignments = torch.randint(-1, LABELS, (neurons,))
    return spikes, assignments


def winner(score):
    return -1 if max(score) == 0 else int(np.argmax(score))


def slow_most_spiked(counts, assignments, groups):
    size = len(assignments) // groups
    result = []
    for count in counts:
        score = [0] * LABELS
        for g in range(groups):
            best = g * size
            for n in range(g * size, (g + 1) * size):
                if count[n] > count[best]:
                    best = n
            if assignments[best] >= 0:
                score[assignments[best]] += count[best]
        result.append(winner(score))
    return result


def slow_top_percent(counts, assignments, percent, count_neurons):
    result = []
    for count in counts:
        cut = np.percentile(count, 100 - percent)
        score = [0.0] * LABELS
        for n, label in enumerate(assignments):
            if label >= 0 and count[n] > cut:
                score[label] += 1 if count_neurons else count[n]
        if not count_neurons:
            for label in range(LABELS):
                score[label] /= max(1, list(assignments).count(label))
        result.append(winner(score))
    return result


@pytest.mark.parametrize("groups", [1, 5, 30])
@pytest.mark.parametrize("seed", range(5))
def test_most_spiked_is_the_plain_loop(seed, groups):
    """Fails if the winners cast one vote each instead of their spikes."""
    spikes, assignments = activity(seed)
    expected = slow_most_spiked(spikes.sum(1).tolist(), assignments.tolist(), groups)
    found = most_spiked(spikes, assignments, LABELS, n_groups=groups)
    assert found.tolist() == expected
    assert found[0] == -1 and len(set(expected)) > 2


@pytest.mark.parametrize("count_neurons", [False, True])
@pytest.mark.parametrize("percent", [3, 10, 50, 99.5])
@pytest.mark.parametrize("seed", range(5))
def test_top_percent_is_the_plain_loop(seed, percent, count_neurons):
    """Fails if neurons exactly at the cut vote too (``>=``)."""
    spikes, assignments = activity(seed)
    expected = slow_top_percent(
        spikes.sum(1).tolist(), assignments.tolist(), percent, count_neurons
    )
    found = top_percent(spikes, assignments, LABELS, percent, count_neurons)
    assert found.tolist() == expected
    assert found[0] == -1 and len(set(expected)) > 2


def test_the_votes_differ_where_the_paper_says_so():
    """
    One sample, worked out by hand; fails if ``n_groups`` or ``count_neurons`` is ignored.
    """
    counts = torch.tensor([[9, 0, 0, 0, 0, 6, 0, 5, 4, 0]])
    assignments = torch.tensor([0, 0, 0, 0, 0, 1, 2, 1, 2, 2])
    spikes = counts.unsqueeze(1)

    # The neuron with 9 spikes has label 0; in groups of two the winners give label 0
    # nine spikes and label 1 eleven.
    assert most_spiked(spikes, assignments, 3).item() == 0
    assert most_spiked(spikes, assignments, 3, n_groups=5).item() == 1
    # The four most active: averages 9/5, 11/2 and 4/3, neurons 1, 2 and 1.
    assert top_percent(spikes, assignments, 3, percent=40).item() == 1
    # The two most active: averages 9/5 and 6/2, one neuron each, the first label wins.
    assert top_percent(spikes, assignments, 3, percent=20).item() == 1
    assert top_percent(spikes, assignments, 3, 20, count_neurons=True).item() == 0


def test_top_percent_is_all_activity_when_few_neurons_fire():
    """Fails if silent neurons get a vote. Fewer than 10% fire, so nobody is cut off."""
    torch.manual_seed(0)
    spikes = torch.zeros(20, 5, 100, dtype=torch.bool)
    for sample in spikes:
        sample[:, torch.randperm(100)[:8]] = torch.rand(5, 8) < 0.5
    assignments = torch.randint(0, LABELS, (100,))
    assert torch.equal(
        top_percent(spikes, assignments, LABELS, percent=10),
        all_activity(spikes, assignments, LABELS),
    )


def test_wrong_arguments_stop():
    """Fails if uneven groups, or a percentage not between 0 and 100, go on silently."""
    spikes, assignments = activity(0)
    with pytest.raises(ValueError, match="equal groups"):
        most_spiked(spikes, assignments, LABELS, n_groups=7)
    for percent in (0, -1, 100):
        with pytest.raises(ValueError, match="percent"):
            top_percent(spikes, assignments, LABELS, percent)


def test_nobody_votes_when_too_many_are_equal():
    """Fails if the neurons at the cut vote. numpy's percentile gives the same."""
    spikes = torch.zeros(1, 1, 100)
    spikes[0, 0, :15] = 1
    assignments = torch.zeros(100, dtype=torch.long)
    assert np.percentile(spikes.numpy(), 90) == 1
    assert top_percent(spikes, assignments, LABELS, percent=10).item() == -1
    assert top_percent(spikes, assignments, LABELS, percent=20).item() == 0


def test_the_cut_where_rounding_matters():
    """Fails without the small number added before rounding: 1,001 neurons, 99.9%."""
    # One silent neuron, and at the cut the only one that has a label.
    spikes = torch.zeros(1, 1, 1001)
    spikes[0, 0, 1:] = 1
    spikes[0, 0, 1] = 0.5
    only_low = torch.where(torch.arange(1001) == 1, 0, -1)
    assert top_percent(spikes, only_low, LABELS, percent=99.9).item() == -1


@pytest.mark.parametrize("vote", [most_spiked, lambda *a: top_percent(*a, percent=10)])
def test_sparse_and_empty(vote):
    """Fails without the way from sparse to dense, or if no samples are an error."""
    spikes, assignments = activity(0)
    dense = vote(spikes, assignments, LABELS)
    sparse = spikes.float().to_sparse()
    assert torch.equal(vote(sparse, assignments, LABELS), dense)
    assert vote(spikes[:0], assignments, LABELS).shape == (0,)
