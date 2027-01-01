"""
``ngram`` must read exactly the n-grams that ``update_ngram_scores`` stores: one spiking
neuron from each of ``n`` successive time steps with spikes, the last n-gram included.
"""

from collections import Counter
from itertools import product

import pytest
import torch

from bindsnet.evaluation import ngram, update_ngram_scores

N_NEURONS = 6


def _sample(steps, time=8):
    """Spikes of one sample; ``steps[t]`` are the neurons that fire at step ``t``."""
    spikes = torch.zeros(time, N_NEURONS, dtype=torch.bool)
    for t, neurons in enumerate(steps):
        spikes[t, list(neurons)] = True
    return spikes


def _reference(sample, n):
    """The n-grams of one sample, counted with plain loops over time and neurons."""
    steps = []
    for t in range(sample.size(0)):
        fired = [i for i in range(sample.size(1)) if sample[t, i]]
        if fired:
            steps.append(fired)
    found = Counter()
    for start in range(len(steps) - n + 1):
        for sequence in product(*steps[start : start + n]):
            found[sequence] += 1
    return found


class _Recorder(dict):
    """Scores that hold every n-gram and count how often each one is read."""

    def __init__(self, n_labels):
        super().__init__()
        self.n_labels, self.read = n_labels, Counter()

    def __contains__(self, sequence):
        return True

    def __getitem__(self, sequence):
        self.read[sequence] += 1
        return torch.zeros(self.n_labels)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_a_single_ngram_decides(n):
    """
    Two samples with one n-gram each. Fails if the loop ends one n-gram early
    (``range(len(steps) - n)``): both samples then get label 0.
    """
    spikes = torch.stack(
        [_sample([[k] for k in range(n)]), _sample([[5 - k] for k in range(n)])]
    )
    labels = torch.tensor([0, 1])
    scores = update_ngram_scores(spikes, labels, 2, n, {})
    assert ngram(spikes, scores, 2, n).tolist() == [0, 1]


def test_neurons_of_the_same_step():
    """
    Neurons 0 and 1 fire together, then 2: the 2-grams are (0, 2) and (1, 2). Fails if the
    spikes are read as one list, in which (0, 1) is a 2-gram and (0, 2) is not.
    """
    spikes = _sample([[0, 1], [2]]).unsqueeze(0)
    scores = {
        (0, 1): torch.tensor([9.0, 0.0, 0.0]),
        (0, 2): torch.tensor([0.0, 2.0, 0.0]),
        (1, 2): torch.tensor([0.0, 0.0, 1.0]),
    }
    assert ngram(spikes, scores, 3, 2).tolist() == [1]


@pytest.mark.parametrize("n", [1, 2, 3])
@pytest.mark.parametrize("rate", [0.02, 0.1, 0.4])
def test_what_is_read_is_what_is_stored(n, rate):
    """
    Random spikes, silent and crowded steps among them. Fails if either function lists
    other n-grams than the reference, for example if silent steps are not skipped.
    """
    generator = torch.Generator().manual_seed(n)
    spikes = torch.rand(12, 20, N_NEURONS, generator=generator) < rate
    for sample in spikes:
        expected = _reference(sample, n)
        stored = update_ngram_scores(sample[None], torch.tensor([0]), 1, n, {})
        assert {k: int(v) for k, v in stored.items()} == dict(expected)
        scores = _Recorder(1)
        ngram(sample[None], scores, 1, n)
        assert scores.read == expected


def test_sample_shorter_than_n():
    """No n-gram fits: nothing is stored, and the scores stay 0, which gives label 0."""
    spikes = torch.stack([_sample([]), _sample([[3]])])
    assert update_ngram_scores(spikes, torch.tensor([0, 1]), 2, 2, {}) == {}
    scores = {(3,): torch.tensor([0.0, 1.0])}
    assert ngram(spikes, scores, 2, 2).tolist() == [0, 0]
