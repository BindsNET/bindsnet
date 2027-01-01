"""The parts of ``examples/reward/expected_reward.py`` against the equations of Fremaux,
Sprekeler & Gerstner (2010), *J. Neurosci.* 30:13326. Each docstring names the deliberate
wrong changes that its test was seen to catch.
"""

import importlib.util
import math
from pathlib import Path

import pytest
import torch

FILE = Path(__file__).parents[2] / "examples" / "reward" / "expected_reward.py"


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("expected_reward", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "spikes, wanted, distance",
    [
        ([10, 50], [10, 50], 0.0),
        ([], [10, 50], 2.0),
        ([10], [], 1.0),
        ([14], [10], 4 / 20),  # moved by 4 ms
        ([60], [10], 2.0),  # one taken away and one added costs less than 50 / 20
        ([10, 300], [12, 100, 299], 2 / 20 + 1 + 1 / 20),
    ],
)
def test_the_distance_of_two_spike_trains(example, spikes, wanted, distance):
    """By hand: 1 for a spike too many or missing, 1 / 20 for a shift of 1 ms.

    Caught: another cost of a shift.
    """
    parts = len(spikes) + len(wanted)
    assert example.reward_of(spikes, wanted) == pytest.approx(1 - distance / parts)


def test_the_neuron(example):
    """The probability to spike in a step, by eqs. 1 to 4 worked out in closed form from the
    spikes that the neurons fired.

    Caught: the input before an output spike not forgotten, in either of its two parts; no
    jump to 5 mV below rest.
    """
    torch.manual_seed(0)
    neurons = example.Neurons(20)
    neurons.set_batch_size(1)
    neurons.compute_decays(1.0)
    neurons.reset_state_variables()
    x = 2.0 * (torch.rand(300, 1, 20) < 0.25).float()
    last = [None] * 20
    fired = 0
    for t in range(300):
        neurons(x[t])
        for i in range(20):
            first = 0 if last[i] is None else last[i] + 1
            u = 0.0 if last[i] is None else -5.0 * math.exp((last[i] - t) / 20)
            for f in range(first, t + 1):
                past = t - f
                kernel = math.exp(-past / 20) - math.exp(-past / 5)
                u += 5.0 * float(x[f, 0, i]) * kernel
            want = 1 - math.exp(-0.06 * math.exp(u - 16.0))
            assert float(neurons.s_prob[0, i]) == pytest.approx(want, abs=1e-4)
            if neurons.s[0, i]:
                last[i], fired = t, fired + 1
    assert fired > 40


def test_the_two_networks(example):
    """They differ in the expected reward only: one average for each pattern over 5 trials,
    or one for both over 10, with as many first trials that teach nothing. The learning rate
    of the paper is per second.

    Caught: the same average in both; the learning rate not converted.
    """
    (each, a), (shared, b) = (example.build(e, 0.33) for e in ("each", "shared"))
    assert len(each.reward_fn.expected) == 2 and each.reward_fn.tau_r == 5.0
    assert len(shared.reward_fn.expected) == 1 and shared.reward_fn.tau_r == 10.0
    assert shared.reward_fn.warm_up == 2 * each.reward_fn.warm_up
    assert torch.equal(a.w, b.w)
    for connection in (a, b):
        assert connection.update_rule.nu.tolist() == pytest.approx([330.0, 330.0])
