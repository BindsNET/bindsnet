"""``reward.StimulusRPE``: an expected reward of its own for every stimulus.

Fremaux, Sprekeler & Gerstner (2010), *J. Neurosci.* 30:13326. ``reward_reference.py`` was
written from the paper alone, without a look at the class. Each docstring names the
deliberate wrong changes that its test was seen to catch.
"""

import io
import re
from pathlib import Path

import numpy as np
import pytest
import reward_reference as paper
import torch

from bindsnet.learning.MCC_learning import MSTDP, MSTDPET, Rmax
from bindsnet.learning.reward import AbstractReward, MovingAvgRPE, StimulusRPE
from bindsnet.network import Network, load
from bindsnet.network.nodes import Input, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense
from bindsnet.network.topology import MCC_Connection, MulticompartmentConnection
from bindsnet.network.topology_features import Weight


def test_the_average_of_each_stimulus():
    """Three rewards of 1 for stimulus 0 with ``tau_r`` = 5 give 0.2, 0.36 and 0.488, and
    stimulus 1 stays at 0. The error is the reward minus the average before the trial.

    Caught: one average for all stimuli; the sum in place of the average; the error with the
    wrong sign; trials not counted.
    """
    rpe = StimulusRPE(n_stimuli=2)
    for before, after in ((0.0, 0.2), (0.2, 0.36), (0.36, 0.488)):
        error = rpe.compute(reward=1.0, stimulus=0)
        assert error.shape == (1, 1, 1)
        assert error.item() == pytest.approx(1 - before, abs=1e-6)
        rpe.update(reward=1.0, stimulus=0)
        assert rpe.expected.tolist() == pytest.approx([after, 0.0], abs=1e-6)
    assert rpe.compute(reward=1.0, stimulus=1).item() == 1.0
    assert rpe.trials.tolist() == [3, 0]


@pytest.mark.parametrize("tau_r", [5.0, 3.5])
def test_against_the_paper(tau_r):
    """300 trials with random rewards of three stimuli, of both signs: the error is the
    reward minus the average from before the trial. One stimulus for all gives the shared
    average.

    Caught: one average for all stimuli, or that of the first; ``tau_r`` left out; rewards
    below 0 averaged as 0; the error cut at 1.
    """
    rng = np.random.default_rng(0)
    rewards, stimuli = 6 * rng.random(300) - 3, rng.integers(3, size=300)
    each = StimulusRPE(n_stimuli=3, tau_r=tau_r)
    shared = StimulusRPE(n_stimuli=1, tau_r=3 * tau_r)
    used, after = paper.expected_rewards(rewards, stimuli, tau_r, 0.0)
    used_shared, _ = paper.shared_expected_rewards(rewards, tau_r, 3, 0.0)
    for n, (r, m) in enumerate(zip(rewards, stimuli)):
        error = each.compute(reward=r, stimulus=m).item()
        assert error == pytest.approx(r - used[n], abs=2e-6)
        error = shared.compute(reward=r, stimulus=0).item()
        assert error == pytest.approx(r - used_shared[n], abs=2e-6)
        each.update(reward=r, stimulus=m)
        shared.update(reward=r, stimulus=0)
        assert each.expected[m].item() == pytest.approx(after[n], abs=2e-6)


@pytest.mark.parametrize("kind", [torch.uint8, torch.int8, torch.int16, torch.int32])
def test_every_kind_of_whole_number(kind):
    """Labels of images often are ``uint8``. As an index those are a mask.

    Caught: the stimulus used as it is given.
    """
    rpe = StimulusRPE(n_stimuli=2)
    rpe.update(reward=1.0, stimulus=torch.tensor(1, dtype=kind))
    assert rpe.expected.tolist() == pytest.approx([0.0, 0.2])
    error = rpe.compute(reward=1.0, stimulus=torch.tensor([0, 1], dtype=kind))
    assert error.flatten().tolist() == pytest.approx([1.0, 0.8])


def test_one_stimulus_for_a_batch():
    """Two rewards and one number for the stimulus: both samples saw it.

    Caught: the mean reward of the batch taken as one trial; only its first sample.
    """
    rpe, rewards = StimulusRPE(n_stimuli=2), torch.tensor([1.0, 0.0])
    rpe.update(reward=rewards, stimulus=1)
    assert rpe.expected.tolist() == pytest.approx([0.0, 0.16])
    assert rpe.trials.tolist() == [0, 2]
    error = rpe.compute(reward=rewards, stimulus=1)
    assert error.flatten().tolist() == pytest.approx([0.84, -0.16])


@pytest.mark.parametrize("form", ["number", "0-d", "one each", "[batch, 1, 1]"])
def test_a_batch_counts_one_after_the_other(form):
    """A batch gives the averages of the same trials shown one by one, and each sample its
    own error.

    Caught: the mean reward of the batch taken as one trial; only its first sample; the
    average of the first stimulus for all.
    """
    g = torch.Generator().manual_seed(0)
    stimuli = torch.randint(3, (4, 8), generator=g)
    one_for_all = form in ("number", "0-d")
    rewards = torch.rand(4, 1 if one_for_all else 8, generator=g).expand(4, 8)
    batch, single = (StimulusRPE(n_stimuli=3, tau_r=4.0) for _ in range(2))
    for r, m in zip(rewards, stimuli):
        given = {
            "number": float(r[0]),
            "0-d": r[0],
            "one each": r,
            "[batch, 1, 1]": r.view(8, 1, 1),
        }[form]
        expected = batch.expected.clone()
        error = batch.compute(reward=given, stimulus=m)
        assert error.shape == (8, 1, 1)
        torch.testing.assert_close(error.flatten(), r - expected[m])
        batch.update(reward=given, stimulus=m)
        for r_one, m_one in zip(r, m):
            single.update(reward=r_one, stimulus=int(m_one))
        torch.testing.assert_close(batch.expected, single.expected, rtol=0, atol=1e-7)
        assert torch.equal(batch.trials, single.trials)


def test_warm_up():
    """During the first trials of a stimulus its error is 0 while its average moves. Each
    stimulus has a warm-up of its own.

    Caught: no warm-up; one trial longer; one warm-up for all stimuli.
    """
    rpe = StimulusRPE(n_stimuli=2, warm_up=2)
    for _ in range(2):
        assert rpe.compute(reward=1.0, stimulus=0).item() == 0.0
        rpe.update(reward=1.0, stimulus=0)
    assert rpe.compute(reward=1.0, stimulus=0).item() == pytest.approx(0.64)
    both = rpe.compute(reward=1.0, stimulus=torch.tensor([0, 1]))
    assert both.flatten().tolist() == pytest.approx([0.64, 0.0])


# --- In a network ---------------------------------------------------------------------


def _network(rule=MSTDPET, **options):
    net = Network(batch_size=2, **options)
    for name, n in (("in", 6), ("out", 4)):
        net.add_layer(Input(n=n, traces=True), name)
    w = torch.rand(6, 4, generator=torch.Generator().manual_seed(1))
    connection = MCC_Connection(
        net.layers["in"], net.layers["out"], w=w, nu=0.1, update_rule=rule
    )
    net.add_connection(connection, "in", "out")
    return net


def _trial(net, seed, **options):
    g = torch.Generator().manual_seed(seed)
    x = {k: (torch.rand(30, 2, n, generator=g) < 0.2).float() for k, n in SIZES}
    net.run(x, time=30, **options)
    net.reset_state_variables()
    return net.connections["in", "out"].w.detach().clone()


SIZES = (("in", 6), ("out", 4))


@pytest.mark.parametrize("rule", [MSTDP, MSTDPET])
def test_the_error_is_the_reward_of_the_rule(rule):
    """A run with the class gives the weights of a run whose reward is R - E.

    Caught: the plain reward given to the rule; the average of the first stimulus.
    """
    rpe = StimulusRPE(n_stimuli=2)
    rpe.update(reward=1.0, stimulus=1)
    net, plain = _network(rule, reward_fn=rpe), _network(rule)
    start = plain.connections["in", "out"].w.detach().clone()
    reward, stimulus = torch.tensor([1.0, 0.5]), torch.tensor([0, 1])
    got = _trial(net, 0, reward=reward, stimulus=stimulus)
    want = _trial(plain, 0, reward=torch.tensor([1.0, 0.3]).view(2, 1, 1))
    torch.testing.assert_close(got, want)
    assert not torch.equal(want, start)
    # A reward that is what was expected teaches nothing.
    again = _trial(net, 1, reward=torch.tensor([0.0, 0.2]), stimulus=stimulus)
    assert torch.equal(again, got)


def test_a_reward_at_the_end_of_a_trial():
    """While the reward is not known (None) the eligibility grows and no weight changes.
    Then one more step brings the error, and changes the weights by the learning rate
    times the error times the eligibility.

    Caught: an unknown reward refused, or taken as a reward of 0; a reward that was left out
    taken as unknown.
    """
    rpe = StimulusRPE(n_stimuli=2)
    rpe.update(reward=1.0, stimulus=0)
    net = _network(reward_fn=rpe)
    connection = net.connections["in", "out"]
    start = connection.w.detach().clone()
    g = torch.Generator().manual_seed(0)
    x = {k: (torch.rand(30, 2, n, generator=g) < 0.2).float() for k, n in SIZES}
    net.run(x, time=30, reward=None)
    assert torch.equal(connection.w, start)
    silence = {k: torch.zeros(1, 2, n) for k, n in SIZES}
    net.run(silence, time=1, reward=torch.tensor([1.0, 0.5]), stimulus=0)
    trace = connection.update_rule.eligibility_trace
    error = torch.tensor([0.8, 0.3]).view(2, 1, 1)
    torch.testing.assert_close(connection.w - start, 0.1 * (error * trace).sum(0))
    assert (connection.w - start).abs().max() > 1e-3
    with pytest.raises(ValueError, match="needs a reward"):
        net.run(silence, time=1, stimulus=0)  # left out, not None


@pytest.mark.parametrize("rule", [MSTDPET, Rmax])
@pytest.mark.parametrize("shape", ["dense", "convolution"])
def test_a_late_reward_for_a_batch(shape, rule):
    """The stimuli given in the run without a reward say that every sample will get its own.
    A convolution else adds up the batch, and could not take the rewards apart later.

    Caught: one number for a batch whose reward is not known yet.
    """
    net = Network(batch_size=3, reward_fn=StimulusRPE(n_stimuli=3))
    sizes = {"in": [1, 6], "out": [2, 5]}
    traces = dict(traces=True, traces_additive=True, tc_trace=10.0)
    source = net.add_layer(Input(shape=sizes["in"], **traces), "in")
    layer = SRM0Nodes(shape=sizes["out"], tc_decay=10.0, traces=True)
    target = net.add_layer(layer, "out")
    topology = Conv(2) if shape == "convolution" else Dense()
    topology.bind(source, target)
    g = torch.Generator().manual_seed(0)
    w = torch.rand(topology.param_shape, generator=g)
    weight = Weight("w", w.clone(), learning_rule=rule, nu=0.1, tc_e_trace=200.0)
    net.add_connection(
        MulticompartmentConnection(source, target, "cpu", [weight], topology=topology),
        "in",
        "out",
    )
    label, reward = torch.tensor([2, 0, 1]), torch.tensor([1.0, 0.5, -2.0])
    x = {
        k: (torch.rand(30, 3, *n, generator=g) < 0.4).float() for k, n in sizes.items()
    }
    net.run(x, time=30, reward=None, stimulus=label)
    assert torch.equal(weight.value, w)
    silence = {k: torch.zeros(1, 3, *n) for k, n in sizes.items()}
    net.run(silence, time=1, reward=reward, stimulus=label)
    trace = net.connections["in", "out"].update_rule.eligibility_trace
    assert len(trace) == 3 and (weight.value - w).abs().max() > 1e-3
    want = 0.1 * (reward.view(3, *[1] * w.dim()) * trace.view(3, *w.shape)).sum(0)
    torch.testing.assert_close(weight.value - w, want, rtol=1e-4, atol=1e-6)


def test_the_averages_are_saved_and_not_reset(tmp_path):
    """They are part of the ``state_dict`` and of a saved network, and a reset between two
    trials leaves them.

    Caught: the averages, or the counts of the trials, left out of the file.
    """
    net = _network(reward_fn=StimulusRPE(n_stimuli=2, warm_up=1))
    net.reward_fn.update(reward=torch.tensor([1.0, 2.0]), stimulus=torch.tensor([0, 1]))
    net.reset_state_variables()
    net.eval()
    net.reward_fn.update(reward=0.2, stimulus=0)  # moves in this mode too, by 0
    assert net.reward_fn.trials.tolist() == [2, 1]
    file = io.BytesIO()
    torch.save(net.state_dict(), file)
    file.seek(0)
    new = _network(reward_fn=StimulusRPE(n_stimuli=2, warm_up=1))
    new.load_state_dict(torch.load(file))
    net.save(str(tmp_path / "net.pt"))
    whole = load(str(tmp_path / "net.pt"))
    for other in (net, new, whole, net.clone()):
        assert other.reward_fn.expected.tolist() == pytest.approx([0.2, 0.4])
        error = other.reward_fn.compute(reward=1.0, stimulus=torch.tensor([0, 1]))
        assert error.flatten().tolist() == pytest.approx([0.8, 0.6])


def test_a_class_or_an_object():
    """``Network`` builds a class that it is given, as before, and takes an object as it is.

    Caught: an object called like a class; a function not called.
    """
    rpe = StimulusRPE(n_stimuli=2, tau_r=3.0)
    assert Network(reward_fn=rpe).reward_fn is rpe
    assert isinstance(Network(reward_fn=MovingAvgRPE).reward_fn, MovingAvgRPE)
    moving = MovingAvgRPE()
    assert Network(reward_fn=moving).reward_fn is moving
    assert Network(reward_fn=lambda: rpe).reward_fn is rpe
    assert Network().reward_fn is None
    assert list(Network(reward_fn=MovingAvgRPE).state_dict()) == []
    assert isinstance(rpe, AbstractReward)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_on_a_gpu():
    """The averages move with the network, wherever the rewards are."""
    net = _network(reward_fn=StimulusRPE(n_stimuli=2)).to("cuda")
    reward, stimulus = torch.tensor([1.0, 0.5]), torch.tensor([0, 1])
    for device in ("cpu", "cuda"):
        given = {"reward": reward.to(device), "stimulus": stimulus.to(device)}
        error = net.reward_fn.compute(**given)
        assert error.is_cuda
        assert net.reward_fn.compute(reward=None).is_cuda
        net.reward_fn.update(**given)
    assert net.reward_fn.expected.tolist() == pytest.approx([0.36, 0.18])


# --- Wrong use ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options, message",
    [
        ({"n_stimuli": 0}, "n_stimuli"),
        ({"n_stimuli": 2.5}, "n_stimuli"),
        ({"n_stimuli": 2, "tau_r": 0.5}, "tau_r"),
        ({"n_stimuli": 2, "tau_r": float("nan")}, "tau_r"),
        ({"n_stimuli": 2, "warm_up": -1}, "warm_up"),
    ],
)
def test_options_without_a_meaning(options, message):
    """Caught: each of the three checks left out."""
    with pytest.raises(ValueError, match=message):
        StimulusRPE(**options)


@pytest.mark.parametrize("call", ["compute", "update"])
@pytest.mark.parametrize(
    "given, message",
    [
        ({"reward": 1.0}, "needs a stimulus"),
        ({"stimulus": 1}, "needs a reward"),
        ({"reward": 1.0, "stimulus": None}, "needs a stimulus"),
        ({"reward": 1.0, "stimulus": 2}, "numbers from 0 to 1"),
        ({"reward": 1.0, "stimulus": -1}, "numbers from 0 to 1"),
        ({"reward": 1.0, "stimulus": 0.5}, "whole numbers"),
        ({"reward": 1.0, "stimulus": torch.tensor([True, False])}, "whole numbers"),
        (
            {"reward": torch.ones(3), "stimulus": torch.tensor([0, 1])},
            "3 rewards for 2",
        ),
        ({"reward": torch.ones(0), "stimulus": 1}, "0 rewards for 1"),
    ],
)
def test_what_a_trial_needs(given, message, call):
    """A stimulus that is missing, unknown or not a number of a stimulus would otherwise
    read or change the average of another one.

    Caught: a reward that was left out taken as unknown; numbers below 0 counted from the
    end; True and False taken as stimuli; any number of rewards accepted.
    """
    rpe = StimulusRPE(n_stimuli=2)
    with pytest.raises((ValueError, TypeError), match=message):
        getattr(rpe, call)(**given)
    assert rpe.expected.tolist() == [0.0, 0.0]


def test_a_reward_that_is_no_number_is_not_averaged():
    """One nan would stay in the average, or in the weights, for ever.

    Caught: nan averaged; nan given to the rule.
    """
    rpe = StimulusRPE(n_stimuli=2)
    for call in (rpe.update, rpe.compute):
        with pytest.raises(ValueError, match="finite"):
            call(reward=float("nan"), stimulus=0)
    with pytest.raises(ValueError, match="needs a reward"):
        rpe.update(reward=None, stimulus=0)
    assert rpe.expected.tolist() == [0.0, 0.0]


def test_the_example_of_the_readme():
    """The example in bindsnet/learning/README.md runs, learns, and gives the numbers it
    says."""
    readme = Path(__file__).parents[2] / "bindsnet" / "learning" / "README.md"
    section = (
        readme.read_text().split("## What reward is expected")[1].split("\n## ")[0]
    )
    (code,) = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    start = "network.add_connection(connection)\n"
    assert code.count(start) == 1
    names = {}
    exec(code.replace(start, start + "before = connection.w.clone()\n"), names)
    (printed,) = re.findall(r"print\(network.reward_fn.expected\)  # (.*)", code)
    expected = names["network"].reward_fn.expected.tolist()
    assert expected == pytest.approx([float(x) for x in printed.split(", ")], abs=6e-5)
    assert not torch.equal(names["connection"].w, names["before"])
