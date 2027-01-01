"""A reward that arrives late and fades: ``MSTDPET`` with a layer in the place of dopamine.

Izhikevich (2007), *Cereb. Cortex* 17:2443, eqs. 1 to 3: every pairing of two spikes adds to
an eligibility :math:`c`, every reward to the dopamine :math:`d`, both fade, and
:math:`dw/dt = c\\,d`. In BindsNET the dopamine is the trace of an ``Input`` layer of one
neuron. ``reward_reference.py`` was written from the papers alone. Each docstring names the
deliberate wrong changes that its test was seen to catch.
"""

import math

import numpy as np
import pytest
import reward_reference as paper
import torch

from bindsnet.learning.MCC_learning import MSTDPET
from bindsnet.learning.reward import StimulusRPE
from bindsnet.network import Network
from bindsnet.network.nodes import Input
from bindsnet.network.topology import MCC_Connection

DOPAMINE = dict(traces=True, traces_additive=True, tc_trace=200.0, trace_scale=0.5)
PAIR = math.exp(-10 / 20.0)  # what a source spike 10 ms before a target spike adds


def _change(delays, amounts, steps):
    """One pairing in every target neuron at step 10. Each has a dopamine neuron of its own,
    which gets its reward ``delay`` steps later. The change of each weight, for a pairing of
    1, in seconds."""
    n = len(delays)
    net = Network()
    x, y = net.add_layer(Input(n=1), "x"), net.add_layer(Input(n=n), "y")
    dopamine = net.add_layer(Input(n=n, **DOPAMINE), "dopamine")
    options = dict(update_rule=MSTDPET, tc_e_trace=1000.0, nu=1.0)
    signal = dict(signal=dopamine, signal_var="x")
    connection = MCC_Connection(x, y, w=torch.zeros(1, n), **options, **signal)
    net.add_connection(connection, "x", "y")
    inputs = {"x": torch.zeros(steps, 1, 1)}
    inputs["y"], inputs["dopamine"] = torch.zeros(2, steps, 1, n)
    inputs["x"][0] = 1
    inputs["y"][10] = 1
    for i, (delay, amount) in enumerate(zip(delays, amounts)):
        inputs["dopamine"][10 + delay, 0, i] = amount
    net.run(inputs, time=steps)
    # MSTDPET divides the eligibility by its time constant, 1000 ms (Florian 2007, eq. 2.8),
    # and counts time in ms: the two factors of 1000 cancel.
    return connection.w[0].double() / PAIR


def test_a_late_reward():
    """The change after one pairing and one reward R later is 0.5 exp(-R / tau_c) / (1 /
    tau_c + 1 / tau_d), with steps of 1 ms in place of the integral. The rule reads the
    eligibility of the step before, so a delay of 1 step is R = 0.

    Caught: the dopamine of the step before; the eligibility of the same step; an eligibility
    that fades with ``tc_plus``.
    """
    delays = [1, 1001, 2001, 3001]
    got = _change(delays, [1.0] * 4, steps=9000)
    fades = math.exp(-1 / 1000.0 - 1 / 200.0)
    for change, delay in zip(got.tolist(), delays):
        exact = 0.001 * 0.5 * math.exp(-(delay - 1) / 1000.0) / (1 - fades)
        assert change == pytest.approx(exact, rel=1e-4)
    assert got[0] == pytest.approx(0.0836, abs=1e-4)
    # One second later is exp(-1) of it, whatever the units.
    torch.testing.assert_close(
        got[1:] / got[:-1], torch.full((3,), math.exp(-1)).double(), rtol=1e-4, atol=0
    )


def test_against_the_papers():
    """Random spikes, rewards and punishments over 3 seconds: the weight after every step,
    against the loop. The rule reads the pairs of a step at the next one, so there they
    come one step later. A constant input is the background of the paper. The learning
    rate is tiny, because the connection adds its output to the spikes given to ``y``.

    Caught: the same three; ``tc_plus`` in place of ``tc_minus``; dopamine without its sign.
    """
    steps, g = 3000, torch.Generator().manual_seed(0)
    x, y = (torch.rand(2, steps, generator=g) < 0.02).float()
    rewards = (torch.rand(steps, generator=g) < 0.003) * torch.randn(steps, generator=g)
    net = Network()
    layers = net.add_layer(Input(n=1), "x"), net.add_layer(Input(n=1), "y")
    dopamine = net.add_layer(Input(n=1, **DOPAMINE), "dopamine")
    options = dict(update_rule=MSTDPET, tc_e_trace=1000.0, tc_minus=40.0, nu=1e-6)
    options.update(signal=dopamine, signal_var="x")
    connection = MCC_Connection(*layers, w=torch.zeros(1, 1), **options)
    net.add_connection(connection, "x", "y")
    level = (
        0.01 * 0.2
    )  # the source times its time constant: where the background settles
    dopamine.x = torch.full((1, 1), level)
    source = 2 * level * (1 - math.exp(-1 / 200))
    inputs = {"x": x, "y": y, "dopamine": rewards + source}
    got = []
    for t in range(steps):
        now = {name: value[t].view(1, 1, 1) for name, value in inputs.items()}
        net.run(now, time=1, a_plus=1.0, a_minus=-1.5)
        got.append(connection.w.item() / 1e-6)

    pairs, p_plus, p_minus = np.zeros(steps + 1), 0.0, 0.0
    for t in range(steps):
        p_plus = p_plus * math.exp(-1 / 20) + x[t].item()
        p_minus = p_minus * math.exp(-1 / 40) + y[t].item()
        pairs[t + 1] = p_plus * y[t].item() - 1.5 * p_minus * x[t].item()
    seconds = np.arange(steps) * 0.001
    want = paper.dopamine_weight_change(
        seconds,
        pairs[:-1],
        seconds,
        0.5 * rewards.numpy(),
        1.0,
        0.2,
        0.001,
        steps,
        0.01,
    )
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=2e-6 * np.abs(want).max())
    assert want.max() > 0 > want.min()


def test_dopamine_and_expected_reward():
    """The error of ``StimulusRPE`` as the input of the dopamine layer: the change is in
    proportion to R - E, 0 for a reward that was expected, and negative for a smaller one.

    Caught: one average for all stimuli; dopamine without its sign.
    """
    rpe = StimulusRPE(n_stimuli=2)
    for _ in range(3):
        rpe.update(reward=1.0, stimulus=0)
    rewards = [1.0, 0.488, 0.2, 1.0]
    errors = [rpe.compute(reward=r, stimulus=0).item() for r in rewards[:3]]
    errors.append(rpe.compute(reward=1.0, stimulus=1).item())
    assert errors == pytest.approx([0.512, 0.0, -0.288, 1.0], abs=1e-6)
    got = _change([501] * 4, errors, steps=3000)
    torch.testing.assert_close(
        got / got[3], torch.tensor(errors).double(), rtol=1e-5, atol=1e-6
    )
    assert got[0] > 0 and got[2] < 0
