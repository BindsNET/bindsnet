"""
``ConductanceNodes``: Diehl & Cook (2015), eqs. (1) and (2),

    tau dv/dt = (E_rest - v) + g_e (E_exc - v) + g_i (E_inh - v),   tau_g dg/dt = -g,

where a spike raises g_e or g_i by the weight of its synapse. The same equations are (1) and
(2) of Hazan et al. (2019). The references below integrate them without the layer's code.
"""

import copy

import pytest
import torch
from scipy.integrate import solve_ivp

from bindsnet import models
from bindsnet.learning.MCC_learning import DiehlAndCook, PostPre
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import (
    ConductanceNodes,
    DiehlAndCookNodes,
    Input,
    LIFNodes,
)
from bindsnet.network.topology import MCC_Connection

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _layer(n=1, batch=1, dt=1.0, **options):
    layer = ConductanceNodes(n=n, **options)
    layer.compute_decays(dt)
    layer.set_batch_size(batch)
    return layer


def _exact(exc, inh, dt, tau=100.0, tau_e=1.0, tau_i=2.0, e_exc=0.0, e_inh=-100.0):
    # The voltage after each step; the spikes of a step arrive at its start.
    v, g_e, g_i, out = -65.0, 0.0, 0.0, []
    for a, b in zip(exc, inh):
        g_e, g_i = g_e + a, g_i + b

        def slope(_, y):
            v, g_e, g_i = y
            pull = (-65.0 - v) + g_e * (e_exc - v) + g_i * (e_inh - v)
            return [pull / tau, -g_e / tau_e, -g_i / tau_i]

        y = solve_ivp(slope, (0, dt), [v, g_e, g_i], rtol=1e-9, atol=1e-9).y[:, -1]
        v, g_e, g_i = y
        out.append(v)
    return torch.tensor(out)


def test_the_voltage_follows_the_equations():
    """
    Against a fine integration, without a spike of the neuron: within 0.15 mV at 1 ms, and
    closer the smaller the step.

    Caught: the conductance of the start of a step held for the whole step; g_i with the
    decay of g_e; the reversal potentials exchanged; the leak left out.
    """
    errors = []
    for dt in (1.0, 0.5, 0.1):
        torch.manual_seed(0)
        steps = 200
        exc = (torch.rand(steps) < 0.5) * torch.rand(steps) * 4.0
        inh = (torch.rand(steps) < 0.3) * torch.rand(steps) * 6.0
        layer = _layer(dt=dt, thresh=1000.0)
        seen = []
        for a, b in zip(exc, inh):
            layer.forward(torch.stack((a, b)).view(2, 1, 1))
            seen.append(layer.v.item())
        exact = _exact(exc.tolist(), inh.tolist(), dt)
        assert exact.max() - exact.min() > 3.0
        errors.append((torch.tensor(seen) - exact).abs().max().item())
    assert errors[0] < 0.15 and errors[1] < errors[0] and errors[2] < 0.1 * errors[0]


def test_the_voltage_stays_between_the_reversal_potentials():
    """
    Sect. 2.4 of the paper: "the conductance-based synapse model limits the maximum membrane
    potential to the excitatory reversal potential", so a neuron whose threshold is above it
    never spikes.

    Caught: the input added to the voltage; an Euler step.
    """
    layer = _layer(n=2, thresh=8.0)
    huge = torch.tensor([[[1e4, 0.0]], [[0.0, 1e4]]])
    for _ in range(50):
        layer.forward(huge)
        assert not layer.s.any()
        assert (layer.v <= 0.0).all() and (layer.v >= -100.0).all()
    assert layer.v[0, 0] > -1.0 and layer.v[0, 1] < -99.0


def test_threshold_reset_and_refractory_period():
    """
    As in ``DiehlAndCookNodes``. A refractory neuron does not integrate its input, but its
    conductances go on.

    Caught: the refractory test left out; the conductances frozen with the voltage.
    """
    layer = _layer(refrac=5, theta_plus=0.5, reset=-65.0)
    old = DiehlAndCookNodes(n=1, refrac=5, theta_plus=0.5)
    old.compute_decays(1.0)
    old.set_batch_size(1)
    drive = torch.tensor([50.0, 0.0]).view(2, 1, 1)
    when, g = [], 0.0
    for step in range(20):
        layer.forward(drive)
        g = (g + 50.0) * torch.tensor(-1.0).exp().item()
        assert layer.g_exc.item() == pytest.approx(g)
        old.forward(torch.tensor([[50.0]]))  # above the threshold in one step, too
        assert torch.equal(layer.s, old.s)
        if layer.s.any():
            when.append(step)
            assert layer.v.item() == -65.0
        elif layer.refrac_count.item() > 0:
            assert layer.v.item() == -65.0
    assert when[0] == 0 and len(when) > 2
    assert layer.theta.item() == pytest.approx(0.5 * len(when), rel=1e-4)


def _net(weights, **options):
    # One source layer per weight, all onto one neuron.
    net = Network()
    for i in range(len(weights)):
        net.add_layer(Input(n=1), f"X{i}")
    net.add_layer(ConductanceNodes(n=1, thresh=1000.0, **options), "Y")
    for i, w in enumerate(weights):
        name = f"X{i}"
        c = MCC_Connection(net.layers[name], net.layers["Y"], w=torch.tensor([[w]]))
        net.add_connection(c, name, "Y")
    return net


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("device", DEVICES)
def test_the_network_keeps_excitation_and_inhibition_apart(device, one_step):
    """
    Three inputs in one step, +3, -2 and +0.5, and direct input of +1 and -1.

    Caught: the inputs added before the layer gets them; direct input not split; the second
    connection in the place of the first.
    """
    net = _net([3.0, -2.0, 0.5]).to(device)
    ones = torch.ones(1, 1, 1, device=device)
    spikes = {f"X{i}": ones.bool() for i in range(3)}
    y = net.layers["Y"]
    net.run(dict(spikes), time=1, one_step=one_step)
    if not one_step:  # delivered one step later
        net.run({f"X{i}": ~ones.bool() for i in range(3)}, time=1)
    fall = lambda tau: torch.tensor(-1.0 / tau).exp().item()
    assert y.g_exc.item() == pytest.approx(3.5 * fall(1.0))
    assert y.g_inh.item() == pytest.approx(2.0 * fall(2.0))

    for sign, name in ((1.0, "g_exc"), (-1.0, "g_inh")):
        net = _net([]).to(device)
        net.run({"Y": sign * ones}, time=1)
        y = net.layers["Y"]
        other = "g_inh" if name == "g_exc" else "g_exc"
        assert getattr(y, name).item() > 0 and getattr(y, other).item() == 0


def test_a_connection_with_both_signs_is_refused():
    """
    Its output is a sum in which the two cannot be told apart any more.

    Caught: the check left out.
    """
    net = Network()
    net.add_layer(Input(n=2), "X")
    net.add_layer(ConductanceNodes(n=1), "Y")
    w = torch.tensor([[1.0], [-1.0]])
    c = MCC_Connection(net.layers["X"], net.layers["Y"], w=w)
    net.add_connection(c, "X", "Y")
    with pytest.raises(ValueError, match="both signs"):
        net.run({"X": torch.ones(2, 1, 2)}, time=2)
    c.w.copy_(-w.abs())
    net.run({"X": torch.ones(2, 1, 2)}, time=2)


def test_reset_batch_copy_and_state():
    """Caught: the conductances left over by a reset; missing in ``state_dict``."""
    net = _net([3.0, -2.0])
    x = {f"X{i}": torch.ones(4, 3, 1) for i in range(2)}
    net.run(dict(x), time=4)
    y = net.layers["Y"]
    assert y.g_exc.shape == y.v.shape == (3, 1) and (y.g_inh > 0).all()
    twin, fresh = copy.deepcopy(net), _net([0.0, 0.0])
    fresh.run({k: 0 * v for k, v in x.items()}, time=4)
    fresh.load_state_dict(net.state_dict())
    for other in (net, twin, fresh):
        other.run(dict(x), time=4)
    assert torch.equal(y.v, twin.layers["Y"].v)
    assert torch.equal(y.v, fresh.layers["Y"].v)
    net.reset_state_variables()
    assert not y.g_exc.any() and not y.g_inh.any()


def test_the_inputs_of_other_layers_are_as_before():
    """
    ``LIFNodes`` next to a ``ConductanceNodes`` in one network gets the sum of its inputs.

    Caught: every layer given the split input.
    """
    net = _net([3.0, -2.0])
    net.add_layer(LIFNodes(n=1, sum_input=True), "Z")
    for name, w in (("X0", 3.0), ("X1", -2.0)):
        c = MCC_Connection(net.layers[name], net.layers["Z"], w=torch.tensor([[w]]))
        net.add_connection(c, name, "Z")
    net.run({f"X{i}": torch.ones(3, 1, 1) for i in range(2)}, time=3)
    assert net.layers["Z"].summed.item() == 2.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rule", [PostPre, DiehlAndCook])
def test_diehl_and_cook_2015_with_conductances(device, rule):
    """
    The network of Sect. 2.2: a spike of an excitatory neuron makes its inhibitory partner
    spike, which inhibits all the others and not itself. No voltage leaves the range of the
    reversal potentials, which the voltage jumps of the default model do.

    Caught: ``conductance`` ignored; one of the two layers left as it was.
    """
    lowest = {}
    for conductance in (True, False):
        torch.manual_seed(0)
        net = models.DiehlAndCook2015(
            n_inpt=100,
            n_neurons=20,
            norm=40.0,
            conductance=conductance,
            learning_rule=rule,
        ).to(device)
        kinds = {type(net.layers[name]) for name in ("Ae", "Ai")}
        assert (kinds == {ConductanceNodes}) == conductance
        for name in ("Ae", "Ai"):
            net.add_monitor(Monitor(net.layers[name], ["s", "v"], time=300), name)
        first = net.connections[("X", "Ae")].w.clone()
        net.run({"X": torch.rand(300, 1, 100, device=device) < 0.08}, time=300)
        exc, inh = (net.monitors[name].get("s").view(300, 20) for name in ("Ae", "Ai"))
        v = torch.stack([net.monitors[name].get("v") for name in ("Ae", "Ai")])
        lowest[conductance] = v.min().item()
        assert exc.sum() > 5
        if conductance:
            partner = exc[:-1] & ~inh[:-1]  # the partner may be refractory otherwise
            assert (inh[1:][partner].float().mean() > 0.8).item()
        assert not torch.equal(first, net.connections[("X", "Ae")].w)
    assert lowest[True] >= -100.0 > lowest[False]


@pytest.mark.parametrize("name", ["IncreasingInhibitionNetwork", "DiehlAndCook2015v2"])
def test_the_other_models_with_conductances(name):
    """Caught: ``conductance`` ignored."""
    size = {"n_input" if name.startswith("Inc") else "n_inpt": 100, "n_neurons": 16}
    torch.manual_seed(0)
    net = getattr(models, name)(**size, norm=40.0, conductance=True)
    y = net.layers["Y"]
    assert type(y) is ConductanceNodes
    net.add_monitor(Monitor(y, ["s", "v"], time=300), "Y")
    net.run({"X": torch.rand(300, 1, 100) < 0.08}, time=300)
    assert net.monitors["Y"].get("s").sum() > 5
    assert -100.0 <= net.monitors["Y"].get("v").min() < -66.0
    old = getattr(models, name)(**size).layers["Y"]
    assert type(old) is DiehlAndCookNodes
