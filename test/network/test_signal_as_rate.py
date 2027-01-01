"""``PostPre`` that reads the rate of its weakening from a layer, and a cell that never
spikes and sets that rate for a whole network (Ivanov & Michmizos 2021, NeurIPS,
arXiv 2111.01760, eqs. 4 to 7).

``cell_reference.py`` holds the equations of the paper as loops, written from the paper
alone. Each docstring names the deliberate wrong changes that its test was seen to catch.
"""

import copy
import math
import pickle
import re

import numpy as np
import pytest
import torch
from cell_reference import cell_values, stdp_weights
from test_signal import (
    DEVICES,
    README,
    SHAPES,
    _network,
    _numbers,
    _present,
    _run,
    _spikes,
    _w,
)

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network, load
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_Connection, MulticompartmentConnection

RATES = (0.02, 0.03)


# --- The rate of every step -----------------------------------------------------------


@pytest.mark.parametrize("option", [{}, {"average_update": 4}])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_constant_layer_is_a_constant_rate(shape, batch, option):
    """A layer that always holds the rate, with ``nu[0] = 1``: bit for bit the rule with
    that rate and no layer.

    Caught: the rate of the target spikes multiplied as well; the weakening left out.
    """
    x, signal = _spikes(60, shape, batch), torch.full((60, batch, 1), RATES[0])
    by_layer = _network(
        M.PostPre, shape, batch, signal_n=1, nu=(1.0, RATES[1]), **option
    )
    by_number = _network(M.PostPre, shape, batch, nu=RATES, **option)
    before = _w(by_layer)
    _run(by_layer, x, signal)
    _run(by_number, x)
    assert torch.equal(_w(by_layer), _w(by_number))
    assert (_w(by_layer) - before).abs().max() > 2e-2


OPTIONS = {
    "plain": {},
    "mean over the batch": {"reduction": torch.mean},
    "decay": {"decay": 0.01},
    "average of 4 steps": {"average_update": 4},
    "one rate per weight": {},
    "rates scaled": {},
}


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("n", ["one neuron", "one per target neuron"])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_step_sample_and_target_neuron(shape, n, batch, option):
    """Synapse by synapse: each source spike takes ``nu[0] * signal * x_post`` with the
    signal of this step, of its sample and of its target neuron, also below 0.

    Caught: the signal of the first sample used for all; of the neurons in reverse; of
    the step before; its size without its sign; ``nu[0]`` left out. With their option: no
    decay with a layer; the signal of the first step for every average; the layer ignored
    with one rate per weight; the rates from before the scaling.
    """
    synapses = SHAPES[shape][3]()
    n = 1 if n == "one neuron" else synapses.n_target
    size = synapses.param_shape
    low = torch.full((math.prod(size),), RATES[0], dtype=torch.float64)
    if option == "one rate per weight":
        low *= torch.linspace(0.0, 2.0, len(low), dtype=torch.float64)
    nu = (low.view(size).float() if low.unique().numel() > 1 else RATES[0], RATES[1])
    net = _network(M.PostPre, shape, batch, n, nu=nu, **OPTIONS[option])
    want, waiting = _w(net).double(), []
    stored = _present(shape, synapses.param_shape)
    x, signal = _spikes(30, shape, batch), _numbers(30, batch, n)
    source, target = net.layers["in"], net.layers["out"]
    for t in range(len(x)):
        if option == "rates scaled" and t == 10:
            net.scale_learning_rates((0.5, 1.0))
            low = low * 0.5
        _run(net, x[t : t + 1], signal[t : t + 1], seed=t)
        rate = signal[t].expand(batch, synapses.n_target).double()
        s_pre, x_pre, s_post, x_post = (
            layer.flatten(1).double().cpu()
            for layer in (source.s, source.x, target.s, target.x)
        )
        i, j = synapses.source, synapses.target
        change = RATES[1] * x_pre[:, i] * s_post[:, j]
        change -= low[synapses.weight] * rate[:, j] * s_pre[:, i] * x_post[:, j]
        change = change.mean(0) if option == "mean over the batch" else change.sum(0)
        total = torch.zeros(want.numel(), dtype=torch.float64)
        total.index_add_(0, synapses.weight, change)
        if option == "average of 4 steps":
            waiting.append(total)
            total = sum(waiting) / 4 if len(waiting) == 4 else 0.0 * total
            waiting = waiting if len(waiting) < 4 else []
        want += total.view(want.shape) * stored
        want *= 0.99 if option == "decay" else 1.0
        torch.testing.assert_close(_w(net).double(), want, rtol=0, atol=2e-5)
    assert (_w(net) - _w(_network(M.PostPre, shape, batch, n))).abs().max() > 1e-2


@pytest.mark.parametrize("batch", [1, 2])
def test_a_cell_for_each_target_neuron(batch):
    """The voltages of cells that never spike, of both signs, one per target neuron.

    Caught: a voltage below 0 taken as 0; the voltage of the first cell for all.
    """
    cells = LIFNodes(n=5, thresh=float("inf"), rest=0.1, reset=0.1, tc_decay=20.0)
    options = dict(source=cells, signal_var="v", nu=(1.0, 0.0))
    net = _network(M.PostPre, "dense", batch, 5, **options)
    x, drive = _spikes(40, "dense", batch), 0.1 * _numbers(40, batch, 5)
    drive[:, :, 0] -= 0.1
    want, seen = _w(net).double(), []
    for t in range(40):
        _run(net, x[t : t + 1], drive[t : t + 1], seed=t)
        s_pre, x_post = (net.layers[n] for n in ("in", "out"))
        s_pre, x_post = s_pre.s.view(batch, -1).double(), x_post.x.double()
        want -= s_pre.t() @ (x_post * cells.v)
        seen.append(cells.v.clone())
        torch.testing.assert_close(_w(net).double(), want, rtol=0, atol=2e-5)
    seen = torch.cat(seen)
    assert (seen[:, 0] < -0.1).any() and (seen[:, 1:] > 0.1).any()
    assert not cells.s.any()


def test_weights_of_half_precision_are_rounded_once():
    """With ``float16`` weights the product is made in ``float32`` and rounded once, when it
    is added to the weights.

    Caught: the layer rounded to the type of the weights before the product.
    """
    net = Network(dt=1.0)
    cells = Input(n=500, traces=True)
    net.add_layer(Input(n=1, traces=True), "in")
    net.add_layer(LIFNodes(n=500, traces=True), "out")
    net.add_layer(cells, "cells")
    options = dict(learning_rule=M.PostPre, signal=cells, signal_var="x", nu=(1.0, 0.0))
    w = torch.zeros(1, 500, dtype=torch.float16)
    w = tf.Weight("w", w, value_dtype=w.dtype, range=[-9.0, 9.0], **options)
    c = MulticompartmentConnection(net.layers["in"], net.layers["out"], "cpu", [w])
    net.add_connection(c, "in", "out")
    a, b = _numbers(2, 1, 500).float().abs()
    net.layers["in"].s.fill_(1)
    net.layers["out"].x.copy_(a)
    cells.x.copy_(b)
    w.learning_rule.update()
    want = -(a * b)
    assert w.value.dtype == torch.float16
    assert torch.equal(w.value, want.half())
    assert (-(a * b.half().float()).half() != want.half()).sum() > 50


def test_a_layer_that_would_change_nothing_is_refused():
    """The layer multiplies ``nu[0]``. With 0 there, the usual way to switch the weakening
    off, the rule would drop the layer without a word. So it is when the layer comes later.

    Caught: no such check; the check only where the rule is built.
    """
    with pytest.raises(ValueError, match=r"multiplies nu\[0\]"):
        _network(M.PostPre, signal_n=1, nu=(0.0, 0.1))
    _network(M.PostPre, signal_n=1, nu=(torch.eye(7, 5), 0.1))
    _network(M.PostPre, signal_n=1, nu=(0.1, 0.0))
    rule = _network(M.PostPre, nu=(0.0, 0.1)).connections[("in", "out")].update_rule
    with pytest.raises(ValueError, match=r"multiplies nu\[0\]"):
        rule.signal = Input(n=1)
    assert rule.signal is None
    rule.nu = (1.0, 0.1)
    rule.signal = Input(n=1)


@pytest.mark.parametrize("rule", [M.PostPre, M.MSTDP])
def test_the_spikes_of_a_cell_that_never_spikes_are_refused(rule):
    """``signal_var`` left out reads spikes, and this cell has none: the rule would learn as
    if the layer held 0.

    Caught: no such check; the check for every layer with a threshold.
    """

    def cell(thresh):
        return LIFNodes(n=1, thresh=thresh, rest=0.1, reset=0.1)

    nu = (0.1, 0.1)
    with pytest.raises(ValueError, match="signal_var='v'"):
        _network(rule, signal_n=1, source=cell(float("inf")), nu=nu)
    _network(rule, signal_n=1, source=cell(float("inf")), signal_var="v", nu=nu)
    _network(rule, signal_n=1, source=cell(1.0), nu=nu)


def test_a_subclass_uses_the_layer_in_its_own_way():
    """A subclass of ``PostPre`` with its own ``update`` may leave ``nu[0]`` at 0.

    Caught: the check of ``nu[0]`` for every subclass.
    """

    class Strengthening(M.PostPre):
        def update(self, **kwargs):
            c = self.connection
            self.add(c.pre("x"), c.post("s") * self.read_signal(), self.nu[1], 1.0)
            M.MCC_LearningRule.update(self, **kwargs)

    net = _network(Strengthening, signal_n=1, nu=(0.0, 0.1))
    before = _w(net)
    _run(net, _spikes(20), torch.ones(20, 1, 1))
    assert (_w(net) - before).max() > 1e-2


def test_the_layer_can_be_taken_away_and_given_back():
    """Without the layer ``nu[0]`` is the whole rate again."""
    x, signal = _spikes(20), _numbers(20, 1, 1)
    net = _network(M.PostPre, signal_n=1, nu=RATES)
    rule = net.connections[("in", "out")].update_rule
    layer, rule.signal = rule.signal, None
    plain = _network(M.PostPre, nu=RATES)
    _run(net, x, signal), _run(plain, x)
    assert torch.equal(_w(net), _w(plain))
    rule.signal = layer
    _run(net, x, signal), _run(plain, x)
    assert not torch.equal(_w(net), _w(plain))


# --- The cell -------------------------------------------------------------------------

B, TAU, W_CELL, A_PLUS = 0.15, 100.0, 0.015, 0.15
N_IN, N_OUT = 12, 9


def _watched(w_cell, device="cpu", batch=1, watched=True, rest=B):
    """Input and spiking neurons with STDP between them and among the spiking ones, and
    one cell that adds up the spikes of both layers with opposite signs."""
    net = Network(dt=1.0, batch_size=batch)
    traces = dict(traces=True, traces_additive=True, tc_trace=10.0, trace_scale=0.1)
    net.add_layer(Input(n=N_IN, **traces), "X")
    net.add_layer(
        LIFNodes(n=N_OUT, thresh=3.0, rest=0.0, reset=0.0, refrac=2, **traces), "Y"
    )
    options = {"nu": (A_PLUS, A_PLUS)}
    if watched:
        cell = LIFNodes(
            n=1, thresh=float("inf"), rest=rest, reset=rest, refrac=0, tc_decay=TAU
        )
        net.add_layer(cell, "cell")
        for name, sign in (("X", -1.0), ("Y", 1.0)):
            layer = net.layers[name]
            w = torch.full((layer.n, 1), sign * w_cell / TAU)
            net.add_connection(MCC_Connection(layer, cell, w=w), name, "cell")
        options = {"nu": (1.0, A_PLUS), "signal": cell, "signal_var": "v"}
    g = torch.Generator().manual_seed(4)
    for name, limits in (("X", [-3.0, 3.0]), ("Y", [0.0, 3.0])):
        layer, target = net.layers[name], net.layers["Y"]
        low = limits[0] / 3.0
        w = low + (1.0 - low) * torch.rand(layer.n, N_OUT, generator=g)
        weight = tf.Weight("w", w, range=limits, learning_rule=M.PostPre, **options)
        connection = MulticompartmentConnection(layer, target, "cpu", [weight])
        net.add_connection(connection, name, "Y")
    return net.to(device)


def _x(steps, batch=1, seed=7):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(steps, batch, N_IN, generator=g) < 0.15).float()


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("device", DEVICES)
def test_a_cell_that_controls_stdp_against_the_paper(device, batch):
    """A ``LIFNodes`` neuron that cannot spike follows eq. 7, one per sample, and both
    connections learn by eqs. 4 to 6 with its value as the depression rate. The reference
    gets only the spikes.

    Caught: the weight of a spike not divided by ``tau``; the sign of the input's
    connection. (With a batch only the cells are compared here: the weights are shared, see
    ``test_every_step_sample_and_target_neuron``.)
    """
    steps = 120
    net, x = _watched(W_CELL * 20, device, batch), _x(steps, batch).to(device)
    start = {n: _of(net, n) for n in "XY"}
    spikes, values, weights = {"X": [], "Y": []}, [], {"X": [], "Y": []}
    for t in range(steps):
        net.run({"X": x[t : t + 1]}, time=1)
        values.append(net.layers["cell"].v.flatten().tolist())
        for n in "XY":
            spikes[n].append(net.layers[n].s.reshape(batch, -1).cpu().numpy() * 1)
            weights[n].append(_of(net, n))
    spikes = {n: np.stack(s, 1) for n, s in spikes.items()}
    assert not net.layers["cell"].s.any()
    values = np.array(values)
    want = np.stack([_cell(spikes, k, steps) for k in range(batch)], 1)
    np.testing.assert_allclose(values, want, rtol=0, atol=2e-6)
    assert values.max() - values.min() > 0.05
    if batch > 1:
        assert np.abs(values[:, 0] - values[:, 1]).max() > 0.02
        return
    for n, limits in (("X", (-3.0, 3.0)), ("Y", (0.0, 3.0))):
        got = np.stack(weights[n])
        by_paper = _stdp(spikes[n][0], spikes["Y"][0], start[n], want[:, 0], limits)
        np.testing.assert_allclose(got, by_paper, rtol=0, atol=2e-5)
        assert np.abs(got[-1] - start[n]).max() > 0.02


def _cell(spikes, k, steps):
    # The value of the cell of sample ``k``. A connection delivers a spike in the step
    # after it, so the cell gets the spikes one step late.
    late = {n: np.zeros_like(s[k]) for n, s in spikes.items()}
    for n in late:
        late[n][1:] = spikes[n][k, :-1]
    how = dict(decay="exact", jump="w_over_tau")
    return cell_values(late["Y"], late["X"], W_CELL * 20, B, TAU, 1.0, B, **how)


def _stdp(source, target, start, depression, limits):
    # A trace jumps by its own scale, 0.1, and holds the spike of its own step.
    how = dict(decay="exact", trace_jump="a", same_step_pairs=True)
    plus = np.full(len(source), A_PLUS)
    trace = (0.1, 0.1, 10.0, 10.0, 1.0)
    return stdp_weights(source, target, start, depression, plus, *trace, *limits, **how)


def _of(net, name):
    return net.connections[(name, "Y")].w.detach().cpu().double().numpy().copy()


@pytest.mark.parametrize("device", DEVICES)
def test_a_cell_with_no_connection_weight_is_a_fixed_rate(device):
    """With ``w = 0`` the cell stays at ``b`` and the network is, bit for bit, the one
    with the fixed rate ``b``."""
    x = _x(300).to(device)
    watched, fixed = _watched(0.0, device), _watched(0.0, device, watched=False)
    for net in (watched, fixed):
        net.run({"X": x}, time=len(x))
    assert net.layers["Y"].x.any()
    for n in "XY":
        assert np.array_equal(_of(watched, n), _of(fixed, n))
        assert not np.array_equal(_of(fixed, n), _of(_watched(0.0), n))


@pytest.mark.parametrize("copied", ["copy", "pickle", "file"])
def test_a_copy_and_a_reset(copied, tmp_path):
    """A copy, or a network from a file, reads its own cell, and a reset brings the cell
    back to ``b``.

    Caught: the layer left out of the file.
    """
    x = _x(80)
    net = _watched(W_CELL * 20)
    if copied == "copy":
        twin = copy.deepcopy(net)
    elif copied == "pickle":
        twin = pickle.loads(pickle.dumps(net))
    else:
        net.save(str(tmp_path / "net.pt"))
        twin = load(str(tmp_path / "net.pt"))
    for one in (net, twin):
        one.run({"X": x}, time=80)
    assert np.array_equal(_of(net, "X"), _of(twin, "X"))
    assert float(net.layers["cell"].v) != pytest.approx(B, abs=1e-3)
    rule = twin.connections[("X", "Y")].update_rule
    assert rule.signal is twin.layers["cell"]
    net.reset_state_variables()
    assert float(net.layers["cell"].v) == pytest.approx(B)


def test_the_example_of_the_readme():
    """It runs as it is printed, the cell moves, and both connections learn."""
    text = README.read_text().split("### A cell that sets how strongly")[1]
    code = re.search(r"```python\n(.*?)```", text, re.S).group(1)
    code, run = code.split("network.run(")
    torch.manual_seed(0)
    names = {}
    exec(code, names)
    net = names["network"]
    assert float(net.layers["cell"].v) == pytest.approx(B)
    before = {n: net.connections[(n, "Y")].w.clone() for n in "XY"}
    exec("network.run(" + run, names)
    assert net.layers["Y"].x.any()
    assert abs(float(net.layers["cell"].v) - B) > 1e-3
    for n in "XY":
        assert not torch.equal(net.connections[(n, "Y")].w, before[n])
