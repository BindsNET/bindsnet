"""``MCC_learning.BTSP``: one plateau strengthens the inputs of the seconds around it.

Madar et al. (2025), *Nat. Neurosci.* 28:848, eqs. 11 and 16 to 18.
``btsp_reference.py`` was written from the paper alone, without a look at the rule. Each
docstring names the deliberate wrong changes that its test was seen to catch.
"""

import copy
import io
import math
import re
import warnings
from pathlib import Path

import btsp_reference as paper
import numpy as np
import pytest
import torch
from shape_reference import dense, local

from bindsnet.learning.MCC_learning import BTSP, Hebbian
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.shapes import Conv, Dense, Local
from bindsnet.network.shapes.base import change_count
from bindsnet.network.topology import MCC_Connection, MulticompartmentConnection
from bindsnet.network.topology_features import Weight


def _connection(
    w,
    nu=0.2,
    batch=1,
    dt=1.0,
    shapes=None,
    topology=None,
    plateaus=None,
    device="cpu",
    **options,
):
    """A connection between two layers, and a layer of plateaus, whose spikes the test
    sets itself."""
    source, target = shapes or ([w.shape[0]], [w.shape[1]])
    layers = [Input(shape=list(shape)) for shape in (source, target)]
    layers.append(Input(shape=list(target)) if plateaus is None else Input(n=plateaus))
    for layer in layers:
        layer.compute_decays(dt)
        layer.set_batch_size(batch)
        layer.to(device)
    weight = Weight("w", w, learning_rule=BTSP, nu=nu, signal=layers[2], **options)
    connection = MulticompartmentConnection(
        layers[0], layers[1], device, [weight], topology=topology
    )
    connection.dt = dt
    return connection


def _weights(connection):
    w = connection.w
    return (w.to_dense() if w.is_sparse else w).detach().clone()


def _step(connection, s_pre, plateau):
    connection.source.forward(s_pre)
    connection.update_rule.signal.forward(plateau)
    connection.update(learning=True)
    return _weights(connection)


def _spikes(steps, batch, shape, p, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(steps, batch, *shape, generator=g) < p).float()


# --- The formula ----------------------------------------------------------------------


@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("batch", [1, 3])
def test_against_the_paper(batch, dt):
    """Every weight after every step, against the loop. The time constants are short, so
    that both traces rise and fall many times.

    Caught: ``b`` left out, or on the wrong side; the two time constants exchanged;
    ``dt`` left out of either trace; a pair in the same step counted on both sides, or
    not at all.
    """
    w0 = torch.rand(6, 4, generator=torch.Generator().manual_seed(2)) + 0.1
    constants = {"gain_after": 1.3, "tc_pre": 40.0, "tc_plateau": 25.0}
    connection = _connection(w0.clone(), 0.24, batch, dt, **constants)
    s_pre = _spikes(300, batch, [6], 0.1, seed=0)
    plateau = _spikes(300, batch, [4], 0.03, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # plateaus in two steps in a row
        got = torch.stack([_step(connection, *x) for x in zip(s_pre, plateau)])
    want = paper.reference(
        s_pre.numpy(),
        plateau.numpy(),
        w0.double().numpy(),
        0.24,
        *constants.values(),
        dt,
        scale=True,
    )
    np.testing.assert_allclose(got.double(), want, rtol=2e-5, atol=1e-7)
    assert np.abs(want[-1] - want[0]).max() > 0.2


@pytest.mark.parametrize(
    "delay, growth",
    [
        (4000, 0.047197),
        (2000, 0.217248),
        (1000, 0.466098),
        (0, 1.0),
        (-1000, 0.258214),
        (-2000, 0.060613),
    ],
)
def test_one_pair(delay, growth):
    """One input spike, and a plateau ``delay`` ms later, with the paper's constants. A
    second weight whose source is silent is only scaled, so their ratio gives the
    growth. (A trace of 32 bits rounds at each of the 4,000 steps.)

    Caught: a time constant other than the paper's; ``b`` left out; a pair in the same
    step counted on both sides.
    """
    connection = _connection(torch.ones(2, 1), nu=1.0)
    silent, spike = torch.zeros(1, 2), torch.tensor([[1.0, 0.0]])
    for t in range(abs(delay) + 1):
        first, last = t == 0, t == abs(delay)
        s_pre = spike if (first if delay >= 0 else last) else silent
        plateau = torch.full((1, 1), float(last if delay >= 0 else first))
        w = _step(connection, s_pre, plateau)
    assert (w[0] / w[1]).item() - 1 == pytest.approx(growth, abs=1e-5)
    exact = paper.growth_of_one_pair(delay, 1.0, 1.1, 1310.0, 690.0)
    assert (w[0] / w[1]).item() - 1 == pytest.approx(exact, rel=1e-4)
    assert w.sum().item() == pytest.approx(2.0, rel=1e-6)


def test_the_size_of_a_plateau():
    """A plateau of 2 adds twice what one of 1 adds, to the inputs of the step and to
    those that come later.

    Caught: the size ignored; ``gain_after`` left out; a pair in the same step counted on
    both sides, or not at all.
    """
    growth = []
    for size in (1.0, 2.0):
        connection = _connection(torch.ones(3, 1), nu=0.1)
        _step(connection, torch.tensor([[1.0, 0.0, 0.0]]), torch.full((1, 1), size))
        w = _step(connection, torch.tensor([[0.0, 1.0, 0.0]]), torch.zeros(1, 1))
        growth.append(w[:2, 0] / w[2, 0] - 1)
    late = 0.11 * math.exp(-1 / 690)  # added after the first scaling, by 3 / 3.1
    expected = torch.tensor([0.1, late * 3.1 / 3])
    torch.testing.assert_close(growth[0], expected, rtol=1e-5, atol=0)
    expected = torch.tensor([0.2, 2 * late * 3.2 / 3])
    torch.testing.assert_close(growth[1], expected, rtol=1e-5, atol=0)


def test_your_own_reduction():
    """With ``torch.mean`` two equal samples count as one.

    Caught: the reduction ignored; the growth averaged over the samples whatever it is.
    """
    w0 = torch.rand(6, 4, generator=torch.Generator().manual_seed(2))
    one, two = _connection(w0.clone()), _connection(w0.clone(), batch=2)
    two.update_rule.reduction = torch.mean
    given = _connection(w0.clone(), batch=2, reduction=torch.mean)
    s_pre, plateau = _spikes(60, 1, [6], 0.2, 0), _spikes(60, 1, [4], 0.05, 1)
    for s, p in zip(s_pre, plateau * (torch.arange(60) % 2).view(-1, 1, 1)):
        want = _step(one, s, p)
        for connection in (two, given):
            got = _step(connection, s.expand(2, -1), p.expand(2, -1))
            torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-7)
    assert (want - w0).abs().max() > 0.1


def test_weights_scaled_once_for_all_samples():
    """Weights 1, 2 and 3. In the same step the first grows in one sample, by an input
    1,000 ms before the plateau, and the second in the other, by one 1,000 ms after it.

    Caught: the growth averaged over the samples; the plateaus of the first sample taken
    for all.
    """
    connection = _connection(torch.tensor([[1.0], [2.0], [3.0]]), 1.0, batch=2)
    for t in range(1001):
        s_pre, plateau = torch.zeros(2, 3), torch.zeros(2, 1)
        if t == 0:
            s_pre[0, 0] = plateau[1, 0] = 1
        if t == 1000:
            s_pre[1, 1] = plateau[0, 0] = 1
        w = _step(connection, s_pre, plateau)
    expected = torch.tensor([[1.308177], [2.014970], [2.676854]])
    torch.testing.assert_close(w, expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("batch", [1, 4])
def test_the_total_stays_over_a_long_run(batch):
    """10,000 steps of random input and plateaus: the weights of each target neuron add
    up to what they were at the start, and none is lost to 0 or grows above the total.

    Caught: no scaling; the total taken anew at every step; one total for all target
    neurons.
    """
    w0 = torch.tensor([[1.0, 0.5], [2.0, 0.1], [3.0, 0.0]])
    connection = _connection(w0.clone(), 0.7, batch)
    s_pre = _spikes(10_000, batch, [3], 0.02, seed=0)
    plateau = _spikes(10_000, batch, [2], 0.001, seed=1)
    for x in zip(s_pre, plateau):
        w = _step(connection, *x)
    total = w.double().sum(0)
    torch.testing.assert_close(total, w0.double().sum(0), rtol=5e-7, atol=0)
    assert (w > 0).all() and (w - w0).abs().max() > 0.1


def test_the_total_of_weights_of_64_bits():
    """It is kept in 64 bits as well.

    Caught: a total of 32 bits.
    """
    w0 = torch.rand(6, 4, generator=torch.Generator().manual_seed(2)).double()
    connection = _connection(w0.clone(), value_dtype=torch.float64)
    s_pre, plateau = _spikes(200, 1, [6], 0.2, 0), _spikes(200, 1, [4], 0.05, 1)
    for s, p in zip(s_pre, plateau * (torch.arange(200) % 2).view(-1, 1, 1)):
        w = _step(connection, s, p)
    assert w.dtype == torch.float64 and (w - w0).abs().max() > 0.1
    torch.testing.assert_close(w.sum(0), w0.sum(0), rtol=1e-14, atol=0)


def test_the_total_is_that_of_the_allowed_weights():
    """Weights that were set above their limit are cut to it before the total is read.

    Caught: the total read before the limits are applied.
    """
    connection = _connection(torch.ones(2, 1), range=[0.0, 2.0])
    connection.w.copy_(torch.tensor([[3.0], [1.0]]))
    w = _step(connection, torch.zeros(1, 2), torch.ones(1, 1))
    assert w.flatten().tolist() == [2.0, 1.0]


def test_weights_that_have_all_but_vanished():
    """Weights cut to next to nothing by hand cannot be scaled back to their total within
    the numbers of 32 bits: they stay finite.

    Caught: only a total of exactly 0 left alone.
    """
    connection = _connection(torch.ones(2, 1))
    on, off = torch.ones(1, 1), torch.zeros(1, 2)
    _step(connection, off, on)
    connection.w.copy_(torch.tensor([[1e-40], [0.0]]))
    assert _step(connection, off, torch.zeros(1, 1)).isfinite().all()


SHAPES = {
    "dense": ([7], [5], Dense, lambda: dense(7, 5)),
    "sparse": ([7], [5], Dense, lambda: dense(7, 5)),
    "masked": ([7], [5], Dense, lambda: dense(7, 5)),
    "local": (
        [2, 6],
        [2, 3],
        lambda: Local(kernel_size=2, stride=2, n_filters=2),
        lambda: local(2, [6], 2, [2], [2]),
    ),
}


@pytest.mark.parametrize("rates", ["one", "one per weight"])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("shape", SHAPES)
def test_every_connection_shape(shape, batch, rates):
    """The same formula with the sum over the synapses of each target neuron. Synapses
    that do not exist neither grow nor count in the total.

    Caught: the total of each source neuron; the bounds, which hold the synapses that do
    not exist, only after the scaling.
    """
    source, target, topology, synapses = SHAPES[shape]
    synapses = synapses()
    size = synapses.param_shape
    g = torch.Generator().manual_seed(3)
    exists = torch.rand(size, generator=g) < 0.6
    if shape in ("dense", "local"):
        exists = torch.ones(size, dtype=torch.bool)
    w = (0.5 + torch.rand(size, generator=g)) * exists
    nu = torch.tensor(0.1)
    if rates == "one per weight":
        nu = 0.1 * torch.rand(size, generator=g)
    options = {"sparse": True} if shape == "sparse" else {}
    if shape == "masked":
        options = {"range": [0.0, torch.where(exists, 100.0, 0.0)]}
    connection = _connection(
        w.clone(),
        (nu, nu),
        batch,
        shapes=(source, target),
        topology=topology(),
        tc_pre=30.0,
        tc_plateau=20.0,
        **options,
    )
    s_pre = _spikes(80, batch, source, 0.2, seed=0)
    plateau = _spikes(80, batch, target, 0.05, seed=1)
    w = start = w.double()
    ones = torch.ones(1, synapses.n_source)
    total = synapses.output(ones, start)
    p_pre = torch.zeros(batch, *source, dtype=torch.float64)
    p_plateau = torch.zeros(batch, *target, dtype=torch.float64)
    for t in range(80):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            got = _step(connection, s_pre[t], plateau[t])
        p_pre = p_pre * math.exp(-1 / 30) + s_pre[t]
        p_plateau = p_plateau * math.exp(-1 / 20)
        change = synapses.corr(p_pre, plateau[t])
        change += synapses.corr(s_pre[t], 1.1 * p_plateau)
        p_plateau = p_plateau + plateau[t]
        w = w + nu * change.sum(0) * exists
        factor = total / synapses.output(ones, w)  # one per target neuron
        w = w * synapses.corr(ones, factor)[0]
        torch.testing.assert_close(got.double(), w, rtol=2e-5, atol=1e-7)
    assert (w - start).abs().max() > 0.1


def test_sparse_sets_of_weights():
    """A set of sparse weights for each sample: each set keeps a total of its own, and the
    weights are those of two dense sets with a mask.

    Caught: one total for both sets.
    """
    w0 = torch.rand(2, 6, 4, generator=torch.Generator().manual_seed(2))
    w0 = w0 * (w0 > 0.3)
    w0[1] *= 3
    options = {"nu": 0.2, "batch": 2, "shapes": ([6], [4])}
    sparse = _connection(w0.clone(), sparse=True, **options)
    high = torch.where(w0 > 0, 100.0, 0.0)
    dense = _connection(w0.clone(), range=[0.0, high], **options)
    s_pre, plateau = _spikes(60, 2, [6], 0.2, 0), _spikes(60, 2, [4], 0.05, 1)
    for s, p in zip(s_pre, plateau * (torch.arange(60) % 2).view(-1, 1, 1)):
        got, want = _step(sparse, s, p), _step(dense, s, p)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(got.sum(1), w0.sum(1), rtol=1e-5, atol=0)
    assert (got - w0).abs().max() > 0.1


def test_one_plateau_neuron_for_all_targets():
    """A signal layer of one neuron gives its plateau to every target neuron.

    Caught: the one plateau given to the first target neuron only.
    """
    w0 = torch.rand(6, 4, generator=torch.Generator().manual_seed(2))
    one = _connection(w0.clone(), batch=2, plateaus=1)
    each = _connection(w0.clone(), batch=2)
    s_pre, plateau = _spikes(60, 2, [6], 0.2, 0), _spikes(60, 2, [1], 0.05, 1)
    for s, p in zip(s_pre, plateau):
        got, want = _step(one, s, p), _step(each, s, p.expand(-1, 4))
        assert torch.equal(got, want)
    assert not torch.equal(got, w0)


# --- What does not change -------------------------------------------------------------


def test_only_neurons_with_a_plateau_learn():
    """The weights of a neuron that never had a plateau keep every bit, and before the
    first plateau nothing is written to the weights at all.

    Caught: one total for all target neurons; weights written to before the first
    plateau.
    """
    w0 = torch.rand(50, 3, generator=torch.Generator().manual_seed(2))
    connection = _connection(w0.clone(), batch=2)
    s_pre = _spikes(300, 2, [50], 0.2, seed=0)
    none, plateau = torch.zeros(2, 3), torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    _step(connection, s_pre[0], none)
    count = change_count(connection.w)
    for t in range(1, 100):
        _step(connection, s_pre[t], none)
    assert change_count(connection.w) == count
    for t in range(100, 300):
        w = _step(connection, s_pre[t], plateau if t % 40 == 0 else none)
    assert torch.equal(w[:, [0, 2]], w0[:, [0, 2]])
    assert not torch.equal(w[:, 1], w0[:, 1])


def test_the_highest_weight_holds():
    """With an end to the range, growth above it is lost, and the total still holds.

    Caught: the bounds only before the scaling, or only after it.
    """
    w0 = torch.full((4, 1), 1.0)
    connection = _connection(w0.clone(), 5.0, range=[0.0, 1.5])
    for t in range(40):
        s_pre = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        w = _step(connection, s_pre, torch.full((1, 1), float(t % 5 == 4)))
        assert w.max() <= 1.5
        assert w.sum().item() == pytest.approx(4.0, rel=1e-6)
    assert w[0] > 1.4


# --- From one run to the next ---------------------------------------------------------


def _network(w, **options):
    net = Network(dt=1.0, batch_size=2)
    x, y = net.add_layer(Input(n=5), "x"), net.add_layer(LIFNodes(n=3), "y")
    plateau = net.add_layer(Input(n=3), "plateau")
    options = {"update_rule": BTSP, "signal": plateau, "nu": 0.2, **options}
    net.add_connection(MCC_Connection(x, y, w=w.clone(), **options))
    return net


def _run(net, first, last):
    x, plateau = _spikes(120, 2, [5], 0.2, seed=0), torch.zeros(120, 2, 3)
    plateau[60, 0, 1] = plateau[75, 1, 2] = plateau[100, 0, 0] = 1
    net.run({"x": x[first:last], "plateau": plateau[first:last]}, time=last - first)
    return net.connections["x", "y"].w.detach().clone()


@pytest.mark.parametrize("stop", [40, 70, 90])
def test_a_run_goes_on_from_a_state_dict(stop):
    """A run is saved between an input and its plateau, or between a plateau and later
    input, and goes on in a new network: the same bits as without the stop. The new
    network was built with other weights and has learned, so the total has to come from
    the file.

    Caught: either trace, or the total, left out of the file.
    """
    w0 = torch.rand(5, 3, generator=torch.Generator().manual_seed(2))
    want = _run(_network(w0), 0, 120)
    net = _network(w0)
    _run(net, 0, stop)
    file = io.BytesIO()
    torch.save(net.state_dict(), file)
    file.seek(0)
    new = _network(torch.ones(5, 3))
    _run(new, 0, 120)
    new.load_state_dict(torch.load(file))
    assert torch.equal(_run(new, stop, 120), want)
    assert not torch.equal(want, w0)


def test_a_file_from_before_the_first_step():
    """It holds no total, so that of the loaded weights counts.

    Caught: the total of the network that loads the file kept.
    """
    w0 = torch.rand(5, 3, generator=torch.Generator().manual_seed(2))
    state = copy.deepcopy(_network(w0).state_dict())
    net = _network(torch.ones(5, 3))
    _run(net, 0, 120)
    net.load_state_dict(state)
    assert torch.equal(_run(net, 0, 120), _run(_network(w0), 0, 120))


def test_a_reset_clears_the_traces_and_not_the_total():
    """After a reset a plateau finds no input. The total is still that of the first
    step.

    Caught: a reset that clears nothing; one that clears the total too.
    """
    w0 = torch.rand(5, 3, generator=torch.Generator().manual_seed(2))
    net = _network(w0)
    learned = _run(net, 0, 120)
    net.reset_state_variables()
    rule = net.connections["x", "y"].update_rule
    x, plateau = torch.zeros(3, 2, 5), torch.zeros(3, 2, 3)
    plateau[1] = 1
    net.run({"x": x, "plateau": plateau}, time=3)
    now = net.connections["x", "y"].w
    torch.testing.assert_close(now, learned, rtol=3e-7, atol=0)
    now.mul_(2.0)  # the first step has said what the total is
    net.reset_state_variables()
    net.run({"x": x, "plateau": plateau}, time=3)
    torch.testing.assert_close(now, learned, rtol=1e-6, atol=0)
    rule.total = None  # and now it is what the weights are
    now.mul_(2.0)
    net.run({"x": x, "plateau": plateau}, time=3)
    torch.testing.assert_close(now, 2 * learned, rtol=1e-6, atol=0)


@pytest.mark.parametrize("stop", [40, 70])
def test_a_run_that_starts_in_inference_mode(stop):
    """What the rule remembers outlives that mode: a later run and a reset can write into
    it. The mode ends before the first plateau, and between two.

    Caught: either trace made in that mode ("Inplace update to inference tensor").
    """
    w0 = torch.rand(5, 3, generator=torch.Generator().manual_seed(2))
    net = _network(w0)
    with torch.inference_mode():
        _run(net, 0, stop)
    assert torch.equal(_run(net, stop, 120), _run(_network(w0), 0, 120))
    net.reset_state_variables()
    _run(net, 0, 120)


def test_another_batch_size():
    """The traces of one batch say nothing about the next: they start afresh.

    Caught: the input trace of the first sample kept.
    """
    w0 = torch.rand(5, 3, generator=torch.Generator().manual_seed(2))
    connection = _connection(w0.clone(), batch=2)
    plateau = torch.ones(1, 3)
    _step(connection, torch.ones(2, 5), torch.zeros(2, 3))
    for layer in (connection.source, connection.target, connection.update_rule.signal):
        layer.set_batch_size(1)
    assert torch.equal(_step(connection, torch.zeros(1, 5), plateau), w0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_move_between_two_plateaus():
    """The network goes to the GPU after a step with a plateau, and learns on."""
    w0 = torch.rand(5, 3, generator=torch.Generator().manual_seed(2))
    want, net = _run(_network(w0), 0, 120), _network(w0)
    _run(net, 0, 61)
    net.to("cuda")
    x, plateau = _spikes(120, 2, [5], 0.2, seed=0), torch.zeros(120, 2, 3)
    plateau[75, 1, 2] = plateau[100, 0, 0] = 1
    net.run({"x": x[61:].cuda(), "plateau": plateau[61:].cuda()}, time=59)
    got = net.connections["x", "y"].w.cpu()
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("shape", ["dense", "sparse"])
def test_on_a_gpu(shape):
    """The same weights as on the CPU, up to rounding."""
    w0 = torch.rand(30, 8, generator=torch.Generator().manual_seed(2))
    w0 = w0 * (w0 > 0.4)
    s_pre, plateau = _spikes(200, 4, [30], 0.1, 0), _spikes(200, 4, [8], 0.004, 1)
    got = []
    for device in ("cpu", "cuda"):
        connection = _connection(
            w0.to(device, copy=True), batch=4, device=device, sparse=shape == "sparse"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for x in zip(s_pre.to(device), plateau.to(device)):
                w = _step(connection, *x)
        got.append(w.cpu())
    torch.testing.assert_close(*got, rtol=1e-5, atol=1e-7)
    assert (got[0] - w0).abs().max() > 0.1


# --- Wrong use ------------------------------------------------------------------------


def test_a_long_plateau_warns_once():
    """A plateau held for several steps counts several times, and the rule says so. Two
    plateaus with a step between them, or in two neurons, are fine.

    Caught: a warning about plateaus of two neurons; one at every step; none; a plateau
    remembered over a step without one; the spikes of the layer kept without a copy.
    """
    connection = _connection(torch.ones(2, 2))
    s, off = torch.ones(1, 2), torch.zeros(1, 2)
    left, right = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for plateau in (left, off, left, right, off):
            _step(connection, s, plateau)
    with pytest.warns(UserWarning, match="two steps in a row"):
        _step(connection, s, left)
        _step(connection, s, left)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _step(connection, s, left)
    # A layer may write its next spikes into the tensor of the last ones.
    connection, held = _connection(torch.ones(2, 2)), left.clone()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _step(connection, s, held)
        _step(connection, s, held.copy_(right))


@pytest.mark.parametrize(
    "options, message",
    [
        ({"norm": 3.0}, "leave out norm"),
        ({"decay": 0.1}, "leave out decay"),
        ({"range": [0.1, 1.0]}, "lower limit above 0"),
        ({"range": [torch.tensor([[0.0], [0.1]]), 1.0]}, "lower limit above 0"),
        ({"nu": None}, "needs a learning rate"),
        ({"nu": -0.1}, "rates of 0 or more"),
        ({"nu": (0.1, -0.1)}, "rates of 0 or more"),
        ({"gain_after": -1.0}, "gain_after takes a finite number of 0"),
        ({"gain_after": math.inf}, "gain_after takes a finite number of 0"),
        ({"tc_pre": 0.0}, "tc_pre takes a time constant above 0"),
        ({"tc_plateau": -1.0}, "tc_plateau takes a time constant above 0"),
        ({"plateaus": 2}, "one per target neuron"),
    ],
)
def test_what_the_rule_refuses(options, message):
    """Options that contradict a constant total, and values without a meaning.

    Caught: each of these checks left out.
    """
    with pytest.raises(ValueError, match=message):
        _connection(torch.ones(2, 3), **options)


def test_the_same_settings_later():
    """What the constructor refuses is refused as well when it is set later: at once for
    the rates, at the next plateau for the rest.

    Caught: each of these checks left out; ``norm`` and the weights checked only at the
    start.
    """
    net = _network(torch.ones(5, 3))
    connection = net.connections["x", "y"]
    rule, weight = connection.update_rule, connection.pipeline[0]
    _run(net, 0, 70)
    with pytest.raises(ValueError, match="no factor below 0"):
        net.scale_learning_rates((0.5, -1.0))
    with pytest.raises(ValueError, match="rates of 0 or more"):
        rule.nu = -0.24
    assert rule.nu.tolist() == pytest.approx([0.2, 0.2])
    weight.norm = 7.0
    with pytest.raises(ValueError, match="leave out norm"):
        _run(net, 70, 120)
    weight.norm = None
    connection.w[0, 2] = -1.0
    with pytest.raises(ValueError, match="weights of 0 or more"):
        _run(net, 70, 120)


def test_a_refused_factor_changes_no_rate():
    """``Network.scale_learning_rates`` with a factor that this rule refuses leaves the
    rates of the connection before it as they were.

    Caught: the rates of the first connection changed before the second refuses.
    """
    net = Network()
    for name in ("x", "y", "plateau"):
        net.add_layer(Input(n=2, traces=True), name)
    x, y, plateau = net.layers.values()
    w = torch.ones(2, 2)
    first = MCC_Connection(x, y, w=w.clone(), nu=0.1, update_rule=Hebbian)
    options = dict(nu=0.2, update_rule=BTSP, signal=plateau)
    net.add_connection(first, "x", "y")
    net.add_connection(MCC_Connection(y, x, w=w.clone(), **options), "y", "x")
    with pytest.raises(ValueError, match="no factor below 0"):
        net.scale_learning_rates(-1.0)
    assert first.update_rule.nu.tolist() == pytest.approx([0.1, 0.1])
    net.scale_learning_rates(0.5)
    assert first.update_rule.nu.tolist() == pytest.approx([0.05, 0.05])


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_plateaus_that_are_no_plateaus(bad):
    """A signal below 0, such as a voltage, would weaken the weights or turn them around,
    and one nan would stay in them.

    Caught: each of the three accepted.
    """
    w0 = torch.ones(2, 2)
    connection = _connection(w0.clone())
    with pytest.raises(ValueError, match="finite numbers of 0 or more as plateaus"):
        _step(connection, torch.ones(1, 2), torch.tensor([[1.0, bad]]))
    assert torch.equal(_weights(connection), w0)


def test_a_neuron_without_weights():
    """It has a total of 0, so its weights stay 0, with a plateau and without one, while
    its neighbours learn. If that holds for every neuron, the rule says so.

    Caught: a division by the total of 0; a start with all weights 0 accepted.
    """
    w0 = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    connection = _connection(w0.clone())
    for plateau in ([1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0]):
        w = _step(connection, torch.tensor([[1.0, 0.0]]), torch.tensor([plateau]))
        assert torch.equal(w[:, 1:], w0[:, 1:])
    assert w[0, 0] > 1.1
    with pytest.raises(ValueError, match="nothing could be learned"):
        _step(_connection(torch.zeros(2, 3)), torch.ones(1, 2), torch.zeros(1, 3))


def test_weights_and_shapes_it_refuses():
    """Weights below 0, a convolution, and a rule without its layer.

    Caught: the first two checks left out.
    """
    for sparse in (False, True):
        connection = _connection(torch.tensor([[1.0], [-0.1]]), sparse=sparse)
        with pytest.raises(ValueError, match="weights of 0 or more"):
            _step(connection, torch.ones(1, 2), torch.zeros(1, 1))
    with pytest.raises(ValueError, match="target neurons may share a weight"):
        _connection(torch.ones(1, 1, 2), shapes=([1, 4], [1, 3]), topology=Conv(2))
    connection = _connection(torch.ones(2, 1))
    connection.update_rule.signal = None
    with pytest.raises(RuntimeError, match="give it a layer with signal="):
        connection.update(learning=True)


def test_the_example_of_the_readme():
    """The example in bindsnet/learning/README.md runs and gives the numbers it says."""
    readme = Path(__file__).parents[2] / "bindsnet" / "learning" / "README.md"
    section = readme.read_text().split("## Plateaus")[1].split("\n## ")[0]
    (code,) = re.findall(r"```python\n(.*?)```", section, flags=re.S)
    names = {}
    exec(code, names)
    (printed,) = re.findall(r"print\(connection.w\[:, 0\]\)  # (.*)", code)
    w = names["connection"].w[:, 0]
    printed = torch.tensor([float(x) for x in printed.split(", ")])
    torch.testing.assert_close(w, printed, rtol=0, atol=6e-5)
    want = torch.ones(3)
    for i, growth in ((0, 0.466098), (1, 0.258214)):  # scaled after each
        want[i] += 0.24 * growth
        want *= 3 / want.sum()
    torch.testing.assert_close(w, want, rtol=0, atol=1e-5)
