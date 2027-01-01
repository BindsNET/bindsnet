"""``MCC_learning.TripletSTDP``: Pfister & Gerstner (2006), *J. Neurosci.* 26:9673, eqs. 1
to 4. ``triplet_reference.py`` holds the paper's rule as sums over spike times, its Tables 1
and 2 (data) and its Tables 3 and 4 (fits). Each docstring names the deliberate wrong changes that its
test was seen to catch.
"""

import copy
import math
import re
from pathlib import Path

import pytest
import torch
import triplet_reference as paper
from shape_reference import conv, dense, local

from bindsnet.learning import MCC_learning
from bindsnet.learning.MCC_learning import PostPre, TripletSTDP
from bindsnet.network import Network, load
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.shapes import Conv, Dense, Local
from bindsnet.network.topology import MCC_Connection, MulticompartmentConnection
from bindsnet.network.topology_features import Weight

# Amplitudes and time constants that differ from each other, so that none can stand in for
# another: A2+, A3+, A2-, A3-, tau_x, tau_y; then tau+ and tau-.
FIT = (4e-3, 9e-3, 3e-3, 7e-3, 60.0, 25.0)
TAUS = (16.8, 33.7)


def _options(fit):
    names = ("a2_plus", "a3_plus", "a2_minus", "a3_minus", "tc_x", "tc_y")
    return dict(zip(names, fit))


def _connection(w, source, target, fit=FIT, batch=1, dt=1.0, adds=True, **options):
    """A connection between two layers whose spikes the test sets itself."""
    pair = []
    for shape, tau in zip((source, target), TAUS):
        layer = Input(
            shape=list(shape), traces=True, traces_additive=adds, tc_trace=tau
        )
        layer.compute_decays(dt)
        layer.set_batch_size(batch)
        pair.append(layer)
    options = {"learning_rule": TripletSTDP, "range": [-9.0, 9.0], **options}
    topology = options.pop("topology", None)
    if options["learning_rule"] is TripletSTDP:
        options = {"nu": 1.0, **_options(fit), **options}
    weight = Weight("w", w, **options)
    connection = MulticompartmentConnection(*pair, "cpu", [weight], topology=topology)
    connection.dt = dt
    return connection


def _step(connection, s_pre, s_post):
    connection.source.forward(s_pre)
    connection.target.forward(s_post)
    connection.update(learning=True)
    w = connection.w
    return (w.to_dense() if w.is_sparse else w).detach().clone()


def _spikes(steps, batch, shape, p=0.2, seed=None):
    g = None if seed is None else torch.Generator().manual_seed(seed)
    return (torch.rand(steps, batch, *shape, generator=g) < p).float()


def _times(spikes, dt):
    """The spike times of every sample and neuron, from ``[steps, batch, *shape]``."""
    spikes = spikes.flatten(2)
    return [
        [
            (spikes[:, b, i].nonzero().flatten() * dt).tolist()
            for i in range(spikes.shape[2])
        ]
        for b in range(spikes.shape[1])
    ]


# --- The formula ----------------------------------------------------------------------

SHAPES = {
    "dense": ([5], [4], Dense, lambda: dense(5, 4)),
    "sparse": ([5], [4], Dense, lambda: dense(5, 4)),
    "local": (
        [2, 6],
        [2, 3],
        lambda: Local(kernel_size=2, stride=2, n_filters=2),
        lambda: local(2, [6], 2, [2], [2]),
    ),
    "conv": (
        [2, 6],
        [3, 5],
        lambda: Conv(2),
        lambda: conv(2, [6], 3, [2], [1], [0], [1]),
    ),
}


@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("adds", [True, False], ids=["all", "nearest"])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("shape", SHAPES)
def test_against_the_sums_over_spike_times(shape, batch, adds, dt):
    """The weights after 60 steps, on every shape, one rate per weight included, against
    the sum over all spikes of all synapses that share a weight.

    Caught: a slow trace that holds the spike itself, does not decay, decays too late or
    without ``dt``; the two time constants, the amplitudes or the rates swapped; one slow
    trace for both sides, or that of the first sample for all; traces that add up, or do
    not, against what the layers do.
    """
    source, target, topology, synapses = SHAPES[shape]
    synapses = synapses()
    size = synapses.param_shape
    g = torch.Generator().manual_seed(3)
    stored = (torch.rand(size, generator=g) < 0.5) | (shape != "sparse")
    w = (0.5 + torch.rand(size, generator=g)) * stored
    scale = 0.1 if adds else 1.0
    nu = tuple(scale * (1 + torch.rand(size, generator=g)) for _ in range(2))
    connection = _connection(
        w.clone(),
        source,
        target,
        batch=batch,
        dt=dt,
        adds=adds,
        nu=nu,
        topology=topology(),
        sparse=shape == "sparse",
    )
    s_pre = _spikes(60, batch, source, seed=0)
    s_post = _spikes(60, batch, target, 0.15, seed=1)
    for t in range(60):
        got = _step(connection, s_pre[t], s_post[t])
    before, after = _times(s_pre, dt), _times(s_post, dt)
    down, up = torch.zeros(2, w.numel(), dtype=torch.float64)
    a2_plus, a3_plus, a2_minus, a3_minus, *slow = FIT
    lists = synapses.source, synapses.target, synapses.weight
    for i, j, k in zip(*(x.tolist() for x in lists)):
        for b in range(batch):
            trains = before[b][i], after[b][j]
            only = (0.0, 0.0, a2_minus, a3_minus, *slow)
            down[k] += paper.change(*trains, only, *TAUS, nearest=not adds)
            only = (a2_plus, a3_plus, 0.0, 0.0, *slow)
            up[k] += paper.change(*trains, only, *TAUS, nearest=not adds)
    want = w + (nu[0] * down.view(size) + nu[1] * up.view(size)) * stored
    torch.testing.assert_close(got.double(), want, rtol=0, atol=2e-5)
    assert (want - w).abs().max() > 0.05
    assert down.max() < 0 < up.min() or shape == "sparse"


@pytest.mark.parametrize("which", paper.CORTEX_FITS, ids=" ".join)
def test_the_errors_of_the_paper(which):
    """The error of the fit to ten pairing experiments in visual cortex, with the parameters
    of Table 3. One pair of neurons for each experiment, all in one network. The rest, up to
    0.0021, the rounding of the printed parameters allows.

    Caught: what the test above catches, but for ``dt``, swapped rates and samples; the
    data as Table 1 rounds them, in all four fits.
    """
    fit, drawn = paper.CORTEX_FITS[which], paper.CORTEX_FITS[which][6]
    trains = rows = paper.protocols()
    # At 0.1 Hz nothing is left of one pair when the next one comes, 10 s later.
    trains = [
        ([a[0]], [b[0]]) if len(a) > 1 and a[1] - a[0] > 5000 else (a, b)
        for a, b, *_ in trains
    ]
    steps = 1 + max(int(x[-1]) for pair in trains for x in pair)
    spikes = torch.zeros(2, steps, 1, 10)
    for i, pair in enumerate(trains):
        for side, times in enumerate(pair):
            spikes[side, times, 0, i] = 1
    adds = which[0] == "all"
    connection = _connection(torch.zeros(10, 10), [10], [10], fit[:6], adds=adds)
    for t in range(steps):
        got = _step(connection, spikes[0, t], spikes[1, t])
    changes = [
        c * (60 if len(pair[0]) == 1 else 1)
        for c, pair in zip(got.diagonal().tolist(), trains)
    ]
    assert paper.fit_error(changes, rows) == pytest.approx(drawn, abs=0.003)
    nearest = not adds
    want = [paper.change(*pair, fit, *TAUS, nearest) for pair in trains]
    assert got.diagonal().tolist() == pytest.approx(want, abs=2e-5)


@pytest.mark.parametrize("which", paper.HIPPOCAMPUS_FITS, ids=" ".join)
def test_the_errors_for_hippocampus(which):
    """The error of the fit to 13 experiments with pairs, triplets and quadruplets of spikes
    in cultures of hippocampus, with the parameters of Table 4. With the reference, because
    the times ask for steps of 0.1 ms over a minute; the tests above hold the rule to the
    reference. The rest, up to 0.018, the rounding of the printed parameters allows.

    Caught: 0.21 +- 0.04 read as a pairing; the sign of a quadruplet's ``T``; source and
    target swapped in any triplet; the spikes of the other version; the data as Table 2
    rounds them, in all four fits.
    """
    *fit, drawn = paper.HIPPOCAMPUS_FITS[which]
    rows, nearest = paper.culture_protocols(), which[0] == "nearest"
    changes = [paper.change(a, b, fit, *TAUS, nearest) for a, b, *_ in rows]
    assert paper.fit_error(changes, rows) == pytest.approx(drawn, abs=0.02)


@pytest.mark.parametrize("nearest", [False, True], ids=["all", "nearest"])
def test_a_rule_of_pairs_fits_badly(nearest):
    """What the README says: with the same time constants the best amplitudes of a rule of
    pairs have an error above 7, where the four fits of the triplet rule have 0.23 to 0.34.
    Two experiments alone it can match, the two of the example among them. The errors are
    those of the paper's Figure 6, for both preparations.

    Caught: an experiment given to the wrong order of the spikes; the data as Table 1 rounds
    them (nearest) and as Table 2 rounds them.
    """

    def best(rows):
        # Least squares: the change is linear in the two amplitudes.
        a, y = [], []
        for source, target, mean, error in rows:
            pair = [
                paper.change(source, target, fit, *TAUS, nearest) / error
                for fit in (
                    (1.0, 0.0, 0.0, 0.0, 1.0, 1.0),
                    (0.0, 0.0, 1.0, 0.0, 1.0, 1.0),
                )
            ]
            a.append(pair)
            y.append([mean / error])
        a, y = (torch.tensor(x, dtype=torch.float64) for x in (a, y))
        return (a @ torch.linalg.lstsq(a, y).solution - y).square().mean().item()

    rows = paper.protocols()
    want = paper.PAIR_ERRORS
    assert best(rows) == pytest.approx(want["cortex"][nearest], abs=0.015)
    assert best([rows[6], rows[9]]) < 1e-9
    rows = paper.culture_protocols()
    assert best(rows) == pytest.approx(want["hippocampus"][nearest], abs=0.015)


@pytest.mark.parametrize("reduction", [torch.sum, torch.mean, torch.amax])
@pytest.mark.parametrize("adds", [True, False], ids=["all", "nearest"])
def test_without_the_triplet_terms_it_is_postpre(adds, reduction):
    """With ``nu`` in the place of the amplitudes, with limits that some weights meet, a
    decay of the weights, and every way to put the samples of a batch together.

    Caught: the wrong sign at source spikes; no limits; limits and decay applied twice; the
    given ``reduction`` not used.
    """
    w = 0.31 + 0.38 * torch.rand(6, 5, generator=torch.Generator().manual_seed(2))
    options = {"range": [0.3, 0.7], "batch": 2, "adds": adds}
    options.update(reduction=reduction, decay=1e-3)
    triplet = _connection(w.clone(), [6], [5], (0.02, 0.0, 0.01, 0.0), **options)
    rule = {"learning_rule": PostPre, "nu": (0.01, 0.02)}
    pairs = _connection(w.clone(), [6], [5], **options, **rule)
    s_pre, s_post = _spikes(40, 2, [6], seed=0), _spikes(40, 2, [5], seed=1)
    for t in range(40):
        a, b = (_step(c, s_pre[t], s_post[t]) for c in (triplet, pairs))
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
        assert 0.3 - 1e-7 <= a.min() and a.max() <= 0.7 + 1e-7
    assert ((a > 0.31) & (a < 0.69) & ((a - w).abs() > 0.01)).any()
    assert triplet.update_rule.slow_pre is None is triplet.update_rule.slow_post


def test_what_a_spike_adds_to_the_slow_traces():
    """1, whatever the ``trace_scale`` of the layers and the number that stands for a spike
    in the nearest version. The README says so.

    Caught: slow traces with the ``trace_scale`` of the layer; only a 1 counts as a spike.
    """
    for adds, spike in ((True, 1.0), (False, 1.0), (False, 0.5)):
        c = _connection(torch.zeros(1, 1), [1], [1], adds=adds)
        for layer in (c.source, c.target):
            layer.trace_scale = torch.tensor(0.1)
        _step(c, torch.full((1, 1), spike), torch.full((1, 1), spike))
        rule = c.update_rule
        assert rule.slow_pre.item() == rule.slow_post.item() == 1.0


def test_drift_of_independent_spikes():
    """Equation 6: the mean change per second for Poisson spikes of two rates grows with
    the square of the rate of the side that a triplet has two spikes of. In steps of ``dt``
    the mean of a trace that holds the spike of its own step is ``rate dt / (1 - exp(-dt /
    tau))``, and just before that spike ``exp(-dt / tau)`` of it.

    2,500 pairs of neurons for 4 seconds; the difference to the mean has to be within four
    standard errors.

    Caught: a slow trace that holds the spike itself or does not decay; no slow trace.
    """
    a2_plus, a3_plus, a2_minus, a3_minus, tau_x, tau_y = FIT
    p, q, steps, skip = 0.03, 0.05, 4000, 600  # 30 and 50 Hz
    connection = _connection(torch.zeros(50, 50), [50], [50], range=[-1e4, 1e4])
    s_pre, s_post = _spikes(steps, 1, [50], p, 0), _spikes(steps, 1, [50], q, 1)
    for t in range(steps):
        w = _step(connection, s_pre[t], s_post[t])
        if t == skip - 1:
            start = w  # the traces have reached their mean
    r1, o1 = (r / (1 - math.exp(-1 / tau)) for r, tau in zip((p, q), TAUS))
    r2, o2 = (r / math.expm1(1 / tau) for r, tau in ((p, tau_x), (q, tau_y)))
    up, down = q * r1 * (a2_plus + a3_plus * o2), p * o1 * (a2_minus + a3_minus * r2)
    drift = (w - start) / (steps - skip)
    rows = drift.mean(1)  # the pairs of one source neuron are not independent
    error = math.hypot(*(x.std() / math.sqrt(50) for x in (drift.mean(0), rows)))
    assert abs(drift.mean() - (up - down)) < 4 * error
    assert error < 0.1 * min(up, down, abs(up - down))


# --- What it remembers ----------------------------------------------------------------


def _network(**options):
    net = Network()
    source = Input(n=6, traces=True, traces_additive=True, tc_trace=16.8)
    target = LIFNodes(
        n=4, thresh=-60.0, traces=True, traces_additive=True, tc_trace=33.7
    )
    net.add_layer(source, "X")
    net.add_layer(target, "Y")
    w = 3.0 * torch.ones(6, 4)
    options = {"nu": 0.1, **_options(FIT), "wmin": 0.0, "wmax": 9.0, **options}
    c = MCC_Connection(source, target, w=w, update_rule=TripletSTDP, **options)
    net.add_connection(c, "X", "Y")
    return net, c


@pytest.mark.parametrize("how", ["state_dict", "copy", "file"])
def test_goes_on_where_it_stopped(how, tmp_path):
    """The slow traces are saved: a run in two parts ends with the same weights.

    Caught: either of the two left out of ``state``.
    """
    x = _spikes(80, 1, [6], 0.4, seed=0)
    (whole, c), (first, _) = _network(), _network()
    whole.run({"X": x}, time=80)
    first.run({"X": x[:40]}, time=40)
    assert (first.connections["X", "Y"].update_rule.slow_post > 0).any()
    if how == "state_dict":
        rest, _ = _network()
        rest.load_state_dict(first.state_dict())
    elif how == "copy":
        rest = copy.deepcopy(first)
    else:
        first.save(str(tmp_path / "net.pt"))
        rest = load(str(tmp_path / "net.pt"))
    rest.run({"X": x[40:]}, time=40)
    assert torch.equal(rest.connections["X", "Y"].w, c.w)
    assert ((c.w > 0) & (c.w < 9) & (c.w != 3.0)).all()  # no limit was met


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_on_a_gpu():
    """The same network gives the same weights, and goes on there after a move."""
    x = _spikes(80, 1, [6], 0.4, seed=0)
    (here, c), (there, d) = _network(), _network()
    for net, move in ((here, False), (there, True)):
        net.run({"X": x[:40]}, time=40)
        if move:
            net.to("cuda")
            net.run({"X": x[40:].cuda()}, time=40)
        else:
            net.run({"X": x[40:]}, time=40)
    assert d.w.is_cuda
    torch.testing.assert_close(d.w.cpu(), c.w, rtol=0, atol=1e-5)


def test_a_reset_and_another_batch_size():
    """After a reset the slow traces start at 0, for any number of samples.

    Caught: a trace that keeps the size of the first batch.
    """
    x = _spikes(40, 1, [6], 0.4, seed=0)
    (net, c), (fresh, d) = _network(), _network()
    net.run({"X": x}, time=40)
    net.reset_state_variables()
    c.w.fill_(3.0)
    for one in (net, fresh):
        one.run({"X": x}, time=40)
    assert torch.equal(c.w, d.w)
    net.reset_state_variables()
    net.run({"X": x.expand(40, 3, 6)}, time=40)
    assert c.update_rule.slow_pre.shape == (3, 6)


def test_a_run_that_starts_in_inference_mode():
    """The slow traces outlive that mode: a later run and a reset can write into them.

    Caught: traces made in that mode ("Inplace update to inference tensor").
    """
    x = _spikes(40, 1, [6], 0.4, seed=0)
    (net, c), (plain, d) = _network(), _network()
    with torch.inference_mode():
        net.run({"X": x[:20]}, time=20)
    net.run({"X": x[20:]}, time=20)
    plain.run({"X": x}, time=40)
    assert torch.equal(c.w, d.w)
    net.reset_state_variables()
    net.run({"X": x}, time=40)


def test_a_pause_in_learning():
    """While learning is off the slow traces stand still; after a reset the rule starts
    afresh. The README says so.

    Caught: a reset that leaves the slow traces.
    """
    x = _spikes(40, 1, [6], 0.4, seed=0)
    (net, c), (fresh, d) = _network(), _network()
    net.run({"X": x}, time=40)
    before = c.update_rule.slow_pre.clone(), c.update_rule.slow_post.clone()
    net.learning = False
    net.run({"X": x}, time=40)
    net.learning = True
    after = c.update_rule.slow_pre, c.update_rule.slow_post
    assert all(torch.equal(a, b) and a.any() for a, b in zip(after, before))
    net.reset_state_variables()
    c.w.fill_(3.0)
    for one in (net, fresh):
        one.run({"X": x}, time=40)
    assert torch.equal(c.w, d.w)


@pytest.mark.parametrize("adds", [True, False], ids=["all", "nearest"])
def test_a_gradient_goes_through_the_rule(adds):
    """Spikes that ask for a gradient get the one of the plain formula.

    Caught: a slow trace changed in place after autograd saw it, or written with ``out=``.
    """
    w = 0.2 * torch.rand(5, 4, generator=torch.Generator().manual_seed(2))
    c = _connection(w.clone(), [5], [4], adds=adds)
    spikes = [_spikes(12, 1, [n], 0.4, seed=n).requires_grad_() for n in (5, 4)]
    for pair in zip(*spikes):
        c.source.forward(pair[0])
        c.target.forward(pair[1])
        c.update(learning=True)
    got = torch.autograd.grad(c.w.sum(), spikes)

    a2, a3 = (FIT[2], FIT[0]), (FIT[3], FIT[1])
    fast, slow = [torch.zeros(1, 5), torch.zeros(1, 4)], [torch.zeros(1, 5), 0]
    slow[1] = torch.zeros(1, 4)
    take = (lambda x, s: x + s) if adds else (lambda x, s: x.masked_fill(s != 0, 1.0))
    for pair in zip(*spikes):
        change = []
        for i, s in enumerate(pair):
            fast[i] = take(fast[i] * math.exp(-1 / TAUS[i]), s)
            slow[i] = slow[i] * math.exp(-1 / FIT[4 + i])
            change.append(s * (a2[i] + a3[i] * slow[i]))
            slow[i] = take(slow[i], s)
        w = w - change[0].t() @ fast[1] + fast[0].t() @ change[1]
    for a, b in zip(got, torch.autograd.grad(w.sum(), spikes)):
        assert b.any()
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)


@pytest.mark.parametrize("shape", ["conv", "local"])
def test_no_more_memory_than_a_weight_per_sample(shape):
    """A shape that writes out the change of every sample gets one term after the other:
    both at once would need twice the memory.

    Caught: one product for every shape.
    """
    source, target, make, _ = SHAPES[shape]
    c = _connection(None, source, target, batch=3, topology=make())
    seen, corr = [], c.topology.corr
    c.topology.corr = lambda pre, *rest: seen.append(len(pre)) or corr(pre, *rest)
    for step in range(3):
        _step(c, _spikes(1, 3, source, 0.5)[0], _spikes(1, 3, target, 0.5)[0])
    assert seen and set(seen) == {3}


# --- What it refuses ------------------------------------------------------------------


def test_what_the_rule_refuses():
    """Amplitudes with the sign of the change in them, a time constant that is missing, and
    layers that count spikes in different ways.

    Caught: a negative amplitude accepted; layers looked at only when the rule is built.
    """
    w = torch.ones(2, 2)
    for name in ("a2_plus", "a3_plus", "a2_minus", "a3_minus"):
        for wrong in (-0.01, math.nan, math.inf, "1", None):
            with pytest.raises(ValueError, match=f"{name} takes a finite number"):
                _connection(w, [2], [2], **{name: wrong})
    with pytest.raises(ValueError, match="a3_minus is not 0, so give tc_x"):
        _connection(w, [2], [2], tc_x=None)
    with pytest.raises(ValueError, match="a3_plus is not 0, so give tc_y"):
        _connection(w, [2], [2], tc_y=None)
    with pytest.raises(ValueError, match="tc_y takes a time constant above 0"):
        _connection(w, [2], [2], tc_y=0.0)
    with pytest.raises(
        ValueError, match="tc_x takes one time constant for all neurons"
    ):
        _connection(w, [2], [2], tc_x=torch.tensor([50.0, 60.0]))
    with pytest.raises(TypeError, match="a3_plus"):
        rule = {"learning_rule": TripletSTDP, "nu": 1.0, "a2_plus": 0.1}
        MulticompartmentConnection(
            Input(n=2, traces=True),
            Input(n=2, traces=True),
            "cpu",
            [Weight("w", w, **rule)],
        )
    for traces, message in (
        (({}, {"traces": True}), "needs spike traces"),
        (({"traces": True}, {}), "needs spike traces"),
        (
            ({"traces": True}, {"traces": True, "traces_additive": True}),
            "say different things",
        ),
    ):
        layers = [Input(n=2, **options) for options in traces]
        with pytest.raises(ValueError, match=message):
            MCC_Connection(
                *layers, w=w, nu=1.0, update_rule=TripletSTDP, **_options(FIT)
            )
    connection = _connection(w, [2], [2])
    connection.target.traces_additive = False
    with pytest.raises(ValueError, match="say different things"):
        _step(connection, torch.ones(1, 2), torch.ones(1, 2))


@pytest.mark.parametrize("sizes", [(1, 3, 3, 1), (3, 1, 1, 3), (2, 2, 3, 1)], ids=str)
@pytest.mark.parametrize("shape", SHAPES)
def test_unequal_numbers_of_samples(shape, sizes):
    """Source spikes and target traces, or the reverse, of another number of samples stop
    with an error, also when the two halves of the one product have the same sum.

    Caught: only the sum checked (wrong weights, and no error).
    """
    source, target, make, _ = SHAPES[shape]
    topology = make()
    sides = [
        Input(shape=n, traces=True, traces_additive=True) for n in (source, target)
    ]
    topology.bind(*sides)
    w = torch.full(topology.param_shape, 0.5)
    w = w.to_sparse() if shape == "sparse" else w
    options = dict(topology=make(), sparse=shape == "sparse", range=[0.0, 9.0])
    c = _connection(w, source, target, **options)
    s_pre, x_pre, x_post, s_post = (torch.ones(n, 1) for n in sizes)
    n, m = c.source.n, c.target.n
    c.source.s, c.source.x = s_pre.expand(-1, n), x_pre.expand(-1, n)
    c.target.s, c.target.x = s_post.expand(-1, m), x_post.expand(-1, m)
    with pytest.raises((ValueError, RuntimeError)):
        c.update(learning=True)


def test_the_learning_rate():
    """``nu`` multiplies the amplitudes of its side, can be lowered, and has no default: that
    of other rules, 0.2 and 0.1, would change the printed amplitudes without a word.

    Caught: that default; the two rates swapped; slow traces that stop with the rate.
    """
    s_pre, s_post = _spikes(30, 1, [3], 0.4, 0), _spikes(30, 1, [3], 0.4, 1)

    def run(factor=None, **options):
        c = _connection(torch.zeros(3, 3), [3], [3], **options)
        if factor is not None:
            c.update_rule.scale_learning_rates(factor)
        for t in range(30):
            w = _step(c, s_pre[t], s_post[t])
        return w

    down, up = run(nu=(1.0, 0.0)), run(nu=(0.0, 1.0))
    assert down.max() < 0 < up.min()
    torch.testing.assert_close(run(), down + up)
    torch.testing.assert_close(run(factor=0.5), 0.5 * (down + up))
    torch.testing.assert_close(run(nu=(0.3, 2.0)), 0.3 * down + 2.0 * up)
    with pytest.raises(ValueError, match="needs a learning rate"):
        run(nu=None)
    # ``MCC_Connection`` stands for the older ``Connection``, whose missing rate is 0.
    with pytest.warns(UserWarning, match="disable the learning process"):
        net, c = _network(nu=None)
    net.run({"X": s_pre.repeat(1, 1, 2)}, time=30)
    assert (c.w == 3.0).all()


def test_the_example_of_the_readme():
    """It runs as it is printed, and shows what it says: a fast pairing strengthens, the
    same pairs slowly weaken.
    """
    text = Path(MCC_learning.__file__).with_name("README.md").read_text()
    text = text.split("## STDP that follows the firing rate")[1]
    names = {}
    exec(re.search(r"```python\n(.*?)```", text, re.S).group(1), names)
    slow, fast = names["change"]
    assert slow == pytest.approx(-0.33, abs=0.01)
    assert fast == pytest.approx(0.75, abs=0.02)
