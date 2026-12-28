"""``ShortTermPlasticity``: synapses that tire with use, recover, and strengthen for a short
time (Tsodyks & Markram 1997, *PNAS* 94:719, eq. 2; Tsodyks, Pawelzik & Markram 1998,
*Neural Comput.* 10:821, eqs. 2.1 to 2.3, with an instant inactivation).

It is compared with the closed forms of the two papers, and on random spike trains with a
loop over neurons and spikes in double precision that shares no code with the package. The
weights come from ``shape_reference.py``. Each docstring names the deliberate wrong changes
that its test was seen to catch.
"""

import copy
import io
import math
import warnings

import numpy as np
import pytest
import torch
from test_all_classes import MCC_FUNCTIONS, MCC_SPECS, SHAPE_CLASSES
from test_rule_rmax import FORMS

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network, load
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Dense, Mean

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
INF = float("inf")

# Tsodyks & Markram 1997, Fig. 1B; Tsodyks et al. 1998, Fig. 1B to D.
DEPRESSING = dict(U=0.67, tc_rec=800.0, tc_facil=0.0)
FACILITATING = dict(U=0.03, tc_rec=130.0, tc_facil=530.0)
BOTH = dict(U=0.3, tc_rec=60.0, tc_facil=90.0)
NEUTRAL = dict(U=1.0, tc_rec=0.0, tc_facil=0.0)


def stp(name="stp", **parameters):
    return tf.ShortTermPlasticity(name, **parameters)


def connect(
    *features, source=(1,), target=(1,), topology=None, dt=1.0, batch=1, to=None
):
    """A connection that is stepped by hand."""
    source = Input(shape=source, traces=True)
    target = LIFNodes(shape=target, traces=True) if to is None else to
    for layer in (source, target):
        layer.compute_decays(dt)
        layer.set_batch_size(batch)
    conn = T.MulticompartmentConnection(
        source, target, "cpu", list(features), topology=topology
    )
    conn.dt = dt
    return conn


def step(conn, spikes):
    """``[time, batch, *target]``: what each step of ``[time, batch, *source]`` gives."""
    return torch.stack([conn.compute(s) for s in spikes])


def regular(gap, steps):
    """One neuron, ``[time, 1, 1]``: a spike at step 0 and every ``gap`` steps."""
    return (torch.arange(steps) % gap == 0).view(-1, 1, 1)


def random_spikes(steps, batch, source, p=0.15, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(steps, batch, *source, generator=g) < p


def _left(gap, tc):
    return math.exp(-gap / tc) if tc else 0.0


def reference(spikes, U, tc_rec, tc_facil, dt=1.0):
    """
    The share of the weight that arrives with each spike, ``[time, batch, *source]`` in
    double precision. One neuron and one sample at a time, from spike to spike: between
    them the missing resources and u only decay; eq. 2.3 gives u at the spike, and u * x is
    used up.
    """
    spikes = np.asarray(spikes)
    trains = spikes.reshape(len(spikes), -1)
    out = np.zeros(trains.shape)
    U, tc_rec, tc_facil = (
        np.broadcast_to(np.asarray(p, np.float64), spikes.shape[1:]).ravel()
        for p in (U, tc_rec, tc_facil)
    )
    for k in range(trains.shape[1]):
        x, u, last = 1.0, 0.0, 0
        for t in np.flatnonzero(trains[:, k]):
            gap, last = (t - last) * dt, t
            x = 1.0 - (1.0 - x) * _left(gap, tc_rec[k])
            u = u * _left(gap, tc_facil[k]) * (1.0 - U[k]) + U[k]
            out[t, k] = u * x
            x -= u * x
    return torch.from_numpy(out.reshape(spikes.shape))


def close(a, b, atol=2e-6, rtol=2e-6):
    a, b = (torch.as_tensor(x, dtype=torch.float64).cpu() for x in (a, b))
    assert a.shape == b.shape
    torch.testing.assert_close(a, b, atol=atol, rtol=rtol)


# --------------------------------------------------------------------------- #
# The equations                                                               #
# --------------------------------------------------------------------------- #


def test_the_first_responses_of_figure_1b():
    """23 Hz, U 0.67, tau_rec 800 ms, A 250 pA: 167.5, 61.2, 28.0 and 17.6 pA, settling at
    12.9 (eq. 2 of the 1997 paper, worked out by hand).

    Caught: ``1 - dt / tc_rec`` in place of the exponential; a loss of ``U`` and not of
    ``U x`` at a spike; no loss at a spike; a response without ``U``.
    """
    per_gap = 40
    dt = 1000 / 23 / per_gap  # ms
    conn = connect(stp(**DEPRESSING), tf.Weight("A", torch.tensor([[250.0]])), dt=dt)
    out = step(conn, regular(per_gap, 60 * per_gap)).flatten()
    responses = out[::per_gap]
    assert out.count_nonzero() == 60  # nothing arrives without a spike
    close(responses[:4], [167.5, 61.2113, 27.9918, 17.6092], atol=1e-3, rtol=0)
    close(responses[-1:], [12.8885], atol=1e-3, rtol=0)
    e = math.exp(-1000 / 23 / 800)
    following = responses[:-1].double() * 0.33 * e + 250 * 0.67 * (1 - e)
    close(responses[1:], following, atol=1e-3, rtol=0)


def test_the_steady_response_against_the_rate():
    """1 to 100 Hz: the fixed point of eq. 2, which at high rates is A / (f tau_rec)
    (eq. 3 as corrected).

    Caught: resources that recover by a fixed amount per step; all steps counted as spikes.
    """
    gaps = [1000, 500, 200, 100, 50, 20, 10]  # ms
    spikes = torch.cat(
        [regular(g, 10_001) for g in gaps], 1
    )  # one sample for each rate
    conn = connect(
        stp(**DEPRESSING), tf.Weight("A", torch.tensor([[250.0]])), batch=len(gaps)
    )
    last = step(conn, spikes)[-1].flatten()
    e = torch.exp(-torch.tensor(gaps, dtype=torch.float64) / 800)
    close(last, 250 * 0.67 * (1 - e) / (1 - 0.33 * e), atol=0, rtol=1e-5)
    assert last[-1].item() == pytest.approx(250 / (100 * 0.8), rel=0.02)


def test_recovery_after_a_pause():
    """After a burst the missing resources return along one exponential, and with them the
    response.

    Caught: recovery only in steps with a spike; twice the time constant.
    """
    conn = connect(stp(**DEPRESSING), tf.Weight("A", torch.tensor([[1.0]])))
    feature = conn.pipeline[0]
    step(conn, torch.ones(5, 1, 1, dtype=torch.bool))
    missing = 1 - feature.resources.item()
    assert missing > 0.98
    silence = torch.zeros(400, 1, 1, dtype=torch.bool)
    for pause in (400, 800, 1200):
        assert not step(conn, silence).any()
        left = 1 - missing * math.exp(-pause / 800)
        assert feature.resources.item() == pytest.approx(left, abs=5e-6)
    answer = conn.compute(torch.ones(1, 1, dtype=torch.bool)).item()
    left = 1 - missing * math.exp(-1201 / 800)
    assert answer == pytest.approx(0.67 * left, abs=5e-6)


def test_small_time_steps():
    """After 10,000 steps of 0.01 ms, one time constant, both states are what one
    exponential gives.

    Caught: a product with ``exp(-dt / tc)`` at each step, which ``float32`` rounds to the
    same side every time.
    """
    conn = connect(
        stp(U=0.9, tc_rec=100.0, tc_facil=100.0),
        tf.Weight("w", torch.ones(1, 1)),
        dt=0.01,
    )
    feature = conn.pipeline[0]
    conn.compute(torch.ones(1, 1, dtype=torch.bool))
    silence = torch.zeros(1, 1, dtype=torch.bool)
    for _ in range(10_000):
        conn.compute(silence)
    for state in (feature.depleted, feature.u):
        assert state.item() == pytest.approx(0.9 * math.exp(-1), rel=2e-5)


def test_facilitation():
    """The first spike releases U; then eq. 2.3 of the 1998 paper, the value after the
    jump, up to its steady value. The response over the rate has a peak at about
    1 / sqrt(U tau_rec tau_facil), 22 Hz (eq. 3.6 and Fig. 1D).

    Caught: the value before the jump releases (the first response is 0); a jump of U
    without ``1 - u``; u that rests at U and releases after the jump.
    """
    U, tc = 0.03, 530.0
    conn = connect(
        stp(U=U, tc_rec=0.0, tc_facil=tc), tf.Weight("A", torch.tensor([[1.0]]))
    )
    responses = step(conn, regular(50, 5001)).flatten()[::50].double()
    e = math.exp(-50 / tc)
    assert responses[0].item() == pytest.approx(U, abs=1e-7)
    close(responses[1:], responses[:-1] * (1 - U) * e + U, atol=1e-6)
    assert responses[-1].item() == pytest.approx(U / (1 - (1 - U) * e), rel=1e-5)

    gaps = [500, 200, 100, 65, 45, 30, 20, 10, 5]
    spikes = torch.cat([regular(g, 5001) for g in gaps], 1)
    # A last spike for all, so that the state of each is read at the end of its own gap.
    spikes = spikes[: 5000 // 900 * 900 + 1]
    conn = connect(
        stp(**FACILITATING), tf.Weight("A", torch.tensor([[1.0]])), batch=len(gaps)
    )
    out = step(conn, spikes)[..., 0]
    steady = torch.stack([out[out[:, k] > 0, k][-1] for k in range(len(gaps))]).double()
    g = torch.tensor(gaps, dtype=torch.float64)
    e_rec, e_facil = torch.exp(-g / 130), torch.exp(-g / 530)
    u = U / (1 - (1 - U) * e_facil)
    close(steady, u * (1 - e_rec) / (1 - (1 - u) * e_rec), atol=1e-5)
    assert gaps[steady.argmax()] == 45  # ms, 22 Hz


PER_NEURON = dict(
    U=torch.tensor([[0.1, 0.5, 1.0], [0.02, 0.9, 0.3]]),
    tc_rec=torch.tensor([[800.0, 0.0, 130.0], [INF, 5.0, 60.0]]),
    tc_facil=torch.tensor([[0.0, 20.0, 530.0], [1000.0, INF, 0.0]]),
)


@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize(
    "parameters",
    [DEPRESSING, FACILITATING, BOTH, NEUTRAL, PER_NEURON],
    ids=["depressing", "facilitating", "both", "neutral", "one per neuron"],
)
def test_random_trains_against_the_reference(parameters, batch, dt):
    """Caught: ``dt`` left out of the exponents; the two time constants exchanged; one state
    for all samples; the resources taken with the u of before the jump.
    """
    spikes = random_spikes(300, batch, (2, 3))
    conn = connect(
        stp(**parameters),
        tf.Weight("w", torch.eye(6)),
        source=(2, 3),
        target=(2, 3),
        dt=dt,
        batch=batch,
    )
    want = reference(spikes, **parameters, dt=dt)
    close(step(conn, spikes), want, atol=5e-6)
    assert torch.equal(conn.pipeline[0].tc_rec, torch.as_tensor(parameters["tc_rec"]))


def test_activity_that_is_not_0_or_1():
    """An ``Input`` layer passes any number on: what is not 0 is one spike, and its size
    multiplies the released amount.

    Caught: the size used up as if it were resources.
    """
    size = torch.tensor([0.0, 2.0, 0.0, -0.5, 3.0]).view(-1, 1, 1)
    conn = connect(stp(**BOTH), tf.Weight("w", torch.tensor([[1.0]])))
    want = reference(size != 0, **BOTH) * size
    close(step(conn, size), want)
    conn.reset_state_variables()
    close(step(conn, size.double()), want)
    conn.reset_state_variables()
    counts = size.abs().round().to(torch.uint8)
    close(step(conn, counts), reference(counts != 0, **BOTH) * counts)


# --------------------------------------------------------------------------- #
# Every shape                                                                 #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("first", [True, False], ids=["first", "last"])
@pytest.mark.parametrize("name", FORMS)
def test_every_shape_against_the_reference(name, first):
    """Dense, sparse and masked weights, convolutions and local connections, at both ends
    of the pipeline and with one set of parameters per source neuron.

    Caught: spikes returned in flat form, which a convolution cannot take; parameters read
    in another order than the neurons.
    """
    form = FORMS[name]
    g = torch.Generator().manual_seed(3)
    parameters = dict(
        U=0.2 + 0.7 * torch.rand(form.source, generator=g),
        tc_rec=100 * torch.rand(form.source, generator=g),
        tc_facil=100 * torch.rand(form.source, generator=g),
    )
    w, present = form.weights()
    options = (
        {"sparse": {"sparse": True}, "mask": {"mask": ~present}}.get(form.missing, {})
        if form.missing
        else {}
    )
    features = [stp(**parameters), tf.Weight("w", w.clone(), **options)]
    conn = connect(
        *(features if first else features[::-1]),
        source=form.source,
        target=form.target,
        topology=form.topology(),
        batch=3,
    )
    spikes = random_spikes(40, 3, form.source, p=0.3)
    released = reference(spikes, **parameters)
    want = torch.stack([form.synapses.output(r, w) for r in released])
    close(step(conn, spikes), want.view(40, 3, *form.target), atol=1e-5)


W = torch.rand(6, 4, generator=torch.Generator().manual_seed(5)) - 0.3


@pytest.mark.parametrize(
    "features, weights, options",
    [
        ([tf.Weight, W], W, {"sparse_compute": True}),
        ([tf.Weight, torch.stack([W, 2 * W, -W])], torch.stack([W, 2 * W, -W]), {}),
        ([tf.Weight, torch.stack([W, 2 * W, -W]).to_sparse()], None, {"sparse": True}),
    ],
    ids=["sparse_compute", "one matrix per sample", "one sparse matrix per sample"],
)
def test_other_forms_of_dense_weights(features, weights, options):
    """Caught: the plain spikes given to the shape."""
    options = dict(options)
    sparse = options.pop("sparse", False)
    conn = connect(
        stp(**BOTH),
        features[0]("w", features[1], sparse=sparse),
        source=(6,),
        target=(4,),
        topology=Dense(**options),
        batch=3,
    )
    weights = torch.stack([W, 2 * W, -W]) if weights is None else weights
    spikes = random_spikes(60, 3, (6,), p=0.1)
    released = reference(spikes, **BOTH)
    want = torch.einsum("tbi,bij->tbj", released, weights.double().expand(3, 6, 4))
    close(step(conn, spikes), want, atol=1e-5)


def test_what_is_added_is_not_scaled():
    """A bias reaches the target with or without a spike, whatever its synapses have left;
    a mean-field input is the mean of the released amounts; other factors multiply.

    Caught: what is added scaled too; the mean of the plain spikes.
    """
    spikes = random_spikes(60, 3, (6,), p=0.3)
    released = reference(spikes, **BOTH)
    b, i = torch.arange(24.0).view(6, 4) / 24, 1 - W.abs()
    weight = lambda: tf.Weight("w", W.clone())
    conn = lambda *f, **o: connect(*f, source=(6,), target=(4,), batch=3, **o)
    bias = conn(tf.Bias("b", b), stp(**BOTH), weight(), tf.Intensity("i", i.clone()))
    plain = (b * W * i).sum(0).double()
    want = released @ (W * i).double() + plain
    close(step(bias, spikes), want, atol=1e-5)
    mean = conn(tf.MeanField(), weight(), stp(**BOTH))
    want = released.mean(-1, keepdim=True) * W.sum(0).double()
    close(step(mean, spikes), want, atol=1e-5)
    mean = conn(stp(**BOTH), tf.Weight("w", W[0].clone()), topology=Mean())
    close(step(mean, spikes), released.mean(-1, keepdim=True) * W[0].double(), 1e-5)


LEARNING = [n for n, s in MCC_SPECS.items() if SHAPE_CLASSES[s[0]].learns]


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("name", LEARNING)
def test_neutral_values_change_nothing(name, batch):
    """With U = 1 and both time constants 0, a network that learns gives the spikes and the
    weights of one without the feature, bit for bit, on every shape.

    Caught: released amounts of 1 - 6e-8; resources that recover one step late.
    """
    _, source, target, options = MCC_SPECS[name]
    runs = []
    for features in ([], [stp(**NEUTRAL)]):
        torch.manual_seed(0)
        np.random.seed(0)  # the starting weights of MCC_LocalConnection
        net = Network(batch_size=batch)
        net.add_layer(Input(shape=source, traces=True), "in")
        net.add_layer(LIFNodes(shape=target, traces=True, thresh=-60.0), "out")
        given = {"nu": (1e-2, 1e-2), "wmin": 0.0, "wmax": 1.0, **options}
        conn = MCC_FUNCTIONS[name](
            net.layers["in"], net.layers["out"], update_rule=M.PostPre, **given
        )
        for feature in features:
            conn.append_pipeline(feature)
        net.add_connection(conn)
        net.add_monitor(Monitor(net.layers["out"], ["s", "v"]), "out")
        start = conn.w.to_dense().clone()
        net.run({"in": random_spikes(60, batch, source, p=0.4)}, time=60)
        monitor = net.monitors["out"]
        runs.append((monitor.get("s"), monitor.get("v"), conn.w.to_dense()))
    for plain, neutral in zip(*runs, strict=True):
        assert torch.equal(plain, neutral)
    assert runs[0][0].any() and not torch.equal(start, runs[0][2])


# --------------------------------------------------------------------------- #
# In a network                                                                #
# --------------------------------------------------------------------------- #

SOURCE, TARGET = (2, 3), (4,)


def network(parameters=BOTH, batch=2, dt=1.0, **options):
    """6 input neurons to 4 LIF neurons, with a record of what arrives and of the state."""
    net = Network(dt=dt, batch_size=batch)
    net.add_layer(Input(shape=SOURCE, traces=True), "in")
    net.add_layer(LIFNodes(shape=TARGET, traces=True), "out")
    feature = stp(**parameters)
    conn = T.MulticompartmentConnection(
        *net.layers.values(),
        "cpu",
        [feature, tf.Weight("w", W.clone(), **options)],
        traces=True,
    )
    net.add_connection(conn)
    net.add_monitor(Monitor(conn, ["activity"]), "arrived")
    net.add_monitor(Monitor(feature, ["resources", "u"]), "state")
    return net


def arrived(net, spikes, **options):
    net.run({"in": spikes.clone()}, time=len(spikes) * net.dt, **options)
    return net.monitors["arrived"].get("activity")


def expected(spikes, parameters=BOTH, dt=1.0):
    return reference(spikes, **parameters, dt=dt).flatten(2) @ W.double()


@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("one_step", [False, True])
def test_a_run_delivers_each_spike_once(one_step, dt):
    """In a run a spike arrives one step after it was fired, with ``one_step=True`` in the
    same step. The state is that of the spikes that have arrived.

    Caught: the state advanced in ``update`` too; twice per step with ``one_step=True``.
    """
    spikes = random_spikes(80, 2, SOURCE, p=0.2)
    net = network(dt=dt)
    given = arrived(net, spikes, one_step=one_step)
    if not one_step:
        spikes = torch.cat((torch.zeros_like(spikes[:1]), spikes[:-1]))
    close(given, expected(spikes, dt=dt), atol=1e-5)

    u, resources = (net.monitors["state"].get(v) for v in ("u", "resources"))
    assert u.shape == resources.shape == spikes.shape
    # At a spike the resources fall from x to x (1 - u), and u x was released.
    released = reference(spikes, **BOTH, dt=dt)
    before = 1 - (1 - resources[:-1].double()) * math.exp(-dt / BOTH["tc_rec"])
    fired = spikes[1:]
    close((u[1:] * before)[fired], released[1:][fired], atol=1e-5)
    close((before - resources[1:])[fired], released[1:][fired], atol=1e-5)


def test_reset_and_runs_in_parts():
    """Two runs go on from each other; after a reset everything is as at the start.

    Caught: a state that ends with its run; ``u`` left out of the reset.
    """
    spikes = random_spikes(60, 2, SOURCE, p=0.3)
    whole = arrived(network(), spikes)
    net = network()
    parts = [arrived(net, part) for part in spikes.split([25, 35])]
    assert torch.equal(torch.cat(parts), whole)
    net.reset_state_variables()
    assert torch.equal(
        net.connections[("in", "out")].pipeline[0].u, torch.zeros(2, 2, 3)
    )
    assert torch.equal(arrived(net, spikes), whole)


@pytest.mark.parametrize("sizes", [(1, 3), (3, 1), (2, 3)])
def test_another_number_of_samples_starts_at_rest(sizes):
    """As the layers do.

    Caught: the state of one sample spread over three.
    """
    first, second = (random_spikes(40, n, SOURCE, p=0.3, seed=n) for n in sizes)
    net = network(batch=sizes[0])
    arrived(net, first)
    assert net.connections[("in", "out")].pipeline[0].resources.min() < 0.5
    assert torch.equal(arrived(net, second), arrived(network(batch=sizes[1]), second))


@pytest.mark.parametrize("form", [(2, 6), (2, 2, 3)])
def test_activity_in_another_form(form):
    """Dense weights take flat activity for a layer of any shape.

    Caught: state made in the form of the activity, which parameters per neuron do not fit.
    """
    conn = connect(
        stp(**PER_NEURON),
        tf.Weight("w", W.clone()),
        source=SOURCE,
        target=TARGET,
        batch=2,
    )
    spikes = random_spikes(50, 2, SOURCE, p=0.3)
    want = reference(spikes, **PER_NEURON).flatten(2) @ W.double()
    close(step(conn, spikes.view(50, *form)), want, atol=1e-5)
    before = conn.pipeline[0].depleted
    with pytest.raises(ValueError, match=r"'stp'.*\(2, 5\).*\(2, 3\)"):
        conn.compute(torch.ones(2, 5))
    assert conn.pipeline[0].depleted is before


def test_a_change_between_two_steps_counts():
    """U, the time constants and ``dt`` may change while a network runs, in place, by a new
    tensor or by a number. After a run, a write through ``.data`` counts too, as for
    weights. What would be refused at the start is refused here.

    Caught: the factors worked out once and kept; ``feature.U = 0.9`` without effect; each
    check left out.
    """
    spikes = random_spikes(20, 2, SOURCE, p=0.4)
    conn = connect(
        stp(**BOTH), tf.Weight("w", W.clone()), source=SOURCE, target=TARGET, batch=2
    )
    feature = conn.pipeline[0]
    last = {**BOTH, "dt": 1.0}

    def check():
        """From rest, so that only the present values count."""
        conn.reset_state_variables()
        parameters = {k: v for k, v in last.items() if k != "dt"}
        close(step(conn, spikes), expected(spikes, parameters, last["dt"]), atol=1e-5)

    check()
    for name, write in {
        "U": lambda: feature.U.fill_(0.9),
        "tc_rec": lambda: feature.tc_rec.mul_(0).add_(300.0),
        "tc_facil": lambda: setattr(feature, "tc_facil", torch.tensor(0.0)),
        "dt": lambda: setattr(conn, "dt", 0.25),
    }.items():
        write()
        last[name] = {"U": 0.9, "tc_rec": 300.0, "tc_facil": 0.0, "dt": 0.25}[name]
        check()
    for name in ("U", "tc_rec", "tc_facil"):
        setattr(feature, name, 0.7)
        last[name] = 0.7
        check()
    feature.tc_rec.data.fill_(20.0)
    conn.normalize()  # as each run ends
    last["tc_rec"] = 20.0
    check()

    s = spikes[0]
    for name, wrong, message in (
        ("U", 3.0, "U.*above 0 and up to 1"),
        ("tc_rec", -5.0, "tc_rec.*0 or more"),
        ("tc_facil", torch.ones(3), r"tc_facil of shape \(3,\)"),
    ):
        before = getattr(feature, name)
        setattr(feature, name, wrong)
        with pytest.raises(ValueError, match=message):
            conn.compute(s)
        setattr(feature, name, before)
    file = conn.state_dict()
    file["feature.stp"] = torch.tensor(3.0)
    conn.load_state_dict(file)
    with pytest.raises(ValueError, match="U.*above 0 and up to 1"):
        conn.compute(s)


def test_a_connection_without_a_time_step():
    """Caught: ``dt`` taken as 1."""
    conn = connect(stp(**BOTH), tf.Weight("w", torch.ones(1, 1)))
    conn.dt = None
    with pytest.raises(RuntimeError, match="'stp' needs the time step"):
        conn.compute(torch.ones(1, 1))


@pytest.mark.parametrize("window", ["outputs", "spikes"])
def test_window_targets(window):
    """A CSRM layer gets its last inputs at every step. A connection that keeps them as
    spikes (made by an ``MCC_`` function) keeps the released amounts.

    Caught: the window of plain spikes; the state advanced twice in a step.
    """
    target = CSRMNodes(shape=TARGET, res_window_size=5)
    weight = tf.Weight("w", W.clone())
    conn = connect(stp(**BOTH), weight, source=SOURCE, batch=2, to=target)
    conn._old_habits = window == "spikes"
    spikes = random_spikes(30, 2, SOURCE, p=0.3)
    want = expected(spikes)
    past = torch.cat((torch.zeros(4, 2, 4, dtype=torch.float64), want))
    for t, s in enumerate(spikes):
        out = conn.compute_window(s)
        close(out, past[t : t + 5].transpose(0, 1), atol=1e-5)


# --------------------------------------------------------------------------- #
# Copies, files, devices                                                      #
# --------------------------------------------------------------------------- #


def _by_pickle(net):
    file = io.BytesIO()
    torch.save(net, file)
    file.seek(0)
    return torch.load(file, weights_only=False)


def _by_state(net):
    other = network(
        {k: v + 0.1 for k, v in PER_NEURON.items()} | {"U": torch.full(SOURCE, 0.5)}
    )
    other.load_state_dict(net.state_dict())
    return other


@pytest.mark.parametrize(
    "copied", [_by_pickle, _by_state, copy.deepcopy, Network.clone, lambda n: n]
)
def test_a_copy_goes_on_from_the_same_state(copied):
    """Halfway a network is saved, copied or loaded into another one, whose parameters were
    different; both go on alike, and neither changes the other.

    Caught: ``u``, the resources or a time constant left out of the ``state_dict``; a
    tensor that two copies share.
    """
    spikes = random_spikes(60, 2, SOURCE, p=0.3)
    first, second = spikes.split(30)
    net = network(PER_NEURON)
    arrived(net, first)
    other = copied(net)
    mine = arrived(net, second)
    if other is not net:
        for monitor in other.monitors.values():
            monitor.reset_state_variables()
        assert torch.equal(arrived(other, second), mine)
        pair = [n.connections[("in", "out")].pipeline[0] for n in (net, other)]
        for key in ("value", "tc_rec", "tc_facil", "depleted", "u"):
            a, b = (getattr(feature, key).data for feature in pair)
            assert torch.equal(a, b)
            a.fill_(7.0)
            assert not torch.equal(a, b)
    once = network(PER_NEURON)
    assert torch.equal(arrived(once, spikes)[30:], mine)


def test_a_file_on_disk(tmp_path):
    """Caught: something in the feature that cannot be pickled."""
    net = network()
    spikes = random_spikes(30, 2, SOURCE, p=0.3)
    arrived(net, spikes)
    net.save(str(tmp_path / "net.pt"))
    again = load(str(tmp_path / "net.pt"))
    assert torch.equal(arrived(again, spikes), arrived(net, spikes))


def test_files_that_do_not_fit():
    """A file from a connection without the feature, for another number of neurons, or with
    one number where there is one per neuron, is refused by name. Another number of samples
    is taken.

    Caught: a missing state that stays silent; a state of another layer.
    """
    make = lambda f, n=6, batch=1: connect(
        *f, tf.Weight("w", torch.ones(n, 4)), source=(n,), target=(4,), batch=batch
    )
    conn = make([stp(**BOTH)])
    with pytest.raises(RuntimeError, match="Missing key.*feature.stp.depleted"):
        conn.load_state_dict(make([]).state_dict())
    five = make([stp(**BOTH)], 5)
    file = {k: v for k, v in five.state_dict().items() if ".stp" in k}
    with pytest.raises(RuntimeError, match="size mismatch for feature.stp.depleted"):
        conn.load_state_dict(file, strict=False)
    per_neuron = make([stp(U=torch.full((6,), 0.5), tc_rec=9.0, tc_facil=9.0)])
    with pytest.raises(RuntimeError, match="size mismatch for feature.stp"):
        conn.load_state_dict(per_neuron.state_dict())
    three = make([stp(**BOTH)], batch=3)
    spikes = random_spikes(20, 3, (6,), p=0.4)
    step(three, spikes)
    features = {k: v for k, v in three.state_dict().items() if k.startswith("feature")}
    conn.load_state_dict(features, strict=False)
    close(step(conn, spikes), step(three, spikes), atol=0, rtol=0)


def test_a_feature_of_a_user_with_a_state_of_its_own():
    """A name like ``state`` on a feature is the user's: its tensors change their type, are
    saved and are loaded as before.

    Caught: ``feature.state`` read by the connection.
    """

    class Own(tf.Intensity):
        def __init__(self):
            super().__init__("own", torch.ones(1, 1))
            self.state = torch.rand(3, 2)

        def extra_state_tensors(self):
            return {"state": self.state}

        def load_extra_state_tensors(self, tensors):
            self.state = tensors["state"].clone()

    conn, other = (connect(Own(), tf.Weight("w", torch.ones(1, 1))) for _ in range(2))
    other.load_state_dict(conn.state_dict())
    assert torch.equal(other.pipeline[0].state, conn.pipeline[0].state)
    assert conn.half().pipeline[0].state.dtype == torch.float16


@needs_gpu
def test_on_a_graphics_card():
    """Moved halfway, a network goes on; a feature that is added there works there.

    Caught: a state or a factor left on the processor; a feature that was out of the
    connection during the move and stayed there.
    """
    spikes = random_spikes(60, 2, SOURCE, p=0.3)
    first, second = spikes.split(30)
    net = network(PER_NEURON)
    parts = [arrived(net, first)]
    net.to("cuda")
    parts.append(arrived(net, second.cuda()))
    feature = net.connections[("in", "out")].pipeline[0]
    assert feature.depleted.is_cuda and feature.u.is_cuda and feature.tc_rec.is_cuda
    close(torch.cat(parts), arrived(network(PER_NEURON), spikes), atol=2e-5)
    net.to("cpu")
    net.reset_state_variables()
    close(arrived(net, spikes), torch.cat(parts), atol=2e-5)

    net = network(NEUTRAL).to("cuda")
    conn = net.connections[("in", "out")]
    conn.remove_pipeline(conn.pipeline[0])
    conn.append_pipeline(stp(**PER_NEURON))
    close(arrived(net, spikes.cuda()), torch.cat(parts), atol=2e-5)
    feature = conn.pipeline[1]
    conn.remove_pipeline(feature)
    net.to("cpu")
    conn.append_pipeline(feature)
    net.reset_state_variables()
    close(arrived(net, spikes), torch.cat(parts), atol=2e-5)


@pytest.mark.parametrize("kind", [torch.float64, torch.float16, torch.bfloat16])
def test_weights_of_another_type(kind):
    """``.double()`` and ``.half()`` change the weights and ``U``, not the state, in which
    half precision would lose digits, and not the time constants, which it may not hold.

    Caught: the state in the type of the weights; a ``U`` in double precision that takes the
    state along.
    """
    values = {**PER_NEURON, "tc_rec": torch.full(SOURCE, 70_000.0)}
    conn = connect(
        stp(**values), tf.Weight("w", W.clone()), source=SOURCE, target=TARGET, batch=2
    )
    feature = conn.pipeline[0]
    spikes = random_spikes(400, 2, SOURCE, p=0.02)
    first = step(conn, spikes[:200])
    before = feature.extra_state_tensors()
    conn.to(kind)
    for name, now in feature.extra_state_tensors().items():
        assert torch.equal(now, before[name]) and now.dtype == torch.float32
    out = torch.cat((first.to(kind), step(conn, spikes[200:])))
    assert out.dtype == conn.w.dtype == feature.value.dtype == kind
    assert feature.depleted.dtype == feature.u.dtype == torch.float32
    want = reference(spikes, **values).flatten(2) @ W.double()
    close(out, want, atol={torch.float64: 1e-5}.get(kind, 2e-2))


def test_steps_in_and_out_of_inference_mode():
    """Caught: the state changed in place, which torch refuses after that mode."""
    spikes = random_spikes(30, 2, SOURCE, p=0.3)
    make = lambda: connect(
        stp(**PER_NEURON),
        tf.Weight("w", W.clone()),
        source=SOURCE,
        target=TARGET,
        batch=2,
    )
    plain, conn = step(make(), spikes), make()
    parts = []
    for k, part in enumerate(spikes.split(10)):
        with torch.inference_mode(k != 1):
            parts.append(step(conn, part))
    conn.reset_state_variables()
    assert torch.equal(torch.cat(parts), plain)


def test_a_gradient_reaches_the_activity():
    """The size of analog activity gets the released share times the weight as its gradient.
    (Whether there was a spike has none, so none passes through the state.)

    Caught: a step without a gradient; the size used up as if it were resources.
    """
    conn = connect(
        stp(**BOTH), tf.Weight("w", W.double(), value_dtype=torch.float64),
        source=SOURCE, target=TARGET, batch=2,
    )  # fmt: skip
    size = torch.rand(6, 2, *SOURCE, dtype=torch.float64).clamp(min=0.2)
    size.requires_grad_()
    step(conn, size).sum().backward()
    share = reference(size.detach() != 0, **BOTH)
    want = share * W.double().sum(1).view(SOURCE)
    close(size.grad, want, atol=1e-5)


# --------------------------------------------------------------------------- #
# Learning rules, and what is refused                                         #
# --------------------------------------------------------------------------- #

RULES = [
    M.PostPre,
    M.Hebbian,
    M.WeightDependentPostPre,
    M.DiehlAndCook,
    M.MSTDP,
    M.MSTDPET,
]


@pytest.mark.parametrize("rule", RULES)
def test_rules_read_the_spikes_and_not_the_released_amount(rule):
    """The same spikes on both sides give the same weights, tired synapses or not.

    Caught: the released amounts written into the source layer; the features combined
    again after each learning step, which a weight alone does not need.
    """
    pre, post = (
        random_spikes(40, 2, form, p=0.3, seed=k)
        for k, form in enumerate((SOURCE, TARGET))
    )
    weights = []
    for features in ([], [stp(**DEPRESSING)]):
        weight = tf.Weight(
            "w", W.clone(), learning_rule=rule, nu=(0.01, 0.02), range=[-2.0, 2.0]
        )
        conn = connect(*features, weight, source=SOURCE, target=TARGET, batch=2)
        for s, t in zip(pre, post):
            for layer, spikes in ((conn.source, s), (conn.target, t)):
                layer.s = spikes
                layer.x = layer.x * 0.9 + spikes
            conn.compute(conn.source.s)
            conn.update(learning=True, reward=0.5)
            assert conn._fold_cache is not None  # not combined again at every step
        weights.append(conn.w.clone())
    assert torch.equal(*weights)
    assert not torch.equal(weights[0], W)


@pytest.mark.parametrize("last", [True, False])
def test_rmax_warns(last):
    """Eq. 8 of Vasilaki et al. holds the derivative of the voltage by the weight. With this
    feature it is in proportion to the released amount, which the rule does not read.

    Caught: no warning when the feature comes first, or for a subclass; one for ``PostPre``.
    """

    class Mine(M.Rmax):
        pass

    source = Input(n=3, traces=True, traces_additive=True, tc_trace=10.0)
    target = SRM0Nodes(n=2, tc_decay=10.0)
    pipeline = [tf.Weight("w", torch.rand(3, 2), learning_rule=M.Rmax, nu=0.1)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        conn = T.MulticompartmentConnection(source, target, "cpu", pipeline)
        connect(stp(**BOTH), tf.Weight("w", torch.rand(1, 1), learning_rule=M.PostPre))
    message = "'stp': Rmax.*released"
    with pytest.warns(UserWarning, match=message):
        conn.insert_pipeline(stp(**BOTH), last)
    pipeline = [tf.Weight("w", torch.rand(3, 2), learning_rule=M.Rmax, nu=0.1)]
    pipeline.insert(last, stp(**BOTH))
    with pytest.warns(UserWarning, match=message):
        T.MulticompartmentConnection(source, target, "cpu", pipeline)
    pipeline = [tf.Weight("w", torch.rand(3, 2), learning_rule=Mine, nu=0.1)]
    with pytest.warns(UserWarning, match=message):
        T.MulticompartmentConnection(source, target, "cpu", [stp(**BOTH), *pipeline])


@pytest.mark.parametrize(
    "wrong, message",
    [
        ({"U": 0.0}, "U.*above 0 and up to 1"),
        ({"U": 1.01}, "U.*above 0 and up to 1"),
        ({"U": -0.1}, "U.*above 0 and up to 1"),
        ({"U": float("nan")}, "U.*above 0 and up to 1"),
        ({"U": torch.tensor([0.5, 0.5, 0.0])}, "U.*above 0 and up to 1"),
        ({"tc_rec": -1.0}, "tc_rec.*0 or more"),
        ({"tc_rec": float("nan")}, "tc_rec.*0 or more"),
        ({"tc_facil": -1.0}, "tc_facil.*0 or more"),
        ({"tc_facil": torch.tensor([1.0, float("nan"), 1.0])}, "tc_facil.*0 or more"),
        ({"U": "much"}, "U takes a number or a tensor"),
        ({"tc_rec": None}, "tc_rec takes a number or a tensor"),
        ({"U": torch.rand(2)}, r"U of shape \(2,\).*\(3,\)"),
        ({"tc_rec": torch.rand(3, 2)}, r"tc_rec of shape \(3, 2\).*\(3,\)"),
        ({"tc_facil": torch.rand(1, 3)}, r"tc_facil of shape \(1, 3\).*\(3,\)"),
    ],
)
def test_bad_values_are_refused_by_name(wrong, message):
    """Caught: each check left out."""
    with pytest.raises((ValueError, TypeError), match=message):
        connect(
            stp(**{**BOTH, **wrong}),
            tf.Weight("w", torch.ones(3, 1)),
            source=(3,),
        )


@pytest.mark.parametrize("missing", ["U", "tc_rec", "tc_facil"])
def test_nothing_has_a_default(missing):
    """Caught: a default for any of the three."""
    with pytest.raises(TypeError, match=missing):
        stp(**{k: v for k, v in BOTH.items() if k != missing})


def test_one_connection_each():
    """The state belongs to the spikes of one connection.

    Caught: a feature that takes the spikes of two, or runs twice per step.
    """
    feature = stp(**BOTH)
    weight = lambda: tf.Weight("w", torch.ones(1, 1))
    conn = connect(feature, weight())
    with pytest.raises(ValueError, match="'stp' keeps state in another connection"):
        connect(feature, weight())
    with pytest.raises(ValueError, match="'stp' keeps state.*twice"):
        conn.append_pipeline(feature)
    conn.compute(torch.ones(1, 1))
    conn.remove_pipeline(feature)
    assert conn.compute(torch.ones(1, 1)).item() == 1.0


def test_taken_out_and_put_back():
    """It starts at rest, whether it comes back to the same connection or to another one, of
    another size. Two of them in one pipeline multiply.

    Caught: the state of before, which no reset had reached.
    """
    feature, spikes = stp(**BOTH), random_spikes(30, 2, SOURCE, p=0.4)
    weight = lambda n: tf.Weight("w", W[:n].clone())
    conn = connect(feature, weight(6), source=SOURCE, target=TARGET, batch=2)
    first = step(conn, spikes)
    conn.remove_pipeline(feature)
    plain = step(conn, spikes)
    assert not torch.equal(first, plain)
    conn.insert_pipeline(feature, 0)
    assert torch.equal(step(conn, spikes), first)
    conn.remove_pipeline(feature)
    other = connect(feature, weight(3), source=(3,), target=TARGET, batch=2)
    close(
        step(other, spikes[:, :, 0]),
        reference(spikes[:, :, 0], **BOTH) @ W[:3].double(),
        1e-5,
    )
    second = tf.ShortTermPlasticity("second", **DEPRESSING)
    other.append_pipeline(second)
    other.reset_state_variables()
    both = reference(spikes[:, :, 0], **BOTH) * reference(spikes[:, :, 0], **DEPRESSING)
    close(step(other, spikes[:, :, 0]), both @ W[:3].double(), 1e-5)


def test_given_numbers_are_copied():
    """Caught: a tensor of the caller kept, which a later write there would change."""
    given = {k: v.clone() for k, v in PER_NEURON.items()}
    conn = connect(
        stp(**given), tf.Weight("w", W.clone()), source=SOURCE, target=TARGET, batch=2
    )
    for x in given.values():
        x.fill_(0.5)
    spikes = random_spikes(20, 2, SOURCE, p=0.4)
    close(step(conn, spikes), expected(spikes, PER_NEURON), atol=1e-5)
