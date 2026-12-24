"""Learning rates of the multicompartment rules: one per weight, scale_learning_rates.

Rates per weight are compared with ``shape_reference.py``, a loop over all synapses in
double precision. Each docstring names the deliberate errors that its test was seen to
catch.
"""

import copy
import functools
import io
import itertools
import math
import warnings

import numpy as np
import pytest
import torch
from shape_reference import RuleReference, conv, dense, local

from bindsnet.learning import MCC_learning as M
from bindsnet.learning import learning as L
from bindsnet.network import Network
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense, Local

# Most layers here keep their default time constants, of which the rule warns.
pytestmark = pytest.mark.filterwarnings("ignore:Rmax. tc_trace")

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]
RULES = {
    "PostPre": M.PostPre,
    "WeightDependentPostPre": M.WeightDependentPostPre,
    "Hebbian": M.Hebbian,
    "DiehlAndCook": M.DiehlAndCook,
    "MSTDP": M.MSTDP,
    "MSTDPET": M.MSTDPET,
    "Rmax": M.Rmax,
}
# Largest rate, pre and post: most weights stay off the limits.
NU = {
    "PostPre": (0.01, 0.02),
    "WeightDependentPostPre": (0.02, 0.04),
    "Hebbian": (0.003, 0.004),
    "DiehlAndCook": (0.5, 0.02),
    "MSTDP": (0.05, 0.5),
    "MSTDPET": (0.5, 0.5),
    "Rmax": (0.03, 0.5),
}
# Shape, source layer, target layer, the reference's synapses.
SHAPES = {
    "dense": (Dense, (7,), (5,), lambda: dense(7, 5)),
    "conv1d": (
        lambda: Conv(3, 2, 1, 2),
        (2, 7),
        (3, 3),
        lambda: conv(2, (7,), 3, (3,), (2,), (1,), (2,)),
    ),
    "conv2d": (
        lambda: Conv((3, 2), 1, (1, 0), 1),
        (2, 4, 5),
        (2, 4, 4),
        lambda: conv(2, (4, 5), 2, (3, 2), (1, 1), (1, 0), (1, 1)),
    ),
    "conv3d": (
        lambda: Conv((2, 1, 3), 1, 0, 1),
        (2, 3, 2, 4),
        (2, 2, 2, 2),
        lambda: conv(2, (3, 2, 4), 2, (2, 1, 3), (1,) * 3, (0,) * 3, (1,) * 3),
    ),
    "local1d": (
        lambda: Local(3, 2, 2),
        (2, 7),
        (2, 3),
        lambda: local(2, (7,), 2, (3,), (2,)),
    ),
    "local2d": (
        lambda: Local((3, 2), 1, 2),
        (2, 4, 4),
        (2, 2, 3),
        lambda: local(2, (4, 4), 2, (3, 2), (1, 1)),
    ),
    "local3d": (
        lambda: Local((2, 1, 2), 1, 2),
        (2, 3, 2, 3),
        (2, 2, 2, 2),
        lambda: local(2, (3, 2, 3), 2, (2, 1, 2), (1, 1, 1)),
    ),
}
synapses = functools.cache(lambda shape: SHAPES[shape][3]())
STORED = ("full", "sparse", "masked")  # the last two only for a dense connection
KINDS = [("dense", s) for s in STORED] + [(s, "full") for s in SHAPES if s != "dense"]
kinds = pytest.mark.parametrize("shape, stored", KINDS)


def _uniform(*shape, seed=0, low=0.0, high=1.0):
    g = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(*shape, generator=g)


def _present(shape, stored):
    """True where there is a weight, or None: everywhere."""
    if stored == "full":
        return None
    return _uniform(*synapses(shape).param_shape, seed=9) < 0.5


def _layers(rule, *shapes, **options):
    """``Rmax`` asks for neurons that spike at random, and for traces that add up."""
    nodes = SRM0Nodes if rule == "Rmax" else LIFNodes
    traces = {"traces": True, "traces_additive": rule == "Rmax"}
    return (
        Input(shape=shapes[0], **traces),
        nodes(shape=shapes[1], **traces, **options),
    )


def _connect(shape, rule, nu, stored="full", batch=1, w0=None, device="cpu", **options):
    make, source, target, _ = SHAPES[shape]
    layers = _layers(rule, source, target)
    for layer in layers:
        layer.set_batch_size(batch)
        layer.compute_decays(0.5)
    w0 = _uniform(*synapses(shape).param_shape) if w0 is None else w0
    present = _present(shape, stored)
    if present is not None:
        w0 = w0 * present
    options = {"range": [0.0, 1.0], **options}
    weight = tf.Weight(
        "w",
        w0.clone(),
        value_dtype=w0.dtype,
        learning_rule=RULES.get(rule, rule),
        nu=nu,
        sparse=stored == "sparse",
        mask=~present if stored == "masked" else None,
        **options,
    )
    conn = T.MulticompartmentConnection(
        *layers, device=device, pipeline=[weight], topology=make()
    )
    conn.dt = 0.5
    return conn.to(device)


def _activity(shape, steps, batch=1, seed=0):
    """Spikes and traces of both sides for some steps, and the probability of a target
    spike, unrelated to each other."""
    sizes = SHAPES[shape][1:3] if isinstance(shape, str) else shape
    g, other = (torch.Generator().manual_seed(n) for n in (seed, seed + 99))
    sides = [(batch, *size) for size in sizes]
    for _ in range(steps):
        s = [torch.rand(side, generator=g) < 0.4 for side in sides]
        x = [torch.rand(side, generator=g) for side in sides]
        yield (*s, *x, torch.rand(sides[1], generator=other))


def _learn(conn, activity, reward=0.7):
    device = conn.w.device
    s_pre, s_post, x_pre, x_post, p_post = (a.to(device) for a in activity)
    conn.source.s, conn.target.s = s_pre, s_post
    conn.source.x, conn.target.x = x_pre, x_post
    conn.compute(s_pre)  # ``Rmax`` reads the trace of the spikes it delivers
    conn.target.s_prob = p_post
    conn.update(learning=True, reward=reward)


def _rates(rule, form, seed=5):
    """A pair of rates per weight; a tenth of them are 0."""
    pair = [_uniform(*form, seed=seed + i, high=NU[rule][i]) for i in (0, 1)]
    return [nu * (_uniform(*form, seed=seed + 2) > 0.1) for nu in pair]


# --- Rates per weight -----------------------------------------------------------------

OPTIONS = {
    "plain": {},
    "mean over the batch": {"reduction": torch.mean},
    "averaged": {"average_update": 1},  # the mean of one update is that update
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule", RULES)
@kinds
def test_rates_per_weight_match_the_reference(
    shape, stored, rule, batch, option, device
):
    """Every rule on every shape, with rewards for all samples and per sample.

    Caught: the two rates exchanged; the first rate for all; the rates of another stored
    weight; ``dt`` left out of ``MSTDPET``; the reward left out for a reward per sample.
    """
    if option == "averaged" and rule not in ("PostPre", "MSTDP", "MSTDPET"):
        pytest.skip("this rule does not average")
    form, given = synapses(shape).param_shape, OPTIONS[option]
    nu, w0 = _rates(rule, form), _uniform(*form)
    own = {"x_tar": 0.0, "mu": 1.0} if rule == "DiehlAndCook" else {}
    for each in (False, True):
        conn = _connect(shape, rule, nu, stored, batch, w0, device, **given)
        start = conn.w.to_dense().cpu().clone()
        reference = RuleReference(
            synapses(shape),
            start,
            rule,
            [n.double() for n in nu],
            0.0,
            1.0,
            dt=0.5,
            reduction="mean" if "reduction" in given else "sum",
            stored=_present(shape, stored),
            **own,
        )
        rewards = (
            torch.linspace(-1.0, 2.0, batch) if each else torch.full((batch,), 0.7)
        )
        reward = rewards.view(-1, 1, 1).to(device) if each else 0.7
        for t, activity in enumerate(_activity(shape, 5, batch)):
            _learn(conn, activity, reward)
            torch.testing.assert_close(
                conn.w.to_dense().cpu().double(),
                reference.step(*activity[:4], reward=rewards, p_post=activity[4]),
                rtol=0,
                atol=3e-6,
                msg=lambda m: f"reward per sample {each}, step {t}: {m}",
            )
        change = (conn.w.to_dense().cpu() - start).abs().max()
        assert change > 3e-4  # 100 times the tolerance


FORMS = {  # for the weights ``[7, 5]``
    "per source, and a number": lambda: ([7, 1], None),
    "per target, for both": lambda: ([1, 5], [1, 5]),
    "a number, and per weight": lambda: (None, [7, 5]),
    "per source, and per target": lambda: ([7, 1], [1, 5]),
}


@pytest.mark.parametrize("stored", STORED)
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("form", FORMS)
def test_shared_rates(form, rule, stored):
    """Rates with 1 for a dimension, and a number next to them, act as the full ones.

    Caught: a row of rates read along the sources; the number put on the wrong side.
    """
    sizes = FORMS[form]()
    nu = [
        NU[rule][i] if size is None else _uniform(*size, seed=i, high=NU[rule][i])
        for i, size in enumerate(sizes)
    ]
    full = [torch.as_tensor(n).expand(7, 5).clone() for n in nu]
    a, b = (_connect("dense", rule, n, stored, batch=2) for n in (nu, full))
    for activity in _activity("dense", 5, batch=2):
        _learn(a, activity)
        _learn(b, activity)
    torch.testing.assert_close(a.w.to_dense(), b.w.to_dense(), rtol=0, atol=2e-7)
    start = _connect("dense", rule, nu, stored).w.to_dense()
    assert not torch.equal(a.w.to_dense(), start)


@pytest.mark.parametrize("rule", RULES)
@kinds
def test_equal_rates_are_one_number(shape, stored, rule):
    """Caught: the sign of the pre-synaptic term lost for rates per weight."""
    form = synapses(shape).param_shape
    nu = [torch.full(form, n) for n in NU[rule]]
    a, b = (_connect(shape, rule, n, stored, batch=2) for n in (nu, NU[rule]))
    for activity in _activity(shape, 5, batch=2):
        _learn(a, activity)
        _learn(b, activity)
    torch.testing.assert_close(a.w.to_dense(), b.w.to_dense(), rtol=0, atol=1e-6)


def test_forms_of_nu():
    """What a connection takes as ``nu``, also by the functions with the old arguments
    and by assigning; a tensor is copied.

    Caught: the first rate for all; the caller's tensor kept, which the caller may change.
    """
    a, b = _uniform(7, 5, seed=1), _uniform(7, 5, seed=2)
    want = torch.stack((a, b))
    layers = Input(n=7, traces=True), LIFNodes(n=5, traces=True)
    for nu in ((a, b), [a, b], want.clone(), want.numpy(), [a.numpy(), b.double()]):
        rule = T.MCC_Connection(*layers, nu=nu, update_rule=M.PostPre).update_rule
        assert torch.equal(rule.nu, want) and rule.nu.dtype == torch.float32
    rule = _connect("dense", "PostPre", (a, b)).update_rule
    a.fill_(7.0)
    assert torch.equal(rule.nu, want)
    rule.nu = given = want.clone()
    given.fill_(7.0)
    assert torch.equal(rule.nu, want)
    rule.nu = 0.25
    assert rule.nu.tolist() == [0.25, 0.25]
    rule.nu = (0.5, torch.tensor([[0.125]]))
    assert rule.nu.tolist() == [0.5, 0.125]
    rule.nu = (0.5, b)
    assert torch.equal(rule.nu, torch.stack((torch.full((7, 5), 0.5), b)))


@pytest.mark.parametrize(
    "nu, message",
    [
        ((0.1,), "or a pair .* not 1"),
        ((0.1, 0.2, 0.3), "or a pair .* not 3"),
        ((0.1, torch.ones(5)), r"shape \(5,\) do not fit"),  # per source or target?
        ((torch.ones(5, 7), 0.1), r"shape \(5, 7\) do not fit"),
        ((0.1, torch.ones(2, 7, 5)), r"shape \(2, 7, 5\) do not fit"),
    ],
)
def test_what_nu_refuses(nu, message):
    """Caught: no check of the form."""
    with pytest.raises(ValueError, match=message):
        _connect("dense", "PostPre", nu)


@pytest.mark.parametrize("side", [0, 1])
def test_a_side_without_rates_costs_nothing(side):
    """Rates that are all 0 skip their side, as the number 0 does; until they change, in
    place too.

    Caught: no look at the rates; the first answer kept for good.
    """
    nu = [torch.zeros(7, 5), torch.zeros(7, 5)]
    nu[side] += 0.1
    conn, calls = _connect("dense", "PostPre", nu), []
    add = conn.update_rule.add
    conn.update_rule.add = lambda *a, **k: calls.append(a[4]) or add(*a, **k)
    activity = list(_activity("dense", 3))
    _learn(conn, activity[0])
    assert calls == [("_pre", "_post")[side]]
    conn.update_rule.nu[1 - side, 0, 0] = 0.1
    _learn(conn, activity[1])
    assert calls[1:] == ["_pre", "_post"]
    conn.update_rule.nu = (0.0, 0.0)
    _learn(conn, activity[2])
    assert len(calls) == 3


def test_rates_stay_with_their_weight_when_others_are_stored():
    """A sparse weight that gets another pattern keeps the rate of each pair.

    Caught: the rates of the stored weights picked once, at the first step.
    """
    nu = _rates("PostPre", (7, 5))
    conn = _connect("dense", "PostPre", nu, "sparse")
    _learn(conn, next(_activity("dense", 1)))
    new = _uniform(7, 5, seed=3) * (_uniform(7, 5, seed=4) < 0.5)
    conn.w = new.to_sparse()
    full = _connect("dense", "PostPre", nu, w0=new)
    for activity in _activity("dense", 4):
        _learn(conn, activity)
        _learn(full, activity)
    got = conn.w.to_dense()
    torch.testing.assert_close(got[new != 0], full.w[new != 0], rtol=0, atol=2e-7)
    assert not torch.allclose(got, new)


OLD = {
    "conv1d": (T.Conv1dConnection, T.MCC_Conv1dConnection, (3,), (1, 7), (2, 5)),
    "conv2d": (T.Conv2dConnection, T.MCC_Conv2dConnection, (3,), (2, 5, 5), (2, 3, 3)),
    "local1d": (
        T.LocalConnection1D,
        T.MCC_LocalConnection1D,
        (3, 1, 2),
        (1, 7),
        (2, 5),
    ),
    "local2d": (
        T.LocalConnection2D,
        T.MCC_LocalConnection2D,
        (3, 1, 2),
        (1, 5, 5),
        (2, 3, 3),
    ),
    "dense": (T.Connection, T.MCC_Connection, (), (7,), (5,)),
}


@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("shape", OLD)
def test_rates_per_weight_match_the_old_classes(shape, rule, batch):
    """With one sample bit for bit, but for the reward rules, whose products are made in
    another order. (The old ``PostPre`` stops with an error on ``Connection``.)

    Caught: the rate multiplied into the trace first, for ``Hebbian`` on ``Connection``.
    """
    if (shape, rule) == ("dense", "PostPre"):
        pytest.skip("the old rule cannot do this")
    if shape != "dense" and rule in ("DiehlAndCook", "Rmax"):
        pytest.skip("the old rule refuses this shape")
    old, new, geometry, *sizes = OLD[shape]
    conns = []
    for build, module in ((old, L), (new, M)):
        layers = _layers(rule, *sizes)
        for layer in layers:
            layer.set_batch_size(batch)
        form = conns[0].w.shape if conns else build(*layers, *geometry).w.shape
        conn = build(
            *layers,
            *geometry,
            nu=_rates(rule, form),
            update_rule=getattr(module, rule),
            w=_uniform(*form),
            wmin=0.0,
            wmax=1.0,
        )
        conn.dt = 1.0
        conns.append(conn)
    start = conns[0].w.clone()
    for activity in _activity(sizes, 10, batch):
        for conn in conns:
            _learn(conn, activity)
    exact = batch == 1 and rule not in ("MSTDP", "MSTDPET")
    limits = {"rtol": 0, "atol": 0 if exact else 2e-6}
    torch.testing.assert_close(conns[1].w, conns[0].w, **limits)
    assert (conns[0].w - start).abs().max() > 2e-4


# --- scale_learning_rates -------------------------------------------------------------

FACTORS = {"half": 0.5, "pair": (0.5, 0.25), "off": 0.0}


def _changes(conn, activity):
    """What one more step adds to the weights."""
    before = conn.w.to_dense().clone()
    _learn(conn, activity)
    return conn.w.to_dense() - before


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("each", [False, True])
@pytest.mark.parametrize("rule", RULES)
@kinds
def test_half_the_rate_is_half_the_change(
    shape, stored, rule, each, batch, dtype, device
):
    """One step from the same weights and traces, with the rate as it is, halved, and with
    a factor for each side.

    Caught: a factor on one side only; the pair exchanged; a rule that reads a copy of
    its rates made when it was built.
    """
    form = synapses(shape).param_shape
    w0 = _uniform(*form, low=0.4, high=0.6).to(dtype)  # far from the limits
    steps = list(_activity(shape, 3, batch))

    def change(factor, nu=NU[rule]):
        if each:
            nu = [torch.as_tensor(n) * _uniform(*form, seed=5) for n in nu]
        conn = _connect(shape, rule, nu, stored, batch, w0, device, range=[-9.0, 9.0])
        w = conn.w.to_dense().clone()
        for activity in steps[:2]:  # the traces of the reward rules
            _learn(conn, activity, reward=0.0)
            conn.w = w if stored != "sparse" else w.to_sparse()
        if factor is not None:
            conn.update_rule.scale_learning_rates(factor)
        return _changes(conn, steps[2])

    # In double precision the sums are exact to about 1e-16; in float32 to 6e-8.
    near = functools.partial(
        torch.testing.assert_close, rtol=0, atol=1e-7 if dtype == torch.float32 else 0
    )
    if dtype == torch.float64:
        near = functools.partial(torch.testing.assert_close, rtol=0, atol=1e-14)
    whole = change(None)
    assert whole.abs().max() > 1e-3
    near(change(0.5), 0.5 * whole)
    near(change(0.0), 0.0 * whole)
    sides = [change(None, nu) for nu in ((NU[rule][0], 0.0), (0.0, NU[rule][1]))]
    if rule == "DiehlAndCook":
        near(change((0.5, 0.25)), 0.25 * whole)
    elif rule in ("MSTDP", "MSTDPET", "Rmax"):
        near(change((0.5, 0.25)), 0.5 * whole)
    else:
        near(change((0.5, 0.25)), 0.5 * sides[0] + 0.25 * sides[1])


def test_noop_is_untouched():
    """``decay`` is not a learning rate. Caught: the decay scaled."""
    conn = _connect("dense", None, None, decay=0.1)
    w = conn.w.clone()
    conn.update_rule.scale_learning_rates(0.5)
    _learn(conn, next(_activity("dense", 1)))
    torch.testing.assert_close(conn.w, w * 0.9)


@pytest.mark.parametrize(
    "factor", [(1.0, 2.0, 3.0), (), float("nan"), (0.5, float("inf")), [[0.5, 0.5]]]
)
def test_what_scale_learning_rates_refuses(factor):
    """Before a rate changes. Caught: no check."""
    rule = _connect("dense", "PostPre", NU["PostPre"]).update_rule
    with pytest.raises(
        ValueError, match="scale_learning_rates takes one number, or a pair"
    ):
        rule.scale_learning_rates(factor)
    torch.testing.assert_close(rule.nu, torch.tensor(NU["PostPre"]))


def test_scaling_many_times():
    """0.99 after each of 500 samples. Caught: every call starting from the first rate."""
    rule = _connect("dense", "PostPre", NU["PostPre"]).update_rule
    for _ in range(500):
        rule.scale_learning_rates(0.99)
    want = torch.tensor(NU["PostPre"]) * 0.99**500
    torch.testing.assert_close(rule.nu, want, rtol=5e-5, atol=0)


def _network(rule="PostPre", nu=None, extra=False, batch=1):
    torch.manual_seed(0)
    net = Network(batch_size=batch)
    for name, layer in zip("ab", _layers(rule, (7,), (5,), thresh=-60.0)):
        net.add_layer(layer, name)
    nu = (0.01, 0.02) if nu is None else nu
    weight = tf.Weight(
        "w",
        _uniform(7, 5),
        range=[0.0, 1.0],
        learning_rule=RULES.get(rule, rule),
        nu=nu,
    )
    pipeline = [weight]
    if extra:
        value = _uniform(7, 5, seed=2)
        pipeline.append(tf.Probability("p", value, learning_rule=M.PostPre, nu=nu))
    conn = T.MulticompartmentConnection(
        net.layers["a"], net.layers["b"], "cpu", pipeline
    )
    net.add_connection(conn, "a", "b")
    return net, conn


def _run(net, steps=20, seed=1):
    g = torch.Generator().manual_seed(seed)
    s = torch.rand(steps, net.batch_size, 7, generator=g) < 0.5
    device = net.connections[("a", "b")].w.device
    torch.manual_seed(seed)  # the spikes of SRM0Nodes
    net.run({"a": s.to(device)}, time=steps, reward=0.5)


def test_network_scales_every_multicompartment_rule():
    """Every feature of every such connection, once; a rule of the older classes is named
    in a warning and keeps its rate, one without a rule is not mentioned.

    Caught: only the first feature; only the ``Weight``; a silent old connection; a
    warning for every old connection.
    """
    net, conn = _network(extra=True)
    a, b = net.layers["a"], net.layers["b"]
    learns = T.Connection(b, b, nu=(0.5, 0.5), update_rule=L.PostPre)
    net.add_connection(learns, "b", "b")
    net.add_connection(T.Connection(b, a), "b", "a")
    with pytest.warns(UserWarning, match=r"rates of \[\('b', 'b'\)\]"):
        net.scale_learning_rates((0.5, 0.25))
    for f in conn.pipeline:
        torch.testing.assert_close(f.learning_rule.nu, torch.tensor([0.005, 0.005]))
    assert learns.update_rule.nu.tolist() == [0.5, 0.5]

    net, _ = _network()
    net.add_connection(T.Connection(net.layers["b"], net.layers["a"]), "b", "a")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net.scale_learning_rates(0.5)


def test_a_rule_that_two_features_use_is_scaled_once():
    """``Updating`` runs the rule of its parent, and a linked feature reads its value.

    Caught: a feature's parent scaled as well.
    """
    net, conn = _network()
    weight = conn.pipeline[0]
    conn.append_pipeline(tf.Intensity("i"))
    conn.pipeline[1].link(weight)
    conn.append_pipeline(tf.Updating("u", parent_feature=weight))
    net.scale_learning_rates(0.5)
    torch.testing.assert_close(conn.update_rule.nu, torch.tensor([0.005, 0.01]))


def test_a_reset_keeps_the_scaled_rates():
    """Caught: a reset that brings the first rates back."""
    net, conn = _network()
    net.scale_learning_rates(0.5)
    net.reset_state_variables()
    torch.testing.assert_close(conn.update_rule.nu, torch.tensor([0.005, 0.01]))


EACH = [_uniform(7, 5, seed=1, high=0.02), _uniform(7, 5, seed=2, high=0.02)]


@pytest.mark.parametrize("nu", [None, EACH], ids=["numbers", "per weight"])
@pytest.mark.parametrize("rule", RULES)
def test_saving_keeps_the_scaled_rates(rule, nu):
    """A ``state_dict`` from the middle of a run, a pickled network and a copy go on as the
    network itself. An unscaled network saves no rates, so its file has the keys of old.

    Caught: rates saved only for a rule with traces; rates not saved; always saved.
    """
    net, conn = _network(rule, nu)
    assert not any("nu" in key.split(".") for key in net.state_dict())
    _run(net)
    net.scale_learning_rates((0.5, 0.25))
    loaded, twin = _network(rule, nu)
    loaded.load_state_dict(net.state_dict())
    assert torch.equal(twin.update_rule.nu, conn.update_rule.nu)
    others = {"loaded": loaded, "cloned": net.clone(), "copied": copy.deepcopy(net)}
    # The layers' own state is the same: only the reward rules carry a history.
    for other in others.values():
        other.reset_state_variables()
    net.reset_state_variables()
    before = conn.w.clone()
    _run(net, seed=2)
    assert not torch.equal(conn.w, before)
    for name, other in others.items():
        _run(other, seed=2)
        assert torch.equal(other.connections[("a", "b")].w, conn.w), name
        assert set(other.state_dict()) == set(net.state_dict()), name


@pytest.mark.parametrize("nu", [None, EACH], ids=["numbers", "per weight"])
def test_a_file_without_rates_brings_the_first_ones_back(nu):
    """The file is from a network that was never scaled, so its rates are those of the
    construction. The same after a file with rates was loaded.

    Caught: the scaled rates kept; the rates of the first file kept.
    """
    net, conn = _network(nu=nu)
    first, unscaled = conn.update_rule.nu.clone(), copy.deepcopy(net.state_dict())
    net.scale_learning_rates(0.5)
    net.scale_learning_rates(0.5)
    scaled = copy.deepcopy(net.state_dict())
    net.load_state_dict(unscaled)
    assert torch.equal(conn.update_rule.nu, first)
    net.load_state_dict(scaled)
    assert torch.equal(conn.update_rule.nu, first * 0.25)
    net.load_state_dict(unscaled)
    assert torch.equal(conn.update_rule.nu, first)
    assert set(net.state_dict()) == set(unscaled)


def test_rates_of_another_rule_are_not_taken():
    """A network with another rule, or none, takes only the weights of a file. Caught: a
    key that does not name the rule."""
    net, conn = _network("PostPre")
    net.scale_learning_rates(0.5)
    for rule in ("Hebbian", "MSTDP", M.NoOp):
        other, twin = _network(rule, (0.3, 0.4))
        other.load_state_dict(net.state_dict())
        assert torch.equal(twin.w, conn.w)
        if rule != M.NoOp:
            torch.testing.assert_close(twin.update_rule.nu, torch.tensor([0.3, 0.4]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("nu", [None, EACH], ids=["numbers", "per weight"])
@pytest.mark.parametrize("rule", RULES)
def test_scaled_rates_move_with_the_network(rule, nu):
    """To a GPU, scaled there, and back; a file from the GPU loads on the CPU. Two numbers
    stay on the CPU, where they are read without a wait.

    Caught: rates per weight left behind; a pair of numbers moved; the first rates left on
    the other device.
    """
    net, conn = _network(rule, nu)
    first = conn.update_rule.nu.clone()
    unscaled = copy.deepcopy(net.state_dict())
    net.scale_learning_rates(0.5)
    net.to("cuda")
    home = "cpu" if nu is None else "cuda"
    assert conn.update_rule.nu.device.type == home
    _run(net)
    net.scale_learning_rates(0.5)
    buffer = io.BytesIO()
    torch.save(net.state_dict(), buffer)
    buffer.seek(0)
    other, twin = _network(rule, nu)
    other.load_state_dict(torch.load(buffer))
    assert twin.update_rule.nu.device.type == "cpu"
    assert torch.equal(twin.update_rule.nu, first * 0.25)
    net.load_state_dict(unscaled)
    assert conn.update_rule.nu.device.type == home
    assert torch.equal(conn.update_rule.nu.cpu(), first)
    net.to("cpu")
    _run(net)


@pytest.mark.parametrize("nu", [None, EACH], ids=["numbers", "per weight"])
def test_rates_keep_their_type(nu):
    """``net.double()`` changes the weights only, as for every tensor of a rule. Caught:
    rates in the type of the weights."""
    net, conn = _network(nu=nu)
    net.scale_learning_rates(0.5)
    net.double()
    assert conn.w.dtype == torch.float64
    assert conn.update_rule.nu.dtype == torch.float32


def test_a_rule_of_the_users_own():
    """A rule that hands ``self.nu`` to ``add`` works with rates per weight and
    ``scale_learning_rates`` without a change, also on a sparse weight.

    Caught: ``add`` that takes only numbers.
    """

    class PostOnly(M.MCC_LearningRule):
        def update(self, **kwargs):
            c = self.connection
            self.add(c.pre("x"), c.post("s"), self.nu[1], 1.0)
            super().update(**kwargs)

    nu = _rates("PostPre", (7, 5))
    for stored in STORED:
        a = _connect("dense", PostOnly, nu, stored)
        b = _connect("dense", "PostPre", (0.0, nu[1]), stored)
        start = a.w.to_dense().clone()
        for conn, activity in itertools.product((a, b), _activity("dense", 3)):
            conn.update_rule.scale_learning_rates(0.5)
            _learn(conn, activity)
        assert torch.equal(a.w.to_dense(), b.w.to_dense())
        assert not torch.equal(a.w.to_dense(), start)


def test_scaling_is_seen_through_numpy_factors():
    """``np.float64`` and a tensor. Caught: only numbers of Python."""
    rule = _connect("dense", "PostPre", (0.5, 0.5)).update_rule
    rule.scale_learning_rates(np.float64(0.5))
    rule.scale_learning_rates(torch.tensor([0.5, 0.25]))
    rule.scale_learning_rates(np.array([1.0, 0.5]))
    assert rule.nu.tolist() == [0.125, 0.03125]
    assert math.isclose(rule.learning_rate(1), 0.03125)
