"""The multicompartment rule ``WeightDependentPostPre`` on every connection shape.

Source: Morrison, Diesmann & Gerstner (2008), *Biol. Cybern.* 98:459-478. A spike of
either side leaves a trace (eqs. 11 and 12); a target spike raises the weight by
``F+(w) x_pre`` (eq. 13) and a source spike lowers it by ``F-(w) x_post`` (eq. 14). The
soft limits are the paper's multiplicative rule (Sect. 4.1.1.1), ``F+ = lambda (1 - w)``
and ``F- = lambda alpha w`` for weights from 0 to 1, written for weights from ``wmin`` to
``wmax``: ``F+ = nu[1] (wmax - w)`` and ``F- = nu[0] (w - wmin)``.

The first part compares the rule with ``shape_reference.py``, a loop over all synapses in
double precision, and with numbers worked out by hand. The second part compares it with
the rule of the same name of the older connection classes: with ``torch.equal`` for one
sample on a CPU, else within the limits of ``test_mcc_equivalence.py``. Each docstring
names deliberate errors that its test was seen to catch.
"""

import copy
import functools
import io
import math
import warnings

import numpy as np
import pytest
import torch
from shape_reference import RuleReference, conv, dense, local
from torch.utils._python_dispatch import TorchDispatchMode

from bindsnet.learning import MCC_learning as M
from bindsnet.learning import learning as L
from bindsnet.network import Network
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.shapes import Conv, Dense, Local, MaxPool, Mean

RULE = "WeightDependentPostPre"
INF = float("inf")
NU = (0.03, 0.05)  # unequal, so an exchanged rate shows
# Sums of up to about 100 products near 1, in float32.
ATOL, RTOL = 1e-5, 1e-6
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_gpu)]


@pytest.fixture(autouse=True)
def every_size_is_large(monkeypatch):
    """So that the small matrices of these tests take the step of the large ones."""
    monkeypatch.setattr(M.MCC_LearningRule, "_large_from", 0)


def _uniform(*shape, seed=0, low=0.0, high=1.0):
    g = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(*shape, generator=g)


# --- The rule against the equations ---------------------------------------------------

# synapses, source layer, target layer, topology
SHAPES = {
    "dense": (lambda: dense(7, 5), (7,), (5,), Dense),
    "conv 1d": (
        lambda: conv(2, (9,), 3, (3,), (2,), (1,), (2,)),
        (2, 9),
        (3, 4),
        lambda: Conv(3, 2, 1, 2),
    ),
    "conv 2d": (
        lambda: conv(2, (5, 6), 3, (3, 2), (2, 1), (1, 0), (1, 2)),
        (2, 5, 6),
        (3, 3, 4),
        lambda: Conv((3, 2), (2, 1), (1, 0), (1, 2)),
    ),
    "conv 3d": (
        lambda: conv(2, (3, 4, 3), 2, (2, 3, 1), (1, 1, 2), (0, 1, 0), (1, 1, 1)),
        (2, 3, 4, 3),
        (2, 2, 4, 2),
        lambda: Conv((2, 3, 1), (1, 1, 2), (0, 1, 0)),
    ),
    "local 1d": (
        lambda: local(2, (7,), 3, (3,), (2,)),
        (2, 7),
        (3, 3),
        lambda: Local(3, 2, 3),
    ),
    "local 2d": (
        lambda: local(3, (5, 6), 2, (3, 2), (1, 2)),
        (3, 5, 6),
        (2, 3, 3),
        lambda: Local((3, 2), (1, 2), 2),
    ),
    "local 3d": (
        lambda: local(2, (4, 3, 5), 2, (2, 1, 3), (1, 2, 1)),
        (2, 4, 3, 5),
        (9, 4),  # the form of the target layer means nothing here
        lambda: Local((2, 1, 3), (1, 2, 1), 2),
    ),
}
# "sparse" and "masked" are the dense shape with about half of the weights missing.
ALL = pytest.mark.parametrize("name", [*SHAPES, "sparse", "masked"])
BATCH = pytest.mark.parametrize("batch", [1, 3])


class Case:
    def __init__(self, name):
        kind = "dense" if name in ("sparse", "masked") else name
        synapses, self.source, self.target, self.topology = SHAPES[kind]
        self.synapses = synapses()
        self.param = self.synapses.param_shape
        assert math.prod(self.source) == self.synapses.n_source
        assert math.prod(self.target) == self.synapses.n_target
        self.sparse, self.present, self.how = name == "sparse", None, {}
        if kind != name:
            self.present = _uniform(*self.param, seed=9) < 0.5
            self.how = {"sparse": True} if self.sparse else {"mask": ~self.present}

    def weights(self, low=0.0, high=1.0):
        w = _uniform(*self.param, low=low, high=high)
        return w if self.present is None else w * self.present

    def connection(self, w, batch=1, dt=1.0, **options):
        """The rule on a ``Weight`` feature. The layers get their activity by hand."""
        source = Input(shape=self.source, traces=True)
        target = LIFNodes(shape=self.target, traces=True)
        source.set_batch_size(batch)
        target.set_batch_size(batch)
        options = {"learning_rule": M.WeightDependentPostPre, "nu": NU, **options}
        weight = tf.Weight("w", w.clone(), **self.how, **options)
        c = T.MulticompartmentConnection(
            source, target, device="cpu", pipeline=[weight], topology=self.topology()
        )
        c.dt = dt
        return c

    def activity(self, steps, batch=1, seed=0):
        """Spikes and traces of both sides for some steps, unrelated to each other."""
        g = torch.Generator().manual_seed(seed)
        sides = (batch, *self.source), (batch, *self.target)
        for _ in range(steps):
            s = [torch.rand(side, generator=g) < 0.4 for side in sides]
            x = [torch.rand(side, generator=g) for side in sides]
            yield (*s, *x)

    def reference(self, w, low, high, nu=NU, **options):
        return RuleReference(
            self.synapses, w, RULE, nu, low, high, stored=self.present, **options
        )

    def signs(self, w):
        """The sign of the source neuron of each weight, that of the sum of the weights
        that leave it. On a convolution it is that of the input channel.
        """
        if self.topology().__class__ is Conv:
            total = w.sum((0, *range(2, w.dim())), keepdim=True)
            return (total >= 0).expand(w.shape)
        y = self.synapses
        total = y.matrix(w).sum(1)
        assert ((total == 0) | (total.abs() > 1e-3)).all()  # not decided by rounding
        positive = torch.zeros(math.prod(self.param), dtype=torch.bool)
        positive[y.weight] = (total >= 0)[y.source]
        return positive.view(self.param)


case = functools.cache(Case)


def _learn(c, activity):
    """One learning step with the given activity on the two layers."""
    s_pre, s_post, x_pre, x_post = (a.to(c.w.device) for a in activity)
    c.source.s, c.target.s = s_pre, s_post
    c.source.x, c.target.x = x_pre, x_post
    c.update(learning=True)


def _close(w, want, msg="", atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(
        w.detach().to_dense().cpu().double(),
        want.detach().cpu().double(),
        rtol=rtol,
        atol=atol,
        msg=lambda m: f"{msg} {m}",
    )


def _moved(a, b):
    """What a test measures is far larger than its tolerance."""
    assert (a.detach().to_dense().cpu() - b.cpu()).abs().max() > 100 * ATOL


# s_pre, s_post, x_pre, x_post of each sample, and the weight after the step. It starts at
# 0.5 between -1 and 3, with nu = (0.1, 0.2): there is 1.5 of room below, and 2.5 above.
BY_HAND = {
    "nothing": ([(0, 0, 1.0, 1.0)], 0.5),
    "source spike": ([(1, 0, 0.25, 0.5)], 0.5 - 0.1 * 1.5 * 0.5),
    "target spike": ([(0, 1, 0.25, 0.5)], 0.5 + 0.2 * 2.5 * 0.25),
    "both": ([(1, 1, 0.25, 0.5)], 0.5 - 0.075 + 0.125),
    "two samples": ([(1, 0, 0.0, 0.5), (0, 1, 0.25, 0.0)], 0.5 - 0.075 + 0.125),
}


@pytest.mark.parametrize("which", BY_HAND)
@pytest.mark.parametrize("dt", [1.0, 0.5])
def test_one_weight_by_hand(which, dt):
    """Also the reference. A step has no ``dt`` in it: the change belongs to a spike.

    Caught: the two factors exchanged; the second term worked out from the weight that the
    first one changed; the rates exchanged; a factor ``dt``.
    """
    samples, want = BY_HAND[which]
    activity = [torch.tensor(a).view(-1, 1) for a in zip(*samples)]
    source, target = Input(n=1, traces=True), LIFNodes(n=1, traces=True)
    for layer in (source, target):
        layer.set_batch_size(len(samples))
    weight = tf.Weight(
        "w",
        torch.tensor([[0.5]]),
        range=[-1.0, 3.0],
        learning_rule=M.WeightDependentPostPre,
        nu=(0.1, 0.2),
    )
    c = T.MulticompartmentConnection(source, target, device="cpu", pipeline=[weight])
    c.dt = dt
    _learn(c, activity)
    reference = RuleReference(
        dense(1, 1), [[0.5]], RULE, (0.1, 0.2), -1.0, 3.0, dt=dt
    ).step(*activity)
    assert reference.item() == pytest.approx(want, abs=1e-12)
    assert c.w.item() == pytest.approx(want, abs=1e-6)


# "limits" and "signs" are for the test; the rest goes to the feature.
OPTIONS = {
    "plain": {},
    "limits around the weights": {"limits": (-0.5, 2.0)},
    "limits per weight and decay": {"limits": "each", "decay": 0.01},
    "upper limit per weight": {"limits": "upper"},
    "signs": {"limits": (-1.0, 1.0), "signs": True},
    "mean over the batch": {"reduction": torch.mean},
    "own reduction": {"reduction": lambda x, dim: x.sum(dim) / len(x)},
    "source spikes only": {"nu": (0.05, 0.0)},
    "target spikes only": {"nu": (0.0, 0.05)},
}


@ALL
@BATCH
@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("device", DEVICES)
def test_rule_matches_reference(name, option, batch, device):
    """Compared after each of 12 steps. A missing weight, stored or masked, stays 0.

    Caught: the factors or the rates exchanged; the second term from changed weights; a
    factor ``dt``; the batch averaged; a missing weight that grows; a masked weight that
    grows; the limit of another weight for a sparse one; the lower limit taken for 0; the
    rule without the decay and the limits of the base class.
    """
    c, given = case(name), dict(OPTIONS[option])
    signed, limits = given.pop("signs", False), given.pop("limits", (0.0, 1.0))
    if signed and c.sparse:
        pytest.skip("signs need a dense weight")
    low, high = (-1.0, 1.0) if signed else (0.0, 1.0)
    w0 = c.weights(low, high)
    if limits == "each":
        # As far from each weight as only its own limits are; some are reached by decay.
        limits = w0 - 0.02 * _uniform(*c.param, seed=3), w0 + _uniform(*c.param, seed=4)
    elif limits == "upper":
        limits = 0.0, w0 + _uniform(*c.param, seed=4)
    positive = c.signs(w0) if signed else None
    conn = c.connection(
        w0, batch, dt=0.5, range=list(limits), enforce_polarity=signed, **given
    )
    start = conn.w.to_dense().clone()
    if signed:
        assert torch.equal(
            start, torch.where(positive, w0.clamp(min=0), w0.clamp(max=0))
        )
    else:
        assert torch.equal(start, w0)
    conn.to(device)

    reference = c.reference(
        start,
        *limits,
        nu=given.get("nu", NU),
        dt=0.5,
        decay=given.get("decay", 0.0),
        reduction="mean" if "reduction" in given else "sum",
        positive=positive,
    )
    for t, activity in enumerate(c.activity(12, batch)):
        _learn(conn, activity)
        _close(conn.w, reference.step(*activity), f"step {t}:")
    _moved(conn.w, start)
    if c.present is not None:
        assert not conn.w.to_dense().cpu()[~c.present].any()
    if c.sparse:
        assert conn.pipeline[0].value._nnz() == c.present.sum()


@pytest.mark.parametrize("name", ["dense", "conv 2d", "local 2d", "masked"])
def test_no_weight_crosses_0_with_enforce_polarity(name):
    """The soft limits are still those of ``range``, on both sides of 0; at 0 the clamp
    stops a weight.

    Caught: the clamp to the signs left out; soft limits that end at 0.
    """
    c = case(name)
    w0 = c.weights(-1.0, 1.0)
    positive = c.signs(w0)
    conn = c.connection(
        w0, range=[-1.0, 1.0], enforce_polarity=True, nu=(0.4, 0.4), batch=1
    )
    start, stopped = conn.w.clone(), 0
    for activity in c.activity(20):
        before = conn.w.clone()
        _learn(conn, activity)
        size = torch.where(positive, conn.w, -conn.w)
        assert (size >= 0).all()
        stopped += int(((size == 0) & (before != 0)).sum())
    assert stopped and (conn.w[start == 0] != 0).any()


@ALL
def test_batch_size_may_change(name):
    """Runs of 1, 3 and again 1 samples, without a reset: the rule keeps nothing.

    Caught: only the first sample learned from.
    """
    c = case(name)
    conn = c.connection(c.weights(), range=[0, 1])
    reference = c.reference(conn.w.to_dense().clone(), 0.0, 1.0)
    for seed, batch in enumerate((1, 3, 1)):
        for activity in c.activity(3, batch, seed):
            _learn(conn, activity)
            _close(conn.w, reference.step(*activity))
    _moved(conn.w, c.weights())


@ALL
@pytest.mark.parametrize("each_limit", [False, True])
def test_one_set_of_weights_per_sample(name, each_limit):
    """Every set gets the sum over the batch, times its own distance from the limits.

    Caught: the distance of the first set used for all.
    """
    c, batch = case(name), 3
    sets = torch.stack([c.weights(high=h) for h in (0.2, 0.6, 1.0)])
    high = 1.0 + _uniform(*c.param, seed=4) if each_limit else 1.0
    conn = c.connection(sets, batch, range=[0.0, high])
    references = [c.reference(w, 0.0, high) for w in sets]
    for activity in c.activity(6, batch):
        _learn(conn, activity)
        want = torch.stack([r.step(*activity) for r in references])
        value = conn.pipeline[0].value
        _close(value, want)
    _moved(value, sets)


@ALL
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_weights_of_another_type(name, dtype, batch):
    """Half precision rounds the weight at every step, by up to 2.4e-4 for one below 1.

    Caught: an update in place in the type of the correlation (an error).
    """
    c = case(name)
    w0 = c.weights().to(dtype)
    conn = c.connection(w0, batch, value_dtype=dtype, range=[0.0, 1.0])
    reference = c.reference(w0, 0.0, 1.0)
    for activity in c.activity(12, batch):
        _learn(conn, activity)
        want = reference.step(*activity)
    assert conn.w.dtype == dtype
    _close(conn.w, want, atol=3e-3 if dtype == torch.float16 else ATOL)
    assert (conn.w.to_dense() - w0).abs().max() > 0.1


@pytest.mark.parametrize("copies", [False, True])
@pytest.mark.parametrize("nu", [NU, (NU[0], 0.0), (0.0, NU[1])])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_reused_memory_does_not_change_the_result(dtype, nu, copies):
    """The rule writes its products into memory it already has. Same bits as the plain
    formula, whose products have the wider type of the two factors.

    Caught: products always kept in the type of the weights; terms added one by one.
    """
    c = case("dense")
    w = c.weights(0.2, 0.8).to(dtype)
    w = w.repeat(3, 1, 1) if copies else w
    conn = c.connection(w, 3, value_dtype=dtype, range=[0.0, 1.0], nu=nu)
    for s_pre, s_post, x_pre, x_post in c.activity(6, 3):
        _learn(conn, (s_pre, s_post, x_pre, x_post))
        change = 0
        if nu[0]:
            corr = s_pre.flatten(1).float().t() @ x_post.flatten(1)
            change = change - torch.tensor(nu[0]) * corr * (w - 0.0)
        if nu[1]:
            corr = x_pre.flatten(1).t() @ s_post.flatten(1).float()
            change = change + torch.tensor(nu[1]) * corr * (1.0 - w)
        w = w.clone().add_(change).clamp_(0.0, 1.0)
        assert torch.equal(conn.w, w)


@pytest.mark.parametrize("how", ["replaced", "in place"])
@pytest.mark.parametrize("name", ["dense", "sparse", "masked", "conv 2d", "local 2d"])
def test_limits_may_change(name, how):
    """``feature.range`` is read at every step.

    Caught: limits that the rule keeps from its start.
    """
    c = case(name)
    limits = [torch.full(c.param, v) for v in (0.0, 1.0)]
    conn = c.connection(c.weights(), range=limits)
    first, second = c.activity(2)
    _learn(conn, first)
    start = conn.w.to_dense().clone()
    if how == "replaced":
        conn.pipeline[0].range = [-1.0, 3.0]
    else:
        conn.pipeline[0].range[0].fill_(-1.0)
        conn.pipeline[0].range[1].fill_(3.0)
    _learn(conn, second)
    _close(conn.w, c.reference(start, -1.0, 3.0).step(*second))
    unchanged = c.reference(start, 0.0, 1.0).step(*second)
    _moved(conn.w, unchanged)


# --- What the rule refuses ------------------------------------------------------------


def _all_but_one(value, other):
    limit = torch.full((7, 5), value)
    limit[2, 3] = other
    return limit


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(
    "limits",
    [
        None,
        [None, None],
        [-INF, 1.0],
        [0.0, INF],
        [0.0, None],
        [None, 1.0],
        [_all_but_one(0.0, -INF), 1.0],
        [0.0, _all_but_one(1.0, INF)],
    ],
    ids=["none", "Nones", "low", "high", "no high", "no low", "one low", "one high"],
)
def test_every_limit_must_be_finite(limits, sparse):
    """The old rule takes a tensor of limits as soon as one of them is finite, and then
    gives weights that are not a number.

    Caught: ``any`` in place of ``all``; only one of the two ends looked at.
    """
    source, target = Input(n=7, traces=True), LIFNodes(n=5, traces=True)
    weight = tf.Weight(
        "w",
        _uniform(7, 5),
        # [None, None] stands for no limits only once the feature is built.
        range=limits if limits is None or None not in limits else [0.0, 1.0],
        learning_rule=M.WeightDependentPostPre,
        nu=NU,
        sparse=sparse,
    )
    if limits is not None:
        weight.range = limits
    with pytest.raises(ValueError, match="finite"):
        T.MulticompartmentConnection(source, target, device="cpu", pipeline=[weight])


@pytest.mark.parametrize("sides", [(True, False), (False, True), (False, False)])
def test_both_layers_need_traces(sides):
    """The old rule asks only for those of the source layer, and fails at the first step.

    Caught: only the source layer looked at.
    """
    layers = Input(n=7, traces=sides[0]), LIFNodes(n=5, traces=sides[1])
    weight = tf.Weight(
        "w",
        _uniform(7, 5),
        range=[0.0, 1.0],
        learning_rule=M.WeightDependentPostPre,
        nu=NU,
    )
    with pytest.raises(AssertionError, match="spike traces"):
        T.MulticompartmentConnection(*layers, device="cpu", pipeline=[weight])


@pytest.mark.parametrize("shape", [Mean, lambda: MaxPool(1)])
def test_shapes_without_synapses_to_learn_are_refused(shape):
    """Caught: ``Mean.learns = True`` gives another error, at the first step."""
    layers = Input(shape=(2, 3), traces=True), LIFNodes(shape=(2, 3), traces=True)
    weight = tf.Weight(
        "w",
        torch.ones(2, 3),
        range=[0.0, 1.0],
        learning_rule=M.WeightDependentPostPre,
        nu=NU,
    )
    with pytest.raises(ValueError, match="cannot be used"):
        T.MulticompartmentConnection(
            *layers, device="cpu", pipeline=[weight], topology=shape()
        )


def test_the_name_of_the_old_rule_gives_this_one():
    """Caught: the rule not found in ``MCC_learning``."""
    layers = Input(n=7, traces=True), LIFNodes(n=5, traces=True)
    with pytest.warns(FutureWarning, match=f"MCC_learning.{RULE}"):
        c = T.MCC_Connection(
            *layers, update_rule=L.WeightDependentPostPre, wmin=0, wmax=1, nu=NU
        )
    assert type(c.update_rule) is M.WeightDependentPostPre


def test_rule_built_by_hand():
    """On a tensor without a feature: the same steps as through a feature.

    Caught: the limits read from the connection's ``wmin`` and ``wmax``.
    """
    c, w0 = case("dense"), case("dense").weights()
    conn, plain = c.connection(w0, range=[0, 1]), c.connection(w0, learning_rule=None)
    value = w0.clone()
    rule = M.WeightDependentPostPre(plain, value, range=[0, 1], nu=NU)
    for activity in c.activity(4):
        _learn(conn, activity)
        _learn(plain, activity)  # no rule there: it only sets the layers
        rule.update()
        assert torch.equal(value, conn.w)
    _moved(value, w0)


@pytest.mark.parametrize(
    "nu, calls", [((0.1, 0.0), 1), ((0.0, 0.1), 1), ((0.1, 0.1), 2)]
)
def test_a_side_without_a_rate_costs_nothing(nu, calls, monkeypatch):
    """Caught: both correlations made whatever the rates are."""
    c = case("dense")
    conn, made = c.connection(c.weights(), range=[0.0, 1.0], nu=nu), []
    corr_sum = conn.topology.corr_sum
    monkeypatch.setattr(
        conn.topology, "corr_sum", lambda *a: made.append(a) or corr_sum(*a)
    )
    _learn(conn, next(c.activity(1)))
    assert len(made) == calls


class _LargestResult(TorchDispatchMode):
    size = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            self.size = max(self.size, out.numel())
        return out


@pytest.mark.parametrize("sparse", [False, True])
def test_no_matrix_per_sample(sparse):
    """The matrix product sums the batch. 16 matrices of the size of the weights would
    take most of the time of a step.

    Caught: ``corr`` reduced over the batch in place of ``corr_sum``.
    """
    source, target = Input(n=40, traces=True), LIFNodes(n=30, traces=True)
    source.set_batch_size(16)
    target.set_batch_size(16)
    weight = tf.Weight(
        "w",
        _uniform(40, 30),
        range=[0.0, 1.0],
        learning_rule=M.WeightDependentPostPre,
        nu=NU,
        sparse=sparse,
    )
    c = T.MulticompartmentConnection(source, target, device="cpu", pipeline=[weight])
    pre, post = _uniform(16, 40), _uniform(16, 30)
    start = c.w.to_dense().clone()
    with _LargestResult() as watch:
        _learn(c, (pre < 0.4, post < 0.4, pre, post))
    _moved(c.w, start)
    # A sparse weight has three indices for each of its entries.
    assert watch.size <= (3 if sparse else 1) * 40 * 30


class _NewMatrices(TorchDispatchMode):
    """Counts results of ``size`` numbers that are not in the memory of an argument."""

    def __init__(self, size):
        super().__init__()
        self.size, self.made = size, []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        given = [
            x.untyped_storage()._cdata
            for x in (*args, *kwargs.values())
            if isinstance(x, torch.Tensor)
        ]
        if isinstance(out, torch.Tensor) and out.numel() >= self.size:
            if out.untyped_storage()._cdata not in given:
                self.made.append(str(func))
        return out


def _large(dtype=torch.float32, limits=(0.0, 1.0), **options):
    """The dense case with its weights in ``dtype``, and some activity for it."""
    c = case("dense")
    w = c.weights(0.2, 0.8).to(dtype)
    options = {"value_dtype": dtype, "range": list(limits), **options}
    return c.connection(w, 1, **options), list(c.activity(8))


@pytest.mark.parametrize("nu", [NU, (NU[0], 0.0), (0.0, NU[1])])
@pytest.mark.parametrize("form", ["numbers", "one per weight"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_step_makes_no_new_matrix(dtype, form, nu):
    """The system may take a large matrix back when it is freed. A new one at every step
    then has to be filled with fresh pages: two thirds of the step for 784 by 400 weights.

    Caught: any one of the three matrices made anew.
    """
    limits = (0.0, 1.0)
    if form == "one per weight":
        limits = [torch.full((7, 5), x, dtype=dtype) for x in limits]
    conn, activity = _large(dtype, limits, nu=nu)
    _learn(conn, activity[0])
    start = conn.w.clone()
    with _NewMatrices(conn.w.numel()) as watch:
        for step in activity[1:]:
            _learn(conn, step)
    _moved(conn.w, start)
    assert watch.made == []


def _learns_like(a, b, steps):
    for step in steps:
        _learn(a, step)
        _learn(b, step)
        assert torch.equal(a.w.cpu(), b.w.cpu())


@pytest.mark.parametrize("how", ["deepcopy", "file"])
def test_a_copy_has_its_own_memory(how):
    """Neither a copy nor a file holds the matrices that every step overwrites, and the
    copy learns on by itself.

    Caught: the matrices left in the state of the rule.
    """
    conn, steps = _large()
    _learn(conn, steps[0])
    rule = conn.update_rule
    assert len(rule._kept) == 3
    if how == "deepcopy":
        other = copy.deepcopy(conn)
    else:
        file = io.BytesIO()
        torch.save(conn, file)
        file.seek(0)
        other = torch.load(file, weights_only=False)
    assert other.update_rule._kept is None
    _learns_like(conn, other, steps[1:4])
    memory = {id(m) for m in rule._kept.values()}
    assert memory.isdisjoint(id(m) for m in other.update_rule._kept.values())


@pytest.mark.parametrize("change", ["double", "one set per sample"])
def test_weights_that_change_their_type_or_form(change):
    """Against the same rule that starts every step without memory.

    Caught: memory in single precision kept for weights in double, which loses digits
    without a message; memory of the old size (torch warns when it makes it larger).
    """
    (conn, steps), (other, _) = _large(), _large()
    _learns_like(conn, other, steps[:2])
    for c in (conn, other):
        weight = c.pipeline[0]
        if change == "double":
            c.double()
        else:
            weight.value = weight.value.repeat(3, 1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for step in steps[2:]:
            other.update_rule._kept = None
            _learns_like(conn, other, [step])
    kind = torch.float64 if change == "double" else torch.float32
    assert conn.w.dtype == kind and conn.w.dim() == (2 if change == "double" else 3)


def test_memory_made_in_inference_mode_is_used_after_it():
    """Caught: memory made as the mode has it (an error at the next step)."""
    (conn, steps), (other, _) = _large(), _large()
    with torch.inference_mode():
        _learn(conn, steps[0])
    _learn(other, steps[0])
    _learns_like(conn, other, steps[1:4])


def test_traces_that_ask_for_a_gradient():
    """torch refuses to write a result into given memory if it has to remember it.

    Caught: the memory used all the same (an error), also in the next step, where only the
    weights lead back to such a trace.
    """
    (conn, steps), (other, _) = _large(), _large()
    for i, (s_pre, s_post, x_pre, x_post) in enumerate(steps[:4]):
        _learn(other, steps[i])
        if i == 2:
            x_pre = x_pre.clone().requires_grad_()
        _learn(conn, (s_pre, s_post, x_pre, x_post))
        assert torch.equal(conn.w, other.w)
        assert conn.pipeline[0].value.requires_grad == (i >= 2)


@pytest.mark.parametrize("name", ["sparse", "conv 1d", "local 2d", "own reduction"])
def test_memory_is_kept_for_a_dense_connection_only(name):
    """The others gained nothing from it, and asking for it slowed their step by 5 to 8
    percent.

    Caught: each of them sent the way of the dense one.
    """
    c, options = case(name if name != "own reduction" else "dense"), {}
    if name == "own reduction":
        options = {"reduction": lambda x, dim: x.sum(dim)}
    conn = c.connection(c.weights(0.2, 0.8), 1, range=[0.0, 1.0], **options)
    conn.update_rule._memory = None  # an error if it is called
    start = conn.w.to_dense().clone()
    for step in c.activity(3):
        _learn(conn, step)
    _moved(conn.w, start)


@needs_gpu
def test_no_memory_is_kept_on_a_gpu():
    """Caught: memory on the CPU for weights on a GPU (an error); memory that stays after
    the move.
    """
    conn, steps = _large()
    _learn(conn, steps[0])
    conn.to("cuda")
    start = conn.w.clone()
    _learn(conn, steps[1])
    assert conn.update_rule._kept is None
    _moved(conn.w, start.cpu())
    conn.to("cpu")
    _learn(conn, steps[2])
    assert len(conn.update_rule._kept) == 3


# --- In a network, against the equations and the old classes ---------------------------

STEPS = 30
# class, source, target, further arguments, highest weight, threshold
NETWORKS = {
    "dense": ("Connection", (40,), (12,), (), 1.0, -52.0),
    "sparse": ("SparseConnection", (40,), (12,), (), 1.0, -52.0),
    "conv 1d": ("Conv1dConnection", (1, 20), (3, 16), (5,), 3.0, -52.0),
    "conv 1d stride padding": (
        "Conv1dConnection",
        (1, 21),
        (3, 10),
        (4, 2, 1),
        3.0,
        -52.0,
    ),
    "conv 2d": ("Conv2dConnection", (2, 7, 8), (3, 5, 6), (3,), 3.0, -52.0),
    "conv 2d uneven": (
        "Conv2dConnection",
        (2, 9, 8),
        (3, 5, 7),
        ((3, 2), (2, 1), (1, 0)),
        3.0,
        -52.0,
    ),
    "conv 3d": ("Conv3dConnection", (1, 5, 6, 5), (2, 3, 4, 3), (3,), 3.0, -52.0),
    "conv 3d stride padding": (
        "Conv3dConnection",
        (1, 5, 6, 7),
        (2, 5, 3, 7),
        (3, (1, 2, 1), 1),
        3.0,
        -52.0,
    ),
    "local 1d": ("LocalConnection1D", (1, 20), (3, 16), (5, 1, 3), 3.0, -61.0),
    "local 1d gaps": ("LocalConnection1D", (1, 21), (12,), (3, 5, 3), 3.0, -61.0),
    # More weights than locations: torch may then keep the products in another order.
    "local 1d long kernel": (
        "LocalConnection1D",
        (1, 20),
        (3, 5),
        (16, 1, 3),
        3.0,
        -52.0,
    ),
    "local 2d": ("LocalConnection2D", (1, 8, 7), (3, 6, 5), (3, 1, 3), 3.0, -61.0),
    "local 2d uneven": (
        "LocalConnection2D",
        (1, 9, 8),
        (3, 4, 7),
        ((3, 2), (2, 1), 3),
        3.0,
        -61.0,
    ),
    "local 3d": (
        "LocalConnection3D",
        (1, 5, 6, 5),
        (2, 3, 4, 3),
        (3, 1, 2),
        3.0,
        -61.0,
    ),
    "local 3d uneven": (
        "LocalConnection3D",
        (1, 5, 6, 5),
        (2, 4, 3, 2),
        ((2, 1, 3), (1, 2, 2), 2),
        3.0,
        -61.0,
    ),
    "masked": ("LocalConnection", (8, 8), (3, 9), (4, 2, 3), 1.0, -61.0),
    "masked uneven": (
        "LocalConnection",
        (1, 8, 8),
        (3, 4, 3),
        ((2, 4), 2, 3),
        1.0,
        -61.0,
    ),
}


def _network(name, new, batch=1, dt=1.0, additive=False, nu=(1.0, 2.0), **kw):
    """The old connection or its new version, from the same arguments."""
    cls, source, target, sizes, high, thresh = NETWORKS[name]
    net = Network(dt=dt, batch_size=batch)
    traces = dict(traces=True, traces_additive=additive)
    net.add_layer(Input(shape=source, **traces), "in")
    net.add_layer(LIFNodes(shape=target, thresh=thresh, **traces), "out")
    # The rule sums over the batch, and on a convolution over the positions.
    n = batch * (math.prod(target[1:]) if "conv" in name else 1)
    kw["nu"] = tuple(0.03 / n * rate for rate in nu)
    kw["update_rule"] = getattr(M if new else L, RULE)
    kw = {"wmin": 0.0, "wmax": high, **kw}
    if "Local" not in cls and "w" not in kw:
        torch.manual_seed(3)
        probe = getattr(T, f"MCC_{cls}")(net.layers["in"], net.layers["out"], *sizes)
        kw["w"] = _uniform(*probe.w.shape, low=0.05 * high, high=high)
    torch.manual_seed(3)
    np.random.seed(3)
    make = getattr(T, f"MCC_{cls}" if new else cls)
    conn = make(net.layers["in"], net.layers["out"], *sizes, **kw)
    net.add_connection(conn, "in", "out")
    return net


def _input(net, steps, seed=1):
    size = (steps, net.batch_size, *net.layers["in"].shape)
    return _uniform(*size, seed=seed) < 0.3


def _run(net, device="cpu"):
    """Spikes, voltages and weights of three chunks, with a reset before the last."""
    net.to(device)
    x = _input(net, 3 * STEPS).to(device)
    net.add_monitor(Monitor(net.layers["out"], ["s", "v"], time=STEPS), "out")
    record = []
    for i in range(3):
        if i == 2:
            net.reset_state_variables()
        net.run({"in": x[i * STEPS : (i + 1) * STEPS]}, time=STEPS * net.dt)
        monitor = net.monitors["out"]
        w = net.connections[("in", "out")].w.to_dense().clone()
        record.append((monitor.get("s").clone(), monitor.get("v").clone(), w))
        monitor.reset_state_variables()
    return record


# Fixed before the first run: those of the other rules.
TOLERANCE = {"w_atol": 2e-6, "v_atol": 1e-4}


def _compare(name, w_atol=0.0, v_atol=0.0, device="cpu", **kw):
    nets = [_network(name, new, **kw) for new in (False, True)]
    start = [net.connections[("in", "out")].w.to_dense().clone() for net in nets]
    assert torch.equal(*start)
    runs = [_run(net, device) for net in nets]
    if name == "sparse" and torch.__version__ >= (2, 16):
        v_atol = max(v_atol, 2e-5)  # as in ``test_mcc_equivalence.py``
    for i, ((s0, v0, w0), (s1, v1, w1)) in enumerate(zip(*runs, strict=True)):
        assert s0.any()
        assert torch.equal(s0, s1), f"spikes differ in chunk {i}"
        for what, a, b, atol in (("weights", w0, w1, w_atol), ("v", v0, v1, v_atol)):
            gap = float((a - b).abs().max())
            assert gap <= atol, f"{what} differ in chunk {i}: max {gap:.3g}"
    assert (runs[0][-1][2].cpu() - start[0]).abs().max() > 1e-2


@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("name", NETWORKS)
def test_new_rule_matches_old_rule(name, dt, additive):
    """Bit for bit. Caught: the distance from the limit multiplied with the rate first,
    and the two terms added to the weights one after the other. Both change only the last
    bits, or little more."""
    _compare(name, dt=dt, additive=additive)


@pytest.mark.parametrize("batch", [3, 16, 64])
@pytest.mark.parametrize("name", NETWORKS)
def test_matches_at_larger_batches(name, batch):
    """Caught: the batch averaged; the factors exchanged."""
    _compare(name, batch=batch, **TOLERANCE)


@needs_gpu
@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("name", NETWORKS)
def test_matches_on_gpu(name, batch):
    """Caught: the factors exchanged."""
    _compare(name, batch=batch, device="cuda", **TOLERANCE)


NETWORK_OPTIONS = {
    "decay": {"weight_decay": 1e-3},
    "norm": {"norm": 0.3},  # times the highest weight and the size of the group
    "limits": {"wmin": -0.5, "wmax": 0.9},
    "limit per weight": {"wmax": True},
    "source spikes only": {"nu": (1.0, 0.0)},
    "target spikes only": {"nu": (0.0, 1.0)},
    "one rate": {"nu": (1.0, 1.0)},
}


@pytest.mark.parametrize("option", NETWORK_OPTIONS)
@pytest.mark.parametrize(
    "name", ["dense", "conv 1d", "conv 2d uneven", "local 2d", "local 3d", "masked"]
)
def test_options_match(name, option):
    """Caught: the lower limit taken for 0; the decay left out."""
    kw, high = dict(NETWORK_OPTIONS[option]), NETWORKS[name][4]
    if option == "norm":
        kernel = {"dense": 40, "conv 1d": 5, "conv 2d uneven": 6}
        kernel.update({"local 2d": 9, "local 3d": 27, "masked": 1})
        kw["norm"] *= high * kernel[name]
    if option == "limits":
        if name == "masked":
            pytest.skip("the old class then has weights outside the receptive fields")
        kw = {k: v * high for k, v in kw.items()}
        if "local" not in name:
            kw["w"] = _network(name, True).connections[("in", "out")].w * 0.8
    if kw.get("wmax") is True:
        size = _network(name, True).connections[("in", "out")].w.shape
        kw["wmax"] = high * (1.0 + 0.2 * _uniform(*size))
    _compare(name, **kw)


@pytest.mark.parametrize("reduction", [torch.sum, torch.mean, torch.amax])
@pytest.mark.parametrize("name", ["dense", "conv 1d", "conv 2d", "local 2d", "masked"])
def test_own_reduction_matches(name, reduction):
    """Each of the two terms is reduced by itself, before its factor.

    Caught: a sum whatever ``reduction`` is.
    """
    nu = (1.0, 2.0) if reduction is torch.sum else (5.0, 10.0)
    _compare(name, batch=5, reduction=reduction, nu=nu, **TOLERANCE)


def _trace(spikes, dt, additive, tc=20.0):
    """Eqs. 11 and 12 in steps of ``dt``, ``[time, ...]``: a spike adds 1, or, for the
    trace that saturates (Sect. 2.3), sets it to 1.
    """
    x, out = torch.zeros(spikes.shape[1:], dtype=torch.float64), []
    for s in spikes.double():
        x = x * math.exp(-dt / tc)
        x = x + s if additive else torch.where(s > 0, 1.0, x)
        out.append(x)
    return torch.stack(out)


@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("batch", [1, 3])
def test_paper_from_the_spikes_alone(batch, dt, additive):
    """Eqs. 11 to 14: only the spikes are taken from the network; the traces and the
    weights are worked out again. The traces already hold the spikes of the step.

    Caught: a factor ``dt``; the rates exchanged; the traces of the two layers exchanged.
    """
    net = _network("dense", True, batch, dt, additive)
    conn = net.connections[("in", "out")]
    start, steps = conn.w.clone(), 60
    for name in ("in", "out"):
        net.add_monitor(Monitor(net.layers[name], ["s"], time=steps), name)
    net.run({"in": _input(net, steps)}, time=steps * dt)
    s_pre, s_post = (net.monitors[k].get("s") for k in ("in", "out"))
    assert s_pre.any() and s_post.any()
    traces = (_trace(s, dt, additive) for s in (s_pre, s_post))
    nu = [0.03 / batch, 0.06 / batch]
    reference = RuleReference(dense(40, 12), start, RULE, nu, 0.0, 1.0, dt=dt)
    for activity in zip(s_pre, s_post, *traces, strict=True):
        want = reference.step(*activity)
    _close(conn.w, want)
    _moved(conn.w, start)


# Where the old rules are wrong: several input channels in 1D and 3D, a kernel or a
# padding that differs between dimensions in 3D, dilation, and missing weights.
OLD_IS_WRONG = {
    "conv 1d": ("Conv1dConnection", (3, 2, 1, 2)),
    "conv 2d": ("Conv2dConnection", ((3, 2), (2, 1), (1, 0), (1, 2))),
    "conv 3d": ("Conv3dConnection", ((2, 3, 1), (1, 1, 2), (0, 1, 0))),
    "local 1d": ("LocalConnection1D", (3, 2, 3)),
    "local 2d": ("LocalConnection2D", ((3, 2), (1, 2), 2)),
    "local 3d": ("LocalConnection3D", ((2, 1, 3), (1, 2, 1), 2)),
    "sparse": ("SparseConnection", ()),
}


@pytest.mark.parametrize("device", DEVICES)
@BATCH
@pytest.mark.parametrize("name", OLD_IS_WRONG)
def test_functions_match_reference_where_the_old_rule_is_wrong(name, batch, device):
    """In a network, with the layers' own spikes and traces, read back by monitors.

    Caught: the factors exchanged; a missing weight that grows.
    """
    c, steps = case(name), 20
    function, sizes = OLD_IS_WRONG[name]
    net = Network(dt=0.5, batch_size=batch)
    net.add_layer(Input(shape=c.source, traces=True), "in")
    net.add_layer(LIFNodes(shape=c.target, traces=True, thresh=-62.0), "out")
    start = c.weights(high=3.0)
    conn = getattr(T, f"MCC_{function}")(
        net.layers["in"],
        net.layers["out"],
        *sizes,
        nu=NU,
        update_rule=M.WeightDependentPostPre,
        w=start.clone(),
        wmin=-1.0,
        wmax=4.0,
    )
    net.add_connection(conn, "in", "out")
    for layer in ("in", "out"):
        net.add_monitor(Monitor(net.layers[layer], ["s", "x"], time=steps), layer)
    net.to(device)
    net.run({"in": (_uniform(steps, batch, *c.source) < 0.4).to(device)}, time=10.0)
    record = [net.monitors[k].get(v).cpu() for v in "sx" for k in ("in", "out")]
    assert 0 < record[1].float().mean() < 1
    reference = c.reference(start, -1.0, 4.0)
    for activity in zip(*record, strict=True):
        want = reference.step(*activity)
    _close(conn.w, want)
    _moved(conn.w, start)


def test_old_rule_takes_limits_that_give_no_number():
    """Why the new one asks for finite limits at every weight: see
    ``test_every_limit_must_be_finite``. Caught: ``wmax`` finite everywhere."""
    layers = Input(n=7, traces=True), LIFNodes(n=5, traces=True)
    for layer in layers:
        layer.set_batch_size(1)
    kw = dict(w=_uniform(7, 5), wmin=0.0, wmax=_all_but_one(1.0, INF), nu=NU)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = T.Connection(*layers, update_rule=L.WeightDependentPostPre, **kw)
    c.source.s, c.target.s = torch.zeros(1, 7), torch.zeros(1, 5)
    c.source.x, c.target.x = torch.zeros(1, 7), torch.zeros(1, 5)
    c.update(learning=True)
    assert c.w.isnan().nonzero().tolist() == [[2, 3]]
