"""Connections of random shape, size, rule and options, drawn by Hypothesis.

The other tests of the shapes and rules use sizes and options that somebody chose. Here
Hypothesis draws them together, and looks for the smallest case that fails. Everything is
compared with ``shape_reference.py``, a loop over all synapses in double precision.

The cases are the same in every run. To search for new ones, with as many as you like::

    BINDSNET_EXAMPLES=5000 python -m pytest test/network/test_random_cases.py

Each docstring names a deliberate error that its test was seen to catch.
"""

import math
import os
import warnings
from dataclasses import dataclass
from typing import Callable

import pytest
import torch
from hypothesis import HealthCheck, assume, given, note, settings
from hypothesis import strategies as st
from shape_reference import MaxPoolReference, RuleReference, conv, dense, local

from bindsnet.learning import MCC_learning as M
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense, Local, MaxPool
from bindsnet.network.topology import MulticompartmentConnection

EXAMPLES = int(os.environ.get("BINDSNET_EXAMPLES", 0))


def search(examples):
    return settings(
        max_examples=EXAMPLES or examples,
        derandomize=not EXAMPLES,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


# Sums of up to about 300 products near 1, in float32.
ATOL, RTOL = 2e-5, 2e-6
SEEDS = st.integers(0, 2**31 - 1)


def _close(actual, want, what):
    torch.testing.assert_close(
        actual.detach().to_dense().double(),
        want.double(),
        rtol=RTOL,
        atol=ATOL,
        msg=lambda m: f"{what}: {m}",
    )


# --- Random sizes ---------------------------------------------------------------------


@dataclass
class Case:
    kind: str  # "conv", "local" or "dense"
    synapses: object
    source: tuple
    target: tuple
    topology: Callable
    sparse: bool = False

    @property
    def param(self):
        return tuple(self.synapses.param_shape)

    def connection(self, *pipeline, rule=None, batch=1, dt=1.0):
        additive = rule == "Rmax"
        source = Input(shape=self.source, traces=True, traces_additive=additive)
        nodes = SRM0Nodes if additive else LIFNodes
        target = nodes(shape=self.target, traces=True)
        for layer in (source, target):
            layer.set_batch_size(batch)
        with warnings.catch_warnings():
            # The two layers of Rmax keep their default time constants.
            warnings.filterwarnings("ignore", "Rmax: tc_trace")
            conn = MulticompartmentConnection(
                source, target, "cpu", list(pipeline), topology=self.topology()
            )
        conn.dt = dt
        return conn

    def signs(self, w):
        """Whether the source neuron of each weight is excitatory; on a convolution, its
        input channel. None if a sum is so near 0 that rounding decides."""
        w = w.double()
        if self.kind == "conv":
            others = [d for d in range(w.dim()) if d != 1]
            total = w.sum(others, keepdim=True).expand(self.param)
        else:
            y = self.synapses
            total = torch.zeros(math.prod(self.param), dtype=torch.float64)
            total[y.weight] = y.matrix(w).sum(1)[y.source]
            total = total.view(self.param)
        near = (total != 0) & (total.abs() < 1e-4)
        return None if near.any() else total >= 0


def _tuples(dims, low, high):
    return st.tuples(*[st.integers(low, high)] * dims)


def _reach(kernel, dilation):
    return [d * (k - 1) + 1 for k, d in zip(kernel, dilation, strict=True)]


@st.composite
def conv_cases(draw):
    dims = draw(st.integers(1, 3))
    most = 3 if dims < 3 else 2
    kernel, stride = draw(_tuples(dims, 1, 3)), draw(_tuples(dims, 1, 3))
    padding, dilation = draw(_tuples(dims, 0, 3)), draw(_tuples(dims, 1, 3))
    # The kernel may be larger than the input, if the padding makes up for it.
    more = draw(_tuples(dims, 0, most + 1))
    size = tuple(
        max(r - 2 * p, 1) + m
        for r, p, m in zip(_reach(kernel, dilation), padding, more, strict=True)
    )
    channels, filters = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    geometry = kernel, stride, padding, dilation
    out = tuple(
        (n + 2 * p - r) // s + 1
        for n, p, r, s in zip(size, padding, _reach(kernel, dilation), stride)
    )
    assume(math.prod(out) * math.prod(kernel) <= 300)
    return Case(
        "conv",
        conv(channels, size, filters, *geometry),
        (channels, *size),
        (filters, *out),
        lambda: Conv(*geometry),
    )


@st.composite
def local_cases(draw):
    dims = draw(st.integers(1, 3))
    kernel, stride = draw(_tuples(dims, 1, 3)), draw(_tuples(dims, 1, 4))
    more = draw(_tuples(dims, 0, 4 if dims < 3 else 2))
    size = tuple(k + m for k, m in zip(kernel, more, strict=True))
    channels, filters = draw(st.integers(1, 3)), draw(st.integers(1, 3))
    synapses = local(channels, size, filters, kernel, stride)
    places = [(n - k) // s + 1 for n, k, s in zip(size, kernel, stride)]
    flat = draw(st.booleans())
    return Case(
        "local",
        synapses,
        (channels, *size),
        (synapses.n_target,) if flat else (filters, *places),
        lambda: Local(kernel, stride, filters),
    )


@st.composite
def dense_cases(draw, sparse=False):
    layer = st.lists(st.integers(1, 4), min_size=1, max_size=3).map(tuple)
    source, target = draw(layer), draw(layer)
    rows = draw(st.booleans())  # reads only the rows of neurons that spiked
    return Case(
        "dense",
        dense(math.prod(source), math.prod(target)),
        source,
        target,
        lambda: Dense(sparse_compute=rows),
        sparse=sparse,
    )


CASES = {
    "conv": conv_cases(),
    "local": local_cases(),
    "dense": dense_cases(),
    "sparse": dense_cases(sparse=True),
}


class Numbers:
    """Random tensors that follow from one seed."""

    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed)

    def uniform(self, *shape, low=0.0, high=1.0):
        return low + (high - low) * torch.rand(*shape, generator=self.g)

    def spikes(self, *shape, rate=0.4):
        return self.uniform(*shape) < rate


# --- The shapes -----------------------------------------------------------------------


@pytest.mark.parametrize("kind", CASES)
@search(50)
@given(data=st.data(), batch=st.integers(1, 3), each=st.booleans(), seed=SEEDS)
def test_a_shape_is_its_list_of_synapses(kind, data, batch, each, seed):
    """Input to the target neurons, with a bias, an offset per synapse and one set of
    weights per sample; and the correlation of the two sides, which every rule uses.

    Caught: stride and dilation exchanged; filters and channels exchanged in the
    correlation; the first sample's weights used for all.
    """
    c = data.draw(CASES[kind], label="case")
    r, y = Numbers(seed), c.synapses
    sets = (batch,) if each else ()
    w = r.uniform(*sets, *c.param, low=-1.0)
    per_synapse = r.uniform(*c.param, low=-1.0)
    conn = c.connection(
        tf.Weight("w", w.clone()), tf.Bias("o", per_synapse.clone()), batch=batch
    )
    shape = conn.topology
    b = r.uniform(*shape.bias_shape, low=-1.0)
    conn.append_pipeline(tf.Bias("b", b.clone()))

    s, p = r.spikes(batch, *c.source), r.uniform(batch, *c.target)
    copies = b.double().repeat_interleave(y.n_target // b.numel())
    want = y.output(s, w, copies) + y.output(torch.ones(1, y.n_source), per_synapse)
    out = conn.compute(s)
    assert out.shape == (batch, *c.target)
    _close(out.flatten(1), want, "output")

    x = r.uniform(batch, *c.source)
    corr = shape.corr(shape.layout(x), shape.layout(p))
    _close(corr, y.corr(x, p), "correlation")


# --- The rules ------------------------------------------------------------------------

RULES = ("PostPre", "WeightDependentPostPre", "Hebbian", "DiehlAndCook") + (
    REWARDED := ("MSTDP", "MSTDPET", "Rmax")
)
RATES = {"Hebbian": 0.02, "PostPre": 0.05, "WeightDependentPostPre": 0.05}


@st.composite
def rule_options(draw, rule):
    """Options of the rule itself."""
    tc = st.sampled_from([0.3, 5.0, 20.0, 1e6])
    if rule == "DiehlAndCook":
        return dict(x_tar=draw(st.sampled_from([0.0, 0.4])), mu=draw(st.integers(0, 2)))
    if rule in ("MSTDP", "MSTDPET"):
        options = dict(
            tc_plus=draw(tc), tc_minus=draw(tc), zero_lag=draw(st.booleans())
        )
        return options | (dict(tc_e_trace=draw(tc)) if rule == "MSTDPET" else {})
    if rule == "Rmax":
        tc_c = draw(st.sampled_from([0.0, 5.0, math.inf]))
        return dict(tc_c=tc_c, tc_e_trace=draw(st.sampled_from([2.0, 25.0])))
    return {}


@dataclass
class Learning:
    rule: str
    options: dict
    batch: int
    dt: float
    reduction: str
    decay: float
    limits: str  # one number for all weights, or one per weight
    rates: str  # likewise
    signs: bool
    mask: bool
    reward: str  # one number, or one per sample


@st.composite
def learning(draw, c, rule):
    every = st.sampled_from(["one", "each"])
    return Learning(
        rule,
        draw(rule_options(rule)),
        draw(st.integers(1, 3)),
        draw(st.sampled_from([1.0, 0.5])),
        draw(st.sampled_from(["sum", "mean"])),
        draw(st.sampled_from([0.0, 0.01])),
        draw(every),
        draw(every),
        draw(st.booleans()) and not c.sparse,
        draw(st.booleans()),
        draw(every),
    )


def _build(c, o, r):
    """The connection, its reference, and the weights both start from."""
    low, high = -0.8, 0.9
    if o.limits == "each":
        low = r.uniform(*c.param, low=-1.5, high=-0.5)
        high = r.uniform(*c.param, low=0.5, high=1.5)
    w = low + (high - low) * r.uniform(*c.param)  # so some soon reach a limit
    present = r.spikes(*c.param, rate=0.6) if o.mask else None
    if present is not None:
        w = w * present
    top = RATES.get(o.rule, 0.1)
    nu = [0.3 * top, top]
    if o.rates == "each":
        nu = [r.uniform(*c.param, high=top) for _ in range(2)]

    kw, positive = {}, None
    if o.signs:
        positive = c.signs(w)
        assume(positive is not None)
        kw["enforce_polarity"] = True
    if present is not None and not c.sparse:
        kw["mask"] = ~present
    if o.reduction == "mean":
        kw["reduction"] = torch.mean
    feature = tf.Weight(
        "w",
        w.clone(),
        range=[low, high],
        nu=nu,
        learning_rule=getattr(M, o.rule),
        decay=o.decay,
        sparse=c.sparse,
        **kw,
        **o.options,
    )
    conn = c.connection(feature, rule=o.rule, batch=o.batch, dt=o.dt)
    if positive is not None:
        w = torch.where(positive, w.clamp(min=0), w.clamp(max=0))
    reference = RuleReference(
        c.synapses,
        w,
        o.rule,
        [torch.as_tensor(n).double() for n in nu],
        low,
        high,
        decay=o.decay,
        dt=o.dt,
        reduction=o.reduction,
        positive=positive,
        # A sparse weight stores no 0, given or by chance.
        stored=present if not c.sparse else w != 0,
        **o.options,
    )
    return conn, reference, w


def _learn(c, o, r, conn, reference, batch):
    """One learning step on both sides, with activity that has no history."""
    s_pre, s_post = r.spikes(batch, *c.source), r.spikes(batch, *c.target)
    x_pre, x_post = r.uniform(batch, *c.source), r.uniform(batch, *c.target)
    chance = (1.4 * r.uniform(batch, *c.target) - 0.2).clamp(0, 1)
    reward = r.uniform(batch, low=-1.0, high=2.0)
    kw = {}
    if o.rule in REWARDED:
        if o.reward == "one":
            reward = reward[:1].expand(batch)
            kw["reward"] = reward[0].item()
        else:
            kw["reward"] = reward.view(batch, 1, 1)
    conn.source.s, conn.source.x = s_pre, x_pre.clone()
    if o.rule == "Rmax":
        conn.compute(s_pre)  # it reads the trace of the spikes delivered here
        conn.target.s_prob = chance
    conn.target.s, conn.target.x = s_post, x_post.clone()
    conn.update(learning=True, **kw)
    return reference.step(s_pre, s_post, x_pre, x_post, reward=reward, p_post=chance)


@pytest.mark.parametrize("kind", CASES)
@pytest.mark.parametrize("rule", RULES)
@search(40)
@given(data=st.data(), seed=SEEDS)
def test_a_rule_is_its_equation(rule, kind, data, seed):
    """Every rule on every shape, with its options and those of the weight combined:
    limits and rates per weight, decay, signs, missing weights, the mean over the batch.
    After a reset the rule starts afresh, with another number of samples too.

    Caught: the two rates exchanged; the decay after the limits; rates per weight that
    ignore which weights a sparse value stores; limits per weight likewise; a reset that
    keeps a trace of ``MSTDP``; ``dt`` left out of ``MSTDPET``.
    """
    c = data.draw(CASES[kind], label="case")
    o = data.draw(learning(c, rule), label="learning")
    note(f"{c.source} to {c.target}, weights {c.param}")
    r = Numbers(seed)
    conn, reference, start = _build(c, o, r)
    _close(conn.w, start, "start")
    for step in range(4):
        want = _learn(c, o, r, conn, reference, o.batch)
        _close(conn.w, want, f"step {step}")

    conn.reset_state_variables()
    fresh = RuleReference(
        c.synapses,
        conn.w.detach().to_dense(),
        o.rule,
        (reference.nu0, reference.nu1),
        reference.wmin,
        reference.wmax,
        decay=o.decay,
        dt=o.dt,
        reduction=o.reduction,
        positive=reference.positive,
        stored=reference.stored,
        **o.options,
    )
    batch = data.draw(st.integers(1, 3), label="batch after the reset")
    for step in range(2):
        want = _learn(c, o, r, conn, fresh, batch)
        _close(conn.w, want, f"step {step} after the reset")


# --- Max pooling ----------------------------------------------------------------------


@st.composite
def pools(draw):
    dims = draw(st.integers(1, 3))
    kernel, stride = draw(_tuples(dims, 1, 3)), draw(_tuples(dims, 1, 3))
    dilation = draw(_tuples(dims, 1, 3))
    padding = tuple(draw(st.integers(0, k // 2)) for k in kernel)
    more = draw(_tuples(dims, 0, 4 if dims < 3 else 2))
    size = tuple(
        max(r - 2 * p, 1) + m
        for r, p, m in zip(_reach(kernel, dilation), padding, more, strict=True)
    )
    return draw(st.integers(1, 3)), size, kernel, stride, padding, dilation


@search(100)
@given(
    sizes=pools(),
    batch=st.integers(1, 3),
    decay=st.sampled_from([None, 0.0, 0.25, 1.0]),
    seed=SEEDS,
)
def test_max_pooling_picks_the_most_active(sizes, batch, decay, seed):
    """The counts stay exact in float32: spikes are whole, and a decay of a quarter over
    five steps needs ten binary places. So a tie is a tie on both sides.

    Caught: the decay after the count; the last of several equal neurons instead of the
    first; stride and dilation exchanged.
    """
    channels, size, *geometry = sizes
    try:
        reference = MaxPoolReference(channels, size, *geometry, decay)
    except (
        AssertionError
    ):  # a window that holds only padding: refused, tested elsewhere
        assume(False)
    source = Input(shape=(channels, *size))
    target = LIFNodes(shape=reference.target_shape)
    for layer in (source, target):
        layer.set_batch_size(batch)
    shape = MaxPool(*geometry, decay=decay)
    conn = MulticompartmentConnection(source, target, "cpu", topology=shape)
    r = Numbers(seed)
    for step in range(5):
        s = r.spikes(batch, channels, *size)
        assert torch.equal(conn.compute(s).double(), reference.step(s)), step
    assert torch.equal(conn.topology.firing_rates.double(), reference.counts)
