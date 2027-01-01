"""Local connections, where every location has its own weights: the shape ``Local`` of a
``MulticompartmentConnection``, the functions with the arguments of the old classes, and
the option ``mask`` of a ``Weight``.

Everything is compared with ``shape_reference.py``, a loop over all synapses in double
precision, or with numbers worked out by hand. What is compared may differ by ``ATOL``
plus a part of ``RTOL`` of its size, and has to have moved by at least 100 times ``ATOL``.
Each docstring names a deliberate error that its test was seen to catch.
"""

import copy
import functools
import io
import math
import pickle
import random
import warnings

import pytest
import torch
from shape_reference import RuleReference, conv, dense, local

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes
from bindsnet.network.shapes import Conv, Dense, Local, Mean
from bindsnet.network.topology import (
    MCC_LocalConnection,
    MCC_LocalConnection1D,
    MCC_LocalConnection2D,
    MCC_LocalConnection3D,
    MulticompartmentConnection,
)

# Sums of up to about 100 products near 1, in float32.
ATOL, RTOL = 1e-5, 1e-6
MCC_LOCAL = {
    1: MCC_LocalConnection1D,
    2: MCC_LocalConnection2D,
    3: MCC_LocalConnection3D,
}
RULES = {
    "PostPre": M.PostPre,
    "Hebbian": M.Hebbian,
    "DiehlAndCook": M.DiehlAndCook,
    "MSTDP": M.MSTDP,
    "MSTDPET": M.MSTDPET,
}
REWARD_RULES = ("MSTDP", "MSTDPET")
# Unequal, so a swapped rate shows; small enough that most weights stay off the limits.
NU = {
    "PostPre": (0.01, 0.025),
    "Hebbian": (0.003, 0.006),
    "DiehlAndCook": (0.3, 0.02),
    "MSTDP": (0.03, 0.3),
    "MSTDPET": (0.3, 0.9),
}
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_gpu)]


class Case:
    """One connection: its synapses, and layers and activity of the right size."""

    def __init__(self, synapses, source, target, topology):
        self.synapses, self.param = synapses, synapses.param_shape
        self.source, self.target, self.topology = source, target, topology
        assert math.prod(source) == synapses.n_source
        assert math.prod(target) == synapses.n_target

    def layers(self, batch=1):
        source = Input(shape=self.source, traces=True)
        target = LIFNodes(shape=self.target, traces=True)
        source.set_batch_size(batch)
        target.set_batch_size(batch)
        return source, target

    def shape(self):
        """The shape object by itself."""
        shape = self.topology()
        shape.bind(*self.layers())
        return shape

    def connection(self, *pipeline, batch=1, dt=1.0):
        conn = MulticompartmentConnection(
            *self.layers(batch),
            device="cpu",
            pipeline=list(pipeline),
            topology=self.topology(),
        )
        conn.dt = dt
        return conn

    def activity(self, steps, batch=1, seed=0):
        """Spikes and traces of both sides for some steps, unrelated to each other."""
        g = torch.Generator().manual_seed(seed)
        sides = (batch, *self.source), (batch, *self.target)
        for _ in range(steps):
            s = [torch.rand(side, generator=g) < 0.4 for side in sides]
            x = [torch.rand(side, generator=g) for side in sides]
            yield (*s, *x)

    def output(self, s, w, bias=None):
        """The reference's output in the form of the target layer."""
        return self.synapses.output(s, w, bias).view(-1, *self.target)


class LocalCase(Case):
    """``target`` is any form of the target layer; by default a flat one."""

    def __init__(self, in_channels, size, n_filters, kernel, stride, target=None):
        self.args = dict(kernel_size=kernel, stride=stride, n_filters=n_filters)
        self.dims, self.n_filters = len(size), n_filters
        self.locations = tuple(
            (n - k) // s + 1 for n, k, s in zip(size, kernel, stride, strict=True)
        )
        synapses = local(in_channels, size, n_filters, kernel, stride)
        super().__init__(
            synapses,
            (in_channels, *size),
            target or (synapses.n_target,),
            lambda: Local(**self.args),
        )


# in_channels, size, n_filters, kernel, stride, target layer
SIZES = {
    "1d": (2, (7,), 3, (3,), (2,), (3, 3)),
    "2d": (3, (5, 6), 2, (3, 2), (1, 2)),
    # A swap of channels, of kernel axes, of the axes of a layer, or of filters and
    # locations changes no size here, only the numbers.
    "2d square": (2, (3, 3), 4, (2, 2), (1, 1), (4, 2, 2)),
    # Some inputs are read by no location, and the form of the target means nothing.
    "2d gaps": (2, (8, 5), 2, (2, 1), (3, 2), (9, 1, 2)),
    "3d": (2, (4, 3, 5), 2, (2, 1, 3), (1, 2, 1), (2, 3, 2, 3)),
}
ALL = pytest.mark.parametrize("name", SIZES)
EACH_DIM = pytest.mark.parametrize("name", ["1d", "2d", "3d"])
BATCH = pytest.mark.parametrize("batch", [1, 3])
case = functools.cache(lambda name: LocalCase(*SIZES[name]))


def _random_case(dims, seed):
    """Every argument drawn separately for every dimension."""
    rng = random.Random(100 * dims + seed)

    def draw(low, high):
        return tuple(rng.randint(low, high) for _ in range(dims))

    kernel, stride = draw(1, 3), draw(1, 4)
    size = tuple(k + more for k, more in zip(kernel, draw(0, 4), strict=True))
    channels, filters = rng.randint(1, 3), rng.randint(1, 3)
    c = LocalCase(channels, size, filters, kernel, stride)
    if rng.random() < 0.5:
        c.target = (filters, *c.locations)
    return c


def _uniform(*shape, seed=0, low=0.0, high=1.0):
    g = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(*shape, generator=g)


def _close(actual, want, msg=""):
    torch.testing.assert_close(
        actual.detach().cpu().double(),
        want.detach().cpu().double(),
        rtol=RTOL,
        atol=ATOL,
        msg=lambda m: f"{msg} {m}",
    )


def _moved(a, b=0.0):
    """What a test measures is far larger than its tolerance."""
    assert (a - b).abs().max() > 100 * ATOL


def _learn(conn, activity, **kw):
    """One learning step with the given activity on the two layers."""
    s_pre, s_post, x_pre, x_post = activity
    conn.source.s, conn.target.s = s_pre, s_post
    conn.source.x, conn.target.x = x_pre, x_post
    conn.update(learning=True, **kw)


def _signs(c, w):
    """The sign of each source neuron, written at every weight that leaves it. For shapes
    in which a weight belongs to one synapse.
    """
    y = c.synapses
    total = y.matrix(w).sum(1)
    # No sum is so close to 0 that rounding could decide its sign. One of only zeros is 0.
    assert ((total == 0) | (total.abs() > 1e-3)).all()
    positive = torch.zeros(math.prod(c.param), dtype=torch.bool)
    positive[y.weight] = (total >= 0)[y.source]
    return positive.view(c.param)


def _one_sided(w, positive):
    return torch.where(positive, w.clamp(min=0), w.clamp(max=0))


def _two_signs(c, seed=0):
    """Weights in [-1, 1]; both kinds of neuron in every input channel."""
    w = _uniform(*c.param, seed=seed, low=-1.0)
    positive = _signs(c, w).flatten(1)
    assert positive.any(1).all() and not positive.all(1).any()
    return w


# --- The shape by itself --------------------------------------------------------------


@ALL
def test_sizes_after_bind(name):
    """One int for all dimensions means the same as one int per dimension.

    Caught: an int that stays an int.
    """
    c = case(name)
    shape = c.shape()
    for key, value in c.args.items():
        assert getattr(shape, key) == value, key
    assert shape.in_channels == c.source[0]
    assert shape.conv_size == c.locations
    assert tuple(shape.param_shape) == c.param
    assert c.param[1:] == (
        c.n_filters * math.prod(c.locations),
        math.prod(c.args["kernel_size"]),
    )
    assert tuple(shape.bias_shape) == (math.prod(c.target),)

    dims = c.dims
    same = LocalCase(1, (9,) * dims, 1, (3,) * dims, (2,) * dims)
    shape = Local(3, 2, 1)
    shape.bind(*same.layers())
    assert shape.kernel_size == (3,) * dims and shape.stride == (2,) * dims
    assert shape.conv_size == (4,) * dims
    assert tuple(shape.param_shape) == same.param


# The target layers have the size that comes out of the formula without any check.
@pytest.mark.parametrize(
    "wrong, source, n_target",
    [
        ({}, (1, 5, 5), 31),
        ({}, (1, 5, 5), 64),
        ({}, (1, 5, 5), 16),
        ({"n_filters": 0}, (1, 5, 5), 16),
        ({"n_filters": -2, "kernel_size": (7, 2)}, (1, 5, 5), 8),
        ({"kernel_size": (2, 2, 2)}, (1, 5, 5), 32),
        ({"kernel_size": (2,)}, (1, 5, 5), 8),
        ({"kernel_size": 0}, (1, 5, 5), 72),
        ({"kernel_size": (0, 2)}, (1, 5, 5), 48),
        ({"kernel_size": (6, 2)}, (1, 5, 5), 32),
        ({"kernel_size": 7}, (1, 5, 5), 2),
        ({"stride": (1,)}, (1, 5, 5), 8),
        ({"stride": 0}, (1, 5, 5), 32),
        ({"stride": -1}, (1, 5, 5), 8),
        ({}, (5,), 2),
        ({}, (1, 3, 3, 3, 3), 32),
    ],
)
def test_wrong_sizes_are_refused(wrong, source, n_target):
    """Caught: no check of the arguments, or none of the number of targets."""
    right = {"kernel_size": 2, "stride": 1, "n_filters": 2}
    Local(**right).bind(Input(shape=(1, 5, 5)), LIFNodes(32))
    with pytest.raises(ValueError):
        Local(**{**right, **wrong}).bind(Input(shape=source), LIFNodes(n_target))


@ALL
@BATCH
@pytest.mark.parametrize("device", DEVICES)
def test_apply(name, batch, device):
    """One set of weights for all samples, also in a batch dimension of 1, or one for
    each, with and without a bias; the output has the form of the target layer.

    Caught: the axes of the kernel, the input channels, or filters and locations
    exchanged; the weights of the first sample used for all; the bias ignored.
    """
    c, shape = case(name), case(name).shape()
    s = _uniform(batch, *c.source, seed=1, low=-1.0)
    bias = _uniform(c.param[1], seed=2)
    one, each = _uniform(*c.param, seed=3), _uniform(batch, *c.param, seed=4)
    for w in (one, one[None], each):
        for b in (None, bias):
            out = shape.apply(
                s.to(device), w.to(device), None if b is None else b.to(device)
            )
            want = c.output(s, w, b)
            assert out.shape == want.shape == (batch, *c.target)
            _close(out, want)
            _moved(want)


@EACH_DIM
@pytest.mark.parametrize("sets, batch", [(4, 2), (2, 4), (2, 1), (3, 2)])
def test_weights_for_another_number_of_samples_are_refused(sets, batch, name):
    """Caught: no check, so that one sample is used with every set."""
    c = case(name)
    with pytest.raises(ValueError):
        c.shape().apply(torch.ones(batch, *c.source), torch.ones(sets, *c.param))


@ALL
@BATCH
@pytest.mark.parametrize("device", DEVICES)
def test_corr(name, batch, device):
    """For each sample and weight, the product of its two neurons; also the gradient of
    ``apply``; and ``corr_sum`` is ``corr`` reduced over the batch.

    Caught: the mean over the batch given to every sample; the batch averaged where it is
    summed; the location axes exchanged.
    """
    c, shape = case(name), case(name).shape()
    pre = _uniform(batch, *c.source, seed=1, low=-1.0).to(device)
    post = _uniform(batch, *c.target, seed=2, low=-1.0).to(device)
    want = c.synapses.corr(pre, post)
    got = shape.corr(pre, post)
    assert got.shape == want.shape
    _close(got, want)
    _moved(want)

    w = _uniform(batch, *c.param, seed=3).to(device).requires_grad_()
    (shape.apply(pre, w) * post).sum().backward()
    _close(got, w.grad)

    for reduction in (torch.sum, torch.mean, torch.amax):
        _close(shape.corr_sum(pre, post, reduction), reduction(want, 0))


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_random_sizes(dims, seed):
    """``apply``, ``corr`` and ``offset`` with sizes drawn at random.

    Caught: the kernel read backwards; the stride ignored in one dimension.
    """
    c = _random_case(dims, seed)
    shape = c.shape()
    s, post = _uniform(2, *c.source, seed=1), _uniform(2, *c.target, seed=2)
    w = _uniform(*c.param, seed=3)
    each = _uniform(2, *c.param, seed=4)
    _close(shape.apply(s, w), c.output(s, w))
    _close(shape.apply(s, each), c.output(s, each))
    _close(shape.corr(s, post), c.synapses.corr(s, post))
    offset = shape.offset(w)
    assert offset.shape in (c.target, (1, *c.target))
    _close(offset.view(c.target), c.synapses.matrix(w).sum(0).view(c.target))
    _close(shape.offset(each), c.synapses.matrix(each).sum(1).view(2, *c.target))
    _moved(c.output(s, w))
    _moved(c.synapses.corr(s, post))


def _four(c, batch, device="cpu", seed=0):
    """Two pairs of traces and spikes, ``(p_plus, s_post, s_pre, p_minus)``."""
    p_plus, p_minus = (
        _uniform(batch, *side, seed=seed + i, low=-1.0).to(device)
        for i, side in enumerate((c.source, c.target))
    )
    s_pre, s_post = (
        (_uniform(batch, *side, seed=seed + i + 5) < 0.4).float().to(device)
        for i, side in enumerate((c.source, c.target))
    )
    return p_plus, s_post, s_pre, p_minus


def _eligibility(c, past):
    p_plus, s_post, s_pre, p_minus = past
    return c.synapses.corr(p_plus, s_post) + c.synapses.corr(s_pre, p_minus)


@ALL
@BATCH
@pytest.mark.parametrize("device", DEVICES)
def test_eligibility(name, batch, device):
    """Each sample by itself, or, when that is not needed, anything with the same sum
    over the batch. An earlier result that is handed back is not added to.

    Caught: the second pair left out; the mean over the batch given to every sample; the
    earlier result added.
    """
    c, shape = case(name), case(name).shape()
    past = _four(c, batch, device)
    want = _eligibility(c, past)
    first = shape.eligibility(*past, per_sample=True)
    assert first.shape == want.shape
    _close(first, want)
    shared = shape.eligibility(*past, per_sample=False)
    assert tuple(shared.shape[1:]) == c.param
    _close(shared.sum(0), want.sum(0))
    _moved(want)

    past = _four(c, batch, device, seed=20)
    again = shape.eligibility(*past, per_sample=True, out=first)
    _close(again, _eligibility(c, past))


def _rewards(c, batch):
    """Every form of a reward."""
    ones = (1,) * len(c.param)
    return {
        "number": 0.7,
        "0-dimensional": torch.tensor(0.7),
        "sample": _uniform(batch, *ones, seed=4, low=-1.0, high=2.0),
        "weight": _uniform(*c.param, seed=5, low=-1.0, high=2.0),
        "sample and weight": _uniform(batch, *c.param, seed=6, low=-1.0, high=2.0),
        # With all dimensions: ``[n, 1, 1]`` is one per sample.
        "target": _uniform(1, 1, c.param[1], 1, seed=7, low=-1.0, high=2.0),
        "input channel": _uniform(1, c.param[0], 1, 1, seed=8, low=-1.0, high=2.0),
    }


FORMS = list(_rewards(case("1d"), 1))


@ALL
@BATCH
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("device", DEVICES)
def test_add_rewarded(name, batch, form, device):
    """``w += rate * reward * eligibility``, summed or averaged over the batch.

    Caught: a reward per sample averaged first; the second pair left out.
    """
    c, shape = case(name), case(name).shape()
    past, reward = _four(c, batch, device), _rewards(c, batch)[form]
    e = _eligibility(c, past)
    w0, rate = _uniform(*c.param, seed=9), torch.tensor(0.05)
    given = reward.to(device) if isinstance(reward, torch.Tensor) else reward
    for reduction in (torch.sum, torch.mean):
        w = w0.to(device, copy=True)
        shape.add_rewarded_(w, past, rate, given, reduction)
        _close(w, w0 + reduction(0.05 * reward * e, 0))
        _moved(w.cpu(), w0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batches", [(3, 1), (1, 3), (3, 2)])
@EACH_DIM
def test_unequal_numbers_of_samples_are_refused(name, batches, device):
    """The two sides of ``corr``, and either pair of ``eligibility``.

    Caught: one sample used for all of the other side.
    """
    c, shape = case(name), case(name).shape()
    pre = torch.ones(batches[0], *c.source, device=device)
    post = torch.ones(batches[1], *c.target, device=device)
    same = torch.ones(batches[0], *c.target, device=device)
    assert shape.corr(pre, same).shape == (batches[0], *c.param)
    with pytest.raises(ValueError):
        shape.corr(pre, post)
    for per_sample in (True, False):
        for past in ((pre, post, pre, same), (pre, same, pre, post)):
            with pytest.raises(ValueError):
                shape.eligibility(*past, per_sample=per_sample)


@ALL
def test_signs_and_sums_of_the_weights(name):
    """``source_positive`` and ``abs_sum``, for one set of weights and for each of two.

    Caught: the sign taken per target, or per input channel; one sum per target.
    """
    c, shape = case(name), case(name).shape()
    sets = [_two_signs(c, seed=1), _two_signs(c, seed=2)]
    signs = [_signs(c, w) for w in sets]
    sums = [w.abs().sum(2, keepdim=True).expand(c.param) for w in sets]
    # A weight that is given has a neuron; so every entry can be compared.
    assert torch.equal(shape.source_positive(sets[0]).expand(c.param), signs[0])
    _close(shape.abs_sum(sets[0]).expand(c.param), sums[0])
    both = torch.stack(sets)
    assert torch.equal(
        shape.source_positive(both).expand(both.shape), torch.stack(signs)
    )
    _close(shape.abs_sum(both).expand(both.shape), torch.stack(sums))


def test_a_sum_of_zero_is_excitatory():
    """Three inputs, kernel 2, stride 1, two filters: input 1 is read four times.

    Caught: ``> 0`` for ``>= 0``.
    """
    c = LocalCase(1, (3,), 2, (2,), (1,))
    # Rows: targets 0 to 3, that is, filter 0 at both locations, then filter 1.
    w = torch.tensor([[[-1.0, 0.5], [0.5, -1.0], [0.5, -0.75], [-0.25, 0.5]]])
    # Input 0: -1 + 0.5; input 1: 0.5 + 0.5 - 0.75 - 0.25 = 0; input 2: -1 + 0.5.
    want = [[[False, True], [True, False], [False, True], [True, False]]]
    assert c.shape().source_positive(w).expand(c.param).tolist() == want


# --- Learning -------------------------------------------------------------------------


def test_small_case_by_hand():
    """Three inputs, kernel (a, b), stride 1, two filters. Targets 0 and 1 are filter 0 at
    its two locations, targets 2 and 3 filter 1. Targets 0 and 2 read input 0 through
    their a and input 1 through their b, targets 1 and 3 read inputs 1 and 2.

    PostPre, nu = (0.1, 0.2), all weights 0.5. Inputs 1 and 2 spike, with traces 0.5 and
    0.25, and target 1 spikes; the traces of the targets are 1, 2, 0 and 3.
    target 0: a stays, b - 0.1 * 1; target 1: a - 0.1 * 2 + 0.2 * 0.5 and
    b - 0.1 * 2 + 0.2 * 0.25; target 2 stays; target 3: both - 0.1 * 3.

    MSTDP without lag, e = exp(-1/20), rate times reward 0.1 * 2 = 0.2.
    spikes of inputs, targets   zeta
    1, 1                        target 1: a 1 - 1
    2, 2                        target 2: b e; target 1: b -e
    none, 3                     target 3: a e^2, b e

    Caught: filters and locations exchanged; the kernel read backwards.
    """
    c = LocalCase(1, (3,), 2, (2,), (1,))

    def learn(rule, nu, steps, **kw):
        f = tf.Weight("w", torch.full(c.param, 0.5), learning_rule=rule, nu=nu, **kw)
        conn = c.connection(f)
        for s_pre, s_post, x_pre, x_post in steps:
            step = [[s_pre]], [s_post], [[x_pre]], [x_post]
            _learn(conn, [torch.tensor(v) for v in step], reward=2.0)
        return conn

    F, T = False, True
    step = [F, T, T], [F, T, F, F], [9, 0.5, 0.25], [1.0, 2.0, 0.0, 3.0]
    conn = learn(M.PostPre, (0.1, 0.2), [step])
    _close(conn.w, torch.tensor([[[0.5, 0.4], [0.4, 0.35], [0.5, 0.5], [0.2, 0.2]]]))
    s = torch.tensor([[[1.0, 10.0, 100.0]]])
    _close(conn.compute(s), torch.tensor([[4.5, 39.0, 5.5, 22.0]]))

    unused = [0.0] * 3, [0.0] * 4  # the rule has its own traces
    steps = [
        ([F, T, F], [F, T, F, F], *unused),
        ([F, F, T], [F, F, T, F], *unused),
        ([F, F, F], [F, F, F, T], *unused),
    ]
    e = math.exp(-1 / 20)
    conn = learn(M.MSTDP, (0.1, 0.1), steps, zero_lag=True)
    zeta = torch.tensor([[[0, 0], [0, -e], [0, e], [e**2, e]]])
    _close(conn.w, 0.5 + 0.2 * zeta)


# "limits" and "signs" are for the test; the rest goes to the feature.
OPTIONS = {
    "plain": {},
    "limits per weight and decay": {"limits": True, "decay": 0.01},
    "signs": {"signs": True},
    "mean over the batch": {"reduction": torch.mean},
    "x_tar": {"x_tar": 0.3},
    "x_tar and mu": {"x_tar": 0.3, "mu": 1.5},
    "zero_lag": {"zero_lag": True},
    "time constants": {"tc_plus": 5.0, "tc_minus": 9.0},
    "all time constants": {"tc_plus": 5.0, "tc_minus": 9.0, "tc_e_trace": 6.0},
}
OWN = {
    "x_tar": ("DiehlAndCook",),
    "x_tar and mu": ("DiehlAndCook",),
    "zero_lag": REWARD_RULES,
    "time constants": ("MSTDP",),
    "all time constants": ("MSTDPET",),
}
RULE_CASES = [(r, o) for r in RULES for o in OPTIONS if r in OWN.get(o, RULES)]


@ALL
@BATCH
@pytest.mark.parametrize("rule, option", RULE_CASES)
def test_rule_matches_reference(rule, option, batch, name):
    """Every rule and option, compared after each of 12 steps. The reward is a number, one
    per sample and a tensor without dimensions, in turn: ``MSTDPET`` keeps one trace per
    sample, so the form may change in the middle of a run.

    Caught: the axes of the kernel, the channels, or filters and locations exchanged; the
    batch averaged; the sign taken per target; ``keeps_samples = False``.
    """
    c, given = case(name), dict(OPTIONS[option])
    signed, limited = given.pop("signs", False), given.pop("limits", False)
    w0 = _two_signs(c) if signed else _uniform(*c.param)
    limits = [w0 - 0.02, w0 + 0.02] if limited else [-1.0 if signed else 0.0, 1.0]
    positive = _signs(c, w0) if signed else None
    weight = tf.Weight(
        "w",
        w0.clone(),
        range=limits,
        learning_rule=RULES[rule],
        nu=NU[rule],
        enforce_polarity=signed,
        **given,
    )
    conn = c.connection(weight, batch=batch, dt=0.5)
    start = _one_sided(w0, positive) if signed else w0
    assert torch.equal(conn.w, start)

    if "reduction" in given:
        given["reduction"] = "mean"
    reference = RuleReference(
        c.synapses, start, rule, NU[rule], *limits, dt=0.5, positive=positive, **given
    )
    per_sample = torch.linspace(-1.0, 2.0, batch).view(-1, 1, 1, 1)
    rewards = 0.7, per_sample, torch.tensor(0.7)
    for t, activity in enumerate(c.activity(12, batch)):
        reward = rewards[t % 3]
        _learn(conn, activity, **({"reward": reward} if rule in REWARD_RULES else {}))
        want = reference.step(
            *activity, reward=torch.as_tensor(reward).flatten().expand(batch)
        )
        _close(conn.w, want, f"step {t}:")
    _moved(conn.w, start)
    at_limit = (conn.w == limits[0]) | (conn.w == limits[1])
    assert at_limit.any() if limited else not at_limit.all()


@EACH_DIM
@BATCH
@pytest.mark.parametrize("form", [*FORMS, "sample, short"])
@pytest.mark.parametrize("averaged", [False, True])
@pytest.mark.parametrize("rule", REWARD_RULES)
def test_reward(rule, averaged, form, batch, name):
    """Every form of a reward, also one per sample as ``[batch, 1, 1]``, as the rules
    describe it. The average of one update is that update.

    Caught: a reward per sample averaged first; the mean over the batch given to every
    sample.
    """
    c = case(name)
    reward, w0 = _rewards(c, batch)[form.split(",")[0]], _uniform(*c.param)
    weight = tf.Weight(
        "w",
        w0.clone(),
        range=[-5.0, 5.0],
        learning_rule=RULES[rule],
        nu=NU[rule],
        average_update=int(averaged),
    )
    conn = c.connection(weight, batch=batch)
    reference = RuleReference(c.synapses, w0, rule, NU[rule], -5.0, 5.0)
    full = torch.as_tensor(reward).expand(batch, *c.param)
    if form == "sample, short":
        reward = reward.view(batch, 1, 1)
    for activity in c.activity(10, batch):
        _learn(conn, activity, reward=reward)
        _close(conn.w, reference.step(*activity, reward=full))
    _moved(conn.w, w0)


@needs_gpu
@EACH_DIM
@pytest.mark.parametrize("rule", RULES)
def test_rule_on_a_gpu(rule, name):
    """The connection is moved after two steps, so what a rule remembers moves too.

    Caught: the second pair of the eligibility left out; the mean over the batch given to
    every sample.
    """
    c, w0 = case(name), _uniform(*case(name).param)
    weight = tf.Weight(
        "w", w0.clone(), range=[0.0, 1.0], learning_rule=RULES[rule], nu=NU[rule]
    )
    conn = c.connection(weight, batch=3)
    reference = RuleReference(c.synapses, w0, rule, NU[rule], 0.0, 1.0)
    reward = torch.tensor([0.5, -1.0, 2.0])
    for t, activity in enumerate(c.activity(8, 3)):
        if t == 2:
            conn.to("cuda")
        device = conn.w.device
        kw = {"reward": reward.view(3, 1, 1).to(device)} if rule in REWARD_RULES else {}
        _learn(conn, [x.to(device) for x in activity], **kw)
        _close(conn.w, reference.step(*activity, reward=reward), f"step {t}:")
        s = activity[0]
        _close(conn.compute(s.to(device)), c.output(s, reference.w))
    assert conn.w.is_cuda
    _moved(conn.w.cpu(), w0)


@EACH_DIM
@pytest.mark.parametrize("batch, rewards", [(1, 3), (3, 2), (2, 4)])
@pytest.mark.parametrize("reduction", [None, torch.mean])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rule", REWARD_RULES)
def test_rewards_for_another_number_of_samples_are_refused(
    rule, full, reduction, batch, rewards, name
):
    """A property of the rules that holds on every shape.

    Caught: a rule without the check.
    """
    c = case(name)
    weight = tf.Weight(
        "w",
        _uniform(*c.param),
        learning_rule=RULES[rule],
        nu=(1, 1),
        reduction=reduction,
    )
    conn = c.connection(weight, batch=batch)
    reward = torch.ones(rewards, *(c.param if full else (1, 1)))
    with pytest.raises(ValueError, match=f"rewards for {rewards} samples"):
        for step in c.activity(3, batch):
            _learn(conn, step, reward=reward)


@ALL
@pytest.mark.parametrize("rule", RULES)
def test_source_neurons_keep_their_sign(rule, name):
    """Large steps in both directions: no weight crosses 0, and one that starts at 0 can
    grow on the side of its source neuron.

    Caught: the sign taken per target, or per input channel.
    """
    c = case(name)
    w0 = _two_signs(c)
    excitatory = _signs(c, w0)
    weight = tf.Weight(
        "w",
        w0.clone(),
        range=[-1, 1],
        learning_rule=RULES[rule],
        nu=(0.4, 0.4) if rule in REWARD_RULES else (0.05, 0.05),
        enforce_polarity=True,
        **({"x_tar": 0.5} if rule == "DiehlAndCook" else {}),
    )
    conn = c.connection(weight)
    start = _one_sided(w0, excitatory)
    assert torch.equal(conn.w, start) and (start == 0).any()
    grew = torch.zeros(c.param, dtype=torch.bool)
    for t, activity in enumerate(c.activity(20)):
        kw = {"reward": (-1.0) ** (t // 3)} if rule in REWARD_RULES else {}
        _learn(conn, activity, **kw)
        size = torch.where(excitatory, conn.w, -conn.w)
        assert (size >= 0).all(), t
        grew |= (start == 0) & (size > 100 * ATOL)
    assert grew.any()


@EACH_DIM
@pytest.mark.parametrize("rule", RULES)
def test_reset_starts_afresh(rule, name):
    """After a reset, also with another batch size, only the weights are left.

    Caught: a connection that keeps its traces (``reset_state_variables`` doing nothing).
    """
    c, w0 = case(name), _uniform(*case(name).param)
    weight = tf.Weight(
        "w", w0.clone(), range=[-5.0, 5.0], learning_rule=RULES[rule], nu=NU[rule]
    )
    conn = c.connection(weight)
    kw = {"reward": 0.6} if rule in REWARD_RULES else {}
    for run, batch in enumerate((1, 1, 3, 1)):
        start = conn.w.clone()
        reference = RuleReference(c.synapses, start, rule, NU[rule], -5.0, 5.0)
        for activity in c.activity(4, batch, seed=run):
            _learn(conn, activity, **kw)
            _close(conn.w, reference.step(*activity, reward=0.6), f"run {run}:")
        _moved(conn.w, start)
        conn.reset_state_variables()


def _network(c, conn=None, steps=15, rule="PostPre", w=None):
    """A network with the connection, and monitors of both layers. Without ``conn`` one of
    the case's shape.
    """
    source, target = c.layers() if conn is None else (conn.source, conn.target)
    net = Network(dt=1.0)
    net.add_layer(source, "in")
    net.add_layer(target, "out")
    if conn is None:
        weight = tf.Weight(
            "w", w.clone(), range=[0.0, 9.0], learning_rule=RULES[rule], nu=(0.05, 0.1)
        )
        conn = MulticompartmentConnection(
            source, target, device="cpu", pipeline=[weight], topology=c.topology()
        )
    net.add_connection(conn, "in", "out")
    for layer in ("in", "out"):
        net.add_monitor(Monitor(net.layers[layer], ["s", "x"], time=steps), layer)
    return net


def _follow(c, net, reference):
    """What the monitors recorded, taken through the reference: the target layer spikes
    as it does with the reference's output as its input.
    """
    alone = c.layers()[1]
    alone.compute_decays(1.0)
    recorded = [net.monitors[k].get(v) for v in "sx" for k in ("in", "out")]
    before = torch.zeros(1, *c.source)  # a spike arrives one step later
    for s_pre, s_post, x_pre, x_post in zip(*recorded, strict=True):
        alone.forward(c.output(before, reference.w).float())
        assert torch.equal(alone.s, s_post.view_as(alone.s).bool())
        reference.step(
            s_pre.view(1, *c.source),
            s_post.view(1, *c.target),
            x_pre.view(1, *c.source),
            x_post.view(1, *c.target),
            reward=0.5,
        )
        before = s_pre.view(1, *c.source)
    assert 0 < recorded[1].float().mean() < 1


@pytest.mark.parametrize("rule", ["PostPre", "MSTDPET"])
@ALL
def test_in_a_network(name, rule):
    """``Network.run`` with the layers' own spikes and traces, read back by monitors; and
    the target layer spikes as it does with the reference's output as its input.

    Caught: filters and locations exchanged; the stride ignored in one dimension.
    """
    c, w0, steps = case(name), _uniform(*case(name).param, high=9.0), 15
    net = _network(c, steps=steps, rule=rule, w=w0)
    spikes = _uniform(steps, 1, *c.source, seed=1) < 0.4
    net.run({"in": spikes}, time=steps, reward=0.5)
    reference = RuleReference(c.synapses, w0, rule, (0.05, 0.1), 0.0, 9.0)
    _follow(c, net, reference)
    w = net.connections[("in", "out")].w
    _close(w, reference.w)
    _moved(w, w0)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_input_without_a_batch_dimension(dims, rule):
    """``[time, 1, *size]`` for a layer ``(1, *size)`` is one sample.

    Caught: such an input refused, by the output or by what the rules read.
    """
    c = LocalCase(1, (6, 5, 3)[:dims], 2, (2, 2, 1)[:dims], (2, 1, 2)[:dims])
    w0, steps = _uniform(*c.param, high=9.0), 12
    spikes = _uniform(steps, 1, *c.source, seed=1) < 0.4
    runs = []
    for given in (spikes, spikes.squeeze(1)):
        net = _network(c, steps=steps, rule=rule, w=w0)
        net.run({"in": given}, time=steps, reward=0.5)
        s = net.monitors["out"].get("s").view(steps, -1)
        runs.append((s, net.connections[("in", "out")].w))
    assert runs[0][0].any() and torch.equal(runs[0][0], runs[1][0])
    _close(runs[1][1], runs[0][1])
    _moved(runs[0][1], w0)


@EACH_DIM
def test_channels_are_not_samples(name):
    """``Network.run`` reads ``[time, 2, *size]`` for a layer ``(2, *size)`` as one sample,
    not as two. The connection itself, called without the batch dimension, refuses.

    Caught: the input read as a batch of two; no error from the connection.
    """
    c = case(name)
    w, x = _uniform(*c.param), _uniform(20, 1, *c.source) < 0.4
    spikes = []
    for given in (x.squeeze(1), x):
        net = _network(c, steps=20, w=w)
        net.run({"in": given}, time=20)
        spikes.append(net.monitors["out"].get("s"))
    assert net.batch_size == 1 and spikes[1].any() and torch.equal(*spikes)
    with pytest.raises(ValueError, match="no batch dimension"):
        net.connections["in", "out"].compute(x[0, 0])


@EACH_DIM
@pytest.mark.parametrize("own_weights", [False, True])
@pytest.mark.parametrize("by_function", [False, True])
def test_window_of_past_spikes(by_function, own_weights, name):
    """A CSRM target gets a window of the last steps, with weights that change: those of
    each step, or, from a connection made by a function, the current ones.

    Caught: a function that forgets the habits of the old classes; the weights of the
    first sample used for all.
    """
    c, batch, steps = case(name), 3, 4
    source, target = Input(shape=c.source), CSRMNodes(shape=c.target)
    for layer in (source, target):
        layer.compute_decays(1.0)
        layer.set_batch_size(batch)
    w, each = _uniform(*c.param), torch.ones(batch, *c.param)
    if by_function:
        conn = MCC_LOCAL[c.dims](source, target, **c.args, w=w.clone())
    else:
        conn = MulticompartmentConnection(
            source,
            target,
            device="cpu",
            pipeline=[tf.Weight("w", w.clone())],
            topology=c.topology(),
        )
    if own_weights:
        each = _uniform(batch, *c.param, seed=3)
        conn.append_pipeline(tf.Intensity("i", each.clone()))
    spikes = _uniform(steps, batch, *c.source, seed=1) < 0.5
    for s in spikes:
        window = conn.compute_window(s)
        used = conn.w.clone()
        conn.w *= 0.8
    want = [
        c.output(s, each * used / (1 if by_function else 0.8 ** (steps - 1 - t)))
        for t, s in enumerate(spikes)
    ]
    assert window.shape == (batch, target.res_window_size, *c.target)
    _close(window[:, -steps:], torch.stack(want, 1))
    assert not window[:, :-steps].any()
    _moved(window)


@EACH_DIM
def test_network_masks_act_on_the_weights(name):
    """``Network.run(masks=...)``: masked weights are 0 after every step; a mask of the
    feature stays as well.

    Caught: either mask ignored.
    """
    c, w0 = case(name), _uniform(*case(name).param, low=1.0, high=3.0)
    of_run, of_feature = _uniform(*c.param) < 0.4, _uniform(*c.param, seed=1) < 0.4
    weight = tf.Weight(
        "w", w0.clone(), learning_rule=M.Hebbian, nu=(0.01, 0.01), mask=of_feature
    )
    conn = c.connection(weight)
    net = _network(c, conn, steps=10)
    spikes = _uniform(10, 1, *c.source, seed=1) < 0.5
    net.run({"in": spikes}, time=10, masks={("in", "out"): of_run})
    mask = of_run | of_feature
    assert (of_run & ~of_feature).any() and (of_feature & ~of_run).any()
    assert not conn.w[mask].any() and conn.w[~mask].all()
    _moved(conn.w[~mask], w0[~mask])


# --- Features -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_any_pipeline_matches_its_recurrence(seed):
    """Up to four features in any order, with one value for the batch or one per sample;
    often a bias per target at the end and a ``MeanField`` at any place. The second step
    may use what the first one kept.

    Caught: the weights of the first sample used for all; filters and locations
    exchanged; the bias ignored; an offset in another order.
    """
    rng = random.Random(seed)
    c, batch = case(rng.choice(list(SIZES))), rng.choice([1, 3])
    s = _uniform(batch, *c.source, seed=seed + 1) < 0.5
    a = torch.ones(batch, *c.param)  # A <- v A
    b = torch.zeros(batch, *c.param)  # B <- v B, or B <- B + v
    pipeline = []
    kinds = ["Weight", "Mask", "Intensity", "Probability", "Bias", "Degradation"]
    for i, kind in enumerate(rng.choices(kinds, k=rng.randint(1, 4))):
        copies = (batch,) if rng.random() < 0.3 else ()
        value = _uniform(*copies, *c.param, seed=100 * seed + i)
        if kind == "Mask":
            value = value > 0.3
        if kind == "Probability":  # 0 or 1, so nothing is left to chance
            value = (value > 0.3).float()
        pipeline.append(getattr(tf, kind)(f"f{i}", value.clone()))
        if kind == "Bias":
            b = b + value
        elif kind == "Degradation":
            b = b - value
        else:
            a, b = a * value, b * value
    bias = _uniform(c.param[1], seed=seed) if rng.random() < 0.5 else None
    if bias is not None:
        pipeline.append(tf.Bias("per target", bias.clone()))
    spikes = s.double()
    if rng.random() < 0.4:
        pipeline.insert(rng.randint(0, len(pipeline)), tf.MeanField())
        spikes = torch.stack([torch.full_like(x, x.mean()) for x in spikes])

    offset = c.synapses.matrix(b).sum(1).view(batch, *c.target)
    want = c.output(spikes, a, bias) + offset
    conn = c.connection(*pipeline, batch=batch)
    for _ in range(2):
        out = conn.compute(s)
        assert tuple(out.shape) == (batch, *c.target)
        _close(out, want)
    _moved(want)


@EACH_DIM
def test_mean_field(name):
    """Every spike becomes the mean of its sample.

    Caught: filters and locations exchanged.
    """
    c, w = case(name), _uniform(*case(name).param)
    conn = c.connection(tf.MeanField(), tf.Weight("w", w.clone()), batch=3)
    s = torch.zeros(3, *c.source)
    s[0, 0], s[1, :, 0] = 1, 1  # one channel; one row; the third sample is silent
    mean = s.flatten(1).mean(1).view(-1, *[1] * len(c.target))
    want = mean * c.output(torch.ones(1, *c.source), w)
    _close(conn.compute(s), want)
    _moved(want)


@EACH_DIM
def test_probability_draws_once_per_synapse(name):
    """With spikes everywhere, a target gives a sum of some of the powers of 2 that are
    its weights. Every synapse is drawn by itself, at every step again.

    Caught: one draw for all locations.
    """
    c = case(name)
    channels, n_target, kernel = c.param
    entries, steps = channels * kernel, 300
    powers = 2.0 ** torch.arange(entries).view(channels, 1, kernel).expand(c.param)
    conn = c.connection(
        tf.Probability("p", torch.full(c.param, 0.5)), tf.Weight("w", powers.clone())
    )
    torch.manual_seed(0)
    ones = torch.ones(1, *c.source)
    total = torch.stack([conn.compute(ones).flatten() for _ in range(steps)]).long()
    # The bits of a sum are the synapses that were drawn, [steps, targets * entries].
    bits = torch.stack([total >> i & 1 for i in range(entries)], -1).flatten(1).double()
    # 0.5 with a standard deviation of 0.029
    assert ((bits.mean(0) - 0.5).abs() < 0.15).all()
    alike = (2 * bits - 1).T @ (2 * bits - 1) / steps  # 0 with one of 0.058
    alike.fill_diagonal_(0)
    assert alike.abs().max() < 0.35


PARAM = case("2d").param
ANN = [torch.rand(4, 3), torch.rand(math.prod(PARAM), 4)]
REFUSED = {
    kind: lambda kind=kind, **kw: [getattr(tf, kind)("f", torch.ones(PARAM), **kw)]
    for kind in ("Weight", "Intensity", "Bias", "Probability", "Degradation")
}
REFUSED["Mask"] = lambda **kw: [tf.Mask("f", torch.ones(PARAM, dtype=torch.bool), **kw)]


@pytest.mark.parametrize("kind", REFUSED)
def test_sparse_features_are_refused(kind):
    """The same feature without ``sparse=True`` is taken.

    Caught: a shape that is a kind of ``Dense``.
    """
    case("2d").connection(*REFUSED[kind]())
    pipeline = REFUSED[kind](sparse=True)
    with pytest.raises(ValueError):
        case("2d").connection(*pipeline)


@pytest.mark.parametrize(
    "cls", [tf.AdaptationBaseSynapsHistory, tf.AdaptationBaseOtherSynaps]
)
def test_adaptation_is_refused(cls):
    """These features need one value per pair of neurons.

    Caught: a shape that is a kind of ``Dense``.
    """
    weight = tf.Weight("w", torch.ones(PARAM))
    feature = cls("f", torch.ones(PARAM), ann_values=ANN)
    with pytest.raises(ValueError):
        case("2d").connection(weight, feature)


@pytest.mark.parametrize("kind", ["Weight", "Mask", "Intensity", "Probability"])
def test_factor_after_a_bias_per_target_is_refused(kind):
    """A bias per target is added at the end; one per weight may be multiplied.

    Caught: a shape without ``bias_shape``.
    """
    per_weight, per_target = torch.ones(PARAM), torch.ones(PARAM[1])
    case("2d").connection(tf.Bias("b", per_weight), *REFUSED[kind]())
    case("2d").connection(*REFUSED[kind](), tf.Bias("b", per_target))
    pipeline = [tf.Bias("b", per_target), *REFUSED[kind]()]
    with pytest.raises(ValueError):
        case("2d").connection(*pipeline)


@ALL
def test_normalize(name):
    """The absolute weights of every (input channel, target) kernel sum to ``norm``; an
    empty kernel stays empty.

    Caught: one sum per target.
    """
    c = case(name)
    w0 = _uniform(*c.param, low=-1.0)
    w0[1, 0] = 0
    conn = c.connection(tf.Weight("w", w0.clone(), norm=2.5))
    conn.normalize()
    size = w0.abs().sum(2, keepdim=True)
    _close(conn.w, w0 * 2.5 / torch.where(size == 0, 1.0, size))
    _moved(conn.w, w0)
    sums = conn.w.abs().sum(2)
    assert sums[1, 0] == 0 and (sums > 0).sum() == sums.numel() - 1


# --- The functions with the arguments of the old classes ------------------------------


def _by_function(c, batch=1, **kw):
    conn = MCC_LOCAL[c.dims](*c.layers(batch), **c.args, **kw)
    assert isinstance(conn, MulticompartmentConnection)
    conn.dt = 1.0
    return conn


@EACH_DIM
@BATCH
@pytest.mark.parametrize("signs", [False, True])
@pytest.mark.parametrize("rule", RULES)
def test_function_with_every_argument(rule, signs, batch, name):
    """Weights, bias, limits, norm, signs, decay, rule and an option of the rule: the
    output, a learning step and the norm, eight times.

    Caught: ``weight_decay`` ignored; one sum per target for ``norm``; the norm times the
    size of the kernel; ``Dales_rule`` ignored; the bias ignored.
    """
    c = case(name)
    w = _uniform(*c.param, low=-1.0)
    excitatory = torch.zeros(c.param, dtype=torch.bool)
    excitatory[0] = True
    # One large weight of the right sign in every kernel, so that none shrinks to nothing.
    w[:, :, 0] = torch.where(excitatory[:, :, 0], 0.9, -0.9)
    b = _uniform(c.param[1], seed=1)
    option = {"DiehlAndCook": {"x_tar": 0.4}, "MSTDP": {"zero_lag": True}}
    option = option.get(rule, {})
    kw = {"Dales_rule": excitatory.clone()} if signs else {}
    conn = _by_function(
        c,
        batch,
        nu=NU[rule],
        reduction=torch.mean,
        weight_decay=0.02,
        w=w.clone(),
        b=b.clone(),
        wmin=-1.5,
        wmax=1.0,
        norm=1.5,
        update_rule=RULES[rule],
        **kw,
        **option,
    )
    start = _one_sided(w, excitatory) if signs else w
    assert torch.equal(conn.w, start) and torch.equal(conn.b, b)
    reference = RuleReference(
        c.synapses,
        start,
        rule,
        NU[rule],
        -1.5,
        1.0,
        decay=0.02,
        reduction="mean",
        positive=excitatory if signs else None,
        **option,
    )
    for activity in c.activity(8, batch):
        _close(conn.compute(activity[0]), c.output(activity[0], reference.w, b))
        _learn(conn, activity, **({"reward": 0.6} if rule in REWARD_RULES else {}))
        after = reference.step(*activity, reward=0.6)
        _close(conn.w, after)
        size = after.abs().sum(2, keepdim=True)
        assert size.min() > 0.1
        reference.w = after * 1.5 / size
        conn.normalize()
        _close(conn.w, reference.w)
    _moved(conn.w, start)


@EACH_DIM
@pytest.mark.parametrize(
    "limits", [{}, {"wmin": 0.3}, {"wmax": 0.6}, {"wmin": 0.2, "wmax": 0.7}, "weight"]
)
def test_default_weights_are_cut_to_their_limits(limits, name):
    """The numbers of ``torch.rand`` in the form of the weights, cut and not spread.

    Caught: weights spread between their limits; the limits ignored.
    """
    c = case(name)
    if limits == "weight":
        low = _uniform(*c.param, high=0.5)
        limits = {"wmin": low, "wmax": low + 0.3}
    torch.manual_seed(5)
    draw = torch.rand(c.param)
    want = (
        draw.clamp(min=limits.get("wmin"), max=limits.get("wmax")) if limits else draw
    )
    torch.manual_seed(5)
    conn = _by_function(c, **limits)
    assert conn.w.dtype == torch.float32 and torch.equal(conn.w, want)
    s = _uniform(1, *c.source) < 0.5
    _close(conn.compute(s), c.output(s, conn.w))  # and there is no bias
    assert _by_function(c, w_dtype=torch.float64).w.dtype == torch.float64


@EACH_DIM
def test_weights_in_double_precision(name):
    """The output has the precision of the weights.

    Caught: spikes and weights in single precision.
    """
    c = case(name)
    w = _uniform(*c.param).double() / 3
    conn = _by_function(c, w=w.clone(), w_dtype=torch.float64)
    s = _uniform(1, *c.source) < 0.5
    gap = conn.compute(s).double() - c.output(s, w)
    assert gap.abs().max() < 1e-12


@pytest.mark.parametrize("dims", [1, 2, 3])
@pytest.mark.parametrize("wrong", [1, 2, 3])
def test_function_checks_the_number_of_dimensions(dims, wrong):
    """Caught: no check, so that ``MCC_LocalConnection2D`` makes a 1D connection."""
    layers = [cls(shape=(1, *(3,) * wrong)) for cls in (Input, LIFNodes)]
    if wrong == dims:
        MCC_LOCAL[dims](*layers, 1, 1, 1)
    else:
        with pytest.raises(ValueError, match=f"MCC_LocalConnection{dims}D"):
            MCC_LOCAL[dims](*layers, 1, 1, 1)


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_function_with_one_int_for_all_dimensions(dims):
    """In the order of the old classes: kernel, stride, filters, rates.

    Caught: kernel and stride exchanged.
    """
    c = LocalCase(2, (6,) * dims, 3, (2,) * dims, (3,) * dims)
    w = _uniform(*c.param)
    nu = NU["PostPre"]
    conn = MCC_LOCAL[dims](*c.layers(), 2, 3, 3, nu, w=w.clone(), update_rule=M.PostPre)
    conn.dt = 1.0
    reference = RuleReference(c.synapses, w, "PostPre", nu)
    for activity in c.activity(3):
        _close(conn.compute(activity[0]), c.output(activity[0], reference.w))
        _learn(conn, activity)
        _close(conn.w, reference.step(*activity))
    _moved(conn.w, w)


# --- ``Weight(mask=...)``, on every shape ---------------------------------------------

ON_SHAPE = {
    "dense": Case(dense(6, 5), (2, 3), (5,), Dense),
    "conv": Case(
        conv(2, (4, 5), 3, (2, 3), (1, 2), (1, 0), (1, 1)),
        (2, 4, 5),
        (3, 5, 2),
        lambda: Conv((2, 3), stride=(1, 2), padding=(1, 0)),
    ),
    "local": case("2d"),
}
# The dimensions of the weights that leave one source neuron (on a convolution, one input
# channel), and of those that ``norm`` takes together.
LEAVE = {"dense": (1,), "conv": (0, 2, 3)}
TOGETHER = {"dense": (0,), "conv": (2, 3), "local": (2,)}
ON_EACH = pytest.mark.parametrize("on", ON_SHAPE)


def _mask(c, seed=0):
    mask = _uniform(*c.param, seed=50 + seed) < 0.4
    assert mask.any() and not mask.all()
    return mask


def _reward(rule):
    return {"reward": 0.7} if rule in REWARD_RULES else {}


def _masked(c, w, mask, rule="PostPre", **kw):
    return tf.Weight(
        "w", w.clone(), learning_rule=RULES[rule], nu=NU[rule], mask=mask.clone(), **kw
    )


def _runs_on(c, conn, reference, mask, rule, batch=1, steps=4, seed=0):
    """Some steps like the reference; what is masked stays exactly 0."""
    for activity in c.activity(steps, batch, seed):
        s = activity[0]
        _close(conn.compute(s.to(conn.w.device)), c.output(s, reference.w))
        _learn(conn, [x.to(conn.w.device) for x in activity], **_reward(rule))
        _close(conn.w, reference.step(*activity, reward=0.7))
        assert not conn.w[mask.to(conn.w.device)].any()


MASK_OPTIONS = {
    "decay": {"range": [0.0, 1.0], "decay": 0.02},
    "0 outside the range": {"range": [0.3, 1.0]},
    "0 outside the range of each": {"range": [0.25, 1.0], "each": True},
    "signs": {"range": [-1.0, 1.0], "enforce_polarity": True},
    "averaged": {"range": [0.0, 1.0], "average_update": 1},
}


@ON_EACH
@BATCH
@pytest.mark.parametrize("option", MASK_OPTIONS)
@pytest.mark.parametrize("rule", RULES)
def test_mask_with_every_rule(rule, option, batch, on):
    """The weights that are not masked learn as they would by themselves.

    Caught: the mask not applied after learning, or before the limits; the sign taken
    before the mask; a mask that is True for the weights to keep.
    """
    c, given = ON_SHAPE[on], dict(MASK_OPTIONS[option])
    if option == "averaged" and rule in ("Hebbian", "DiehlAndCook"):
        given.pop("average_update")  # these rules do not average
    mask = _mask(c)
    low, high = given.pop("range")
    signed = "enforce_polarity" in given
    w0 = _uniform(*c.param, low=low, high=high)
    if given.pop("each", False):
        low, high = torch.full(c.param, low), torch.full(c.param, high)
    start, positive = w0.masked_fill(mask, 0), None
    if signed:
        leave = LEAVE.get(on)
        if leave is None:
            positive = _signs(c, start)
        else:
            positive = (start.sum(leave, keepdim=True) >= 0).expand(c.param)
        assert positive.any() and not positive.all()
        start = _one_sided(start, positive)
    conn = c.connection(
        _masked(c, w0, mask, rule, range=[low, high], **given), batch=batch
    )
    assert torch.equal(conn.w, start)
    reference = RuleReference(
        c.synapses,
        start,
        rule,
        NU[rule],
        low,
        high,
        decay=given.get("decay", 0.0),
        positive=positive,
        stored=~mask,
    )
    _runs_on(c, conn, reference, mask, rule, batch, steps=8)
    _moved(conn.w, start)
    conn.reset_state_variables()
    for activity in c.activity(3, batch, seed=1):
        _learn(conn, activity, **_reward(rule))
        assert not conn.w[mask].any()


@ON_EACH
def test_signs_are_found_after_the_mask(on):
    """The first source neuron (on a convolution, input channel) has one large weight that
    is masked and would turn its sign.

    Caught: the sign taken before the mask.
    """
    c = ON_SHAPE[on]
    y = c.synapses
    w = _uniform(*c.param, low=-0.5, high=-0.1)
    mask = torch.zeros(c.param, dtype=torch.bool)
    first = y.weight[y.source == 0][0]
    w.view(-1)[first], mask.view(-1)[first] = 100.0, True
    conn = c.connection(tf.Weight("w", w.clone(), enforce_polarity=True, mask=mask))
    assert torch.equal(conn.w, w.masked_fill(mask, 0))
    without = c.connection(tf.Weight("w", w.clone(), enforce_polarity=True))
    assert not torch.equal(without.w.masked_fill(mask, 0), conn.w)


@ON_EACH
@pytest.mark.parametrize("frequency", ["sample", "time step"])
def test_norm_leaves_masked_weights_out(frequency, on):
    """Caught: the mask not applied at the start."""
    c, mask = ON_SHAPE[on], _mask(ON_SHAPE[on])
    together = TOGETHER[on]
    # One whole group is masked.
    mask[tuple(slice(None) if d in together else 0 for d in range(mask.dim()))] = True
    w0 = _uniform(*c.param, low=0.2)
    conn = c.connection(
        tf.Weight("w", w0.clone(), norm=2.5, norm_frequency=frequency, mask=mask)
    )
    if frequency == "sample":
        conn.normalize()
    else:
        conn.compute(torch.ones(1, *c.source))
    start = w0.masked_fill(mask, 0)
    size = start.sum(together, keepdim=True)
    assert (size == 0).any()
    _close(conn.w, start * 2.5 / torch.where(size == 0, 1.0, size))
    assert not conn.w[mask].any()


@ON_EACH
@pytest.mark.parametrize("value", ["tensor", "number", "none"])
def test_mask_with_every_start(value, on):
    """Weights that are given, one number for all, or drawn by the feature. What the
    caller gave is not changed, also not by learning.

    Caught: the caller's weights set to 0; a mask only for weights that are given.
    """
    c, mask = ON_SHAPE[on], _mask(ON_SHAPE[on])
    w0 = _uniform(*c.param, low=0.2)
    given = {"tensor": w0.clone(), "number": 0.5, "none": None}[value]
    own = mask.clone()
    weight = tf.Weight(
        "w", given, range=[0.0, 1.0], learning_rule=M.Hebbian, nu=(0.01, 0.01), mask=own
    )
    conn = c.connection(weight)
    assert tuple(conn.w.shape) == c.param
    assert not conn.w[mask].any() and conn.w[~mask].all()
    if value == "tensor":
        assert torch.equal(conn.w[~mask], w0[~mask])
    if value == "number":
        assert (conn.w[~mask] == 0.5).all()
    for activity in c.activity(3):
        _learn(conn, activity)
    assert not conn.w[mask].any()
    assert torch.equal(own, mask)
    if value == "tensor":
        _moved(conn.w[~mask], w0[~mask])
        assert torch.equal(given, w0)


@ON_EACH
def test_mask_and_assigned_weights(on):
    """``conn.w = x``, also with 0 outside the range, and ``conn.w += x``.

    Caught: either one writes over the mask; the tensor that is assigned is changed.
    """
    c, mask = ON_SHAPE[on], _mask(ON_SHAPE[on])
    conn = c.connection(_masked(c, _uniform(*c.param, low=0.5), mask, range=[0.5, 9]))
    s = _uniform(1, *c.source) < 0.5
    conn.compute(s)  # which may keep the weights for the next step
    new = _uniform(*c.param, seed=1, low=0.5)
    given = new.clone()
    conn.w = given
    want = new.masked_fill(mask, 0)
    assert torch.equal(conn.w, want) and torch.equal(given, new)
    _close(conn.compute(s), c.output(s, want))
    conn.w += 1.0
    want = (new + 1).masked_fill(mask, 0)
    assert torch.equal(conn.w, want)
    _close(conn.compute(s), c.output(s, want))


def _file(conn):
    """The ``state_dict`` after a visit to a file."""
    file = io.BytesIO()
    torch.save(conn.state_dict(), file)
    file.seek(0)
    return torch.load(file, weights_only=True)


@ON_EACH
@pytest.mark.parametrize("had", ["another mask", "no mask"])
@pytest.mark.parametrize("rule", ["PostPre", "MSTDPET"])
def test_mask_is_saved_and_loaded(rule, had, on):
    """The file's mask replaces the one that was there: what only the old one covered
    learns now. The run goes on as the one that was saved.

    Caught: no mask in the file; the file's mask not taken over; the old one kept as well.
    """
    c = ON_SHAPE[on]
    mask, old = _mask(c), _mask(c, seed=1)
    w0 = _uniform(*c.param, low=0.3)
    start = w0.masked_fill(mask, 0)
    saved = c.connection(_masked(c, w0, mask, rule, range=[0.2, 1.0]))
    reference = RuleReference(c.synapses, start, rule, NU[rule], 0.2, 1.0, stored=~mask)
    _runs_on(c, saved, reference, mask, rule)
    state = _file(saved)
    assert state["feature.w.mask"].dtype == torch.bool
    assert torch.equal(state["feature.w.mask"], mask)

    kw = {"mask": old} if had == "another mask" else {}
    weight = tf.Weight(
        "w",
        _uniform(*c.param, seed=2, low=0.3),
        range=[0.2, 1.0],
        learning_rule=RULES[rule],
        nu=NU[rule],
        **kw,
    )
    conn = c.connection(weight)
    conn.load_state_dict(state)
    assert torch.equal(conn.w, saved.w)
    before = conn.w.clone()
    _runs_on(c, conn, reference, mask, rule, seed=1)
    only_old = old & ~mask
    _moved(conn.w[only_old], before[only_old])
    assert torch.equal(conn.state_dict()["feature.w.mask"], mask)


@ON_EACH
def test_masked_weights_stay_0_whatever_is_loaded(on):
    """A file with other numbers at the masked places, and one that has no mask.

    Caught: the mask not applied after loading.
    """
    c, mask = ON_SHAPE[on], _mask(ON_SHAPE[on])
    conn = c.connection(_masked(c, _uniform(*c.param), mask))
    other = _uniform(*c.param, seed=1, low=0.5)
    state = conn.state_dict()
    state["feature.w"] = other.clone()
    conn.load_state_dict(state)
    assert torch.equal(conn.w, other.masked_fill(mask, 0))
    conn.load_state_dict({"feature.w": 2 * other}, strict=False)
    assert torch.equal(conn.w, (2 * other).masked_fill(mask, 0))


@ON_EACH
def test_no_mask_no_key(on):
    """Caught: a mask saved for every weight."""
    c = ON_SHAPE[on]
    conn = c.connection(tf.Weight("w", _uniform(*c.param)))
    keys = [k for k in conn.state_dict() if k.startswith("feature.")]
    assert keys == ["feature.w"]


def _through_pickle(x):
    return pickle.loads(pickle.dumps(x))


def _through_a_file(x):
    file = io.BytesIO()
    torch.save(x, file)
    file.seek(0)
    return torch.load(file, weights_only=False)


COPIES = {
    "deepcopy": copy.deepcopy,
    "pickle": _through_pickle,
    "torch.save": _through_a_file,
}


@ON_EACH
@pytest.mark.parametrize("how", COPIES)
@pytest.mark.parametrize("alone", [False, True])
def test_mask_is_copied(alone, how, on):
    """A connection in the middle of a run, or a feature that has no connection yet. The
    copy and the original go on, each by itself.

    Caught: a copy without its mask.
    """
    c, mask, rule = ON_SHAPE[on], _mask(ON_SHAPE[on]), "MSTDP"
    w0 = _uniform(*c.param, low=0.3)
    feature = _masked(c, w0, mask, rule, range=[0.2, 1.0])
    start = w0.masked_fill(mask, 0)
    first, second = (
        RuleReference(c.synapses, start, rule, NU[rule], 0.2, 1.0, stored=~mask)
        for _ in range(2)
    )
    if alone:
        twin = c.connection(COPIES[how](feature))
        conn = c.connection(feature)
    else:
        conn = c.connection(feature)
        for reference in (first, second):  # the same steps for both
            if reference is first:
                _runs_on(c, conn, reference, mask, rule)
            else:
                for activity in c.activity(4):
                    reference.step(*activity, reward=0.7)
        twin = COPIES[how](conn)
    _runs_on(c, twin, second, mask, rule, seed=1)
    _runs_on(c, conn, first, mask, rule, seed=2)
    _moved(conn.w, twin.w)


@needs_gpu
@ON_EACH
@pytest.mark.parametrize("rule", ["DiehlAndCook", "MSTDPET"])
def test_mask_moves_with_the_connection(rule, on):
    """To the GPU and back, with steps at every place.

    Caught: a mask that stays on the CPU.
    """
    c, mask = ON_SHAPE[on], _mask(ON_SHAPE[on])
    w0 = _uniform(*c.param, low=0.3)
    conn = c.connection(_masked(c, w0, mask, rule, range=[0.2, 1.0]))
    start = w0.masked_fill(mask, 0)
    reference = RuleReference(c.synapses, start, rule, NU[rule], 0.2, 1.0, stored=~mask)
    for i, device in enumerate(("cpu", "cuda", "cpu")):
        conn.to(device)
        assert conn.w.device.type == device
        _runs_on(c, conn, reference, mask, rule, seed=i)
        conn.w = conn.w + 0.01
        reference.w = (reference.w + 0.01).masked_fill(mask, 0)
        assert not conn.w[mask.to(device)].any()
    _moved(conn.w, start)


@ON_EACH
@pytest.mark.parametrize("wrong", ["float", "int", "transposed", "row", "number"])
def test_wrong_masks_are_refused(wrong, on):
    """Another type, or a shape that would broadcast.

    Caught: no check of the type; no check of the shape.
    """
    c = ON_SHAPE[on]
    mask = _mask(c)
    c.connection(tf.Weight("w", torch.ones(c.param), mask=mask))
    mask = {
        "float": mask.float(),
        "int": mask.int(),
        "transposed": mask.transpose(0, 1),
        "row": mask[:1],
        "number": torch.tensor(True),
    }[wrong]
    with pytest.raises((ValueError, TypeError)):
        c.connection(tf.Weight("w", torch.ones(c.param), mask=mask))


def test_sparse_weights_with_a_mask_are_refused():
    """Caught: no check."""
    c = ON_SHAPE["dense"]
    c.connection(tf.Weight("w", torch.ones(c.param), sparse=True))
    with pytest.raises(ValueError):
        c.connection(tf.Weight("w", torch.ones(c.param), sparse=True, mask=_mask(c)))


@ON_EACH
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("others", [False, True])
def test_gradient_of_masked_weights(others, device, on):
    """That of weights without a mask times the mask, through several steps in one pass,
    in a pass for each step, and after steps without a gradient.

    Caught: the weights themselves used, which gives missing synapses a gradient; the
    combined weights of the steps without a gradient used again; one graph used for two
    passes, or kept once the weights get no gradient any more.
    """
    c, mask = ON_SHAPE[on], _mask(ON_SHAPE[on])
    w0 = _uniform(*c.param)
    weight, two = tf.Weight("w", w0.clone(), mask=mask), torch.full(c.param, 2.0)
    more = [tf.Intensity("i", two, range=[0, 2])] if others else []
    conn = c.connection(weight, *more).to(device)
    spikes = [_uniform(2, *c.source, seed=i) < 0.5 for i in range(4)]
    factor = 2 if others else 1

    def loss(output, w):
        return sum((output(s.to(w.device), w) ** 2).sum() for s in spikes)

    plain = w0.double().requires_grad_()
    loss(lambda s, w: c.output(s, factor * (w * ~mask)), plain).backward()
    assert not plain.grad[mask].any() and plain.grad[~mask].any()

    conn.compute(spikes[0].to(device))
    w = conn.w.requires_grad_()
    loss(lambda s, w: conn.compute(s), w).backward()
    _close(w.grad, plain.grad)
    assert not w.grad.cpu()[mask].any()
    whole, w.grad = w.grad, None
    for s in spikes:
        (conn.compute(s.to(device)) ** 2).sum().backward()
    _close(w.grad, whole)
    w.requires_grad_(False)
    assert not conn.compute(spikes[0].to(device)).requires_grad


@ON_EACH
def test_masked_weights_that_get_a_gradient_stay_0(on):
    """After steps of an optimizer, a write by hand, an assignment and a file. Another
    step does not disturb a backward pass that still needs the weights of before.

    Caught: a write of the mask that autograd refuses, or that it counts; no write at
    all, which leaves numbers of missing synapses in ``conn.w``.
    """
    c, mask = ON_SHAPE[on], _mask(ON_SHAPE[on])
    conn = c.connection(tf.Weight("w", _uniform(*c.param, low=0.5), mask=mask))
    w, s = conn.w.requires_grad_(), _uniform(2, *c.source) < 0.5
    state = {**conn.state_dict(), "feature.w": torch.ones(c.param)}

    size = (w**2).sum()
    loss = size + conn.compute(s).sum()
    conn.normalize()  # as at the end of a run: the mask is looked at again
    with torch.no_grad():
        conn.compute(s)
    loss.backward()

    start, optimizer = w.detach().clone(), torch.optim.Adam(
        [w], lr=0.1, weight_decay=0.1
    )
    for _ in range(3):
        optimizer.zero_grad()
        (conn.compute(s) ** 2).sum().backward()
        optimizer.step()
        assert not w[mask].any()
    _moved(w[~mask].detach(), start[~mask])

    def write():
        with torch.no_grad():
            w.fill_(1.0)

    def assign():
        conn.w = torch.ones(c.param)

    for change in (write, assign, lambda: conn.load_state_dict(state)):
        change()
        _close(conn.compute(s).detach(), c.output(s, 1.0 * ~mask))
        assert conn.w is w and torch.equal(w.detach(), 1.0 * ~mask)


def test_mask_on_a_mean_field():
    """One weight per target, and no learning rule.

    Caught: the mask not applied at the start, or not after an assignment.
    """
    mask = torch.tensor([False, True, False])
    weight = tf.Weight("w", torch.tensor([1.0, 2.0, 3.0]), mask=mask, decay=0.5)
    source, target = Input(4), LIFNodes(3)
    conn = MulticompartmentConnection(source, target, "cpu", [weight], topology=Mean())
    s = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    assert conn.compute(s).tolist() == [[0.5, 0.0, 1.5]]
    conn.w = torch.tensor([4.0, 5.0, 6.0])
    assert conn.compute(s).tolist() == [[2.0, 0.0, 3.0]]
    conn.update(learning=True)
    assert conn.w.tolist() == [2.0, 0.0, 3.0]


# --- ``MCC_LocalConnection``: one channel in 2D, on a full matrix ---------------------


class FullCase(Case):
    """``[source.n, target.n]`` weights, of which ``field`` says which exist."""

    def __init__(self, source, input_shape, size, n_filters, kernel, stride, target):
        self.args = dict(kernel_size=kernel, stride=stride, n_filters=n_filters)
        if input_shape is not None:
            self.args["input_shape"] = input_shape
        fields = local(1, size, n_filters, kernel, stride)
        full = dense(fields.n_source, fields.n_target)
        super().__init__(full, source, target or (fields.n_target,), Dense)
        self.field = torch.zeros(full.param_shape, dtype=torch.bool)
        self.field[fields.source, fields.target] = True
        self.kernel = math.prod(kernel)
        assert (self.field.sum(0) == self.kernel).all()

    def make(self, batch=1, **kw):
        conn = MCC_LocalConnection(*self.layers(batch), **self.args, **kw)
        assert isinstance(conn, MulticompartmentConnection)
        assert isinstance(conn.topology, Dense)
        assert tuple(conn.w.shape) == self.param
        conn.dt = 1.0
        return conn

    def weights(self, seed=0, low=0.2, high=1.0):
        """Random numbers in the receptive fields, 0 outside."""
        w = _uniform(*self.param, seed=seed, low=low, high=high)
        return w.masked_fill(~self.field, 0)


# source layer, input_shape, size, n_filters, kernel, stride, target layer
UNEVEN = ((5, 6), 2, (3, 2), (1, 2), None)
FULL = {
    "channel first": ((1, 5, 6), None, *UNEVEN),
    "two sizes": ((5, 6), None, *UNEVEN),
    "two leading ones": ((1, 1, 5, 6), None, *UNEVEN),
    "flat": ((30,), (5, 6), *UNEVEN),
    # Swapped axes, or filters and locations, change no size here.
    "flat square": ((9,), None, (3, 3), 4, (2, 2), (1, 1), (4, 2, 2)),
    "gaps": ((1, 8, 5), None, (8, 5), 2, (2, 1), (3, 2), (2, 3, 3)),
}
FULL_ALL = pytest.mark.parametrize("name", FULL)
FULL_SOME = pytest.mark.parametrize("name", ["channel first", "flat square"])
full_case = functools.cache(lambda name: FullCase(*FULL[name]))


@FULL_ALL
@BATCH
def test_full_output(name, batch):
    """Weights at their places in the full matrix, with and without a bias; weights that
    fit give no warning.

    Caught: the axes of the input exchanged; filters and locations exchanged; the bias
    ignored.
    """
    c = full_case(name)
    w, b = c.weights(), _uniform(c.param[1], seed=1)
    s = _uniform(batch, *c.source, seed=2) < 0.5
    for kw in ({}, {"b": b.clone()}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            conn = c.make(batch, w=w.clone(), **kw)
        assert torch.equal(conn.w, w)
        out, want = conn.compute(s), c.output(s, w, kw.get("b"))
        assert out.shape == want.shape
        _close(out, want)
        _moved(want)


FULL_OPTIONS = {
    "plain": {},
    "decay and mean": {"weight_decay": 0.02, "reduction": torch.mean},
    "0 outside the limits": {"wmin": 0.15},
    "signs": {"signs": True},
}


@FULL_SOME
@BATCH
@pytest.mark.parametrize("option", FULL_OPTIONS)
@pytest.mark.parametrize("rule", RULES)
def test_full_rule_matches_reference(rule, option, batch, name):
    """Only the receptive fields learn; the rest stays 0. The step comes from ``update``
    without ``learning``, as in the old classes.

    Caught: no mask; the axes of the input exchanged; ``weight_decay`` or ``Dales_rule``
    ignored.
    """
    c, given = full_case(name), dict(FULL_OPTIONS[option])
    signed = given.pop("signs", False)
    low = -1.0 if signed else given.get("wmin", 0.0)
    w = c.weights(low=-1.0 if signed else 0.2)
    start, positive = w, None
    if signed:
        positive = (torch.arange(c.param[0]) % 2 == 0)[:, None].expand(c.param)
        given["Dales_rule"] = positive.clone()
        start = _one_sided(w, positive)
    given = {"wmin": low, "wmax": 1.0, **given}
    conn = c.make(batch, w=w.clone(), nu=NU[rule], update_rule=RULES[rule], **given)
    assert torch.equal(conn.w, start)
    reference = RuleReference(
        c.synapses,
        start,
        rule,
        NU[rule],
        low,
        1.0,
        decay=given.get("weight_decay", 0.0),
        reduction="mean" if "reduction" in given else "sum",
        positive=positive,
        stored=c.field,
    )
    for s_pre, s_post, x_pre, x_post in c.activity(8, batch):
        conn.source.s, conn.target.s = s_pre, s_post
        conn.source.x, conn.target.x = x_pre, x_post
        conn.update(**_reward(rule))
        want = reference.step(s_pre, s_post, x_pre, x_post, reward=0.7)
        _close(conn.w, want)
        assert not conn.w[~c.field].any()
    _moved(conn.w, start)


@FULL_SOME
def test_full_weights_of_0_stay_0(name):
    """A weight that was given as 0 in a receptive field does not exist, also if the
    limits exclude 0. Nor does one that a limit brings to 0, as in ``LocalConnection``.

    Caught: only the outside masked; the zeros looked for only after the limits, or only
    before them.
    """
    c = full_case(name)
    for low, high in ((0.1, 1.0), (-1.0, 0.0)):
        w = c.weights()
        if high == 0:
            w = torch.where(c.field, w - 0.5, w)
        removed = c.field & (_uniform(*c.param, seed=3) < 0.3)
        w[removed] = 0
        lives = c.field & ~removed & (w.clamp(low, high) != 0)
        assert removed.any() and lives.any()
        conn = c.make(
            w=w.clone(), wmin=low, wmax=high, nu=(0.05, 0.0), update_rule=M.PostPre
        )
        start = w.clamp(low, high).masked_fill(~lives, 0)
        assert torch.equal(conn.w, start)
        reference = RuleReference(
            c.synapses, start, "PostPre", (0.05, 0.0), low, high, stored=lives
        )
        for activity in c.activity(5):
            _learn(conn, activity)
            _close(conn.w, reference.step(*activity))
            assert not conn.w[~lives].any()
        _moved(conn.w, start)


@FULL_SOME
def test_full_weights_outside_the_fields_give_a_warning(name):
    """They are set to 0, not in the caller's tensor.

    Caught: no warning; the weights kept; the caller's tensor changed.
    """
    c = full_case(name)
    w = _uniform(*c.param, low=0.2)
    given = w.clone()
    with pytest.warns(Warning):
        conn = c.make(w=given)
    assert torch.equal(conn.w, w.masked_fill(~c.field, 0))
    assert torch.equal(given, w)


@FULL_ALL
def test_full_norm(name):
    """Each target's absolute weights sum to ``norm`` times the size of the kernel, also
    where weights are missing.

    Caught: the norm without the size of the kernel; the sum with the signs.
    """
    c = full_case(name)
    w = c.weights(low=-1.0)
    first = c.field[:, 0].nonzero()[0]
    w[first, 0] = 0
    conn = c.make(w=w.clone(), norm=0.3)
    assert torch.equal(conn.w, w)
    conn.normalize()
    want = w * 0.3 * c.kernel / w.abs().sum(0, keepdim=True)
    _close(conn.w, want)
    _moved(conn.w, w)


@FULL_SOME
@pytest.mark.parametrize(
    "limits", [{}, {"wmin": 0.3}, {"wmax": 0.6}, {"wmin": 2.0, "wmax": 2.5}]
)
def test_full_default_weights(limits, name):
    """Inside their limits in the receptive fields, and 0 outside, where the limits do
    not count.

    Caught: weights outside the fields; the limits ignored.
    """
    c = full_case(name)
    torch.manual_seed(0)
    conn = c.make(**limits)
    low, high = limits.get("wmin", 0.0), limits.get("wmax", 1.0)
    inside = conn.w[c.field]
    assert (inside >= low).all() and (inside <= high).all()
    assert not conn.w[~c.field].any() and conn.w.dtype == torch.float32
    if low < 1:
        assert inside.std() > 0.1
    s = _uniform(1, *c.source) < 0.5
    _close(conn.compute(s), c.output(s, conn.w))
    assert c.make(w_dtype=torch.float64).w.dtype == torch.float64


def test_full_with_ints_and_positions():
    """In the order of the old class: kernel, stride, filters, rates.

    Caught: kernel and stride exchanged.
    """
    c = FullCase((1, 7, 7), None, (7, 7), 3, (2, 2), (3, 3), None)
    w, nu = c.weights(), NU["PostPre"]
    conn = MCC_LocalConnection(
        *c.layers(), 2, 3, 3, nu, w=w.clone(), update_rule=M.PostPre
    )
    conn.dt = 1.0
    reference = RuleReference(c.synapses, w, "PostPre", nu, stored=c.field)
    for activity in c.activity(4):
        _close(conn.compute(activity[0]), c.output(activity[0], reference.w))
        _learn(conn, activity)
        _close(conn.w, reference.step(*activity))
    _moved(conn.w, w)


# The target layers have the size that comes out without the check.
@pytest.mark.parametrize(
    "source, n_target, wrong",
    [
        ((1, 5, 6), 17, {}),
        ((2, 5, 6), 18, {}),
        ((2, 5, 6), 18, {"input_shape": (5, 6)}),
        ((30,), 12, {}),  # as if it were 5 by 5
        ((30,), 12, {"input_shape": (5, 5)}),
        ((30,), 24, {"input_shape": (6, 6)}),
        ((1, 5, 6), 18, {"kernel_size": (6, 2)}),
        ((1, 5, 6), 18, {"kernel_size": (3, 2, 1)}),
        ((1, 5, 6), 18, {"stride": 0}),
        ((1, 5, 6), 18, {"n_filters": 0}),
    ],
)
def test_full_wrong_sizes_are_refused(source, n_target, wrong):
    """Caught: no check that the input fits its layer, also a flat one as a square."""
    right = {"kernel_size": (3, 2), "stride": (1, 2), "n_filters": 2}
    MCC_LocalConnection(Input(shape=(1, 5, 6)), LIFNodes(18), **right)
    with pytest.raises(ValueError):
        MCC_LocalConnection(
            Input(shape=source), LIFNodes(n_target), **{**right, **wrong}
        )


@FULL_SOME
def test_full_is_saved_and_loaded(name):
    """With the weights that were given as 0, which another connection may have elsewhere.

    Caught: no mask in the file; the file's mask not taken over.
    """
    c = full_case(name)
    kw = dict(nu=NU["PostPre"], update_rule=M.PostPre, wmin=0.1, wmax=1.0)
    conns, lives = [], []
    for seed in (3, 4):
        w = c.weights(seed)
        w[_uniform(*c.param, seed=seed) < 0.3] = 0
        conns.append(c.make(w=w, **kw))
        lives.append(w != 0)
    saved, conn = conns
    conn.load_state_dict(_file(saved))
    assert torch.equal(conn.w, saved.w)
    start = conn.w.clone()
    reference = RuleReference(
        c.synapses, start, "PostPre", NU["PostPre"], 0.1, 1.0, stored=lives[0]
    )
    for activity in c.activity(5):
        _learn(conn, activity)
        _close(conn.w, reference.step(*activity))
    only_first = lives[0] & ~lives[1]
    _moved(conn.w[only_first], start[only_first])


@FULL_ALL
def test_full_in_a_network(name):
    """``Network.run`` with the layers' own spikes and traces; the learning and the output
    of every step follow the reference.

    Caught: no mask; the axes of the input exchanged.
    """
    c, steps = full_case(name), 15
    w0 = c.weights(low=2.0, high=16.0)
    conn = c.make(
        w=w0.clone(), nu=(0.05, 0.1), update_rule=M.PostPre, wmin=1.0, wmax=20.0
    )
    net = _network(c, conn, steps=steps)
    spikes = _uniform(steps, 1, *c.source, seed=1) < 0.4
    net.run({"in": spikes}, time=steps)
    reference = RuleReference(
        c.synapses, w0, "PostPre", (0.05, 0.1), 1.0, 20.0, stored=c.field
    )
    _follow(c, net, reference)
    _close(conn.w, reference.w)
    assert not conn.w[~c.field].any()
    _moved(conn.w, w0)


@FULL_SOME
@pytest.mark.parametrize("learning", [False, True])
def test_full_gradient_through_a_run(learning, name):
    """Back through the time steps of two runs, as with a dense weight and a ``Mask``.

    Caught: the mask written into the weights; missing synapses with a gradient.
    """
    c, steps = full_case(name), 6
    w0 = c.weights(low=1.0, high=4.0)
    grads = []
    for conn in (
        c.make(w=w0.clone()),
        c.connection(tf.Weight("w", w0.clone()), tf.Mask("m", c.field)),
    ):
        net = _network(c, conn, steps=steps)
        net.learning = learning
        w, out = conn.w.requires_grad_(), 0
        for seed in (1, 2):
            spikes = _uniform(steps, 1, *c.source, seed=seed) < 0.4
            net.run({"in": spikes}, time=steps)
            out = out + (net.layers["out"].v.clone() ** 2).sum()
        out.backward()
        grads.append(w.grad)
    assert torch.equal(*grads)
    assert not grads[0][~c.field].any() and grads[0][c.field].any()


@pytest.mark.parametrize("sizes", [(6,), (6, 5), (6, 5, 4)], ids=["1d", "2d", "3d"])
def test_empty_move_and_load_after_a_run(sizes):
    """``to_empty`` leaves every tensor with what the memory held; a ``state_dict`` then
    fills them. The places that the kernels read are in no file, so they must survive.

    Caught: the kept index of 3D moved with the tensors of the shape.
    """
    build = MCC_LOCAL[len(sizes)]
    places = torch.Size(n - 1 for n in sizes).numel()
    net = Network()
    source = net.add_layer(Input(shape=(2, *sizes)), name="in")
    target = net.add_layer(LIFNodes(n=3 * places), name="out")
    conn = net.add_connection(
        build(source, target, kernel_size=2, stride=1, n_filters=3)
    )
    x = (torch.rand(1, 2, *sizes) < 0.5).float()
    want, state = conn.compute(x).clone(), copy.deepcopy(net.state_dict())
    # What ``to_empty`` does, with a memory that holds a wrong number for certain.
    net._apply(lambda t: torch.full_like(t, 1))
    net.load_state_dict(state)
    assert torch.equal(conn.compute(x), want)
