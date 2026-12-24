"""The convolution shape of a ``MulticompartmentConnection``, in 1, 2 and 3 dimensions.

Everything is compared with ``shape_reference.py``, a loop over all synapses in double
precision, or with numbers worked out by hand. What is compared may differ by ``ATOL``
plus a part of ``RTOL`` of its size, and has to have moved by at least 100 times ``ATOL``.
Each docstring names a deliberate error that its test was seen to catch.
"""

import functools
import math
import random

import pytest
import torch
import torch.nn.functional as F
from shape_reference import RuleReference, conv

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes
from bindsnet.network.shapes import Conv
from bindsnet.network.topology import (
    MCC_Conv1dConnection,
    MCC_Conv2dConnection,
    MCC_Conv3dConnection,
    MulticompartmentConnection,
)

# Sums of up to about 100 products near 1, in float32.
ATOL, RTOL = 1e-5, 1e-6
F_CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
MCC_CONV = {1: MCC_Conv1dConnection, 2: MCC_Conv2dConnection, 3: MCC_Conv3dConnection}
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
    "PostPre": (0.002, 0.005),
    "Hebbian": (0.0005, 0.001),
    "DiehlAndCook": (0.3, 0.005),
    "MSTDP": (0.01, 0.3),
    "MSTDPET": (0.1, 0.3),
}
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]


@pytest.fixture(autouse=True)
def _convolutions_in_full_precision(monkeypatch):
    """PyTorch computes convolutions with rounded inputs (TF32) by default on newer GPUs.
    There ``test_apply`` in 3D was off by up to 8.5e-4, on an A100 and an L40S, which has
    nothing to do with the code that is tested here. See "Convolutions on newer GPUs" in
    the first part of the guide.
    """
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)


class Case:
    """One convolution: its synapses, and layers and activity of the right size."""

    def __init__(
        self, in_channels, size, out_channels, kernel, stride, padding, dilation
    ):
        self.args = dict(
            kernel_size=kernel, stride=stride, padding=padding, dilation=dilation
        )
        self.synapses = conv(
            in_channels, size, out_channels, kernel, stride, padding, dilation
        )
        self.dims = len(size)
        self.param = (out_channels, in_channels, *kernel)
        self.source = (in_channels, *size)
        empty = torch.zeros(1, *self.source), torch.zeros(self.param)
        out = F_CONV[self.dims](*empty, None, stride, padding, dilation)
        self.target = tuple(out.shape[1:])
        self.positions = math.prod(self.target[1:])

    def layers(self, batch=1):
        source = Input(shape=self.source, traces=True)
        target = LIFNodes(shape=self.target, traces=True)
        source.set_batch_size(batch)
        target.set_batch_size(batch)
        return source, target

    def shape(self):
        """The shape object by itself."""
        shape = Conv(**self.args)
        shape.bind(*self.layers())
        return shape

    def connection(self, *pipeline, batch=1, dt=1.0):
        conn = MulticompartmentConnection(
            *self.layers(batch),
            device="cpu",
            pipeline=list(pipeline),
            topology=Conv(**self.args),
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
        if bias is not None:  # one number per output channel
            bias = bias.repeat_interleave(self.positions)
        return self.synapses.output(s, w, bias).view(-1, *self.target)


# in_channels, size, out_channels, kernel, stride, padding, dilation
SIZES = {
    "1d": (2, (7,), 3, (3,), (2,), (1,), (2,)),
    "2d": (3, (5, 6), 2, (3, 2), (1, 2), (2, 1), (2, 3)),
    # A swap of channels or of kernel axes changes no size here, only the numbers.
    "2d square": (2, (4, 4), 2, (2, 2), (2, 2), (1, 1), (1, 1)),
    "3d": (2, (4, 3, 5), 3, (2, 1, 3), (1, 2, 1), (1, 0, 1), (2, 1, 1)),
}
ALL = pytest.mark.parametrize("name", SIZES)
EACH_DIM = pytest.mark.parametrize("name", ["1d", "2d", "3d"])
BATCH = pytest.mark.parametrize("batch", [1, 3])
case = functools.cache(lambda name: Case(*SIZES[name]))


def _random_case(dims, seed):
    """Every argument drawn separately for every dimension."""
    rng = random.Random(100 * dims + seed)

    def draw(low, high):
        return tuple(rng.randint(low, high) for _ in range(dims))

    kernel, stride, padding, dilation = draw(1, 3), draw(1, 3), draw(0, 2), draw(1, 3)
    size = tuple(
        d * (k - 1) + 1 + more
        for k, d, more in zip(kernel, dilation, draw(2, 3), strict=True)
    )
    channels = rng.randint(1, 3), rng.randint(1, 3)
    return Case(channels[0], size, channels[1], kernel, stride, padding, dilation)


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


def _signs(w):
    """The sign of each input channel, written at every weight that leaves it."""
    others = [d for d in range(w.dim()) if d != 1]
    return (w.sum(others, keepdim=True) >= 0).expand_as(w)


def _one_sided(w, positive):
    return torch.where(positive, w.clamp(min=0), w.clamp(max=0))


def _two_signs(param, seed=0):
    """Weights in [-1, 1]; the channel sums are above 0 for input channel 0 only."""
    w = _uniform(*param, seed=seed, low=-0.7, high=0.7)
    w[:, 0] += 0.3
    w[:, 1:] -= 0.3
    assert _signs(w)[:, 0].all() and not _signs(w)[:, 1:].any()
    return w


# --- The shape by itself --------------------------------------------------------------


@ALL
def test_sizes_after_bind(name):
    """One int for all dimensions means the same as one int per dimension.

    Caught: ``conv_size`` with stride and dilation exchanged.
    """
    c = case(name)
    shape = c.shape()
    for key, value in c.args.items():
        assert getattr(shape, key) == value, key
    assert tuple(shape.param_shape) == c.param
    assert tuple(shape.bias_shape) == c.param[:1]
    assert (shape.out_channels, shape.in_channels) == c.param[:2]
    assert shape.conv_size == c.target[1:]

    dims = c.dims
    size = (9,) * dims
    same = Case(1, size, 1, (3,) * dims, (2,) * dims, (1,) * dims, (2,) * dims)
    shape = Conv(3, stride=2, padding=1, dilation=2)
    shape.bind(*same.layers())
    for key, value in same.args.items():
        assert getattr(shape, key) == value, key
    shape = Conv(3)
    shape.bind(Input(shape=(1, *size)), LIFNodes(shape=(1, *(7,) * dims)))
    assert shape.stride == shape.dilation == (1,) * dims
    assert shape.padding == (0,) * dims


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_size_check_counts_the_dilation(dims):
    """In every dimension by itself. The target that would fit without dilation, one that
    is a little too large and one without channels are refused.

    Caught: the dilation left out of the size check.
    """
    for d in range(dims):
        dilation = tuple(3 if i == d else 1 for i in range(dims))
        ones, zeros = (1,) * dims, (0,) * dims
        right = Case(1, (6,) * dims, 2, (2,) * dims, ones, zeros, dilation)
        assert right.target == (2, *(3 if i == d else 5 for i in range(dims)))
        right.shape()
        larger = tuple(n + (i == d) for i, n in enumerate(right.target[1:]))
        for wrong in ((2, *(5,) * dims), (2, *larger), (math.prod(right.target),)):
            with pytest.raises(ValueError):
                Conv(2, dilation=dilation).bind(
                    Input(shape=right.source), LIFNodes(shape=wrong)
                )


@pytest.mark.parametrize(
    "wrong",
    [
        {"kernel_size": (2, 2, 2)},
        {"kernel_size": 0},
        {"stride": (1,)},
        {"stride": 0},
        {"padding": -1},
        {"dilation": (1, 0)},
    ],
)
def test_wrong_sizes_are_refused(wrong):
    """One number, or one per dimension, and none too small.

    Caught: no check.
    """
    layers = Input(shape=(1, 5, 5)), LIFNodes(shape=(1, 4, 4))
    Conv(2).bind(*layers)
    with pytest.raises(ValueError):
        Conv(**{"kernel_size": 2, **wrong}).bind(*layers)


@ALL
@BATCH
@pytest.mark.parametrize("device", DEVICES)
def test_apply(name, batch, device):
    """One kernel set for all samples or one for each, with and without a bias.

    Caught: the outputs of a target layer in another order; the channels of the kernel
    exchanged; the kernel of the first sample used for all.
    """
    c, shape = case(name), case(name).shape()
    s = _uniform(batch, *c.source, seed=1, low=-1.0)
    bias = _uniform(c.param[0], seed=2)
    for w in (_uniform(*c.param, seed=3), _uniform(batch, *c.param, seed=4)):
        for b in (None, bias):
            out = shape.apply(
                s.to(device), w.to(device), None if b is None else b.to(device)
            )
            want = c.output(s, w, b)
            _close(out, want)
            _moved(want)


@EACH_DIM
@pytest.mark.parametrize("sets, batch", [(4, 2), (2, 4), (2, 1), (3, 2)])
def test_kernels_for_another_number_of_samples_are_refused(sets, batch, name):
    """Four sets for two samples would pass through torch as twice the output channels.

    Caught: no check.
    """
    c = case(name)
    with pytest.raises(ValueError):
        c.shape().apply(torch.ones(batch, *c.source), torch.ones(sets, *c.param))


@ALL
@BATCH
@pytest.mark.parametrize("device", DEVICES)
def test_corr(name, batch, device):
    """For each sample and weight, the sum over all positions; also the gradient of
    ``apply``; and ``corr_sum`` is ``corr`` reduced over the batch.

    Caught: the mean over the positions; the mean over the batch given to every sample.
    """
    c, shape = case(name), case(name).shape()
    pre = _uniform(batch, *c.source, seed=1, low=-1.0).to(device)
    post = _uniform(batch, *c.target, seed=2, low=-1.0).to(device)
    want = c.synapses.corr(pre, post)
    got = shape.corr(pre, post)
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

    Caught: the kernel read backwards; synapses that would read the padding counted.
    """
    c = _random_case(dims, seed)
    shape = c.shape()
    s, post = _uniform(2, *c.source, seed=1), _uniform(2, *c.target, seed=2)
    w = _uniform(*c.param, seed=3)
    each = _uniform(2, *c.param, seed=4)
    _close(shape.apply(s, w), c.output(s, w))
    _close(shape.corr(s, post), c.synapses.corr(s, post))
    _close(shape.offset(w), c.synapses.matrix(w).sum(0).view(1, *c.target))
    _close(shape.offset(each), c.synapses.matrix(each).sum(1).view(2, *c.target))
    _moved(c.output(s, w))
    _moved(c.synapses.corr(s, post))


def _four(c, batch, device="cpu"):
    """Two pairs of traces and spikes, ``(p_plus, s_post, s_pre, p_minus)``."""
    p_plus, p_minus = (
        _uniform(batch, *side, seed=i, low=-1.0).to(device)
        for i, side in enumerate((c.source, c.target))
    )
    s_pre, s_post = (
        (_uniform(batch, *side, seed=i + 5) < 0.4).float().to(device)
        for i, side in enumerate((c.source, c.target))
    )
    return p_plus, s_post, s_pre, p_minus


@ALL
@BATCH
@pytest.mark.parametrize("device", DEVICES)
def test_eligibility(name, batch, device):
    """Each sample by itself, or, when that is not needed, anything with the same sum
    over the batch.

    Caught: the second pair left out; the mean over the batch given to every sample.
    """
    c, shape = case(name), case(name).shape()
    past = _four(c, batch, device)
    p_plus, s_post, s_pre, p_minus = past
    want = c.synapses.corr(p_plus, s_post) + c.synapses.corr(s_pre, p_minus)
    _close(shape.eligibility(*past, per_sample=True), want)
    shared = shape.eligibility(*past, per_sample=False)
    assert tuple(shared.shape[1:]) == c.param
    _close(shared.sum(0), want.sum(0))
    _moved(want)


def _rewards(c, batch):
    """Every form of a reward."""
    ones = (1,) * len(c.param)
    return {
        "number": 0.7,
        "0-dimensional": torch.tensor(0.7),
        "sample": _uniform(batch, *ones, seed=4, low=-1.0, high=2.0),
        "weight": _uniform(*c.param, seed=5, low=-1.0, high=2.0),
        "sample and weight": _uniform(batch, *c.param, seed=6, low=-1.0, high=2.0),
        # With all dimensions: ``[n, 1, 1, ...]`` with fewer is one per sample.
        "output channel": _uniform(
            1, c.param[0], *ones[1:], seed=7, low=-1.0, high=2.0
        ),
        "input channel": _uniform(1, 1, c.param[1], *ones[2:], seed=8, low=-1, high=2),
    }


FORMS = list(_rewards(case("1d"), 1))


@ALL
@BATCH
@pytest.mark.parametrize("form", FORMS)
def test_add_rewarded(name, batch, form):
    """``w += rate * reward * eligibility``, summed or averaged over the batch.

    Caught: a reward per sample averaged first; the batch averaged where it is summed.
    """
    c, shape = case(name), case(name).shape()
    past, reward = _four(c, batch), _rewards(c, batch)[form]
    p_plus, s_post, s_pre, p_minus = past
    e = c.synapses.corr(p_plus, s_post) + c.synapses.corr(s_pre, p_minus)
    w0, rate = _uniform(*c.param, seed=9), torch.tensor(0.05)
    for reduction in (torch.sum, torch.mean):
        w = w0.clone()
        shape.add_rewarded_(w, past, rate, reward, reduction)
        _close(w, w0 + reduction(0.05 * reward * e, 0))
        _moved(w, w0)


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


# --- Learning -------------------------------------------------------------------------


def test_small_case_by_hand():
    """Size 4, kernel (a, b), stride 2, padding 1, dilation 2: target 0 reads the padding
    through a and input 1 through b, target 1 reads input 1 through a and input 3
    through b. So a has one synapse, 1-1, and b has two, 1-0 and 3-1.

    PostPre, nu = (0.1, 0.2). Inputs 1 and 3 spike, with traces 0.5 and 0.25, and target
    1 spikes; the traces of the targets are 1 and 2.
    a: 0.2 * 0.5 - 0.1 * 2 = -0.1; b: 0.2 * 0.25 - 0.1 * (1 + 2) = -0.25.

    MSTDP without lag, e = exp(-1/20), rate times reward 0.1 * 2 = 0.2.
    spikes of inputs, targets   zeta 1-1 (a)   zeta 1-0 (b)   zeta 3-1 (b)
    1 and 3, 1                  1 - 1          0              1 - 1
    3, 0                        0              e              -e
    none, 1                     e^2            0              e^2 + e

    Caught: padding that repeats the border; the mean over the positions.
    """
    c = Case(1, (4,), 1, (2,), (2,), (1,), (2,))
    start = torch.tensor([[[0.5, 0.5]]])

    def learn(rule, nu, steps, **kw):
        f = tf.Weight("w", start.clone(), learning_rule=rule, nu=nu, **kw)
        conn = c.connection(f)
        for step in steps:
            _learn(conn, [torch.tensor([[v]]) for v in step], reward=2.0)
        return conn

    step = [False, True, False, True], [False, True], [9, 0.5, 9, 0.25], [1.0, 2.0]
    conn = learn(M.PostPre, (0.1, 0.2), [step])
    _close(conn.w, torch.tensor([[[0.4, 0.25]]]))
    # Input 1 through b to target 0; input 1 through a and input 3 through b to target 1.
    s = torch.tensor([[[8.0, 1.0, 8.0, 10.0]]])
    _close(conn.compute(s), torch.tensor([[[0.25, 0.4 + 2.5]]]))

    unused = [0.0] * 4, [0.0] * 2  # the rule has its own traces
    steps = [
        ([False, True, False, True], [False, True], *unused),
        ([False, False, False, True], [True, False], *unused),
        ([False, False, False, False], [False, True], *unused),
    ]
    e = math.exp(-1 / 20)
    conn = learn(M.MSTDP, (0.1, 0.1), steps, zero_lag=True)
    want = [[[0.5 + 0.2 * e**2, 0.5 + 0.2 * (e**2 + e)]]]
    _close(conn.w, torch.tensor(want))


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
# On a convolution, ``MSTDPET`` keeps one trace for the batch if the samples share a
# reward, and one for each if they do not. That cannot change between two resets.
FORM_IN_A_RUN = {"MSTDPET": ("shared", "per sample")}
RULE_CASES = [
    (r, o, f)
    for r in RULES
    for o in OPTIONS
    if r in OWN.get(o, RULES)
    for f in FORM_IN_A_RUN.get(r, ("in turn",))
]


@ALL
@BATCH
@pytest.mark.parametrize("rule, option, form", RULE_CASES)
def test_rule_matches_reference(rule, option, form, batch, name):
    """Every rule and option, compared after each of 12 steps. The reward is a number, one
    per sample and a tensor without dimensions, in turn, or what ``form`` leaves of them.

    Caught: the kernel axes or the channels exchanged; the batch averaged; the mean over
    the positions; the sign taken per output channel.
    """
    c, given = case(name), dict(OPTIONS[option])
    signed, limited = given.pop("signs", False), given.pop("limits", False)
    w0 = _two_signs(c.param) if signed else _uniform(*c.param)
    limits = [w0 - 0.02, w0 + 0.02] if limited else [-1.0 if signed else 0.0, 1.0]
    positive = _signs(w0) if signed else None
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
    per_sample = torch.linspace(-1.0, 2.0, batch).view(-1, *[1] * len(c.param))
    rewards = {
        "in turn": (0.7, per_sample, torch.tensor(0.7)),
        "shared": (0.7, -0.3, torch.tensor(0.7)),
        "per sample": (per_sample, 0.5 - per_sample, per_sample),
    }[form]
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


@EACH_DIM
@pytest.mark.parametrize("shared_first", [True, False])
def test_mstdpet_keeps_the_form_of_its_reward(shared_first, name):
    """A change between a shared reward and one per sample is refused in the middle of a
    run, and the refused step changes no weight.

    Caught: ``keeps_samples = True``, a trace per sample whatever the reward.
    """
    c = case(name)
    forms = [0.7, _rewards(c, 3)["sample"]]
    first, second = forms if shared_first else forms[::-1]
    weight = tf.Weight("w", _uniform(*c.param), learning_rule=M.MSTDPET, nu=(0.1, 0.1))
    conn = c.connection(weight, batch=3)
    *activity, last = c.activity(3, 3)
    for step in activity:
        _learn(conn, step, reward=first)
    before = conn.w.clone()
    with pytest.raises(ValueError, match="reset first"):
        _learn(conn, last, reward=second)
    assert torch.equal(conn.w, before)
    conn.reset_state_variables()
    reference = RuleReference(c.synapses, before, "MSTDPET", (0.1, 0.1))
    for step in c.activity(4, 3, seed=1):
        _learn(conn, step, reward=second)
        full = torch.as_tensor(second).expand(3, *c.param)
        _close(conn.w, reference.step(*step, reward=full))
    _moved(conn.w, before)


@EACH_DIM
@pytest.mark.parametrize("batch, rewards", [(1, 3), (3, 2), (2, 4)])
@pytest.mark.parametrize("reduction", [None, torch.mean])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("rule", REWARD_RULES)
def test_rewards_for_another_number_of_samples_are_refused(
    rule, full, reduction, batch, rewards, name
):
    """Caught: no check, which adds up three rewards for one sample; a check only of
    rewards with one number per sample.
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


@EACH_DIM
@pytest.mark.parametrize("rule", RULES)
def test_input_channels_keep_their_sign(rule, name):
    """Large steps in both directions: no weight crosses 0, and one that starts at 0 can
    grow on the side of its channel.

    Caught: the sign taken per output channel.
    """
    c = case(name)
    w0 = _two_signs(c.param)
    excitatory = _signs(w0)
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


@pytest.mark.parametrize("rule", ["PostPre", "MSTDPET"])
@EACH_DIM
def test_in_a_network(name, rule):
    """``Network.run`` with the layers' own spikes and traces, read back by monitors; and
    the target layer spikes as it does with the reference's output as its input.

    Caught: the outputs of a target layer in another order; the mean over the positions.
    """
    c, w0, steps = case(name), _uniform(*case(name).param, high=6.0), 15
    source, target = c.layers()
    net = Network(dt=1.0)
    net.add_layer(source, "in")
    net.add_layer(target, "out")
    weight = tf.Weight(
        "w", w0.clone(), range=[0.0, 9.0], learning_rule=RULES[rule], nu=(0.05, 0.1)
    )
    conn = MulticompartmentConnection(
        source, target, device="cpu", pipeline=[weight], topology=Conv(**c.args)
    )
    net.add_connection(conn, "in", "out")
    for layer in ("in", "out"):
        net.add_monitor(Monitor(net.layers[layer], ["s", "x"], time=steps), layer)
    spikes = _uniform(steps, 1, *c.source, seed=1) < 0.4
    net.run({"in": spikes}, time=steps, reward=0.5)

    alone = c.layers()[1]
    alone.compute_decays(1.0)
    reference = RuleReference(c.synapses, w0, rule, (0.05, 0.1), 0.0, 9.0)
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
    _close(conn.w, reference.w)
    _moved(conn.w, w0)


@EACH_DIM
@pytest.mark.parametrize("own_weights", [False, True])
@pytest.mark.parametrize("by_function", [False, True])
def test_window_of_past_spikes(by_function, own_weights, name):
    """A CSRM target gets a window of the last steps, with weights that change: those of
    each step, or, from a connection made by a function, the current ones.

    Caught: a function that forgets the habits of the old classes; the kernel of the first
    sample used for all.
    """
    c, batch, steps = case(name), 3, 4
    source, target = Input(shape=c.source), CSRMNodes(shape=c.target)
    for layer in (source, target):
        layer.compute_decays(1.0)
        layer.set_batch_size(batch)
    w, each = _uniform(*c.param), torch.ones(batch, *c.param)
    if by_function:
        conn = MCC_CONV[c.dims](source, target, **c.args, w=w.clone())
    else:
        conn = MulticompartmentConnection(
            source,
            target,
            device="cpu",
            pipeline=[tf.Weight("w", w.clone())],
            topology=Conv(**c.args),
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
    """``Network.run(masks=...)``: masked weights are 0 after every step.

    Caught: the mask ignored.
    """
    c, w0 = case(name), _uniform(*case(name).param, low=1.0, high=3.0)
    net = Network(dt=1.0)
    source, target = c.layers()
    net.add_layer(source, "in")
    net.add_layer(target, "out")
    weight = tf.Weight("w", w0.clone(), learning_rule=M.Hebbian, nu=(0.01, 0.01))
    conn = MulticompartmentConnection(
        source, target, device="cpu", pipeline=[weight], topology=Conv(**c.args)
    )
    net.add_connection(conn, "in", "out")
    mask = _uniform(*c.param) < 0.5
    spikes = _uniform(10, 1, *c.source, seed=1) < 0.5
    net.run({"in": spikes}, time=10, masks={("in", "out"): mask})
    assert mask.any() and not conn.w[mask].any()
    _moved(conn.w[~mask], w0[~mask])


# --- Features -------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_any_pipeline_matches_its_recurrence(seed):
    """Up to four features in any order, with one value for the batch or one per sample;
    often a bias per output channel at the end and a ``MeanField`` at any place. The
    second step may use what the first one kept.

    Caught: synapses that would read the padding counted for an offset; the kernel of the
    first sample used for all; the channels exchanged.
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
    bias = _uniform(c.param[0], seed=seed) if rng.random() < 0.5 else None
    if bias is not None:
        pipeline.append(tf.Bias("per channel", bias.clone()))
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
    """Every spike becomes the mean of its sample; the padding stays empty, so targets at
    the border get less.

    Caught: synapses that would read the padding counted.
    """
    c, w = case(name), _uniform(*case(name).param)
    conn = c.connection(tf.MeanField(), tf.Weight("w", w.clone()), batch=3)
    s = torch.zeros(3, *c.source)
    s[0, 0], s[1, :, 0] = 1, 1  # one channel; one row; the third sample is silent
    mean = s.flatten(1).mean(1).view(-1, *[1] * len(c.target))
    full = c.output(torch.ones(1, *c.source), w)
    want = mean * full
    _close(conn.compute(s), want)
    assert full.max() - full.min() > 0.1  # the border


@EACH_DIM
def test_probability_draws_once_per_kernel_entry(name):
    """With one input channel, spikes everywhere and no padding, all positions of an
    output channel give the same number, a sum of some of the powers of 2 that are the
    weights; the next step draws again.

    Caught: a draw for every position.
    """
    _, size, out_channels, kernel, stride, _, dilation = SIZES[name]
    c = Case(1, size, out_channels, kernel, stride, (0,) * len(size), dilation)
    entries = math.prod(c.param)
    powers = 2.0 ** torch.arange(entries).view(c.param)
    conn = c.connection(
        tf.Probability("p", torch.full(c.param, 0.5)), tf.Weight("w", powers)
    )
    torch.manual_seed(0)
    drawn = []
    for _ in range(200):
        out = conn.compute(torch.ones(1, *c.source)).view(out_channels, -1)
        assert torch.equal(out, out[:, :1].expand_as(out))
        total = int(out[:, 0].sum())  # its bits are the entries that were drawn
        drawn.append([total >> i & 1 for i in range(entries)])
    share = torch.tensor(drawn).double().mean(0)
    # 0.5 with a standard deviation of 0.035
    assert ((share - 0.5).abs() < 0.18).all(), share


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

    Caught: a shape that is a kind of ``Dense``, for ``Mask`` and ``Degradation``.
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
    """A bias per output channel is added at the end; one per weight may be multiplied.

    Caught: a shape without ``bias_shape``.
    """
    per_weight, per_channel = torch.ones(PARAM), torch.ones(PARAM[0])
    case("2d").connection(tf.Bias("b", per_weight), *REFUSED[kind]())
    case("2d").connection(*REFUSED[kind](), tf.Bias("b", per_channel))
    pipeline = [tf.Bias("b", per_channel), *REFUSED[kind]()]
    with pytest.raises(ValueError):
        case("2d").connection(*pipeline)


@ALL
def test_normalize(name):
    """The absolute weights of every (output channel, input channel) kernel sum to
    ``norm``; an empty kernel stays empty.

    Caught: one sum per output channel.
    """
    c = case(name)
    w0 = _uniform(*c.param, low=-1.0)
    w0[0, 1] = 0
    conn = c.connection(tf.Weight("w", w0.clone(), norm=2.5))
    conn.normalize()
    kernels = tuple(range(2, len(c.param)))
    size = w0.abs().sum(kernels, keepdim=True)
    _close(conn.w, w0 * 2.5 / torch.where(size == 0, 1.0, size))
    _moved(conn.w, w0)
    sums = conn.w.abs().sum(kernels)
    assert sums[0, 1] == 0 and (sums > 0).sum() == sums.numel() - 1


# --- The functions with the arguments of the old classes ------------------------------


def _by_function(c, batch=1, **kw):
    conn = MCC_CONV[c.dims](*c.layers(batch), **c.args, **kw)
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

    Caught: ``weight_decay`` ignored; one sum per output channel for ``norm``;
    ``Dales_rule`` ignored.
    """
    c = case(name)
    w = _uniform(*c.param, low=-1.0)
    excitatory = torch.zeros(c.param, dtype=torch.bool)
    excitatory[:, 0] = True
    # One large weight of the right sign in every kernel, so that none shrinks to nothing.
    w.flatten(2)[:, :, 0] = torch.where(excitatory.flatten(2)[:, :, 0], 0.9, -0.9)
    b = _uniform(c.param[0], seed=1)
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
        norm=2.0,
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
    kernels = tuple(range(2, len(c.param)))
    for activity in c.activity(8, batch):
        _close(conn.compute(activity[0]), c.output(activity[0], reference.w, b))
        _learn(conn, activity, **({"reward": 0.6} if rule in REWARD_RULES else {}))
        after = reference.step(*activity, reward=0.6)
        _close(conn.w, after)
        size = after.abs().sum(kernels, keepdim=True)
        assert size.min() > 0.1
        reference.w = after * 2.0 / size
        conn.normalize()
        _close(conn.w, reference.w)
    _moved(conn.w, start)


@EACH_DIM
@pytest.mark.parametrize(
    "limits", [{}, {"wmin": 0.3}, {"wmax": 0.6}, {"wmin": 2.0, "wmax": 2.5}, "weight"]
)
def test_default_weights_are_inside_their_limits(limits, name):
    """Between two finite limits they are spread, not all at one limit.

    Caught: weights between 0 and 1 whatever the limits are.
    """
    c = case(name)
    if limits == "weight":
        low = _uniform(*c.param, low=-3.0, high=-2.0)
        limits = {"wmin": low, "wmax": low + 0.5}
    torch.manual_seed(0)
    conn = _by_function(c, **limits)
    low, high = limits.get("wmin", -math.inf), limits.get("wmax", math.inf)
    assert tuple(conn.w.shape) == c.param and conn.w.dtype == torch.float32
    assert (conn.w >= low).all() and (conn.w <= high).all()
    if len(limits) == 2:
        _moved(conn.w - low, (conn.w - low).mean())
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
    """Caught: no check, so that ``MCC_Conv2dConnection`` makes a 1D convolution."""
    layers = [cls(shape=(1, *(3,) * wrong)) for cls in (Input, LIFNodes)]
    if wrong == dims:
        MCC_CONV[dims](*layers, 1)
    else:
        with pytest.raises(ValueError, match=f"Conv{dims}d"):
            MCC_CONV[dims](*layers, 1)


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_function_with_one_int_for_all_dimensions(dims):
    """In the order of the old classes: kernel, stride, padding, dilation, rates.

    Caught: stride and dilation exchanged.
    """
    ones = (1,) * dims
    c = Case(2, (8,) * dims, 3, (2,) * dims, (3,) * dims, ones, (4,) * dims)
    w = _uniform(*c.param)
    nu = NU["PostPre"]
    conn = MCC_CONV[dims](
        *c.layers(), 2, 3, 1, 4, nu, w=w.clone(), update_rule=M.PostPre
    )
    conn.dt = 1.0
    reference = RuleReference(c.synapses, w, "PostPre", nu)
    for activity in c.activity(3):
        _close(conn.compute(activity[0]), c.output(activity[0], reference.w))
        _learn(conn, activity)
        _close(conn.w, reference.step(*activity))
    _moved(conn.w, w)
