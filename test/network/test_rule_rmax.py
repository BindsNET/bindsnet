"""The multicompartment ``Rmax`` (Vasilaki, Fremaux, Urbanczik, Senn & Gerstner 2009, *PLoS
Comput. Biol.* 5:e1000586, eqs. 7, 8 and 13) on every connection shape that learns.

It is compared with ``shape_reference.py``, a transcription of the paper's equations in
double precision that shares no code with the package; with numbers worked out by hand;
with the voltage of the target neurons, whose derivative by a weight is the kernel of
eq. 8; and with ``bindsnet.learning.Rmax`` on the two old classes where that rule works,
in runs with ``one_step=True``: in others the old rule reads the source trace one step too
early. Each docstring names the deliberate wrong changes that its test was seen to catch.
"""

import copy
import functools
import io
import math
import pickle
import re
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
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense, Local

# Most layers here keep their default time constants, of which the rule warns.
pytestmark = pytest.mark.filterwarnings("ignore:Rmax. tc_trace")

INF = float("inf")
NU = (0.01, 5.0)  # only the first is used
ATOL, RTOL = 1e-5, 1e-6  # as in the tests of the shapes
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
DEVICES = ["cpu", pytest.param("cuda", marks=needs_gpu)]


class Form:
    """A connection shape, with layers and activity of the right size."""

    def __init__(self, synapses, source, target, topology, missing=None):
        self.synapses, self.param = synapses, tuple(synapses.param_shape)
        self.source, self.target, self.topology = source, target, topology
        self.missing = missing  # how weights can be missing: "sparse", "mask" or None
        assert math.prod(source) == synapses.n_source
        assert math.prod(target) == synapses.n_target

    def weights(self, low=-1.0, high=1.0, seed=0):
        """Random weights; and which of them exist, None for all."""
        w = _uniform(*self.param, seed=seed, low=low, high=high)
        if self.missing is None:
            return w, None
        present = _uniform(*self.param, seed=seed + 50) < 0.6
        return w * present, present

    def connection(self, w, present=None, batch=1, dt=1.0, **options):
        source = Input(shape=self.source, traces=True, traces_additive=True)
        target = SRM0Nodes(shape=self.target)
        source.set_batch_size(batch)
        target.set_batch_size(batch)
        options = {"range": [-5.0, 5.0], "nu": NU, **options}
        if self.missing == "sparse":
            options["sparse"] = True
        if self.missing == "mask":
            options["mask"] = ~present
        f = tf.Weight("w", w.clone(), learning_rule=M.Rmax, **options)
        conn = T.MulticompartmentConnection(
            source, target, device="cpu", pipeline=[f], topology=self.topology()
        )
        conn.dt = dt
        return conn

    def activity(self, steps, batch=1, seed=0):
        """Target spikes, source traces as the spikes are delivered, and spike
        probabilities for some steps. Some of the probabilities are exactly 0 or 1."""
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            s = torch.rand(batch, *self.target, generator=g) < 0.4
            x = 2.0 * torch.rand(batch, *self.source, generator=g)
            p = (1.4 * torch.rand(batch, *self.target, generator=g) - 0.2).clamp(0, 1)
            yield s, x, p

    def with_two_signs(self):
        """Random weights with both kinds of source neuron, or of input channel."""
        w, present = self.weights()
        if isinstance(self.topology(), Conv):
            w[:, 0], w[:, 1:] = w[:, 0].abs() - 0.3, 0.3 - w[:, 1:].abs()
        positive = self.signs(w)
        assert positive.any() and not positive.all()
        return w, present, positive

    def signs(self, w):
        """Whether the source neuron of each weight is excitatory (on a convolution the
        input channel)."""
        if isinstance(self.topology(), Conv):
            others = [d for d in range(w.dim()) if d != 1]
            return (w.sum(others, keepdim=True) >= 0).expand(w.shape)
        y = self.synapses
        positive = torch.zeros(math.prod(self.param), dtype=torch.bool)
        positive[y.weight] = (y.matrix(w).sum(1) >= 0)[y.source]
        return positive.view(self.param)


def _conv_form(channels, size, filters, kernel, stride, padding, dilation, out):
    geometry = (kernel, stride, padding, dilation)
    synapses = conv(channels, size, filters, *geometry)
    shape = functools.partial(Conv, *geometry)
    return Form(synapses, (channels, *size), (filters, *out), shape)


def _local_form(channels, size, filters, kernel, stride):
    synapses = local(channels, size, filters, kernel, stride)
    shape = functools.partial(Local, kernel, stride, filters)
    return Form(synapses, (channels, *size), (synapses.n_target,), shape)


FORMS = {
    "dense": Form(dense(7, 5), (7,), (5,), Dense),
    "sparse": Form(dense(7, 5), (7,), (5,), Dense, "sparse"),
    "mask": Form(dense(6, 4), (2, 3), (2, 2), Dense, "mask"),
    "conv1d": _conv_form(2, (9,), 3, (3,), (2,), (1,), (1,), (5,)),
    "conv2d": _conv_form(2, (6, 5), 3, (3, 2), (1, 2), (1, 0), (2, 1), (4, 2)),
    "conv3d": _conv_form(
        2, (4, 3, 5), 2, (2, 1, 3), (1, 2, 1), (0, 1, 1), (1, 1, 2), (3, 3, 3)
    ),
    "local1d": _local_form(2, (7,), 3, (3,), (2,)),
    "local2d": _local_form(3, (5, 6), 2, (3, 2), (1, 2)),
    "local3d": _local_form(2, (4, 3, 5), 2, (2, 1, 3), (1, 2, 1)),
}
ALL = pytest.mark.parametrize("name", FORMS)
SOME = pytest.mark.parametrize("name", ["dense", "sparse", "mask", "conv2d", "local2d"])


def _uniform(*shape, seed=0, low=0.0, high=1.0):
    g = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(*shape, generator=g)


def _rule(conn):
    return conn.pipeline[0].learning_rule


def _deliver(conn, activity):
    """One step of the two layers with the given activity, up to the learning."""
    device = conn.w.device
    s, x, p = activity
    s, x, p = s.to(device), x.to(device, copy=True), p.to(device)
    conn.source.x, spikes = x, torch.ones_like(x, dtype=torch.bool)
    conn.compute(spikes)
    # Before the rule comes, the source layer makes a step: its trace changes in place.
    # The rule must not read that, nor the source spikes, for which it has no use.
    x.data.fill_(math.nan)
    conn.source.s, conn.target.s, conn.target.s_prob = spikes, s, p


def _learn(conn, activity, reward=0.7):
    _deliver(conn, activity)
    conn.update(learning=True, reward=reward)


def _step(reference, activity, reward=0.7):
    s, x, p = activity
    none_pre, none_post = torch.full_like(x, math.nan), torch.full_like(p, math.nan)
    return reference.step(none_pre, s, x, none_post, reward=reward, p_post=p)


def _close(actual, want, msg="", atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(
        actual.detach().to_dense().cpu().double(),
        want.detach().to_dense().cpu().double(),
        rtol=rtol,
        atol=atol,
        msg=lambda m: f"{msg} {m}",
    )


def _moved(conn, w0, atol=ATOL):
    """What a test measures is far larger than its tolerance."""
    w = conn.w.detach().to_dense().cpu()
    assert (w - w0).abs().max() > 100 * atol
    assert w.isfinite().all()


# --- The equations --------------------------------------------------------------------


def test_two_steps_by_hand():
    """One synapse, ``dt = 0.5``, ``tc_e_trace = 5``, ``tc_c = 2``.

    Step 1, a spike with p = 0.25 and x = 2: Y - p / (1 + 4 p) = 1 - 0.125 = 0.875, so
    e = 1.75 and w = 1 + 0.1 * 3 * 1.75 = 1.525. Step 2, no spike with p = 0.75 and
    x = 1: -0.75 / 4 = -0.1875, so e = 1.75 * 0.9 - 0.1875 = 1.3875 and
    w = 1.525 + 0.1 * (-2) * 1.3875 = 1.2475.

    Caught: the reward applied to the trace of the step before; ``dt`` left out of the
    decay, or of ``tc_c / dt``; an exponential decay; the second learning rate; ``dt``
    in the update.
    """
    form = Form(dense(1, 1), (1,), (1,), Dense)
    options = dict(nu=(0.1, 7.0), tc_c=2.0, tc_e_trace=5.0)
    conn = form.connection(torch.ones(1, 1), dt=0.5, **options)
    for s, x, p, reward, e, w in (
        (True, 2.0, 0.25, 3.0, 1.75, 1.525),
        (False, 1.0, 0.75, -2.0, 1.3875, 1.2475),
    ):
        activity = (torch.tensor([[v]]) for v in (s, x, p))
        _learn(conn, activity, reward)
        assert _rule(conn).eligibility_trace.item() == pytest.approx(e, rel=1e-6)
        assert conn.w.item() == pytest.approx(w, rel=1e-6)


@pytest.mark.parametrize("device", DEVICES)
@ALL
def test_limits_of_tc_c(name, device):
    """``tc_c = 0`` is the strict policy gradient, ``Y - p``; ``inf`` is naive Hebbian,
    ``Y``, and stays a number where the spike probability is 0.

    Caught: the two limits exchanged; ``inf * 0``, which is not a number.
    """
    form = FORMS[name]
    s, x, p = next(form.activity(1, batch=8, seed=3))
    assert (p == 0).any() and (p == 1).any() and ((p > 0) & (p < 1)).any()
    for tc_c, post in ((0.0, s.double() - p.double()), (INF, s.double())):
        w, present = form.weights()
        conn = form.connection(w, present, batch=8, tc_c=tc_c).to(device)
        _learn(conn, (s, x, p))
        want = form.synapses.corr(x, post)
        if form.missing == "sparse":
            i, j = (index.cpu() for index in conn.pipeline[0].stored)
            want = want[:, i, j]
        _close(_rule(conn).eligibility_trace, want)
        _moved(conn, w)


OPTIONS = {
    "plain": {},
    "limits per weight and decay": {"limits": True, "decay": 0.01},
    "signs": {"enforce_polarity": True},
    "mean over the batch": {"reduction": torch.mean},
    "policy gradient": {"tc_c": 0.0, "tc_e_trace": 3.0},
    "naive Hebbian": {"tc_c": INF},
}


@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("option", OPTIONS)
@ALL
def test_matches_the_paper(name, option, batch, dt):
    """Weights and trace of every step. The reward is a number, one per sample and a
    tensor with one number, in turn: a program may change between them in the middle of
    a run, because the rule keeps a trace per sample.

    Caught: the source spikes in place of their trace; the batch averaged; a missing or
    a masked weight that grows; the bound of another weight; the post factor of a
    convolution at the wrong place; a sample's reward given to another sample.
    """
    if name == "sparse" and option == "signs":
        pytest.skip("a sparse weight has no enforce_polarity")
    form, given = FORMS[name], dict(OPTIONS[option])
    (w0, present), positive = form.weights(), None
    if "enforce_polarity" in given:
        w0, present, positive = form.with_two_signs()
    limits = [w0 - 0.02, w0 + 0.03] if given.pop("limits", False) else [-1.0, 1.0]
    conn = form.connection(w0, present, batch=batch, dt=dt, range=limits, **given)
    start = conn.w.to_dense().clone()
    reference = RuleReference(
        form.synapses,
        start,
        "Rmax",
        NU,
        *limits,
        decay=given.get("decay", 0.0),
        dt=dt,
        reduction="mean" if "reduction" in given else "sum",
        positive=positive,
        stored=present,
        **{k: v for k, v in given.items() if k.startswith("tc_")},
    )
    each = torch.linspace(-1.0, 2.0, batch)
    rewards = [(0.7, 0.7), (each.view(-1, 1, 1), each), (torch.tensor(-0.4), -0.4)]
    for t, activity in enumerate(form.activity(12, batch)):
        given_reward, reward = rewards[t % 3]
        _learn(conn, activity, given_reward)
        _close(conn.w, _step(reference, activity, reward), f"step {t}:")
    trace = reference.e
    if name == "sparse":
        i, j = conn.pipeline[0].stored
        trace = trace[:, i, j]
    _close(_rule(conn).eligibility_trace, trace)
    _moved(conn, start)


def _reward(kind, form, batch):
    """What is passed as reward, and the same as ``[batch, *weights]``."""
    n = len(form.param)
    ones = (1,) * n
    # One number per target neuron, or per output channel, in the form of the weights.
    side = 0 if isinstance(form.topology(), Conv) else 1
    per_target = [size if d == side else 1 for d, size in enumerate(form.param)]
    given = {
        "sample, short": lambda: _uniform(batch, 1, 1, seed=4, low=-1.0),
        "sample": lambda: _uniform(batch, *ones, seed=4, low=-1.0),
        "sample, double": lambda: _uniform(batch, *ones, seed=4, low=-1.0).double(),
        "one number": lambda: torch.tensor([0.7]),
        "one in all dimensions": lambda: torch.full((1, *ones), 0.7),
        "target": lambda: _uniform(1, *per_target, seed=4, low=-1.0),
        "target, double": lambda: _uniform(1, *per_target, seed=4, low=-1.0).double(),
        "weight": lambda: _uniform(*form.param, seed=4, low=-1.0),
        "sample and target": lambda: _uniform(batch, *per_target, seed=4, low=-1.0),
        "sample and weight": lambda: _uniform(batch, *form.param, seed=4, low=-1.0),
    }[kind]()
    if kind == "sample, short":
        return given, given.view(batch, *ones).expand(batch, *form.param)
    return given, given.expand(batch, *form.param)


REWARDS = (
    "sample, short",
    "sample",
    "sample, double",
    "one number",
    "one in all dimensions",
    "target",
    "target, double",
    "weight",
    "sample and target",
    "sample and weight",
)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reduction", [None, torch.mean])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("kind", REWARDS)
@SOME
def test_every_form_of_reward(name, kind, batch, reduction, device):
    """One per sample, per target neuron, per weight, or per sample and weight.

    Caught: the batch summed before a reward per sample is applied; the reward of the
    first sample used for all.
    """
    form = FORMS[name]
    w0, present = form.weights()
    conn = form.connection(w0, present, batch=batch, reduction=reduction).to(device)
    how = "sum" if reduction is None else "mean"
    reference = RuleReference(
        form.synapses, w0, "Rmax", NU, reduction=how, stored=present
    )
    given, full = _reward(kind, form, batch)
    for activity in form.activity(6, batch):
        _learn(conn, activity, given.to(device))
        _close(conn.w, _step(reference, activity, full))
    _moved(conn, w0)


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("reduction", [None, torch.mean])
@pytest.mark.parametrize("batch, rewards", [(1, 3), (3, 2), (2, 4)])
@SOME
def test_rewards_for_another_number_of_samples(name, batch, rewards, reduction, full):
    """An error, before anything has changed.

    Caught: a rule without the check; the check after the trace was changed.
    """
    form = FORMS[name]
    w0, present = form.weights()
    conn = form.connection(w0, present, batch=batch, reduction=reduction)
    steps = list(form.activity(2, batch))
    _learn(conn, steps[0])
    before = conn.w.to_dense().clone(), _rule(conn).eligibility_trace.clone()
    reward = torch.ones(rewards, *(form.param if full else (1, 1)))
    with pytest.raises(ValueError, match=f"rewards for {rewards} samples"):
        _learn(conn, steps[1], reward)
    assert torch.equal(conn.w.to_dense(), before[0])
    assert torch.equal(_rule(conn).eligibility_trace, before[1])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sizes", [(1, 3), (3, 1), (2, 4)])
@ALL
def test_unequal_numbers_of_samples_are_refused(name, sizes, device):
    """The two layers with different numbers of samples. Several torch calls on a GPU do
    not check it, and read past the end of the smaller tensor.

    Caught: no check; one sample that counts for all.
    """
    form = FORMS[name]
    w0, present = form.weights()
    conn = form.connection(w0, present).to(device)
    _, x, _ = next(form.activity(1, sizes[0]))
    s, _, p = next(form.activity(1, sizes[1]))
    with pytest.raises(ValueError, match="samples on one side"):
        _learn(conn, (s, x, p))


# --- Networks -------------------------------------------------------------------------


def _delivered(spikes, tc, dt, at_once):
    """The sum over eps of eq. 8 at each step, in double precision: every spike adds 1 when
    it reaches the target, one step after it was fired or ``at_once``, and then decays.
    """
    k, out = torch.zeros(spikes.shape[1:], dtype=torch.float64), []
    for t in range(len(spikes)):
        now = spikes[t] if at_once else spikes[t - 1] if t else torch.zeros_like(k)
        k = k * math.exp(-dt / tc) + now
        out.append(k)
    return torch.stack(out)


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
@ALL
def test_in_a_network(name, batch, device, one_step):
    """``Network.run`` in two calls, with the target's spikes and spike probabilities as
    monitors record them, and the trace of the source worked out here from its spikes.

    Caught: the trace of the present step, which holds a spike before it is delivered; the
    trace of the step before also with ``one_step``; a trace decayed once more; ``dt`` left
    out of ``tc_c / dt``.
    """
    form, steps, dt = FORMS[name], 20, 0.5
    w0, present = form.weights(low=0.0, high=2.0)
    conn = form.connection(w0, present, batch=batch, range=[0.0, 2.0])
    net = Network(dt=dt, batch_size=batch)
    conn.target.thresh.fill_(-62.0)
    net.add_layer(conn.source, "in")
    net.add_layer(conn.target, "out")
    net.add_connection(conn, "in", "out")
    net.add_monitor(Monitor(conn.target, ["s", "s_prob"], time=steps), "out")
    net.to(device)
    torch.manual_seed(0)
    spikes = _uniform(steps, batch, *form.source, seed=1) < 0.4
    for part in spikes.to(device).split((8, 12)):
        net.run({"in": part}, time=len(part) * dt, reward=0.5, one_step=one_step)
    s, p = (net.monitors["out"].get(v).cpu() for v in ("s", "s_prob"))
    x = _delivered(spikes, 20.0, dt, at_once=one_step)
    assert 0.02 < s.float().mean() < 0.98
    reference = RuleReference(
        form.synapses, w0, "Rmax", NU, 0.0, 2.0, dt=dt, stored=present
    )
    for t in range(steps):
        _step(reference, (s[t], x[t], p[t]), 0.5)
    _close(conn.w, reference.w)
    _moved(conn, w0)


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("device", DEVICES)
@SOME
def test_reads_the_kernel_of_the_voltage(name, device, one_step):
    """Eq. 8 has the kernel with which a spike acts on the voltage. So without a target
    spike, and with equal time constants, the voltage must be the resting one plus the
    weights times the trace that the rule reads, at every step. Between two runs the layers
    make some steps without learning, and one run follows a reset.

    Caught: the trace of the present step; the trace kept at the last learning step.
    """
    form, dt = FORMS[name], 0.5
    w0, present = form.weights()
    conn = form.connection(w0, present, batch=2, nu=(0.0, 0.0))
    conn.source.tc_trace.fill_(10.0)  # as ``tc_decay`` of the target
    conn.target.thresh.fill_(1e6)
    net = Network(dt=dt, batch_size=2)
    net.add_layer(conn.source, "in")
    net.add_layer(conn.target, "out")
    net.add_connection(conn, "in", "out")
    net.to(device)
    spikes = (_uniform(24, 2, *form.source, seed=1) < 0.4).to(device)
    for t, now in enumerate(spikes):
        if t == 18:
            net.reset_state_variables()
        net.train(not 8 <= t < 12)
        net.run({"in": now[None]}, time=dt, reward=1.0, one_step=one_step)
        u = conn.target.v.double().cpu() - conn.target.rest.double().cpu()
        read = conn.delivered_trace().cpu()
        want = form.synapses.output(read, w0).view(u.shape)
        torch.testing.assert_close(u, want, rtol=0, atol=2e-4)
    assert u.abs().max() > 0.1 and not conn.target.s.any()


@pytest.mark.parametrize("one_step", [False, True])
def test_layers_that_feed_back(one_step):
    """A layer onto itself, and one onto a layer that comes before it: their spikes arrive
    one step later in either mode, those of the layer before at once with ``one_step``.

    Caught: one delay for the whole network, taken from ``one_step``.
    """
    dt, steps, batch = 0.5, 20, 2
    net = Network(dt=dt, batch_size=batch)
    net.add_layer(Input(n=6, traces=True, traces_additive=True), "in")
    for name, n in (("a", 5), ("b", 4)):
        layer = SRM0Nodes(n=n, thresh=-62.0, traces=True, traces_additive=True)
        net.add_layer(layer, name)
        net.add_monitor(Monitor(layer, ["s", "s_prob"], time=steps), name)
    conns = {}
    for pair in (("in", "a"), ("a", "a"), ("a", "b"), ("b", "a")):
        source, target = (net.layers[n] for n in pair)
        w = _uniform(source.n, target.n, seed=len(conns), high=2.0)
        f = tf.Weight("w", w.clone(), learning_rule=M.Rmax, range=[0.0, 2.0], nu=NU)
        conn = T.MulticompartmentConnection(source, target, "cpu", [f])
        net.add_connection(conn, *pair)
        conns[pair] = conn, w
    torch.manual_seed(0)
    spikes = _uniform(steps, batch, 6, seed=1) < 0.4
    net.run({"in": spikes}, time=steps * dt, reward=0.5, one_step=one_step)
    s = {n: net.monitors[n].get("s") for n in "ab"} | {"in": spikes}
    for (a, b), (conn, w0) in conns.items():
        at_once = one_step and (a, b) in (("in", "a"), ("a", "b"))
        x, p = _delivered(s[a], 20.0, dt, at_once), net.monitors[b].get("s_prob")
        reference = RuleReference(dense(*w0.shape), w0, "Rmax", NU, 0.0, 2.0, dt=dt)
        for t in range(steps):
            _step(reference, (s[b][t], x[t], p[t]), 0.5)
        _close(conn.w, reference.w, f"{a} to {b}:")
        _moved(conn, w0)


OLD = ("Connection", "LocalConnection")
STEPS, CHUNK_REWARDS = 40, (0.7, -0.5, 0.9)


def _old_or_new(cls, new, batch=1, dt=1.0, nu=NU[0], **kw):
    """The same network from the old class and from the function with its arguments."""
    net = Network(dt=dt, batch_size=batch)
    is_local = cls == "LocalConnection"
    source, target = ((8, 8), (3, 9)) if is_local else ((30,), (12,))
    net.add_layer(Input(shape=source, traces=True, traces_additive=True), "in")
    net.add_layer(SRM0Nodes(shape=target, thresh=-60.0), "out")
    args = (4, 2, 3) if is_local else ()
    if not is_local:
        kw = {"w": _uniform(30, 12, seed=8), **kw}
    np.random.seed(3)  # the weights of ``LocalConnection``
    conn = getattr(T, ("MCC_" if new else "") + cls)(
        net.layers["in"],
        net.layers["out"],
        *args,
        nu=nu / batch,
        update_rule=(M if new else L).Rmax,
        **{"wmin": 0.0, "wmax": 1.0, **kw},
    )
    net.add_connection(conn, "in", "out")
    net.add_monitor(Monitor(net.layers["out"], ["s", "v"], time=STEPS), "out")
    return net, conn


def _run(net, conn, device, kind):
    """Spikes, voltages, weights and trace of three chunks; a reset before the last."""
    net.to(device)
    g = torch.Generator().manual_seed(1)
    batch, record = net.batch_size, []
    torch.manual_seed(2)  # the target neurons fire at random
    for i, reward in enumerate(CHUNK_REWARDS):
        if i == 2:
            net.reset_state_variables()
        x = torch.rand(STEPS, batch, *net.layers["in"].shape, generator=g) < 0.3
        if kind == "per sample":
            reward = reward * torch.rand(batch, 1, 1, generator=g).to(device)
        net.run({"in": x.to(device)}, STEPS * net.dt, one_step=True, reward=reward)
        rule = conn.update_rule
        monitor = net.monitors["out"]
        record.append(
            [monitor.get("s"), monitor.get("v"), conn.w, rule.eligibility_trace]
        )
        record[-1] = [r.detach().clone().cpu() for r in record[-1]]
        monitor.reset_state_variables()
    return record


# Options of the network, and the form of the reward.
OLD_OPTIONS = {
    "plain": ({}, "number"),
    "half step": ({"dt": 0.5}, "per sample"),
    "no limits": ({"wmin": -INF, "wmax": INF}, "number"),
    "decay": ({"weight_decay": 1e-3, "tc_c": 0.0, "tc_e_trace": 10.0}, "per sample"),
    # A small rate, so that no neuron loses nearly all its weights in the second chunk: the
    # normalization would multiply what is left, and its rounding, by a large number.
    "norm": ({"norm": 15.0, "nu": 5e-4}, "number"),
}


@pytest.mark.parametrize("option", OLD_OPTIONS)
@pytest.mark.parametrize("batch", [1, 3, 16, 64])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cls", OLD)
def test_same_as_the_old_rule(cls, device, batch, option):
    """With ``one_step=True``, where the old rule reads the right source trace.
    With one sample on a CPU equal bit for bit: spikes, voltages, weights and trace.
    Otherwise equal spikes, weights within 2e-6 and voltages within 1e-4, the limits that
    ``test_mcc_equivalence.py`` uses, or within 1e-6 of their size: without limits on the
    weights the voltages grow to thousands of mV.

    Caught: the product and the sum of the trace in one rounding; the reward applied to
    the trace of the step before.
    """
    (kw, reward), runs = OLD_OPTIONS[option], []
    if cls == "LocalConnection" and option == "norm":
        kw = {**kw, "norm": 0.5}  # per weight of a receptive field
    for new in (False, True):
        net, conn = _old_or_new(cls, new, batch, **kw)
        w0 = conn.w.detach().clone()
        runs.append(_run(net, conn, device, reward))
    exact = device == "cpu" and batch == 1
    for old, new in zip(*runs):
        assert torch.equal(old[0].bool(), new[0].bool())
        for a, b, atol in zip(old[1:], new[1:], (1e-4, 2e-6, 1e-4)):
            if exact:
                assert torch.equal(a, b)
            else:
                torch.testing.assert_close(b, a, rtol=1e-6, atol=atol)
    assert 0.02 < runs[0][0][0].float().mean() < 0.98
    assert (runs[0][-1][2] - w0).abs().max() > 1e-2


FUNCTIONS = {
    "sparse": ("MCC_SparseConnection", ()),
    "conv1d": ("MCC_Conv1dConnection", (3, 2, 1, 1)),
    "conv2d": ("MCC_Conv2dConnection", ((3, 2), (1, 2), (1, 0), (2, 1))),
    "conv3d": ("MCC_Conv3dConnection", ((2, 1, 3), (1, 2, 1), (0, 1, 1), (1, 1, 2))),
    "local1d": ("MCC_LocalConnection1D", (3, 2, 3)),
    "local2d": ("MCC_LocalConnection2D", ((3, 2), (1, 2), 2)),
    "local3d": ("MCC_LocalConnection3D", ((2, 1, 3), (1, 2, 1), 2)),
}


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("name", FUNCTIONS)
def test_functions_with_the_old_arguments(name, batch):
    """``update_rule=Rmax`` of the old module gives the new rule, with its options.

    Caught: an option that is lost on the way.
    """
    form = FORMS[name]
    w0, present = form.weights(low=0.0)
    source = Input(shape=form.source, traces=True, traces_additive=True)
    target = SRM0Nodes(shape=form.target)
    function, args = FUNCTIONS[name]
    kw = dict(w=w0.clone(), wmin=0.0, wmax=1.0, weight_decay=0.01, nu=NU[0])
    kw.update(tc_c=2.0, tc_e_trace=9.0, reduction=torch.sum)
    with pytest.warns(FutureWarning, match="MCC_learning.Rmax"):
        conn = getattr(T, function)(source, target, *args, update_rule=L.Rmax, **kw)
    assert type(conn.update_rule) is M.Rmax
    conn.dt = 0.5
    reference = RuleReference(
        form.synapses,
        w0,
        "Rmax",
        NU,
        0.0,
        1.0,
        decay=0.01,
        dt=0.5,
        stored=present,
        tc_c=2.0,
        tc_e_trace=9.0,
    )
    for activity in form.activity(8, batch):
        _learn(conn, activity)
        _close(conn.w, _step(reference, activity))
    _moved(conn, w0)


# --- What the rule carries from step to step ------------------------------------------


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sizes", [(4, 1), (1, 4), (4, 2), (3, 3)])
@ALL
def test_another_batch_size(name, sizes, device, reset):
    """With another number of samples, or after a reset, the rule learns as in a new
    connection that starts from the same weights. The old ``Rmax`` stops with an error
    without the reset; before that it was silently wrong.

    Caught: a trace that outlives a change of the batch size; one that outlives a reset.
    """
    if sizes[0] == sizes[1] and not reset:
        pytest.skip("the trace goes on")
    form = FORMS[name]
    w0, present = form.weights()
    conn = form.connection(w0, present, batch=sizes[0]).to(device)
    for activity in form.activity(5, sizes[0], seed=1):
        _learn(conn, activity)
    if reset:
        conn.reset_state_variables()
    start = conn.w.detach().to_dense().cpu().clone()
    fresh = form.connection(start, present, batch=sizes[1]).to(device)
    for activity in form.activity(5, sizes[1], seed=2):
        _learn(conn, activity)
        _learn(fresh, activity)
        assert torch.equal(conn.w.to_dense(), fresh.w.to_dense())
    _moved(conn, start)


@pytest.mark.parametrize("cls", OLD)
@pytest.mark.parametrize("device", DEVICES)
def test_another_batch_size_in_a_network(cls, device):
    """Runs with 4, 1 and 2 samples, with no reset between. The function with the old
    arguments chooses the reduction for the batch size of the network it is built in, and
    that also serves the others.

    Caught: a trace that outlives a change of the batch size.
    """
    net, conn = _old_or_new(cls, True, nu=2e-3)
    net.to(device)
    for i, batch in enumerate((4, 1, 2)):
        x = _uniform(10, batch, *net.layers["in"].shape, seed=i) < 0.3
        start = conn.w.detach().clone()
        twin, other = _old_or_new(cls, True, batch, nu=2e-3 * batch, w=start.cpu())
        twin.to(device)
        for n in (net, twin):
            # The layers keep their state too; only the rule is compared.
            for a, b in zip(n.layers.values(), net.layers.values()):
                a.set_batch_size(batch)
            torch.manual_seed(i)
            n.run({"in": x.to(device)}, time=10, reward=1.0)
        _close(conn.w, other.w, atol=1e-6)
        assert not torch.allclose(conn.w, start)


def _continue(first, second, steps):
    for activity in steps:
        _learn(first, activity)
        _learn(second, activity)
        assert torch.equal(first.w.to_dense(), second.w.to_dense())


@pytest.mark.parametrize("batch", [1, 3])
@ALL
def test_saved_in_the_middle_of_a_run(name, batch):
    """A ``state_dict`` loaded into another connection, which has a trace of its own from
    another batch size, continues exactly.

    Caught: a trace that is not saved; a trace that loading leaves in place.
    """
    form = FORMS[name]
    w0, present = form.weights()
    first, second = (form.connection(w0, present, batch=batch) for _ in range(2))
    steps = list(form.activity(9, batch))
    for activity in steps[:4]:
        _learn(first, activity)
    for activity in form.activity(3, 2, seed=5):
        _learn(second, activity)
    for layer in (second.source, second.target):  # they load no other batch size
        layer.set_batch_size(batch)
    state = first.state_dict()
    assert "feature.w.rule.eligibility_trace" in state
    buffer = io.BytesIO()
    torch.save(state, buffer)
    buffer.seek(0)
    second.load_state_dict(torch.load(buffer, weights_only=True))
    _continue(first, second, steps[4:])

    # A file without the trace starts the rule afresh.
    del state["feature.w.rule.eligibility_trace"]
    second.load_state_dict(state)
    assert not _rule(second).eligibility_trace.any()


@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
@SOME
def test_copied_in_the_middle_of_a_run(name, how):
    """The copy continues exactly, on a trace of its own.

    Caught: a trace that is not copied.
    """
    form = FORMS[name]
    w0, present = form.weights()
    first = form.connection(w0, present, batch=2)
    steps = list(form.activity(8, 2))
    for activity in steps[:4]:
        _learn(first, activity)
    if how == "deepcopy":
        second = copy.deepcopy(first)
    else:
        second = pickle.loads(pickle.dumps(first))
    assert _rule(second).eligibility_trace.any()
    assert _rule(second).feature is second.pipeline[0]
    _continue(first, second, steps[4:])


@needs_gpu
@ALL
def test_moved_in_the_middle_of_a_run(name):
    """To the GPU and back.

    Caught: a trace that stays behind; a trace that starts afresh.
    """
    form = FORMS[name]
    w0, present = form.weights()
    conn = form.connection(w0, present, batch=2)
    reference = RuleReference(form.synapses, w0, "Rmax", NU, stored=present)
    for t, activity in enumerate(form.activity(9, 2)):
        if t in (3, 6):
            conn.to("cuda" if t == 3 else "cpu")
        _learn(conn, activity)
        assert _rule(conn).eligibility_trace.is_cuda == (3 <= t < 6)
        _close(conn.w, _step(reference, activity))
    _moved(conn, w0)


@pytest.mark.parametrize("how", ["assign", "load"])
def test_other_stored_weights(how):
    """A sparse weight that gets other entries starts the rule afresh, also if their
    number stays the same.

    Caught: a trace that keeps the size of the old pattern, or its numbers.
    """
    form = FORMS["sparse"]
    first, _ = form.weights()
    fewer = first * (_uniform(*form.param, seed=2) < 0.5)
    for new in (first.flip(0), fewer):
        conn, fresh = form.connection(first), form.connection(new)
        for activity in form.activity(4):
            _learn(conn, activity)
        if how == "assign":
            conn.w = new
        else:
            state = fresh.state_dict()
            conn.load_state_dict({k: v for k, v in state.items() if ".rule." not in k})
        _continue(conn, fresh, form.activity(4, seed=1))
        _moved(conn, new)


@pytest.mark.parametrize("how", ["new tensor", "number", "in place", "dt"])
def test_constants_changed_by_hand(how):
    """Between two runs, also from and to ``inf``.

    Caught: constants kept from the first step on; kept while the tensor is the same.
    """
    form = FORMS["dense"]
    w0, _ = form.weights()
    conn = form.connection(w0, batch=2)
    reference = RuleReference(form.synapses, w0, "Rmax", NU)
    rule, dt = _rule(conn), 1.0
    changes = [(5.0, 25.0), (0.0, 4.0), (INF, 4.0), (3.0, 50.0)]
    for i, (tc_c, tc_e) in enumerate(changes):
        if how == "new tensor":
            rule.tc_c, rule.tc_e_trace = torch.tensor(tc_c), torch.tensor(tc_e)
        elif how == "number":
            rule.tc_c, rule.tc_e_trace = tc_c, tc_e
        elif how == "in place":
            rule.tc_c.fill_(tc_c)
            rule.tc_e_trace.fill_(tc_e)
        else:
            tc_c, tc_e, dt = 5.0, 25.0, (1.0, 0.5, 0.1, 2.0)[i]
            conn.dt = reference.dt = dt
        reference.options.update(tc_c=tc_c, tc_e_trace=tc_e)
        for activity in form.activity(3, 2, seed=i):
            _learn(conn, activity)
            _close(conn.w, _step(reference, activity))
    _moved(conn, w0)


# --- Limits, types and errors ---------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("name", ["sparse", "mask", "MCC_LocalConnection"])
def test_missing_weights_stay_0(name, batch, device):
    """While all others learn with large steps, and the sparse weight stores no more
    entries than before.

    Caught: a missing weight that grows; a masked weight that grows.
    """
    if name == "MCC_LocalConnection":
        _, conn = _old_or_new("LocalConnection", True, wmin=-INF, wmax=INF)
        form = Form(dense(64, 27), (8, 8), (3, 9), Dense)
        present = conn.w != 0
        assert present.sum() == 27 * 16
    else:
        form = FORMS[name]
        w0, present = form.weights()
        conn = form.connection(w0, present, batch=batch, range=[-INF, INF])
    start = conn.w.to_dense().clone()
    conn.to(device)
    for activity in form.activity(10, batch):
        _learn(conn, activity, 30.0)
        w = conn.w.detach().to_dense().cpu()
        assert not w[~present].any()
    assert (w - start)[present].abs().min() > 1e-3
    if name == "sparse":
        assert conn.pipeline[0].value._nnz() == present.sum()


@ALL
def test_source_neurons_keep_their_sign(name):
    """Large steps in both directions: no weight crosses 0, and one that starts at 0 can
    grow on the side of its source neuron.

    Caught: no sign enforced.
    """
    if name == "sparse":
        pytest.skip("a sparse weight has no enforce_polarity")
    form = FORMS[name]
    w0, present, positive = form.with_two_signs()
    conn = form.connection(w0, present, nu=(0.05, 0.0), enforce_polarity=True)
    start = conn.w.clone()
    assert (start == 0).any()
    grew = torch.zeros_like(positive)
    for t, activity in enumerate(form.activity(20)):
        _learn(conn, activity, (-1.0) ** (t // 3))
        size = torch.where(positive, conn.w, -conn.w)
        assert (size >= 0).all(), t
        grew |= (start == 0) & (size > 1e-3)
    assert grew.any()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("dtype, atol", [(torch.float64, 1e-5), (torch.float16, 5e-3)])
@SOME
def test_weights_of_another_type(name, dtype, atol, batch, device):
    """From the start, and after ``.to(dtype)`` in the middle of a run.

    Caught: a trace that changes its type with the weights, which then cannot take the
    products of the activity.
    """
    form = FORMS[name]
    w0, present = form.weights()
    w0 = w0.to(dtype).float()  # what the smaller type can hold
    built = form.connection(w0.to(dtype), present, batch=batch, value_dtype=dtype)
    changed = form.connection(w0, present, batch=batch)
    reference = RuleReference(form.synapses, w0, "Rmax", NU, stored=present)
    for t, activity in enumerate(form.activity(8, batch)):
        want = _step(reference, activity)
        for conn in (built, changed):
            if t == 0:
                conn.to(device)
            if t == 4:
                conn.to(dtype)
            _learn(conn, activity)
            _close(conn.w, want, atol=atol)
    assert built.w.dtype == changed.w.dtype == dtype
    _moved(built, w0, atol=1e-4)


def test_what_the_rule_needs():
    """Stochastic target neurons, additive source traces, delivered spikes, and the time
    step.

    Caught: each of the four checks left out.
    """

    def build(source=None, target=None):
        source = source or Input(n=7, traces=True, traces_additive=True)
        target = target or SRM0Nodes(n=5)
        f = tf.Weight("w", _uniform(7, 5), learning_rule=M.Rmax, nu=NU)
        return T.MulticompartmentConnection(source, target, "cpu", [f])

    with pytest.raises(AssertionError, match="additive spike traces"):
        build(source=Input(n=7, traces=True))
    with pytest.raises(AssertionError, match="additive spike traces"):
        build(source=Input(n=7, traces_additive=True))
    with pytest.raises(AssertionError, match="SRM0Nodes"):
        build(target=LIFNodes(n=5, traces=True, traces_additive=True))
    conn = build()
    with pytest.raises(RuntimeError, match="no spikes were delivered"):
        conn.update(learning=True, reward=1.0)
    conn.dt = None
    with pytest.raises(RuntimeError, match="Rmax needs the time step"):
        _learn(conn, next(FORMS["dense"].activity(1)))


def _time_constants(kind):
    """``tc_trace`` of 7 source neurons, ``tc_decay`` of 5 target neurons, and what the
    warning says of them; None: no warning."""
    one_other = torch.tensor([10.0, 10.0, 12.0, 10.0, 10.0])
    return {
        "defaults": ({}, {}, r"is 20 and .* is 10\. "),
        "equal": ({"tc_trace": 10.0}, {}, None),
        "equal, set on the target": ({}, {"tc_decay": 20.0}, None),
        "equal, whole number": ({"tc_trace": 10}, {}, None),
        "equal, per neuron": (
            {"tc_trace": torch.full((7,), 5.0)},
            {"tc_decay": torch.full((5,), 5.0)},
            None,
        ),
        "one target neuron differs": (
            {"tc_trace": 10.0},
            {"tc_decay": one_other},
            r"is 10 and .* is 10 to 12\. ",
        ),
        "the same spread on both sides": (
            {"tc_trace": torch.tensor([10.0, 12.0] * 3 + [10.0])},
            {"tc_decay": one_other},
            r"is 10 to 12 and .* is 10 to 12\. ",
        ),
    }[kind]


@pytest.mark.parametrize(
    "kind",
    [
        "defaults",
        "equal",
        "equal, set on the target",
        "equal, whole number",
        "equal, per neuron",
        "one target neuron differs",
        "the same spread on both sides",
    ],
)
def test_warns_of_unequal_time_constants(kind):
    """The paper has one kernel for the voltage and for the rule. A source neuron with
    another time constant than a target neuron it reaches gets weight changes of another
    size; the message names both numbers and the way out. The old rule says nothing.

    Caught: no warning; a warning for equal constants; only the first neuron looked at;
    smallest compared with smallest and largest with largest.
    """
    trace, voltage, says = _time_constants(kind)
    source = Input(n=7, traces=True, traces_additive=True, **trace)
    target = SRM0Nodes(n=5, **voltage)
    f = tf.Weight("w", _uniform(7, 5), learning_rule=M.Rmax, nu=NU)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        T.Connection(source, target, w=_uniform(7, 5), update_rule=L.Rmax, nu=NU)
        assert not [w for w in caught if "tc_trace" in str(w.message)]
        T.MulticompartmentConnection(source, target, "cpu", [f])
    texts = [str(w.message) for w in caught if "tc_trace" in str(w.message)]
    assert len(texts) == (says is not None), texts
    if says is not None:
        assert re.search(says, texts[0]), texts[0]
        assert "Set tc_trace of the source layer equal to tc_decay" in texts[0]


def test_rule_built_by_hand():
    """On a tensor of its own, without a feature: the same steps as through a feature.

    Caught: a rule that changes the connection's weight and not its own value.
    """
    form = FORMS["dense"]
    w0, _ = form.weights()
    conn = form.connection(w0, range=[-1, 1], tc_c=2.0)
    value = w0.clone()
    made = M.Rmax(conn, value, range=[-1, 1], nu=NU, tc_c=2.0)
    for activity in form.activity(4):
        _learn(conn, activity)
        made.update(reward=0.7)
        assert torch.equal(value, conn.w)
    _moved(conn, w0)


@pytest.mark.parametrize("batch", [1, 3])
@SOME
def test_learning_from_activity_with_a_gradient(name, batch):
    """The same weights as without one.

    Caught: a call of torch that refuses it.
    """
    form, out = FORMS[name], []
    w0, present = form.weights()
    for gradient in (False, True):
        conn = form.connection(w0, present, batch=batch)
        for s, x, p in form.activity(4, batch):
            x, p = x.requires_grad_(gradient), p.requires_grad_(gradient)
            _learn(conn, (s, x, p))
        out.append(conn.w.detach().to_dense())
    assert torch.equal(*out)


@SOME
def test_a_run_that_starts_in_inference_mode(name):
    """The trace outlives that mode.

    Caught: a trace that belongs to it, which torch then refuses to change.
    """
    form = FORMS[name]
    w0, present = form.weights()
    conns = [form.connection(w0, present, batch=2) for _ in range(2)]
    first, second = form.activity(2, 2)
    with torch.inference_mode():
        _learn(conns[0], first)
    _learn(conns[1], first)
    _continue(*conns, [second])


class LargestResult(TorchDispatchMode):
    """The size of the largest tensor that an operation returned as new memory."""

    def __init__(self, known):
        super().__init__()
        self.size, self.known = 0, known

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and not out.is_sparse:
            if out.untyped_storage().data_ptr() not in self.known:
                self.size = max(self.size, out.numel())
        return out


@pytest.mark.parametrize("reward", ["number", "per sample", "per target"])
@pytest.mark.parametrize("name", ["dense", "conv", "local"])
def test_makes_no_second_tensor_per_sample_and_weight(name, reward):
    """Beside the trace itself, which keeps its memory. Such a tensor costs more than the
    arithmetic of a step.

    Caught: the correlation of every sample made first; the reward multiplied with the
    trace of every sample; a new trace at every step.
    """
    batch = 16
    form = {
        "dense": Form(dense(40, 30), (40,), (30,), Dense),
        "conv": _conv_form(8, (6,), 9, (4,), (1,), (0,), (1,), (3,)),
        "local": _local_form(6, (12,), 8, (4,), (1,)),
    }[name]
    w0, _ = form.weights()
    conn = form.connection(w0, batch=batch)
    given = {
        "number": 0.7,
        "per sample": _uniform(batch, 1, 1),
        "per target": _reward("target", form, batch)[0],
    }[reward]
    steps = list(form.activity(4, batch))
    _learn(conn, steps[0], given)
    trace = _rule(conn).eligibility_trace
    where = trace.data_ptr()
    known = {t.untyped_storage().data_ptr() for t in (trace, conn.w)}
    watch = LargestResult(known)
    for activity in steps[1:]:
        _deliver(conn, activity)
        with watch:
            conn.update(learning=True, reward=given)
    assert _rule(conn).eligibility_trace.data_ptr() == where
    # A convolution also needs what its kernels read, [batch, positions, channels, kernel].
    most = batch * 3 * 8 * 4 if name == "conv" else 2 * math.prod(form.param)
    assert watch.size <= most < batch * math.prod(form.param) / 2
