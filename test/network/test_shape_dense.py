"""The dense, sparse and mean-field shapes of a ``MulticompartmentConnection``.

``test_mcc_equivalence.py`` compares them with the old connection classes. Here they are
compared with ``shape_reference.py``, a loop in double precision that was written
without looking at the package; and the cache, saving, loading and the interface for
rules and features of a user are tested. Each docstring names the deliberate wrong
changes that its test was seen to catch.
"""

import copy
import gc
import io
import lzma
import os
import pickle
import random
import subprocess
import sys
import warnings
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from shape_reference import RuleReference, dense
from torch.utils._python_dispatch import TorchDispatchMode

from bindsnet.learning import MCC_learning as M
from bindsnet.learning import learning as L
from bindsnet.network import Network, load
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor, NetworkMonitor
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Dense, Mean
from bindsnet.network.topology import (
    Connection,
    MCC_Connection,
    MCC_MeanFieldConnection,
    MCC_SparseConnection,
    MeanFieldConnection,
    MulticompartmentConnection,
    SparseConnection,
)

N_IN, N_OUT = 7, 5
NU = (0.02, 0.05)  # unequal, so a swapped rate shows
RULES = {
    "PostPre": M.PostPre,
    "Hebbian": M.Hebbian,
    "DiehlAndCook": M.DiehlAndCook,
    "MSTDP": M.MSTDP,
    "MSTDPET": M.MSTDPET,
}
REWARD_RULES = ("MSTDP", "MSTDPET")
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]


def _layers(batch=1, n_in=N_IN, n_out=N_OUT):
    source = Input(n=n_in, traces=True)
    target = LIFNodes(n=n_out, traces=True)
    source.set_batch_size(batch)
    target.set_batch_size(batch)
    return source, target


def _csrm_layers(batch=1):
    source, target = Input(n=N_IN), CSRMNodes(n=N_OUT)
    for layer in (source, target):
        layer.compute_decays(1.0)
        layer.set_batch_size(batch)
    return source, target


def _connection(*pipeline, batch=1, layers=None, dt=1.0, **kw):
    conn = MulticompartmentConnection(
        *(layers or _layers(batch)), device="cpu", pipeline=list(pipeline), **kw
    )
    conn.dt = dt
    return conn


def _activity(steps, batch=1, seed=0):
    """Spikes and traces of both sides for some steps, unrelated to each other."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(steps):
        s = [torch.rand(batch, n, generator=g) < 0.4 for n in (N_IN, N_OUT)]
        x = [torch.rand(batch, n, generator=g) for n in (N_IN, N_OUT)]
        out.append((*s, *x))
    return out


def _learn(conn, activity, **kw):
    """One learning step with the given activity on the two layers."""
    s_pre, s_post, x_pre, x_post = activity
    conn.source.s, conn.target.s = s_pre, s_post
    conn.source.x, conn.target.x = x_pre, x_post
    conn.update(learning=True, **kw)


def _uniform(*shape, seed=0, low=0.0, high=1.0):
    g = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(*shape, generator=g)


# --- Rules against the reference ------------------------------------------------------

OPTIONS = {
    "plain": {},
    "limits per weight and decay": {"limits": True, "decay": 0.01},
    "signs": {"enforce_polarity": True},
    "zero_lag": {"zero_lag": True},
    "mean over the batch": {"reduction": torch.mean},
}


RULE_CASES = [
    (rule, stored, option)
    for rule in RULES
    for stored in ("dense", "sparse")
    for option in OPTIONS
    if (option != "zero_lag" or rule in REWARD_RULES)
    and (option != "signs" or stored == "dense")  # see test_what_a_shape_refuses
]


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule, stored, option", RULE_CASES)
def test_rule_matches_reference(rule, stored, batch, option):
    """Every rule, with half of the weights missing when they are stored sparse. The
    reward is a number, one per sample, and a tensor with one number, in turn.

    Caught: a missing weight that starts to grow; the bound of another weight; the decay
    after the limits; ``dt`` left out of the trace decay; the batch averaged where it is
    summed.
    """
    given = dict(OPTIONS[option])
    signed = "enforce_polarity" in given
    low = -1.0 if signed else 0.0
    w0 = _uniform(N_IN, N_OUT, low=low)
    present = _uniform(N_IN, N_OUT, seed=9) < 0.5 if stored == "sparse" else None
    if present is not None:
        w0 = w0 * present
    limits = [low, 1.0]
    if given.pop("limits", False):
        limits = [w0 - 0.05, w0 + 0.05]
    own = {"x_tar": 0.3, "mu": 1.5} if rule == "DiehlAndCook" else {}
    weight = tf.Weight(
        "w",
        w0.clone(),
        range=limits,
        learning_rule=RULES[rule],
        nu=NU,
        sparse=stored == "sparse",
        **given,
        **own,
    )
    conn = _connection(weight, batch=batch, dt=0.5)
    positive = (w0.sum(1, keepdim=True) >= 0).expand_as(w0) if signed else None
    reference = RuleReference(
        dense(N_IN, N_OUT),
        conn.w.to_dense().clone(),
        rule,
        NU,
        *limits,
        decay=given.get("decay", 0.0),
        dt=0.5,
        reduction="mean" if "reduction" in given else "sum",
        positive=positive,
        stored=present,
        **({"zero_lag": True} if "zero_lag" in given else {}),
        **own,
    )
    for t, activity in enumerate(_activity(12, batch)):
        rewards = (
            0.7,
            torch.linspace(-1.0, 2.0, batch).view(-1, 1, 1),
            torch.tensor(0.7),
        )
        kw = {"reward": rewards[t % 3]} if rule in REWARD_RULES else {}
        _learn(conn, activity, **kw)
        reward = torch.as_tensor(rewards[t % 3]).flatten().expand(batch)
        want = reference.step(*activity, reward=reward)
        torch.testing.assert_close(
            conn.w.to_dense().double(),
            want,
            rtol=0,
            atol=2e-6,
            msg=lambda m: f"{t}: {m}",
        )
    assert (conn.w.to_dense() - w0).abs().max() > 2e-4  # 100 times the tolerance


REWARD_SHAPES = {
    "target": (N_OUT,),
    "1, 1, target": (1, 1, N_OUT),
    "batch, 1, target": (None, 1, N_OUT),
    "source, 1": (N_IN, 1),
    "batch, source, 1": (None, N_IN, 1),
    "source, target": (N_IN, N_OUT),
}


@pytest.mark.parametrize("batch", [1, N_OUT])
@pytest.mark.parametrize("averaged", [False, True])
@pytest.mark.parametrize("stored", ["dense", "sparse"])
@pytest.mark.parametrize("rule", REWARD_RULES)
@pytest.mark.parametrize("shape", REWARD_SHAPES)
def test_reward_per_neuron_or_weight(shape, rule, stored, averaged, batch):
    """A reward tensor broadcasts to ``[batch, source, target]``. With as many samples as
    targets, a reward per target could be taken for one per sample.

    Caught: every reward with more than one number spread over the batch; a sparse weight
    that gets the reward of another weight; a reward per source read along the targets.
    """
    size = [batch if n is None else n for n in REWARD_SHAPES[shape]]
    reward = _uniform(*size, seed=4, low=-1.0, high=2.0)
    present = _uniform(N_IN, N_OUT, seed=9) < 0.5 if stored == "sparse" else None
    w0 = _uniform(N_IN, N_OUT) if present is None else _uniform(N_IN, N_OUT) * present
    weight = tf.Weight(
        "w",
        w0.clone(),
        range=[-5.0, 5.0],
        learning_rule=RULES[rule],
        nu=NU,
        sparse=stored == "sparse",
        average_update=int(averaged),  # the mean of one update is that update
    )
    conn = _connection(weight, batch=batch)
    reference = RuleReference(
        dense(N_IN, N_OUT), w0, rule, NU, -5.0, 5.0, reduction="sum", stored=present
    )
    full = reward.expand(batch, N_IN, N_OUT)
    for activity in _activity(6, batch):
        _learn(conn, activity, reward=reward)
        want = reference.step(*activity, reward=full)
        torch.testing.assert_close(conn.w.to_dense().double(), want, rtol=0, atol=2e-6)
    assert (conn.w.to_dense() - w0).abs().max() > 2e-4


@pytest.mark.parametrize("batch, rewards", [(1, 3), (3, 2), (2, 4)])
@pytest.mark.parametrize("reduction", [None, torch.mean])
@pytest.mark.parametrize("averaged", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("size", [(1, 1), (1, N_OUT), (N_IN, N_OUT)])
@pytest.mark.parametrize("rule", REWARD_RULES)
def test_rewards_for_another_number_of_samples_are_refused(
    rule, size, sparse, averaged, reduction, batch, rewards
):
    """Caught: no check, which adds up three rewards for one sample; a check only of
    rewards with one number per sample.
    """
    options = {"reduction": reduction, "average_update": int(averaged)}
    options.update(learning_rule=RULES[rule], nu=NU, sparse=sparse)
    weight = tf.Weight("w", WEIGHTS.clone(), **options)
    conn = _connection(weight, batch=batch)
    with pytest.raises(ValueError, match=f"rewards for {rewards} samples"):
        for activity in _activity(3, batch):
            _learn(conn, activity, reward=torch.ones(rewards, *size))


@pytest.mark.parametrize("averaged", [False, True])
def test_reward_in_double_precision(averaged):
    """``torch.from_numpy(np.array([0.3]))``: the products are made in double precision
    and rounded once, as before.

    Caught: the reward rounded first.
    """
    f = tf.Weight(
        "w",
        _uniform(N_IN, N_OUT),
        range=[-5.0, 5.0],
        learning_rule=M.MSTDP,
        nu=NU,
        average_update=int(averaged),
    )
    conn, reward = _connection(f), torch.from_numpy(np.array([0.3]))
    rate, moved = torch.tensor(NU[0]), 0
    for activity in _activity(20):
        e, w = f.learning_rule.eligibility, conn.w.clone()
        _learn(conn, activity, reward=reward)
        if e is not None:
            change = (
                (reward * e)[0].float() * rate if averaged else rate * reward * e[0]
            )
            assert torch.equal(conn.w, w.add_(change))
            moved += 1
    assert moved == 19


@pytest.mark.parametrize("rule", ["PostPre", "Hebbian", "MSTDP"])
def test_few_stored_weights(rule):
    """Below about 5% stored, each sample's numbers are read by themselves, without a
    matrix of all pairs.

    Caught: a full matrix also then; the samples averaged.
    """
    n, m, batch = 40, 30, 4
    w0 = _uniform(n, m) * (_uniform(n, m, seed=9) < 0.03)
    conns = [
        _connection(
            tf.Weight("w", w0.clone(), learning_rule=RULES[rule], nu=NU, sparse=sparse),
            layers=_layers(batch, n, m),
        )
        for sparse in (True, False)
    ]
    size = 0
    for t in range(5):
        pre, post = (_uniform(batch, k, seed=t) for k in (n, m))
        for conn in conns:
            with LargestResult() as watch:
                _learn(conn, (pre < 0.4, post < 0.4, pre, post), reward=0.6)
            size = max(size, watch.size) if conn is conns[0] else size
    sparse, full = (conn.w.to_dense() for conn in conns)
    torch.testing.assert_close(sparse[w0 != 0], full[w0 != 0])
    assert not torch.allclose(sparse[w0 != 0], w0[w0 != 0])
    assert size < n * m


# --- The shapes themselves ------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_corr_is_the_gradient_of_apply(seed):
    """What a rule gets for each weight is what that weight adds to the output, and the
    shortcuts of the dense shape agree with it.

    Caught: source and target swapped in ``corr``; a reward per sample on the wrong side.
    """
    rng = random.Random(seed)
    n_in, n_out, batch = (rng.randint(1, 6) for _ in range(3))
    shape = Dense()
    shape.bind(Input(n=n_in), LIFNodes(n=n_out))
    a, b, c, d = (
        _uniform(batch, n, seed=10 * seed + i, low=-1.0)
        for i, n in enumerate((n_in, n_out, n_in, n_out))
    )
    w = _uniform(batch, n_in, n_out, seed=seed).requires_grad_()
    (shape.apply(a, w) * b).sum().backward()
    torch.testing.assert_close(shape.corr(a, b), w.grad)

    stored = tuple((_uniform(n_in, n_out, seed=seed) < 0.6).nonzero().t())
    every = shape.corr(a, b)
    torch.testing.assert_close(
        shape.corr_sum(a, b, torch.sum, stored), every.sum(0)[stored]
    )
    rate, reward = torch.tensor(0.3), _uniform(batch, 1, 1, seed=seed + 50, low=-1.0)
    start = _uniform(n_in, n_out, seed=seed + 60)
    for r in (0.7, torch.tensor(0.7), reward):
        got = start.clone()
        shape.add_rewarded_(got, (a, b, c, d), rate, r, torch.sum)
        want = start + (rate * r * (shape.corr(a, b) + shape.corr(c, d))).sum(0)
        torch.testing.assert_close(got, want)


def _by_hand(conn_features, s, mean_field):
    """Output of a pipeline from its recurrence, for each sample in double precision:
    ``A <- a * A``, ``B <- a * B + b``."""
    out = []
    for i, spikes in enumerate(s.double()):
        a = torch.ones(N_IN, N_OUT).double()
        b, bias = torch.zeros(N_IN, N_OUT).double(), torch.zeros(N_OUT).double()
        for kind, value in conn_features:
            v = value.to_dense().double()
            v = v[i if len(v) > 1 else 0] if v.dim() == 3 else v
            if kind == "mul":
                a, b = a * v, b * v
            elif v.dim() == 1:
                bias = bias + v
            else:
                b = b + v if kind == "add" else b - v
        if mean_field:
            spikes = torch.full_like(spikes, spikes.mean())
        out.append(dense(N_IN, N_OUT).output(spikes[None], a)[0] + b.sum(0) + bias)
    return torch.stack(out)


@pytest.mark.parametrize("seed", range(24))
def test_any_pipeline_matches_its_recurrence(seed):
    """Up to five features in any order, with one value for the batch or one per sample,
    dense or sparse; in half of the cases with a ``MeanField`` at any place. Spikes are
    the same in the cached step.

    Caught: an offset that is not multiplied by a later factor; the mean over the batch;
    a bias per target counted once per source.
    """
    rng = random.Random(seed)
    batch = rng.choice([1, 3])
    pipeline, by_hand = [], []
    kinds = ["Weight", "Mask", "Intensity", "Bias", "Degradation"]
    for i, kind in enumerate(rng.choices(kinds, k=rng.randint(1, 4))):
        copies = (batch,) if rng.random() < 0.3 else ()
        value = _uniform(*copies, N_IN, N_OUT, seed=100 * seed + i)
        sparse = kind == "Weight" and rng.random() < 0.4
        if sparse:
            value = value * (value > 0.4)
        if kind == "Mask":
            value = value > 0.3
        cls = getattr(tf, kind)
        extra = {"sparse": True} if sparse else {}
        pipeline.append(cls(f"f{i}", value.clone(), **extra))
        by_hand.append(({"add": "add", "sub": "sub"}.get(cls.op, "mul"), value))
    if rng.random() < 0.5:
        bias = _uniform(N_OUT, seed=seed)
        pipeline.append(tf.Bias("per target", bias.clone()))
        by_hand.append(("add", bias))
    mean_field = rng.random() < 0.5
    if mean_field:
        pipeline.insert(rng.randint(0, len(pipeline)), tf.MeanField())
    conn = _connection(*pipeline, batch=batch)
    s = _uniform(batch, N_IN, seed=seed + 1) < 0.5
    want = _by_hand(by_hand, s, mean_field).float()
    for _ in range(2):
        torch.testing.assert_close(conn.compute(s), want)


def test_one_row_of_offsets_counts_once_per_target():
    """What a user's additive feature returns as ``[1, target.n]`` is a finished offset;
    as ``[target.n]`` it is the value of every synapse. Both as before 0.4.0.

    Caught: the row counted once per source neuron.
    """

    class Offset(tf.AbstractFeature):
        op = "add"

        def __init__(self, name, value):
            super().__init__(name, value)

        def compute(self, s):
            return self.value

    row, s = _uniform(1, N_OUT), torch.zeros(1, N_IN)
    for value, times in ((row, 1), (row[0], N_IN), (row.repeat(N_IN, 1), N_IN)):
        conn = _connection(tf.Weight("w", WEIGHTS), Offset("b", value))
        torch.testing.assert_close(conn.compute(s), times * row)


def test_meanfield_feature_is_the_mean_spike_through_every_weight():
    """``out[b, j] = mean(s[b]) * sum_i W[i, j]``, and rules still read the real spikes.

    Caught: the first version of this feature, whose output also grew with the number of
    spikes.
    """
    w0 = _uniform(N_IN, N_OUT)
    weight = tf.Weight("w", w0.clone(), learning_rule=M.PostPre, nu=NU)
    conn = _connection(tf.MeanField(), weight, batch=2)
    s = torch.zeros(2, N_IN)
    s[0, :3] = 1  # the second sample is silent
    want = torch.stack([3 / N_IN * w0.sum(0), torch.zeros(N_OUT)])
    torch.testing.assert_close(conn.compute(s), want)

    plain = tf.Weight("w", w0.clone(), learning_rule=M.PostPre, nu=NU)
    other = _connection(plain, batch=2)
    for activity in _activity(3, batch=2):
        _learn(conn, activity)
        _learn(other, activity)
    assert torch.equal(weight.value, plain.value)


@pytest.mark.parametrize("shape", [(6,), (2, 3)])
def test_mean_shape(shape):
    """One weight per target, or one for all, with every feature the shape allows.

    Caught: the mean over the batch; the target layer's shape lost.
    """
    source, target = Input(shape=(2, 4)), LIFNodes(shape=shape)
    s = (_uniform(3, 2, 4) < 0.5).float()
    mean = s.flatten(1).mean(1).view(-1, *[1] * len(shape))
    w, b, factor = (_uniform(*shape, seed=i) for i in range(3))
    pipeline = [tf.Weight("w", w), tf.Bias("b", b), tf.Intensity("i", factor)]
    conn = MulticompartmentConnection(source, target, "cpu", pipeline, topology=Mean())
    torch.testing.assert_close(conn.compute(s), mean * w * factor + b * factor)

    shared = MulticompartmentConnection(
        source, target, "cpu", [tf.Weight("w", 0.5)], topology=Mean(shared=True)
    )
    torch.testing.assert_close(shared.compute(s), (mean * 0.5).expand(3, *shape))
    shared.norm = 12.0  # counted once per target
    shared.normalize()
    torch.testing.assert_close(shared.w, torch.tensor(12.0 / target.n))


ANN = [torch.rand(4, 3), torch.rand(1, 4)]
WEIGHTS = torch.ones(N_IN, N_OUT)
REFUSED = {
    "rule on mean field": (
        lambda: [tf.Weight("f", torch.ones(N_OUT), learning_rule=M.PostPre)],
        Mean,
        "no learning rule",
    ),
    "MeanField on mean field": (lambda: [tf.MeanField("f")], Mean, "already"),
    "sparse mean field": (
        lambda: [tf.Weight("f", torch.ones(N_OUT), sparse=True)],
        Mean,
        "only Dense",
    ),
    "signs on mean field": (
        lambda: [tf.Weight("f", torch.ones(N_OUT), enforce_polarity=True)],
        Mean,
        "no source neuron",
    ),
    "adaptation on mean field": (
        lambda: [
            tf.AdaptationBaseSynapsHistory("f", torch.ones(N_OUT), ann_values=ANN)
        ],
        Mean,
        "one value per pair",
    ),
    "Updating on mean field": (
        lambda: [
            w := tf.Weight("w", torch.ones(N_OUT)),
            tf.Updating("f", w),
        ],
        Mean,
        "nothing to run",
    ),
    "signs on sparse": (
        lambda: [tf.Weight("f", WEIGHTS, sparse=True, enforce_polarity=True)],
        Dense,
        "sparse",
    ),
    "wrong shape": (lambda: [tf.Weight("f", torch.ones(3, 2))], Dense, "needs"),
    "norm of a wrong shape": (
        lambda: [tf.Weight("f", WEIGHTS, norm=torch.ones(3))],
        Dense,
        "norm",
    ),
    "factor after a bias per target": (
        lambda: [tf.Bias("b", torch.ones(N_OUT)), tf.Weight("f", WEIGHTS)],
        Dense,
        "multiply",
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_what_a_shape_refuses(case):
    """A feature that has no meaning on a shape is an error when it is built, and the
    message names the feature."""
    pipeline, shape, why = REFUSED[case]
    with pytest.raises((ValueError, AssertionError), match=why) as error:
        _connection(*pipeline(), topology=shape())
    assert "'f'" in str(error.value) or case == "signs on sparse"


def test_a_shape_belongs_to_one_connection():
    shape = Dense()
    _connection(tf.Weight("w", WEIGHTS), topology=shape)
    with pytest.raises(ValueError, match="one connection"):
        _connection(tf.Weight("w", WEIGHTS), topology=shape)


class LargestResult(TorchDispatchMode):
    """How many numbers the largest tensor that any operation returned has in memory."""

    size = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            x = out._values() if out.is_sparse else out
            self.size = max(self.size, x.untyped_storage().nbytes() // x.element_size())
        return out


def test_sparse_weight_too_large_to_write_out(monkeypatch):
    """Above ``LARGEST_DENSE`` pairs no tensor of the full size is made, by a step, by a
    rule or by ``norm``, and nothing else changes.

    Caught: making the weights dense anyway; the update as one full matrix product.
    """
    from bindsnet.network.shapes import dense as module

    n_in, n_out, batch = 40, 30, 3
    w0 = _uniform(n_in, n_out) * (_uniform(n_in, n_out, seed=5) < 0.1)
    runs, largest = [], []
    for limit in (module.LARGEST_DENSE, 1):
        monkeypatch.setattr(module, "LARGEST_DENSE", limit)
        weight = tf.Weight(
            "w", w0.clone(), sparse=True, learning_rule=M.PostPre, nu=NU, norm=2.0
        )
        conn = _connection(weight, layers=_layers(batch, n_in, n_out))
        outputs = []
        with LargestResult() as watch:
            for t in range(4):
                s, x = (_uniform(batch, n_in, seed=t + k) for k in (0, 9))
                y = _uniform(batch, n_out, seed=t)
                outputs.append(conn.compute(s < 0.3))
                _learn(conn, (s < 0.3, y < 0.3, x, y))
            conn.normalize()
        runs.append((*outputs, weight.entries.clone()))
        largest.append(watch.size)
    assert largest[0] >= n_in * n_out > largest[1]
    for a, b in zip(*runs, strict=True):
        torch.testing.assert_close(a, b)


BIG = (100, 80)
ROW = torch.arange(BIG[0]).view(-1, 1) == 7


def _sparse(*shape, seed=0, dtype=torch.float32):
    """Weights in 2% of the places: ten in the same one, and one of 0."""
    g = torch.Generator().manual_seed(seed)
    n = int(np.prod(shape)) // 50
    places = torch.stack([torch.randint(size, (n,), generator=g) for size in shape])
    places[:, 1:10] = places[:, :1]
    values = torch.rand(n, generator=g).to(dtype)
    values[10] = 0
    return torch.sparse_coo_tensor(places, values, shape)


LIMITLESS = {"wmin": -torch.inf, "wmax": torch.inf}
GIVEN = {
    "plain": lambda: (_sparse(*BIG), {}),
    "float16": lambda: (_sparse(*BIG, dtype=torch.float16), {}),
    "rounded to float16": lambda: (_sparse(*BIG) * 1e-7, {"w_dtype": torch.float16}),
    "one per sample": lambda: (_sparse(3, *BIG), {}),
    "whole rows": lambda: (
        (_uniform(*BIG) * (_uniform(BIG[0], 1, seed=1) < 0.1)).to_sparse(1),
        {},
    ),
    "limits": lambda: (_sparse(*BIG), {"wmin": -1.0, "wmax": 0.5}),
    "limits per neuron": lambda: (
        _sparse(*BIG),
        {"wmin": -_uniform(BIG[0], 1), "wmax": _uniform(1, BIG[1])},
    ),
    "a full row above 0": lambda: (
        torch.where(ROW, _uniform(*BIG) + 0.1, _sparse(*BIG).to_dense()).to_sparse(),
        {"wmin": 0.3 * ROW},
    ),
    "norm, b and a rule": lambda: (
        _sparse(*BIG),
        {"norm": 2.0, "b": torch.ones(BIG[1]), "update_rule": M.MSTDPET, "nu": NU},
    ),
}


@pytest.mark.parametrize("case", GIVEN)
def test_building_does_not_write_out_a_sparse_matrix(case):
    """Whatever its size. The weights are those of the full matrix, bit for bit, and the
    matrix of the user stays as it was.

    Caught: the full matrix made by the connection, by the feature or to check the
    limits; ``coalesce``, which adds up ten numbers of one place in another order; a
    stored 0 kept, also one that the change of type made; the limit of another place.
    """
    w, options = GIVEN[case]()
    before, full = w.clone(), w.to_dense()
    with LargestResult() as watch:
        conn = MCC_SparseConnection(*_layers(3, *BIG), w=w, **options)
    assert watch.size < BIG[0] * BIG[1]
    values = [conn._weight.value]
    if not options:
        values.append(tf.Weight("w", w, sparse=True).value)
    low, high = (torch.as_tensor(options.get(k, v)) for k, v in LIMITLESS.items())
    want = full.clamp(low, high).to(options.get("w_dtype", torch.float32))
    want = want.view(-1, *BIG).to_sparse()
    assert want._nnz()
    for a, b in ((w, before), *((value, want) for value in values)):
        assert a.is_coalesced() == b.is_coalesced()
        assert torch.equal(a._indices(), b._indices())
        assert torch.equal(a._values(), b._values())


SPARSE_RULES = {
    **RULES,
    "none": None,
    "WeightDependentPostPre": M.WeightDependentPostPre,
    "Rmax": M.Rmax,
}


def _large_network(rule, batch, device, seed=0):
    source = Input(BIG[0], traces=True, traces_additive=True, tc_trace=20.0)
    if rule == "Rmax":
        target = SRM0Nodes(BIG[1], tc_decay=20.0)
    else:
        target = LIFNodes(BIG[1], traces=True, thresh=-62.0)
    learning = {"update_rule": SPARSE_RULES[rule], "nu": NU, "weight_decay": 1e-2}
    conn = MCC_SparseConnection(
        source,
        target,
        w=_sparse(*BIG, seed=seed),
        b=_uniform(BIG[1]),
        wmin=-_uniform(BIG[0], 1),
        wmax=1 + _uniform(1, BIG[1]),
        norm=2.0,
        **(learning if rule != "none" else {}),
    )
    net = Network(batch_size=batch)
    net.add_layer(source, "X")
    net.add_layer(target, "Y")
    net.add_connection(conn, "X", "Y")
    return net.to(device)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule", SPARSE_RULES)
def test_life_of_a_large_sparse_connection(rule, batch, device, monkeypatch, tmp_path):
    """Above ``LARGEST_DENSE`` pairs, nothing that is done with a connection makes a
    full matrix, and the results are those of a small one.

    Caught: the full matrix with a bias, in the product with the spikes, or to check the
    limits.
    """
    from bindsnet.network.shapes import dense as module

    s = (_uniform(5, batch, BIG[0]) < 0.2).to(device)
    runs, largest = [], []
    for limit in (module.LARGEST_DENSE, 1):
        monkeypatch.setattr(module, "LARGEST_DENSE", limit)
        torch.manual_seed(0)  # the nodes of Rmax draw their spikes
        with LargestResult() as watch:
            first = _large_network(rule, batch, device)
            first.run({"X": s}, time=5, reward=0.5)
            first.save(tmp_path / "net.pt")
            other = _large_network(rule, batch, device, seed=1)
            other.load_state_dict(first.state_dict())
            nets = [first, other, copy.deepcopy(first)]
            nets.append(load(tmp_path / "net.pt", weights_only=False).to(device))
            for net in nets:
                torch.manual_seed(0)
                conn = net.connections["X", "Y"]
                conn.w = conn.w * 0.5
                net.run({"X": s}, time=5, reward=0.5)
                net.reset_state_variables()
                net.run({"X": s}, time=5, reward=0.5)
                runs.append((net.layers["Y"].v, net.layers["Y"].s, conn.w.values()))
        largest.append(watch.size)
    assert largest[0] >= BIG[0] * BIG[1] > largest[1]
    for run in runs[1:]:
        for a, b in zip(run, runs[0], strict=True):
            torch.testing.assert_close(a, b)
    assert runs[0][1].any() or rule == "Rmax"


def _large_weight(**options):
    return tf.Weight("w", _sparse(*BIG), sparse=True, **options)


LARGE_PIPELINES = {
    "one factor": lambda n: [_large_weight(), tf.Intensity("f", torch.tensor(0.5))],
    "a factor per target": lambda n: [
        _large_weight(),
        tf.Weight("f", _uniform(BIG[1])),
    ],
    "two sparse weights": lambda n: [
        _large_weight(),
        tf.Weight("f", _sparse(*BIG), sparse=True),
    ],
    "mask": lambda n: [
        _large_weight(),
        tf.Mask("f", _sparse(*BIG, seed=50).bool(), sparse=True),
    ],
    "bias per synapse": lambda n: [
        _large_weight(),
        tf.Bias("f", _sparse(*BIG, seed=3), sparse=True),
        tf.Weight("g", _sparse(*BIG), sparse=True),
    ],
    "probability": lambda n: [
        tf.Probability("f", _sparse(*BIG) * 0.1, sparse=True, batch_size=n),
        _large_weight(),
    ],
    "mean field": lambda n: [
        _large_weight(),
        tf.MeanField("f"),
        tf.Bias("b", _uniform(BIG[1])),
    ],
    "one matrix per sample": lambda n: [
        tf.Weight("w", _sparse(n, *BIG), sparse=True, learning_rule=M.PostPre, nu=NU),
        tf.Weight("f", _sparse(*BIG), sparse=True),
    ],
    "norm at every step": lambda n: [
        _large_weight(
            norm=2.0, norm_frequency="time step", learning_rule=M.PostPre, nu=NU
        )
    ],
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("case", LARGE_PIPELINES)
def test_large_sparse_pipelines(case, batch, device, monkeypatch):
    """The same with a second feature, and with one matrix per sample.

    Caught: the full matrix with a second feature; a mask, or the zeros of a mean field,
    made full; a sparse matrix that is not spread over the samples (an error).
    """
    from bindsnet.network.shapes import dense as module

    s = _uniform(5, batch, BIG[0]).to(device) < 0.3
    runs, largest = [], []
    for limit in (module.LARGEST_DENSE, 1):
        monkeypatch.setattr(module, "LARGEST_DENSE", limit)
        torch.manual_seed(0)
        with LargestResult() as watch:
            layers = _layers(batch, *BIG)
            conn = _connection(*LARGE_PIPELINES[case](batch), layers=layers)
            net = Network(batch_size=batch)
            net.add_layer(layers[0], "X")
            net.add_layer(layers[1], "Y")
            net.add_connection(conn, "X", "Y")
            net.to(device).run({"X": s}, time=5)
            runs.append((layers[1].v, layers[1].s, conn.compute(s[0].float())))
        largest.append(watch.size)
    assert largest[0] >= BIG[0] * BIG[1] > largest[1]
    assert runs[0][2].any()
    for a, b in zip(*runs, strict=True):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("equal", [True, False])
def test_large_file_with_a_sparse_matrix_per_sample(equal, monkeypatch):
    """Up to 0.3.5 a sparse value was saved once per sample. Equal copies, up to their
    rounding, become one.

    Caught: the copies compared as full matrices; the first one taken for all; the
    copies compared only where the first one stores a number.
    """
    from bindsnet.network.shapes import dense as module

    monkeypatch.setattr(module, "LARGEST_DENSE", 1)
    conn = MCC_SparseConnection(*_layers(3, *BIG), w=_sparse(*BIG))
    first = _sparse(*BIG, seed=2)
    second = first * (1 + 1e-7) if equal else _sparse(*BIG, seed=3)
    state = {"feature.w": torch.stack([first, second, first])}
    with LargestResult() as watch:
        conn.load_state_dict(state, strict=False)
    assert watch.size < BIG[0] * BIG[1]
    want = first if equal else state["feature.w"]
    assert torch.equal(conn.w.to_dense(), want.to_dense())


def test_large_file_with_limits_of_another_form(monkeypatch):
    """One limit per source neuron in the file, and one per target in the connection.

    Caught: the limits compared for every pair of neurons.
    """
    from bindsnet.network.shapes import dense as module

    monkeypatch.setattr(module, "LARGEST_DENSE", 1)
    low, rule = -_uniform(BIG[0], 1), {"update_rule": M.PostPre, "nu": NU}
    saved, conn = (
        MCC_SparseConnection(*_layers(1, *BIG), w=_sparse(*BIG), wmin=wmin, **rule)
        for wmin in (low, -_uniform(1, BIG[1]))
    )
    with LargestResult() as watch, pytest.warns(UserWarning, match="other limits"):
        conn.load_state_dict(saved.state_dict())
    assert watch.size < BIG[0] * BIG[1]
    assert torch.equal(conn.wmin, low)


LARGE_REFUSED = {
    "one number for every pair": (
        lambda: [_large_weight(), tf.Weight("f", 0.5)],
        "'f'.*sparse matrix",
    ),
    "random weights": (lambda: [tf.Weight("f", sparse=True)], "'f'.*sparse matrix"),
    "random mask": (lambda: [_large_weight(), tf.Mask("f")], "'f'.*sparse matrix"),
    "full and sparse terms": (
        lambda: [
            _large_weight(),
            tf.Bias("b", _sparse(*BIG), sparse=True),
            tf.Bias("f", _uniform(*BIG)),
        ],
        "'f'.*all sparse",
    ),
    "no weights": (
        lambda: [tf.Bias("f", _sparse(*BIG), sparse=True)],
        "which synapses",
    ),
    "a rate per weight": (
        lambda: [
            tf.Weight(
                "f",
                _sparse(*BIG),
                sparse=True,
                learning_rule=M.PostPre,
                nu=(_uniform(BIG[0], 1), _uniform(1, BIG[1])),
            )
        ],
        "'f'.*one per source",
    ),
}


@pytest.mark.parametrize("case", LARGE_REFUSED)
def test_what_a_large_sparse_connection_refuses(case, monkeypatch):
    """What would need the full matrix is an error that names the feature. A smaller
    connection takes it.

    Caught: each of these errors left out.
    """
    from bindsnet.network.shapes import dense as module

    pipeline, why = LARGE_REFUSED[case]
    s = _uniform(1, BIG[0]) < 0.3
    _connection(*pipeline(), layers=_layers(1, *BIG)).compute(s)
    monkeypatch.setattr(module, "LARGEST_DENSE", 1)
    with LargestResult() as watch, pytest.raises(ValueError, match=why):
        _connection(*pipeline(), layers=_layers(1, *BIG)).compute(s)
    assert watch.size < BIG[0] * BIG[1] or case == "full and sparse terms"


def test_a_large_sparse_weight_has_to_name_its_synapses(monkeypatch):
    """Not given, of another size, or with limits that give a weight to every missing
    synapse: each is an error, made without the full matrix.

    Caught: random weights drawn for every pair; each of the other checks left out.
    """
    from bindsnet.network.shapes import dense as module

    monkeypatch.setattr(module, "LARGEST_DENSE", 1)
    layers = _layers(1, *BIG)
    for options, why in (
        ({}, "'w'.*sparse matrix"),
        ({"w": _sparse(*BIG[::-1])}, "w of shape .* does not fit"),
        ({"w": _sparse(*BIG), "wmin": 0.1}, "store in w every synapse"),
        ({"w": _sparse(*BIG), "wmax": -_uniform(1, 80)}, "store in w every synapse"),
    ):
        with LargestResult() as watch, pytest.raises(ValueError, match=why):
            MCC_SparseConnection(*layers, **options)
        assert watch.size < BIG[0] * BIG[1]
    with pytest.raises(AssertionError, match="not stored is 0, not in"):
        _connection(_large_weight(range=[0.1, 9.0]), layers=layers)


def test_a_large_sparse_weight_refuses_a_gradient(monkeypatch):
    """Torch computes it as a full matrix. Without a gradient the same weight runs.

    Caught: no error, and no gradient either.
    """
    from bindsnet.network.shapes import dense as module

    monkeypatch.setattr(module, "LARGEST_DENSE", 1)
    conn = _connection(_large_weight(), layers=_layers(1, *BIG))
    conn.pipeline[0].value.requires_grad_(True)
    s = _uniform(1, BIG[0]) < 0.3
    with pytest.raises(ValueError, match="'w'.*gradient"):
        conn.compute(s)
    with torch.no_grad():
        assert conn.compute(s).any()


LIMITED_MEMORY = """
import resource, torch
from bindsnet.learning.MCC_learning import PostPre
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_SparseConnection

n, stored, extra = 100_000, 100_000, 2**30
used = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
resource.setrlimit(resource.RLIMIT_AS, (used + extra, used + extra))
torch.set_num_threads(1)
w = torch.sparse_coo_tensor(torch.randint(n, (2, stored)), torch.rand(stored), (n, n))
net = Network(batch_size=2)
net.add_layer(Input(n, traces=True), "X")
net.add_layer(LIFNodes(n, traces=True), "Y")
learning = dict(update_rule=PostPre, nu=(1e-4, 1e-2), wmin=0, wmax=1, norm=1.0)
layers = net.layers["X"], net.layers["Y"]
conn = MCC_SparseConnection(*layers, w=w, b=torch.zeros(n), **learning)
net.add_connection(conn, "X", "Y")
net.run({"X": torch.rand(3, 2, n) < 0.05}, time=3)
net.load_state_dict(net.state_dict())
"""


@pytest.mark.skipif(sys.platform != "linux", reason="limits the memory with Linux")
def test_a_sparse_connection_of_100_000_neurons():
    """With 1 GiB of memory, where the full matrix needs 37. The tests above see what
    torch returns, this one also what it uses in between.

    Caught: the full matrix made by the connection or by the feature, or for the product
    with the spikes; the matrix kept sparse only without a bias.
    """
    run = subprocess.run(
        [sys.executable, "-c", LIMITED_MEMORY],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("rule", RULES)
def test_rule_built_by_hand(rule):
    """On a tensor of its own, without a feature: the same steps as through a feature.

    Caught: no limits (an error) for a value without a feature.
    """
    w0 = _uniform(N_IN, N_OUT)
    f = tf.Weight("w", w0.clone(), range=[0, 1], learning_rule=RULES[rule], nu=NU)
    conn, plain = _connection(f), _connection(tf.Weight("w", w0.clone()))
    value = w0.clone()
    made = RULES[rule](connection=plain, feature_value=value, range=[0, 1], nu=NU)
    kw = {"reward": 0.6} if rule in REWARD_RULES else {}
    for activity in _activity(4):
        _learn(conn, activity, **kw)
        _learn(plain, activity)  # no rule there: it only sets the layers
        made.update(**kw)
        assert torch.equal(value, conn.w)
    assert not torch.equal(value, w0)

    value = _uniform(N_IN, N_OUT, low=-1.0)
    signs = value.sum(1) >= 0
    made = RULES[rule](plain, value, range=[-1, 1], nu=NU, enforce_polarity=True)
    made.update(reward=0.6)
    assert value[signs].min() >= 0 >= value[~signs].max()


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
def test_mstdp_on_weights_of_another_type(dtype, batch):
    """The update is made in float32 and rounded once, into the type of the weights:
    ``w += (nu * reward) * (P+ s_post + s_pre P-)``, as before 0.4.0.

    Caught: the reward multiplied in another order; the rate in the type of the weights.
    """
    w0 = _uniform(N_IN, N_OUT).to(dtype)
    f = tf.Weight("w", w0.clone(), value_dtype=dtype, learning_rule=M.MSTDP, nu=NU)
    conn = _connection(f, batch=batch)
    want, decay = w0.clone(), torch.exp(torch.tensor(-1 / 20.0))
    p_plus, p_minus = torch.zeros(batch, N_IN), torch.zeros(batch, N_OUT)
    s_pre, s_post = p_plus, p_minus
    reward = torch.tensor(0.73)
    for activity in _activity(12, batch=batch):
        _learn(conn, activity, reward=reward)
        change = p_plus.t() @ s_post + s_pre.t() @ p_minus
        want += (torch.tensor(NU[0]) * reward) * change
        s_pre, s_post = activity[0].float(), activity[1].float()
        p_plus, p_minus = p_plus * decay + s_pre, p_minus * decay - s_post
        if batch == 1:
            assert torch.equal(conn.w, want)
        else:
            torch.testing.assert_close(conn.w, want)
    assert conn.w.dtype == dtype and not torch.equal(want, w0)


REWARD_FORMS = {
    "number": (0.6, {}),
    "tensor": (torch.tensor(0.6), {}),
    "per sample": (_uniform(16, 1, 1), {}),
    "averaged": (0.6, {"average_update": 2}),
    "averaged, per sample": (_uniform(16, 1, 1), {"average_update": 2}),
    "float64": (0.6, {"value_dtype": torch.float64}),
}


def test_averaging_that_starts_in_inference_mode():
    """The buffer outlives that mode. Caught: a buffer that belongs to it."""
    conns = [
        _connection(
            tf.Weight(
                "w", WEIGHTS.clone(), learning_rule=M.PostPre, nu=NU, average_update=2
            )
        )
        for _ in range(2)
    ]
    first, second = _activity(2)
    with torch.inference_mode():
        _learn(conns[0], first)
    _learn(conns[1], first)
    for conn in conns:
        _learn(conn, second)
    assert torch.equal(conns[0].w, conns[1].w)
    assert not torch.equal(conns[0].w, WEIGHTS)


@pytest.mark.parametrize("continues", [False, True])
@pytest.mark.parametrize("rule", ["PostPre", *REWARD_RULES])
def test_averaging_with_weights_per_sample(rule, continues):
    """The batch changes the weights of every sample alike, so equal ones stay equal to
    the weights that a batch shares, from the first step and after a reset.

    Caught: an empty first step in the form of the value, which starts the buffer again
    at the second.
    """
    opts = dict(learning_rule=RULES[rule], nu=NU, average_update=3)
    opts["continues_update"] = continues
    shared = _connection(tf.Weight("w", WEIGHTS.clone(), **opts), batch=2)
    each = _connection(tf.Weight("w", WEIGHTS.repeat(2, 1, 1), **opts), batch=2)
    for t, activity in enumerate(_activity(8, batch=2)):
        for conn in (shared, each):
            if t == 4:
                conn.reset_state_variables()
            _learn(conn, activity, reward=0.6)
        assert torch.equal(each.w, shared.w.expand_as(each.w)), t
    assert not torch.equal(shared.w, WEIGHTS)


@pytest.mark.parametrize("rule", REWARD_RULES)
def test_time_constants_and_traces_replaced_by_hand(rule):
    """One time constant per neuron, or a plain number, given after a step; and a trace
    started again with None, for either side.

    Caught: comparing the constants as numbers; not looking at them; refusing a plain
    number; looking at one of the traces only.
    """

    def build():
        f = tf.Weight("w", WEIGHTS.clone(), learning_rule=RULES[rule], nu=NU)
        return _connection(f)

    a, b = build(), build()
    steps = _activity(12)
    for t, activity in enumerate(steps):
        if t == 4:
            a.update_rule.tc_plus = torch.full((N_IN,), 3.0)
            b.update_rule.tc_plus = 3.0
            if rule == "MSTDPET":
                a.update_rule.tc_e_trace = torch.tensor(30)
                b.update_rule.tc_e_trace = 30.0
            want = b.update_rule.p_plus * np.exp(-1 / 3) + activity[0]
        if t == 8:
            for conn in (a, b):
                p = conn.update_rule
                if rule == "MSTDPET":  # it starts all of its traces together
                    p.p_plus = None if conn is a else p.p_plus
                    p.eligibility_trace = None if conn is b else p.eligibility_trace
                else:
                    p.p_plus = None if conn is a else p.p_plus.zero_()
                    p.p_minus = None if conn is a else p.p_minus.zero_()
        for conn in (a, b):
            _learn(conn, activity, reward=0.6)
        if t == 4:
            torch.testing.assert_close(b.update_rule.p_plus, want)
        assert torch.equal(a.w, b.w), t
        assert torch.equal(a.update_rule.p_minus, b.update_rule.p_minus), t
    assert not torch.equal(a.w, WEIGHTS)


@pytest.mark.parametrize("change", ["fill_", "*="])
@pytest.mark.parametrize("rule", REWARD_RULES)
def test_time_constants_changed_in_place(rule, change):
    """The same as a new tensor.

    Caught: decays kept while the tensors are the same.
    """
    out = []
    for in_place in (False, True):
        conn = _connection(
            tf.Weight("w", _uniform(N_IN, N_OUT), learning_rule=RULES[rule], nu=NU)
        )
        r = conn.pipeline[0].learning_rule
        for t, activity in enumerate(_activity(6)):
            if t == 3:
                for name in ("tc_plus", "tc_minus", "tc_e_trace"):
                    tc = getattr(r, name, None)
                    if tc is None:
                        continue
                    if not in_place:
                        setattr(r, name, tc * 0.1)
                    elif change == "fill_":
                        tc.fill_(tc.item() * 0.1)
                    else:
                        tc *= 0.1
            _learn(conn, activity, reward=0.7)
        out.append(conn.w)
    assert torch.equal(*out)


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("rule", RULES)
def test_learning_from_activity_with_a_gradient(rule, sparse, batch):
    """The same weights as without one.

    Caught: a call of torch that refuses it.
    """
    out = []
    for gradient in (False, True):
        for reduction in (None, torch.mean):
            f = tf.Weight(
                "w",
                _uniform(N_IN, N_OUT),
                range=[0.0, 1.0],
                learning_rule=RULES[rule],
                nu=NU,
                sparse=sparse,
                reduction=reduction,
            )
            conn = _connection(f, batch=batch)
            for activity in _activity(5, batch):
                s, *others = activity
                s = s.float().requires_grad_(gradient)
                _learn(conn, (s, *others), reward=0.7)
            out.append(conn.w.detach().to_dense())
    for plain, other in zip(out[:2], out[2:]):
        torch.testing.assert_close(other, plain, rtol=0, atol=1e-6 if batch > 1 else 0)


@pytest.mark.parametrize("form", REWARD_FORMS)
def test_mstdp_makes_no_matrix_per_sample(form):
    """The batch is summed by the matrix product itself: 16 matrices of the size of the
    weights took most of the time of a step.

    Caught: the eligibility of each sample made first, with averaging or for float64.
    """
    reward, options = REWARD_FORMS[form]
    dtype = options.get("value_dtype", torch.float32)
    f = tf.Weight(
        "w", _uniform(40, 30).to(dtype), learning_rule=M.MSTDP, nu=NU, **options
    )
    conn = _connection(f, layers=_layers(16, 40, 30))
    with LargestResult() as watch:
        for t in range(3):
            pre, post = (_uniform(16, n, seed=t) for n in (40, 30))
            _learn(conn, (pre < 0.4, post < 0.4, pre, post), reward=reward)
    assert f.learning_rule.p_plus.any()
    assert watch.size <= 2 * 40 * 30


def test_mstdpet_uses_its_memory_again():
    """Two matrices per sample made and freed at every step took more time than the
    arithmetic.

    Caught: a new eligibility at every step.
    """
    f = tf.Weight("w", _uniform(N_IN, N_OUT), learning_rule=M.MSTDPET, nu=NU)
    conn = _connection(f, batch=3)
    kept = set()
    for activity in _activity(4, batch=3):
        _learn(conn, activity, reward=0.6)
        kept.add(f.learning_rule.eligibility.data_ptr())
    assert len(kept) == 1


class Nonzeros(TorchDispatchMode):
    """How often the places of the entries that are not 0 were looked for. On a GPU each
    time is a wait."""

    count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += "nonzero" in func.__name__
        return func(*args, **(kwargs or {}))


def test_normalizing_a_sparse_weight_at_every_step_does_not_wait():
    """The places are looked for again only when something else wrote to the weights.

    Caught: looking at every step; never looking again.
    """
    w0 = _uniform(N_IN, N_OUT, low=0.1) * (_uniform(N_IN, N_OUT, seed=1) < 0.6)
    f = tf.Weight("w", w0, sparse=True, norm=2.0, norm_frequency="time step")
    conn, s = _connection(f), torch.ones(1, N_IN)

    def check(looked):
        with Nonzeros() as watch:
            for _ in range(3):
                conn.compute(s)
        assert watch.count == looked
        w = conn.w.to_dense()
        torch.testing.assert_close(w.sum(0), torch.full((N_OUT,), 2.0))

    check(1)
    check(0)
    f.entries[::3] = 0.0
    before = conn.w.to_dense()
    check(1)
    torch.testing.assert_close(conn.w.to_dense(), 2 * before / before.sum(0))
    f.entries[0] = 1.0  # a stored 0 comes back
    before = conn.w.to_dense()
    check(1)
    torch.testing.assert_close(conn.w.to_dense(), 2 * before / before.sum(0))


def test_copy_normalizes_its_own_weights():
    """With ``norm_frequency="time step"``. Caught: a copy that normalizes the weights
    of the network it was copied from, as before 0.4.0."""
    f = tf.Weight("w", _uniform(N_IN, N_OUT), norm=2.0, norm_frequency="time step")
    conn, s = _connection(f), torch.ones(1, N_IN)
    conn.compute(s)
    other = copy.deepcopy(conn)
    assert other.pipeline[0].connection is other
    conn.w *= 3
    other.w *= 5
    other.compute(s)
    torch.testing.assert_close(other.w.sum(0), torch.full((N_OUT,), 2.0))
    torch.testing.assert_close(conn.w.sum(0), torch.full((N_OUT,), 6.0))


# --- The cache ------------------------------------------------------------------------


def _pair():
    """``[Weight, Mask]`` with a rule: the kept product is a tensor of its own."""
    return (
        tf.Weight("w", _uniform(N_IN, N_OUT), learning_rule=M.PostPre, nu=NU, norm=3.0),
        tf.Mask("m", _uniform(N_IN, N_OUT, seed=2) > 0.3),
    )


def _replace(conn):
    conn.pipeline[0].value = _uniform(N_IN, N_OUT, seed=7)


def _data_and_normalize(conn):
    conn.pipeline[0].norm = None  # so normalize itself writes nothing
    conn.pipeline[0].value.data = _uniform(N_IN, N_OUT, seed=7)
    conn.normalize()


def _step_by_hand(conn):
    conn.manual_update = True
    conn.source.s, conn.target.s, conn.source.x, conn.target.x = _activity(1)[0]
    conn.pipeline[0].update()


CHANGES = {
    "learning": lambda c: _learn(c, _activity(1)[0]),
    "manual_update": _step_by_hand,
    "edit in place": lambda c: c.pipeline[0].value.mul_(0.5),
    "edit one weight": lambda c: c.w.__setitem__((0, 0), 9.0),
    "edit of the last feature": lambda c: c.pipeline[-1].value.copy_(
        _uniform(N_IN, N_OUT, seed=7) > 0.5
    ),
    "assign w": lambda c: setattr(c, "w", _uniform(N_IN, N_OUT, seed=7)),
    "replace the value": _replace,
    "normalize": lambda c: c.normalize(),
    ".data and normalize": _data_and_normalize,
    "mask": lambda c: c.update(mask=_uniform(N_IN, N_OUT, seed=8) < 0.5),
    "load": lambda c: c.load_state_dict(c.state_dict()),
    "load others": lambda c: c.load_state_dict(
        {k: ~v if v.dtype == torch.bool else v * 2 for k, v in c.state_dict().items()}
    ),
    "move": lambda c: c.to(torch.float64),
    "add a feature": lambda c: c.append_pipeline(tf.Bias("b", torch.ones(N_OUT))),
    "remove a feature": lambda c: c.remove_pipeline(c.pipeline[-1]),
    "edit the list": lambda c: c.pipeline.pop(),
}


@pytest.mark.parametrize("alone", [False, True])
@pytest.mark.parametrize("change", CHANGES)
def test_cache_sees_every_change(change, alone):
    """The next step after a change equals that of a connection that keeps nothing. A
    weight alone in its pipeline is kept as the tensor itself, not as a product.

    Caught: a cache that is always used; one that compares only the tensor, or only its
    count of changes.
    """
    conn = _connection(*_pair())
    if alone:
        conn.remove_pipeline(conn.pipeline[1])
    s = _uniform(1, N_IN) < 0.6
    before = conn.compute(s)
    assert conn._fold_cache.fresh(conn.pipeline)
    CHANGES[change](conn)
    after = conn.compute(s)
    if change in ("load", "move"):  # the same weights, in another order or type
        torch.testing.assert_close(before, after, check_dtype=False)
        assert change != "move" or after.dtype == torch.float64
    else:
        assert not torch.equal(before, after)
    conn._fold_cache = None
    assert torch.equal(after, conn.compute(s))


def test_cache_sees_the_parent_of_a_linked_feature():
    """Caught: a linked feature that keeps the tensor it saw when it was built."""
    parent = tf.Weight("w", _uniform(N_IN, N_OUT), learning_rule=M.PostPre, nu=NU)
    child = tf.Intensity("child")
    conn = _connection(parent, child)
    child.link(parent)
    s = torch.ones(1, N_IN)
    conn.compute(s)
    _learn(conn, _activity(1)[0])
    torch.testing.assert_close(conn.compute(s)[0], (parent.value**2).sum(0))
    parent.value = torch.full((N_IN, N_OUT), 2.0)
    torch.testing.assert_close(conn.compute(s)[0], torch.full((N_OUT,), 4.0 * N_IN))


def test_cache_sees_a_parent_in_another_connection_move():
    """A move writes past torch's count of changes, so the library counts it.

    Caught: a move that is not counted.
    """
    parent, child = tf.Weight("w", _uniform(N_IN, N_OUT)), tf.Intensity("child")
    first, second = _connection(parent), _connection(child, tf.Weight("v", WEIGHTS))
    child.link(parent)
    s = torch.ones(1, N_IN)
    assert second.compute(s).dtype == torch.float32
    first.to(torch.float64)
    assert second.compute(s).dtype == torch.float64


def test_constant_connection_keeps_its_cache_while_others_learn():
    """Caught: clearing the cache at every learning step, as before 0.4.0."""
    net = Network(dt=1.0)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    net.add_layer(LIFNodes(n=N_OUT, traces=True), "out")
    learning = _connection(*_pair(), layers=(net.layers["in"], net.layers["out"]))
    w = -_uniform(N_OUT, N_OUT)
    constant = _connection(
        tf.Weight("w", w), tf.Intensity("i", w), layers=(net.layers["out"],) * 2
    )
    net.add_connection(learning, "in", "out")
    net.add_connection(constant, "out", "out")
    constant.compute(torch.ones(1, N_OUT))
    kept, start = constant._fold_cache, learning.w.clone()
    for activity in _activity(3):
        constant.compute(activity[1])
        _learn(learning, activity)
        constant.update(learning=True)
        assert constant._fold_cache is kept
    assert not torch.equal(learning.w, start)


class Gain(tf.AbstractFeature):
    """A user's feature that uses more than its ``value``."""

    gain = 1.0

    def __init__(self, name, value):
        super().__init__(name, value)

    def compute(self, s):
        return self.value if self.gain == 1.0 else self.value * self.gain


class StaticGain(Gain):
    """``is_static`` promises that steps do not change it, not that learning does not."""

    is_static = True


class InheritedGain(Gain):
    pass


class DeclaredGain(Gain):
    value_only = True


class GivesGain:
    gain = 1.0

    def compute(self, s):
        return self.value * self.gain


class MixedInGain(GivesGain, tf.Weight):
    """Its own body defines nothing."""


class Shrinks(tf.Weight):
    """Writes through ``.data``, which torch does not count as a change."""

    def update(self, **kwargs):
        self.value.data.mul_(3.0)
        super().update(**kwargs)


def test_feature_of_a_user_is_computed_again_after_a_learning_step():
    """Whatever it does there, as before 0.4.0. Only a class that says ``value_only`` is
    kept.

    Caught: every feature kept; ``value_only`` inherited by a class with its own
    ``update``, or that gets its ``compute`` from another parent; a weight alone kept
    without asking.
    """
    s, w = torch.ones(1, N_IN), 0.1 * _uniform(N_IN, N_OUT)
    ones = tf.Intensity("i", torch.ones(N_IN, N_OUT))
    for cls, seen in (
        (Gain, 3.0),
        (StaticGain, 3.0),
        (InheritedGain, 3.0),
        (DeclaredGain, 1.0),
        (MixedInGain, 3.0),
        (Shrinks, 3.0),
    ):
        for others in ((), (copy.deepcopy(ones),)):
            conn = _connection(cls("u", w.clone()), *others)
            conn.compute(s)
            conn.pipeline[0].gain = 3.0
            conn.update(learning=True)
            torch.testing.assert_close(conn.compute(s)[0], seen * w.sum(0))


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("kind", [list, tuple])
def test_pipeline_is_combined_once(kind, mode, monkeypatch):
    """A pipeline without learning is combined at the first step only, also when it was
    given as a tuple, and in inference mode if it was built before.

    Caught: a tuple compared with a list, which is never equal; nothing kept in
    inference mode, whatever the weights are.
    """
    calls = []
    fold = MulticompartmentConnection._fold
    monkeypatch.setattr(
        MulticompartmentConnection,
        "_fold",
        lambda self, s: calls.append(1) or fold(self, s),
    )
    conn = MulticompartmentConnection(*_layers(), "cpu", kind(_pair()))
    with mode():
        for _ in range(4):
            conn.compute(torch.ones(1, N_IN))
    assert len(calls) == 1


@pytest.mark.parametrize("held", ["number", "inference mode"])
def test_value_that_torch_does_not_count_is_replaced(held):
    """A constant feature of a user whose ``value`` is a plain number, or a tensor
    without a change count: the next output has the new one.

    Caught: only tensors with a count compared.
    """

    class Gain(tf.AbstractFeature):
        def __init__(self, name):
            super().__init__(name, value=1.0)

        def prime_feature(self, connection, device, **kwargs):
            super().prime_feature(connection, device, **kwargs)
            self.value = made(1.0)

        def compute(self, s):
            return self.value

    def made(x):
        with torch.inference_mode():
            return x if held == "number" else torch.tensor(x)

    conn = _connection(tf.Weight("w", WEIGHTS.clone()), Gain("g"))
    s = torch.ones(1, N_IN)
    assert conn.compute(s).eq(N_IN).all()
    conn.pipeline[1].value = made(2.0)
    assert conn.compute(s).eq(2 * N_IN).all()


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("feature", ["weight", "sparse", "bias", "mean field"])
def test_values_for_more_samples_than_the_batch(feature, window):
    """Values for 5 samples and a batch of one: an error, not 5 outputs.

    Caught: no comparison of the two numbers.
    """
    five, shape = torch.ones(5, N_IN, N_OUT), Dense()
    if feature == "bias":
        pipeline = [tf.Weight("w", WEIGHTS), tf.Bias("b", five)]
    elif feature == "mean field":
        pipeline, shape = [tf.Weight("w", five[:, 0])], Mean()
    else:
        pipeline = [tf.Weight("w", five, sparse=feature == "sparse")]
    layers = _csrm_layers() if window else None
    conn = _connection(*pipeline, layers=layers, topology=shape)
    conn._old_habits = window
    step = conn.compute_window if window else conn.compute
    assert len(step(torch.ones(5, N_IN))) == 5
    with pytest.raises(ValueError, match="5 samples.*batch.*1"):
        step(torch.ones(1, N_IN))


def test_degrade_function_may_change():
    """Caught: a ``Degradation`` taken for a function of its value alone."""
    calls = []

    def degrade(value):
        calls.append(None)
        return value * len(calls)

    value = torch.full((N_IN, N_OUT), 0.1)
    conn = _connection(tf.Degradation("d", value, degrade_function=degrade))
    s = torch.ones(1, N_IN)
    for n in (1, 2, 3):
        want = torch.full((N_OUT,), N_IN * (1 - 0.1 * n))
        torch.testing.assert_close(conn.compute(s)[0], want)
        torch.testing.assert_close(conn.compute(s)[0], want)
        conn.update(learning=True)


def test_defer_of_a_user_runs_at_every_step():
    """After the output, also when the features are kept from the step before."""

    class Counts(tf.AbstractFeature):
        steps = 0

        def __init__(self, name, value):
            super().__init__(name, value)
            self.defer = self.count

        def compute(self, s):
            return self.value

        def count(self):
            self.steps += 1

    f = Counts("c", _uniform(N_IN, N_OUT))
    conn = _connection(f, tf.Weight("w", WEIGHTS))
    for n in (1, 2, 3):
        conn.compute(torch.ones(1, N_IN))
        assert f.steps == n


def test_weights_made_in_inference_mode():
    """Torch keeps no count of changes for them, so they are read again after each
    learning step."""
    with torch.inference_mode():
        conn = _connection(*_pair())
        s = torch.ones(1, N_IN)
        conn.compute(s)
        _learn(conn, _activity(1)[0])
        after = conn.compute(s)
        want = (conn.w * conn.pipeline[1].value).sum(0)
        torch.testing.assert_close(after[0], want)
    # Moved outside that mode they look like ordinary tensors, still without a count.
    conn.to(torch.float64)
    torch.testing.assert_close(conn.compute(s.double())[0], want.double())


SOME = _uniform(N_IN, N_OUT, seed=3) < 0.5
UNCOUNTED = {
    "intensity": lambda w: [tf.Weight("w", w), tf.Intensity("i", WEIGHTS)],
    "mask feature": lambda w: [tf.Weight("w", w), tf.Mask("m", SOME)],
    "own mask": lambda w: [tf.Weight("w", w, mask=SOME), tf.Intensity("i", WEIGHTS)],
    "sparse": lambda w: [tf.Weight("w", w * SOME, sparse=True)],
    "mean field": lambda w: [tf.Weight("w", w), tf.MeanField()],
}


@pytest.mark.parametrize("pipeline", UNCOUNTED)
def test_write_into_weights_made_in_inference_mode(pipeline):
    """Between two steps, without learning: the next output has it, although torch does
    not count it. The steps after that mode go on, also when the network was moved, and
    with a mask, which is a write.

    Caught: the output of before the write, for each of these pipelines; the mask
    written outside the mode, which torch refuses.
    """
    s = torch.ones(1, N_IN)
    with torch.inference_mode():
        conn = _connection(*UNCOUNTED[pipeline](_uniform(N_IN, N_OUT)))
        before = conn.compute(s)
        assert before.all()
        for n in (2, 4):
            conn.pipeline[0].entries.mul_(2)
            torch.testing.assert_close(conn.compute(s), n * before)
    for x in (s, s.double()):
        conn.to(x.dtype)
        for _ in range(2):
            torch.testing.assert_close(conn.compute(x), 4 * before.to(x))


def test_write_during_a_run_in_inference_mode():
    """A layer that doubles the weights at every step: the output doubles.

    Caught: the output of the first step at all steps.
    """

    class Writer(LIFNodes):
        def forward(self, x):
            seen.append(x.sum().item())
            weight.value.mul_(2)

    seen = []
    with torch.inference_mode():
        net = Network(learning=False)
        net.add_layer(Input(n=N_IN), "in")
        net.add_layer(Writer(n=N_OUT), "out")
        weight, ones = tf.Weight("w", WEIGHTS.clone()), tf.Intensity("i", WEIGHTS)
        layers = (net.layers["in"], net.layers["out"])
        net.add_connection(_connection(weight, ones, layers=layers), "in", "out")
        net.run({"in": torch.ones(5, 1, N_IN)}, 5)
    # Spikes arrive one step later.
    assert seen == [n * N_IN * N_OUT for n in (0, 2, 4, 8, 16)]


def test_decay_of_weights_made_in_inference_mode():
    """Torch does not count the write of a decay without a rule.

    Caught: the output of before it.
    """
    with torch.inference_mode():
        weight = tf.Weight("w", WEIGHTS.clone(), decay=0.5)
        conn = _connection(weight, tf.Mask("m", WEIGHTS.bool()))
        s = torch.ones(1, N_IN)
        assert conn.compute(s).eq(N_IN).all()
        conn.update(learning=True)
        assert conn.compute(s).eq(N_IN / 2).all()


def test_backward_after_every_step():
    """The kept product has a graph, which torch frees with the first ``backward``.

    Caught: a product with a graph kept through a learning step.
    """
    conn = _connection(tf.Weight("w", WEIGHTS.clone()), _pair()[1])
    w, s = conn.w.requires_grad_(), torch.ones(1, N_IN)
    for _ in range(3):
        conn.compute(s).sum().backward()
        conn.update(learning=True)
    assert torch.equal(w.grad, 3.0 * conn.pipeline[1].value)


@pytest.mark.parametrize("decay", [0.0, 0.1])
def test_deleted_network_is_freed_at_once(decay):
    """Without waiting for Python to look for cycles, so its GPU memory can be used
    again. (A learning rule has always made such a cycle.)

    Caught: a feature that keeps its connection alive; a feature and its ``NoOp`` that
    keep each other.
    """
    net = Network(dt=1.0)
    net.add_layer(Input(n=N_IN), "in")
    net.add_layer(LIFNodes(n=N_OUT), "out")
    f = tf.Weight(
        "w", WEIGHTS.clone(), norm=2.0, norm_frequency="time step", decay=decay
    )
    layers = (net.layers["in"], net.layers["out"])
    net.add_connection(_connection(f, _pair()[1], layers=layers), "in", "out")
    net.run({"in": torch.ones(3, 1, N_IN)}, 3)
    seen = weakref.ref(net.connections[("in", "out")])
    value = weakref.ref(f.value)
    assert f.connection is seen() and f.learning_rule.feature is f
    gc.collect()
    gc.disable()
    try:
        del net, layers
        assert seen() is None and f.connection is None
        del f
        assert value() is None
    finally:
        gc.enable()


@pytest.mark.parametrize("how", [copy.copy, copy.deepcopy, "pickled", "value of 0.3.5"])
def test_decay_without_rule_after_a_copy(how):
    """The copy lets its own value decay, also once the first feature is gone.

    Caught: a copy without its feature; a shallow copy that shares the rule.
    """
    f = tf.Weight("w", WEIGHTS.clone(), decay=0.1)
    conn = _connection(f)
    if how == "value of 0.3.5":  # its rule held the value, not the feature
        rule = M.NoOp.__new__(M.NoOp)
        rule.__setstate__({"feature_value": f.value, "decay": 0.9})
        rule.update()
        torch.testing.assert_close(f.value.data, 0.9 * WEIGHTS)
        return
    new = pickle.loads(pickle.dumps(f)) if how == "pickled" else how(f)
    new.value = torch.nn.Parameter(WEIGHTS.clone(), requires_grad=False)
    f.update()
    assert torch.equal(new.value, WEIGHTS) and not torch.equal(f.value, WEIGHTS)
    del f, conn
    gc.collect()
    new.update()
    torch.testing.assert_close(new.value.data, 0.9 * WEIGHTS)


@pytest.mark.parametrize(
    "shape, rule",
    [
        ("dense", None),
        ("dense", M.PostPre),
        ("sparse", None),
        ("sparse", M.PostPre),
        ("mean", None),  # no learning rule works on this shape
    ],
)
@pytest.mark.parametrize("how", ["kept", "copied", "deep copy", "pickled", "copy"])
def test_feature_without_its_connection(how, shape, rule):
    """A feature that outlives its connection, or is copied or saved alone, normalizes as
    in the connection; so does a shallow copy of a connection that is gone.

    Caught: the shape looked up in the connection.
    """
    before = _uniform(N_OUT) if shape == "mean" else WEIGHTS

    def make():
        opts = dict(norm=2.0, learning_rule=rule, sparse=shape == "sparse")
        topology = Mean() if shape == "mean" else Dense()
        return _connection(tf.Weight("w", before.clone(), **opts), topology=topology)

    want, conn = make(), make()
    want.normalize()
    f = conn.pipeline[0]
    if how == "copy":
        conn = copy.copy(conn)
        gc.collect()
        conn.normalize()
    else:
        copies = {
            "copied": copy.copy,
            "deep copy": copy.deepcopy,
            "pickled": lambda f: pickle.loads(pickle.dumps(f)),
        }
        f = copies.get(how, lambda f: f)(f)
        del conn
        gc.collect()
        f.normalize()
    after = f.value.to_dense()
    assert torch.equal(after, want.pipeline[0].value.to_dense())
    assert not torch.equal(after.view(before.shape), before)


# --- Saving and loading ---------------------------------------------------------------


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(
    "rule, average",
    [*((r, 0) for r in RULES), *((r, 3) for r in ("PostPre", *REWARD_RULES))],
)
def test_reloaded_rule_continues_exactly(rule, sparse, average):
    """Saved in the middle of a run and loaded into a new connection.

    Caught: leaving out P+, the previous spikes, the averaging buffer or its position.
    """

    def build():
        own = {"average_update": average} if average else {}
        w0 = _uniform(N_IN, N_OUT)
        w0 = w0 * (w0 > 0.3)
        f = tf.Weight(
            "w",
            w0,
            range=[0, 1],
            learning_rule=RULES[rule],
            nu=NU,
            sparse=sparse,
            **own,
        )
        return _connection(f, batch=2)

    kw = {"reward": 0.6} if rule in REWARD_RULES else {}
    steps = _activity(11, batch=2)
    first, second = build(), build()
    for activity in steps[:5]:
        _learn(first, activity, **kw)
    for activity in steps[5:8]:  # leftovers that loading must replace
        _learn(second, activity, **kw)
    buffer = io.BytesIO()
    torch.save(first.state_dict(), buffer)
    buffer.seek(0)
    second.load_state_dict(torch.load(buffer, weights_only=True))
    for activity in steps[5:]:
        _learn(first, activity, **kw)
        _learn(second, activity, **kw)
        assert torch.equal(first.w.to_dense(), second.w.to_dense())


@pytest.mark.parametrize("rule", ["PostPre", *REWARD_RULES])
@pytest.mark.parametrize("sizes", [(7, 3), (3, 7)])
def test_file_with_another_average_update(sizes, rule):
    """The average starts afresh, with the ``average_update`` of the network; the rest
    of the rule's state is taken.

    Caught: the buffer of the file kept, which then is never full.
    """

    def build(size):
        weight = tf.Weight(
            "w", WEIGHTS.clone(), learning_rule=RULES[rule], nu=NU, average_update=size
        )
        return _connection(weight)

    kw = {"reward": 0.6} if rule in REWARD_RULES else {}
    saved, *loaded = (build(n) for n in (sizes[0], sizes[1], sizes[1]))
    for activity in _activity(5):
        _learn(saved, activity, **kw)
    state = saved.state_dict()
    assert any("average_buffer" in k for k in state)
    loaded[0].load_state_dict(state)
    loaded[1].load_state_dict({k: v for k, v in state.items() if "average" not in k})
    start = loaded[0].w.clone()
    for activity in _activity(8, seed=1):
        for conn in loaded:
            _learn(conn, activity, **kw)
        assert torch.equal(loaded[0].w, loaded[1].w)
    assert not torch.equal(start, loaded[0].w)


@pytest.mark.parametrize("how", ["load", "assign"])
@pytest.mark.parametrize("average", [0, 3])
@pytest.mark.parametrize("rule", ["PostPre", *REWARD_RULES])
def test_other_stored_weights_in_the_middle_of_a_run(rule, average, how):
    """The rule starts afresh, as in a new connection with these weights. (One of the
    patterns has as many entries as the first.)

    Caught: a trace or a buffer that keeps the size of the old pattern, or its numbers.
    """

    def build(w):
        own = {"average_update": average} if average else {}
        f = tf.Weight("w", w, learning_rule=RULES[rule], nu=NU, sparse=True, **own)
        return _connection(f)

    def learn(conn, seed):
        for activity in _activity(5, seed=seed):
            _learn(conn, activity, **kw)

    kw = {"reward": 0.6} if rule in REWARD_RULES else {}
    first = _uniform(N_IN, N_OUT) * (_uniform(N_IN, N_OUT, seed=1) < 0.6)
    for new in (first.flip(0), first * (_uniform(N_IN, N_OUT, seed=2) < 0.5)):
        conn, fresh = build(first), build(new)
        learn(conn, 0)
        if how == "assign":
            conn.w = new
        else:
            conn.load_state_dict(
                {k: v for k, v in fresh.state_dict().items() if ".rule." not in k}
            )
        learn(conn, 1)
        learn(fresh, 1)
        assert torch.equal(conn.w.to_dense(), fresh.w.to_dense())
        assert not torch.equal(conn.w.to_dense(), new)


def test_sparse_weight_without_a_value():
    """It stores every weight, and loads the dense matrix that older versions saved,
    because they ignored ``sparse`` there.

    Caught: the file refused; its weights in another order.
    """
    f = tf.Weight("w", sparse=True)
    conn = _connection(f)
    assert f.value.is_sparse
    saved = _uniform(N_IN, N_OUT, seed=3)
    conn.load_state_dict({**conn.state_dict(), "feature.w": saved})
    assert torch.equal(conn.w.to_dense(), saved)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64], ids=str)
@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("cls", [tf.Weight, tf.Bias, tf.Probability, tf.Intensity])
def test_value_dtype_counts_without_a_starting_value(cls, sparse, dtype):
    """The numbers are those of the default type, converted: one seed, one start. A
    file that older versions saved in ``float32`` loads and takes the type asked for.

    Caught: the type ignored, in each of the four classes; numbers drawn anew for each
    type; ``value_dtype`` not used for a plain number.
    """

    def build(value=None, **options):
        torch.manual_seed(0)
        f = cls("f", value, sparse=sparse, **options)
        return f, _connection(f)

    (usual, old), (f, conn) = build(), build(value_dtype=dtype)
    assert usual.value.dtype == torch.float32 and f.value.dtype == dtype
    assert f.value.is_sparse == sparse
    assert torch.equal(f.value.to_dense(), usual.value.to_dense().to(dtype))
    file = {k: v * 0.5 if k == "feature.f" else v for k, v in old.state_dict().items()}
    conn.load_state_dict(file)
    assert f.value.dtype == dtype
    assert torch.equal(f.value.to_dense(), file["feature.f"].to_dense().to(dtype))
    number = build(0.3, value_dtype=dtype)[0].value.to_dense()
    assert number.dtype == dtype and number.eq(torch.tensor(0.3, dtype=dtype)).all()


@pytest.mark.parametrize("dtype", [torch.int8, torch.complex64])
@pytest.mark.parametrize("cls", [tf.Weight, tf.Bias, tf.Probability])
def test_random_starting_values_need_a_floating_type(cls, dtype):
    """In whole numbers every value drawn from [0, 1) would be 0.

    Caught: no check, all weights 0.
    """
    with pytest.raises(ValueError, match=f"'f'.*starting values.*{dtype}"):
        _connection(cls("f", value_dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int8, torch.bool])
def test_number_that_the_type_cannot_hold(dtype):
    """Caught: 0.5 that becomes 0 (or True) without a word."""
    whole = _connection(tf.Weight("w", 1, value_dtype=dtype)).w
    assert whole.dtype == dtype and whole.eq(1).all()
    with pytest.raises(ValueError, match="'w'.*0.5"):
        _connection(tf.Weight("w", 0.5, value_dtype=dtype))


def test_rule_without_state_saves_the_weights_and_their_limits():
    """A file from before 0.4.0, which holds no limits, loads without an error.

    Caught: limits that a file must have.
    """
    conn = _connection(*_pair())
    _learn(conn, _activity(1)[0])
    keys = [k for k in conn.state_dict() if not k.startswith(("source.", "target."))]
    limits = ["feature.w.low", "feature.w.high"]
    assert keys == ["feature.w", *limits, "feature.m"]
    older = {k: v for k, v in conn.state_dict().items() if k not in limits}
    conn.load_state_dict(older, strict=True)


def test_file_without_rule_state_starts_the_rule_afresh():
    """Caught: keeping what the rule held before loading."""
    f = tf.Weight("w", _uniform(N_IN, N_OUT), learning_rule=M.MSTDP, nu=NU)
    conn = _connection(f)
    for activity in _activity(3):
        _learn(conn, activity, reward=1.0)
    state = {k: v for k, v in conn.state_dict().items() if ".rule." not in k}
    assert len(state) < len(conn.state_dict())
    conn.load_state_dict(state)
    assert not f.learning_rule.p_plus.any() and f.learning_rule.eligibility is None


def test_state_of_another_rule_is_left_out():
    """Weights trained with one rule load into a connection with another rule or with
    none, and that rule starts afresh.

    Caught: an error for the state of a rule that is not there; the traces of one rule
    taken over by another.
    """

    def build(rule, seed=0, **kw):
        kw = {**kw, "learning_rule": rule, "nu": NU} if rule else kw
        return _connection(tf.Weight("w", _uniform(N_IN, N_OUT, seed=seed), **kw))

    steps = _activity(8)
    for source_rule in (M.MSTDP, M.MSTDPET):
        trained = build(source_rule)
        for activity in steps[:3]:
            _learn(trained, activity, reward=0.6)
        state = trained.state_dict()
        for rule in {None, M.PostPre, M.MSTDP, M.MSTDPET} - {source_rule}:
            conn, fresh = build(rule, seed=1), build(rule, seed=1)
            _learn(conn, steps[3], reward=0.6)
            conn.load_state_dict(state)
            assert torch.equal(conn.w, trained.w)
            fresh.w = trained.w
            for activity in steps[4:]:
                _learn(conn, activity, reward=0.6)
                _learn(fresh, activity, reward=0.6)
            assert torch.equal(conn.w, fresh.w)
            assert (rule is None) == torch.equal(conn.w, trained.w)

    signed, plain = build(M.PostPre, enforce_polarity=True), build(None)
    plain.load_state_dict(signed.state_dict())
    assert plain.pipeline[0].positive is None


@pytest.mark.parametrize(
    "old, new, sparse, dales",
    [
        (Connection, MCC_Connection, False, False),
        (Connection, MCC_Connection, False, True),
        (SparseConnection, MCC_SparseConnection, True, False),
        (MeanFieldConnection, MCC_MeanFieldConnection, False, False),
    ],
    ids=["dense", "dense with signs", "sparse", "meanfield"],
)
def test_file_of_an_old_class_loads(old, new, sparse, dales):
    """Weights, bias, limits, signs and the CSRM window are found under their old names.

    Caught: the limits of the file ignored; the bias dropped without a word.
    """
    source, target = _csrm_layers()
    shape = (N_OUT,) if old is MeanFieldConnection else (N_IN, N_OUT)
    kw = {"b": torch.ones(N_OUT)} if old is Connection else {}
    if dales:
        kw["Dales_rule"] = torch.ones(shape, dtype=torch.bool)
    saved = old(source, target, w=_uniform(*shape), wmin=-0.25, wmax=2.0, **kw)
    s = _uniform(1, N_IN) < 0.5
    if old is Connection:
        saved.compute_window(s)
    state = saved.state_dict()

    kw = {k: torch.zeros_like(v) for k, v in kw.items()}
    conn = new(source, target, w=_uniform(*shape, seed=4), **kw)
    result = conn.load_state_dict(state)
    assert not result.missing_keys and not result.unexpected_keys
    torch.testing.assert_close(conn.w.to_dense(), saved.w.to_dense())
    assert conn.w.is_sparse == sparse
    assert (conn.wmin, conn.wmax) == (-0.25, 2.0)
    if old is Connection:
        assert torch.equal(conn.b, torch.ones(N_OUT))
        assert torch.equal(conn.compute_window(s), saved.compute_window(s))
        plain = new(source, target, w=_uniform(*shape))
        with pytest.raises(RuntimeError, match="bias per target"):
            plain.load_state_dict(state)
    if dales:
        assert conn.pipeline[0].positive.all()


def test_signs_are_saved():
    """A neuron whose weights have all shrunk to 0 keeps its sign; without a saved sign
    it follows from the weights.

    Caught: taking the sign from the loaded weights.
    """

    def build(w):
        f = tf.Weight("w", w, enforce_polarity=True, learning_rule=M.PostPre, nu=NU)
        return _connection(f)

    first = build(-torch.ones(N_IN, N_OUT))
    first.w = torch.zeros(N_IN, N_OUT)
    second = build(torch.ones(N_IN, N_OUT))
    second.load_state_dict(first.state_dict())
    assert not second.pipeline[0].positive.any()
    assert second.pipeline[0].bounds[1].max() == 0
    state = {k: v for k, v in first.state_dict().items() if "positive" not in k}
    second.load_state_dict({**state, "feature.w": torch.ones(N_IN, N_OUT)})
    assert second.pipeline[0].positive.all()


def _random_network(seed, device):
    """A network with a rule, options and up to three more features drawn by ``seed``."""
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    batch = rng.choice([1, 3])
    rule = rng.choice([None, *RULES.values()])
    form = rng.choice(["dense", "dense", "signs", "sparse"])
    copies = (batch,) if rng.random() < 0.3 else ()
    w = 0.05 + 0.9 * torch.rand(*copies, N_IN, N_OUT, generator=g)
    options = {"range": [0.0, 1.0], "decay": rng.choice([0.0, 1e-3])}
    if form == "signs":
        w = 2 * w - 1
        options.update(range=[-1.0, 1.0], enforce_polarity=True)
    if form == "sparse":
        w = w * (w > 0.4)
        options.update(sparse=True)
    if rng.random() < 0.5:
        options.update(norm=2.0, norm_frequency=rng.choice(["sample", "time step"]))
    average = {}
    if rule in (M.PostPre, M.MSTDP, M.MSTDPET) and rng.random() < 0.4:
        average.update(average_update=2, continues_update=rng.random() < 0.5)
    pipeline = [tf.Weight("w", w, learning_rule=rule, nu=NU, **options)]
    for i in range(rng.choice([0, 1, 2, 3])):
        value = torch.rand(N_IN, N_OUT, generator=g)
        kind = rng.choice([tf.Mask, tf.Intensity, tf.Bias, tf.Probability])
        pipeline.append(kind(f"f{i}", value < 0.7 if kind is tf.Mask else value))
    rng.shuffle(pipeline)
    net = Network(dt=rng.choice([1.0, 0.5]), batch_size=batch)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    net.add_layer(LIFNodes(n=N_OUT, traces=True, thresh=-62.0), "out")
    layers = (net.layers["in"], net.layers["out"])
    conn = MulticompartmentConnection(*layers, "cpu", pipeline, **average)
    net.add_connection(conn, "in", "out")
    return net.to(device)


def _run_part(net, part, device):
    """Six steps; returns the voltages and every feature value."""
    x = _uniform(6, net.batch_size, N_IN, seed=part) < 0.4
    torch.manual_seed(part)  # for Probability
    net.run({"in": x.to(device)}, 6 * net.dt, reward=0.4)
    features = net.connections[("in", "out")].pipeline
    seen = [net.layers["out"].v, *(f.value.to_dense() for f in features)]
    return [x.clone().cpu() for x in seen]


def _loaded(net, seed, device):
    buffer = io.BytesIO()
    torch.save(net.state_dict(), buffer)
    buffer.seek(0)
    other = _random_network(seed, device)
    other.load_state_dict(torch.load(buffer))
    return other


def _after_its_copy(net, seed, device):
    _run_part(copy.deepcopy(net), 9, device)
    return net


def _its_own_state(net, seed, device):
    # Not a copy: a ``state_dict`` holds the network's own tensors.
    net.load_state_dict(net.state_dict())
    return net


def _without_cache(net, seed, device):
    net.connections[("in", "out")]._fold_cache = None
    return net


INTERRUPTIONS = {
    "copied": lambda net, seed, device: copy.deepcopy(net),
    "after its copy ran": _after_its_copy,
    "saved whole": lambda net, seed, device: pickle.loads(pickle.dumps(net)),
    "state_dict": _loaded,
    "its own state_dict": _its_own_state,
    "no cache": _without_cache,
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(30))
def test_an_interruption_changes_nothing(seed, device):
    """A network that is copied, saved and loaded, or loses its cache between two runs
    goes on bit for bit like one that is not.

    Caught: signs that differ per sample refused on loading; a rule that copies share;
    the state cleared before it is read.
    """

    def run(interrupt):
        net = _random_network(seed, device)
        out = _run_part(net, 0, device)
        for part in (1, 2):
            net = interrupt(net, seed, device)
            out += _run_part(net, part, device)
        return out

    want = run(lambda net, seed, device: net)
    for name, interrupt in INTERRUPTIONS.items():
        for a, b in zip(run(interrupt), want):
            assert torch.equal(a, b), name


def test_networks_pickled_by_0_3_5_continue_exactly():
    """Whole networks saved with ``torch.save`` by the release 0.3.5, and what that
    release computed in the 30 steps after the save (``pickled_0_3_5.py`` made them).
    They were made with Intel's maths library; a torch without it, or with the newer
    version that torch has since 2.16, rounds differently.

    Caught: no shape added, the kept product of the old version used, a range left out,
    the eligibility of the old MSTDP not taken over, or left as one number for every pair.
    """
    with lzma.open(Path(__file__).with_name("pickled_0_3_5.pt.xz")) as f:
        file = torch.load(io.BytesIO(f.read()), weights_only=True)
    exact = torch.backends.mkl.is_available() and torch.__version__ < (2, 16)
    margin = 0.0 if exact else 1e-6

    def same(a, b, size=1.0):
        return torch.allclose(a, b, rtol=0, atol=margin * size)

    for name, case in file["networks"].items():
        # Made by us, and part of this repository.
        net = torch.load(io.BytesIO(bytes(case["pickle"].tolist())), weights_only=False)
        conn = net.connections[("a", "b")]
        kw = {"reward": 0.7} if name.startswith("MSTDP") else {}
        for t in range(len(case["s"])):
            net.run({"a": file["x"][t : t + 1].clone()}, 1, **kw)
            assert torch.equal(net.layers["b"].s, case["s"][t]), (name, t)
            assert same(net.layers["b"].v, case["v"][t], size=65.0), (name, t)
        assert same(conn.w.to_dense(), case["w"].squeeze(0)), name
        if "sparse" not in name:  # torch cannot copy a sparse Parameter
            assert copy.deepcopy(net).connections[("a", "b")].topology.connected


def _own_update(**kwargs):
    raise RuntimeError("the user's own")


def test_update_set_on_a_rule_survives_a_copy():
    """Caught: dropping every ``update`` found in the state, not only that of 0.3.5."""
    f = tf.Weight("w", WEIGHTS.clone(), learning_rule=M.PostPre, nu=NU)
    conn = _connection(f)
    f.learning_rule.update = _own_update
    with pytest.raises(RuntimeError, match="the user's own"):
        _learn(copy.deepcopy(conn), _activity(1)[0])


# --- Rules and features of a user -----------------------------------------------------


class PreOnly(M.MCC_LearningRule):
    """The example in the docstring of ``MCC_LearningRule``."""

    def update(self, **kwargs):
        c = self.connection
        self.add(c.pre("s"), c.post("x"), self.nu[0], -1.0)
        super().update(**kwargs)


class Counting(M.MCC_LearningRule):
    """A rule with memory: the update grows with the spikes seen so far."""

    state = ("seen",)
    seen = None

    def update(self, **kwargs):
        s = self.connection.pre("s")
        self.seen = s.clone() if self.seen is None else self.seen + s
        self.add(self.seen, self.connection.post("s"), self.nu[1], 1.0)
        super().update(**kwargs)


@pytest.mark.parametrize("sparse", [False, True])
def test_rule_of_a_user(sparse):
    """It runs without a change to the package, and its state is saved and reset."""
    w0 = _uniform(N_IN, N_OUT)
    f = tf.Weight("w", w0.clone(), learning_rule=PreOnly, nu=NU, sparse=sparse)
    conn = _connection(f, batch=2)
    s_pre, s_post, x_pre, x_post = activity = _activity(1, batch=2)[0]
    _learn(conn, activity)
    want = w0 - NU[0] * s_pre.float().t() @ x_post
    torch.testing.assert_close(conn.w.to_dense(), want)

    f = tf.Weight("w", w0.clone(), learning_rule=Counting, nu=NU, sparse=sparse)
    conn = _connection(f, batch=2)
    for activity in _activity(3, batch=2):
        _learn(conn, activity)
    state = conn.state_dict()
    assert torch.equal(state["feature.w.rule.seen"], f.learning_rule.seen)
    conn.reset_state_variables()
    assert not f.learning_rule.seen.any()


def test_replaced_value_is_seen_by_its_rule():
    """Both the update and the limits reach the new tensor.

    Caught: a rule that keeps the tensor it was built with.
    """
    f = tf.Weight(
        "w", _uniform(N_IN, N_OUT), range=[0, 1], learning_rule=M.PostPre, nu=NU
    )
    conn = _connection(f)
    _learn(conn, _activity(1)[0])
    f.value = new = torch.full((N_IN, N_OUT), 0.5)
    new[0] = 7.0
    _learn(conn, _activity(1)[0])
    assert f.learning_rule.feature_value is new
    assert (new[1:] != 0.5).any() and new.max() == 1.0


def test_old_rules_and_wrong_rules():
    """Every rule of the old classes stands for its multicompartment version.

    Caught: a rule without one; a class of the old module that is no rule accepted.
    """

    def build(rule, **kw):
        return _connection(tf.Weight("w", WEIGHTS.clone(), learning_rule=rule, **kw))

    with pytest.warns(FutureWarning, match="MCC_learning.PostPre"):
        assert isinstance(build(L.PostPre).update_rule, M.PostPre)
    old = [r for r in vars(L).values() if isinstance(r, type)]
    old = [r for r in old if issubclass(r, L.LearningRule) and r is not L.LearningRule]
    assert len(old) == 8
    for rule in old:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            assert M.multicompartment_rule(rule) is getattr(M, rule.__name__)

    class Mine(L.LearningRule):
        pass

    for wrong in (Mine, L.LearningRule):
        with pytest.raises(TypeError, match="MCC_LearningRule"):
            build(wrong)
    with pytest.raises(TypeError, match="Hebbian does not read a signal"):
        build(M.Hebbian, signal=LIFNodes(n=1))
    conn = build(M.MSTDP)
    conn.dt = None
    with pytest.raises(RuntimeError, match="add the connection to a Network"):
        _learn(conn, _activity(1)[0], reward=1.0)


@pytest.mark.parametrize("way", ["in the class", "in a mixin", "put on the class"])
def test_the_old_name_of_update_is_refused(way, monkeypatch):
    """What the update of a rule was called before 0.4.0 would never run.

    Caught: only a method written in the class itself found.
    """

    def mine(self, **kwargs):
        pass

    named = {"_connection_update": mine}
    if way == "in the class":
        rule = type("Old", (M.PostPre,), named)
    elif way == "in a mixin":
        rule = type("Old", (type("Mix", (), named), M.PostPre), {})
    else:
        rule = M.PostPre
        monkeypatch.setattr(rule, "_connection_update", mine)
    with pytest.raises(TypeError, match="name it update"):
        _connection(tf.Weight("w", WEIGHTS.clone(), learning_rule=rule))
    with pytest.raises(TypeError, match="name it update"):  # from a file
        rule.__new__(rule).__setstate__({})


def test_update_replaced_on_a_rule_can_call_the_old_name():
    """Caught: the old name calls the replacement, without end."""
    conn = _connection(tf.Weight("w", WEIGHTS / 2, learning_rule=M.PostPre, nu=NU))
    rule, calls = conn.update_rule, []
    rule.update = lambda **kw: calls.append(1) or rule._connection_update(**kw)
    _learn(conn, _activity(1)[0])
    assert calls == [1] and not torch.equal(conn.w, WEIGHTS / 2)


@pytest.mark.parametrize("replaced", ["update", "compute"])
def test_method_replaced_on_a_feature(replaced):
    """What it does is not known, so nothing is kept from step to step.

    Caught: the product of the first step.
    """
    mask = tf.Mask("m", WEIGHTS.bool())
    conn = _connection(tf.Weight("w", WEIGHTS.clone()), mask)
    weight, s = conn.pipeline[0], torch.ones(1, N_IN)
    if replaced == "update":  # torch does not count a write through ``.data``
        weight.update = lambda **kw: weight.value.data.mul_(0.5)
    else:
        gain = iter((1.0, 0.5))
        weight.compute = lambda s: weight.value * next(gain)
    first = conn.compute(s)
    conn.update(learning=True)
    torch.testing.assert_close(conn.compute(s), 0.5 * first)


def test_pipeline_entry_of_any_class():
    """It needs the methods of a feature, not the base class.

    Caught: a method asked for that only the base class has.
    """

    class Gain:
        name, value = "gain", torch.full((N_IN, N_OUT), 0.5)

        def compute(self, s):
            return self.value

        def nothing(self, *args, **kwargs):
            pass

        prime_feature = update = normalize = reset_state_variables = nothing

    conn = _connection(tf.Weight("w", WEIGHTS.clone()), Gain())
    assert conn.compute(torch.ones(1, N_IN)).eq(N_IN / 2).all()


class Fading(M.MCC_LearningRule):
    """Its memory: a number, and a tensor that is there from the first step on."""

    state = ("strength", "last")
    strength = 0.0

    def update(self, **kwargs):
        c = self.connection
        self.strength = 0.5 * self.strength + 0.3
        self.last = c.post("x") + (self.last if hasattr(self, "last") else 0)
        self.add(c.pre("s"), self.last, self.nu[0], self.strength)
        super().update(**kwargs)


@pytest.mark.parametrize("start", [0.0, 0])
def test_state_of_any_kind_is_saved(start):
    """Caught: a number that is not whole cut to 0, also where the start is the whole
    number 0; an error for a tensor that is not there before the first step."""

    def build():
        f = tf.Weight("w", _uniform(N_IN, N_OUT), learning_rule=Fading, nu=NU)
        f.learning_rule.strength = start
        return _connection(f)

    conn, other, steps = build(), build(), _activity(4)
    conn.reset_state_variables()
    for activity in steps[:2]:
        _learn(conn, activity)
    other.load_state_dict(copy.deepcopy(conn.state_dict()))
    for activity in steps[2:]:
        _learn(conn, activity)
        _learn(other, activity)
    assert torch.equal(conn.w, other.w)
    assert other.update_rule.strength == conn.update_rule.strength > 0.3
    conn.reset_state_variables()
    assert conn.update_rule.strength == 0 and not conn.update_rule.last.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_learning_rates_come_back_from_a_gpu():
    """``torch.load(file, map_location="cuda")`` puts them there; they belong on the CPU.

    Caught: a move that leaves them out.
    """
    conn = _connection(tf.Weight("w", WEIGHTS / 2, learning_rule=M.PostPre, nu=NU))
    conn.update_rule.nu = conn.update_rule.nu.cuda()
    conn.to("cpu")
    _learn(conn, _activity(1)[0])
    assert conn.update_rule.nu.device.type == "cpu"


def test_feature_of_a_user_that_returns_one_number():
    """A number, or a tensor that must be spread over the weights, alone or not.

    Caught: no spreading (an error, or one target instead of all).
    """

    class Gain(tf.AbstractFeature):
        is_static = True

        def __init__(self, gain, op="mul"):
            super().__init__(name=f"gain {op}", value=1.0)
            self.gain, self.op = gain, op

        def compute(self, s):
            return self.gain

    s = torch.zeros(1, N_IN)
    s[0, :2] = 1
    per_target = _uniform(N_OUT)
    for gain in (3, 3.0, torch.tensor(3.0), per_target, _uniform(N_IN, 1)):
        full = torch.as_tensor(gain, dtype=torch.float32).expand(N_IN, N_OUT)
        conn = _connection(Gain(gain))
        torch.testing.assert_close(conn.compute(s)[0], full[:2].sum(0))
        conn = _connection(tf.Weight("w", WEIGHTS), Gain(gain, "sub"))
        torch.testing.assert_close(conn.compute(s)[0], 2 - full.sum(0))


def test_value_with_fewer_dimensions_cannot_learn():
    """Nor be normalized. Caught: a rule that fails at its first step instead; a ``norm``
    that fails at the end of the first run."""
    for value in (torch.ones(N_OUT), torch.tensor(0.5)):
        with pytest.raises(ValueError, match="shape"):
            _connection(tf.Weight("w", value, learning_rule=M.PostPre, nu=NU))
        with pytest.raises(ValueError, match="norm needs one value per weight"):
            _connection(tf.Weight("w", value, norm=1.0))


def test_value_with_fewer_dimensions():
    """One value per target neuron; one per source neuron from a user's feature, whose
    ``value`` may have any form that its ``compute`` can use. A wrong size is refused.

    Caught: asking every feature for one value per weight; refusing nothing.
    """

    class PerSource(tf.AbstractFeature):
        def __init__(self, name):
            super().__init__(name)

        def initialize_value(self):
            return torch.arange(float(N_IN)).unsqueeze(1)

        def compute(self, s):
            return self.value

    s, w = torch.ones(1, N_IN), _uniform(N_IN, N_OUT)
    keep, gain = torch.arange(N_OUT) % 2 == 0, _uniform(N_OUT)
    conn = _connection(
        tf.Weight("w", w), tf.Mask("m", keep), tf.Intensity("i", gain), PerSource("p")
    )
    want = (w * keep * gain * torch.arange(float(N_IN)).unsqueeze(1)).sum(0)
    torch.testing.assert_close(conn.compute(s)[0], want)
    for wrong in (torch.ones(N_OUT + 1), torch.ones(N_OUT, N_IN), torch.ones(N_IN, 1)):
        with pytest.raises(ValueError, match="shape"):
            _connection(tf.Weight("w", wrong))


def test_signs_for_a_feature_of_a_user():
    """Its ``prime_feature`` may pass ``enforce_polarity`` on, as that of ``Weight`` did
    before 0.4.0. One number for all weights has a sign too. A connection refuses the
    option: it would give signs to a bias or a mask as well.

    Caught: reading the option only from an attribute; one number not spread.
    """

    class Signed(tf.AbstractFeature):
        def __init__(self, value):
            super().__init__("u", value, learning_rule=M.PostPre, nu=NU)

        def compute(self, s):
            return self.value

        def prime_feature(self, connection, device, **kwargs):
            super().prime_feature(connection, device, enforce_polarity=True, **kwargs)

    w0 = _uniform(N_IN, N_OUT, low=-1.0)
    given = w0.clone()
    f = Signed(given)
    conn = _connection(f)
    want = (w0.sum(1) >= 0).unsqueeze(1).expand(N_IN, N_OUT)
    assert torch.equal(f.positive.expand(N_IN, N_OUT), want)
    assert torch.equal(given, w0)
    for activity in _activity(3):
        _learn(conn, activity)
        assert ((f.value >= 0) | ~want).all() and ((f.value <= 0) | want).all()
    # A file from before 0.4.0 holds no signs.
    state = {k: v for k, v in conn.state_dict().items() if "positive" not in k}
    conn.load_state_dict({**state, "feature.u": torch.ones(N_IN, N_OUT)})
    assert f.positive.all()

    f = Signed(torch.tensor(-0.5))
    _connection(f)
    assert not f.positive.any() and f.value.shape == (N_IN, N_OUT)
    with pytest.raises(TypeError, match="belongs to a feature"):
        _connection(tf.Weight("w", w0), enforce_polarity=True)


# --- The names of the old classes -----------------------------------------------------


@pytest.mark.parametrize("sparse", [False, True])
def test_w_can_be_written_like_the_old_weights(sparse):
    """Every way of writing ``conn.w`` reaches the feature, and keeps its tensor.

    Caught: an assigned Parameter that hides the property.
    """
    cls = MCC_SparseConnection if sparse else MCC_Connection
    w0 = _uniform(N_IN, N_OUT)
    conn = cls(*_layers(), w=w0.clone())
    value = conn.pipeline[0].value

    def check(want):
        assert conn.pipeline[0].value is value
        torch.testing.assert_close(value.to_dense().view(N_IN, N_OUT), want)
        torch.testing.assert_close(conn.w.to_dense(), want)
        torch.testing.assert_close(conn.compute(torch.ones(1, N_IN))[0], want.sum(0))

    conn.compute(torch.ones(1, N_IN))
    check(w0)
    conn.w *= 2
    check(2 * w0)
    conn.w = torch.nn.Parameter(3 * w0, requires_grad=False)
    check(3 * w0)
    assert not dict(conn.named_parameters())
    if not sparse:
        conn.w -= 1
        check(3 * w0 - 1)
        conn.w[2, 1] = 0.5
        want = 3 * w0 - 1
        want[2, 1] = 0.5
        check(want)
    with pytest.raises(ValueError, match="shape"):
        conn.w = torch.ones(2, 2)


def test_b_can_be_written_like_the_old_bias():
    """The next output has it, also where torch keeps no count of changes.

    Caught: an assignment to ``b`` that does nothing; one to ``b`` or ``w`` that leaves
    the output as it was.
    """
    s, b0 = torch.zeros(1, N_IN), _uniform(N_OUT)

    def build():
        half = tf.Bias("half", 0.5 * b0)
        return _connection(*_pair(), tf.Bias("b", b0.clone()), half)

    conn = build()
    with torch.inference_mode():
        other = build()
    mask = conn.pipeline[1].value
    for c in (conn, other):
        with torch.inference_mode():
            torch.testing.assert_close(c.compute(s)[0], 1.5 * b0)
            c.b = torch.nn.Parameter(3 * b0, requires_grad=False)
            torch.testing.assert_close(c.compute(s)[0], 3.5 * b0)
            c.w = torch.ones(N_IN, N_OUT)
            torch.testing.assert_close(c.compute(s + 1)[0], 3.5 * b0 + mask.sum(0))
    conn.b += 1
    torch.testing.assert_close(conn.compute(s)[0], 3.5 * b0 + 1)
    with pytest.raises(ValueError, match="shape"):
        conn.b = torch.ones(1)
    with pytest.raises(AttributeError, match="Bias"):
        _connection(tf.Weight("w", WEIGHTS)).b = b0
    with pytest.raises(AttributeError):
        conn.update_rule = M.PostPre


@pytest.mark.parametrize("n_out", [1, N_OUT])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("form", ["number", "1", "1, 1", "target", "1, target"])
def test_b_in_every_form_the_old_classes_took(form, sparse, n_out):
    """The offset counts once per target, whatever the form of ``b``.

    Caught: one number for all targets added once per synapse.
    """
    old, new = (
        (SparseConnection, MCC_SparseConnection)
        if sparse
        else (Connection, MCC_Connection)
    )
    shape = {
        "number": (),
        "1": (1,),
        "1, 1": (1, 1),
        "target": (n_out,),
        "1, target": (1, n_out),
    }[form]
    w, b = _uniform(N_IN, n_out), 1 + torch.arange(float(np.prod(shape))).view(shape)
    s = (_uniform(3, N_IN, seed=2) < 0.5).float()
    layers = _layers(3, n_out=n_out)
    want = old(*layers, w=w.clone(), b=b.clone()).compute(s)
    conn = new(*layers, w=w.clone(), b=b.clone())
    assert torch.equal(conn.compute(s), want)
    assert conn.b.shape == (n_out,)
    conn.b = torch.zeros(n_out)  # also where one number was spread over the targets
    torch.testing.assert_close(conn.compute(s), s @ w)
    with pytest.raises(ValueError, match="b .*per target"):
        new(*layers, w=w, b=torch.ones(3, n_out))


IN_PLACE = {
    "mul_": lambda x: x.mul_(2),
    "zero_": lambda x: x.zero_(),
    "copy_": lambda x: x.copy_(x * 2),
    "data": lambda x: setattr(x, "data", x.data * 2),
    "in x.data": lambda x: x.data.mul_(2),
    "detach": lambda x: x.detach().mul_(2),
    "out": lambda x: torch.mul(x * 1, 2, out=x),
    "torch.neg_": lambda x: torch.neg_(x),
    "item": lambda x: x.__setitem__(..., 0.5),
}


def test_a_write_that_could_not_arrive_is_an_error():
    """A write into ``conn.w`` of a sparse weight would be lost, or would miss the cache.

    Caught: a plain tensor returned.
    """
    conn = _connection(tf.Weight("w", _uniform(N_IN, N_OUT), sparse=True))
    s = torch.ones(1, N_IN)
    out, before = conn.compute(s), conn.w.clone()
    for how, write in IN_PLACE.items():
        with pytest.raises(RuntimeError, match="conn.w = "):
            write(conn.w)
            pytest.fail(how)
    assert torch.equal(conn.w.to_dense(), before.to_dense())
    assert torch.equal(conn.compute(s), out)


def test_a_limit_is_shown_as_it_was_given():
    """A number stays a number, so it prints, builds an older class, and is not shared
    between connections.

    Caught: a tensor made of it, whose changes reach nobody or another connection.
    """
    conn = MCC_Connection(*_layers(), w=_uniform(N_IN, N_OUT), wmin=0.0, wmax=1.0)
    assert f"{conn.wmin:.1f} {conn.wmax:.1f}" == "0.0 1.0"
    old = Connection(*_layers(), w=WEIGHTS, wmin=conn.wmin, wmax=conn.wmax)
    assert old.wmax == 1.0
    f = tf.Weight("w", _uniform(N_IN, N_OUT), range=[conn.wmin, conn.wmax])
    other = _connection(f)
    other.wmax *= 0.5
    assert (conn.wmax, other.wmax) == (1.0, 0.5)
    other.wmin = None
    assert other.wmin == float("-inf")
    assert type(conn.wmax) is type(other.wmin) is float
    limit = torch.full((N_IN, N_OUT), 0.4)
    other.wmax = limit
    assert other.wmax is limit
    other.wmax *= 0.5
    assert other.wmax is limit and (limit == 0.2).all()
    other.wmax = 1.0
    other.wmax *= np.full((N_IN, N_OUT), 0.5)
    assert isinstance(other.wmax, torch.Tensor) and (other.wmax == 0.5).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_limit_goes_to_the_device_of_the_weights():
    """Caught: an error from ``DiehlAndCook``, which subtracts the weights from it."""
    f = tf.Weight(
        "w", WEIGHTS / 2, range=[0.0, 1.0], learning_rule=M.DiehlAndCook, nu=NU
    )
    conn = _connection(f).to("cuda")
    conn.wmax = torch.full((N_IN, N_OUT), 0.5)
    _learn(conn, [x.cuda() for x in _activity(1)[0]])
    assert conn.wmax.is_cuda and conn.w.max() <= 0.5


def test_a_shown_tensor_acts_like_any_other():
    """Reading, copying, saving, gradients, and ``*=`` on the connection. The stored
    numbers of a sparse ``w`` are the weights themselves: writing them is seen.

    Caught: the output of before the write; a file with the class of the shown tensor.
    """
    w0 = _uniform(N_IN, N_OUT)
    conn = _connection(tf.Weight("w", w0 / 2, sparse=True))
    s = torch.ones(1, N_IN)
    conn.compute(s)
    conn.w._values().mul_(2)
    torch.testing.assert_close(conn.compute(s)[0], w0.sum(0))
    conn.w *= 2

    def saved(x):
        file = io.BytesIO()
        torch.save(x, file)
        file.seek(0)
        return torch.load(file, weights_only=True)

    x = conn.w
    for twin in (saved(x), copy.deepcopy(x), copy.copy(x), x.clone(), x * 1):
        assert type(twin) is torch.Tensor
        assert torch.equal(twin.to_dense(), x.to_dense())
        twin.mul_(2)
    torch.testing.assert_close(conn.w.to_dense(), 2 * w0)
    s.requires_grad_()
    (s @ conn.w).sum().backward()
    torch.testing.assert_close(s.grad[0], 2 * w0.sum(1))


def test_old_names_without_a_weight():
    conn = _connection(tf.Mask("m", WEIGHTS.bool()))
    for name in ("w", "b", "wmin", "wmax", "norm", "update_rule"):
        assert not hasattr(conn, name)
    with pytest.raises(ValueError, match="Weight"):
        conn.update(mask=WEIGHTS.bool())


def test_limits_can_be_changed():
    """Caught: limits kept from the first learning step."""
    conn = MCC_Connection(
        *_layers(), w=_uniform(N_IN, N_OUT), wmin=0.0, wmax=1.0, update_rule=M.PostPre
    )
    conn.dt = 1.0
    _learn(conn, _activity(1)[0])
    conn.wmax = 0.5
    _learn(conn, _activity(1)[0])
    assert conn.w.max() == 0.5
    conn.wmin = torch.full((N_IN, N_OUT), 0.4)
    _learn(conn, _activity(1)[0])
    assert conn.w.min() == torch.tensor(0.4)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("signs", [False, True])
def test_limits_changed_in_place(sparse, dtype, signs):
    """The next learning step holds them.

    Caught: limits kept while their tensors are the same; ``wmax`` as a copy.
    """
    if sparse and signs:
        pytest.skip("signs need a dense weight")
    limits = [torch.full((N_IN, N_OUT), x, dtype=dtype) for x in (0.0, 1.0)]
    conn = _connection(
        tf.Weight(
            "w",
            _uniform(N_IN, N_OUT),
            range=limits,
            learning_rule=M.PostPre,
            nu=NU,
            enforce_polarity=signs,
            sparse=sparse,
        )
    )
    _learn(conn, _activity(1)[0])
    limits[1].fill_(0.5)
    _learn(conn, _activity(1)[0])
    assert conn.w.to_dense().max() == 0.5
    conn.wmax.mul_(0.5)
    _learn(conn, _activity(1)[0])
    assert conn.w.to_dense().max() == 0.25


@pytest.mark.parametrize("pickled", [False, True])
@pytest.mark.parametrize("changes", [1, 2, 3])
def test_changes_in_place_are_seen_in_a_copy(changes, pickled):
    """A limit and time constants that go on changing after the network was copied.

    Caught: the count of changes copied too. A copied tensor starts to count afresh, so
    the next change could reach the number that was kept.
    """
    f = tf.Weight(
        "w",
        _uniform(N_IN, N_OUT),
        range=[0.0, torch.ones(N_IN, N_OUT)],
        learning_rule=M.MSTDP,
        nu=NU,
        enforce_polarity=True,
    )
    conn, steps = _connection(f), _activity(changes + 1)
    for i, activity in enumerate(steps):
        if i == changes:
            conn = pickle.loads(pickle.dumps(conn)) if pickled else copy.deepcopy(conn)
            f = conn.pipeline[0]
        rule = f.learning_rule
        f.range[1].mul_(0.5)
        rule.tc_plus *= 0.5
        rule.tc_minus *= 0.5
        _learn(conn, activity, reward=1.0)
        assert (f.bounds[1] == f.range[1]).all()
        want = torch.exp(-rule.dt / rule.tc_plus)
        assert torch.equal(rule._decay_plus, want)


def test_a_limit_written_through_data_is_seen_after_normalize():
    """As the CHANGELOG says; ``Network.run`` ends with ``normalize``.

    Caught: limits kept that were made with the signs.
    """
    limit = torch.ones(N_IN, N_OUT)
    f = tf.Weight("w", _uniform(N_IN, N_OUT), range=[0.0, limit], enforce_polarity=True)
    conn = _connection(f)
    assert (f.bounds[1] == 1).all()
    limit.data.mul_(0.5)
    conn.normalize()
    assert (f.bounds[1] == 0.5).all()


class _Stop(Monitor):
    """Stops a run after its second step, as Ctrl-C would."""

    def record(self):
        self.steps = getattr(self, "steps", 0) + 1
        if self.steps == 2:
            raise KeyboardInterrupt


@pytest.mark.parametrize("reset", [False, True])
@pytest.mark.parametrize("written", ["weight", "limit", "mask"])
def test_a_run_after_one_that_was_stopped(written, reset):
    """It sees what was written through ``.data``, as after a run that ended.

    Caught: a stop forgets nothing of what a connection remembers; only the combined
    weights; all but one of the three.
    """
    limit, mask = torch.ones(N_IN, N_OUT), _uniform(N_IN, N_OUT) < 0.3
    more = {}
    if written == "limit":  # with the signs held, new limits are made from them
        more = dict(learning_rule=M.PostPre, nu=NU, enforce_polarity=True)
    elif written == "mask":
        more = dict(mask=mask)
    value = _uniform(N_IN, N_OUT).masked_fill(mask, 0)
    pipeline = [tf.Weight("w", value, range=[0.0, limit], **more)]
    if written == "weight":  # two features: their product is kept
        pipeline.append(tf.Intensity("i", _uniform(N_IN, N_OUT)))

    net = Network(dt=1.0)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    net.add_layer(LIFNodes(n=N_OUT, traces=True), "out")
    conn = _connection(*pipeline, layers=tuple(net.layers.values()))
    net.add_connection(conn, "in", "out")
    spikes = {"in": _uniform(6, 1, N_IN) < 0.7}
    net.run(spikes, 6)
    net.add_monitor(_Stop(conn, []), "stop")
    with pytest.raises(KeyboardInterrupt):
        net.run(spikes, 6)
    del net.monitors["stop"]
    ended = copy.deepcopy(net)
    ended.connections["in", "out"].normalize()

    runs = []
    for each in (net, ended):
        f = each.connections["in", "out"].pipeline[0]
        if written == "limit":
            f.range[1].data.fill_(0.01)
        else:
            f.value.data.fill_(0.9)
        if reset:
            each.reset_state_variables()
        each.add_monitor(Monitor(each.layers["out"], ["v"], time=6), "v")
        each.add_monitor(Monitor(f, ["value"], time=6), "w")
        each.run(spikes, 6)
        runs.append([each.monitors["v"].get("v"), each.monitors["w"].get("value")])
    for stopped, whole in zip(*runs):
        assert torch.equal(stopped, whole)
    if written == "limit":
        assert (runs[0][1][0] <= 0.01).all()


def test_a_step_by_hand_before_a_run_can_pass_its_gradient_back():
    """A run that ends as usual writes a mask only where that is needed.

    Caught: the start of every run forgets that the mask holds, so its first step writes
    into weights that the gradient still needs.
    """
    mask = _uniform(N_IN, N_OUT) < 0.3
    conn = _connection(tf.Weight("w", _uniform(N_IN, N_OUT), mask=mask))
    net = Network(dt=1.0)
    net.add_layer(conn.source, "in"), net.add_layer(conn.target, "out")
    net.add_connection(conn, "in", "out")
    s = _uniform(1, N_IN).requires_grad_()
    out = conn.compute(s)
    net.run({"in": _uniform(3, 1, N_IN) < 0.5}, 3)
    out.sum().backward()
    assert torch.allclose(s.grad[0], conn.w.sum(1))


def test_monitors():
    """``Monitor`` reads ``w``. ``NetworkMonitor`` records it by default only for the
    connections made by an ``MCC_`` function, as for the old classes.

    Caught: recording the weights of every multicompartment connection at every step.
    """
    net = Network(dt=1.0)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    for name in ("moved", "plain"):
        net.add_layer(LIFNodes(n=N_OUT, traces=True), name)
    source = net.layers["in"]
    moved = MCC_Connection(source, net.layers["moved"], w=_uniform(N_IN, N_OUT))
    plain = _connection(tf.Weight("w", WEIGHTS), layers=(source, net.layers["plain"]))
    net.add_connection(moved, "in", "moved")
    net.add_connection(plain, "in", "plain")
    net.add_monitor(NetworkMonitor(net, time=4), "default")
    net.add_monitor(NetworkMonitor(net, state_vars=["w"]), "named")
    net.add_monitor(Monitor(plain, ["w"], time=4), "one")
    for _ in range(2):
        net.run({"in": _uniform(4, 1, N_IN) < 0.5}, 4)
        default, named = (net.monitors[k].get() for k in ("default", "named"))
        assert default[("in", "moved")]["w"].shape == (4, N_IN, N_OUT)
        assert "w" not in default[("in", "plain")]
        assert named[("in", "plain")]["w"].shape == (4, N_IN, N_OUT)
        assert torch.equal(net.monitors["one"].get("w")[-1], WEIGHTS)
        for k in ("default", "named", "one"):
            net.monitors[k].reset_state_variables()


@pytest.mark.parametrize("time", [None, 4])
@pytest.mark.parametrize("kind", ["feature", MCC_SparseConnection, SparseConnection])
def test_network_monitor_records_sparse_weights(kind, time):
    """As dense ones, of the step they belong to.

    Caught: the sparse tensor added to the recording, which raises an error.
    """
    net = Network(dt=1.0)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    net.add_layer(LIFNodes(n=N_OUT, traces=True, thresh=-64.0), "out")
    layers = (net.layers["in"], net.layers["out"])
    if kind == "feature":
        opts = dict(learning_rule=M.PostPre, nu=NU, sparse=True)
        conn = _connection(tf.Weight("w", WEIGHTS.clone(), **opts), layers=layers)
    else:
        conn = kind(*layers, w=WEIGHTS.clone())
    net.add_connection(conn, "in", "out")
    net.add_monitor(NetworkMonitor(net, state_vars=["w"], time=time), "all")
    want = []
    for x in _uniform(4, 1, N_IN) < 0.5:
        net.run({"in": x[None]}, 1)
        want.append(conn.w.to_dense())
    got = net.monitors["all"].get()[("in", "out")]["w"]
    assert torch.equal(got, torch.stack(want))
    assert (got[0] != got[-1]).any() == (kind == "feature")


def test_network_monitor_records_b_where_there_is_one():
    """Caught: an error for the connection that has none."""
    net = Network(dt=1.0)
    for name, layer in (("in", Input(n=N_IN)), ("a", LIFNodes(n=N_OUT))):
        net.add_layer(layer, name)
    net.add_layer(LIFNodes(n=N_OUT), "b")
    b = torch.ones(N_OUT)
    for name, given in (("a", None), ("b", b)):
        layers = (net.layers["in"], net.layers[name])
        net.add_connection(MCC_Connection(*layers, w=WEIGHTS, b=given), "in", name)
    net.add_monitor(NetworkMonitor(net, state_vars=["b"]), "all")
    net.run({"in": torch.ones(3, 1, N_IN)}, 3)
    got = net.monitors["all"].get()
    assert "b" not in got[("in", "a")]
    assert torch.equal(got[("in", "b")]["b"], b.expand(3, N_OUT))


def test_network_monitor_records_what_the_first_step_makes():
    """``activity`` of a connection with ``traces=True`` is None until then.

    Caught: left out for good, without a message.
    """
    net = Network(dt=1.0)
    layers = Input(n=N_IN), LIFNodes(n=N_OUT)
    for name, layer in zip(("in", "out"), layers):
        net.add_layer(layer, name)
    conn = _connection(tf.Weight("w", WEIGHTS), layers=layers, traces=True)
    net.add_connection(conn, "in", "out")
    net.add_monitor(NetworkMonitor(net, state_vars=["activity"]), "all")
    net.run({"in": torch.ones(3, 1, N_IN)}, 3)
    got = net.monitors["all"].get()[("in", "out")]["activity"]
    assert not got[0].any()  # the spikes of the first step arrive in the second
    torch.testing.assert_close(got[1:], WEIGHTS.sum(0).expand(2, 1, N_OUT))


# --- The functions that take the old arguments ----------------------------------------


@pytest.mark.parametrize("limits", [{}, {"wmin": -0.5, "wmax": 2.0}, {"wmin": 0.3}])
@pytest.mark.parametrize(
    "old, new",
    [(Connection, MCC_Connection), (MeanFieldConnection, MCC_MeanFieldConnection)],
)
def test_default_weights_are_the_same_draw(old, new, limits):
    """Caught: another formula, or another number of draws."""
    made = []
    for cls in (old, new):
        torch.manual_seed(3)
        made.append((cls(*_layers(), **limits).w, torch.rand(1)))
    assert torch.equal(made[0][0], made[1][0]) and torch.equal(made[0][1], made[1][1])


def test_default_mean_field_weight_starts_inside_its_limits():
    """The old class draws from a normal distribution and can start outside."""
    for seed in range(40):
        torch.manual_seed(seed)
        conn = MCC_MeanFieldConnection(*_layers(), wmin=0.0, wmax=0.05)
        assert 0.0 <= conn.w <= 0.05


@pytest.mark.parametrize("bound", ["wmin", "wmax"])
@pytest.mark.parametrize("w", [None, 0.5, torch.tensor(0.5), torch.tensor([0.5])])
def test_mean_field_weight_with_a_limit_per_target(w, bound):
    """One weight for all targets that the limits make different, like the old class.

    Caught: the clamped weights read as one per sample.
    """
    start = 0.0 if bound == "wmax" else 0.9
    limit = {bound: start + 0.1 * torch.arange(1.0, N_OUT + 1) / N_OUT}
    s = (_uniform(3, N_IN) < 0.5).float()
    out = []
    for cls in (MeanFieldConnection, MCC_MeanFieldConnection):
        torch.manual_seed(0)
        given = w if w is None else torch.as_tensor(w).clone()
        conn = cls(*_layers(3), w=given, **limit)
        out += [conn.compute(s), conn.w]
    assert torch.equal(out[0], out[2]) and torch.equal(out[1], out[3])


def test_mean_field_weight_in_a_list_of_one():
    """Caught: taken for weights that are too few to normalize."""
    s, out = (_uniform(3, N_IN) < 0.5).float(), []
    for cls in (MeanFieldConnection, MCC_MeanFieldConnection):
        conn = cls(*_layers(3), w=torch.tensor([0.5]), norm=3.0)
        conn.normalize()
        out.append(conn.compute(s).expand(3, N_OUT))  # the old class gives one column
    assert torch.equal(*out)


@pytest.mark.parametrize(
    "nu",
    [np.float32(0.02), np.array(NU), np.array(0.02), torch.tensor(NU), list(NU)],
    ids=["number", "array", "array of one", "tensor", "list"],
)
def test_old_arguments_from_numpy(nu):
    """Caught: an error for a form that the old class or the rule takes."""
    plain = NU if len(np.atleast_1d(nu)) == 2 else 0.02
    out = []
    for cls, rule, nu in (
        (Connection, L.PostPre, plain),
        (MCC_Connection, M.PostPre, nu),
    ):
        w = _uniform(N_IN, N_OUT)
        conn = cls(*_layers(), w=w, nu=nu, norm=np.float32(3.0), update_rule=rule)
        conn.dt = 1.0
        for activity in _activity(3):
            _learn(conn, activity)
            conn.normalize()
        out.append(conn.w)
    assert torch.equal(*out) and not torch.equal(out[0], _uniform(N_IN, N_OUT))


def test_window_applies_the_current_weights():
    """A CSRM target, while the weights change: as the old ``Connection``.

    Caught: past outputs, which keep the weights of their own step.
    """
    w0, b = _uniform(N_IN, N_OUT), _uniform(N_OUT, seed=1)
    runs = []
    for cls in (Connection, MCC_Connection):
        conn = cls(*_csrm_layers(), w=w0.clone(), b=b.clone())
        out = []
        for t in range(5):
            out.append(conn.compute_window(_uniform(1, N_IN, seed=t) < 0.5))
            conn.w *= 0.9
        runs.append(torch.stack(out))
    assert torch.equal(*runs)


@pytest.mark.parametrize("rule", [None, *RULES])
@pytest.mark.parametrize("sparse", [False, True])
def test_one_set_of_weights_with_a_batch_dimension(rule, sparse):
    """A value of shape ``[1, source, target]`` is one set of weights for every sample.

    Caught: the set taken for that of a batch of one.
    """
    activity, out = _activity(4, batch=3), []
    for w in (_uniform(N_IN, N_OUT), _uniform(N_IN, N_OUT)[None]):
        f = tf.Weight(
            "w",
            w,
            sparse=sparse,
            learning_rule=rule and RULES[rule],
            nu=NU,
            range=[0, 1],
        )
        conn = _connection(f, tf.Intensity("i", w * 0.5), batch=3)
        start = conn.w.to_dense().clone()
        for step in activity:
            _learn(conn, step, reward=0.5)
        assert (rule is None) == torch.equal(conn.w.to_dense(), start)
        out.append((conn.compute(activity[0][0]), conn.w.to_dense().view(N_IN, N_OUT)))
    for a, b in zip(*out):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


BATCH_FORMS = {
    "dense": {},
    "sparse": {"sparse": True},
    "averaged": {"average_update": 2},
    "own reduction": {"reduction": lambda x, dim: x.mean(dim)},
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sizes", [(4, 1), (1, 4), (2, 3)])
@pytest.mark.parametrize(
    "rule, form",
    [
        (rule, form)
        for rule in RULES
        for form in BATCH_FORMS
        if form != "averaged" or rule in ("PostPre", *REWARD_RULES)
    ],
)
def test_other_batch_size_in_the_next_run(rule, form, sizes, device):
    """The next run learns as in a new network that starts from the same weights. Before
    0.4.0 ``MSTDP`` raised an error, or on a GPU learned wrong weights without one.

    Caught: the traces of another batch size kept.
    """
    options = {k: v for k, v in BATCH_FORMS[form].items() if k != "average_update"}
    average = {k: v for k, v in BATCH_FORMS[form].items() if k == "average_update"}

    def network(batch, w):
        net = Network(dt=1.0, batch_size=batch)
        net.add_layer(Input(n=N_IN, traces=True), "in")
        net.add_layer(LIFNodes(n=N_OUT, traces=True, thresh=-64.0), "out")
        f = tf.Weight("w", w, learning_rule=RULES[rule], nu=NU, range=[0, 1], **options)
        layers = (net.layers["in"], net.layers["out"])
        conn = MulticompartmentConnection(
            *layers, device=device, pipeline=[f], **average
        )
        net.add_connection(conn, "in", "out")
        return net.to(device), conn

    def run(net, batch, seed):
        x = _uniform(8, batch, N_IN, seed=seed) < 0.5
        net.run({"in": x.to(device)}, 8, reward=0.5)

    net, conn = network(sizes[0], _uniform(N_IN, N_OUT, low=0.3, high=0.7))
    run(net, sizes[0], seed=1)
    if average:  # the mean of the last changes goes on otherwise
        net.reset_state_variables()
    start = conn.w.to_dense().clone()
    other, fresh = network(sizes[1], start.clone())
    run(net, sizes[1], seed=2)
    run(other, sizes[1], seed=2)
    assert not torch.equal(conn.w.to_dense(), start)
    assert torch.equal(conn.w.to_dense(), fresh.w.to_dense())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("rule", RULES)
def test_other_number_type_in_the_middle(rule, sparse, batch, device):
    """After ``.double()`` or ``.half()`` the weights have the new type and learn the same,
    up to rounding.

    Caught: the traces of a rule changed with them, which it then cannot multiply with
    the spikes.
    """
    steps = _activity(12, batch=batch)

    def train(dtype, **opts):
        w = 0.1 + 0.8 * _uniform(N_IN, N_OUT)
        opts.update(learning_rule=RULES[rule], nu=NU, range=[0, 1], sparse=sparse)
        conn = _connection(tf.Weight("w", w, **opts), batch=batch).to(device)
        for t, (s_pre, s_post, *x) in enumerate(steps):
            if t == 6:
                conn.to(dtype)
            x = [trace.to(dtype) if t >= 6 else trace for trace in x]
            activity = [a.to(device) for a in (s_pre, s_post, *x)]
            _learn(conn, activity, reward=0.6)
        assert conn.w.dtype == dtype
        return conn.w.to_dense().double()

    averages = [{}] + [{"average_update": 3}] * (rule in ("PostPre", *REWARD_RULES))
    for opts in averages:
        want = train(torch.float32, **opts)
        for dtype, atol in ((torch.float64, 1e-6), (torch.float16, 5e-3)):
            got = train(dtype, **opts)
            torch.testing.assert_close(got, want, rtol=0, atol=atol)


def test_window_with_weights_per_sample():
    """The slow path of the window agrees with single steps."""
    conn = MCC_Connection(*_csrm_layers(2), w=_uniform(N_IN, N_OUT))
    conn.append_pipeline(tf.Intensity("i", _uniform(2, N_IN, N_OUT, seed=3)))
    conn.append_pipeline(tf.Bias("offset", _uniform(N_IN, N_OUT, seed=4)))
    s = [_uniform(2, N_IN, seed=t) < 0.5 for t in range(3)]
    for x in s:
        window = conn.compute_window(x)
    want = torch.stack([conn.compute(x) for x in s], 1)
    torch.testing.assert_close(window[:, -3:], want)


def test_moved_connection_keeps_the_old_habits():
    """``update()`` by hand learns, unless told not to; ``decay`` never did anything."""
    w0 = _uniform(N_IN, N_OUT)
    kw = dict(w=w0.clone(), update_rule=M.PostPre, nu=1e-2)
    conn = MCC_Connection(*_layers(), **kw)
    conn.source.s, conn.target.s, conn.source.x, conn.target.x = _activity(1)[0]
    conn.update(learning=False)
    assert torch.equal(conn.w, w0)
    conn.update()
    assert not torch.equal(conn.w, w0)
    assert isinstance(conn, MulticompartmentConnection)

    plain = _connection(tf.Weight("w", w0.clone(), learning_rule=M.PostPre, nu=NU))
    plain.source.s, plain.target.s, plain.source.x, plain.target.x = _activity(1)[0]
    plain.update()
    assert torch.equal(plain.w, w0)
    with pytest.warns(UserWarning, match="weight_decay"):
        MCC_Connection(*_layers(), decay=0.1)


# --- The four changes of results in 0.4.0 ---------------------------------------------


@pytest.mark.parametrize("how", ["feature", "function"])
def test_learning_adds_no_weights_to_a_sparse_connection(how):
    """Only the entries that are stored at the start learn.

    Caught: the update of the full matrix, as before 0.4.0.
    """
    w0 = _uniform(N_IN, N_OUT) * (_uniform(N_IN, N_OUT, seed=5) < 0.4)
    options = {"nu": NU}
    if how == "feature":
        f = tf.Weight("w", w0.clone(), sparse=True, learning_rule=M.PostPre, **options)
        conn = _connection(f, batch=2)
    else:
        layers = _layers(2)
        conn = MCC_SparseConnection(*layers, w=w0, update_rule=M.PostPre, **options)
    for activity in _activity(5, batch=2):
        _learn(conn, activity)
    w = conn.w.to_dense()
    assert not w[w0 == 0].any()
    assert (w[w0 != 0] != w0[w0 != 0]).any()


@pytest.mark.parametrize("rule", RULES)
def test_every_source_neuron_keeps_one_sign(rule):
    """Dale's principle: at the start, and at every step of learning.

    Caught: a sign per synapse, as before 0.4.0; the sign taken along the targets; the
    caller's tensor changed.
    """
    given = _uniform(N_IN, N_OUT, low=-1.0)
    w0 = given.clone()
    own = {} if rule != "DiehlAndCook" else {"x_tar": 0.4}
    f = tf.Weight(
        "w",
        w0,
        range=[-1, 1],
        learning_rule=RULES[rule],
        nu=(0.4, 0.4),
        enforce_polarity=True,
        **own,
    )
    conn = _connection(f)
    assert torch.equal(w0, given)
    excitatory = given.sum(1, keepdim=True) >= 0
    assert 0 < excitatory.sum() < N_IN
    start = torch.where(excitatory, given.clamp(min=0), given.clamp(max=0))
    assert torch.equal(conn.w, start)
    grew = torch.zeros_like(given, dtype=torch.bool)
    for t, activity in enumerate(_activity(20)):
        kw = {"reward": (-1.0) ** t} if rule in REWARD_RULES else {}
        _learn(conn, activity, **kw)
        sign = torch.where(excitatory, conn.w, -conn.w)
        assert (sign >= 0).all(), t
        grew |= (start == 0) & (sign > 0)
    assert grew.any()  # a weight that starts at 0 can grow on its neuron's side


def test_readings_of_enforce_polarity():
    """Caught: everything but ``False`` itself taken for ``True``; numbers taken for
    signs."""
    w = _uniform(N_IN, N_OUT, low=-1.0)
    signs = [[n % 2 == 0] for n in range(N_IN)]

    def weights(how):
        return _connection(tf.Weight("w", w, enforce_polarity=how)).w

    for off in (False, None, 0, np.bool_(False), torch.tensor(False)):
        assert torch.equal(weights(off), w)
    for on in (1, np.bool_(True), torch.tensor(True)):
        assert torch.equal(weights(on), weights(True))
    for given in (signs, np.array(signs)):
        assert torch.equal(weights(given), weights(torch.tensor(signs)))
    with pytest.raises(TypeError, match="bool tensor"):
        weights(torch.ones(N_IN, 1))


def test_signs_given_by_hand():
    """A bool tensor gives the signs; the old ``Dales_rule`` arrives this way."""
    signs = torch.arange(N_IN) % 2 == 0
    signs = signs.view(-1, 1).expand(N_IN, N_OUT)
    w = _uniform(N_IN, N_OUT, low=-1.0)
    for conn in (
        _connection(tf.Weight("w", w, enforce_polarity=signs)),
        MCC_Connection(*_layers(), w=w, Dales_rule=signs),
    ):
        assert torch.equal(conn.w, torch.where(signs, w.clamp(min=0), w.clamp(max=0)))


@pytest.mark.parametrize("n_out", [N_IN, N_OUT])
@pytest.mark.parametrize("shape", ["source", "target", "target, 1", "source, 2"])
def test_signs_in_an_unclear_form_are_refused(shape, n_out):
    """One list of signs would count per target neuron, also in a square connection,
    where it looks right.

    Caught: every form that broadcasts taken.
    """
    size = {
        "source": (N_IN,),
        "target": (n_out,),
        "target, 1": (n_out, 1),
        "source, 2": (N_IN, 2),
    }[shape]
    if size == (N_IN, 1):
        pytest.skip("one sign per source neuron is the right form")
    signs, w = torch.arange(int(np.prod(size))).view(size) % 2 == 0, torch.ones(
        N_IN, n_out
    )
    for build in (
        lambda: _connection(
            tf.Weight("w", w, enforce_polarity=signs), layers=_layers(n_out=n_out)
        ),
        lambda: MCC_Connection(*_layers(n_out=n_out), w=w, Dales_rule=signs),
    ):
        with pytest.raises(ValueError, match=r"\[source, 1\]"):
            build()


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("learning", [False, True])
def test_network_masks_act_on_the_weights(learning, sparse):
    """``Network.run(masks=...)``: masked weights are 0 after every step.

    Caught: the masks ignored, as before 0.4.0.
    """
    net = Network(dt=1.0, learning=learning)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    net.add_layer(LIFNodes(n=N_OUT, traces=True, thresh=-64.0), "out")
    f = tf.Weight("w", WEIGHTS.clone(), learning_rule=M.PostPre, nu=NU, sparse=sparse)
    conn = _connection(f, layers=(net.layers["in"], net.layers["out"]))
    net.add_connection(conn, "in", "out")
    mask = _uniform(N_IN, N_OUT) < 0.5
    x = _uniform(6, 1, N_IN, seed=1) < 0.5
    net.run({"in": x}, 6, masks={("in", "out"): mask})
    w = conn.w.to_dense()
    assert not w[mask].any() and w[~mask].all()
    assert torch.equal(w[~mask], WEIGHTS[~mask]) != learning


def test_mask_on_weights_made_in_inference_mode():
    """The next step sees it, although torch keeps no count of changes for them.

    Caught: the output of before the mask.
    """
    with torch.inference_mode():
        conn = _connection(*_pair())
        s, mask = torch.ones(1, N_IN), _uniform(N_IN, N_OUT) < 0.5
        conn.compute(s)
        conn.update(learning=False, mask=mask)
        want = (_uniform(N_IN, N_OUT) * ~mask * conn.pipeline[1].value).sum(0)
        torch.testing.assert_close(conn.compute(s)[0], want)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_in", [1, 3])
@pytest.mark.parametrize("copies, batch", [(2, 4), (4, 2), (4, 1)])
def test_run_refuses_weights_for_another_number_of_samples(copies, batch, n_in, device):
    """One weight set per sample, and a run with more or fewer samples than sets.

    Caught: no check. With one source neuron, ``torch.bmm`` on a GPU (torch 2.13 to 2.16)
    gives the samples without weights what lies behind the weights in memory.
    """
    network = Network(batch_size=batch)
    network.add_layer(Input(n=n_in), name="X")
    network.add_layer(LIFNodes(n=N_OUT), name="Y")
    weights = tf.Weight("w", torch.ones(copies, n_in, N_OUT))
    conn = MulticompartmentConnection(*network.layers.values(), "cpu", [weights])
    network.add_connection(conn, "X", "Y")
    network.to(device)
    spikes = torch.ones(2, batch, n_in, dtype=torch.bool, device=device)
    with pytest.raises(ValueError, match=f"{copies} samples.*batch of {batch}"):
        network.run({"X": spikes}, time=2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batches", [(4, 1), (1, 4)])
@pytest.mark.parametrize("stored", [False, True])
def test_corr_refuses_unequal_numbers_of_samples(stored, batches, device):
    """For a learning rule of your own that keeps a trace from a run with another batch.

    Caught: no check. ``torch.bmm`` on a GPU then reads past the end of the smaller one
    (torch 2.14), and for stored entries the one sample counts for all.
    """
    shape = _connection(*_pair()).topology
    pre = torch.ones(batches[0], N_IN, device=device)
    post = torch.ones(batches[1], N_OUT, device=device)
    entries = torch.zeros(2, 1, dtype=torch.long, device=device) if stored else None
    with pytest.raises(ValueError, match="samples"):
        shape.corr(pre, post, entries)
