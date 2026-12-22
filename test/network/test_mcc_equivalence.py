"""Old connection classes against their multicompartment twins.

Each case builds the same seeded network twice: once with an old connection
(``Connection``, ``SparseConnection``, ``MeanFieldConnection``) and once with the
``MulticompartmentConnection`` pipeline meant to replace it. Both run on their own
copy of the same input in three chunks. The reward changes sign between chunks, and
the network is reset before the last one. The output spikes and voltages of every
step and the weights after each chunk must be equal with ``torch.equal`` at batch
size 1 (PLAN.md, rule 3). Where the two sides run different arithmetic for the same
formula, spikes must be equal and the rest within a stated tolerance.

Pairs that do not match on 2cbbd81 are strict expected failures, with the gap
measured in Stage 1 (logs/mcc_2026-12/stage-1/inventory.md). When a later stage
makes one match, its marker fails and must be removed. A strict marker hides any
other change to the same pair, so each has a companion test, outside the marker,
that pins what holds today.

Caught (33 deliberate wrong changes, one at a time, 2026-12-22; 30 fail a test here):

* matching pairs: sign, ``x_tar``, ``mu`` or rate errors in one rule, a dropped clamp
  bound, decay after the clamp, a fold cache kept through learning;
* ``dt=0.5``: MSTDPET without ``dt`` in the update or in the trace decay;
* the reset: MSTDPET keeping its eligibility trace, MSTDP keeping P+ and P-;
* the long run: MSTDPET losing its trace at step 200;
* the pins: MSTDP with the reward sign flipped on either side, the mean-field class
  doubled, the MeanField feature summing, either normalization changed, old NoOp
  without decay, old dense Hebbian with a doubled pre term;
* the options: ``sparse_compute`` halving the output, sparse ``norm`` doubled.

Not caught: the sparse Hebbian rates and the inverted polarity check, because that code
crashes or updates an unread copy today (see their markers); MSTDP keeping the previous
spikes at a reset, which changes nothing because P+ and P- are zero then.
"""

import pytest
import torch

from bindsnet.learning import MCC_learning as M
from bindsnet.learning import learning as L
from bindsnet.network import Network
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import (
    Connection,
    MeanFieldConnection,
    MulticompartmentConnection,
    SparseConnection,
)

N_IN, N_OUT, STEPS = 40, 12, 60
NU = (1e-2, 2e-2)  # unequal, so a swapped pre/post rate shows
REWARDS = (0.7, -0.4, 0.9)  # one per chunk; the sign change catches a dropped reward
RULES = {
    "NoOp": (None, None),
    "PostPre": (L.PostPre, M.PostPre),
    "Hebbian": (L.Hebbian, M.Hebbian),
    "DiehlAndCook": (L.DiehlAndCook, M.DiehlAndCook),
    "MSTDP": (L.MSTDP, M.MSTDP),
    "MSTDPET": (L.MSTDPET, M.MSTDPET),
}
REWARD_RULES = ("MSTDP", "MSTDPET")
RULE_KWARGS = {"DiehlAndCook": {"x_tar": 0.2}}
MEANFIELD_SCALE = 10.0  # mean(s) is about 0.3: unit weights never make a spike


class EmptyComparison(Exception):
    """The run cannot show a difference. Not an AssertionError or a RuntimeError, so
    no expected-failure marker can hide it."""


def _data(kind, low, steps):
    g = torch.Generator().manual_seed(1)
    w0 = low + (1.0 - low) * torch.rand(N_IN, N_OUT, generator=g)
    if kind == "meanfield":
        w0 = MEANFIELD_SCALE * w0[0]
    x = torch.rand(len(REWARDS) * steps, 1, N_IN, generator=g) < 0.3
    return w0, x


def _network(dt):
    net = Network(dt=dt, batch_size=1)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    net.add_layer(LIFNodes(n=N_OUT, traces=True), "out")
    return net


def _old(kind, rule, w0, low, dt, decay=0.0, norm=None, **rule_kw):
    net = _network(dt)
    old_rule = RULES[rule][0]
    high = MEANFIELD_SCALE if kind == "meanfield" else 1.0
    kw = dict(wmin=low, wmax=high, update_rule=old_rule, weight_decay=decay, norm=norm)
    if old_rule is not None:
        kw.update(nu=NU, **{**RULE_KWARGS.get(rule, {}), **rule_kw})
    cls = {
        "dense": Connection,
        "sparse": SparseConnection,
        "meanfield": MeanFieldConnection,
    }[kind]
    conn = cls(net.layers["in"], net.layers["out"], w=w0.clone(), **kw)
    net.add_connection(conn, "in", "out")
    return net, lambda: conn.w.to_dense()


def _new(kind, rule, w0, low, dt, decay=0.0, norm=None, twin_kw=None, **rule_kw):
    """``twin_kw``: options that only the multicompartment side has."""
    net = _network(dt)
    new_rule = RULES[rule][1]
    twin_kw = dict(twin_kw or {})
    conn_kw = {k: twin_kw.pop(k) for k in ("sparse_compute",) if k in twin_kw}
    high = MEANFIELD_SCALE if kind == "meanfield" else 1.0
    kw = dict(range=[low, high], learning_rule=new_rule, decay=decay, norm=norm)
    kw.update(twin_kw)
    if new_rule is not None:
        kw.update(nu=list(NU), **{**RULE_KWARGS.get(rule, {}), **rule_kw})
    if kind == "meanfield":
        # A plain weight of w / n: the same function as the old class in exact math.
        value = (w0 / N_IN).expand(N_IN, N_OUT).clone()
    else:
        value = w0.clone()
    weight = tf.Weight("w", value, sparse=kind == "sparse", **kw)
    conn = MulticompartmentConnection(
        net.layers["in"], net.layers["out"], device="cpu", pipeline=[weight], **conn_kw
    )
    net.add_connection(conn, "in", "out")
    if kind == "meanfield":
        return net, lambda: weight.value[0, :] * N_IN
    return net, lambda: weight.value.to_dense().reshape(-1, N_IN, N_OUT)[0]


def _run(built, rule, x, dt, reference=True):
    """Spikes and voltages of every step, and weights after each chunk.

    The reference side must learn. A twin that does not is left to the comparison.
    """
    net, weights = built
    x = x.clone()  # a reset zeroes the last input step in the caller's tensor
    steps = len(x) // len(REWARDS)
    net.add_monitor(Monitor(net.layers["out"], ["s", "v"], time=steps), "out")
    start = weights().clone()
    record = []
    for chunk, reward in enumerate(REWARDS):
        if chunk == len(REWARDS) - 1:
            net.reset_state_variables()
        kw = {"reward": reward} if rule in REWARD_RULES else {}
        inputs = {"in": x[chunk * steps : (chunk + 1) * steps]}
        net.run(inputs=inputs, time=steps * dt, **kw)
        mon = net.monitors["out"]
        s, v = mon.get("s").clone(), mon.get("v").clone()
        if len(s) != steps or not s.any():
            raise EmptyComparison(
                f"chunk {chunk}: {len(s)} steps, {int(s.sum())} spikes"
            )
        record.append((s, v, weights().clone()))
        mon.reset_state_variables()
    if reference and rule != "NoOp" and torch.equal(start, record[-1][2]):
        raise EmptyComparison("the weights never changed")
    return record


def _assert_same(a, b, w_atol=0.0, v_atol=0.0):
    """Equal spikes; weights and voltages equal, or within the tolerances given."""
    for chunk, ((s0, v0, w0), (s1, v1, w1)) in enumerate(zip(a, b, strict=True)):
        assert torch.equal(s0, s1), f"spikes differ in chunk {chunk}"
        for name, p, q, atol in (("weights", w0, w1, w_atol), ("v", v0, v1, v_atol)):
            gap = (p - q).abs().max()
            assert gap <= atol, f"{name} differ in chunk {chunk}: max {gap:.3g}"


def _compare(kind, rule, low=0.0, dt=1.0, steps=STEPS, w_atol=0.0, v_atol=0.0, **kw):
    w0, x = _data(kind, low, steps)
    twin_kw = kw.pop("twin_kw", None)
    old = _run(_old(kind, rule, w0, low, dt, **kw), rule, x, dt)
    twin = _new(kind, rule, w0, low, dt, twin_kw=twin_kw, **kw)
    new = _run(twin, rule, x, dt, reference=False)
    _assert_same(old, new, w_atol, v_atol)


def _known_gap(reason, raises):
    return pytest.mark.xfail(reason=reason, raises=raises, strict=True)


MSTDP_DRIFT = _known_gap(
    "MCC MSTDP uses a fused rank-1 update; the weights differ from the old rule by "
    "about 2e-7 after 60 steps and 1.2e-6 after 2000 (spikes still equal)",
    AssertionError,
)
SPARSE_CRASH = _known_gap(
    "MCC rule crashes on a sparse Weight (Hebbian: add(sparse, dense); MSTDP: "
    "eligibility shape [1, src, tgt] against [src, tgt])",
    RuntimeError,
)
KNOWN_GAPS = {
    ("dense", "MSTDP"): MSTDP_DRIFT,
    ("sparse", "Hebbian"): SPARSE_CRASH,
    ("sparse", "MSTDP"): SPARSE_CRASH,
}
CASES = [
    pytest.param(kind, rule, marks=KNOWN_GAPS.get((kind, rule), ()))
    for kind in ("dense", "sparse")
    for rule in RULES
]


# --- Pairs that must match -----------------------------------------------------------


@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("kind, rule", CASES)
def test_twin_matches_old_class(kind, rule, dt):
    _compare(kind, rule, dt=dt)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_twin_matches_with_weight_decay(kind):
    """Old ``weight_decay`` and the feature's ``decay`` scale the weights alike."""
    _compare(kind, "PostPre", decay=1e-3)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_twin_matches_with_weight_dependence(kind):
    """``mu`` other than 1 takes a separate branch of ``DiehlAndCook``."""
    _compare(kind, "DiehlAndCook", mu=2.0)


def test_twin_matches_with_normalization():
    """Old ``norm`` and the feature's ``norm`` rescale alike after each run."""
    _compare("dense", "PostPre", norm=4.0)


def test_twin_matches_over_a_long_run():
    """A fault that starts late, or grows slowly, is unseen in 60-step chunks."""
    _compare("dense", "MSTDPET", steps=400)


# --- Twin options and pairs that run different arithmetic ----------------------------


def test_sparse_compute_matches_old_class():
    """``sparse_compute=True`` multiplies only the rows of sources that spiked."""
    _compare(
        "dense",
        "PostPre",
        twin_kw={"sparse_compute": True},
        w_atol=1e-6,
        v_atol=1e-4,
    )


def test_sparse_twin_normalization_matches_old_dense():
    """Old ``SparseConnection.normalize`` raises, so the sparse twin is compared with
    the old dense class."""
    w0, x = _data("sparse", 0.0, STEPS)
    old = _run(_old("dense", "PostPre", w0, 0.0, 1.0, norm=4.0), "PostPre", x, 1.0)
    new = _run(_new("sparse", "PostPre", w0, 0.0, 1.0, norm=4.0), "PostPre", x, 1.0)
    _assert_same(old, new, w_atol=1e-6, v_atol=1e-4)


# --- Known gaps, each with a pin of what holds today ---------------------------------


@pytest.mark.parametrize("dt", [1.0, 0.5])
def test_mstdp_twin_is_within_rounding(dt):
    """Pin for the MSTDP drift."""
    _compare("dense", "MSTDP", dt=dt, w_atol=2e-6, v_atol=1e-4)


@pytest.mark.parametrize("rule", ["Hebbian", "MSTDP"])
def test_old_sparse_rules_match_old_dense(rule):
    """Pin for the sparse crashes: the old side they will be compared with."""
    w0, x = _data("dense", 0.0, STEPS)
    dense = _run(_old("dense", rule, w0, 0.0, 1.0), rule, x, 1.0)
    sparse = _run(_old("sparse", rule, w0, 0.0, 1.0), rule, x, 1.0)
    _assert_same(dense, sparse, w_atol=1e-6, v_atol=1e-4)


# The old MeanFieldConnection cannot learn (every rule but NoOp raises).
@_known_gap(
    "a plain weight of w / n is the same function, but sums w/n k times instead of "
    "multiplying k/n by w: rounding differs",
    AssertionError,
)
def test_meanfield_twin_matches():
    _compare("meanfield", "NoOp")


def test_meanfield_twin_is_within_rounding():
    """Pin for the mean-field rounding."""
    _compare("meanfield", "NoOp", w_atol=1e-5, v_atol=1e-4)


def _meanfield_outputs():
    """One step through the old class and through ``[MeanField(), Weight(w)]``."""
    w0, x = _data("meanfield", 0.0, STEPS)
    s = x[0]
    source, target = Input(n=N_IN), LIFNodes(n=N_OUT)
    old = MeanFieldConnection(source, target, w=w0.clone())
    new = MulticompartmentConnection(
        source,
        target,
        device="cpu",
        pipeline=[tf.MeanField(), tf.Weight("w", w0.expand(N_IN, N_OUT).clone())],
    )
    return w0, s, old.compute(s), new.compute(s)


@_known_gap(
    "MeanField feature computes mean(s) * (s @ W), the old class mean(s) * w: the "
    "output is k times the old one, k = number of spiking sources",
    AssertionError,
)
def test_meanfield_feature_matches():
    _, _, old, new = _meanfield_outputs()
    torch.testing.assert_close(new, old)


def test_meanfield_feature_is_k_times_the_old_class():
    """Pin for the mean-field feature: both sides against their own formula."""
    w0, s, old, new = _meanfield_outputs()
    k = int(s.sum())
    if k < 2:
        raise EmptyComparison(f"{k} spiking sources: k times and once look the same")
    torch.testing.assert_close(old[0], k / N_IN * w0)
    torch.testing.assert_close(new[0], k * (k / N_IN) * w0)


@_known_gap(
    "old NoOp applies weight_decay on every step; MCC NoOp does nothing, so the "
    "weights differ by 0.058 after 60 steps",
    AssertionError,
)
def test_twin_matches_decay_without_rule():
    _compare("dense", "NoOp", decay=1e-3)


def test_decay_without_rule_today():
    """Pin for the decay gap: the old weights shrink every step, the new never."""
    w0, x = _data("dense", 0.0, STEPS)
    old = _run(_old("dense", "NoOp", w0, 0.0, 1.0, decay=1e-3), "NoOp", x, 1.0)
    new = _run(_new("dense", "NoOp", w0, 0.0, 1.0, decay=1e-3), "NoOp", x, 1.0)
    for chunk, ((_, _, w_old), (_, _, w_new)) in enumerate(zip(old, new, strict=True)):
        steps = (chunk + 1) * STEPS
        torch.testing.assert_close(w_old, w0 * (1 - 1e-3) ** steps)
        assert torch.equal(w_new, w0)


POLARITY = {"low": 0.1, "twin_kw": {"enforce_polarity": True}}


@_known_gap(
    "Weight.compute replaces the feature's tensor when enforce_polarity is set, so "
    "the rule updates a copy that nothing reads and the weights never change",
    AssertionError,
)
@pytest.mark.parametrize("rule", [r for r in RULES if r != "NoOp"])
def test_twin_matches_with_enforce_polarity(rule):
    """With a lower bound above zero no weight can change sign, so the option must
    not change anything."""
    tolerance = {"w_atol": 2e-6, "v_atol": 1e-4} if rule == "MSTDP" else {}
    _compare("dense", rule, **POLARITY, **tolerance)


def test_enforce_polarity_without_learning():
    """Pin for the frozen weights: the output itself is right."""
    _compare("dense", "NoOp", **POLARITY)


def _normalized_signed_weights():
    """Weights in [-1, 1] after one ``normalize`` to 4 on each side."""
    w0, _ = _data("dense", -1.0, STEPS)
    (old, w_old), (new, w_new) = (
        build("dense", "NoOp", w0, -1.0, 1.0, norm=4.0) for build in (_old, _new)
    )
    for net in (old, new):
        net.connections[("in", "out")].normalize()
    return w0, w_old(), w_new()


@_known_gap(
    "the old class divides a column by the sum of absolute weights, the feature by "
    "the signed sum: weights in [-1, 1] normalized to 4 differ by up to 7.6",
    AssertionError,
)
def test_twin_matches_normalization_of_signed_weights():
    _, w_old, w_new = _normalized_signed_weights()
    torch.testing.assert_close(w_new, w_old)


def test_normalization_of_signed_weights_today():
    """Pin for the signed-weight gap: both sides against their own formula."""
    w0, w_old, w_new = _normalized_signed_weights()
    torch.testing.assert_close(w_old, 4.0 * w0 / w0.abs().sum(0))
    torch.testing.assert_close(w_new, 4.0 * w0 / w0.sum(0))
