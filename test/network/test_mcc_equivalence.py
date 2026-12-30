"""Old connection classes against their multicompartment twins.

Each case builds the same seeded network twice: once with an old connection
(``Connection``, ``SparseConnection``, ``MeanFieldConnection``) and once with what
replaces it: a ``MulticompartmentConnection`` with a ``Weight`` ("twin"), or the
``MCC_`` function that takes the old arguments ("moved"). Both run on their own
copy of the same input in three chunks. The reward changes sign between chunks, and
the network is reset before the last one. The output spikes and voltages of every
step and the weights after each chunk must be equal with ``torch.equal`` at batch
size 1. Where the two sides run different arithmetic for the same formula, spikes
must be equal and the rest within a stated tolerance.

Caught (44 deliberate wrong changes, one at a time, 2026-12-22; 43 fail a test here):

* matching pairs: sign, ``x_tar``, ``mu`` or rate errors in one rule, a dropped clamp
  bound, decay after the clamp, a fold cache kept through learning;
* ``dt=0.5``: MSTDPET without ``dt`` in the update or in the trace decay;
* the reset: MSTDPET keeping its eligibility trace, MSTDP keeping P+ and P-, ``Input``
  erasing the last step of the caller's tensor;
* the long run: MSTDPET losing its trace at step 200;
* the old side: MSTDP with the reward sign flipped, the mean-field class doubled, NoOp
  without decay, Hebbian with a doubled pre term;
* the options: ``sparse_compute`` halving the output, ``norm`` with the signed sum,
  ``enforce_polarity`` replacing the tensor or testing the wrong sign, ``decay`` without
  a rule ignored, or multiplying by 1 when it is not set;
* rewards per sample applied to one factor only or to the wrong sample; averages over one
  slot fewer or added one step late.

Not caught: MSTDP keeping the previous spikes at a reset, which changes nothing because
P+ and P- are zero then.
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
    MCC_Connection,
    MCC_MeanFieldConnection,
    MCC_SparseConnection,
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
CLASSES = {
    "dense": (Connection, MCC_Connection),
    "sparse": (SparseConnection, MCC_SparseConnection),
    "meanfield": (MeanFieldConnection, MCC_MeanFieldConnection),
}
MEANFIELD_SCALE = 10.0  # mean(s) is about 0.3: unit weights never make a spike


class EmptyComparison(Exception):
    """The run cannot show a difference."""


def _data(kind, low, steps, batch=1):
    g = torch.Generator().manual_seed(1)
    w0 = low + (1.0 - low) * torch.rand(N_IN, N_OUT, generator=g)
    if kind == "meanfield":
        w0 = MEANFIELD_SCALE * w0[0]
    x = torch.rand(len(REWARDS) * steps, batch, N_IN, generator=g) < 0.3
    return w0, x


def _network(dt, batch=1):
    net = Network(dt=dt, batch_size=batch)
    net.add_layer(Input(n=N_IN, traces=True), "in")
    net.add_layer(LIFNodes(n=N_OUT, traces=True), "out")
    return net


def _nu(batch):
    # The rules sum over the batch: divided, a larger batch does not pin the weights to
    # their bounds, where no difference would show.
    return tuple(n / batch for n in NU)


def _old(kind, rule, w0, low, dt, decay=0.0, norm=None, batch=1, side=0, **rule_kw):
    net = _network(dt, batch)
    update_rule = RULES[rule][side]
    high = MEANFIELD_SCALE if kind == "meanfield" else 1.0
    kw = dict(wmin=low, wmax=high, weight_decay=decay, norm=norm)
    if update_rule is not None:
        kw.update(update_rule=update_rule, nu=_nu(batch))
        kw.update({**RULE_KWARGS.get(rule, {}), **rule_kw})
    cls = CLASSES[kind][side]
    conn = cls(net.layers["in"], net.layers["out"], w=w0.clone(), **kw)
    net.add_connection(conn, "in", "out")
    return net, lambda: conn.w.to_dense()


def _moved(*args, twin_kw=None, **kw):
    """The same call as ``_old``, with ``MCC_`` before the name of the class."""
    return _old(*args, **kw, **(twin_kw or {}), side=1)


def _new(
    kind, rule, w0, low, dt, decay=0.0, norm=None, twin_kw=None, batch=1, **rule_kw
):
    """``twin_kw``: options that only the multicompartment side has."""
    net = _network(dt, batch)
    new_rule = RULES[rule][1]
    twin_kw = dict(twin_kw or {})
    conn_kw = {k: twin_kw.pop(k) for k in ("sparse_compute",) if k in twin_kw}
    high = MEANFIELD_SCALE if kind == "meanfield" else 1.0
    kw = dict(range=[low, high], learning_rule=new_rule, decay=decay, norm=norm)
    kw.update(twin_kw)
    if new_rule is not None:
        kw.update(nu=list(_nu(batch)), **{**RULE_KWARGS.get(rule, {}), **rule_kw})
    if kind == "meanfield":
        # A plain weight of w / n: the same function as the old class in exact math.
        value = (w0 / N_IN).expand(N_IN, N_OUT).clone()
    else:
        value = w0.clone()
    kw.setdefault("batch_size", batch)
    weight = tf.Weight("w", value, sparse=kind == "sparse", **kw)
    conn = MulticompartmentConnection(
        net.layers["in"], net.layers["out"], device="cpu", pipeline=[weight], **conn_kw
    )
    net.add_connection(conn, "in", "out")
    if kind == "meanfield":
        return net, lambda: weight.value[0, :] * N_IN
    return net, lambda: weight.value.to_dense().reshape(-1, N_IN, N_OUT)[0]


def _run(built, rule, x, dt, reference=True, device="cpu", as_reward=float):
    """Spikes and voltages of every step, and weights after each chunk.

    ``as_reward`` turns a chunk's reward into the form given to ``Network.run``. The
    reference side must learn. A twin that does not is left to the comparison.
    """
    net, weights = built
    net.to(device)
    x = x.to(device)
    steps = len(x) // len(REWARDS)
    net.add_monitor(Monitor(net.layers["out"], ["s", "v"], time=steps), "out")
    start = weights().clone()
    record = []
    for chunk, reward in enumerate(REWARDS):
        if chunk == len(REWARDS) - 1:
            net.reset_state_variables()
        kw = {"reward": as_reward(reward)} if rule in REWARD_RULES else {}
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


# On a torch without Intel's maths library, voltages near -60 behind sparse weights
# differed from the old class by up to 7.7e-6 (measured on emulated ARM).
ROUNDING = 0.0 if torch.backends.mkl.is_available() else 2e-5
# Torch 2.16 has a newer version of that library, which rounds a product with a full
# matrix (the new class) differently, but not one with a sparse matrix (the old class):
# voltages differed by up to 7.7e-6.
SPARSE_ROUNDING = 2e-5 if torch.__version__ >= (2, 16) else 0.0


def _assert_same(a, b, w_atol=0.0, v_atol=0.0):
    """Equal spikes; weights and voltages equal, or within the tolerances given."""
    v_atol = max(v_atol, ROUNDING)
    for chunk, ((s0, v0, w0), (s1, v1, w1)) in enumerate(zip(a, b, strict=True)):
        assert torch.equal(s0, s1), f"spikes differ in chunk {chunk}"
        for name, p, q, atol in (("weights", w0, w1, w_atol), ("v", v0, v1, v_atol)):
            gap = (p - q).abs().max()
            assert gap <= atol, f"{name} differ in chunk {chunk}: max {gap:.3g}"


def _compare(
    kind,
    rule,
    low=0.0,
    dt=1.0,
    steps=STEPS,
    batch=1,
    w_atol=0.0,
    v_atol=0.0,
    device="cpu",
    as_reward=float,
    build=None,
    **kw,
):
    w0, x = _data(kind, low, steps, batch)
    twin_kw = kw.pop("twin_kw", None)
    how = {"device": device, "as_reward": as_reward}
    old = _run(_old(kind, rule, w0, low, dt, batch=batch, **kw), rule, x, dt, **how)
    build = build or _new
    twin = build(kind, rule, w0, low, dt, twin_kw=twin_kw, batch=batch, **kw)
    new = _run(twin, rule, x, dt, reference=False, **how)
    if kind == "sparse":
        v_atol = max(v_atol, SPARSE_ROUNDING)
    _assert_same(old, new, w_atol, v_atol)


CASES = [(kind, rule) for kind in ("dense", "sparse") for rule in RULES]
# The old MeanFieldConnection cannot learn (every rule but NoOp raises).
MOVED_CASES = CASES + [("meanfield", "NoOp")]
# The multicompartment MSTDP applies a fused rank-1 update instead of building the
# eligibility matrix. Same formula, other rounding: accepted by the maintainer
# (2026-12-22). The gaps below were measured over 180 steps.
MSTDP_ATOL = {"w_atol": 2e-6, "v_atol": 1e-4}


# --- Pairs that must match -----------------------------------------------------------


@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("kind, rule", CASES)
def test_twin_matches_old_class(kind, rule, dt):
    _compare(kind, rule, dt=dt, **(MSTDP_ATOL if rule == "MSTDP" else {}))


@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("kind, rule", MOVED_CASES)
def test_moved_connection_matches_old_class(kind, rule, dt):
    """Only the name of the class, and of the rule, changes.

    Caught: the mean divided by the number of targets, learning rates swapped, a dropped
    ``wmin``.
    """
    atol = MSTDP_ATOL if rule == "MSTDP" else {}
    _compare(kind, rule, dt=dt, build=_moved, **atol)


@pytest.mark.parametrize("build", [_new, _moved], ids=["twin", "moved"])
@pytest.mark.parametrize("batch", [16, 64])
@pytest.mark.parametrize("kind, rule", CASES)
def test_twin_matches_at_larger_batches(kind, rule, batch, build):
    """The rules sum over the batch, so the two sides may add in another order."""
    # The fused MSTDP update rounds worse in the MKL mode that the tests pin (see
    # regression/cpu_pins.py): at batch 64 it is 6e-6 from a double-precision run, the
    # old class 6e-7. In MKL's normal mode both are 6e-7 away.
    w_atol = 1e-5 if (kind, rule, batch) == ("dense", "MSTDP", 64) else 2e-6
    _compare(kind, rule, batch=batch, build=build, w_atol=w_atol, v_atol=1e-4)


@pytest.mark.parametrize("batch", [16, 64])
def test_moved_meanfield_matches_at_larger_batches(batch):
    _compare("meanfield", "NoOp", batch=batch, build=_moved)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("kind, rule", MOVED_CASES)
def test_twin_matches_on_gpu(kind, rule, batch):
    """CUDA fuses multiply and add differently in the two sides' formulas."""
    build = _moved if kind == "meanfield" else _new
    atol = {"w_atol": 2e-6, "v_atol": 1e-4}
    _compare(kind, rule, batch=batch, device="cuda", build=build, **atol)


@pytest.mark.parametrize("rule", ["NoOp", "PostPre"])
@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_twin_matches_with_weight_decay(kind, rule):
    """Old ``weight_decay`` and the feature's ``decay`` scale the weights alike, with a
    learning rule and without one."""
    _compare(kind, rule, decay=1e-3)


REWARD_FORMS = {
    "scalar tensor": lambda q: torch.tensor(q),
    "[1, 1, 1]": lambda q: torch.full((1, 1, 1), q),
    "[batch, 1, 1]": lambda q: q * torch.linspace(-1, 1, 5).view(5, 1, 1),
    "[batch, 1, 1] in float64": lambda q: (
        q * torch.linspace(-1, 1, 5, dtype=torch.float64).view(5, 1, 1)
    ),
}


@pytest.mark.parametrize("form", REWARD_FORMS)
@pytest.mark.parametrize("rule", REWARD_RULES)
def test_twin_matches_with_tensor_reward(rule, form):
    """One reward for the batch, or one per sample.

    Caught: a per-sample reward applied to the wrong factor's rows, or summed.
    """
    _compare("dense", rule, batch=5, as_reward=REWARD_FORMS[form], **MSTDP_ATOL)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_twin_matches_with_weight_dependence(kind):
    """``mu`` other than 1 takes a separate branch of ``DiehlAndCook``."""
    _compare(kind, "DiehlAndCook", mu=2.0)


@pytest.mark.parametrize(
    "kind, rule, build",
    [("dense", "PostPre", _new), ("dense", "PostPre", _moved)]
    + [("meanfield", "NoOp", _moved)],
    ids=["twin", "moved", "moved meanfield"],
)
def test_twin_matches_with_normalization(kind, rule, build):
    """Old ``norm`` and the feature's ``norm`` rescale alike after each run."""
    norm = 90.0 if kind == "meanfield" else 4.0  # of 12 weights up to 10, or 40 up to 1
    _compare(kind, rule, norm=norm, build=build)


@pytest.mark.parametrize("nu", [(1e-2, 0.0), (0.0, 1e-2)], ids=["pre", "post"])
@pytest.mark.parametrize("rule", ["PostPre", "Hebbian"])
def test_moved_connection_matches_with_one_learning_rate(rule, nu):
    w0, x = _data("dense", 0.0, STEPS)
    runs = []
    for build in (_old, _moved):
        net, weights = build("dense", rule, w0, 0.0, 1.0)
        net.connections[("in", "out")].update_rule.nu[:] = torch.tensor(nu)
        runs.append(_run((net, weights), rule, x, 1.0))
    _assert_same(*runs)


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


# --- Averaged updates (only the multicompartment rules have them) ---------------------

AVERAGING_RULES = ("PostPre", "MSTDP", "MSTDPET")


@pytest.mark.parametrize("kind", ["dense", "sparse"])
@pytest.mark.parametrize("rule", AVERAGING_RULES)
def test_average_of_one_update_matches_old_class(kind, rule):
    """The average of the last one update is that update."""
    _compare(kind, rule, twin_kw={"average_update": 1}, **MSTDP_ATOL)


def _averaged_by_hand(rule, w, rec, reward, every, continues):
    """Weights after a run, from the recorded spikes and traces: each step's update goes
    into a ring of ``every`` slots that starts at zero; their mean is added at every step
    (``continues``) or each time the ring is full. Float64, dt = 1, batch 1."""
    s_in, x_in, s_out, x_out = (t.double().flatten(1) for t in rec)
    low, high = 0.0, 1.0
    p_plus, p_minus = torch.zeros(N_IN).double(), torch.zeros(N_OUT).double()
    eligibility = torch.zeros(N_IN, N_OUT).double()
    trace = torch.zeros(N_IN, N_OUT).double()
    ring = torch.zeros(every, N_IN, N_OUT).double()
    decay, decay_e = torch.tensor([-1 / 20.0, -1 / 25.0]).double().exp()
    w = w.double().clone()
    for t in range(len(s_in)):
        if rule == "PostPre":  # Morrison et al. (2008), eqs. 13-14
            step = NU[1] * torch.outer(x_in[t], s_out[t])
            step -= NU[0] * torch.outer(s_in[t], x_out[t])
        else:  # Florian (2007): the reward meets the eligibility of the step before
            trace = trace * decay_e + eligibility / 25.0
            step = NU[0] * reward * (eligibility if rule == "MSTDP" else trace)
            p_plus = p_plus * decay + s_in[t]
            p_minus = p_minus * decay - s_out[t]
            eligibility = torch.outer(p_plus, s_out[t]) + torch.outer(s_in[t], p_minus)
        ring[t % every] = step
        if continues or t % every == every - 1:
            w += ring.mean(0)
        w.clamp_(low, high)
    return w


@pytest.mark.parametrize("continues", [False, True])
@pytest.mark.parametrize("rule", AVERAGING_RULES)
def test_averaged_updates(rule, continues):
    """Caught: averaging over one slot fewer; adding the mean one step late."""
    w0, x = _data("dense", 0.0, STEPS)
    x = x[:58]  # not a multiple of 4: the last, unfinished ring must not be applied
    options = {"average_update": 4, "continues_update": continues}
    net, weights = _new("dense", rule, w0, 0.0, 1.0, **options)
    for name in ("in", "out"):
        net.add_monitor(Monitor(net.layers[name], ["s", "x"], time=len(x)), name)
    reward = REWARDS[0]
    net.run(
        inputs={"in": x},
        time=len(x),
        **({"reward": reward} if rule in REWARD_RULES else {}),
    )
    rec = [net.monitors[n].get(v) for n in ("in", "out") for v in ("s", "x")]
    want = _averaged_by_hand(rule, w0, rec, reward, 4, continues)
    assert not torch.equal(weights(), w0)
    torch.testing.assert_close(weights().double(), want, rtol=0, atol=2e-6)


# --- Options that once kept the twin from matching ------------------------------------


@pytest.mark.parametrize("rule", ["Hebbian", "MSTDP"])
def test_old_sparse_rules_match_old_dense(rule):
    """The old side that the sparse twins are compared with."""
    w0, x = _data("dense", 0.0, STEPS)
    dense = _run(_old("dense", rule, w0, 0.0, 1.0), rule, x, 1.0)
    sparse = _run(_old("sparse", rule, w0, 0.0, 1.0), rule, x, 1.0)
    _assert_same(dense, sparse, w_atol=1e-6, v_atol=1e-4)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_decay_without_rule(kind):
    """Both sides against the formula: the weights shrink by ``1 - decay`` every
    learning step, and not at all while learning is off."""
    w0, x = _data(kind, 0.0, STEPS)
    for build in (_old, _new):
        net, weights = build(kind, "NoOp", w0, 0.0, 1.0, decay=1e-3)
        net.run(inputs={"in": x[:STEPS]}, time=STEPS)
        torch.testing.assert_close(weights(), w0 * (1 - 1e-3) ** STEPS)
        net.learning = False
        before = weights().clone()
        net.run(inputs={"in": x[:STEPS]}, time=STEPS)
        assert torch.equal(weights(), before)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_no_rule_and_no_decay_never_writes_the_weights(kind):
    """The default costs nothing: the same bits, and no write to the tensor.

    Caught: multiplying by 1 when ``decay`` is not set.
    """
    w0, x = _data(kind, 0.0, STEPS)
    net, weights = _new(kind, "NoOp", w0, 0.0, 1.0)
    value = net.connections[("in", "out")].pipeline[0].value
    version = value._version
    net.run(inputs={"in": x[:STEPS]}, time=STEPS)
    assert value._version == version
    assert torch.equal(weights(), w0)


POLARITY = {"low": 0.1, "twin_kw": {"enforce_polarity": True}}


@pytest.mark.parametrize("rule", RULES)
def test_twin_matches_with_enforce_polarity(rule):
    """With a lower bound above zero no weight can change sign, so the option must
    not change anything."""
    _compare("dense", rule, **POLARITY, **(MSTDP_ATOL if rule == "MSTDP" else {}))


def test_twin_matches_normalization_of_signed_weights():
    """Weights in [-1, 1] after one ``normalize`` to 4: each side divides a column by the
    sum of its absolute weights.

    Caught: the signed sum on either side.
    """
    w0, _ = _data("dense", -1.0, STEPS)
    want = 4.0 * w0 / w0.abs().sum(0)
    for kind, build in (("dense", _old), ("dense", _new), ("sparse", _new)):
        net, weights = build(kind, "NoOp", w0, -1.0, 1.0, norm=4.0)
        net.connections[("in", "out")].normalize()
        torch.testing.assert_close(weights(), want)


# --- Mean field written as a plain weight ---------------------------------------------


def test_meanfield_as_a_plain_weight_is_within_rounding():
    """A dense weight of ``w / n`` is the same function as the old class, but adds
    ``w / n`` once per spike instead of multiplying the mean by ``w``. The ``MeanField``
    feature is tested in ``test_shape_dense.py``."""
    _compare("meanfield", "NoOp", w_atol=1e-5, v_atol=1e-4)


@pytest.mark.parametrize("cls", [MeanFieldConnection, MCC_MeanFieldConnection])
def test_meanfield_accepts_a_reduction(cls):
    """The old class takes it and, without a rule, does not use it.

    Caught: ``reduction`` passed on twice, a ``TypeError``.
    """
    conn = cls(Input(20), LIFNodes(10), w=torch.tensor(0.5), reduction=torch.sum)
    out = conn.compute(torch.ones(2, 20))
    assert torch.equal(out, torch.full_like(out, 0.5))
