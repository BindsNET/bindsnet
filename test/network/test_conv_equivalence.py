"""Old convolution classes against their multicompartment versions.

Each case builds the same seeded network twice, with ``Conv1dConnection``,
``Conv2dConnection`` or ``Conv3dConnection`` and with the ``MCC_`` function of the same
name, and runs both on their own copy of the same input in three chunks. The reward
changes sign between chunks, and the network is reset before the last one. The spikes
and voltages of every step, and the weights after each chunk, must be equal with
``torch.equal`` for one sample. For more samples the tolerance is that of
``test_mcc_equivalence.py``.

Where an old class is wrong, ``test_shape_conv.py`` compares the new one with a loop:
pair rules in 1D and 3D with several input channels, in 3D with a kernel or a padding
that differs between dimensions, in 2D with dilation, and ``norm`` with negative weights.
"""

import copy
import io

import pytest
import torch

from bindsnet.learning import MCC_learning as M
from bindsnet.learning import learning as L
from bindsnet.network import Network, load
from bindsnet.network import topology as T
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes

STEPS = 30
REWARDS = (0.7, -0.4, 0.9)  # one per chunk
RULES = ("NoOp", "PostPre", "Hebbian", "MSTDP", "MSTDPET")
REWARD_RULES = ("MSTDP", "MSTDPET")

# The two terms of these rules nearly cancel on random spikes.
LARGER = {"PostPre": 10, "MSTDP": 10, "MSTDPET": 50}

# in_channels, size, out_channels, kernel, stride, padding, dilation
GEOMETRY = {
    "1d": (1, (20,), 3, 5, 1, 0, 1),
    "1d stride padding": (1, (21,), 3, 4, 2, 1, 1),
    "2d": (2, (7, 8), 3, 3, 1, 0, 1),
    "2d uneven": (2, (9, 8), 3, (3, 2), (2, 1), (1, 0), 1),
    "3d": (1, (5, 6, 5), 2, 3, 1, 0, 1),
    "3d stride padding": (1, (5, 6, 7), 2, 3, (1, 2, 1), 1, 1),
}
# The old pair rules are wrong on these, the old reward rules are right.
REWARD_ONLY = {
    "1d channels": (3, (20,), 3, 5, 2, 1, 1),
    "3d uneven": (2, (5, 6, 5), 2, (3, 2, 2), (1, 2, 1), (1, 0, 1), 1),
    # The old size check leaves the dilation out; here both sizes are 3 by 3.
    "2d dilation": (2, (9, 9), 3, 2, 3, 0, 2),
}
ONE_CHANNEL = {
    "1d one channel": (1, (20,), 3, 5, 1, 0, 1),
    "2d one channel": (1, (7, 8), 3, 3, 1, 1, 1),
    "3d one channel": (1, (4, 5, 6), 2, 3, 1, 0, 1),
    "3d one to one": (1, (4, 4, 4), 1, 3, 1, 0, 1),
}
CASES = [(g, r) for g in GEOMETRY for r in RULES]
CASES += [(g, r) for g in REWARD_ONLY for r in ("NoOp", *REWARD_RULES)]
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]


def _out_size(size, kernel, stride, padding, dilation):
    n = len(size)
    k, s, p, d = (
        (x,) * n if isinstance(x, int) else x
        for x in (kernel, stride, padding, dilation)
    )
    return tuple(
        (size[i] + 2 * p[i] - d[i] * (k[i] - 1) - 1) // s[i] + 1 for i in range(n)
    )


def _network(geometry, rule, new, batch=1, dt=1.0, nu=(1.0, 2.0), w=None, **kw):
    """The old connection or its new version, from the same arguments."""
    case = {**GEOMETRY, **REWARD_ONLY, **ONE_CHANNEL}[geometry]
    c_in, size, c_out, kernel, stride, padding, dilation = case
    out = _out_size(size, kernel, stride, padding, dilation)
    net = Network(dt=dt, batch_size=batch)
    net.add_layer(Input(shape=(c_in, *size), traces=True), "in")
    net.add_layer(LIFNodes(shape=(c_out, *out), traces=True), "out")
    # The rules sum over the batch and the positions: divided, no weight is pinned to
    # its limits, where no difference would show.
    scale = 2e-3 / (batch * torch.Size(out).numel())
    if rule != "NoOp":
        kw["update_rule"] = getattr(M if new else L, rule)
        kw["nu"] = tuple(n * scale * LARGER.get(rule, 1) for n in nu)
    if w is not None:
        kw["w"] = w.clone()
    else:
        torch.manual_seed(3)
    cls = getattr(T, f"{'MCC_' if new else ''}Conv{len(size)}dConnection")
    options = {"wmin": 0.0, "wmax": 3.0, **kw}
    conn = cls(
        net.layers["in"],
        net.layers["out"],
        kernel,
        stride,
        padding,
        dilation,
        **options,
    )
    net.add_connection(conn, "in", "out")
    return net


def _input(net, steps, seed=1):
    g = torch.Generator().manual_seed(seed)
    size = (steps, net.batch_size, *net.layers["in"].shape)
    return torch.rand(*size, generator=g) < 0.3


def _run(net, rule, device="cpu", as_reward=float, batch_dimension=True):
    """Spikes, voltages and weights of each chunk."""
    net.to(device)
    conn, target = net.connections[("in", "out")], net.layers["out"]
    x = _input(net, len(REWARDS) * STEPS).to(device)
    x = x if batch_dimension else x.squeeze(1)
    net.add_monitor(Monitor(target, ["s", "v"], time=STEPS), "out")
    record = []
    for i, reward in enumerate(REWARDS):
        if i == len(REWARDS) - 1:
            net.reset_state_variables()
        kw = {"reward": as_reward(reward)} if rule in REWARD_RULES else {}
        net.run({"in": x[i * STEPS : (i + 1) * STEPS]}, time=STEPS * net.dt, **kw)
        monitor = net.monitors["out"]
        record.append(
            (monitor.get("s").clone(), monitor.get("v").clone(), conn.w.clone())
        )
        monitor.reset_state_variables()
    return record


def _compare(geometry, rule, w_atol=0.0, v_atol=0.0, device="cpu", **kw):
    as_reward = kw.pop("as_reward", float)
    nets = [_network(geometry, rule, new, **kw) for new in (False, True)]
    start = [net.connections[("in", "out")].w.clone() for net in nets]
    assert torch.equal(*start)
    runs = [_run(net, rule, device, as_reward) for net in nets]
    for i, ((s0, v0, w0), (s1, v1, w1)) in enumerate(zip(*runs, strict=True)):
        assert s0.any()
        assert torch.equal(s0, s1), f"spikes differ in chunk {i}"
        for name, a, b, atol in (("weights", w0, w1, w_atol), ("v", v0, v1, v_atol)):
            gap = float((a - b).abs().max())
            assert gap <= atol, f"{name} differ in chunk {i}: max {gap:.3g}"
    if rule != "NoOp":
        w = runs[0][-1][2].cpu()
        assert (w - start[0]).abs().max() > 1e-2
        assert ((w > 0.0) & (w < 3.0)).float().mean() > 0.5
    return nets


@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("geometry, rule", CASES)
def test_new_connection_matches_old_class(geometry, rule, dt):
    """Caught: the windows of 2D cut like those of 1D and 3D; the reward rules through
    ``corr``; the rate multiplied last. Each changes only the last bits."""
    _compare(geometry, rule, dt=dt)


# Set before the first run: the same as for dense connections.
ATOL = {"w_atol": 2e-6, "v_atol": 1e-4}


@pytest.mark.parametrize("batch", [16, 64])
@pytest.mark.parametrize("geometry, rule", CASES)
def test_matches_at_larger_batches(geometry, rule, batch):
    """Caught: the second pair of the eligibility left out; stride and dilation
    exchanged."""
    _compare(geometry, rule, batch=batch, **ATOL)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("geometry, rule", CASES)
def test_matches_on_gpu(geometry, rule, batch):
    """Caught: the same errors as with larger batches."""
    _compare(geometry, rule, batch=batch, device="cuda", **ATOL)


@pytest.mark.parametrize("rule", (*RULES, "DiehlAndCook"))
@pytest.mark.parametrize("geometry", ONE_CHANNEL)
def test_input_without_a_batch_dimension(geometry, rule):
    """``[time, 1, *size]`` for a layer ``(1, *size)`` is one sample. The old classes take
    it too, except the reward rules, and the pair rules in 2D.

    Caught: the missing dimension not added for the spikes that cross the weights, or for
    those that a rule reads.
    """
    nets = [_network(geometry, rule, True) for _ in range(2)]
    start = nets[0].connections[("in", "out")].w.clone()
    runs = [_run(net, rule, batch_dimension=d) for net, d in zip(nets, (True, False))]
    pair = rule in ("PostPre", "Hebbian")
    if rule == "NoOp" or (pair and "2d" not in geometry):
        old = _network(geometry, rule, False)
        runs.append(_run(old, rule, batch_dimension=False))
    for run in runs[1:]:
        for chunk, expected in zip(run, runs[0], strict=True):
            assert all(torch.equal(a, b) for a, b in zip(chunk, expected, strict=True))
    assert runs[0][0][0].any()
    assert rule == "NoOp" or (runs[0][-1][2] - start).abs().max() > 1e-3


def test_channels_are_not_samples():
    """``Network.run`` reads ``[time, 2, *size]`` for a layer ``(2, *size)`` as one sample,
    not as two. The connection itself, called without the batch dimension, refuses.

    Caught: the input read as a batch of two; no error from the connection.
    """
    x = _input(_network("2d", "NoOp", True), 20)
    spikes = []
    for given in (x.squeeze(1), x):
        net = _network("2d", "NoOp", True)
        net.add_monitor(Monitor(net.layers["out"], ["s"], time=20), "out")
        net.run({"in": given}, time=20)
        spikes.append(net.monitors["out"].get("s"))
    assert net.batch_size == 1 and spikes[1].any() and torch.equal(*spikes)
    with pytest.raises(ValueError, match="no batch dimension"):
        net.connections["in", "out"].compute(x[0, 0])


OPTIONS = {
    "bias": {"b": True},
    "decay": {"weight_decay": 1e-3},
    "norm": {"norm": 6.0},
    "no limits": {"wmin": -float("inf"), "wmax": float("inf")},
    "limit per weight": {"wmax": True},
    "pre only": {"nu": (1.0, 0.0)},
    "post only": {"nu": (0.0, 1.0)},
    "time constants": {"tc_plus": 5.0, "tc_minus": 30.0},
    "zero_lag": {"zero_lag": True},
}


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("geometry", ["1d stride padding", "2d uneven", "3d"])
def test_options_match(geometry, rule, option):
    """Caught: the bias added after the convolution; the sum for ``norm`` taken per output
    channel."""
    kw = dict(OPTIONS[option])
    if option in ("pre only", "post only") and rule not in ("PostPre", "Hebbian"):
        pytest.skip("this rule has one learning rate")
    if option in ("time constants", "zero_lag") and rule not in REWARD_RULES:
        pytest.skip("only the reward rules have it")
    c_in, size, c_out, kernel, *_ = GEOMETRY[geometry]
    if "b" in kw:
        kw["b"] = torch.linspace(-0.5, 0.5, c_out)
    if kw.get("wmax") is True:
        k = (kernel,) * len(size) if isinstance(kernel, int) else kernel
        kw["wmax"] = 2.5 + 0.5 * torch.rand(c_out, c_in, *k)
    _compare(geometry, rule, **kw)


REWARDS_AS_TENSOR = {
    "[]": lambda q: torch.tensor(q),
    "[1]": lambda q: torch.tensor([q]),
    "[batch, 1, 1]": lambda q: torch.tensor([[[q]]]),
}


@pytest.mark.parametrize("form", REWARDS_AS_TENSOR)
@pytest.mark.parametrize("rule", REWARD_RULES)
def test_reward_in_a_tensor(rule, form):
    """Caught: the reward multiplied in before the eligibility instead of after it."""
    _compare("2d", rule, as_reward=REWARDS_AS_TENSOR[form])


@pytest.mark.parametrize("bounded", [True, False])
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_default_weights_are_the_same_draw(dims, bounded):
    """Caught: the draw in double precision."""
    limits = {} if bounded else {"wmin": -float("inf"), "wmax": 0.6}
    old, new = (
        _network(f"{dims}d", "NoOp", side, **limits).connections[("in", "out")]
        for side in (False, True)
    )
    assert torch.equal(old.w, new.w)
    assert old.w.std() > 0.1


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("geometry", ["1d", "2d uneven", "3d"])
def test_file_of_the_old_class_loads(geometry, rule, bias):
    """The whole network's ``state_dict``, after learning. The old one keeps no traces of
    a rule in its file, so both sides are reset.

    Caught: a shape without ``bias_shape``; the bias added after the convolution."""
    kw = {"b": torch.linspace(-0.5, 0.5, GEOMETRY[geometry][2])} if bias else {}
    old = _network(geometry, rule, False, **kw)
    _run(old, rule)
    if bias:
        kw["b"] = torch.zeros_like(kw["b"])
    new = _network(geometry, rule, True, **kw)
    with torch.no_grad():
        new.connections[("in", "out")].w.mul_(0.5)
    new.add_monitor(Monitor(new.layers["out"], ["s", "v"], time=STEPS), "out")
    file = io.BytesIO()
    torch.save(old.state_dict(), file)
    file.seek(0)
    new.load_state_dict(torch.load(file, weights_only=True))
    for net in (old, new):
        net.reset_state_variables()
    for a, b in zip(_run(old, rule), _run(new, rule), strict=True):
        assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_file_with_a_bias_needs_a_bias():
    """A bias in the file and none in the network is an error, not a silent loss.

    Caught: the bias of the file dropped."""
    old = _network("2d", "NoOp", False, b=torch.ones(3))
    with pytest.raises(RuntimeError, match="bias per target"):
        _network("2d", "NoOp", True).load_state_dict(old.state_dict())


@pytest.mark.parametrize("how", ["state_dict", "whole", "deepcopy", "device"])
@pytest.mark.parametrize("rule", ("DiehlAndCook", *RULES[1:]))
@pytest.mark.parametrize("batch", [1, 3])
def test_interrupted_run_goes_on(rule, how, batch, tmp_path):
    """Saved, copied or moved in the middle of a run, the network continues bit for bit,
    with the traces of its rule.

    Caught: a rule that leaves its traces out of the ``state_dict``."""
    if how == "device" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    def build():
        return _network("2d uneven", rule, True, batch=batch, b=torch.ones(3), norm=6.0)

    kw = {"reward": 0.5} if rule in REWARD_RULES else {}
    nets = [build()]
    x = _input(nets[0], 30)
    nets[0].run({"in": x[:15]}, time=15, **kw)
    if how == "state_dict":
        nets.append(build())
        nets[1].load_state_dict(copy.deepcopy(nets[0].state_dict()))
    elif how == "whole":
        nets[0].save(tmp_path / "net.pt")
        nets.append(load(tmp_path / "net.pt"))
    else:
        nets.append(copy.deepcopy(nets[0]))
    if how == "device":
        nets[1].to("cuda").to("cpu")
    for net in nets:
        net.run({"in": x[15:]}, time=15, **kw)
    a, b = (net.state_dict() for net in nets)
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key
