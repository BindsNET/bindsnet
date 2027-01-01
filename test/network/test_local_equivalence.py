"""Old local connection classes against their multicompartment versions.

Each case builds the same seeded network twice, with an old class and with the ``MCC_``
function of the same name, and runs both on their own copy of the same input in three
chunks. The reward changes sign between chunks, and the network is reset before the last
one. The spikes and voltages of every step, and the weights after each chunk, must be
equal with ``torch.equal`` for one sample. For more samples, and for ``MSTDP`` on
``LocalConnection`` (a dense matrix), the limits are those of ``test_mcc_equivalence.py``.

Where an old class is wrong, ``test_shape_local.py`` compares the new one with a loop:
the rules of ``LocalConnection1D``, ``2D`` and ``3D`` with several input channels,
``MSTDPET`` with a kernel that differs between dimensions, ``zero_lag``, a bias, ``norm``
with negative weights, and ``LocalConnection`` on inputs that are not square or with
``wmin`` other than 0.
"""

import copy
import io

import numpy as np
import pytest
import torch

from bindsnet.analysis.plotting import plot_local_connection_2d_weights
from bindsnet.learning import MCC_learning as M
from bindsnet.learning import learning as L
from bindsnet.network import Network, load
from bindsnet.network import topology as T
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.shapes import Local
from bindsnet.network.topology_features import Bias, Weight

STEPS = 30
REWARDS = (0.7, -0.4, 0.9)  # one per chunk
RULES = ("NoOp", "PostPre", "Hebbian", "MSTDP", "MSTDPET")
REWARD_RULES = ("MSTDP", "MSTDPET")
INF = float("inf")
THRESH = -61.0

# The two terms of these rules nearly cancel on random spikes.
LARGER = {"PostPre": 4, "MSTDP": 10, "MSTDPET": 50}

# class, source shape, target shape, kernel, stride, filters
GEOMETRY = {
    "1d": ("1D", (1, 20), (3, 16), 5, 1, 3),
    "1d gaps": ("1D", (1, 21), (12,), 3, 5, 3),
    # More weights than locations: torch may then keep the products in another order.
    "1d long kernel": ("1D", (1, 20), (3, 5), 16, 1, 3),
    "2d": ("2D", (1, 8, 7), (3, 6, 5), 3, 1, 3),
    "2d stride": ("2D", (1, 9, 8), (4, 4, 3), 3, 2, 4),
    "3d": ("3D", (1, 5, 6, 5), (2, 3, 4, 3), 3, 1, 2),
    "3d stride": ("3D", (1, 5, 6, 7), (2, 18), 3, (1, 2, 2), 2),
    "masked": ("", (8, 8), (3, 9), 4, 2, 3),
    "masked flat": ("", (49,), (100,), 3, 1, 4),
    "masked uneven": ("", (1, 8, 8), (3, 4, 3), (2, 4), 2, 3),
}
# The old MSTDPET exchanges the kernel sizes; the other rules are right.
UNEVEN = {
    "2d uneven": ("2D", (1, 9, 8), (3, 4, 7), (3, 2), (2, 1), 3),
    "3d uneven": ("3D", (1, 5, 6, 5), (2, 4, 3, 2), (2, 1, 3), (1, 2, 2), 2),
}
# The old rules are wrong on these.
CHANNELS = {
    "1d channels": ("1D", (3, 20), (4, 8), 5, 2, 4),
    "1d one neuron": ("1D", (3, 12), (1,), 12, 1, 1),
    "2d channels": ("2D", (2, 9, 8), (3, 4, 7), (3, 2), (2, 1), 3),
    "3d channels": ("3D", (2, 5, 6, 5), (2, 4, 3, 3), (2, 2, 3), (1, 2, 1), 2),
}
ALL = {**GEOMETRY, **UNEVEN, **CHANNELS}
CASES = [(g, r) for g in GEOMETRY for r in RULES]
CASES += [(g, r) for g in UNEVEN for r in RULES if r != "MSTDPET"]
CASES += [(g, "NoOp") for g in CHANNELS]
CASES += [(g, "DiehlAndCook") for g in GEOMETRY if g.startswith("masked")]


def _high(geometry):
    """The upper limit of the weights. The limits on rounding of the dense ``MSTDP`` were
    accepted for weights up to 1, and rounding grows with the weights."""
    return 1.0 if geometry.startswith("masked") else 3.0


def _limits(geometry, rule, batch=1):
    """How far old and new may be apart. Fixed for dense connections, before these runs."""
    fused = geometry.startswith("masked") and rule == "MSTDP"
    if batch == 1 and not fused:
        return {}
    w_atol = 1e-5 if fused and batch == 64 else 2e-6
    return {"w_atol": w_atol, "v_atol": 1e-4, "fused": fused and batch > 1}


def _network(geometry, rule, new, batch=1, dt=1.0, nu=(1.0, 2.0), w=None, **kw):
    """The old connection or its new version, from the same arguments."""
    name, source, target, kernel, stride, filters = ALL[geometry]
    net = Network(dt=dt, batch_size=batch)
    net.add_layer(Input(shape=source, traces=True), "in")
    net.add_layer(LIFNodes(shape=target, traces=True, thresh=THRESH), "out")
    # Divided by the batch, which the rules sum over, no weight is pinned to its limits,
    # where no difference would show.
    if rule != "NoOp":
        kw["update_rule"] = getattr(M if new else L, rule)
        kw["nu"] = tuple(n * 2e-3 / batch * LARGER.get(rule, 1) for n in nu)
    if w is not None:
        kw["w"] = w.clone()
    torch.manual_seed(3)
    np.random.seed(3)
    cls = getattr(T, f"{'MCC_' if new else ''}LocalConnection{name}")
    options = {"wmin": 0.0, "wmax": _high(geometry), **kw}
    conn = cls(net.layers["in"], net.layers["out"], kernel, stride, filters, **options)
    net.add_connection(conn, "in", "out")
    return net


def _input(net, steps, seed=1):
    g = torch.Generator().manual_seed(seed)
    size = (steps, net.batch_size, *net.layers["in"].shape)
    return torch.rand(*size, generator=g) < 0.3


def _run(net, rule, device="cpu", as_reward=float):
    """Spikes, voltages and weights of each chunk."""
    net.to(device)
    conn, target = net.connections[("in", "out")], net.layers["out"]
    x = _input(net, len(REWARDS) * STEPS).to(device)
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


def _assert_same(runs, w_atol=0.0, v_atol=0.0, fused=False):
    for i, ((s0, v0, w0), (s1, v1, w1)) in enumerate(zip(*runs, strict=True)):
        assert s0.any()
        if fused and not torch.equal(s0, s1):
            # A voltage that ends one rounding step from the threshold spikes on one side
            # only (in 2 of 24 runs with 64 samples, first at step 64). The runs part
            # there, so they are compared up to that step.
            step = int((s0 != s1).flatten(1).any(1).nonzero()[0])
            odd = s0[step] != s1[step]
            silent = torch.where(s0[step].bool(), v1[step], v0[step])[odd]
            assert ((THRESH - silent).abs() <= v_atol).all(), f"spikes, chunk {i}"
            gap = float((v0[:step] - v1[:step]).abs().max()) if step else 0.0
            assert gap <= v_atol, f"v differ in chunk {i}: max {gap:.3g}"
            return
        assert torch.equal(s0, s1), f"spikes differ in chunk {i}"
        for name, a, b, atol in (("weights", w0, w1, w_atol), ("v", v0, v1, v_atol)):
            gap = float((a - b).abs().max())
            assert gap <= atol, f"{name} differ in chunk {i}: max {gap:.3g}"


def _compare(geometry, rule, device="cpu", **kw):
    as_reward = kw.pop("as_reward", float)
    batch = kw.get("batch", 1)
    # On a GPU one sample is not bit for bit either.
    limits = _limits(geometry, rule, max(batch, 2) if device == "cuda" else batch)
    nets = [_network(geometry, rule, new, **kw) for new in (False, True)]
    start = [net.connections[("in", "out")].w.clone() for net in nets]
    assert torch.equal(*start)
    runs = [_run(net, rule, device, as_reward) for net in nets]
    _assert_same(runs, **limits)
    if rule != "NoOp":
        w, used = runs[0][-1][2].cpu(), start[0] != 0
        assert (w - start[0]).abs().max() > 1e-2
        assert ((w > 0.0) & (w < _high(geometry)))[used].float().mean() > 0.5
        if geometry.startswith("masked"):
            assert not used.all() and not w[~used].any()
    return nets


@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("geometry, rule", CASES)
def test_new_connection_matches_old_class(geometry, rule, dt):
    """Caught: the channels summed before the kernel; the rate multiplied with the reward
    first; the windows as first factor. They change only the last bits."""
    _compare(geometry, rule, dt=dt)


@pytest.mark.parametrize("batch", [16, 64])
@pytest.mark.parametrize("geometry, rule", CASES)
def test_matches_at_larger_batches(geometry, rule, batch):
    """Caught: the stride ignored; filters and locations exchanged."""
    _compare(geometry, rule, batch=batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("geometry, rule", CASES)
def test_matches_on_gpu(geometry, rule, batch):
    """Caught: the stride ignored."""
    _compare(geometry, rule, batch=batch, device="cuda")


@pytest.mark.parametrize("geometry", ALL)
def test_output_has_the_same_bits(geometry):
    """Before it reaches a voltage near -65, where the last bits of the input are lost.
    Spikes of any size, one sample at a time and all together.

    Caught: the channels and the kernel added up in one sum (seen only for one sample and
    one target neuron).
    """
    old, new = (
        _network(geometry, "NoOp", new).connections[("in", "out")]
        for new in (False, True)
    )
    s = torch.rand(64, *old.source.shape, generator=torch.Generator().manual_seed(5))
    for part in (*s.split(1), s):
        assert torch.equal(old.compute(part), new.compute(part))


OPTIONS = {
    "decay": {"weight_decay": 1e-3},
    "norm": {"norm": 0.3},  # times the upper limit
    "no limits": {"wmin": -INF, "wmax": INF},
    "one limit": {"wmin": -INF, "wmax": 0.6},
    "limit per weight": {"wmax": True},
    "pre only": {"nu": (1.0, 0.0)},
    "post only": {"nu": (0.0, 1.0)},
    "time constants": {"tc_plus": 5.0, "tc_minus": 30.0},
}


@pytest.mark.parametrize("option", OPTIONS)
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("geometry", ["1d gaps", "2d", "3d stride", "masked"])
def test_options_match(geometry, rule, option):
    """Caught: ``norm`` not multiplied with the kernel size; the limits of the weights lost
    where a mask is given."""
    kw = dict(OPTIONS[option])
    if option in ("pre only", "post only") and rule not in ("PostPre", "Hebbian"):
        pytest.skip("this rule has one learning rate")
    if option == "time constants" and rule not in REWARD_RULES:
        pytest.skip("only the reward rules have it")
    if option == "norm":
        kw["norm"] *= _high(geometry)
    if kw.get("wmax") is True:
        size = _network(geometry, "NoOp", True).connections[("in", "out")].w.shape
        kw["wmax"] = _high(geometry) * (0.8 + 0.2 * torch.rand(size))
    _compare(geometry, rule, **kw)


REWARDS_AS_TENSOR = {
    "[]": lambda q: torch.tensor(q),
    "[1]": lambda q: torch.tensor([q]),
}


@pytest.mark.parametrize("form", REWARDS_AS_TENSOR)
@pytest.mark.parametrize("rule", REWARD_RULES)
@pytest.mark.parametrize("geometry", ["2d", "masked"])
def test_reward_in_a_tensor(geometry, rule, form):
    """Caught: the rate multiplied with the reward first."""
    _compare(geometry, rule, as_reward=REWARDS_AS_TENSOR[form])


@pytest.mark.parametrize("rule", ("MSTDP", "PostPre", "Hebbian"))
@pytest.mark.parametrize("geometry", ["1d", "2d", "3d", "masked"])
def test_mean_over_the_batch(geometry, rule):
    """The old ``MSTDPET`` ignores ``reduction`` here.

    Caught: filters and locations exchanged in the rule.
    """
    nu = (16.0, 32.0)
    _compare(geometry, rule, batch=16, reduction=torch.mean, nu=nu)


@pytest.mark.parametrize("rule", ("NoOp", "PostPre"))
@pytest.mark.parametrize("geometry", ["1d", "3d"])
def test_input_without_a_batch_dimension(geometry, rule):
    """``[time, 1, *size]`` for a layer ``(1, *size)`` is one sample.

    Caught: the output not in the form of the target layer.
    """
    nets = [_network(geometry, rule, new) for new in (True, True, False)]
    x = _input(nets[0], STEPS)
    nets[0].run({"in": x}, time=STEPS)
    for net in nets[1:]:
        net.run({"in": x.squeeze(1)}, time=STEPS)
        for a, b in ((net, nets[0]),):
            assert torch.equal(a.layers["out"].v, b.layers["out"].v)
            assert torch.equal(
                a.connections[("in", "out")].w, b.connections[("in", "out")].w
            )
    assert (nets[0].layers["out"].v != nets[0].layers["out"].v[0, 0]).any()


@pytest.mark.parametrize("limits", [(0.0, 3.0), (0.2, 0.6), (-INF, 0.6), (-INF, INF)])
@pytest.mark.parametrize("geometry", [*GEOMETRY, *UNEVEN, *CHANNELS])
def test_default_weights_are_the_same_draw(geometry, limits):
    """``LocalConnection`` draws with numpy and spreads the numbers between two finite
    limits. The others draw with torch and cut them to the limits.

    Caught: the numbers of ``LocalConnection`` drawn with torch, or only cut; those of
    the others spread.
    """
    if geometry.startswith("masked") and limits[0] == 0.2:
        pytest.skip("the old class then has weights outside the receptive fields")
    kw = dict(wmin=limits[0], wmax=limits[1])
    old, new = (
        _network(geometry, "NoOp", side, **kw).connections[("in", "out")]
        for side in (False, True)
    )
    assert torch.equal(old.w, new.w)
    assert old.w.std() > 0.1


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("geometry", ["1d gaps", "2d", "3d", "masked", "masked uneven"])
def test_file_of_the_old_class_loads(geometry, rule):
    """The whole network's ``state_dict``, after learning. The old one keeps no traces of
    a rule in its file, so both sides are reset.

    Caught: the mask in the file dropped.
    """
    old = _network(geometry, rule, False)
    _run(old, rule)
    new = _network(geometry, rule, True)
    with torch.no_grad():
        new.connections[("in", "out")].w.mul_(0.5)
    new.add_monitor(Monitor(new.layers["out"], ["s", "v"], time=STEPS), "out")
    file = io.BytesIO()
    torch.save(old.state_dict(), file)
    file.seek(0)
    new.load_state_dict(torch.load(file, weights_only=True))
    for net in (old, new):
        net.reset_state_variables()
    _assert_same([_run(net, rule) for net in (old, new)], **_limits(geometry, rule))


def test_file_with_wrong_locations_loads_as_it_was_trained():
    """For an input that is not square the old class reads other inputs than it should. A
    network trained that way goes on with the same weights, and says so.

    Caught: the mask in the file ignored; no warning.
    """

    def build(new):
        net = Network()
        net.add_layer(Input(shape=(5, 7), traces=True), "in")
        net.add_layer(LIFNodes(n=24, traces=True, thresh=THRESH), "out")
        name = "MCC_LocalConnection" if new else "LocalConnection"
        np.random.seed(0)
        conn = getattr(T, name)(
            *(net.layers[k] for k in ("in", "out")),
            (2, 2),
            1,
            1,
            nu=(1e-3, 1e-2),
            update_rule=(M if new else L).PostPre,
            input_shape=(5, 7),
            wmin=0.0,
            wmax=3.0,
        )
        net.add_connection(conn, "in", "out")
        return net

    old, new = build(False), build(True)
    assert not torch.equal(*(n.connections[("in", "out")].w != 0 for n in (old, new)))
    # It has learned before, so it holds limits that belong to its own mask.
    new.run({"in": _input(new, 40, seed=2)}, time=40)
    new.reset_state_variables()
    with pytest.warns(UserWarning, match="mask"):
        new.load_state_dict(old.state_dict())
    x = _input(old, 40)
    for net in (old, new):
        net.run({"in": x.clone()}, time=40)
    a, b = (net.connections[("in", "out")].w for net in (old, new))
    assert torch.equal(a, b) and torch.equal(old.layers["out"].v, new.layers["out"].v)


def test_mask_of_a_file_replaces_the_one_a_network_learned_with():
    """The limits that hold masked weights at 0 follow the mask of the file.

    Caught: the old limits kept.
    """
    size = _network("masked", "NoOp", True).connections[("in", "out")].w
    g = torch.Generator().manual_seed(5)
    nets = []
    for _ in range(2):
        w = torch.rand(size.shape, generator=g) * (size != 0)
        w = w * (torch.rand(size.shape, generator=g) < 0.7)  # missing in one of them
        nets.append(_network("masked", "PostPre", True, w=w))
        nets[-1].run({"in": _input(nets[-1], STEPS)}, time=STEPS)
        # A run ends by dropping the limits. One more learning step by hand keeps them.
        nets[-1].connections[("in", "out")].update(learning=True)
    with pytest.warns(UserWarning, match="mask"):
        nets[1].load_state_dict(copy.deepcopy(nets[0].state_dict()))
    before = nets[0].connections[("in", "out")].w.clone()
    for net in nets:
        net.run({"in": _input(net, STEPS, seed=2)}, time=STEPS)
    a, b = (net.connections[("in", "out")].w for net in nets)
    assert torch.equal(a, b) and (a - before).abs().max() > 1e-2


def _fill(w):
    w.fill_(0.4)


def _slice(w):
    w[:] = 0.4


def _data(w):
    w.data.fill_(0.4)


@pytest.mark.parametrize("rule", ["NoOp", "PostPre"])
@pytest.mark.parametrize("learning", [True, False])
@pytest.mark.parametrize("write", [_fill, _slice, _data, torch.nn.init.uniform_])
def test_writing_into_the_weights_leaves_the_mask(write, learning, rule):
    """Also between two runs, and when nothing learns. The old class masks its weights at
    the end of every step.

    Caught: the mask applied only while learning.
    """
    nets = [_network("masked", rule, new) for new in (False, True)]
    x = _input(nets[0], 2 * STEPS)
    for net in nets:
        net.learning = learning
        for part in x.split(STEPS):
            torch.manual_seed(1)
            with torch.no_grad():
                write(net.connections[("in", "out")].w)
            net.run({"in": part}, time=STEPS)
            net.reset_state_variables()
    a, b = (net.connections[("in", "out")].w for net in nets)
    assert torch.equal(a, b) and (a == 0).any() and (a != 0).any()


def test_writing_between_two_steps_leaves_the_mask():
    """The next step already uses the masked weights. (The end of a run looks at the
    weights in any case.)

    Caught: a write that is seen only before the first learning step.
    """
    net = _network("masked", "PostPre", True)
    conn = net.connections[("in", "out")]
    net.run({"in": _input(net, STEPS)}, time=STEPS)
    s = torch.ones(1, *net.layers["in"].shape)
    for _ in range(2):
        conn.update(learning=True)
        conn.w.fill_(0.5)
        # 4 by 4 inputs at every location
        assert torch.equal(conn.compute(s), torch.full((1, 3, 9), 8.0))


@pytest.mark.parametrize("limits", [(0.0, 1.0), (0.0, INF), (-INF, INF)])
@pytest.mark.parametrize("rule", ["PostPre", "Hebbian", "MSTDPET"])
def test_given_weights_that_the_limits_set_to_0_stay_0(rule, limits):
    """Caught: the mask made before the limits."""
    fields = _network("masked", "NoOp", True).connections[("in", "out")].w != 0
    g = torch.Generator().manual_seed(4)
    w = (2 * torch.rand(fields.shape, generator=g) - 1) * fields
    kw = {"wmin": limits[0], "wmax": limits[1], "w": w}
    nets = [_network("masked", rule, new, **kw) for new in (False, True)]
    a, b = (_run_quietly(net, rule) for net in nets)
    assert torch.equal(a, b) and (a != w.clamp(*limits)).any()
    assert ((a == 0) & fields).any() == (limits != (-INF, INF))


def _run_quietly(net, rule):
    """The weights after a run in which the target may stay silent."""
    kw = {"reward": 0.7} if rule in REWARD_RULES else {}
    net.layers["out"].thresh.fill_(-64.5)
    net.run({"in": _input(net, STEPS)}, time=STEPS, **kw)
    return net.connections[("in", "out")].w


@pytest.mark.parametrize("shape", [(16,), (1, 16), (1, 1, 16), (1, 4, 4)])
def test_a_flat_layer_is_a_square(shape):
    """Caught: a size of 1 in front taken for the height."""
    weights = []
    for cls in (T.LocalConnection, T.MCC_LocalConnection):
        np.random.seed(0)
        weights.append(cls(Input(shape=shape), LIFNodes(n=9), 2, 1, 1).w)
    assert torch.equal(*weights)


@pytest.mark.parametrize("value", [0.5, torch.tensor([0.5])], ids=["float", "[1]"])
def test_one_number_as_bias_counts_for_every_weight(value):
    """As for a dense connection: each weight adds it, spike or not.

    Caught: it counts once per target.
    """
    source, target = Input(shape=(2, 6)), LIFNodes(shape=(3, 3))
    pipeline = [Weight("w", torch.zeros(2, 9, 2)), Bias("b", value)]
    conn = T.MulticompartmentConnection(
        source, target, device="cpu", pipeline=pipeline, topology=Local(2, 2, 3)
    )
    assert torch.equal(conn.compute(torch.ones(1, 2, 6)), torch.full((1, 3, 3), 2.0))


def test_plot_is_the_same(monkeypatch):
    """Caught: the first filter drawn in place of the one asked for."""
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "pause", lambda _: None)
    source, target = Input(shape=(1, 8, 8)), LIFNodes(shape=(4, 3, 3))
    pictures = []
    for cls in (T.LocalConnection2D, T.MCC_LocalConnection2D):
        torch.manual_seed(0)
        conn = cls(source, target, 4, 2, 4, wmin=0.0, wmax=1.0)
        for kw in ({}, {"output_channel": 1}):
            pictures.append(plot_local_connection_2d_weights(conn, **kw).get_array())
    plt.close("all")
    # The second filter's kernel at the first location.
    kernel = conn.w.view(4, 9, 4, 4)[1, 0]
    assert (pictures[1][:4, :4] == kernel.numpy()).all() and pictures[0].std() > 0.1
    assert (pictures[0] == pictures[2]).all() and (pictures[1] == pictures[3]).all()


@pytest.mark.parametrize("how", ["state_dict", "whole", "deepcopy", "device"])
@pytest.mark.parametrize("rule", ("DiehlAndCook", *RULES[1:]))
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("geometry", ["2d channels", "masked"])
def test_interrupted_run_goes_on(geometry, rule, how, batch, tmp_path):
    """Saved, copied or moved in the middle of a run, the network continues bit for bit,
    with the traces of its rule.

    Caught: the mask not saved.
    """
    if how == "device" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    def build():
        n = torch.Size(ALL[geometry][2]).numel()
        return _network(geometry, rule, True, batch=batch, b=torch.ones(n), norm=0.9)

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
