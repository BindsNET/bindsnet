"""Six faults found by a search on 30 December 2026. Each test failed before its repair.

Planted mistakes that were caught are named in the docstrings.
"""

import warnings

import numpy as np
import pytest
import torch

from bindsnet.conversion.nodes import SubtractiveResetIFNodes
from bindsnet.network import Network, load
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import (
    AdaptiveLIFNodes,
    BoostedLIFNodes,
    ConductanceNodes,
    CurrentLIFNodes,
    DiehlAndCookNodes,
    IFNodes,
    Input,
    LIFNodes,
    McCullochPitts,
)
from bindsnet.network.topology import Connection, MulticompartmentConnection
from bindsnet.network.topology_features import (
    AdaptationBaseSynapsHistory,
    Bias,
    Degradation,
    Intensity,
    Weight,
)
from bindsnet.utils import time_steps

NO_THETA = {"theta_plus": 0.0}
ONE_BY_ONE = {"theta_plus": 0.0, "one_spike": False}
LAYERS = {
    IFNodes: {},
    LIFNodes: {},
    BoostedLIFNodes: {},
    CurrentLIFNodes: {},
    AdaptiveLIFNodes: NO_THETA,
    DiehlAndCookNodes: ONE_BY_ONE,
    ConductanceNodes: ONE_BY_ONE,
    SubtractiveResetIFNodes: {},
}
name = lambda kind: kind.__name__  # noqa: E731


def spike_steps(net, layer, time, **kwargs):
    net.add_monitor(Monitor(net.layers[layer], ["s"]), "m")
    net.run({}, time=time, **kwargs)
    s = net.monitors["m"].get("s")
    return [s[:, 0, i].nonzero().flatten().tolist() for i in range(s.shape[2])]


# 1. No spike in the pause.
@pytest.mark.parametrize("kind", LAYERS, ids=name)
def test_no_spike_in_the_pause_with_injected_voltage(kind):
    """A push far above threshold at every step: one spike, a pause of 5 steps, a spike.

    Caught: the check left out of any one layer; read after the counter went down
    (one step too early)."""
    net = Network(dt=1.0, learning=False)
    net.add_layer(kind(n=2, refrac=5, **LAYERS[kind]), "a")
    push = torch.tensor([1e4, 0.0])
    fired, quiet = spike_steps(net, "a", 20, injects_v={"a": push})
    gap = 5 if kind is CurrentLIFNodes else 6  # it counts down first
    assert np.diff(fired).tolist() == [gap] * (len(fired) - 1) and len(fired) > 2
    assert quiet == []


@pytest.mark.parametrize(
    "kind", [LIFNodes, AdaptiveLIFNodes, DiehlAndCookNodes, ConductanceNodes], ids=name
)
def test_self_active_cell_keeps_its_pause(kind):
    """Rest above threshold: the cell fires by itself, never within ``refrac``.

    Its voltage recovers during the pause, so it fires at the first free step."""
    net = Network(dt=0.1, learning=False)
    settings = dict(rest=-45.0, reset=-60.0, thresh=-50.0, tc_decay=2.0, refrac=5.0)
    net.add_layer(kind(n=1, **settings, **LAYERS[kind]), "a")
    (fired,) = spike_steps(net, "a", 30)
    assert set(np.diff(fired)) == {51}


def test_a_clamp_still_forces_a_spike_in_the_pause():
    net = Network(dt=1.0, learning=False)
    net.add_layer(LIFNodes(n=1, refrac=5), "a")
    (fired,) = spike_steps(net, "a", 8, clamp={"a": torch.ones(8, 1, dtype=torch.bool)})
    assert fired == list(range(8))


# 2. A stimulus without a batch dimension.
def running(batch):
    net = Network(dt=0.1, learning=False, batch_size=batch)
    net.add_layer(Input(n=2, traces=True), "X")
    net.add_layer(ConductanceNodes(n=2, **ONE_BY_ONE), "E")
    net.add_connection(
        MulticompartmentConnection(
            net.layers["X"],
            net.layers["E"],
            device="cpu",
            pipeline=[Weight("w", value=torch.eye(2))],
        ),
        "X",
        "E",
    )
    net.run({"X": torch.ones(20, batch, 2)}, time=2.0)
    return net


@pytest.mark.parametrize("order", [("X", "E"), ("E", "X")])
@pytest.mark.parametrize("flat", ["X", "E"])
def test_order_of_the_inputs_does_not_matter(order, flat):
    """One input with three samples, one without a batch: it goes to all three.

    Caught: the batch size read from the first input only; no spreading."""
    torch.manual_seed(0)
    one = (torch.rand(20, 2) < 0.5).float()
    many = (torch.rand(20, 3, 2) < 0.5).float()
    given = {k: one if k == flat else many for k in order}
    full = {
        k: v if v.dim() == 3 else v.unsqueeze(1).repeat(1, 3, 1)
        for k, v in given.items()
    }
    a, b = running(3), running(3)
    a.run(dict(given), time=2.0)
    b.run(full, time=2.0)
    assert a.batch_size == 3
    for layer in "XE":
        for k, v in b.layers[layer].state_dict().items():
            assert torch.equal(a.layers[layer].state_dict()[k], v), (layer, k)


@pytest.mark.parametrize("batch", [1, 2, 3])
@pytest.mark.parametrize("shape", [(3, 4, 4), (4, 4), (1, 4, 4)])
@pytest.mark.parametrize("image_first", [False, True])
def test_an_image_without_batch_is_no_batch(shape, batch, image_first):
    """``[time, *shape]``: the channels or rows are not samples.

    Caught: the batch size read from the second dimension of every input."""
    torch.manual_seed(0)
    image, x = 9 * torch.rand(6, *shape), torch.ones(6, batch, 4)

    def run(image):
        net = Network(dt=1.0, learning=False)
        net.add_layer(Input(4), "X")
        net.add_layer(IFNodes(shape=shape), "Y")
        given = {"Y": image, "X": x} if image_first else {"X": x, "Y": image}
        net.run(given, time=6)
        assert net.batch_size == batch
        return net.layers["Y"].v

    full = image.unsqueeze(1).repeat(1, batch, *(1 for _ in shape))
    assert torch.equal(run(image), run(full))


def test_the_inputs_of_the_caller_stay_as_they_are():
    """Caught: the spread input written back, so the next batch size was refused."""
    net = running(3)
    x, e = torch.ones(5, 3, 2), torch.ones(5, 2)
    given = {"X": x, "E": e}
    net.run(given, time=0.5)
    assert given["X"] is x and given["E"] is e
    net.reset_state_variables()
    given["X"] = torch.ones(5, 2, 2)
    net.run(given, time=0.5)
    assert net.batch_size == 2


def test_an_unknown_layer_does_not_set_the_batch_size():
    net = running(3)
    with pytest.warns(UserWarning, match="no layer 'Z'"):
        net.run({"Z": torch.ones(5, 7, 2), "X": torch.ones(5, 3, 2)}, time=0.5)
    assert net.batch_size == 3


def test_a_new_batch_size_empties_the_recordings():
    net = Network(dt=1.0, learning=False)
    net.add_layer(Input(n=2), "X")
    net.add_monitor(Monitor(net.layers["X"], ["s"]), "m")
    net.run({"X": torch.ones(4, 1, 2)}, time=4)
    net.layers["X"].reset_state_variables()
    net.run({"X": torch.ones(3, 2, 2)}, time=3)
    assert net.monitors["m"].get("s").shape == (3, 2, 2)


def test_losing_only_a_pause_is_said_too():
    """The neuron is back at rest, in its pause. Caught: only ``v`` looked at."""
    net = Network(dt=1.0, learning=False, batch_size=2)
    net.add_layer(IFNodes(n=1, refrac=5), "a")
    net.run({"a": 100 * torch.ones(1, 2, 1)}, time=1)
    net.run({}, time=2)
    layer = net.layers["a"]
    assert not layer.s.any() and (layer.v == layer.reset).all()
    with pytest.warns(UserWarning, match="batch size"):
        net.run({"a": torch.zeros(1, 1, 1)}, time=1)


def test_a_pause_that_is_over_is_no_activity():
    """Its counter runs on below zero. Caught: compared with zero."""
    net = Network(dt=1.0, learning=False, batch_size=2)
    net.add_layer(IFNodes(n=1, refrac=2), "a")
    net.run({"a": 100 * torch.ones(1, 2, 1)}, time=1)
    net.run({}, time=9)
    assert (net.layers["a"].refrac_count < 0).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net.run({"a": torch.zeros(1, 1, 1)}, time=1)


def test_a_batch_without_samples():
    """Caught: the old state compared with a sample that is not there."""
    net = running(3)
    net.run({"X": torch.ones(5, 0, 2), "E": torch.ones(5, 0, 2)}, time=0.5)
    assert net.layers["E"].v.shape == (0, 2)


def test_a_reset_leaves_the_input_of_the_caller():
    """``McCullochPitts`` holds the input itself. Caught: ``v.zero_()``."""
    layer = McCullochPitts(n=2)
    layer.set_batch_size(1)
    x = torch.ones(1, 2)
    layer.forward(x)
    layer.reset_state_variables()
    assert (x == 1).all() and not layer.v.any()


@pytest.mark.parametrize("kind", [*LAYERS, McCullochPitts], ids=name)
def test_no_word_after_a_reset(kind):
    net = Network(dt=1.0, learning=False, batch_size=2)
    net.add_layer(kind(n=2, **LAYERS.get(kind, {})), "a")
    x = 30 * torch.ones(3, 2, 2)
    net.run({"a": x}, time=3)
    net.reset_state_variables()
    assert (x == 30).all()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net.run({"a": torch.zeros(1, 1, 2)}, time=1)


def test_two_batch_sizes_are_refused():
    with pytest.raises(ValueError, match="batch sizes"):
        running(3).run({"X": torch.ones(5, 3, 2), "E": torch.ones(5, 2, 2)}, time=0.5)


def test_losing_the_activity_of_a_batch_is_said():
    """Caught: no warning; a warning also for a network at rest."""
    with pytest.warns(UserWarning, match=r"from 3 to 1.*'E' came without batch"):
        running(3).run({"E": torch.zeros(1, 2)}, time=0.1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net = running(3)
        net.reset_state_variables()
        net.run({"E": torch.zeros(1, 2)}, time=0.1)
        net.run({"X": torch.zeros(1, 1, 2)}, time=0.1)  # the same size
    assert net.batch_size == 1


# 3. One value for each neuron.
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("kind", LAYERS, ids=name)
def test_pause_and_reset_per_neuron(kind, batch):
    """Each neuron does what a layer with its own numbers does.

    Caught: the value of neuron 0 used for all."""
    values = {"refrac": [2.0, 5.0, 9.0]}
    if kind is not BoostedLIFNodes:  # it has no ``reset``
        values["reset"] = [-65.0, -70.0, -80.0]
    torch.manual_seed(1)
    x = 20 * torch.rand(60, batch, 3)

    def spikes_and_voltage(n, columns, **kw):
        layer = kind(n=n, **kw, **LAYERS[kind])
        layer.compute_decays(1.0)
        layer.set_batch_size(batch)
        out = []
        for t in range(60):
            layer.forward(x[t][:, columns].clone())
            out.append(torch.stack((layer.s.float(), layer.v)))
        return torch.stack(out)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.tensor(tensor) in the constructors
        got = spikes_and_voltage(
            3, [0, 1, 2], **{k: torch.tensor(v) for k, v in values.items()}
        )
    for i in range(3):
        alone = spikes_and_voltage(1, [i], **{k: v[i] for k, v in values.items()})
        assert torch.equal(got[..., [i]], alone)
    assert got[:, 0].sum() > 0


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("kind", LAYERS, ids=name)
def test_start_per_neuron_after_a_reset(kind, batch):
    """Caught: ``v.fill_``, which takes one number only."""
    start = torch.tensor([-65.0, -70.0, -80.0])
    from_reset = kind in (IFNodes, SubtractiveResetIFNodes)
    if kind is BoostedLIFNodes:
        pytest.skip("its rest is 0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        layer = kind(n=3, **{"reset" if from_reset else "rest": start}, **LAYERS[kind])
    layer.compute_decays(1.0)
    layer.set_batch_size(batch)
    layer.forward(torch.rand(batch, 3))
    layer.reset_state_variables()
    assert torch.equal(layer.v, start.expand(batch, 3))


# 4. A time in single precision.
def test_a_time_in_single_precision_loses_no_step():
    """Caught: the allowance of 1e-6 of a step; one so large that 0.99 of a step counts."""
    for dt in (0.1, 0.05, 0.2, 1.0):
        for n in (*range(1, 3000), 10_000, 100_000):
            time = n * dt
            assert time_steps(torch.tensor(time, dtype=torch.float32), dt) == n
            assert time_steps(np.float32(time), dt) == n
    for n in (1, 371, 2000):
        time = torch.tensor((n + 0.9) * 0.1, dtype=torch.float32)
        assert time_steps(time, 0.1) == n
        assert time_steps(torch.tensor(n * 0.1), torch.tensor(0.1)) == n
        assert time_steps(n * 0.1, torch.tensor(0.1)) == n
    # Only ``dt`` is a tensor: 19 * 0.3 over it is 18.999998.
    assert all(time_steps(n * 0.3, torch.tensor(0.3)) == n for n in range(1000))
    # Most of a step is no step, also where single precision is coarse.
    assert time_steps(torch.tensor(100_000.97), 1.0) == 100_000
    assert time_steps(torch.tensor(2_000_000.875), 1.0) == 2_000_000


# 5. An offset of the other sign.
@pytest.mark.parametrize(
    "pipeline, mixed",
    [
        ([("w", 1.0), ("b", -1.0)], True),
        ([("w", -1.0), ("b", 1.0)], True),
        ([("b", -1.0), ("w", 1.0)], True),
        ([("w", 1.0), ("d", 1.0)], True),  # it subtracts
        ([("b", 1.0), ("w", -1.0)], False),  # the weight turns the offset round
        ([("w", -1.0), ("d", 1.0)], False),
        ([("w", 1.0), ("i", -1.0), ("b", 1.0)], True),
        ([("w", -1.0), ("i", -1.0), ("b", -1.0)], True),
        ([("w", 1.0), ("b", 1.0)], False),
        ([("w", -1.0), ("b", -1.0)], False),
        ([("w", 1.0), ("i", -1.0), ("b", -1.0)], False),
        ([("w", 1.0), ("b", 0.0)], False),
        ([("w", 1.0), ("i", -1.0)], False),
        ([("w", 0.0), ("b", -1.0)], False),
    ],
)
def test_offset_of_the_other_sign_is_refused(pipeline, mixed):
    """Caught: each feature checked alone; the sign of ``Intensity`` left out."""
    made = {"w": Weight, "b": Bias, "i": Intensity, "d": Degradation}
    net = Network(dt=1.0, learning=False)
    net.add_layer(Input(n=2), "X")
    net.add_layer(ConductanceNodes(n=2), "E")
    parts = [made[k](k, value=torch.full((2, 2), v)) for k, v in pipeline]
    net.add_connection(
        MulticompartmentConnection(
            net.layers["X"], net.layers["E"], device="cpu", pipeline=parts
        ),
        "X",
        "E",
    )
    if mixed:
        with pytest.raises(ValueError, match="both signs"):
            net.run({"X": torch.ones(2, 2)}, time=2)
    else:
        net.run({"X": torch.ones(2, 2)}, time=2)


def net_into_conductances():
    net = Network(dt=1.0, learning=False)
    net.add_layer(Input(n=2), "X")
    net.add_layer(ConductanceNodes(n=2), "E")
    return net, net.layers["X"], net.layers["E"]


def test_offset_per_target_and_of_an_old_connection():
    """Caught: offsets given once per target, or ``b`` of ``Connection``, left out."""
    for sign in (1.0, -1.0):
        net, x, e = net_into_conductances()
        parts = [
            Weight("w", value=torch.ones(2, 2)),
            Bias("b", value=torch.full((2,), sign)),
        ]
        c = MulticompartmentConnection(x, e, device="cpu", pipeline=parts)
        assert parts[1].per_target
        old, x_old, e_old = net_into_conductances()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            c_old = Connection(
                x_old, e_old, w=torch.ones(2, 2), b=torch.full((2,), sign)
            )
        for net, c in ((net, c), (old, c_old)):
            net.add_connection(c, "X", "E")
            if sign < 0:
                with pytest.raises(ValueError, match="both signs"):
                    net.run({"X": torch.ones(2, 2)}, time=2)
            else:
                net.run({"X": torch.ones(2, 2)}, time=2)


def test_the_check_does_not_call_the_function_of_the_caller():
    """It may draw random numbers or count. Caught: called once more in each run."""
    calls = []

    def function(value):
        calls.append(1)
        return value

    net, x, e = net_into_conductances()
    d = Degradation("d", value=torch.ones(2, 2), degrade_function=function)
    c = MulticompartmentConnection(x, e, device="cpu", pipeline=[d])
    net.add_connection(c, "X", "E")
    before = len(calls)
    net._check_signs()
    assert len(calls) == before


def test_a_value_that_is_zero_only_at_first_hides_nothing():
    """Caught: the zeros of a feature that changes by itself counted as no sign."""
    net, x, e = net_into_conductances()
    parts = [
        AdaptationBaseSynapsHistory(
            "a",
            value=torch.zeros(2, 2),
            ann_values=[torch.rand(3, 2), torch.rand(2, 1)],
        ),
        Weight("w", value=torch.ones(2, 2)),
        Bias("b", value=-torch.ones(2, 2)),
    ]
    c = MulticompartmentConnection(x, e, device="cpu", pipeline=parts)
    net.add_connection(c, "X", "E")
    with pytest.raises(ValueError, match="both signs"):
        net._check_signs()


# 6. The precision of a layer.
def test_a_new_batch_size_keeps_half_precision():
    layer = LIFNodes(n=2, traces=True)
    layer.compute_decays(1.0)
    layer.set_batch_size(1)
    layer.half().set_batch_size(3)
    assert layer.v.dtype is layer.refrac_count.dtype is layer.x.dtype is torch.float16


@pytest.mark.parametrize("kind", LAYERS, ids=name)
def test_a_new_batch_size_keeps_the_precision(kind, tmp_path):
    """Saved in double, loaded where single is the default, then given three samples.

    Caught: ``v`` made in the default type."""
    before = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        net = Network(dt=1.0, learning=False)
        net.add_layer(kind(n=2, traces=True, **LAYERS[kind]), "a")
        net.run({"a": torch.ones(3, 1, 2)}, time=3)
        net.save(str(tmp_path / "net.pt"))
        torch.set_default_dtype(torch.float32)
        net = load(str(tmp_path / "net.pt"))
        net.reset_state_variables()
        net.run({"a": torch.ones(3, 3, 2, dtype=torch.float64)}, time=3)
        layer = net.layers["a"]
        for state in ("v", "refrac_count", "x", "g_exc", "g_inh", "i"):
            if hasattr(layer, state):
                assert getattr(layer, state).dtype is torch.float64, state
        fresh = kind(n=2, traces=True, **LAYERS[kind])
        fresh.set_batch_size(1)
        assert fresh.v.dtype is torch.float32  # the first size takes the default
    finally:
        torch.set_default_dtype(before)
