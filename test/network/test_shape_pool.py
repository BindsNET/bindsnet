"""The max-pool shape of a ``MulticompartmentConnection``, in 1, 2 and 3 dimensions.

It is compared with ``MaxPool1dConnection``, ``MaxPool2dConnection`` and
``MaxPoo3dConnection`` on the same seeded network. Both do the same arithmetic in the same
order, so spikes, voltages and running counts must be equal with ``torch.equal`` for any
number of samples, on a CPU and on a GPU. It is also compared with ``MaxPoolReference`` of
``shape_reference.py``, a loop over all windows that was written without reading this
shape. Each docstring names a deliberate error that its test was seen to catch.
"""

import copy
import io
import math
import random

import pytest
import torch
from shape_reference import MaxPoolReference

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network, load
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor, NetworkMonitor
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes
from bindsnet.network.shapes import MaxPool

STEPS = 20
OLD = {1: T.MaxPool1dConnection, 2: T.MaxPool2dConnection, 3: T.MaxPoo3dConnection}
NEW = {
    1: T.MCC_MaxPool1dConnection,
    2: T.MCC_MaxPool2dConnection,
    3: T.MCC_MaxPool3dConnection,
}
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]

# source shape, target shape, and kernel, stride, padding, dilation as a user gives them
GEOMETRY = {
    "1d": ((3, 12), (3, 10), (3,)),
    "1d all": ((2, 17), (2, 8), (4, 2, 2, 2)),
    "1d stride None": ((2, 12), (2, 4), (3, None)),
    "2d": ((3, 6, 8), (3, 3, 4), (2, 2)),
    "2d all": ((2, 9, 8), (2, 5, 5), ((3, 2), (2, 1), (1, 0), (1, 3))),
    "2d one channel": ((1, 6, 6), (1, 6, 6), (3, 1, 1)),
    "3d": ((2, 4, 6, 4), (2, 2, 3, 2), (2, 2)),
    "3d all": (
        (2, 5, 6, 7),
        (2, 5, 3, 3),
        ((3, 2, 1), (1, 2, 3), (1, 1, 0), (1, 2, 1)),
    ),
}
DECAYS = (None, 0.1, 1)


def _network(geometry, new=True, batch=1, dt=1.0, target=None, **kw):
    """The old connection or its new version, from the same arguments."""
    source, out, args = GEOMETRY[geometry]
    net = Network(dt=dt, batch_size=batch)
    net.add_layer(Input(shape=source), "in")
    net.add_layer(target or LIFNodes(shape=out, thresh=-60.0), "out")
    cls = (NEW if new else OLD)[len(source) - 1]
    conn = cls(net.layers["in"], net.layers["out"], *args, **kw)
    net.add_connection(conn, "in", "out")
    return net


def _conn(net):
    return net.connections[("in", "out")]


def _counts(net):
    return getattr(_conn(net), "topology", _conn(net)).firing_rates


def _input(net, steps, batch=None, seed=1):
    g = torch.Generator().manual_seed(seed)
    size = (steps, batch or net.batch_size, *net.layers["in"].shape)
    return torch.rand(*size, generator=g) < 0.3


def _run(net, x):
    """Spikes and voltages of every step, and the counts after the last one."""
    net.add_monitor(Monitor(net.layers["out"], ["s", "v"]), "out")
    net.run({"in": x}, time=len(x) * net.dt)
    monitor = net.monitors["out"]
    return monitor.get("s"), monitor.get("v"), _counts(net).clone()


def _assert_equal(first, other):
    """Two lists of what ``_run`` returns."""
    assert first[-1][0].any() and first[-1][0].float().mean() < 0.9
    for i, chunks in enumerate(zip(first, other, strict=True)):
        for name, a, b in zip(("spikes", "voltages", "counts"), *chunks, strict=True):
            assert a.dtype == b.dtype, f"type of the {name} in chunk {i}"
            assert torch.equal(a, b), f"{name} differ in chunk {i}"


### Against the old classes ###


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("batch", [1, 16, 64])
@pytest.mark.parametrize("decay", DECAYS)
@pytest.mark.parametrize("geometry", GEOMETRY)
def test_new_connection_matches_old_class(geometry, decay, batch, device):
    """Three chunks of input, with a reset before the last.

    Caught: the decay applied after the spikes are counted, or left out; the count given
    in place of the spike; stride and dilation exchanged; no reset of the counts.
    """
    runs = []
    for new in (False, True):
        net = _network(geometry, new, batch, decay=decay)
        x = _input(net, 3 * STEPS).to(device)
        net.to(device)
        runs.append([_run(net, x[i * STEPS : (i + 1) * STEPS]) for i in (0, 1)])
        net.reset_state_variables()
        runs[-1].append(_run(net, x[2 * STEPS :]))
    _assert_equal(*runs)


@pytest.mark.parametrize("geometry", ["1d all", "2d all", "3d all"])
def test_another_number_of_samples_starts_afresh(geometry):
    """Without a reset, a run with another number of samples starts from 0, as in the old
    classes.

    Caught: the counts of the first sample kept for all.
    """
    runs = []
    for new in (False, True):
        net = _network(geometry, new, decay=0.1)
        batches = enumerate((1, 4, 1))
        runs.append([_run(net, _input(net, STEPS, b, seed=i)) for i, b in batches])
    _assert_equal(*runs)


@pytest.mark.parametrize("geometry", GEOMETRY)
def test_activity_that_is_not_spikes(geometry):
    """An ``Input`` layer passes any number on, and also negative ones are counted.

    Caught: the activity turned into True and False.
    """
    runs = []
    for new in (False, True):
        net = _network(geometry, new, batch=2, dt=0.5)
        size = (STEPS, 2, *net.layers["in"].shape)
        x = 3 * torch.randn(*size, generator=torch.Generator().manual_seed(1)) + 1
        runs.append([_run(net, x)])
    _assert_equal(*runs)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("geometry", ["1d", "2d all", "3d"])
def test_file_of_the_old_class_loads(geometry, device):
    """The ``state_dict`` of a whole network in the middle of a run: the new network goes
    on where the old one was, also when it was moved to a GPU before.

    Caught: the limits of weights that such a file holds taken for unknown entries; the
    counts loaded to the device on which the connection was made.
    """
    old, new = (_network(geometry, side, batch=2, decay=0.1) for side in (False, True))
    x = _input(old, 2 * STEPS)
    _run(old, x[:STEPS])
    file = io.BytesIO()
    torch.save(old.state_dict(), file)
    file.seek(0)
    old.to(device), new.to(device)
    new.load_state_dict(torch.load(file, weights_only=True))
    assert _counts(new).any() and _counts(new).device.type == device
    _assert_equal(*([_run(net, x[STEPS:].to(device))] for net in (old, new)))


### Against a loop over all windows ###


def _random_geometry(rng):
    """Every number drawn separately per dimension, as torch and the shape accept them."""
    dims = rng.randint(1, 3)
    size, kernel, stride, padding, dilation = [], [], [], [], []
    for _ in range(dims):
        k, d = rng.randint(1, 3), rng.randint(1, 3)
        reach = d * (k - 1) + 1
        kernel.append(k), dilation.append(d), stride.append(rng.randint(1, 3))
        padding.append(rng.randint(0, k // 2))
        # Large enough that no window lies wholly on padding.
        size.append(rng.randint(reach, reach + 3))
    return rng.randint(1, 3), *map(tuple, (size, kernel, stride, padding, dilation))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", range(40))
def test_output_equals_a_loop(seed, device):
    """Random shapes, 12 steps, a reset after 8. With a decay two counts may lie so close
    that single precision cannot order them: such a case would show in ``margin``.

    Caught: the last of several equal counts chosen; padding exchanged between the
    dimensions; counts shared by the samples.
    """
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    channels, size, *geometry = _random_geometry(rng)
    decay = rng.choice([None, 0.25, 0.3, 1])
    reference = MaxPoolReference(channels, size, *geometry, decay=decay)
    batch = rng.randint(1, 3)
    source = Input(shape=reference.source_shape)
    target = LIFNodes(shape=reference.target_shape)
    source.set_batch_size(batch)
    topology = MaxPool(*geometry, decay=decay)
    conn = T.MulticompartmentConnection(source, target, "cpu", topology=topology)
    conn.to(device)
    for step in range(12):
        if step == 8:
            conn.reset_state_variables()
            reference.reset()
        s = torch.rand(batch, channels, *size, generator=g) < 0.4
        expected = reference.step(s)
        assert reference.margin > 1e-4
        out = conn.compute(s.to(device)).cpu()
        assert out.dtype == torch.float32 and torch.equal(out.double(), expected)
        counts = topology.firing_rates.cpu().double()
        assert torch.allclose(counts, reference.counts, rtol=0, atol=1e-5)


def test_numbers_by_hand():
    """One window over neurons 0 and 1, one over 2 and 3. The winner's spike of this step
    crosses, not that of the neuron that happens to spike.

    Caught: the largest spike of the window; the count given in place of the spike.
    """
    net = _network_1d(4, 2, kernel_size=2, stride=2)
    steps = [
        ([1, 0, 0, 0], [1, 0]),  # 0 leads; 2 and 3 are equal, 2 counts and is silent
        ([0, 1, 0, 1], [0, 1]),  # 0 and 1 are equal, the first counts; 3 leads
        ([0, 1, 1, 0], [1, 1]),  # 1 leads; 2 and 3 are equal, 2 counts and spikes
        ([1, 0, 0, 1], [1, 1]),  # 0 and 1 are equal again; 3 leads
    ]
    for s, expected in steps:
        out = _conn(net).compute(torch.tensor([[s]], dtype=torch.bool))
        assert out.tolist() == [[expected]]


def _network_1d(n, out, **kw):
    net = Network()
    net.add_layer(Input(shape=(1, n)), "in")
    net.add_layer(LIFNodes(shape=(1, out)), "out")
    conn = T.MCC_MaxPool1dConnection(net.layers["in"], net.layers["out"], **kw)
    net.add_connection(conn, "in", "out")
    return net


### Input without a batch dimension ###


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_input_without_a_batch_dimension(dims):
    """``[time, 1, *size]`` for a layer ``(1, *size)`` is one sample. The old classes stop
    with an error about an index.

    Caught: the missing dimension not added; the counts started afresh at every step.
    """
    size, out = (6, 4, 4)[:dims], (3, 2, 2)[:dims]
    runs = []
    for batch_dimension in (True, False):
        net = Network()
        net.add_layer(Input(shape=(1, *size)), "in")
        net.add_layer(LIFNodes(shape=(1, *out), thresh=-60.0), "out")
        conn = NEW[dims](net.layers["in"], net.layers["out"], 2, 2, decay=0.1)
        net.add_connection(conn, "in", "out")
        x = _input(net, STEPS)
        runs.append([_run(net, x if batch_dimension else x.squeeze(1))])
    _assert_equal(*runs)


@pytest.mark.parametrize("geometry", ["1d all", "2d all", "3d all"])
def test_channels_are_not_samples(geometry):
    """``Network.run`` reads ``[time, 2, *size]`` for a layer ``(2, *size)`` as one sample,
    not as two. The connection itself, called without the batch dimension, refuses.

    Caught: the input read as a batch of two; no error from the connection.
    """
    x = _input(_network(geometry), 20)
    spikes = []
    for given in (x.squeeze(1), x):
        net = _network(geometry)
        net.add_monitor(Monitor(net.layers["out"], ["s"], time=20), "out")
        net.run({"in": given}, time=20)
        spikes.append((net.monitors["out"].get("s"), _counts(net)))
    assert net.batch_size == 1 and spikes[1][0].any()
    assert all(torch.equal(a, b) for a, b in zip(*spikes, strict=True))
    with pytest.raises(ValueError, match="no batch dimension"):
        _conn(net).compute(x[0, 0])


@pytest.mark.parametrize("wrong", ["channels", "size", "time by neurons"])
def test_input_of_another_size_is_refused(wrong):
    """Without weights nothing else would notice: one channel would be spread over all
    channels of the target.

    Caught: the check left out.
    """
    net = _network("1d")  # (3, 12) to (3, 10)
    size = {
        "channels": (3, 1, 1, 12),
        "size": (3, 1, 3, 11),
        "time by neurons": (3, 12),
    }
    with pytest.raises(ValueError, match="source layer"):
        net.run({"in": torch.ones(size[wrong], dtype=torch.bool)}, time=3)


### What cannot be built ###


@pytest.mark.parametrize(
    "source, target, args, message",
    [
        ((2, 8), (2, 5), dict(kernel_size=2, stride=2), r"gives \(2, 4\)"),
        ((2, 8), (3, 4), dict(kernel_size=2, stride=2), r"gives \(2, 4\)"),
        # One pooled value: the old classes spread it over a larger target.
        ((2, 8), (2, 4), dict(kernel_size=8), r"gives \(2, 1\)"),
        ((2, 8), (2, 11), dict(kernel_size=2, padding=2), "at most half"),
        ((2, 3), (2, 1), dict(kernel_size=5), "too small"),
        ((2, 8), (2, 4), dict(kernel_size=(2, 2), stride=2), "kernel_size takes"),
        ((2, 8), (2, 4), dict(kernel_size=0), "kernel_size takes"),
        ((2, 8), (2, 4), dict(kernel_size=2, stride=0), "stride takes"),
        ((2, 8), (2, 5), dict(kernel_size=2, padding=-1), "padding takes"),
        ((2, 8), (2, 8), dict(kernel_size=2, dilation=0), "dilation takes"),
        ((8,), (4,), dict(kernel_size=2, stride=2), "channels"),
        ((2, 8), (8,), dict(kernel_size=2, stride=2), "channels"),
        ((1, 2, 2, 2, 2), (1, 1, 1, 1, 1), dict(kernel_size=2), "channels"),
        # Places -1 and 1 of a layer with one neuron.
        ((2, 1), (2, 1), dict(kernel_size=2, padding=1, dilation=2), "only padding"),
        (
            (1, 4, 1),
            (1, 4, 1),
            dict(kernel_size=(1, 2), padding=(0, 1), dilation=2),
            "only",
        ),
    ],
)
def test_wrong_sizes_are_refused(source, target, args, message):
    """Caught: each check left out."""
    layers = Input(shape=source), LIFNodes(shape=target)
    with pytest.raises(ValueError, match=message):
        T.MulticompartmentConnection(*layers, "cpu", topology=MaxPool(**args))


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_functions_check_the_number_of_dimensions(dims):
    """Caught: the check left out."""
    shape = (1, *(4,) * (dims % 3 + 1))
    with pytest.raises(ValueError, match=f"MCC_MaxPool{dims}dConnection"):
        NEW[dims](Input(shape=shape), LIFNodes(shape=shape), 1)


@pytest.mark.parametrize(
    "argument",
    "w b wmin wmax norm nu reduction weight_decay update_rule Dales_rule".split(),
)
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_functions_refuse_arguments_about_weights(dims, argument):
    """The old classes take most of them and do nothing with them.

    Caught: ``**kwargs`` accepted.
    """
    layers = Input(shape=(1, *(4,) * dims)), LIFNodes(shape=(1, *(2,) * dims))
    with pytest.raises(TypeError, match=argument):
        NEW[dims](*layers, 2, 2, **{argument: None})


def _features():
    w = lambda: tf.Weight("w", torch.ones(3, 3))
    return {
        "Weight": w,
        "Weight that learns": lambda: tf.Weight(
            "w", learning_rule=M.PostPre, nu=(1, 1)
        ),
        "sparse Weight": lambda: tf.Weight("w", torch.ones(3, 3), sparse=True),
        "Bias": lambda: tf.Bias("b", torch.ones(3)),
        "Bias, one number": lambda: tf.Bias("b", torch.tensor(1.0)),
        "Mask": lambda: tf.Mask("m", torch.ones(3, 3).bool()),
        "Probability": lambda: tf.Probability("p", torch.ones(3, 3)),
        "Intensity": lambda: tf.Intensity("i", torch.ones(3, 3)),
        "MeanField": lambda: tf.MeanField(),
        "Normalization": lambda: tf.Normalization("n", w()),
        "Updating": lambda: tf.Updating("u", w()),
    }


@pytest.mark.parametrize("how", ["built", "appended", "inserted"])
@pytest.mark.parametrize("name", _features())
def test_features_are_refused(name, how):
    """There are no weights for a feature to act on.

    Caught: ``param_shape`` set to the size of the source layer.
    """
    layers = Input(shape=(3, 4)), LIFNodes(shape=(3, 3))
    feature = _features()[name]()
    with pytest.raises(ValueError, match="cannot be used on a MaxPool connection"):
        pipeline = [feature] if how == "built" else []
        conn = T.MulticompartmentConnection(
            *layers, "cpu", pipeline, topology=MaxPool(2)
        )
        conn.append_pipeline(feature) if how == "appended" else None
        conn.insert_pipeline(feature, 0)


### As a connection of a network ###


@pytest.mark.parametrize("how", ["state_dict", "whole", "deepcopy", "device"])
@pytest.mark.parametrize("batch", [1, 3])
def test_interrupted_run_goes_on(how, batch, tmp_path):
    """Saved, copied or moved in the middle of a run, the network continues bit for bit.

    Caught: ``firing_rates`` missing from ``state``; the counts moved in half precision.
    """
    if how == "device" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    nets = [_network("2d all", batch=batch, decay=0.1)]
    x = _input(nets[0], 2 * STEPS)
    _run(nets[0], x[:STEPS])
    if how == "state_dict":
        nets.append(_network("2d all", decay=0.1))
        nets[1].layers["in"].set_batch_size(batch)
        nets[1].layers["out"].set_batch_size(batch)
        nets[1].batch_size = batch
        nets[1].load_state_dict(copy.deepcopy(nets[0].state_dict()))
    elif how == "whole":
        nets[0].save(tmp_path / "net.pt")
        nets.append(load(tmp_path / "net.pt"))
    else:
        nets.append(copy.deepcopy(nets[0]))
    if how == "device":
        nets[1].to("cuda").to("cpu")
    _assert_equal(*([_run(net, x[STEPS:])] for net in nets))


def test_file_from_before_the_first_step_loads():
    """Caught: no counts, and none in the file, before the first step."""
    new = _network("2d")
    new.load_state_dict(_network("2d").state_dict())
    assert not _counts(new).any()


def test_file_of_an_old_network_that_never_ran_loads():
    """An old class that was built before its layer joined the network, and never ran,
    saves counts of shape ``(0,)``. They mean no counts: the present ones become 0.

    Caught: a size mismatch; the counts of an earlier run kept.
    """
    file = _network("2d", new=False).state_dict()
    (key,) = (k for k in file if k.endswith("firing_rates"))
    file[key] = torch.zeros(0)
    new = _network("2d")
    _run(new, _input(new, STEPS))
    assert _counts(new).any()
    new.load_state_dict(file)
    assert _counts(new).shape[1:] == new.layers["in"].shape and not _counts(new).any()


def test_counts_stay_in_single_precision():
    """In half precision a count would stop at 2048 spikes, also after a reset.

    Caught: the counts converted with the network; the counts made in the default type.
    """
    net = _network("2d").half()
    assert _counts(net).dtype == torch.float32
    net.reset_state_variables()
    assert _counts(net).dtype == torch.float32
    torch.set_default_dtype(torch.float64)
    try:
        assert _counts(_network("2d")).dtype == torch.float32
    finally:
        torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("old", [True, False])
def test_file_in_half_precision_loads(old):
    """The counts go on in single precision: 2048 + 1 is 2048 in half precision.

    Caught: the counts kept in the type of the file.
    """
    saved, net = _network("2d", new=not old), _network("2d")
    _run(saved, _input(saved, STEPS))
    file = {
        k: v.half() if v.is_floating_point() else v
        for k, v in saved.state_dict().items()
    }
    net.load_state_dict(file)
    assert _counts(net).any() and torch.equal(_counts(net), _counts(saved))
    _counts(net).fill_(2048)
    _conn(net).compute(torch.ones(1, *net.layers["in"].shape))
    # In half precision 2048 == 2049 is True, because 2049 is rounded too.
    assert (_counts(net).double() == 2049).all()


def test_counts_of_another_size_do_not_load():
    """Only the number of samples may differ: a connection has none of its own before it
    runs.

    Caught: no error, after which the next step starts from 0.
    """
    conn = _conn(_network("2d"))
    size = conn.source.shape
    with pytest.raises(RuntimeError, match="size mismatch for topology.firing_rates"):
        file = {"topology.firing_rates": torch.ones(1, 3, 6, 9)}
        conn.load_state_dict(file, strict=False)
    file = {"topology.firing_rates": torch.ones(5, *size)}
    conn.load_state_dict(file, strict=False)
    assert torch.equal(conn.topology.firing_rates, torch.ones(5, *size))


def test_reset_makes_new_counts():
    """Counts that the user kept stay as they were, and a run in inference mode can be
    followed by a reset outside of it, as in the old classes.

    Caught: the counts set to 0 in place.
    """
    net = _network("2d")
    with torch.inference_mode():
        _run(net, _input(net, STEPS))
    kept, conn = _counts(net), _conn(net)
    conn.reset_state_variables()
    assert kept.any() and not _counts(net).any()
    conn.compute(_input(net, 1)[0])
    assert _counts(net).any()


@pytest.mark.parametrize("batch", [1, 3])
def test_window_holds_the_last_outputs(batch):
    """A CSRM target gets the last outputs, newest last; every step is counted once. The
    old classes have no window.

    Caught: the window taken from past spikes, which are then counted again.
    """
    source, out, _ = GEOMETRY["2d all"]
    net = _network("2d all", batch=batch, decay=0.1, target=CSRMNodes(shape=out))
    single = _network("2d all", batch=batch, decay=0.1)
    x, size = _input(net, 6), net.layers["out"].res_window_size
    past = [torch.zeros(batch, *out)] * size
    for s in x:
        past.append(_conn(single).compute(s))
        window = _conn(net).compute_window(s)
        assert torch.equal(window, torch.stack(past[-size:], 1))
    assert past[-1].any() and torch.equal(_counts(net), _counts(single))
    net.run({"in": x}, time=6)


def test_nothing_learns_and_nothing_is_normalized():
    """``update``, with and without learning, and ``normalize`` change nothing. There is no
    ``w``, so a ``NetworkMonitor`` leaves the connection out and a mask is an error.

    Caught: an error in ``update``; the mask ignored.
    """
    net = _network("2d")
    monitor = NetworkMonitor(net)
    net.add_monitor(monitor, "all")
    _run(net, _input(net, 5))
    conn, before = _conn(net), _counts(net).clone()
    for learning in (True, False):
        conn.update(learning=learning, reward=1.0)
    conn.normalize()
    assert before.any() and torch.equal(_counts(net), before)
    assert not hasattr(conn, "w") and not monitor.get()[("in", "out")]
    with pytest.raises(ValueError, match="mask"):
        net.run(
            {"in": _input(net, 1)}, time=1, masks={("in", "out"): torch.ones(1) > 0}
        )


def test_traces_record_the_output():
    """Caught: ``traces`` not passed on."""
    net = _network("2d", batch=2, traces=True)
    out = _conn(net).compute(_input(net, 1)[0])
    assert out.any() and torch.equal(_conn(net).activity, out.flatten(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_counts_start_on_the_device_of_the_layer():
    """A connection made for layers that are on the GPU already, or with ``device``.

    Caught: the counts made on the CPU; ``device`` not used.
    """
    source, out, args = GEOMETRY["2d"]
    layers = Input(shape=source), LIFNodes(shape=out)
    assert _on(NEW[2](*layers, *args)) == "cpu"
    assert _on(NEW[2](*layers, *args, device="cuda")) == "cuda"
    layers = [layer.to("cuda") for layer in layers]
    assert _on(NEW[2](*layers, *args)) == "cuda"


def _on(conn):
    return conn.topology.firing_rates.device.type
