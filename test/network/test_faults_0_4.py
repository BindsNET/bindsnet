"""Faults that BindsNET had for years and 0.4.0 repairs, in old and new networks."""

import io
import warnings

import pytest
import torch

from bindsnet.encoding import BernoulliStream, RankOrderStream, bernoulli, encodings
from bindsnet.learning.MCC_learning import NoOp, PostPre
from bindsnet.models import DiehlAndCook2015
from bindsnet.network import Network, load
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import (
    Connection,
    MCC_Connection,
    MulticompartmentConnection,
)
from bindsnet.utils import time_steps

MAKE = pytest.mark.parametrize("make", [Connection, MCC_Connection])


def _pair(make, n_in=1, n_out=1, dt=1.0):
    net = Network(dt=dt)
    net.add_layer(Input(n_in, traces=True), "X")
    net.add_layer(LIFNodes(n_out, traces=True), "Y")
    w = torch.ones(n_in, n_out)
    net.add_connection(make(net.layers["X"], net.layers["Y"], w=w), "X", "Y")
    return net


# --- The number of steps --------------------------------------------------------------


@pytest.mark.parametrize(
    "dt, per_ms", [(0.1, 10), (0.2, 5), (0.25, 4), (0.5, 2), (1.0, 1)]
)
def test_every_step_of_a_run_is_counted(dt, per_ms):
    """Caught: ``int(time / dt)``, which is one short for 348 of the 1,000 lengths at 0.1."""
    for n in range(1001):
        assert time_steps(n / per_ms, dt) == n
        assert time_steps((n + 0.99) / per_ms, dt) == n  # only whole steps


def test_types_and_sizes_of_a_time():
    """Caught: a margin that grows with the time, which adds a step to a long one."""
    assert time_steps(torch.tensor(0.3), 0.1) == 3
    assert time_steps(torch.tensor(250), 1.0) == 250
    assert time_steps(1e8 + 0.9, 1.0) == 10**8
    with pytest.raises((OverflowError, ValueError)):
        time_steps(float("inf"), 1.0)


@MAKE
def test_a_run_and_its_input_have_the_same_steps(make):
    """Caught: the run counts its steps in the new way, and the encoders in the old."""
    time, dt, x = 0.3, 0.1, torch.rand(2, 4)
    spikes = {
        "bernoulli": bernoulli(x[0], time, dt, spike_dtype=torch.bool),
        "poisson": encodings.poisson(100 * x[0], time, dt, spike_dtype=torch.bool),
        "repeat": encodings.repeat(x[0], time, dt),
        "single": encodings.single(x[0], time, dt, spike_dtype=torch.bool),
        "rank_order": encodings.rank_order(x[0], time, dt, spike_dtype=torch.bool),
    }
    for name, s in spikes.items():
        assert len(s) == 3, name
        net, seen = _pair(make, 4, dt=dt), []
        layer = net.layers["Y"]
        forward = layer.forward
        layer.forward = lambda x: (seen.append(1), forward(x))
        net.run({"X": s.unsqueeze(1)}, time)
        assert len(seen) == 3, name
    assert RankOrderStream(x, time, dt).steps == 3


# --- The input layer and the caller's data --------------------------------------------


@MAKE
def test_a_buffer_can_be_filled_again(make):
    """The last spikes of a run are delivered in the first step of the next.

    Caught: no copy at the end of ``run``.
    """
    voltages = []
    for reuse in (False, True):
        net, data = _pair(make), torch.ones(1, 1, 1)
        net.run({"X": data}, 1)
        data = data.zero_() if reuse else torch.zeros(1, 1, 1)
        net.run({"X": data}, 1)
        voltages.append(net.layers["Y"].v.item())
    assert voltages[0] == voltages[1] > net.layers["Y"].rest


@MAKE
def test_input_that_is_not_0_or_1_is_saved(make):
    """Caught: loading into the bool tensor of a new layer."""
    a, b = _pair(make), _pair(make)
    a.run({"X": torch.full((1, 1, 1), 0.25)}, 1)
    b.load_state_dict(a.state_dict())
    for net in (a, b):
        net.run({"X": torch.zeros(1, 1, 1)}, 1)
    assert a.layers["Y"].v == b.layers["Y"].v
    assert a.layers["Y"].v > a.layers["Y"].rest


def test_loading_after_a_step_by_hand_leaves_its_input_alone():
    """Caught: loading writes into the tensor that ``forward`` was given."""
    layer, x = Input(4), torch.ones(1, 4)
    layer.forward(x)
    layer.load_state_dict({**layer.state_dict(), "s": torch.zeros(1, 4)})
    assert x.all() and not layer.s.any()


@pytest.mark.parametrize("stream", [False, True])
def test_a_file_holds_one_step_of_the_input(stream):
    """Caught: no copy at the end of ``run``: the file holds the 5,000 steps."""

    def size(steps):
        net, x = _pair(MCC_Connection, 24), torch.rand(1, 24)
        data = BernoulliStream(x) if stream else torch.zeros(steps, 1, 24).bool()
        net.run({"X": data}, 10)
        file = io.BytesIO()
        torch.save(net.state_dict(), file)
        return len(file.getvalue())

    assert size(5000) == size(10)


# --- Learning switched off ------------------------------------------------------------


def test_load_switches_off_learning_in_the_layers(tmp_path):
    """Caught: ``load`` sets the ``learning`` of the network only."""
    file, x = str(tmp_path / "net.pt"), torch.ones(60, 1, 24)
    torch.manual_seed(0)
    net = DiehlAndCook2015(24, n_neurons=10, norm=12.0, theta_plus=1.0)
    net.save(file)
    moved = {}
    for learning in (True, False, None):
        loaded = load(file, learning=learning)
        theta = loaded.layers["Ae"].theta.clone()
        loaded.run({"X": x}, 60)
        moved[learning] = not torch.equal(loaded.layers["Ae"].theta, theta)
    assert moved == {True: True, False: False, None: True}
    net.train(False)
    net.save(file)
    assert not load(file).layers["Ae"].learning
    assert load(file, learning=True).layers["Ae"].learning


def _updating():
    net = Network()
    net.add_layer(Input(6, traces=True), "X")
    net.add_layer(LIFNodes(4, traces=True), "Y")
    weight = tf.Weight(
        "w",
        torch.full((6, 4), 0.5),
        range=[0.0, 1.0],
        learning_rule=PostPre,
        nu=(0.01, 0.01),
    )
    pipeline = [weight, tf.Updating("u", weight)]
    connection = MulticompartmentConnection(*net.layers.values(), "cpu", pipeline)
    net.add_connection(connection, "X", "Y")
    return net, connection


def test_updating_stops_with_the_learning_of_the_network():
    """Caught: ``Updating`` does not ask; and the answer of the first run is kept."""
    net, connection = _updating()
    x = {"X": torch.ones(20, 1, 6)}
    for learning in (True, False, True):
        net.train(learning)
        before = connection.w.clone()
        net.run(x, 20)
        assert torch.equal(connection.w, before) is not learning
    net.learning = False  # set by itself, as ``load`` did
    before = connection.w.clone()
    net.run(x, 20)
    assert torch.equal(connection.w, before)


# --- Options that are read once -------------------------------------------------------


def test_an_option_set_too_late_gives_a_warning():
    """Caught: any of the five without its warning, or a wrong line in it."""
    net, connection = _updating()
    weight = connection.pipeline[0]
    late = [(weight, n) for n in ("nu", "reduction", "decay")]
    late += [(connection, n) for n in ("nu", "reduction", "weight_decay")]
    for owner, name in late:
        assert not hasattr(owner, name)
        with pytest.warns(UserWarning, match=f"{name} was read") as caught:
            setattr(owner, name, 0.1)
        assert [w.filename for w in caught] == [__file__]
        assert getattr(owner, name) == 0.1


def test_the_remedy_of_the_warning_works():
    net, connection = _updating()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        connection.update_rule.nu = (0.0, 0.0)
        before = connection.w.clone()
        net.run({"X": torch.ones(20, 1, 6)}, 20)
        assert torch.equal(connection.w, before)


def test_options_before_the_connection_is_built_give_no_warning():
    """Nor does a subclass that uses such a name itself. Caught: a warning always."""

    class Own(MulticompartmentConnection):
        def __init__(self, *args):
            super().__init__(*args)
            self.nu = "its own"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        weight = tf.Weight("w", torch.rand(6, 4), learning_rule=NoOp)
        weight.nu, weight.decay = (0.1, 0.1), 0.5
        connection = Own(Input(6), LIFNodes(4), "cpu", [weight])
    assert connection.nu == "its own"
    assert connection.update_rule.decay == 0.5
