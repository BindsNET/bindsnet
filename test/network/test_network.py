import inspect
import os

import pytest
import torch

from bindsnet.conversion import nodes as conversion_nodes
from bindsnet.conversion.nodes import PassThroughNodes
from bindsnet.network import Network, load, nodes
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import Connection


class TestNetwork:
    """
    Tests basic network functionality.
    """

    def test_empty(self, tmp_path):
        for dt in [0.1, 1.0, 5.0]:
            network = Network(dt=dt)
            assert network.dt == dt

            network.run(inputs={}, time=1000)

            file_path = str(tmp_path / "net.pt")
            network.save(file_path)
            _network = load(file_path)
            assert _network.dt == dt
            assert _network.learning
            del _network

            _network = load(file_path, learning=True)
            assert _network.dt == dt
            assert _network.learning
            del _network

            _network = load(file_path, learning=False)
            assert _network.dt == dt
            assert not _network.learning
            del _network

    def test_add_objects(self, tmp_path):
        network = Network(dt=1.0, learning=False)

        inpt = Input(100)
        network.add_layer(inpt, name="X")
        lif = LIFNodes(50)
        network.add_layer(lif, name="Y")

        assert inpt == network.layers["X"]
        assert lif == network.layers["Y"]

        conn = Connection(inpt, lif)
        network.add_connection(conn, source="X", target="Y")

        assert conn == network.connections[("X", "Y")]

        monitor = Monitor(lif, state_vars=["s", "v"])
        network.add_monitor(monitor, "Y")

        assert monitor == network.monitors["Y"]

        file_path = str(tmp_path / "net.pt")
        network.save(file_path)
        _network = load(file_path, learning=True)
        assert _network.learning
        assert "X" in _network.layers
        assert "Y" in _network.layers
        assert ("X", "Y") in _network.connections
        assert "Y" in _network.monitors
        del _network

    def test_clone(self):
        """
        ``clone()`` round-trips a network in memory.

        Regression test: ``clone()`` called ``torch.load`` without
        ``weights_only=False``, so it broke outright when PyTorch 2.6 changed
        that default to ``True``. It had no test and no caller, so the breakage
        went unnoticed.
        """
        import torch

        network = Network(dt=1.0, learning=False)
        inpt = Input(10)
        network.add_layer(inpt, name="X")
        lif = LIFNodes(5)
        network.add_layer(lif, name="Y")
        w = torch.rand(10, 5)
        network.add_connection(
            Connection(inpt, lif, w=w.clone()), source="X", target="Y"
        )

        clone = network.clone()

        assert isinstance(clone, Network)
        assert clone is not network
        assert clone.dt == network.dt
        assert clone.learning == network.learning
        assert "X" in clone.layers and "Y" in clone.layers
        assert ("X", "Y") in clone.connections
        assert torch.equal(clone.connections[("X", "Y")].w, w)

    def test_clone_after_save(self, tmp_path):
        """
        ``clone()`` still works after ``save()`` has run in the same process.

        Regression test: ``save()`` called
        ``torch.serialization.add_safe_globals([self])`` with an instance
        instead of a class, which corrupted PyTorch's safe-globals registry and
        made every later load in the process fail with
        ``'Network' object has no attribute '__qualname__'``.
        """
        network = Network(dt=1.0)
        network.add_layer(Input(4), name="X")

        network.save(str(tmp_path / "net.pt"))

        clone = network.clone()
        assert isinstance(clone, Network)
        assert clone.dt == 1.0

    def test_load_weights_only_parameter(self, tmp_path):
        """
        ``load()`` exposes ``weights_only`` and still defaults to ``False``.

        The default has to stay ``False`` because ``save()`` writes the whole
        network object, which the safe loader cannot read. ``weights_only=True``
        is offered for files holding plain tensors only, so on a real network
        file it is expected to fail rather than silently return something wrong.
        """
        import inspect

        signature = inspect.signature(load)
        assert "weights_only" in signature.parameters
        assert signature.parameters["weights_only"].default is False

        file_path = str(tmp_path / "net.pt")
        network = Network(dt=1.0)
        network.add_layer(Input(4), name="X")
        network.save(file_path)

        # Default path loads a saved network.
        assert isinstance(load(file_path), Network)

        # Safe path refuses this file rather than mis-loading it.
        with pytest.raises(Exception):
            load(file_path, weights_only=True)


@pytest.mark.parametrize("what", ["reset", "clamp", "unclamp"])
@pytest.mark.parametrize("cls", [Input, PassThroughNodes])
def test_the_callers_input_is_left_alone(cls, what):
    """These layers use their input as their spikes, without a copy, and for ``Input`` it
    is the caller's tensor. A reset, a clamp and an unclamp must not write into it.

    Caught: ``reset_state_variables`` zeroing ``s`` in place (it erased the last step of
    the caller's input); ``clamp`` and ``unclamp`` writing into ``s``.
    """
    net = Network(dt=1.0)
    net.add_layer(cls(n=4), "in")
    net.add_monitor(Monitor(net.layers["in"], ["s"], time=6), "in")
    x = torch.rand(6, 1, 4, generator=torch.Generator().manual_seed(0)) < 0.5
    before = x.clone()
    mask = torch.tensor([True, False, False, False])
    net.run(
        inputs={"in": x}, time=6, **({} if what == "reset" else {what: {"in": mask}})
    )
    recorded = net.monitors["in"].get("s").clone()
    if what == "reset":
        net.layers["in"].reset_state_variables()
        assert not net.layers["in"].s.any()
    assert torch.equal(x, before)
    # The layer itself still follows the clamp (PassThroughNodes never applied one).
    if what != "reset" and cls is Input:
        assert (recorded[:, 0, 0] == (what == "clamp")).all()
        assert torch.equal(recorded[..., 1:], before[..., 1:])


LAYERS = [
    cls
    for module in (nodes, conversion_nodes)
    for _, cls in inspect.getmembers(module, inspect.isclass)
    if issubclass(cls, nodes.Nodes)
    and cls is not nodes.Nodes
    and cls.__module__ == module.__name__
]


@pytest.mark.parametrize("cls", LAYERS)
def test_no_layer_changes_its_input(cls):
    """Input that goes straight to a layer, with no connection in between, is the
    caller's own tensor. A run must not write into it.

    Caught: no copy in ``Network.run`` (LIFNodes, BoostedLIFNodes, IzhikevichNodes and
    McCullochPitts wrote into it).
    """
    net = Network(dt=1.0)
    net.add_layer(cls(n=4), "a")
    window = (net.layers["a"].res_window_size,) if cls is nodes.CSRMNodes else ()
    x = 40 * torch.rand(12, 1, *window, 4, generator=torch.Generator().manual_seed(0))
    before = x.clone()
    net.add_monitor(Monitor(net.layers["a"], ["s"], time=12), "a")
    net.run(inputs={"a": x}, time=12)
    assert net.monitors["a"].get("s").any()  # refractory and recurrent code has run
    assert torch.equal(x, before)
    if hasattr(net.layers["a"], "v"):
        net.run(inputs={"a": x}, time=12, injects_v={"a": torch.ones(4)})
        assert torch.equal(x, before)


@pytest.mark.parametrize("shared", ["two layers", "every step"])
@pytest.mark.parametrize(
    "cls", [nodes.LIFNodes, nodes.BoostedLIFNodes, nodes.IzhikevichNodes]
)
def test_one_input_tensor_used_twice_in_a_run(cls, shared):
    """One tensor given to two layers, or one frame expanded over all steps, gives the
    spikes that separate copies give.

    Caught: no copy in ``Network.run`` (the first use changed the input of the next).
    """
    g = torch.Generator().manual_seed(0)
    if shared == "two layers":
        x = 40 * torch.rand(30, 1, 6, generator=g)
        given, separate = {"a": x, "b": x}, {"a": x.clone(), "b": x.clone()}
    else:
        frame = 40 * torch.rand(1, 6, generator=g)
        given = {"a": frame.expand(30, 1, 6)}
        separate = {"a": given["a"].contiguous().clone()}
    spikes = []
    for inputs in (given, separate):
        torch.manual_seed(0)  # Izhikevich draws its parameters
        net = Network(dt=1.0)
        for name in inputs:
            net.add_layer(cls(n=6), name)
            if name == "b" and cls is not nodes.IzhikevichNodes:
                net.layers["b"].refrac.zero_()  # not refractory when "a" is
            net.add_monitor(Monitor(net.layers[name], ["s"], time=30), name)
        net.run(inputs=inputs, time=30)
        spikes.append(torch.stack([m.get("s") for m in net.monitors.values()]))
    assert spikes[0].any() and torch.equal(*spikes)


class _Stops(LIFNodes):
    """Stops a run at step ``at``, before or after its own step, as Ctrl-C would."""

    at, early = None, False

    def forward(self, x):
        if self.at is not None:
            self.at -= 1
        if self.at == 0 and self.early:
            raise KeyboardInterrupt
        super().forward(x)
        if self.at == 0:
            raise KeyboardInterrupt


def _stopped(early, **options):
    # A network whose second run was stopped at its second step.
    net = Network(dt=1.0)
    net.add_layer(Input(n=4), "in")
    net.add_layer(_Stops(n=3), "out")
    w = torch.ones(4, 3)
    net.add_connection(Connection(*net.layers.values(), w=w), "in", "out")
    spikes = torch.zeros(3, 1, 4, dtype=torch.bool)
    net.run({"in": spikes}, 3)
    net.layers["out"].at, net.layers["out"].early = 2, early
    with pytest.raises(KeyboardInterrupt):
        net.run({"in": spikes}, 3, **options)
    net.layers["out"].at = None
    return net, spikes


def test_the_input_may_be_filled_again_after_a_run_that_was_stopped():
    """The next run delivers the spikes that the stopped one had, not the new ones.

    Caught: only the end of a run lets go of the caller's tensor.
    """
    net, spikes = _stopped(early=False)
    spikes.fill_(True)
    before = net.layers["out"].v.clone()
    net.run({"in": torch.zeros(1, 1, 4, dtype=torch.bool)}, 1)
    assert (net.layers["out"].v <= before).all()


@pytest.mark.parametrize("option", ["clamp", "unclamp"])
def test_a_clamp_ends_with_a_run_that_was_stopped(option):
    """Caught: the layer that was stopped keeps it for the first step of the next run."""
    mask = {"out": torch.tensor([True, False, False])}
    net, spikes = _stopped(early=True, **{option: mask})
    net.reset_state_variables()
    drive = torch.full((1, 1, 3), 1000.0 if option == "unclamp" else 0.0)
    net.run({"in": spikes, "out": drive}, 1)
    assert (net.layers["out"].s == (option == "unclamp")).all()


class _Odd(Input):
    """Cannot be tidied up: it holds no spikes when it stops the run."""

    def forward(self, x):
        self.s = None
        raise ZeroDivisionError("of my own")


def test_the_error_that_stopped_a_run_is_the_one_that_is_seen():
    """What cannot be tidied up is told with it, and the rest is tidied up all the same.

    Caught: the error of the tidying in its place; no word of it; the first failure ends
    the tidying.
    """
    net, spikes = Network(dt=1.0), torch.zeros(2, 1, 4)
    for name, layer in (("odd", _Odd(n=4)), ("in", Input(n=4)), ("out", LIFNodes(n=3))):
        net.add_layer(layer, name)
    net.layers["in"].s = spikes[0]
    net.layers["out"]._clamp = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ZeroDivisionError, match="of my own") as stop:
        net.run({"odd": spikes}, 2)
    assert ["_Odd" in note for note in stop.value.__notes__] == [True]
    assert net.layers["in"].s is not spikes[0] and net.layers["out"]._clamp is None
    spikes.fill_(1)
    assert not net.layers["in"].s.any()
