"""Layers know their names (#407, #408): ``add_layer``, ``add_connection`` and
``add_monitor`` with names left out, and the warnings for names that are wrong.

Every test says in its docstring which wrong change it was seen to catch.
"""

import copy
import io
import lzma
import warnings
from pathlib import Path

import pytest
import torch

from bindsnet.learning import MCC_learning
from bindsnet.learning import learning as old_learning
from bindsnet.network import Network, load
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import Connection, MCC_Connection

TIME = 60
RULES = {Connection: old_learning.PostPre, MCC_Connection: MCC_learning.PostPre}


def parts(kind=Connection):
    """Two layers, a learning connection between them and one from the second to itself."""
    g = torch.Generator().manual_seed(1)
    x, y = Input(20, traces=True), LIFNodes(8, traces=True)
    w = 2 + 2 * torch.rand(20, 8, generator=g)
    forward = kind(x, y, w=w, wmin=0, wmax=5, update_rule=RULES[kind], nu=(1e-2, 2e-2))
    back = kind(y, y, w=-torch.rand(8, 8, generator=g))
    return x, y, forward, back


def spikes(time=TIME):
    return torch.rand(time, 1, 20, generator=torch.Generator().manual_seed(2)) < 0.3


def run(net, x="X", y="Y"):
    """Spikes and voltages of ``y``, and all weights, after a run with learning."""
    monitor = Monitor(net.layers[y], ("s", "v"), time=TIME)
    net.add_monitor(monitor, "recorder")
    net.run({x: spikes()}, TIME)
    out = {"s": monitor.get("s").clone(), "v": monitor.get("v").clone()}
    out.update({k: v.clone() for k, v in net.state_dict().items()})
    return out


def named(kind=Connection):
    """The network of ``parts`` built with every name written out."""
    x, y, forward, back = parts(kind)
    net = Network()
    net.add_layer(x, "X")
    net.add_layer(y, "Y")
    net.add_connection(forward, "X", "Y")
    net.add_connection(back, "Y", "Y")
    return net


@pytest.fixture
def no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.filterwarnings("ignore", r"bindsnet\.\S+ is deprecated")  # old classes
        yield


# Names left out
@pytest.mark.parametrize("kind", RULES, ids=lambda k: k.__name__)
@pytest.mark.parametrize("style", ["left out", "layers", "mixed"])
def test_short_style_builds_the_same_network(kind, style, no_warnings):
    """The short styles give the names, the ``state_dict`` keys, the spikes, the voltages
    and the weights of the long one.

    Caught: source and target swapped where the names are looked up.
    """
    x, y, forward, back = parts(kind)
    net = Network()
    net.add_layer(x, "X")
    net.add_layer(y, "Y")
    if style == "left out":
        net.add_connection(forward)
        net.add_connection(back)
    elif style == "layers":
        net.add_connection(forward, x, y)
        net.add_connection(back, source=y, target=y)
    else:
        net.add_connection(forward, "X", y)
        net.add_connection(back, target="Y")

    long = named(kind)
    assert list(net.connections) == list(long.connections) == [("X", "Y"), ("Y", "Y")]
    assert [n for n, _ in net.named_modules()] == [n for n, _ in long.named_modules()]
    a, b = run(net), run(long)
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key
    assert a["s"].any(), "no spikes: the comparison would show nothing"
    start = parts(kind)[2].w
    assert not torch.equal(net.connections["X", "Y"].w, start), "nothing was learned"


def test_add_methods_return_what_they_add():
    """Caught: ``return layer`` removed from ``add_layer``."""
    x, y, forward, _ = parts()
    net = Network()
    monitor = Monitor(y, ("s",))
    assert net.add_layer(x) is x
    assert net.add_layer(y, name="Y") is y
    assert net.add_connection(forward) is forward
    assert net.add_monitor(monitor) is monitor
    assert net.add_monitor(monitor, name="again") is monitor


def test_layer_name():
    """``layer.name`` is the key in ``network.layers``, and ``None`` before that.

    Caught: ``layer.name`` set only when the name was left out.
    """
    net, layer = Network(), LIFNodes(3)
    assert layer.name is None
    net.add_layer(layer, "population")
    assert layer.name == "population"
    assert LIFNodes(3).name is None
    assert "name" not in "".join(net.state_dict())


class OwnName(LIFNodes):
    """A layer of a user whose name cannot be set."""

    @property
    def name(self):
        return "mine"


class NoName(LIFNodes):
    @property
    def name(self):
        return None


@pytest.mark.parametrize("cls", [OwnName, NoName])
def test_layer_whose_name_cannot_be_set(cls, tmp_path, no_warnings):
    """It keeps its own, and the network finds it by the name that it was added with.

    Caught: ``layer.name`` set in ``add_layer`` or in ``__setstate__`` all the same.
    """
    net = Network()
    source, layer = net.add_layer(Input(20), "X"), net.add_layer(cls(8, thresh=-64.0))
    net.add_connection(MCC_Connection(source, layer, w=torch.ones(20, 8)))
    assert list(net.connections) == [("X", f"{cls.__name__}_1")]
    nets = [net, net.clone(), copy.deepcopy(net), in_file(net, tmp_path)]
    for other in nets:
        other.run({"X": spikes()}, TIME)
        there = other.layers[f"{cls.__name__}_1"]
        assert there.name == cls(8).name
        assert torch.equal(there.v, layer.v)


def test_automatic_names(no_warnings):
    """``<class name>_<k>`` and ``monitor_<k>``, counted from 1, past names in use.

    Caught: the number of layers as ``k``, which gives a name that is in use.
    """
    net = Network()
    net.add_layer(LIFNodes(3), "LIFNodes_2")  # the user got there first
    for layer in (LIFNodes(3), Input(3), LIFNodes(3), Input(3)):
        net.add_layer(layer)
        assert net.layers[layer.name] is layer
    assert list(net.layers) == [
        "LIFNodes_2",
        "LIFNodes_1",
        "Input_1",
        "LIFNodes_3",
        "Input_2",
    ]
    for _ in range(2):
        net.add_monitor(Monitor(net.layers["Input_1"], ("s",)))
    assert list(net.monitors) == ["monitor_1", "monitor_2"]


def test_adding_again_without_a_name_keeps_the_name():
    """A second name would step the layer, or record the monitor, twice per time step.

    Caught: the search for the layer itself left out of the automatic name.
    """
    net = Network()
    layer = net.add_layer(Input(20), "X")
    net.add_layer(layer)
    monitor = net.add_monitor(Monitor(layer, ("s",)))
    net.add_monitor(monitor)
    assert list(net.layers) == ["X"] and layer.name == "X"
    assert list(net.monitors) == ["monitor_1"]
    net.run({"X": spikes()}, TIME)
    assert len(monitor.get("s")) == TIME


def test_names_are_those_of_this_network(no_warnings):
    """A layer that is in two networks is looked up in the one it is connected in.

    Caught: ``connection.source.name`` in place of the search in ``self.layers``.
    """
    x, y, forward, _ = parts()
    first, second = Network(), Network()
    for net, names in ((first, ("a", "b")), (second, ("c", "d"))):
        net.add_layer(x, names[0])
        net.add_layer(y, names[1])
    first.add_connection(forward)
    assert list(first.connections) == [("a", "b")]


@pytest.mark.parametrize("missing", ["source", "target"])
def test_layer_that_was_never_added(missing):
    """An error, whether the layer is left out or given, and the network stays as it was.

    Caught: the check done for the source only.
    """
    x, y, forward, _ = parts()
    net = Network()
    net.add_layer(y if missing == "source" else x)
    before = [n for n, _ in net.named_modules()]
    for args in ((), (x, y)):
        with pytest.raises(ValueError, match=f"{missing}.*add_layer"):
            net.add_connection(forward, *args)
    assert net.connections == {}
    assert [n for n, _ in net.named_modules()] == before


def test_layer_that_the_connection_does_not_have():
    """A layer given as ``target`` that is not the target of the connection is an error.

    Caught: the comparison with ``connection.target`` removed.
    """
    x, y, forward, _ = parts()
    net = Network()
    other = [net.add_layer(layer) for layer in (x, y, LIFNodes(8))][-1]
    with pytest.raises(ValueError, match="target"):
        net.add_connection(forward, x, other)
    with pytest.raises(ValueError, match="source"):
        net.add_connection(forward, 3, y)
    assert net.connections == {}


def test_layer_with_two_names():
    """Which of the two is meant cannot be known, so it has to be said.

    Caught: the first name taken without a word.
    """
    x, y, forward, _ = parts()
    net = Network()
    for name in ("X", "X again"):
        net.add_layer(x, name)
    net.add_layer(y, "Y")
    with pytest.raises(ValueError, match="'X', 'X again'"):
        net.add_connection(forward)
    net.add_connection(forward, source="X again")
    assert list(net.connections) == [("X again", "Y")]


# Names that are wrong
@pytest.mark.parametrize(
    "source, target, message",
    [
        ("X", "Z", "target='Z'.*built with the layer 'Y'"),
        ("Z", "Y", "source='Z'.*built with the layer 'X'"),
        ("X", "typo", "target='typo'.*no layer of that name"),
        ("typo", "Y", "source='typo'.*no layer of that name"),
    ],
)
def test_wrong_name_warns(source, target, message):
    """One warning, on the line of the caller, that says what is wrong and when it becomes
    an error. The connection is stored under the names given, as before.

    Caught: the check done only when a layer of that name exists.
    """
    x, y, forward, _ = parts()
    net = Network()
    net.add_layer(x, "X")
    net.add_layer(y, "Y")
    net.add_layer(LIFNodes(8), "Z")
    with pytest.warns(FutureWarning, match=message) as record:
        net.add_connection(forward, source, target)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "0.5.0" in str(record[0].message)
    assert net.connections == {(source, target): forward}


def test_wrong_name_still_acts_as_before():
    """Until 0.5.0 the name decides where the spikes go: ``Z`` fires and ``Y`` does not.

    Caught: the name replaced by the right one after the warning.
    """
    x, y, forward, _ = parts()
    net = Network()
    net.add_layer(x, "X")
    net.add_layer(y, "Y")
    net.add_layer(LIFNodes(8), "Z")
    with pytest.warns(FutureWarning):
        net.add_connection(forward, "X", "Z")
    counts = {n: net.add_monitor(Monitor(net.layers[n], ("s",))) for n in "YZ"}
    net.run({"X": spikes()}, TIME)
    assert counts["Z"].get("s").any() and not counts["Y"].get("s").any()


def test_right_names_do_not_warn(no_warnings):
    """Caught: ``!=`` turned round in the check of the names."""
    net = named()
    # The same connection for the same pair changes nothing, so it is no reason to warn.
    net.add_connection(net.connections["X", "Y"], "X", "Y")


@pytest.mark.parametrize("names", [("X", "Y"), ()], ids=["named", "left out"])
def test_second_connection_for_a_pair_warns(names):
    """It replaces the first, as before, but no longer without a word.

    Caught: the warning given only when the names are written out.
    """
    x, y, forward, _ = parts()
    second = Connection(x, y)
    net = Network()
    net.add_layer(x, "X")
    net.add_layer(y, "Y")
    net.add_connection(forward, "X", "Y")
    with pytest.warns(FutureWarning, match=r"\('X', 'Y'\).*replace") as record:
        net.add_connection(second, *names)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert "0.5.0" in str(record[0].message)
    assert net.connections == {("X", "Y"): second}
    assert net.X_to_Y is second


def test_replacing_on_purpose_does_not_warn(no_warnings):
    """The way the warning names: delete the first one, then add the second.

    Caught: the pair looked up in the modules, where the first one stays.
    """
    net = named()
    del net.connections["X", "Y"]
    second = Connection(net.layers["X"], net.layers["Y"])
    net.add_connection(second)
    assert net.connections["X", "Y"] is second and net.X_to_Y is second


def test_new_layer_under_a_name_in_use_warns():
    """One warning, on the line of the caller, that names the connections which stay with
    the first layer: they go on sending its last spikes. The new layer still replaces it.

    Caught: the check made after the new layer is stored, which never warns.
    """
    net = named()
    first, new = net.layers["X"], Input(20)
    with pytest.warns(UserWarning, match=r"a layer 'X'.*\[\('X', 'Y'\)\]") as record:
        net.add_layer(new, "X")
    assert len(record) == 1
    assert record[0].filename == __file__
    assert net.layers["X"] is new and net.X is new and new.name == "X"
    assert net.connections["X", "Y"].source is first

    # A layer without connections: the warning has none to name.
    net = Network()
    net.add_layer(Input(20), "X")
    with pytest.warns(UserWarning, match="a layer 'X'") as record:
        net.add_layer(Input(20), "X")
    assert "onnection" not in str(record[0].message)


def test_same_layer_again_does_not_warn():
    """Nothing is replaced. Nor does the way the warning names: delete the first one.

    Caught: ``if name in self.layers`` in place of the comparison of the layers.
    """
    net = named()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        net.add_layer(net.layers["X"], "X")
        del net.layers["X"]
        net.add_layer(Input(20), "X")


# Copies and files
def in_file(net, path):
    net.save(str(path / "net.pt"))
    return load(str(path / "net.pt"))


COPIES = {
    "clone": lambda net, path: net.clone(),
    "deepcopy": lambda net, path: copy.deepcopy(net),
    "save and load": in_file,
}


@pytest.mark.parametrize("how", COPIES)
def test_copies_keep_the_names(how, tmp_path, no_warnings):
    """Also a copy can be added to with the names left out.

    Caught: ``layer.name`` cleared in ``Network.__setstate__``.
    """
    net = Network()
    net.add_layer(Input(20))
    net.add_layer(LIFNodes(8), "Y")
    other = COPIES[how](net, tmp_path)
    assert {k: layer.name for k, layer in other.layers.items()} == {
        "Input_1": "Input_1",
        "Y": "Y",
    }
    other.add_connection(Connection(*other.layers.values()))
    assert list(other.connections) == [("Input_1", "Y")]


@pytest.mark.parametrize("how", ["torch.load", *COPIES])
def test_network_saved_by_0_3_5_gets_its_names(how, tmp_path):
    """Networks saved whole by release 0.3.5, whose layers had no ``name``
    (``pickled_0_3_5.py`` made the file). ``test_shape_dense.py`` runs them.

    Caught: the names restored in ``load`` only.
    """
    with lzma.open(Path(__file__).with_name("pickled_0_3_5.pt.xz")) as f:
        file = torch.load(io.BytesIO(f.read()), weights_only=True)
    data = file["networks"]["PostPre"]["pickle"].numpy().tobytes()
    (tmp_path / "old.pt").write_bytes(data)
    if how == "save and load":
        net = load(str(tmp_path / "old.pt"))
    else:
        net = torch.load(io.BytesIO(data), weights_only=False)
        if how != "torch.load":
            net = COPIES[how](net, tmp_path)
    assert {k: layer.name for k, layer in net.layers.items()} == {"a": "a", "b": "b"}
    b = net.layers["b"]
    net.add_connection(Connection(b, b))
    assert list(net.connections) == [("a", "b"), ("b", "b")]
