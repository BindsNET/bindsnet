"""What a later release removes is announced: once, at the user's line, naming what to
use now. And nothing else changes, nor does the package itself use what is deprecated.

Every test says in its docstring which wrong change it was seen to catch.
"""

import ast
import importlib
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

from bindsnet import _deprecation
from bindsnet.learning import LearningRule, MCC_learning, NoOp, PostPre
from bindsnet.network import Network, load, topology
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes

ROOT = Path(__file__).resolve().parents[1]
CONNECTIONS = [n for n in _deprecation.REPLACED if ".topology." in n]
RULES = [n for n in _deprecation.REPLACED if ".learning." in n]


def find(name):
    module, _, attribute = name.rpartition(".")
    return getattr(importlib.import_module(module), attribute)


@pytest.fixture(autouse=True)
def nothing_announced_yet(monkeypatch):
    monkeypatch.setattr(_deprecation, "_warned", set())


def layers():
    """As ``Rmax`` wants them too."""
    source = Input(6, traces=True, traces_additive=True, tc_trace=10.0)
    return source, SRM0Nodes(4, traces=True, tc_decay=10.0)


def build(name, **kw):
    """A small connection of the old class ``name``, or of a subclass of it."""
    cls = find(name) if isinstance(name, str) else name
    base = next(c.__name__ for c in cls.__mro__ if c.__module__ == topology.__name__)
    dims = next((d for d in (1, 2, 3) if f"{d}d" in base.lower()), None)
    if dims is None and base != "LocalConnection":
        return cls(*layers(), **kw)
    dims = dims or 2
    kw = {"kernel_size": 2, "stride": 1, **kw}
    filters = 1 if "MaxPoo" in base else 3
    if "Local" in base:
        kw["n_filters"] = filters
    source = Input(shape=(1,) + (4,) * dims, traces=True)
    target = LIFNodes(shape=(filters,) + (3,) * dims, traces=True)
    return cls(source, target, **kw)


def announced(record):
    return [str(w.message) for w in record if issubclass(w.category, FutureWarning)]


# The old classes and rules


@pytest.mark.parametrize("name", CONNECTIONS, ids=lambda n: n.rpartition(".")[2])
def test_each_connection_class_warns_once_at_the_users_line(name):
    """Caught: ``warn_if_old`` left out of ``AbstractConnection``; a warning for every
    connection; ``stacklevel`` one too small, which names a line of the package."""
    with pytest.warns(FutureWarning) as record:
        build(name)
        build(name)
    (message,) = announced(record)
    new, _ = _deprecation.REPLACED[name]
    assert message.startswith(f"{name} is deprecated since BindsNET 0.4.0")
    assert f"removed in 0.5.0. Use {new}," in message
    assert [w.filename for w in record if "deprecated" in str(w.message)] == [__file__]


@pytest.mark.parametrize("name", RULES, ids=lambda n: n.rpartition(".")[2])
def test_each_rule_warns_once_at_the_users_line(name):
    """Beside the warning of the connection. No rule given is no reason to warn of one.

    Caught: ``warn_if_old`` left out of ``LearningRule``; ``NoOp`` no longer excepted.
    """
    connection = CONNECTIONS[0]
    with pytest.warns(FutureWarning) as record:
        build(connection)
    assert len(announced(record)) == 1
    with pytest.warns(FutureWarning) as record:
        for _ in range(2):
            build(connection, update_rule=find(name), nu=(1e-3, 1e-3), wmin=0, wmax=1)
    (message,) = announced(record)
    assert message.startswith(f"{name} is deprecated since BindsNET 0.4.0")
    assert f"removed in 0.5.0. Use {_deprecation.REPLACED[name][0]}," in message
    assert [w.filename for w in record if "deprecated" in str(w.message)] == [__file__]


def test_a_subclass_is_told_about_its_parent():
    """The nearest one: ``SparseConnection`` is itself a ``Connection``.

    Caught: the parents searched from the farthest.
    """

    class Own(topology.SparseConnection):
        pass

    class OwnRule(PostPre):
        pass

    with pytest.warns(FutureWarning) as record:
        build(Own, w=torch.rand(6, 4).to_sparse())
        build(CONNECTIONS[0], update_rule=OwnRule, nu=(1e-3, 1e-3))
    sparse, _, rule = announced(record)
    assert "topology.SparseConnection, the parent of Own, is deprecated" in sparse
    assert "learning.PostPre, the parent of OwnRule, is deprecated" in rule


def test_a_class_of_your_own_on_a_base_class_warns():
    """Each class once: each has to be written anew. The message says on what.

    Caught: no ``BASES`` in the search; one warning for all classes on the same base.
    """

    class Own(topology.AbstractConnection):
        compute = update = reset_state_variables = lambda self, *args, **kw: None

    class Another(Own):
        pass

    class OwnRule(LearningRule):
        pass

    with pytest.warns(FutureWarning) as record:
        for cls in (Own, Another, Own):
            connection = cls(Input(6), LIFNodes(4))
        OwnRule(connection)
    own, another, rule = announced(record)
    for name, message in (("Own", own), ("Another", another)):
        assert f"AbstractConnection, the parent of {name}, is deprecated" in message
        assert f"0.5.0. Make {name} a subclass of a shape in bindsnet.net" in message
    assert "bindsnet.learning.LearningRule, the parent of OwnRule," in rule
    assert "a subclass of bindsnet.learning.MCC_learning.MCC_LearningRule." in rule
    files = [w.filename for w in record if issubclass(w.category, FutureWarning)]
    assert files == [__file__] * 3


def test_with_warnings_as_errors_every_use_raises():
    """Caught: a class noted as announced before the warning is given."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for _ in range(2):
            with pytest.raises(FutureWarning, match="topology.Connection"):
                build(CONNECTIONS[0])


def test_the_new_connections_and_rules_are_silent():
    """Caught: ``warn_if_old`` called in ``MCC_LearningRule`` with the names of the two
    modules taken for the same."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for rule in RULES:
            find("bindsnet.network.topology.MCC_Connection")(
                *layers(),
                update_rule=getattr(MCC_learning, rule.rpartition(".")[2]),
                nu=(1e-3, 1e-3),
                wmin=0,
                wmax=1,
            )


def test_the_old_no_op_in_a_new_connection_warns():
    """Its name goes too. Old connections make one unasked, and say nothing of it.

    Caught: ``NoOp`` replaced without a word.
    """
    with pytest.warns(FutureWarning, match=r"MCC_learning\.NoOp, is used"):
        rule = topology.MCC_Connection(*layers(), update_rule=NoOp).update_rule
    assert type(rule) is MCC_learning.NoOp


def test_python_shows_the_warning_without_any_setting(tmp_path):
    """In a script of the user, with the filters that Python starts with.

    Caught: a ``DeprecationWarning``, which Python hides in imported modules.
    """
    helper = tmp_path / "helper.py"
    helper.write_text(
        "from bindsnet.network.nodes import Input, LIFNodes\n"
        "from bindsnet.network.topology import Connection\n"
        "def build():\n"
        "    return Connection(Input(2), LIFNodes(2))\n"
    )
    code = f"import sys; sys.path[:0] = {[str(tmp_path), str(ROOT)]!r}\n"
    code += "import helper; helper.build()"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert f"{helper}:4: FutureWarning: bindsnet.network.topology.Connection" in (
        done.stderr
    )


# Networks saved whole


@pytest.mark.parametrize("kind", ["Connection", "MCC_Connection"])
def test_loading_a_whole_network_with_an_old_connection_warns(kind, tmp_path):
    """The constructors do not run on loading, and in 0.5.0 the file will not open.

    Caught: no call in ``load``; a warning for every file.
    """
    network = Network()
    source, target = Input(6), LIFNodes(4)
    network.add_layer(source, "X")
    network.add_layer(target, "Y")
    network.add_connection(getattr(topology, kind)(source, target), "X", "Y")
    network.save(str(tmp_path / "net.pt"))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        loaded = load(str(tmp_path / "net.pt"))
    assert torch.equal(loaded.X_to_Y.w, network.X_to_Y.w)
    if kind == "MCC_Connection":
        assert not announced(record)
        return
    (message,) = announced(record)
    assert "net.pt holds a network with bindsnet.network.topology.Connection" in message
    assert "0.5.0" in message and record[-1].filename == __file__


# The package itself


def test_the_package_uses_no_old_connection_class_or_rule():
    """Except where they are defined, exported, or only recognised: a user who does not
    use an old class sees no warning about one.

    Caught: ``Connection(...)`` built in ``bindsnet/models/models.py``.
    """
    old = {n.rpartition(".")[2] for n in CONNECTIONS}
    found = []
    for path in sorted((ROOT / "bindsnet").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                if ast.unparse(node.func).rpartition(".")[2] in old:
                    found.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not found, f"built from older classes: {found}"
