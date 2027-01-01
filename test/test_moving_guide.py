"""The page ``docs/source/guide/guide_moving.rst`` against the code.

Every pair of names on the page and in ``bindsnet._deprecation.REPLACED`` is built from
the same arguments and run on the same seeded input, with every rule that the old class
can learn with. The other tests take one statement of the page each. All on a CPU, with
one sample per batch unless the statement is about more.

Left out, because another test covers it:

* larger batches and a GPU, "equal up to rounding": ``test_mcc_equivalence.py``,
  ``test_conv_equivalence.py``, ``test_local_equivalence.py``, ``test_shape_pool.py``;
* ``tc_plus``, ``tc_minus``, ``tc_e_trace``, ``mu``, ``tc_c`` and limits per weight: the
  same files and ``test_rule_rmax.py``;
* ``w_dtype``: ``test_weights_in_double_precision`` in ``test_shape_conv.py`` and
  ``test_shape_local.py``;
* the warning of ``Rmax`` if ``tc_trace`` is not ``tc_decay``: ``test_rule_rmax.py``;
* a rule of your own: ``test_rule_of_a_user`` in ``test_shape_dense.py``;
* the deprecation warnings of the old classes.

Left out, because it cannot be tested: that two long runs with ``MSTDP`` may part. That
the last digits do differ depends on the processor, so only the limit is tested.
"""

import inspect
import io
import re
from pathlib import Path
from pkgutil import resolve_name

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from bindsnet import _deprecation
from bindsnet import learning as L
from bindsnet._deprecation import REPLACED
from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network, load
from bindsnet.network import topology as T
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense, Local, MaxPool, Mean
from bindsnet.network.topology_features import Bias, Weight

PAGE = Path(__file__).parents[1] / "docs/source/guide/guide_moving.rst"
TOPOLOGY, RULES = "bindsnet.network.topology.", "bindsnet.learning."
STEPS = 25
pytestmark = [
    pytest.mark.filterwarnings("ignore:.*is deprecated since:FutureWarning"),
    pytest.mark.filterwarnings("ignore:.*holds a network with:FutureWarning"),
]
# As in ``test_mcc_equivalence.py``: without Intel's maths library, voltages behind
# sparse weights differed from the old class in the last digits.
EXACT = torch.backends.mkl.is_available()
# Since torch 2.16 the product with a full matrix rounds differently from the one with a
# sparse matrix, which the old class uses.
SPARSE_ROUNDS = torch.__version__ >= (2, 16)

# Old class: shapes of source and target, arguments after the layers, the new shape.
CASES = {
    "Connection": ((24,), (10,), (), Dense),
    "SparseConnection": ((24,), (10,), (), Dense),
    "MeanFieldConnection": ((24,), (10,), (), Mean),
    "Conv1dConnection": ((1, 16), (3, 12), (5,), Conv),
    "Conv2dConnection": ((2, 7, 8), (3, 7, 4), ((3, 2), (1, 2), (1, 0)), Conv),
    "Conv3dConnection": ((1, 4, 5, 4), (2, 4, 5, 4), (3, 1, 1), Conv),
    "LocalConnection": ((6, 6), (2, 16), (3, 1, 2), Dense),
    "LocalConnection1D": ((1, 16), (3, 12), (5, 1, 3), Local),
    "LocalConnection2D": ((1, 6, 6), (2, 16), (3, 1, 2), Local),
    "LocalConnection3D": ((1, 4, 4, 4), (2, 8), (3, 1, 2), Local),
    "MaxPool1dConnection": ((2, 12), (2, 4), (3, 3), MaxPool),
    "MaxPool2dConnection": ((2, 6, 6), (2, 3, 3), (2, 2), MaxPool),
    "MaxPoo3dConnection": ((2, 4, 4, 4), (2, 2, 2, 2), (2, 2), MaxPool),
}
POOLS = [name for name in CASES if name.startswith("MaxPoo")]
WEIGHTED = [name for name in CASES if name not in POOLS]
CONVS = [name for name in CASES if name.startswith("Conv")]
LOCALS = [name for name in CASES if re.search(r"\dD$", name)]  # not LocalConnection
FULL = ["Connection", "SparseConnection", "LocalConnection"]  # a matrix of weights

# Rule: learning rates, options. The rates of convolutions are lower: they add up over
# the positions.
RATES = {
    "PostPre": (3e-3, 1.5e-2),
    "WeightDependentPostPre": (4e-3, 1e-2),
    "Hebbian": (1e-3, 2e-3),
    "DiehlAndCook": (1e-2, 1e-2),
    "MSTDP": (2e-2, 2e-2),
    "MSTDPET": (1e-1, 1e-1),
    "Rmax": (2e-2, 2e-2),
}
REWARDED = ("MSTDP", "MSTDPET", "Rmax")
LEARNERS = [
    (name, rule)
    for name in FULL + CONVS + LOCALS
    for rule in RATES
    if name in FULL or rule not in ("DiehlAndCook", "Rmax")
]


@pytest.fixture(autouse=True)
def leave_no_trace(monkeypatch):
    """The seeds, and the list of classes that have warned, are those of before."""
    monkeypatch.setattr(_deprecation, "_warned", set())
    state = np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        yield
    np.random.set_state(state)


def _function(name, new):
    """An old class, or what the table gives for it."""
    old = TOPOLOGY + name
    return resolve_name(REPLACED[old][0] if new else old)


def _rule(name, new):
    old = RULES + name
    return resolve_name(REPLACED[old][0] if new else old)


def _build(name, new, rule=None, batch=1, sizes=None, target_first=False, **kw):
    """A network of two layers. ``sizes``: other shapes and arguments than in CASES."""
    source, target, args = sizes or CASES[name][:3]
    srm = rule == "Rmax"
    layers = {
        "in": Input(
            shape=source,
            traces=True,
            traces_additive=srm,
            tc_trace=10.0 if srm else 20.0,
        ),
        "out": (
            SRM0Nodes(shape=target, thresh=-60.0)
            if srm
            else LIFNodes(shape=target, traces=True, thresh=-61.0)
        ),
    }
    net = Network(batch_size=batch)
    for key in reversed(layers) if target_first else layers:
        net.add_layer(layers[key], key)
    if rule is not None:
        scale = 0.1 if name in CONVS else 1.0
        kw = {"nu": tuple(scale * r / batch for r in RATES[rule]), **kw}
        kw["update_rule"] = _rule(rule, new)
        if rule == "DiehlAndCook":
            kw["x_tar"] = 0.2
    if name in WEIGHTED:
        kw = {"wmin": 0.0, "wmax": 20.0 if name.startswith("Mean") else 1.0, **kw}
    torch.manual_seed(3)
    np.random.seed(3)
    conn = _function(name, new)(layers["in"], layers["out"], *args, **kw)
    net.add_connection(conn, "in", "out")
    return net


def _conn(net):
    return net.connections[("in", "out")]


def _weights(net):
    return _conn(net).w.to_dense().detach().clone()


def _input(net, seed=1):
    g = torch.Generator().manual_seed(seed)
    size = (STEPS, net.batch_size, *net.layers["in"].shape)
    return torch.rand(*size, generator=g) < 0.3


def _run(net, rule=None, x=None, weighted=True, **kw):
    """Spikes and voltages of every step and the weights, for two runs with a reset in
    between and another reward."""
    if "out" not in net.monitors:
        net.add_monitor(Monitor(net.layers["out"], ["s", "v"], time=STEPS), "out")
    x = _input(net) if x is None else x
    if rule == "Rmax":
        kw = {"one_step": True, **kw}
    record = []
    torch.manual_seed(4)  # the target of Rmax fires at random
    for reward in (0.7, -0.4):
        if rule in REWARDED:
            kw["reward"] = reward
        net.run({"in": x.clone()}, time=STEPS, **kw)
        record += [net.monitors["out"].get(k).clone() for k in ("s", "v")]
        record.append(_weights(net) if weighted else torch.zeros(1))
        net.reset_state_variables()
    return record


def _assert_same(old, new, digits=False):
    """Bit for bit, or with other last ``digits`` in weights and voltages."""
    assert 0.0 < old[0].float().mean() < 0.9
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        what = ("spikes", "voltages", "weights")[i % 3]
        if (digits or not EXACT) and i % 3:
            # The limits of ``test_mcc_equivalence.py``.
            limit = 1e-4 if what == "voltages" else 2e-6
            assert torch.allclose(a, b, rtol=0, atol=limit), what
        else:
            assert torch.equal(a, b), what


def _assert_learned(start, run):
    for w in (run[2], run[5]):
        assert (w - start).abs().max() > 1e-2
    used = start != 0
    assert ((run[5] > 0) & (run[5] < 1))[used].float().mean() > 0.5


# --- The two tables ------------------------------------------------------------------


def _names(cell):
    """``LocalConnection1D``, ``2D``, ``3D`` stands for three names."""
    names = []
    for name in re.findall(r":code:`(\w+)`", cell):
        names.append(names[0][:-2] + name if re.fullmatch(r"\dD", name) else name)
    return names


def _page_pairs():
    text = PAGE.read_text().split("The names of the connections\n")[1]
    text = text.split(".. list-table::")[1].split("\n\n:code:")[0]
    pairs, unchanged = {}, []
    for row in text.split("\n   * - ")[2:]:
        old, new = (_names(cell) for cell in row.split("\n     -")[:2])
        if new:
            pairs.update(zip(old, new, strict=True))
        else:
            unchanged += old
    return pairs, unchanged


def test_page_and_code_name_the_same_connections():
    """And both name every old class that the package has.

    Caught: a row of the page with another new name, or taken out; a
    pair of the table with another new name.
    """
    table = {
        old.removeprefix(TOPOLOGY): new.removeprefix(TOPOLOGY)
        for old, (new, _) in REPLACED.items()
        if old.startswith(TOPOLOGY)
    }
    pairs, unchanged = _page_pairs()
    assert pairs == table
    assert unchanged == ["MulticompartmentConnection"]
    assert table.keys() == CASES.keys()
    old_classes = {
        name
        for name, cls in vars(T).items()
        if isinstance(cls, type)
        and issubclass(cls, T.AbstractConnection)
        and cls is not T.AbstractConnection
    }
    assert old_classes == table.keys()


def test_every_old_rule_has_a_new_one():
    """Caught: ``Hebbian`` taken out of the table."""
    table = {old: new for old, (new, _) in REPLACED.items() if RULES in old}
    assert {old.removeprefix(RULES) for old in table} == RATES.keys()
    assert RATES.keys() == set(L.__all__) - {"LearningRule", "NoOp"}
    for old, new in table.items():
        assert issubclass(resolve_name(old), L.LearningRule)
        assert issubclass(resolve_name(new), M.MCC_LearningRule)
        assert old.split(".")[-1] == new.split(".")[-1]


def test_page_and_code_name_the_same_exceptions_for_mstdp():
    """``FULL`` holds the classes that are compared with a tolerance.

    Caught: ``LocalConnection`` taken out of the sentence on the page,
    ``SparseConnection`` out of the text of the table.
    """
    sentence = re.search(r"- :code:`MSTDP` on (.*?) differs in", PAGE.read_text())
    assert set(_names(sentence[1])) == set(FULL)
    differs = REPLACED[RULES + "MSTDP"][1]
    assert set(re.findall(r"\w*Connection", differs)) == set(FULL)


@pytest.mark.parametrize("block", range(4))
def test_code_on_the_page_runs(block, capsys):
    """Caught: a wrong name in an import; ``dilation=2`` for a target that does not
    count it; the output times 3 in place of 2."""
    blocks = re.split(r"\.\. code-block:: python\n", PAGE.read_text())[1:]
    assert len(blocks) == 4
    lines = re.match(r"(?:\n| {4}.*\n)+", blocks[block])[0].split("\n")
    names = {}
    exec("\n".join(line[4:] for line in lines), names)
    conn = names["connection"]
    assert conn.w.numel() > 0
    if block < 2:
        assert (conn.wmin, conn.wmax) == (0, 1)
        assert type(conn.update_rule) is (L.PostPre, M.PostPre)[block]
    if block == 2:
        assert capsys.readouterr().out == "(3, 3)\n"
    if block == 3:
        s = torch.ones(1, 1, 8, 8)
        assert torch.allclose(conn.compute(s), 2 * F.conv2d(s, conn.w))


# --- The same numbers ----------------------------------------------------------------


@pytest.mark.parametrize("name", CASES)
def test_same_arguments_same_numbers(name):
    """Without a rule. The weights that are not given are the same draw.

    Caught: the draw ``1 - rand``; the count of a max pooling given in place of the
    spike.
    """
    old, new = (_build(name, side) for side in (False, True))
    assert type(old.connections[("in", "out")]) is getattr(T, name)
    assert type(_conn(new)) is T.MulticompartmentConnection
    weighted = name in WEIGHTED
    if weighted:
        assert torch.equal(_weights(old), _weights(new)) and _weights(old).any()
    runs = [_run(net, weighted=weighted) for net in (old, new)]
    _assert_same(*runs)


@pytest.mark.parametrize("name, rule", LEARNERS)
def test_same_numbers_with_a_rule(name, rule):
    """Caught: one rate for both terms of ``PostPre`` or ``Hebbian``; the rate of
    ``MSTDP`` on convolutions multiplied after the sum, which changes the last bits."""
    nets = [_build(name, new, rule) for new in (False, True)]
    start = _weights(nets[0])
    assert type(_conn(nets[1]).update_rule) is getattr(M, rule)
    runs = [_run(net, rule) for net in nets]
    digits = rule == "MSTDP" and name in FULL
    digits |= SPARSE_ROUNDS and name == "SparseConnection"
    _assert_same(*runs, digits=digits)
    _assert_learned(start, runs[0])


@pytest.mark.parametrize("how", ["one_step", "not one_step", "target first"])
def test_rmax_reads_another_trace_unless_one_step(how):
    """Equal in one way to run, different in the two others.

    Caught: the new rule reading the trace that the old one reads; that
    trace times 0.9.
    """
    kw = {"one_step": how != "not one_step"}
    runs = [
        _run(
            _build("Connection", new, "Rmax", target_first="first" in how), "Rmax", **kw
        )
        for new in (False, True)
    ]
    if how == "one_step":
        _assert_same(*runs)
    else:
        assert runs[0][0].any()
        assert (runs[0][2] - runs[1][2]).abs().max() > 1e-3


@pytest.mark.parametrize("name", WEIGHTED)
def test_same_numbers_with_options(name):
    """``norm``, ``weight_decay``, ``wmax`` alone, and ``b`` where the old one adds it.

    Caught: ``norm``, ``weight_decay`` or ``b`` dropped.
    """
    kw = {"norm": 2.0, "weight_decay": 1e-3, "wmin": -float("inf"), "wmax": 0.8}
    rule = "PostPre"
    if name in (*CONVS, "Connection", "SparseConnection", "LocalConnection"):
        n = CASES[name][1][0] if name in CONVS else np.prod(CASES[name][1])
        kw["b"] = torch.linspace(0.1, 0.5, int(n))
    if name == "SparseConnection":  # the old class cannot normalize
        del kw["norm"]
    if name == "LocalConnection":  # it multiplies the sum with the size of the kernel
        kw["norm"] /= 9
    if name == "MeanFieldConnection":  # larger weights: the input is a mean
        kw.update(w=torch.linspace(6, 10, 10), wmax=8.0, norm=70.0)
        rule = None
    runs = [_run(_build(name, new, rule, **kw), rule) for new in (False, True)]
    _assert_same(*runs)
    for option in ("norm", "weight_decay", "wmax", "b"):
        if option in kw:
            fewer = {k: v for k, v in kw.items() if k != option}
            assert not torch.equal(
                _run(_build(name, True, rule, **fewer), rule)[4], runs[1][4]
            ), option


# --- What differs --------------------------------------------------------------------


def _spread(low, high, *size, seed=5):
    g = torch.Generator().manual_seed(seed)
    return low + (high - low) * torch.rand(*size, generator=g)


def test_learning_leaves_missing_synapses_out():
    """Caught: the weights stored in full."""
    w = _spread(0, 1, 24, 10)
    w[w < 0.5] = 0
    old, new = (
        _run(_build("SparseConnection", side, "Hebbian", w=w), "Hebbian")[-1]
        for side in (False, True)
    )
    assert (old[w == 0] > 0).any()
    assert (new[w == 0] == 0).all() and (new[w != 0] > w[w != 0]).any()


def test_norm_works_on_sparse_weights():
    """Caught: ``norm`` dropped."""
    names = ("Connection", "SparseConnection")
    runs = [_run(_build(n, True, "PostPre", norm=4.0), "PostPre") for n in names]
    _assert_same(*runs, digits=True)
    assert torch.allclose(runs[1][-1].sum(0), torch.tensor(4.0))


@pytest.mark.parametrize("rule", [r for r in RATES if r != "Rmax"])
def test_sparse_weights_and_an_input_of_other_numbers(rule):
    """Caught: the input turned into 0 and 1."""
    nets = [_build("SparseConnection", new, rule) for new in (False, True)]
    x = _input(nets[0]) * _spread(0.5, 1.5, STEPS, 1, 24)
    _assert_same(*(_run(net, rule, x) for net in nets), digits=True)


def test_mean_field_weights_are_drawn_between_the_limits():
    """Caught: the draw only cut to the limits."""
    old, new = [], []
    for seed in range(60):
        for weights, function in (
            (old, T.MeanFieldConnection),
            (new, T.MCC_MeanFieldConnection),
        ):
            torch.manual_seed(seed)
            weights.append(function(Input(4), LIFNodes(3), wmin=0.2, wmax=0.6).w.item())
    assert min(old) < 0.2
    assert min(new) >= 0.2 and max(new) <= 0.6 and len(set(new)) > 30


@pytest.mark.parametrize("option", [*RATES, "Dales_rule"])
def test_mean_field_refuses(option):
    """Caught: ``update_rule``, or ``Dales_rule``, dropped without an error."""
    kw = {"Dales_rule": torch.ones(10, dtype=torch.bool)} if option not in RATES else {}
    with pytest.raises(ValueError, match="Mean connection"):
        _build("MeanFieldConnection", True, option if option in RATES else None, **kw)


@pytest.mark.parametrize("name", ["MeanFieldConnection", *LOCALS])
def test_a_given_bias_is_added(name):
    """Caught: ``b`` dropped."""
    n = np.prod(CASES[name][1])
    b = torch.linspace(-1, 1, int(n)).view(CASES[name][1])
    for new in (False, True):
        with_b, without = (
            _conn(_build(name, new, **kw)) for kw in ({"b": b.flatten()}, {})
        )
        s = (_spread(0, 1, 1, *CASES[name][0]) < 0.5).float()
        added = with_b.compute(s) - without.compute(s)
        assert torch.allclose(added, b * new, atol=1e-5)


# Old class, rule, and layers on which the old rule is wrong.
WRONG_RULES = {
    "1d channels": ("Conv1dConnection", "PostPre", (3, 12), (2, 8), (5,)),
    "3d channels": ("Conv3dConnection", "PostPre", (2, 4, 4, 4), (2, 2, 2, 2), (3,)),
    "3d kernel": (
        "Conv3dConnection",
        "PostPre",
        (1, 4, 5, 4),
        (2, 2, 4, 4),
        ((3, 2, 1),),
    ),
    "3d padding": (
        "Conv3dConnection",
        "PostPre",
        (1, 4, 4, 4),
        (2, 4, 2, 2),
        (3, 1, (1, 0, 0)),
    ),
}
for _rule_name in ("PostPre", "MSTDP", "MSTDPET"):
    WRONG_RULES |= {
        f"local {n}d channels {_rule_name}": (
            f"LocalConnection{n}D",
            _rule_name,
            *sizes,
        )
        for n, sizes in (
            (1, ((3, 12), (2, 8), (5, 1, 2))),
            (2, ((2, 5, 5), (2, 9), (3, 1, 2))),
            (3, ((2, 4, 4, 4), (2, 8), (3, 1, 2))),
        )
    }
WRONG_RULES |= {
    "local 2d kernel MSTDPET": (
        "LocalConnection2D",
        "MSTDPET",
        (1, 5, 5),
        (2, 12),
        ((3, 2), 1, 2),
    ),
    "local 3d kernel MSTDPET": (
        "LocalConnection3D",
        "MSTDPET",
        (1, 4, 4, 4),
        (2, 18),
        ((3, 2, 2), 1, 2),
    ),
}


def _gradient(conn, s, t):
    """For each weight the sum of ``s`` at its source times ``t`` at its target."""
    w = conn.w.requires_grad_(True)
    (grad,) = torch.autograd.grad((conn.compute(s) * t).sum(), w)
    conn.w.requires_grad_(False)
    return grad


@pytest.mark.parametrize("case", WRONG_RULES)
def test_right_weights_where_the_old_rules_are_wrong(case):
    """Against the formulas of the rules (Morrison et al. 2008, eqs. 13-14; Florian
    2007, eqs. 3.9-3.12, 2.7-2.8). Which source neuron a weight reads is taken from the
    old class without a rule, whose output is right.

    Caught: the mean over the input channels; the padding of the
    dimensions exchanged; the channels, or the kernel, of a local connection reversed.
    """
    name, rule, source, target, args = WRONG_RULES[case]
    sizes = (source, target, args)
    old, new = (
        _build(name, side, rule, sizes=sizes, nu=(4e-3, 6e-3), wmin=-9.0, wmax=9.0)
        for side in (False, True)
    )
    reader = _conn(_build(name, False, sizes=sizes))
    start = _weights(new)
    want, g = start.clone(), torch.Generator().manual_seed(6)
    trace = point = torch.zeros_like(want)
    plus, minus = torch.zeros(1, *source), torch.zeros(1, *target)
    decay, decay_e = np.exp(-1 / 20), np.exp(-1 / 25)
    refused = False
    for step in range(12):
        reward = 0.7 if step < 8 else -0.4
        s, t = (torch.rand(1, *n, generator=g) < 0.4 for n in (source, target))
        x, y = (torch.rand(1, *n, generator=g) for n in (source, target))
        for net in (old, new):
            for layer, spikes, spike_trace in (("in", s, x), ("out", t, y)):
                net.layers[layer].s, net.layers[layer].x = spikes, spike_trace.clone()
        _conn(new).update(learning=True, reward=reward)
        try:
            _conn(old).update(learning=True, reward=reward)
        except RuntimeError:
            refused = True
        s, t = s.float(), t.float()
        if rule == "PostPre":
            want += 6e-3 * _gradient(reader, x, t) - 4e-3 * _gradient(reader, s, y)
            continue
        trace = trace * decay_e + point / 25
        want += 4e-3 * reward * (point if rule == "MSTDP" else trace)
        plus, minus = plus * decay + s, minus * decay - t
        point = _gradient(reader, plus, t) + _gradient(reader, s, minus)
    assert torch.allclose(_weights(new), want, rtol=0, atol=1e-5)
    assert (want - start).abs().max() > 1e-3
    assert refused or (_weights(old) - want).abs().max() > 1e-4


def test_target_of_a_convolution_counts_the_dilation():
    """9 by 9, kernel 2, dilation 2: 7 by 7. The old class asks for 8 by 8.

    Caught: no check of the size.
    """
    for new, size, error in ((True, 8, ValueError), (False, 7, AssertionError)):
        sizes = [((1, 9, 9), (1, n, n), (2, 1, 0, 2)) for n in (size, 15 - size)]
        with pytest.raises(error, match="arget"):
            _build("Conv2dConnection", new, sizes=sizes[0])
        conn = _conn(_build("Conv2dConnection", new, sizes=sizes[1]))
        assert conn.compute(torch.ones(1, 1, 9, 9)).shape == (1, 1, 7, 7)


def _fields(size, kernel, n_filters):
    """True where a weight joins a target neuron to an input that it reads."""
    n = size[0] * size[1]
    places = torch.arange(n).view(1, 1, *size).float()
    places = F.unfold(places, kernel)[0].long()  # [kernel, locations]
    fields = torch.zeros(n, places.shape[1], dtype=torch.bool).scatter_(0, places, True)
    return fields.repeat(1, n_filters)


def test_local_connection_reads_an_input_that_is_not_square():
    """Caught: height and width exchanged."""
    sizes = ((4, 7), (2, 15), ((2, 3), 1, 2))
    fields = _fields((4, 7), (2, 3), 2)
    old, new = (
        _build("LocalConnection", side, sizes=sizes, input_shape=(4, 7))
        for side in (False, True)
    )
    assert torch.equal(_weights(new) != 0, fields)
    assert not torch.equal(_weights(old) != 0, fields)


def test_local_connection_has_no_weights_outside_its_fields():
    """Caught: no mask; no warning."""
    fields = _fields((6, 6), 3, 2)
    old, new = (
        _weights(_build("LocalConnection", side, wmin=0.2)) for side in (False, True)
    )
    assert (old != 0).all()
    assert torch.equal(new != 0, fields) and (new[fields] >= 0.2).all()
    w = _spread(0.3, 0.9, 36, 32)
    with pytest.warns(UserWarning, match="outside the receptive fields"):
        given = _build("LocalConnection", True, wmin=0.2, w=w)
    assert torch.equal(_weights(given), w * fields)


def test_masks_of_a_run_add_to_the_receptive_fields():
    """Caught: no mask of its own; the mask of the run ignored."""
    fields = _fields((6, 6), 3, 2)
    mask = _spread(0, 1, 36, 32) < 0.3
    old, new = (
        _run(
            _build("LocalConnection", side, "Hebbian"),
            "Hebbian",
            masks={("in", "out"): mask},
        )[-1]
        for side in (False, True)
    )
    assert torch.equal(new != 0, fields & ~mask)
    assert (old[~fields] != 0).any() and (old[mask] == 0).all()


@pytest.mark.parametrize("name", POOLS)
@pytest.mark.parametrize("option", ["w", "b", "norm", "wmin", "wmax", "update_rule"])
def test_max_pooling_refuses(name, option):
    """Caught: any argument accepted."""
    value = M.PostPre if option == "update_rule" else 1.0
    with pytest.raises(TypeError, match=option):
        _build(name, True, **{option: value})
    if option == "update_rule":
        with pytest.raises(NotImplementedError):
            _build(name, False, update_rule=L.PostPre)
    else:
        runs = [
            _run(_build(name, False, **kw), weighted=False)
            for kw in ({option: 1.0}, {})
        ]
        _assert_same(*runs)


@pytest.mark.parametrize("name", POOLS)
def test_max_pooling_checks_the_size_of_the_target(name):
    """Caught: no check of the size."""
    source, target, args, _ = CASES[name]
    sizes = (source, (*target[:-1], target[-1] + 1), args)
    _build(name, False, sizes=sizes)
    with pytest.raises(ValueError, match="target layer has shape"):
        _build(name, True, sizes=sizes)


# --- The arguments -------------------------------------------------------------------


@pytest.mark.parametrize("rule", RATES)
def test_a_new_function_replaces_an_old_rule(rule):
    """Caught: no warning; ``PostPre`` for every rule."""
    layer = SRM0Nodes if rule == "Rmax" else LIFNodes
    source = Input(4, traces=True, traces_additive=True, tc_trace=10.0)
    with pytest.warns(FutureWarning, match=f"MCC_learning.{rule}"):
        conn = T.MCC_Connection(
            source,
            layer(3, traces=True),
            wmin=0.0,
            wmax=1.0,
            nu=0.1,
            update_rule=getattr(L, rule),
        )
    assert type(conn.update_rule) is getattr(M, rule)


@pytest.mark.parametrize("name", WEIGHTED)
def test_bias_is_a_feature(name):
    """One number per target neuron, or per output channel of a convolution.

    Caught: ``b`` dropped; the first number used for all if the size is wrong.
    """
    n = CASES[name][1][0] if name in CONVS else int(np.prod(CASES[name][1]))
    b = torch.linspace(-1, 1, n)
    conn = _conn(_build(name, True, b=b))
    assert [type(f) for f in conn.pipeline] == [Weight, Bias]
    assert torch.equal(conn.b.flatten(), b)
    with pytest.raises(ValueError, match="one number per target"):
        _build(name, True, b=torch.ones(n + 1))


@pytest.mark.parametrize(
    "name", ["Connection", "Conv2dConnection", "LocalConnection1D"]
)
def test_dales_rule_keeps_the_signs(name):
    """Caught: ``Dales_rule`` dropped."""
    size = _weights(_build(name, True)).shape
    w, signs = _spread(-1, 1, *size), _spread(0, 1, *size, seed=7) < 0.5
    for new in (False, True):
        net = _build(name, new, "Hebbian", w=w, wmin=-1.0, Dales_rule=signs)
        after = _run_quietly(net)
        if new:
            assert (after[signs] >= 0).all() and (after[~signs] <= 0).all()
            assert (after > 0).any() and (after < 0).any()
        else:
            assert not after.any()


def _run_quietly(net):
    """The weights after a run in which the target may stay silent."""
    net.run({"in": _input(net)}, time=STEPS)
    return _weights(net)


IGNORED_REDUCTION = [(name, rule) for name in CONVS for rule in ("MSTDP", "MSTDPET")]
IGNORED_REDUCTION += [(name, "MSTDPET") for name in LOCALS]


@pytest.mark.parametrize("name, rule", IGNORED_REDUCTION)
def test_reduction_counts(name, rule):
    """The mean over 4 samples with a rate 4 times as high is the sum.

    Caught: ``reduction`` dropped.
    """
    kw = {"batch": 4, "reduction": torch.mean}
    ignored, old, mean = (
        _run(_build(name, new, rule, **k), rule)
        for new, k in ((False, kw), (False, {"batch": 4}), (True, kw))
    )
    _assert_same(old, ignored)
    assert not torch.equal(mean[2], old[2])
    kw["nu"] = tuple((0.1 if name in CONVS else 1.0) * r for r in RATES[rule])
    _assert_same(old, _run(_build(name, True, rule, **kw), rule), digits=True)


@pytest.mark.parametrize("rule", ["MSTDP", "MSTDPET"])
@pytest.mark.parametrize("name", LOCALS)
def test_zero_lag_counts(name, rule):
    """Caught: ``zero_lag`` dropped."""
    runs = {
        (new, lag): _run(_build(name, new, rule, zero_lag=lag), rule)
        for new in (False, True)
        for lag in (False, True)
    }
    _assert_same(runs[False, False], runs[False, True])
    assert (runs[True, False][2] - runs[True, True][2]).abs().max() > 1e-4


@pytest.mark.parametrize("name", ["Connection", "LocalConnection", *CONVS, *LOCALS])
def test_norm_counts_absolute_weights(name):
    """Caught: the plain sum, in each of the three shapes."""
    size = _weights(_build(name, True)).shape
    w = _spread(-0.4, 1, *size)
    if name == "LocalConnection":
        w = w * _fields((6, 6), 3, 2)
    for new in (False, True):
        net = _build(name, new, w=w, wmin=-99.0, wmax=99.0, norm=2.0)
        _conn(net).normalize()
        after = _weights(net)
        if new or name == "Connection":
            after = after.abs()
        if name in ("Connection", "LocalConnection"):
            sums = after.sum(0)
        else:  # per kernel
            sums = after.flatten(2).sum(2)
        want = 2.0 * (9 if name == "LocalConnection" else 1)
        assert torch.allclose(sums, torch.tensor(want), rtol=1e-4)


@pytest.mark.parametrize("name", WEIGHTED)
def test_decay_warns_and_changes_nothing(name):
    """Caught: no warning; ``decay`` used as ``weight_decay``."""
    with pytest.warns(UserWarning, match="use weight_decay"):
        nets = [_build(name, new, decay=0.5) for new in (True, False)]
    for net in nets:
        start = _weights(net)
        assert torch.equal(_run(net)[-1], start) and start.any()


@pytest.mark.parametrize("name", POOLS)
def test_decay_of_max_pooling_is_that_of_the_counts(name):
    """Caught: ``decay`` ignored."""
    old, new, without = (
        _run(_build(name, side, **kw), weighted=False)
        for side, kw in ((False, {"decay": 0.3}), (True, {"decay": 0.3}), (True, {}))
    )
    _assert_same(old, new)
    assert not torch.equal(new[0], without[0])


# --- The attributes ------------------------------------------------------------------


@pytest.mark.parametrize("name", WEIGHTED)
def test_limits_norm_and_bias_are_read_as_before(name):
    """Caught: one number shown as a tensor; zeros for a missing ``b``."""
    old, new = (_conn(_build(name, side, norm=2.0)) for side in (False, True))
    assert (type(new.wmin), new.wmin, new.wmax) == (float, old.wmin, old.wmax)
    assert new.norm == old.norm
    assert new.b is None
    if name in (*CONVS, "LocalConnection"):
        assert old.b.numel() > 0 and not old.b.any()
    if name in LOCALS:
        assert old.b.numel() == 0
    if name == "MeanFieldConnection":
        high = torch.linspace(10, 20, 10)  # one per target
    else:
        high = 1.0 + _weights(_build(name, True))
    new = _conn(_build(name, True, wmax=high))
    assert torch.equal(new.wmax, high)


def test_sparse_weights_are_for_reading():
    """Caught: a write into ``c.w`` that is lost without an error."""
    conn = _conn(_build("SparseConnection", True))
    with pytest.raises(RuntimeError, match="assign"):
        conn.w.mul_(2)
    w = conn.w.to_dense() / 2
    conn.w = w
    assert torch.equal(conn.w.to_dense(), w)


@pytest.mark.parametrize("name", [*CONVS, "LocalConnection", *LOCALS, *POOLS])
def test_sizes_are_at_the_topology(name):
    """Caught: the kernel shown as the stride; the sizes of a convolution in a list."""
    old, new = (_conn(_build(name, side)) for side in (False, True))
    shape = CASES[name][3]
    dims = 2 if shape is Dense else len(CASES[name][0]) - 1
    assert len(new.topology.kernel_size) == dims
    names = "kernel_size stride padding dilation conv_size n_filters locations".split()
    present = [n for n in names if hasattr(old, n)]
    assert {"kernel_size", "stride"} < set(present)
    for attribute in present:
        assert not hasattr(new, attribute)
        a, b = getattr(old, attribute), getattr(new.topology, attribute)
        if attribute == "locations":
            assert torch.equal(a, b)
        elif attribute == "n_filters":
            assert a == b
        else:
            if dims == 1:
                assert isinstance(a, int)
            assert isinstance(b, tuple) and len(b) == dims
            assert b == (tuple(a) if dims > 1 else (a,))


@pytest.mark.parametrize("name", WEIGHTED)
def test_parameters_do_not_list_the_weights(name):
    """Caught: the weights registered as a parameter; saved times 2."""
    old, new = (_build(name, side) for side in (False, True))
    assert any(p is _conn(old).w for p in old.parameters())
    assert not list(_conn(new).parameters())
    saved = new.state_dict()["in_to_out.feature.w"].to_dense()
    w = _weights(new)
    assert torch.equal(saved.view_as(w), w)


@pytest.mark.parametrize("name", POOLS)
def test_firing_rates_are_at_the_topology(name):
    """Caught: counts that are not kept from step to step."""
    nets = [_build(name, new) for new in (False, True)]
    for net, owner in zip(nets, (_conn(nets[0]), _conn(nets[1]).topology)):
        net.add_monitor(Monitor(owner, ["firing_rates"], time=STEPS), "rates")
        net.run({"in": _input(net)}, time=STEPS)
    a, b = (net.monitors["rates"].get("firing_rates") for net in nets)
    assert torch.equal(a, b) and len(a) == STEPS and a[-1].max() > 5


@pytest.mark.parametrize("name", CASES)
def test_the_shape_takes_the_place_of_the_class(name):
    """Caught: another class than ``Dense`` for ``LocalConnection``."""
    assert inspect.isfunction(_function(name, True))
    assert type(_conn(_build(name, True)).topology) is CASES[name][3]


# --- Calls by hand and saved networks ------------------------------------------------


def test_update_by_hand():
    """Without ``learning=True`` only a connection from an ``MCC_`` function learns.

    Caught: the ``MCC_`` function without the old habit.
    """
    source, target = Input(4, traces=True), LIFNodes(3, traces=True)
    kw = {"nu": (0.0, 0.1), "learning_rule": M.PostPre, "range": [0.0, 1.0]}
    weight = Weight("w", torch.full((4, 3), 0.5), **kw)
    moved = T.MCC_Connection(
        source,
        target,
        w=torch.full((4, 3), 0.5),
        nu=(0.0, 0.1),
        update_rule=M.PostPre,
        wmin=0.0,
        wmax=1.0,
    )
    built = T.MulticompartmentConnection(source, target, "cpu", pipeline=[weight])
    source.x, target.s = torch.ones(1, 4), torch.ones(1, 3, dtype=torch.bool)
    for conn, by_itself in ((moved, True), (built, False)):
        conn.update()
        assert torch.allclose(conn.w, torch.tensor(0.6 if by_itself else 0.5))
        conn.update(learning=True)
        assert torch.allclose(conn.w, torch.tensor(0.7 if by_itself else 0.6))


@pytest.mark.parametrize("name", CASES)
def test_file_of_the_old_class_loads(name):
    """After learning. The old mean field ignores ``b`` and does not save it.

    Caught: the weights loaded times one half; the counts of a max pooling lost.
    """
    rule = "PostPre" if name in FULL + CONVS + LOCALS else None
    weighted = name in WEIGHTED
    kw = {"b": torch.ones(10)} if name == "MeanFieldConnection" else {}
    old, new = _build(name, False, rule, **kw), _build(name, True, rule)
    _run(old, rule, weighted=weighted)
    if not weighted:  # counts that a reset has not cleared
        old.run({"in": _input(old)}, time=STEPS)
    else:
        _conn(new).w = _weights(new) / 2
    file = io.BytesIO()
    torch.save(old.state_dict(), file)
    file.seek(0)
    new.load_state_dict(torch.load(file, weights_only=True))
    if weighted:
        assert torch.equal(_weights(old), _weights(new))
    x = _input(old, seed=2)
    _assert_same(*(_run(net, rule, x, weighted=weighted) for net in (old, new)))


@pytest.mark.parametrize("name", [*CONVS, "Connection", "LocalConnection"])
def test_file_with_a_bias_needs_a_bias(name):
    """Caught: the bias of the file dropped without an error."""
    n = CASES[name][1][0] if name in CONVS else int(np.prod(CASES[name][1]))
    old = _build(name, False, b=torch.linspace(0.1, 0.5, n))
    with pytest.raises(RuntimeError, match="bias"):
        _build(name, True).load_state_dict(old.state_dict())
    new = _build(name, True, b=torch.zeros(n))
    new.load_state_dict(old.state_dict())
    _assert_same(*(_run(net) for net in (old, new)))


@pytest.mark.parametrize("name", CASES)
def test_whole_network_with_an_old_class_opens(name, tmp_path):
    """Caught: ``load`` refusing it."""
    net = _build(name, False)
    net.save(str(tmp_path / "net.pt"))
    opened = load(str(tmp_path / "net.pt"))
    assert type(_conn(opened)) is getattr(T, name)
    weighted = name in WEIGHTED
    _assert_same(*(_run(n, weighted=weighted) for n in (net, opened)))
