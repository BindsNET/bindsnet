"""Wrong use and unusual use of a ``MulticompartmentConnection``: a right result, or an
error that names the mistake, and nothing half done after a refusal.

Each test failed on the code before the repair it belongs to.
"""

import copy
import gc
import io
import math
import re
import warnings

import numpy as np
import pytest
import torch

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network, nodes
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import NetworkMonitor
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense
from bindsnet.network.topology import (
    MCC_Connection,
    MCC_Conv2dConnection,
    MCC_LocalConnection,
    MCC_LocalConnection2D,
    MCC_SparseConnection,
    MulticompartmentConnection,
)

N_IN, N_OUT = 6, 4
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _uniform(*shape, seed=0):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def _layers(n=N_IN, m=N_OUT):
    source = Input(n, traces=True, traces_additive=True)
    return source, LIFNodes(m, traces=True, thresh=-60.0)


def _connect(*pipeline, layers=None, **options):
    layers = layers or _layers()
    return MulticompartmentConnection(*layers, "cpu", list(pipeline), **options)


def _in_network(conn):
    net = Network()
    net.add_layer(conn.source, "a")
    net.add_layer(conn.target, "b")
    net.add_connection(conn, "a", "b")
    return net


def _network(*pipeline, target=None):
    """A network whose one connection, ``a`` to ``b``, has this pipeline."""
    source, default = _layers()
    conn = _connect(*pipeline, layers=(source, target or default))
    return _in_network(conn), conn


def _spikes(steps, batch=1, seed=1):
    return _uniform(steps, batch, N_IN, seed=seed) < 0.5


def _run(net, steps=10, seed=1, batch=1, **kw):
    device = net.layers["b"].s.device
    net.run({"a": _spikes(steps, batch, seed).to(device)}, time=steps, **kw)


# --- Changes of the pipeline ----------------------------------------------------------


@pytest.mark.parametrize("how", ["append", "insert"])
@pytest.mark.parametrize("wrong", ["size", "parent", "order"])
def test_a_refused_feature_leaves_no_trace(wrong, how):
    """The connection computes, learns and saves as before the call."""
    weight = tf.Weight("w", _uniform(N_IN, N_OUT))
    net, conn = _network(weight, tf.Bias("b", torch.ones(N_OUT)))
    feature = {
        "size": lambda: tf.Bias("new", torch.ones(3, 3)),
        "parent": lambda: tf.Normalization("new", tf.Weight("other", torch.ones(1))),
        "order": lambda: tf.Intensity("new", torch.ones(N_IN, N_OUT)),  # after a bias
    }[wrong]()
    features, index = list(conn.pipeline), dict(conn.feature_index)
    keys, s = list(conn.state_dict()), _spikes(1)[0]
    out = conn.compute(s)
    with pytest.raises(ValueError):
        if how == "append":
            conn.append_pipeline(feature)
        else:
            conn.insert_pipeline(feature, 2)
    assert conn.pipeline == features and conn.feature_index == index
    assert list(conn.state_dict()) == keys
    assert torch.equal(conn.compute(s), out)


def test_a_refused_feature_can_be_used_elsewhere():
    """A feature that was refused for its place is not marked as taken."""
    _, conn = _network(
        tf.Weight("w", _uniform(N_IN, N_OUT)), tf.Bias("b", torch.ones(N_OUT))
    )
    half = tf.Intensity("half", torch.full((N_IN, N_OUT), 0.5))
    with pytest.raises(ValueError, match="would multiply"):
        conn.append_pipeline(half)
    s = _spikes(1)[0]
    before = conn.compute(s) - 1.0
    conn.insert_pipeline(half, 1)
    torch.testing.assert_close(conn.compute(s) - 1.0, before * 0.5)


def test_a_refused_connection_leaves_its_parts_free():
    """The feature is refused again, not taken with one row of weights spread over all;
    and what was refused for the wrong layers works between the right ones.
    """
    row = tf.Weight("w", _uniform(1, N_OUT))
    for _ in range(2):
        with pytest.raises(ValueError, match="needs"):
            _connect(row)
    weight = tf.Weight("w", _uniform(N_IN, N_OUT), **PAIR)
    shape = Dense()
    with pytest.raises(ValueError, match="needs"):
        _connect(weight, layers=_layers(N_OUT, N_IN), topology=shape)
    conn = _connect(weight, topology=shape)
    before = conn.w.clone()
    _run(_in_network(conn))
    assert not torch.equal(conn.w, before)


def test_a_feature_learns_in_one_connection():
    """In a second one its rule would read the layers of the first."""
    weight = tf.Weight("w", _uniform(N_IN, N_OUT), **PAIR)
    _connect(weight)
    with pytest.raises(ValueError, match="'w' learns in another connection"):
        _connect(weight)
    with pytest.raises(ValueError, match="'v' learns.* twice"):
        _connect(*[tf.Weight("v", _uniform(N_IN, N_OUT), **PAIR)] * 2)
    fixed = tf.Weight("w", _uniform(N_IN, N_OUT))
    s = _spikes(1)[0]
    assert torch.equal(_connect(fixed).compute(s), _connect(fixed).compute(s))
    with pytest.raises(ValueError, match="needs"):
        _connect(fixed, layers=_layers(N_IN, 1))


def _adaptation():
    ann = [torch.ones(3, 2), torch.ones(1, 3)]  # it decides after every second step
    return tf.AdaptationBaseSynapsHistory("w", FULL - 0.5, ann_values=ann)


CHANGE_THEMSELVES = {
    "weight": ("decays", lambda: tf.Weight("w", FULL.clone(), decay=0.1)),
    "probability": ("decays", lambda: tf.Probability("w", FULL.clone(), decay=0.1)),
    "adaptation": ("adapts", _adaptation),
}


@pytest.mark.parametrize("kind", CHANGE_THEMSELVES)
def test_a_feature_that_changes_without_a_rule_has_one_place(kind):
    """In two places it would do so twice per step: ``decay=0.1`` left 0.81 of a value,
    not 0.90, without a message.

    Caught: only a learning rule counted, in another connection and in one pipeline; the
    adaptation features left out.
    """
    how, make = CHANGE_THEMSELVES[kind]
    feature = make()
    conn = _connect(feature)
    with pytest.raises(ValueError, match=f"'w' {how} in another connection already"):
        _connect(feature)
    twice = f"'w' {how}, and is in a pipeline twice"
    with pytest.raises(ValueError, match=twice):
        conn.append_pipeline(feature)
    assert conn.pipeline == [feature]
    with pytest.raises(ValueError, match=twice):
        _connect(*[make()] * 2)


@pytest.mark.parametrize("kind", ["rule", "decay"])
def test_an_updating_entry_has_one_place(kind):
    """Its parent changed twice per step. With a parent that never changes it may stand
    anywhere, and does nothing.

    Caught: no check of the sub-feature; it refused for every parent.
    """
    options = PAIR if kind == "rule" else {"decay": 0.1}
    weight = tf.Weight("w", FULL.clone(), **options)
    entry = tf.Updating("u", weight)
    with pytest.raises(ValueError, match="'u' updates 'w', and is in a pipeline twice"):
        _connect(weight, entry, entry)
    _connect(weight, entry)
    fixed = tf.Weight("w", FULL.clone())
    entry = tf.Updating("u", fixed)
    _run(_in_network(_connect(entry, fixed, entry)))
    assert torch.equal(fixed.value, FULL)


@pytest.mark.parametrize("how", ["taken out", "copied", "deleted"])
def test_a_feature_that_decays_can_move(how):
    """To another connection, once the first one no longer uses it. There it decays once
    per step, and has its one place again.

    Caught: refused as soon as it once had a connection; only the first connection
    asked, so that the move left it free for a third.
    """
    weight = tf.Weight("w", FULL.clone(), decay=0.5)
    first = _connect(weight)
    if how == "taken out":
        first.remove_pipeline(weight)
    elif how == "copied":
        weight = copy.deepcopy(weight)
    else:
        del first
        gc.collect()
    net = _in_network(_connect(weight))
    _run(net, steps=1)
    torch.testing.assert_close(weight.value.data, FULL * 0.5)
    with pytest.raises(ValueError, match="decays in another connection"):
        _connect(weight)


def test_features_that_may_have_two_places():
    """What a step leaves alone, and a normalization, which finds its work done.

    Caught: a feature with ``norm`` refused too.
    """
    norm, chance = tf.Weight("w", FULL.clone(), norm=2.0), tf.Probability("p", 0.5)
    again = tf.Normalization("n", norm)
    source, net = Input(N_IN), Network()
    net.add_layer(source, "a")
    for name in "bc":
        target = net.add_layer(LIFNodes(N_OUT), name)
        conn = _connect(norm, again, chance, again, layers=(source, target))
        net.add_connection(conn, "a", name)
    net.run({"a": _spikes(5)}, time=5)
    torch.testing.assert_close(norm.value.sum(0), torch.full((N_OUT,), 2.0))
    assert chance.value.eq(0.5).all()


def test_a_feature_taken_out_can_be_put_back():
    weight, half = tf.Weight("w", _uniform(N_IN, N_OUT), **PAIR), tf.Intensity("w", 0.5)
    conn = _connect(weight, half)
    s = _spikes(1)[0]
    both = conn.compute(s)
    conn.remove_pipeline(half)  # the two have one name
    assert conn.feature_index == {"w": weight}
    torch.testing.assert_close(conn.compute(s), both * 2)
    conn.remove_pipeline(weight)
    assert conn.feature_index == {}
    conn.append_pipeline(weight)
    torch.testing.assert_close(conn.compute(s), both * 2)


# --- Arguments ------------------------------------------------------------------------

PAIR = dict(learning_rule=M.PostPre, nu=(0.1, 0.1))
NAN, FULL = math.nan, _uniform(N_IN, N_OUT)


def _weight(**options):
    return _connect(tf.Weight("w", FULL.clone(), **options))


def _rule(rule, **options):
    return _weight(learning_rule=rule, nu=(0.1, 0.1), range=[0.0, 1.0], **options)


def _old(function=MCC_Connection, **options):
    return function(*_layers(), **options)


def _later(name, value, **options):
    conn = _weight(**options)
    setattr(conn, name, value)
    _run(_in_network(conn))


def _in_run(rule, reduction=None, **options):
    options_of_rule = dict(learning_rule=rule, nu=(0.1, 0.1), reduction=reduction)
    _run(_network(tf.Weight("w", FULL.clone(), **options_of_rule))[0], **options)


def _given(x, time=5):
    _network(tf.Weight("w", FULL.clone()))[0].run({"a": x}, time=time)


def _old_masked(**options):
    layers = Input(16), LIFNodes(8)
    MCC_LocalConnection(*layers, 2, 2, 2, input_shape=(4, 4), **options)


def _masked(mask, sparse=False):
    weight = tf.Weight("w", FULL.clone(), sparse=sparse)
    _run(_network(weight)[0], masks={("a", "b"): mask})


def _conv(value):
    layers = Input(shape=(2, 5, 5)), LIFNodes(shape=(3, 4, 4))
    MulticompartmentConnection(*layers, "cpu", [value], topology=Conv(2))


# What is written -> words of the error. Without the check each gave a wrong number, NaN,
# or an error of torch or Python that names no argument.
REFUSED = {
    "device left out": (
        lambda: MulticompartmentConnection(*_layers(), [tf.Weight("w", FULL)]),
        "device takes",
    ),
    "pipeline: no list": (
        lambda: MulticompartmentConnection(*_layers(), "cpu", tf.Weight("w", FULL)),
        "pipeline takes a list",
    ),
    "pipeline: a tensor": (lambda: _connect(FULL), "pipeline takes a list"),
    "topology: a class": (
        lambda: _connect(tf.Weight("w", FULL), topology=Dense),
        "topology takes a shape",
    ),
    "norm_frequency": (
        lambda: _weight(norm=1.0, norm_frequency="timestep"),
        "norm_frequency takes 'sample' or 'time step', not 'timestep'",
    ),
    "enforce_polarity": (
        lambda: _weight(enforce_polarity="yes"),
        "enforce_polarity takes",
    ),
    "norm NaN": (lambda: _weight(norm=NAN), "norm takes"),
    "norm below 0": (lambda: _weight(norm=-1.0), "norm takes"),
    "norm later": (lambda: _later("norm", torch.ones(N_IN, N_IN)), "norm of shape"),
    "norm later NaN": (lambda: _later("norm", NAN), "norm takes"),
    "nu NaN": (
        lambda: _rule(M.PostPre) and _weight(**{**PAIR, "nu": (NAN, 1.0)}),
        "nu",
    ),
    "nu text": (lambda: _weight(**{**PAIR, "nu": ("a", "b")}), "nu takes"),
    "decay above 1": (lambda: _weight(decay=2.0), "decay takes"),
    "decay below 0": (lambda: _weight(decay=-1.0), "decay takes"),
    "tc_plus": (lambda: _rule(M.MSTDP, tc_plus=-1.0), "tc_plus takes"),
    "tc_minus": (lambda: _rule(M.MSTDPET, tc_minus=NAN), "tc_minus takes"),
    "tc_plus None": (lambda: _rule(M.MSTDP, tc_plus=None), "tc_plus takes"),
    "tc_e_trace": (lambda: _rule(M.MSTDPET, tc_e_trace=0.0), "tc_e_trace takes"),
    "x_tar": (lambda: _rule(M.DiehlAndCook, x_tar=NAN), "x_tar takes"),
    "mu": (lambda: _rule(M.DiehlAndCook, mu=-1.0), "mu takes"),
    "average_update": (lambda: _rule(M.PostPre, average_update=2.5), "average_update"),
    "average_update < 0": (lambda: _rule(M.MSTDP, average_update=-3), "average_update"),
    "limits exchanged": (lambda: _later("wmax", -1.0, range=[0, 1], **PAIR), "limit"),
    "limit NaN": (lambda: _later("wmax", NAN, **PAIR), "wmax takes"),
    "limit size": (lambda: _later("wmax", torch.ones(9, 9)), "wmax of shape"),
    "w None": (lambda: _later("w", None), "w takes"),
    "b text": (
        lambda: setattr(
            _connect(tf.Weight("w", FULL), tf.Bias("b", FULL[0])), "b", "x"
        ),
        "b takes",
    ),
    "rule later": (lambda: _later("update_rule", M.PostPre), "when it is built"),
    "one row on a convolution": (lambda: _conv(tf.Weight("w", _uniform(2))), "needs"),
    "bias of a convolution": (lambda: _conv(tf.Bias("b", _uniform(2))), "needs"),
    "reward left out": (lambda: _in_run(M.MSTDP), "learns from a reward"),
    "reward left out, MSTDPET": (lambda: _in_run(M.MSTDPET), "learns from a reward"),
    "reward text": (lambda: _in_run(M.MSTDP, reward="1"), "reward takes"),
    "reward None": (lambda: _in_run(M.MSTDPET, reward=None), "reward takes"),
    "reward text in an array": (
        lambda: _in_run(M.MSTDP, reward=np.array("1")),
        "reward takes",
    ),
    "reward array of text": (
        lambda: _in_run(M.MSTDP, reward=np.array(["1", "2"])),
        "reward takes",
    ),
    "reward array size": (
        lambda: _in_run(M.MSTDP, reward=np.ones(9)),
        r"reward of shape \(9,\)",
    ),
    "mask of numbers": (lambda: _masked(torch.ones(N_IN, N_OUT)), "mask takes"),
    "mask size": (lambda: _masked(torch.ones(9, 9).bool()), "mask of shape"),
    "mask size, sparse": (
        lambda: _masked(torch.ones(9, 9).bool(), sparse=True),
        "mask of shape",
    ),
    "reward size": (
        lambda: _in_run(M.MSTDP, reward=torch.ones(9)),
        r"reward of shape \(9,\)",
    ),
    "reduction without dim": (
        lambda: _in_run(M.PostPre, reduction=lambda x: x.sum(0)),
        "reduction is called as",
    ),
    "input: no tensor": (lambda: _given(np.ones((5, 1, N_IN))), "inputs: 'a' needs a"),
    "input: too short": (lambda: _given(_spikes(4)), "inputs: 'a' has 4 time steps"),
    "time": (lambda: _given(_spikes(5), time="5"), "time takes a number"),
    "adaptation without values": (
        lambda: tf.AdaptationBaseOtherSynaps("a"),
        "needs value.* and ann_values",
    ),
    "MCC: a name for a layer": (lambda: MCC_Connection("a", _layers()[1]), "Source"),
    "MCC: w text": (lambda: _old(w="x"), "w takes"),
    "MCC: w one row": (lambda: _old(w=_uniform(N_OUT)), "w of shape"),
    "MCC: wmin text": (lambda: _old(wmin="x"), "wmin takes"),
    "MCC: wmax None": (lambda: _old(wmax=None), "wmax takes"),
    "MCC: wmax size": (lambda: _old(w=FULL, wmax=torch.ones(9)), "wmax of shape"),
    "MCC: b text": (lambda: _old(b="x"), "b takes"),
    "MCC: Dales_rule text": (lambda: _old(Dales_rule="x"), "Dales_rule takes"),
    "MCC masked: w text": (lambda: _old_masked(w="x"), "w takes"),
    "MCC masked: wmin text": (lambda: _old_masked(wmin="x"), "wmin takes"),
    "MCC masked: wmax size": (
        lambda: _old_masked(w=_uniform(16, 8), wmax=torch.ones(9)),
        "wmax of shape",
    ),
    "MCC: name of a Weight": (
        lambda: _old(learning_rule=M.PostPre),
        "learning_rule .* update_rule",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_a_wrong_argument_is_refused_by_name(name):
    wrong, words = REFUSED[name]
    with pytest.raises(
        (TypeError, ValueError, AssertionError, AttributeError)
    ) as error:
        wrong()
    assert re.search(words, str(error.value)), error.value


@pytest.mark.parametrize(
    "build",
    [
        lambda: _rule(M.PostPre, tc_pluss=5.0),
        lambda: _rule(M.PostPre, tc_pluss=5.0, tc_plus=5.0),  # PostPre takes neither
        lambda: _weight(tc_pluss=5.0),
        lambda: _connect(tf.Weight("w", FULL), tc_pluss=5.0),
        lambda: _old(w=FULL, tc_pluss=5.0),
    ],
    ids=["rule", "two", "no rule", "connection", "MCC"],
)
def test_an_option_that_nothing_reads_gives_a_warning(build):
    with pytest.warns(UserWarning, match="tc_pluss.* no effect"):
        build()


def test_an_option_that_is_read_gives_no_warning():
    class Mine(M.PostPre):
        def __init__(self, connection, **kwargs):
            self.mine = kwargs.get("mine")
            super().__init__(connection, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _rule(M.MSTDPET, tc_plus=5.0, tc_e_trace=5.0, average_update=2)
        _rule(Mine, mine=1)
        _weight(tc_plus=5.0)  # for the rule it may get
        _connect(tf.Weight("w", FULL, **PAIR), tf.Bias("b", FULL[0]), average_update=2)


def test_a_linked_feature_says_what_it_drops():
    with pytest.warns(UserWarning, match="'v' takes its value from 'w'"):
        weight = tf.Weight("w", FULL.clone())
        _connect(weight, tf.Weight("v", FULL.clone(), parent_feature=weight))


def test_values_in_other_forms():
    """What stands for the same weights gives the same connection."""
    s, want = _spikes(1)[0], _weight().compute(_spikes(1)[0])
    same = [
        _connect(tf.Weight("w", FULL.to_sparse(), sparse=True)),
        _connect(tf.Weight("w", FULL.to_sparse())),
        _weight(range=[np.zeros((N_IN, N_OUT)), [[1.0] * N_OUT] * N_IN]),
        _old(w=FULL, weight_decay=None),
    ]
    for conn in same:
        torch.testing.assert_close(conn.compute(s), want)
    half = tf.Weight("w", torch.tensor(0.5), sparse=True)
    torch.testing.assert_close(
        _connect(half).compute(s), 0.5 * s.sum(1, keepdim=True).expand(1, N_OUT)
    )
    assert (
        _weight(learning_rule=M.PostPre, nu=0.3).update_rule.nu.tolist()
        == [pytest.approx(0.3)] * 2
    )


def test_a_batch_of_no_samples_on_a_local_connection():
    source, target = Input(shape=(1, 4, 4)), LIFNodes(18)
    conn = MCC_LocalConnection2D(source, target, 2, 1, 2)
    assert conn.compute(torch.zeros(0, 1, 4, 4)).shape == (0, 18)


# --- A step that fails ----------------------------------------------------------------


def test_a_failed_step_keeps_the_signs():
    """``Hebbian`` with signs works on the sizes of the weights and puts the signs back."""

    def wrong(x, dim):
        raise RuntimeError("wrong")

    signs = torch.arange(N_IN).view(-1, 1) % 2 == 0
    net, conn = _network(
        tf.Weight(
            "w",
            FULL * (signs * 2.0 - 1),
            learning_rule=M.Hebbian,
            nu=(0.1, 0.1),
            reduction=wrong,
            enforce_polarity=signs,
        )
    )
    before = conn.w.clone()
    with pytest.raises(RuntimeError, match="wrong"):
        _run(net)
    assert torch.equal(conn.w, before)


READ_ONLY = np.linspace(-1, 1, 3).reshape(3, 1, 1)
READ_ONLY.flags.writeable = False
REWARDS = {
    "a number": np.array(0.7),
    "a whole number": np.array(2),
    "one number in a list": np.array([0.7]),
    "one per sample": np.linspace(-1, 1, 3).reshape(3, 1, 1),
    "one per sample, float32": np.array([[[0.5]], [[-1.0]], [[2.0]]], np.float32),
    "one per sample, read only": READ_ONLY,
    "one per target": np.arange(N_OUT) - 1.3,
}


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("rule", [M.MSTDP, M.MSTDPET, M.Rmax])
@pytest.mark.parametrize("form", REWARDS)
def test_a_reward_as_a_numpy_array(form, rule, sparse):
    """As a game environment returns it: the weights are those of the same numbers in a
    tensor of torch's default type, or, for one number, of the number.

    Caught: the array refused; its float64 numbers used as they are, which changes the
    last digits; a warning for an array that cannot be written to.
    """
    given, weights = REWARDS[form], []
    same = given.item() if given.size == 1 else torch.tensor(given.tolist())
    for reward in (given, same):
        source = Input(N_IN, traces=True, traces_additive=True)
        target = SRM0Nodes(N_OUT, tc_decay=20.0)
        if rule is not M.Rmax:
            target = LIFNodes(N_OUT, traces=True, thresh=-60.0)
        w = tf.Weight(
            "w", FULL.clone(), sparse=sparse, learning_rule=rule, nu=(0.1, 0.1)
        )
        net = _in_network(_connect(w, layers=(source, target)))
        torch.manual_seed(0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _run(net, batch=3, reward=reward)
        weights.append(net.connections["a", "b"].w.to_dense())
    assert torch.equal(*weights)
    assert not torch.equal(weights[0], FULL)


LIMIT_RULES = [M.PostPre, M.Hebbian, M.MSTDP, M.WeightDependentPostPre, M.DiehlAndCook]


@pytest.mark.parametrize("how", ["range", "wmax"])
@pytest.mark.parametrize(
    "kind", [np.float64, np.float32, np.float16, np.int64, np.array]
)
@pytest.mark.parametrize("rule", LIMIT_RULES)
def test_a_limit_as_a_numpy_number(rule, kind, how):
    """As ``x.max()`` of an array returns it, or in an array of its own: the weights are
    those of the same number of Python, also where they are large enough for kept memory.

    Caught: the type of the number read as one of torch, and the array stored as it is,
    which are errors; the limit left out.
    """
    n, m = 200, 180
    weights = []
    for low, high in ((kind(0), kind(1)), (0.0, 1.0)):
        layers = _layers(n, m)
        w = tf.Weight(
            "w",
            _uniform(n, m) * 0.2 + 0.8,
            range=[low, high] if how == "range" else [0.0, 5.0],
            learning_rule=rule,
            nu=(0.01, 0.1),
        )
        conn = _connect(w, layers=layers)
        assert conn.update_rule._large_dense(conn.w)
        if how == "wmax":
            conn.wmin, conn.wmax = low, high
        spikes = _uniform(10, 1, n, seed=1) < 0.5
        _in_network(conn).run({"a": spikes}, time=10, reward=1.0)
        weights.append(conn.w.clone())
    assert torch.equal(*weights)
    assert weights[0].max() <= 1
    assert not torch.equal(weights[0], _uniform(n, m) * 0.2 + 0.8)


def test_a_step_without_its_reward_changes_nothing():
    """The traces of ``MSTDP`` do not advance, and the next right step is the first."""

    def build():
        return _network(
            tf.Weight(
                "w", FULL.clone(), learning_rule=M.MSTDP, nu=(0.1, 0.1), zero_lag=1
            )
        )

    (net, conn), (fresh, other) = build(), build()
    with pytest.raises(ValueError, match="reward"):
        _run(net, steps=1)
    assert conn.update_rule.p_plus is None
    net.reset_state_variables()
    for n in (net, fresh):
        _run(n, reward=1.0)
    assert torch.equal(conn.w, other.w)


# --- Names in a network ---------------------------------------------------------------


@pytest.mark.parametrize(
    "option, given",
    [
        ("inputs", {"c": torch.ones(1, 1, N_IN)}),
        ("clamp", {"c": torch.ones(N_OUT).bool()}),
        ("unclamp", {"c": torch.ones(N_OUT).bool()}),
        ("injects_v", {"c": torch.ones(N_OUT)}),
        ("masks", {("a", "c"): torch.ones(N_IN, N_OUT).bool()}),
        ("a_plus", {("a", "c"): 1.0}),
        ("a_minus", {("a", "c"): 1.0}),
    ],
)
def test_a_name_the_network_does_not_have_gives_a_warning(option, given):
    net, _ = _network(tf.Weight("w", FULL))
    options = {"inputs": {"a": _spikes(1)}, "time": 1}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net.run(**options)
    options[option] = {**options.get(option, {}), **given}
    with pytest.warns(UserWarning, match=f"{option}: the network has no .*'c'"):
        net.run(**options)


@pytest.mark.parametrize("wrong", ["name", "other layers", "exchanged"])
def test_a_connection_between_other_layers_gives_a_warning(wrong):
    """Its output stayed 0 with no message."""
    net = Network()
    layers = _layers(N_IN, N_IN)
    for name, layer in zip("ab", layers, strict=True):
        net.add_layer(layer, name)
    if wrong == "other layers":
        layers = _layers(N_IN, N_IN)
        for layer in layers:
            layer.set_batch_size(1)
    conn = _connect(tf.Weight("w", 1.0), layers=layers)
    net.add_connection(conn, *{"name": "aB", "exchanged": "ba"}.get(wrong, "ab"))
    with pytest.warns(UserWarning, match="is not the layer that the connection"):
        _run(net, steps=1)


# --- Arguments of sizes ---------------------------------------------------------------


@pytest.mark.parametrize("name", ["kernel_size", "stride", "padding", "dilation"])
@pytest.mark.parametrize("wrong", [2.0, torch.tensor(2.5), "2", (2.0, 2.0), None])
def test_sizes_must_be_whole_numbers(wrong, name):
    source, target = Input(shape=(1, 5, 5)), LIFNodes(shape=(2, 4, 4))
    sizes = {"kernel_size": 2, name: wrong}
    with pytest.raises((TypeError, ValueError), match=f"{name} takes one whole number"):
        MCC_Conv2dConnection(source, target, **sizes)


def test_a_size_may_be_a_tensor_with_one_number():
    source, target = Input(shape=(1, 5, 5)), LIFNodes(shape=(2, 4, 4))
    conn = MCC_Conv2dConnection(source, target, kernel_size=torch.tensor(2))
    assert conn.topology.kernel_size == (2, 2)


# --- Limits and options changed by hand -----------------------------------------------


@pytest.mark.parametrize("rule", [M.WeightDependentPostPre, M.DiehlAndCook])
@pytest.mark.parametrize("how", ["number", "tensor", "in place", "range"])
def test_a_rule_that_needs_limits_refuses_new_ones_without_an_end(rule, how):
    """The weights stay as they were. Before, all became NaN with no message."""
    high = torch.ones(N_IN, N_OUT) if how == "in place" else 1.0
    weight = tf.Weight(
        "w", _uniform(N_IN, N_OUT), range=[0.0, high], nu=(0.1, 0.1), learning_rule=rule
    )
    net, conn = _network(weight)
    _run(net)
    if how == "number":
        conn.wmax = math.inf
    elif how == "tensor":
        conn.wmax = torch.full((N_IN, N_OUT), math.inf)
    elif how == "in place":
        conn.wmax[2, 1] = math.inf
    else:
        weight.range = [0.0, None]
    before = conn.w.clone()
    with pytest.raises(ValueError, match=f"{rule.__name__} needs a finite"):
        _run(net)
    assert torch.equal(conn.w, before)
    conn.wmax = 2.0
    _run(net)
    assert conn.w.isfinite().all() and not torch.equal(conn.w, before)


# --- Other stored weights -------------------------------------------------------------

RULES = {
    "MSTDPET": dict(learning_rule=M.MSTDPET),
    "Rmax": dict(learning_rule=M.Rmax),
    "MSTDP": dict(learning_rule=M.MSTDP),
    "PostPre averaged": dict(learning_rule=M.PostPre, average_update=3),
}


@pytest.mark.filterwarnings("ignore:Rmax. tc_trace")
@pytest.mark.parametrize("name", RULES)
def test_another_sparse_pattern_starts_the_rule_afresh(name):
    """A matrix with as many weights at other places, written into ``feature.value``: what
    a rule keeps per stored weight belongs to the old places.
    """
    first, second = torch.zeros(2, N_IN, N_OUT)
    first[::2], second[1::2] = _uniform(3, N_OUT), _uniform(3, N_OUT, seed=1)

    def build(w):
        target = SRM0Nodes(N_OUT, traces=True) if name == "Rmax" else None
        weight = tf.Weight("w", w, sparse=True, nu=(0.1, 0.1), **RULES[name])
        return *_network(weight, target=target), weight

    net, conn, weight = build(first)
    torch.manual_seed(0)
    _run(net, steps=7, reward=1.0)
    for layer in net.layers.values():
        layer.reset_state_variables()
    if name == "MSTDP":  # it keeps the spikes, which belong to the neurons
        conn.reset_state_variables()
    weight.value = second.to_sparse().unsqueeze(0).coalesce()

    fresh, conn2, _ = build(second)
    for n in (net, fresh):
        torch.manual_seed(1)
        _run(n, steps=7, seed=2, reward=1.0)
    assert not torch.equal(conn.w.to_dense(), second)
    assert torch.equal(conn.w.to_dense(), conn2.w.to_dense())


# --- Numbers at the edge of their type ------------------------------------------------


@pytest.mark.parametrize("sparse", [False, True], ids=["dense", "sparse"])
@pytest.mark.parametrize("per_target", [False, True], ids=["number", "tensor"])
@pytest.mark.parametrize(
    "dtype, small",
    [(torch.float32, 1e-39), (torch.float16, 2e-5), (torch.bfloat16, 1e-39)],
    ids=str,
)
def test_weights_that_nearly_vanished_are_not_blown_up(
    dtype, small, per_target, sparse
):
    """``norm`` divided by their sum is more than the type holds: it gave inf and NaN."""
    w = torch.full((N_IN, N_OUT), 0.25, dtype=dtype)
    w[:, 0] = 0.0
    w[1, 0] = small
    norm = torch.full((N_OUT,), 1.5) if per_target else 1.5
    _, conn = _network(tf.Weight("w", w, value_dtype=dtype, norm=norm, sparse=sparse))
    conn.normalize()
    got = conn.w.to_dense().float()
    assert (got[:, 0].abs() < 1e-3).all()  # false for NaN too
    torch.testing.assert_close(got[:, 1:], torch.full((N_IN, N_OUT - 1), 0.25))


def test_a_norm_of_0_and_a_sum_of_0():
    w = FULL.clone()
    w[:, 0] = 0.0
    _, conn = _network(tf.Weight("w", w, norm=0.0))
    conn.normalize()
    assert not conn.w.any()


@pytest.mark.parametrize("tc, holds", [(0.6, True), (0.5, False), (0.1, False)])
def test_a_trace_that_would_grow_without_limit_is_refused(tc, holds):
    """``1 - dt / tc_e_trace`` is the factor of a step: at -1 and below it never decays."""
    rule = dict(learning_rule=M.Rmax, nu=(0.01, 0.01), tc_e_trace=tc, range=[0, 1])
    target = SRM0Nodes(N_OUT, tc_decay=20.0)
    net, conn = _network(tf.Weight("w", FULL.clone(), **rule), target=target)
    if holds:
        _run(net, reward=1.0)
        assert conn.update_rule.eligibility_trace.isfinite().all()
    else:
        with pytest.raises(ValueError, match="tc_e_trace.*half a time step"):
            _run(net, reward=1.0)


@pytest.mark.parametrize("batch", [1, 4])
@pytest.mark.parametrize("reward", [1.0, 1e8, -1e8, 1e30])
def test_a_large_reward_keeps_the_digits_of_the_weights(reward, batch):
    """Every neuron spikes once: the two halves of the change cancel, for any reward.
    What may be left is one rounding of a sum near 5: 4 samples and a weight."""
    rule = dict(learning_rule=M.MSTDP, nu=(1.0, 1.0), range=[0.0, 1.0])
    _, conn = _network(tf.Weight("w", FULL.clone(), **rule))
    for layer in (conn.source, conn.target):
        layer.set_batch_size(batch)
    for spike in (True, False):
        for layer in (conn.source, conn.target):
            layer.s = torch.full((batch, layer.n), spike)
        conn.update(learning=True, reward=reward)
    assert (conn.w - FULL).abs().max() < 5e-7


@pytest.mark.parametrize("rule", [M.PostPre, None], ids=["PostPre", "no rule"])
@pytest.mark.parametrize(
    "dtype, decay",
    [(torch.float16, 1e-4), (torch.bfloat16, 1e-3), (torch.float32, 2e-8)],
)
def test_a_decay_that_is_rounded_away_gives_a_warning(dtype, decay, rule):
    def build(decay):
        w = tf.Weight(
            "w",
            FULL.clone().to(dtype),
            value_dtype=dtype,
            learning_rule=rule,
            decay=decay,
        )
        return _network(w)

    with pytest.warns(UserWarning, match=f"decay {decay:g} does nothing"):
        net, conn = build(decay)
    _run(net)
    if rule is None:
        assert torch.equal(conn.w, FULL.to(dtype))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        net, conn = build(8 * decay)
    if rule is None:
        _run(net)
        assert (conn.w.abs() < FULL.to(dtype).abs()).all()


@pytest.mark.parametrize("per_weight", [False, True], ids=["number", "tensor"])
def test_the_range_says_nothing_about_a_masked_weight(per_weight):
    """The weights of a masked connection can be given back with the same options."""
    mask = _uniform(N_IN, N_OUT) < 0.5
    low = torch.full((N_IN, N_OUT), 0.2) if per_weight else 0.2
    given = (0.2 + 0.8 * _uniform(N_IN, N_OUT, seed=1)).masked_fill(mask, 0.0)
    _, conn = _network(tf.Weight("w", given, range=[low, 1.0], mask=mask))
    assert torch.equal(conn.w, given)
    given[~mask] = 0.1
    with pytest.raises(AssertionError, match="out of range"):
        tf.Weight("w", given, range=[low, 1.0], mask=mask)


def test_a_limit_that_fills_in_missing_synapses_gives_a_warning():
    """The numbers stay those of ``SparseConnection``, which does it silently."""
    w = torch.zeros(N_IN, N_OUT)
    w[0] = 0.5
    with pytest.warns(UserWarning, match="synapses that w lacks"):
        conn = MCC_SparseConnection(*_layers(), w=w, wmin=0.2, wmax=1.0)
    assert conn.w._nnz() == N_IN * N_OUT
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        conn = MCC_SparseConnection(*_layers(), w=w, wmin=0.0, wmax=1.0)
    assert conn.w._nnz() == N_OUT


@pytest.mark.parametrize("rule", [M.MSTDP, M.MSTDPET, M.Rmax])
def test_a_rule_with_a_reward_is_refused_in_the_pipeline(rule):
    """``Updating`` gets no reward: the first step failed, whatever ``run`` was given."""
    target = SRM0Nodes(N_OUT, tc_decay=20.0, traces=True)
    weight = tf.Weight("w", FULL.clone(), learning_rule=rule, nu=(0.1, 0.1))
    with pytest.raises(ValueError, match=f"{rule.__name__}.*reward"):
        _network(weight, tf.Updating("u", weight), target=target)


# --- Saving and loading ---------------------------------------------------------------


@pytest.mark.parametrize("high", [0.5, torch.full((N_IN, N_OUT), 0.5)])
def test_a_file_holds_the_limits(high):
    """A network built with other limits goes on with those of the file, as the older
    classes do, and says so.
    """
    start = FULL.clamp(max=0.4)

    def build(high):
        weight = tf.Weight("w", start.clone(), range=[0.0, high], **PAIR)
        weight.nu = (0.0, 0.1)  # the weights rise
        return _network(weight)

    net, conn = build(high)
    _run(net)
    other, conn2 = build(1.0)
    with pytest.warns(UserWarning, match="'w'.* limits"):
        other.load_state_dict(net.state_dict())
    for n in (net, other):
        _run(n, steps=30, seed=2)
    assert conn.w.max() == 0.5
    assert torch.equal(conn.w, conn2.w)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        other.load_state_dict(net.state_dict())  # the same limits: nothing to say


def test_a_file_without_limits_leaves_them():
    """One of an earlier version, and one of a network that does not learn."""
    net, _ = _network(tf.Weight("w", FULL.clone(), range=[0.0, 0.99999], **PAIR))
    state = net.state_dict()
    fixed = _network(tf.Weight("w", FULL.clone()))[0].state_dict()
    learns, conn = _network(tf.Weight("w", FULL.clone(), range=[0.0, 1.0], **PAIR))
    older = {k: v for k, v in state.items() if not k.endswith((".low", ".high"))}
    assert len(older) == len(state) - 2
    learns.load_state_dict(older)
    assert (conn.wmin, conn.wmax) == (0.0, 1.0)
    learns.load_state_dict(fixed)
    assert (conn.wmin, conn.wmax) == (0.0, 1.0)


def test_signs_of_a_file_that_are_not_used_give_a_warning():
    signs = torch.ones(N_IN, 1).bool()
    signed = _network(tf.Weight("w", FULL.clone(), enforce_polarity=signs))[0]
    net, conn = _network(tf.Weight("w", FULL.clone()))
    with pytest.warns(UserWarning, match="'w'.*enforce_polarity"):
        net.load_state_dict(signed.state_dict())
    assert conn.pipeline[0].positive is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a file without signs says nothing
        net.load_state_dict(net.state_dict())


def test_loading_leaves_the_input_of_the_caller_alone():
    """The last step of the input is the state of its layer, and was written over."""
    net, _ = _network(tf.Weight("w", FULL.clone()))
    start = {k: v.clone() for k, v in net.state_dict().items()}
    data = torch.ones(5, 1, N_IN).bool()
    net.run({"a": data}, time=5)
    net.load_state_dict(start)
    assert data.all() and not net.layers["a"].s.any()


@needs_gpu
def test_a_network_loaded_to_the_gpu_takes_a_new_feature():
    net, conn = _network(tf.Weight("w", FULL.clone(), **PAIR))
    file = io.BytesIO()
    torch.save(net, file)
    file.seek(0)
    loaded = torch.load(file, map_location="cuda", weights_only=False)
    conn2 = loaded.connections["a", "b"]
    assert conn2.update_rule.nu.device.type == "cpu"  # reading it there costs no sync
    for n, c in ((net, conn), (loaded, conn2)):
        c.append_pipeline(tf.Intensity("i", FULL.clone()))
        _run(n)
    torch.testing.assert_close(conn2.w.cpu(), conn.w)


# --- Devices --------------------------------------------------------------------------


@needs_gpu
def test_a_feature_joins_a_connection_without_features_on_its_device():
    conn = _connect()
    conn.to("cuda")
    conn.append_pipeline(tf.Weight("w", FULL.clone()))
    assert conn.w.is_cuda


LAYERS = [
    cls
    for cls in vars(nodes).values()
    if isinstance(cls, type)
    and issubclass(cls, nodes.Nodes)
    and cls not in (nodes.Nodes, nodes.CSRMNodes)  # that one needs another input
]


@needs_gpu
@pytest.mark.parametrize("cls", LAYERS)
def test_a_layer_loaded_to_the_gpu_moves_back(cls):
    """A network saved whole, loaded with ``map_location`` and moved to the CPU goes on
    like the one that was saved.
    """
    net = Network()
    net.add_layer(cls(N_IN, traces=True), "a")
    x = 20 * _uniform(10, 1, N_IN)
    torch.manual_seed(0)
    net.run({"a": x}, time=10)
    file = io.BytesIO()
    torch.save(net, file)
    file.seek(0)
    loaded = torch.load(file, map_location="cuda", weights_only=False)
    loaded.to("cpu")
    for n in (net, loaded):
        torch.manual_seed(1)
        n.run({"a": x}, time=10)
    assert torch.equal(net.layers["a"].s, loaded.layers["a"].s)
    assert torch.equal(net.layers["a"].x, loaded.layers["a"].x)


@needs_gpu
@pytest.mark.parametrize(
    "cls", [tf.AdaptationBaseSynapsHistory, tf.AdaptationBaseOtherSynaps]
)
def test_adaptation_moves_with_the_network(cls):
    """The small network inside the feature moves too."""

    def run(device):
        ann = [_uniform(5, 3) - 0.5, _uniform(1, 5) - 0.5]
        feature = cls("adapt", _uniform(N_IN, N_OUT) - 0.5, ann_values=ann)
        net, conn = _network(tf.Weight("w", _uniform(N_IN, N_OUT)), feature)
        _run(net)
        net.to(device)
        _run(net, seed=2)
        return feature.mask.cpu(), conn.compute(net.layers["a"].s).cpu()

    for on_cpu, on_gpu in zip(run("cpu"), run("cuda"), strict=True):
        torch.testing.assert_close(on_gpu, on_cpu)


@needs_gpu
def test_a_network_monitor_without_a_length_records_on_the_gpu():
    def record(device):
        net, _ = _network(tf.Weight("w", FULL.clone()))
        net.to(device)
        net.add_monitor(NetworkMonitor(net, state_vars=("s", "w")), "m")
        _run(net)
        got = net.monitors["m"].get()
        return got["b"]["s"].cpu(), got["a", "b"]["w"].cpu()

    for on_cpu, on_gpu in zip(record("cpu"), record("cuda"), strict=True):
        assert len(on_cpu) == 10
        assert torch.equal(on_cpu, on_gpu)


@needs_gpu
@pytest.mark.parametrize("how", ["batch", "file"])
def test_a_csrm_layer_on_the_gpu(how):
    """It takes another batch size, and a file that was read to the CPU."""

    def build():
        return _network(tf.Weight("w", FULL.clone()), target=nodes.CSRMNodes(N_OUT))[0]

    net, moved = build(), build()
    _run(net)
    moved.to("cuda")
    if how == "batch":
        _run(net, batch=3, seed=2)
        _run(moved, batch=3, seed=2)
    else:
        moved.load_state_dict(net.state_dict())
        _run(net, seed=2)
        _run(moved, seed=2)
    torch.testing.assert_close(moved.layers["b"].v.cpu(), net.layers["b"].v)
