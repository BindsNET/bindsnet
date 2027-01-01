"""A network that ran in ``torch.inference_mode()`` can go on after it: every learning rule
on every connection shape, every layer, every feature, and the older classes too."""

import numpy as np
import pytest
import torch
from test_all_classes import (
    ADDITIVE,
    BATCH,
    FEATURE_PIPELINES,
    MCC_FUNCTIONS,
    MCC_RULE_CLASSES,
    MCC_RULE_NEEDS,
    MCC_RULES_WITH_SIGNAL,
    MCC_SPECS,
    NODE_CLASSES,
    REWARD_CLASSES,
    RULE_CLASSES,
    SHAPE_CLASSES,
    SRC_N,
    SUPPORTED,
    TGT_N,
    _build,
    _rand,
    _small_net,
    _spikes,
)

from bindsnet.network import Network, nodes, topology
from bindsnet.network.monitors import Monitor
from bindsnet.network.topology_features import Weight

LEARNING_SHAPES = sorted(k for k, s in MCC_SPECS.items() if SHAPE_CLASSES[s[0]].learns)
CASES = [
    pytest.param(rule, name, options, id="-".join([rule, name, *options]))
    for rule in sorted(MCC_RULE_CLASSES)
    for name in LEARNING_SHAPES
    if rule != "BTSP" or MCC_SPECS[name][0] != "Conv"  # it refuses them
    for options in (({}, {"zero_lag": True}) if rule in ("MSTDP", "MSTDPET") else ({},))
]
OLD_SHAPES = ("Connection", "Conv2dConnection", "LocalConnection2D")
OLD_CASES = [
    (rule, name)
    for rule in sorted(RULE_CLASSES)
    for name in OLD_SHAPES
    if name in SUPPORTED[rule]
]


def _run(net, spikes, reward=1.0, **trial):
    torch.manual_seed(1)  # some layers and features draw numbers
    net.run(inputs={"in": spikes}, time=len(spikes), reward=reward, **trial)


def _assert_same(a, b):
    a, b = a.state_dict(), b.state_dict()
    assert a.keys() == b.keys()
    for name in a:
        x, y = (t.to_dense() if t.is_sparse else t for t in (a[name], b[name]))
        assert torch.equal(x, y), name


def _go_in_and_out(build):
    """Two networks from ``build`` do the same, one of them now and then in that mode."""
    net, plain = build(), build()
    spikes = _spikes(net.layers["in"].shape)

    def both(inside, *actions):
        with torch.inference_mode(inside):
            for act in actions:
                act(net)
        for act in actions:
            act(plain)
        _assert_same(net, plain)

    # In the mode the spikes are made in it too, as an encoder there would make them.
    reset = Network.reset_state_variables
    first, second, third = (
        lambda n, x=x: _run(n, x.clone()) for x in spikes.split([3, 3, 4])
    )
    both(True, first)
    both(False, second)
    both(True, third)
    both(False, reset, first)  # straight after the mode
    one = spikes[:, :1]
    both(True, reset, lambda n: _run(n, one[:5].clone()))  # memories of another size
    both(False, lambda n: _run(n, one[5:]))
    saved = {k: v.clone() for k, v in plain.state_dict().items()}
    both(True, lambda n: n.load_state_dict({k: v.clone() for k, v in saved.items()}))
    both(False, lambda n: _run(n, one))


@pytest.mark.parametrize("rule, name, options", CASES)
def test_every_rule_on_every_shape(rule, name, options):
    """Weights, layers and the memory of the rule are the same, bit for bit, as in a network
    that never was in that mode.

    Caught ("Inplace update to inference tensor"): the run, the reset or the loading of a
    state done in that mode.
    """

    def build():
        _, src_shape, tgt_shape, kwargs = MCC_SPECS[name]
        torch.manual_seed(0)
        np.random.seed(0)  # the starting weights of MCC_LocalConnection
        net = Network(dt=1.0, batch_size=BATCH)
        trace = dict(traces=True, traces_additive=rule in ADDITIVE)
        src = nodes.Input(shape=src_shape, **trace)
        if rule == "Rmax":
            tgt = nodes.SRM0Nodes(shape=tgt_shape, **trace)
        else:
            tgt = nodes.LIFNodes(shape=tgt_shape, thresh=-60.0, **trace)
        net.add_layer(src, name="in")
        net.add_layer(tgt, name="out")
        needs, (low, high) = MCC_RULE_NEEDS.get(rule, ({}, (0.0, 1.0)))
        kwargs = {"nu": (1e-2, 1e-2), "wmin": low, "wmax": high, **needs, **kwargs}
        if rule in MCC_RULES_WITH_SIGNAL:
            kwargs["signal"] = tgt
        cls = MCC_RULE_CLASSES[rule]
        conn = MCC_FUNCTIONS[name](src, tgt, update_rule=cls, **kwargs)
        for option, value in options.items():
            assert hasattr(conn.update_rule, option)
            setattr(conn.update_rule, option, value)
        net.add_connection(conn, source="in", target="out")
        return net

    _go_in_and_out(build)


@pytest.mark.parametrize("rule, name", OLD_CASES)
def test_the_older_rules(rule, name):
    """Caught: the run done in that mode."""
    _go_in_and_out(lambda: _build(name, rule=RULE_CLASSES[rule])[0])


@pytest.mark.parametrize("name", sorted(set(MCC_SPECS) - set(LEARNING_SHAPES)))
def test_every_shape_that_does_not_learn(name):
    """The firing rates of max-pooling, for example.

    Caught: the run done in that mode.
    """

    def build():
        _, src_shape, tgt_shape, kwargs = MCC_SPECS[name]
        torch.manual_seed(0)
        net = Network(batch_size=BATCH)
        net.add_layer(nodes.Input(shape=src_shape), name="in")
        net.add_layer(nodes.LIFNodes(shape=tgt_shape, thresh=-60.0), name="out")
        conn = MCC_FUNCTIONS[name](*net.layers.values(), **kwargs)
        net.add_connection(conn, source="in", target="out")
        return net

    _go_in_and_out(build)


@pytest.mark.parametrize("name", sorted(NODE_CLASSES))
def test_every_layer(name):
    """Caught: the run done in that mode."""

    def build():
        torch.manual_seed(0)
        net = Network(batch_size=BATCH)
        # CSRMNodes cannot sum its input, in any mode: it is a window of steps.
        kinds = dict(traces=True, sum_input=name != "CSRMNodes")
        net.add_layer(nodes.Input(n=12, **kinds), name="in")
        net.add_layer(NODE_CLASSES[name](n=12, **kinds), name="out")
        w = 4 * torch.rand(12, 12)
        conn = topology.Connection(net.layers["in"], net.layers["out"], w=w)
        net.add_connection(conn, source="in", target="out")
        return net

    _go_in_and_out(build)


@pytest.mark.parametrize("name", sorted(FEATURE_PIPELINES))
def test_every_feature(name):
    """Caught: the run, or the loading of a state, done in that mode."""

    def build():
        torch.manual_seed(0)
        weight = Weight("w", _rand(SRC_N, TGT_N) * 4, norm=8.0)
        net = Network(batch_size=BATCH)
        src, tgt = nodes.Input(n=SRC_N, traces=True), nodes.LIFNodes(n=TGT_N)
        net.add_layer(src, name="in")
        net.add_layer(tgt, name="out")
        conn = topology.MulticompartmentConnection(
            source=src,
            target=tgt,
            device="cpu",
            pipeline=FEATURE_PIPELINES[name](weight),
        )
        net.add_connection(conn, source="in", target="out")
        return net

    _go_in_and_out(build)


@pytest.mark.parametrize("name", sorted(REWARD_CLASSES))
def test_a_reward_function_and_a_monitor(name):
    """What the reward function expects may be updated in that mode; a recording goes on
    over its border.

    Caught: the run done in that mode.
    """
    reward_fns, trial = [REWARD_CLASSES[name]] * 2, {}
    outcomes = [
        {"accumulated_reward": torch.tensor(r), "steps": 10} for r in (30.0, 20.0)
    ]
    if name == "StimulusRPE":  # it needs to know the stimuli
        reward_fns, trial = [make(n_stimuli=2) for make in reward_fns], {"stimulus": 1}
        outcomes = [{"reward": r, **trial} for r in (30.0, 20.0)]
    nets = [_small_net(reward_fn=reward_fn)[0] for reward_fn in reward_fns]
    spikes = _spikes((20,))
    for net in nets:
        net.add_monitor(Monitor(net.layers["out"], ["s", "v"]), name="m")
        with torch.inference_mode(net is nets[0]):
            _run(net, spikes[:5], **trial)
            net.reward_fn.update(**outcomes[0])
        _run(net, spikes[5:], **trial)
        net.reward_fn.update(**outcomes[1])
        _run(net, spikes, **trial)
    _assert_same(*nets)
    for var in ("s", "v"):
        a, b = (net.monitors["m"].get(var) for net in nets)
        assert torch.equal(a, b) and len(a) == 20


def test_a_reward_for_each_sample():
    """With it a convolution keeps a trace of ``MSTDPET`` for each sample, made at the first
    such step.

    Caught: the run done in that mode.
    """
    spikes = _spikes(MCC_SPECS["MCC_Conv1dConnection"][1])
    each = torch.tensor([1.0, -0.5]).view(BATCH, 1, 1, 1)
    _, src_shape, tgt_shape, kwargs = MCC_SPECS["MCC_Conv1dConnection"]
    nets = []
    for inside in (True, False):
        torch.manual_seed(0)
        net = Network(batch_size=BATCH)
        net.add_layer(nodes.Input(shape=src_shape, traces=True), name="in")
        net.add_layer(nodes.LIFNodes(shape=tgt_shape, traces=True), name="out")
        conn = MCC_FUNCTIONS["MCC_Conv1dConnection"](
            *net.layers.values(),
            update_rule=MCC_RULE_CLASSES["MSTDPET"],
            nu=1e-2,
            **kwargs,
        )
        net.add_connection(conn, source="in", target="out")
        with torch.inference_mode(inside):
            _run(net, spikes[:3], reward=each.clone())
        _run(net, spikes[3:], reward=each)
        assert len(conn.update_rule.eligibility_trace) == BATCH
        nets.append(net)
    _assert_same(*nets)


def test_every_tensor_stays_the_same_object():
    """So an optimizer, a view, or a place that is kept by its address stays right.

    Caught: the state copied after a run in that mode.
    """
    torch.manual_seed(0)
    net = Network(batch_size=BATCH)
    net.add_layer(nodes.Input(n=SRC_N, traces=True), name="in")
    net.add_layer(nodes.LIFNodes(n=TGT_N, traces=True, thresh=-60.0), name="out")
    w = _rand(SRC_N, TGT_N) * (torch.rand(SRC_N, TGT_N) > 0.5)
    conn = topology.MCC_SparseConnection(
        *net.layers.values(),
        w=w,
        update_rule=MCC_RULE_CLASSES["PostPre"],
        nu=(0.1, 0.1),
    )
    net.add_connection(conn, source="in", target="out")
    feature = conn.pipeline[0]
    value, places = feature.value, feature.stored
    v, trace = net.layers["out"].v, net.layers["in"].x
    before = value.to_dense().clone()
    with torch.inference_mode():
        _run(net, _spikes((SRC_N,)))
    _run(net, _spikes((SRC_N,)))
    assert feature.value is value and not torch.equal(value.to_dense(), before)
    assert all(a is b for a, b in zip(feature.stored, places))
    assert net.layers["out"].v is v and net.layers["in"].x is trace


@pytest.mark.parametrize("training", [False, True])
def test_no_gradients_in_that_mode(training):
    """Caught: ``torch.no_grad()`` left out."""
    net, conn = _small_net()
    conn.w.requires_grad_(training)
    net.learning = False
    with torch.inference_mode():
        _run(net, _spikes((20,)))
    assert not net.layers["out"].v.requires_grad


@pytest.mark.parametrize("made", ["all", "one layer"])
def test_a_network_that_is_made_in_that_mode(made):
    """It works there as before: outside it nothing may write into its own tensors.

    Caught: its run done outside that mode; only the weights asked where they were made.
    """
    spikes = _spikes((20,))
    plain, _ = _small_net()
    with torch.inference_mode(made == "all"):
        net, _ = _small_net()
    with torch.inference_mode():
        for n in (net, plain):
            if made == "one layer":
                n.add_layer(nodes.LIFNodes(n=3, traces=True), name="more")
            _run(n, spikes)
            n.reset_state_variables()
            _run(n, spikes)
            n.load_state_dict(n.state_dict())
    _assert_same(net, plain)


@pytest.mark.parametrize("moved", [False, True], ids=["", "moved"])
@pytest.mark.parametrize("new", [False, True], ids=["Connection", "MCC_Connection"])
def test_a_connection_that_is_made_in_that_mode(new, moved):
    """In a network that was made outside it. After a move outside the mode torch says that
    its weights were not made there, and still refuses to write into them.

    Caught: only the layers asked where they were made; the features not asked; a moved
    weight taken for one made outside.
    """
    net, _ = _small_net()
    make = topology.MCC_Connection if new else topology.Connection
    rule = (MCC_RULE_CLASSES if new else RULE_CLASSES)["PostPre"]
    layers = net.layers["in"], net.layers["out"]
    with torch.inference_mode():
        conn = make(*layers, w=_rand(20, 10), update_rule=rule, nu=(1e-2, 1e-2))
        net.add_connection(conn, source="in", target="out")
        assert (conn.pipeline[0].value if new else conn.w).is_inference()
    if moved:
        net.half().float()  # new tensors, as after a move to another device
    w = conn.pipeline[0].value if new else conn.w
    before = w.clone()
    with torch.inference_mode():
        _run(net, _spikes((20,)))
    assert not torch.equal(w, before)


def test_max_pooling_that_is_made_in_that_mode():
    """In a network that was made outside it: its counts are its only tensor.

    Caught: the shapes not asked where they were made.
    """
    outs = []
    for inside in (True, False):
        net = Network()
        net.add_layer(nodes.Input(shape=(1, 4, 4)), name="in")
        net.add_layer(nodes.LIFNodes(shape=(1, 2, 2), thresh=-60.0), name="out")
        with torch.inference_mode(inside):
            conn = topology.MCC_MaxPool2dConnection(
                *net.layers.values(), kernel_size=2, stride=2
            )
            net.add_connection(conn, source="in", target="out")
        with torch.inference_mode():
            net.run({"in": torch.ones(5, 1, 1, 4, 4)}, 5)
        outs.append(net)
    _assert_same(*outs)
    assert conn.topology.firing_rates.all()


def test_the_second_feature_is_made_in_that_mode():
    """Caught: only the first feature of a connection asked where it was made."""
    net = Network()
    net.add_layer(nodes.Input(n=SRC_N, traces=True), name="in")
    net.add_layer(nodes.LIFNodes(n=TGT_N, traces=True, thresh=-60.0), name="out")
    first = Weight("w", _rand(SRC_N, TGT_N))
    with torch.inference_mode():
        rule = MCC_RULE_CLASSES["PostPre"]
        w = _rand(SRC_N, TGT_N)
        second = Weight("w2", w, learning_rule=rule, nu=(1e-2, 1e-2))
        conn = topology.MulticompartmentConnection(
            *net.layers.values(), device="cpu", pipeline=[first, second]
        )
        net.add_connection(conn, source="in", target="out")
        before = second.value.clone()
        net.run({"in": _spikes((SRC_N,), 1)}, 10)
    assert not torch.equal(second.value, before)
