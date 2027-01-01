"""A learning rule that reads a layer at every step: ``signal=`` and ``signal_var=``.

Each run is compared with the same run under ``reward=``, or with
``shape_reference.py``, a loop over all synapses in double precision that shares no
code with the package. Each docstring names the deliberate wrong changes that its test
was seen to catch.
"""

import copy
import io
import re
from pathlib import Path

import pytest
import torch
from shape_reference import RuleReference, Synapses, conv, dense, local

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network, load
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense, Local
from bindsnet.network.topology import MulticompartmentConnection

RATE = 0.02
RULES = {"MSTDP": M.MSTDP, "MSTDPET": M.MSTDPET, "Rmax": M.Rmax}

# Source shape, target shape, the connection's shape and the same shape as a list of
# synapses. In the convolution several target neurons share a weight.
SHAPES = {
    "dense": ([7], [5], Dense, lambda: dense(7, 5)),
    "sparse": ([7], [5], Dense, lambda: dense(7, 5)),
    "local": (
        [2, 6],
        [2, 3],
        lambda: Local(kernel_size=2, stride=2, n_filters=2),
        lambda: local(2, [6], 2, [2], [2]),
    ),
    "conv": (
        [2, 6],
        [3, 5],
        lambda: Conv(2),
        lambda: conv(2, [6], 3, [2], [1], [0], [1]),
    ),
}
DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    ),
]


def _present(shape, size):
    """Which weights exist: about half of them where they are stored sparse."""
    g = torch.Generator().manual_seed(9)
    return (torch.rand(size, generator=g) < 0.5) | (shape != "sparse")


def _network(
    rule,
    shape="dense",
    batch=1,
    signal_n=None,
    source=None,
    nu=(RATE, 0.0),
    **options,
):
    """
    Layers "in" and "out" with one connection that learns by ``rule``, and with
    ``signal_n`` a layer "signal" that the rule reads.
    """
    n_in, n_out, topology, _ = SHAPES[shape]
    net = Network(dt=1.0, batch_size=batch)
    tc = {"tc_trace": 10.0} if rule is M.Rmax else {}
    net.add_layer(Input(shape=n_in, traces=True, traces_additive=True, **tc), "in")
    if rule is M.Rmax:
        out = SRM0Nodes(shape=n_out, tc_decay=10.0, thresh=-66.0, traces=True)
    else:
        out = LIFNodes(shape=n_out, thresh=-62.0, refrac=1, traces=True)
    net.add_layer(out, "out")
    if signal_n is not None:
        source = source or Input(n=signal_n)
        net.add_layer(source, "signal")
        options["signal"] = source
    topology = topology()
    topology.bind(net.layers["in"], net.layers["out"])
    size = topology.param_shape
    g = torch.Generator().manual_seed(1)
    w = (2.0 * torch.rand(size, generator=g) + 1.0) * _present(shape, size)
    weight = tf.Weight(
        "w",
        w,
        range=[-1e4, 1e4],
        learning_rule=rule,
        nu=nu,
        sparse=shape == "sparse",
        **options,
    )
    connection = MulticompartmentConnection(
        net.layers["in"], net.layers["out"], "cpu", [weight], topology=topology
    )
    net.add_connection(connection, "in", "out")
    return net


def _w(net):
    w = net.connections[("in", "out")].w
    return (w.to_dense() if w.is_sparse else w).detach().clone()


def _spikes(steps, shape="dense", batch=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(steps, batch, *SHAPES[shape][0], generator=g) < 0.4


def _numbers(steps, batch, n, seed=5):
    """One number per step, sample and neuron, of both signs and with some zeros."""
    g = torch.Generator().manual_seed(seed)
    x = 3.0 * torch.rand(steps, batch, n, generator=g) - 1.0
    return x * (torch.rand(steps, batch, n, generator=g) < 0.8)


def _run(net, x, signal=None, seed=3, **options):
    """``x`` and ``signal`` through the network, always with the same random numbers."""
    torch.manual_seed(seed)
    inputs = {"in": x} if signal is None else {"in": x, "signal": signal}
    net.run(inputs, time=len(x), **options)


# --- The same numbers as a reward -----------------------------------------------------


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rule", RULES)
def test_a_constant_signal_equals_a_constant_reward(rule, shape, batch):
    """A layer of one neuron that always holds 0.7 is the same as ``reward=0.7``.

    ``MSTDPET`` and one reward per sample: bit for bit. For the other two the number
    goes another way, and may round differently.

    Caught: only the spikes, or only the trace, of the target side multiplied; the mean
    of the batch read for every sample.
    """
    x = _spikes(60, shape, batch)
    signal = torch.full((60, batch, 1), 0.7)
    by_signal = _network(RULES[rule], shape, batch, 1)
    before = _w(by_signal)
    _run(by_signal, x, signal)
    rewards = [0.7, torch.full((batch, 1, 1), 0.7)]
    for reward in rewards:
        by_reward = _network(RULES[rule], shape, batch)
        _run(by_reward, x, reward=reward)
        if rule == "MSTDPET" and (batch == 1 or reward is not rewards[0]):
            assert torch.equal(_w(by_signal), _w(by_reward))
        else:
            torch.testing.assert_close(
                _w(by_signal), _w(by_reward), rtol=1e-6, atol=2e-5
            )
    assert (_w(by_signal) - before).abs().max() > 2e-2


# --- Another number at every step -----------------------------------------------------


def _each_synapse(synapses):
    """The same synapses, each with a weight of its own."""
    n = len(synapses.weight)
    return Synapses(
        synapses.source,
        synapses.target,
        torch.arange(n),
        synapses.n_source,
        synapses.n_target,
        (n,),
    )


CASES = [
    (rule, shape, n)
    for rule in RULES
    for shape in SHAPES
    for n in ("one neuron", "one per target neuron")
    if not (shape == "conv" and rule != "MSTDP" and n != "one neuron")  # refused
]


@pytest.mark.parametrize(
    "option", [{}, {"reduction": torch.mean}, {"average_update": 1}]
)
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule, shape, n", CASES)
def test_signal_of_every_step_against_the_reference(rule, shape, n, batch, option):
    """The change at every synapse is the signal of this step, of its sample and of its
    target neuron, times the change for a reward of 1. The reference gives each synapse
    a weight of its own, and then adds up those that share one.

    Caught: the signal of the first sample used for all; of the neuron with the number
    of the source, on a sparse weight; of the neurons in reverse; its size without its
    sign.
    """
    if rule == "Rmax" and "average_update" in option:
        pytest.skip("Rmax has no averaging")
    *_, n_out, _, synapses = SHAPES[shape]
    synapses = synapses()
    n_target = synapses.n_target
    n = 1 if n == "one neuron" else n_target
    net = _network(RULES[rule], shape, batch, n, **option)
    w0 = _w(net).double()
    stored = _present(shape, synapses.param_shape)
    each = _each_synapse(synapses)
    reference = RuleReference(
        each,
        torch.zeros(each.param_shape),
        rule,
        (RATE, 0.0),
        reduction="mean" if "reduction" in option else "sum",
    )
    x, signal = _spikes(40, shape, batch), _numbers(40, batch, n)
    source, target = net.layers["in"], net.layers["out"]
    for t in range(len(x)):
        delivered = source.x.clone()  # the trace of the spikes that arrive now
        _run(net, x[t : t + 1], signal[t : t + 1], seed=t)
        per_target = signal[t].expand(batch, n_target)
        change = reference.step(
            source.s,
            target.s,
            delivered if rule == "Rmax" else source.x,
            target.x,
            reward=per_target[:, synapses.target],
            p_post=target.s_prob if rule == "Rmax" else None,
        )
        want = torch.zeros(w0.numel(), dtype=torch.float64)
        want.index_add_(0, synapses.weight, change)
        want = w0 + want.view(w0.shape) * stored
        torch.testing.assert_close(
            _w(net).double(), want, rtol=1e-6, atol=2e-5, msg=lambda m: f"{t}: {m}"
        )
    assert (_w(net) - w0).abs().max() > 2e-3  # 100 times the tolerance


@pytest.mark.parametrize("rule", RULES)
def test_the_signal_acts_at_its_own_step(rule):
    """A signal that is 0 but for step 20 changes the weights at step 20 only.

    Caught: the signal of the step before.
    """
    net = _network(RULES[rule], signal_n=1)
    x, signal = _spikes(30), torch.zeros(30, 1, 1)
    signal[20] = 1.0
    changed = []
    for t in range(30):
        before = _w(net)
        _run(net, x[t : t + 1], signal[t : t + 1], seed=t)
        if not torch.equal(_w(net), before):
            changed.append(t)
    assert changed == [20]


@pytest.mark.parametrize("var", ["s", "x", "v"])
def test_the_variable_that_is_read(var):
    """Spikes, trace or voltage of a layer that is driven inside the network.

    Caught: the spikes read whatever ``signal_var`` says; the value of the first step
    kept.
    """
    layer = LIFNodes(n=5, traces=True, traces_additive=True, tc_trace=30.0)
    net = _network(M.MSTDP, signal_n=5, source=layer, signal_var=var)
    twin = _network(M.MSTDP)
    twin.connections[("in", "out")].w = _w(net)
    x = _spikes(40)
    drive = 40.0 * torch.rand(40, 1, 5, generator=torch.Generator().manual_seed(2))
    spiked = False
    for t in range(40):
        _run(net, x[t : t + 1], drive[t : t + 1], seed=t)
        now = getattr(layer, var).float()
        spiked = spiked or bool(layer.s.any())
        _run(twin, x[t : t + 1], seed=t, reward=now.view(1, 1, 5).clone())
        torch.testing.assert_close(_w(net), _w(twin), rtol=1e-6, atol=1e-4)
    assert spiked and not torch.equal(_w(net), _w(_network(M.MSTDP)))


# --- What fits ------------------------------------------------------------------------


def test_what_a_signal_may_be():
    """Whatever cannot work is refused when the connection is built.

    Caught: each of these checks left out; the size of the source layer accepted.
    """

    def build(rule=M.MSTDP, shape="dense", n=1, **options):
        return _network(rule, shape, signal_n=n, **options)

    for rule in RULES.values():
        for n in (1, 5):
            build(rule, n=n)
        for n in (2, 7, 35):  # 7 is the size of the source layer
            with pytest.raises(ValueError, match="1 neuron or 5"):
                build(rule, n=n)
        with pytest.raises(TypeError, match="signal takes a layer"):
            _network(rule, signal="signal")
        with pytest.raises(TypeError, match="signal takes a layer"):
            _network(rule, signal=torch.ones(1))
        with pytest.raises(ValueError, match="signal_var.*without a signal"):
            _network(rule, signal_var="x")
        with pytest.raises(ValueError, match="'x'.*traces=True"):
            build(rule, signal_var="x")
        for var in ("v", "S", "shape", "n"):
            with pytest.raises(ValueError, match=f"no variable '{var}'"):
                build(rule, signal_var=var)

    # Neurons of a convolution share weights, and so a trace of the eligibility.
    build(M.MSTDP, "conv", 15)
    for rule in (M.MSTDPET, M.Rmax):
        build(rule, "conv", 1)
        with pytest.raises(ValueError, match="share"):
            build(rule, "conv", 15)


@pytest.mark.parametrize("rule", [M.WeightDependentPostPre, M.Hebbian, M.DiehlAndCook])
def test_a_rule_that_would_not_read_the_signal_refuses_it(rule):
    """``Hebbian`` and the like would drop it without a word.

    Caught: no such check.
    """
    with pytest.raises(TypeError, match=f"{rule.__name__} does not read a signal"):
        _network(rule, signal_n=1)


@pytest.mark.parametrize("rule", RULES)
def test_a_layer_outside_the_network(rule):
    """A layer that no network runs would hold its first value for ever.

    Caught: no check of ``dt``; no check of the number of samples.
    """
    forgotten = _network(RULES[rule], signal=Input(n=1))
    with pytest.raises(RuntimeError, match="add the signal layer to the network"):
        _run(forgotten, _spikes(2))

    other = Network(batch_size=2)
    layer = Input(n=1)
    other.add_layer(layer, "signal")
    net = _network(RULES[rule], batch=3, signal=layer)
    with pytest.raises(ValueError, match="2 samples.*3"):
        _run(net, _spikes(2, batch=3))


def test_one_signal_for_the_whole_batch():
    """An input without a batch, ``[time, 1]``, holds for every sample.

    Caught: one row for three samples refused.
    """
    x, signal = _spikes(30, batch=3), _numbers(30, 1, 1)
    for rule in RULES.values():
        one, each = (_network(rule, batch=3, signal_n=1) for _ in range(2))
        _run(one, x, signal[:, 0])
        _run(each, x, signal.expand(30, 3, 1))
        torch.testing.assert_close(_w(one), _w(each), rtol=1e-6, atol=2e-5)


# --- Next to a reward -----------------------------------------------------------------


@pytest.mark.parametrize("rule", RULES)
def test_a_signal_next_to_a_reward(rule):
    """``Network.run`` hands ``reward=`` to every rule. One with a signal reads only the
    signal, and needs no reward; another in the same network still gets the reward.

    Caught: the reward read when there is one.
    """
    x, signal = _spikes(40), _numbers(40, 1, 1)
    alone = _network(RULES[rule], signal_n=1)
    _run(alone, x, signal)

    both = _network(RULES[rule], signal_n=1)
    both.add_layer(LIFNodes(n=5, thresh=-62.0, refrac=1, traces=True), "other")
    weight = tf.Weight(
        "w", _w(_network(M.MSTDP)), learning_rule=M.MSTDP, nu=(RATE, 0.0)
    )
    second = MulticompartmentConnection(
        both.layers["in"], both.layers["other"], "cpu", [weight]
    )
    both.add_connection(second, "in", "other")
    _run(both, x, signal, reward=0.5)
    assert torch.equal(_w(both), _w(alone))

    by_reward = _network(M.MSTDP)
    _run(by_reward, x, reward=0.5)
    assert torch.equal(second.w, by_reward.connections[("in", "out")].w)


# --- The link to the layer ------------------------------------------------------------


def _saved(net):
    file = io.BytesIO()
    torch.save(net, file)
    file.seek(0)
    return torch.load(file, weights_only=False)


def _saved_by_name(net, folder):
    net.save(str(folder / "net.pt"))
    return load(str(folder / "net.pt"))


WAYS = {
    "clone": lambda net, _: net.clone(),
    "deepcopy": lambda net, _: copy.deepcopy(net),
    "torch.save": lambda net, _: _saved(net),
    "Network.save": _saved_by_name,
    "to": lambda net, _: net.to("cpu"),
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("rule", RULES)
def test_a_copy_reads_its_own_layer(rule, way, tmp_path):
    """After a copy or a move the rule reads the signal layer of its own network, and a
    run goes on as if nothing had happened.

    Caught: the link left out of a file; a copy of the layer kept in the rule.
    """
    x, signal = _spikes(60), _numbers(60, 1, 5)
    layer = Input(n=5, traces=True, traces_additive=True, tc_trace=15.0)
    options = {"signal_n": 5, "signal_var": "x"}
    net = _network(RULES[rule], source=layer, **options)
    _run(net, x[:30], signal[:30])
    copied = WAYS[way](net, tmp_path)
    of_rule = copied.connections[("in", "out")].update_rule.signal
    assert of_rule is copied.layers["signal"]
    assert (of_rule is layer) == (way == "to")

    whole = _network(
        RULES[rule],
        source=Input(n=5, traces=True, traces_additive=True, tc_trace=15.0),
        **options,
    )
    _run(whole, x[:30], signal[:30])
    _run(whole, x[30:], signal[30:])
    _run(copied, x[30:], signal[30:])
    assert torch.equal(_w(copied), _w(whole))
    assert not torch.equal(_w(copied), _w(_network(RULES[rule])))


@pytest.mark.parametrize("rule", RULES)
def test_a_run_goes_on_from_a_state_dict(rule):
    """Loaded into a network that is built anew, a saved state gives the run that was
    not interrupted: the trace of the signal layer is in the file.

    Caught: the signal of the step before, which no file holds.
    """

    def build():
        layer = Input(n=1, traces=True, traces_additive=True, tc_trace=50.0)
        return _network(RULES[rule], signal_n=1, source=layer, signal_var="x")

    x, signal = _spikes(60), torch.zeros(60, 1, 1)
    signal[::7] = 1.0
    net = build()
    _run(net, x[:30], signal[:30])
    fresh = build()
    fresh.load_state_dict(net.state_dict())
    for each in (net, fresh):
        _run(each, x[30:], signal[30:])
    assert torch.equal(_w(net), _w(fresh))


@pytest.mark.parametrize("rule", RULES)
def test_reset_and_another_batch_size(rule):
    """Neither parts the rule from its layer, and nothing is left of the run before.

    Caught: a reset that parts the rule from the layer; a copy of the layer kept in the
    rule.
    """
    layer = Input(n=1, traces=True, traces_additive=True, tc_trace=50.0)
    net = _network(RULES[rule], signal_n=1, source=layer, signal_var="x")
    start = _w(net)
    _run(net, _spikes(20), _numbers(20, 1, 1))
    for batch in (1, 3):
        net.reset_state_variables()
        net.connections[("in", "out")].w = start
        fresh = _network(
            RULES[rule],
            signal_n=1,
            source=Input(n=1, traces=True, traces_additive=True, tc_trace=50.0),
            signal_var="x",
        )
        for each in (net, fresh):
            _run(each, _spikes(20, batch=batch), _numbers(20, batch, 1))
        assert net.connections[("in", "out")].update_rule.signal is layer
        assert torch.equal(_w(net), _w(fresh))
        assert not torch.equal(_w(net), start)


@pytest.mark.parametrize("n", [1, 5])
@pytest.mark.parametrize("shape", ["dense", "sparse"])
@pytest.mark.parametrize("rule", ["MSTDP", "MSTDPET"])
@pytest.mark.parametrize("device", DEVICES)
def test_the_signal_moves_with_the_network(device, rule, shape, n):
    """On a GPU the run gives the same weights as on the CPU."""
    x, signal = _spikes(30, shape, 2), _numbers(30, 2, n)
    here = _network(RULES[rule], shape, 2, n)
    there = _network(RULES[rule], shape, 2, n)
    _run(here, x, signal)
    there.to(device)
    _run(there, x.to(device), signal.to(device))
    assert there.layers["signal"].s.device.type == device
    torch.testing.assert_close(_w(there).cpu(), _w(here), rtol=1e-5, atol=1e-4)


# --- A rule of your own ---------------------------------------------------------------


class GatedPre(M.MCC_LearningRule):
    """``dw = nu[0] * s_pre * x_post * signal``."""

    def update(self, **kwargs):
        c = self.connection
        self.seen = self.read_signal()
        self.add(c.pre("s"), c.post("x") * self.seen, self.nu[0], 1.0)
        super().update(**kwargs)


@pytest.mark.parametrize("n", ["one neuron", "one per target neuron"])
@pytest.mark.parametrize("shape", ["dense", "local", "conv"])
def test_a_rule_of_your_own_reads_a_signal(shape, n):
    """``read_signal`` gives float numbers that multiply what ``connection.post`` gives,
    on every shape.

    Caught: ``True`` and ``False`` given as they are; the signal of the first sample
    used for all.
    """
    synapses = SHAPES[shape][3]()
    n = 1 if n == "one neuron" else synapses.n_target
    net = _network(GatedPre, shape, 2, n)
    x, signal = _spikes(20, shape, 2), _numbers(20, 2, n)
    w = _w(net).double()
    for t in range(20):
        _run(net, x[t : t + 1], signal[t : t + 1], seed=t)
        rule = net.connections[("in", "out")].update_rule
        assert rule.seen.dtype == torch.float32
        torch.testing.assert_close(rule.seen.flatten(1), signal[t])
        post = net.layers["out"].x.flatten(1) * signal[t]
        w = w + RATE * synapses.corr(net.layers["in"].s, post).sum(0)
        torch.testing.assert_close(_w(net).double(), w, rtol=0, atol=2e-5)
    # The signal of spikes, which are True or False, is a number too.
    spikes = _network(GatedPre, shape, 2, n, source=LIFNodes(n=n))
    _run(spikes, x, signal)
    assert spikes.connections[("in", "out")].update_rule.seen.dtype == torch.float32


def test_a_rule_of_your_own_without_a_signal():
    """A rule that asks for a signal it was not given says so."""
    with pytest.raises(RuntimeError, match="GatedPre.*signal="):
        _run(_network(GatedPre), _spikes(1))


# --- The example of the README --------------------------------------------------------


README = Path(M.__file__).with_name("README.md")


def test_the_example_of_the_readme():
    """It runs as it is printed, and the reward changes the weights at step 300 only.

    Caught: the signal of the step before.
    """
    text = README.read_text().split("## A layer in place of the reward")[1]
    code = re.search(r"```python\n(.*?)```", text, re.S).group(1)
    code, run = code.rsplit("network.run(", 1)
    assert run.strip() == '{"X": spikes, "reward": rewards}, time=500)'
    torch.manual_seed(0)
    names = {}
    exec(code, names)
    net, changed = names["network"], []
    for t in range(500):
        before = names["connection"].w.clone()
        net.run({k: names[v][t : t + 1] for k, v in RUN.items()}, time=1)
        if not torch.equal(names["connection"].w, before):
            changed.append(t)
    assert changed == [300]


RUN = {"X": "spikes", "reward": "rewards"}


def test_a_reward_that_arrives_late():
    """Activity of the first 100 steps is rewarded at step 300 of 500. The trace of the
    eligibility bridges the delay.

    Caught: a copy of the layer kept in the rule.
    """
    x = _spikes(500)
    x[100:] = False  # only the first 100 steps drive the target
    signal = torch.zeros(500, 1, 1)
    signal[300] = 1.0
    late = _network(M.MSTDPET, signal_n=1, tc_e_trace=200.0)
    before = _w(late)
    _run(late, x[:300], signal[:300])
    assert torch.equal(_w(late), before)
    _run(late, x[300:], signal[300:])
    assert (_w(late) - before).abs().max() > 1e-4
    never = _network(M.MSTDPET, signal_n=1, tc_e_trace=200.0)
    _run(never, x, 0.0 * signal)
    assert torch.equal(_w(never), before)


# --- The right layer, or a word about it ---------------------------------------------


def _signal_feature(signal, rule=M.MSTDP):
    options = {"learning_rule": rule, "nu": (RATE, 0.0), "signal": signal}
    return tf.Weight("w", torch.ones(7, 5), range=[-1e4, 1e4], **options)


@pytest.mark.parametrize("copied", [copy.copy, copy.deepcopy])
def test_a_copy_of_a_feature_reads_the_same_layer(copied):
    """A feature that is copied before it is in a connection, to give a few connections
    the same options, still names the layer of the network.

    Caught: the layer copied with the feature, which no network runs; the link kept to
    the old layer when both are copied.
    """
    layer = Input(n=1)
    first = _signal_feature(layer)
    for feature in (first, copied(first)):
        ends = Input(n=7, traces=True), LIFNodes(n=5, traces=True)
        conn = MulticompartmentConnection(*ends, "cpu", [feature])
        assert conn.update_rule.signal is layer
    # Together with its layer the feature goes to the copy of the layer.
    layer, feature = copy.deepcopy((layer, _signal_feature(layer)))
    assert feature.kwargs["signal"] is layer


@pytest.mark.parametrize("how", ["deleted", "replaced", "of another network"])
def test_a_layer_that_the_network_does_not_run(how):
    """The rule would go on with what the layer held last.

    Caught: no warning in ``run``, or none from ``add_layer``.
    """
    x, signal = _spikes(5), torch.ones(5, 1, 1)
    if how == "of another network":
        other, layer = Network(), Input(n=1)
        other.add_layer(layer, "signal")
        net, inputs = _network(M.MSTDP, signal=layer), {"in": x}
    else:
        net, inputs = _network(M.MSTDP, signal_n=1), {"in": x, "signal": signal}
        net.run(inputs, time=5)  # without a warning
        if how == "deleted":
            del net.layers["signal"]
            inputs = {"in": x}
        else:
            with pytest.warns(UserWarning, match=r"\('in', 'out'\).*keep it"):
                net.add_layer(Input(n=1), "signal")
    with pytest.warns(UserWarning, match="reads a signal layer .* not in this network"):
        net.run(inputs, time=5)


@pytest.mark.parametrize("rule", RULES)
def test_a_signal_given_later(rule):
    """``rule.signal = layer`` is checked like the option and acts like it; None goes
    back to the reward.

    Caught: the form of the first layer kept; a layer of a wrong size taken; None
    refused.
    """
    x, one = _spikes(30, batch=5), _numbers(30, 5, 1)
    built = _network(RULES[rule], batch=5, signal_n=1)
    _run(built, x, one)
    for before in (None, 5):
        net = _network(RULES[rule], batch=5, signal_n=before)
        if before is not None:
            net.connections[("in", "out")].update_rule.signal = None
            del net.layers["signal"]
        layer = net.add_layer(Input(n=1), "signal")
        net.connections[("in", "out")].update_rule.signal = layer
        _run(net, x, one)
        assert torch.equal(_w(net), _w(built))
    of_rule = built.connections[("in", "out")].update_rule
    for wrong, error in ((Input(n=2), ValueError), ("signal", TypeError)):
        with pytest.raises(error, match="signal takes a layer"):
            of_rule.signal = wrong
    of_rule.signal = None
    with pytest.raises(ValueError, match="learns from a reward"):
        _run(built, x, one)
    if rule != "MSTDP":
        conv = _network(RULES[rule], "conv", signal_n=1)
        with pytest.raises(ValueError, match="share"):
            conv.connections[("in", "out")].update_rule.signal = Input(n=15)


def test_a_subclass_that_would_not_read_the_signal():
    """A subclass of ``Hebbian`` with its own name is still ``Hebbian``.

    Caught: only the module of the class looked at, not that of its ``update``.
    """

    class Mine(M.Hebbian):
        pass

    with pytest.raises(TypeError, match="Mine does not read a signal"):
        _network(Mine, signal_n=1)

    class Reads(M.Hebbian):
        def update(self, **kwargs):
            self.seen = self.read_signal()
            super().update(**kwargs)

    net = _network(Reads, signal_n=1)
    _run(net, _spikes(2), torch.ones(2, 1, 1))
    assert net.connections[("in", "out")].update_rule.seen.item() == 1.0


@pytest.mark.parametrize("var", ["thresh", "tc_decay", "dt"])
def test_a_setting_is_no_variable(var):
    """One number for the whole layer is not what it holds at a step.

    Caught: every tensor of the layer accepted.
    """
    with pytest.raises(ValueError, match=f"no variable '{var}'"):
        _network(M.MSTDP, signal_n=1, source=LIFNodes(n=1), signal_var=var)


@pytest.mark.parametrize("size", [1000.0, -1000.0])
def test_a_large_signal_keeps_its_digits(size):
    """Every neuron spikes at every step, so the two parts of the change cancel, also
    when they are multiplied by 1,000. They have to meet before they meet the weight.

    Caught: the two parts added to the weights one after the other, for every signal and
    only for one below 0.
    """
    errors = []
    for way in ("signal", "reward"):
        net = _network(M.MSTDP, batch=16, signal_n=1 if way == "signal" else None)
        net.connections[("in", "out")].source.traces_additive = True
        start, ones = _w(net), torch.ones(200, 16, 7)
        inputs, options = {"in": ones}, {"clamp": {"out": torch.ones(5).bool()}}
        if way == "signal":
            inputs["signal"] = torch.full((200, 16, 1), size)
        else:
            options["reward"] = torch.full((16, 1, 1), size)
        net.run(inputs, time=200, **options)
        errors.append(float((_w(net) - start).abs().max()))
    assert errors[0] <= 2 * errors[1] + 1e-6, errors
