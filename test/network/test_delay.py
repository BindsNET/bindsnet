"""``Delay``: spikes that arrive a set time after they were fired, with learning rules that
act on the arrivals (Izhikevich 2006, *Neural Comput.* 18:245, Fig. 2 and Sect. A.3).

It is compared with the example of the paper's Fig. 2, with a loop over single spikes, and
with networks whose input was moved by hand. Each docstring names the deliberate wrong
changes that its test was seen to catch.
"""

import copy
import io

import numpy as np
import pytest
import torch
from test_all_classes import MCC_FUNCTIONS, MCC_SPECS, SHAPE_CLASSES

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes, SRM0Nodes

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
SOURCE, TARGET = (2, 3), (4,)
W = torch.rand(6, 4, generator=torch.Generator().manual_seed(5)) - 0.3
MIXED = torch.tensor([[0.0, 1.0, 2.0], [7.0, 3.0, 3.0]])  # ms, one per source neuron
RULES = [
    M.PostPre,
    M.Hebbian,
    M.WeightDependentPostPre,
    M.DiehlAndCook,
    M.MSTDP,
    M.MSTDPET,
    M.Rmax,
]
LEARNING = [n for n, s in MCC_SPECS.items() if SHAPE_CLASSES[s[0]].learns]


def random_spikes(steps, batch, shape, p=0.2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(steps, batch, *shape, generator=g) < p


def moved(spikes, delay, dt=1.0):
    """The spikes of ``[time, batch, *source]`` as they arrive, one spike at a time."""
    out = torch.zeros_like(spikes)
    delay = torch.as_tensor(delay).expand(spikes.shape[2:])
    for t, b, *neuron in spikes.nonzero().tolist():
        late = t + round(float(delay[tuple(neuron)]) / dt)
        if late < len(spikes):
            out[(late, b, *neuron)] = True
    return out


def network(delay=None, batch=2, dt=1.0, rule=None, additive=False, **options):
    """6 input neurons to 4 neurons, with a record of what arrives and of the weights."""
    net = Network(dt=dt, batch_size=batch)
    traces = dict(traces=True, traces_additive=additive or rule is M.Rmax)
    net.add_layer(Input(shape=SOURCE, tc_trace=10.0, **traces), "in")
    if rule is M.Rmax:
        out = SRM0Nodes(shape=TARGET, tc_decay=10.0, **traces)
    else:
        out = LIFNodes(shape=TARGET, thresh=-64.5, refrac=0, **traces)
    net.add_layer(out, "out")
    if rule is not None:
        options = {"nu": (0.01, 0.02), "range": [-2.0, 2.0], **options}
    weight = tf.Weight("w", W.clone(), learning_rule=rule, **options)
    features = [weight] if delay is None else [tf.Delay("d", *delay), weight]
    conn = T.MulticompartmentConnection(
        *net.layers.values(), "cpu", features, traces=True
    )
    net.add_connection(conn)
    net.add_monitor(Monitor(conn, ["activity"]), "arrived")
    net.add_monitor(Monitor(net.layers["out"], ["s"]), "spikes")
    return net


def connection(net):
    return net.connections[("in", "out")]


def run(net, spikes, **options):
    net.run({"in": spikes.clone()}, time=len(spikes) * net.dt, **options)
    return net.monitors["arrived"].get("activity")


# --------------------------------------------------------------------------- #
# Arrival                                                                     #
# --------------------------------------------------------------------------- #


def test_figure_2():
    """Neurons b, c, d reach a after 1, 5 and 9 ms, and e after 8, 5 and 1 ms. Fired in the
    order d, c, b at 0, 4, 8 ms, they all reach a at 9 ms; in the order b, c, d at 0, 3, 7
    ms, they all reach e at 8 ms. ``Network.run`` takes 1 ms of each way.

    Caught: a delay one step too long or too short; the delays in the reverse order.
    """
    to_a, to_e = torch.tensor([1.0, 5.0, 9.0]), torch.tensor([8.0, 5.0, 1.0])
    fired = {"a": (8, 4, 0), "e": (0, 3, 7)}  # of b, c, d
    for order, (a, e) in {"a": ([9], None), "e": (None, [8])}.items():
        net = Network()
        net.add_layer(Input(3), "bcd")
        for name, way in (("a", to_a), ("e", to_e)):
            net.add_layer(LIFNodes(1), name)
            conn = T.MulticompartmentConnection(
                net.layers["bcd"],
                net.layers[name],
                "cpu",
                [tf.Delay("d", way - 1), tf.Weight("w", torch.ones(3, 1))],
                traces=True,
            )
            net.add_connection(conn)
            net.add_monitor(Monitor(conn, ["activity"]), name)
        spikes = torch.zeros(20, 1, 3, dtype=torch.bool)
        for neuron, t in enumerate(fired[order]):
            spikes[t, 0, neuron] = True
        net.run({"bcd": spikes}, time=20)
        for name, together in (("a", a), ("e", e)):
            arrived = net.monitors[name].get("activity").flatten()
            assert arrived.sum() == 3
            if together:
                assert (arrived == 3).nonzero().flatten().tolist() == together
            else:
                assert arrived.max() == 1


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("delay", [(3.0,), (MIXED,), (MIXED, 11.0)], ids=str)
def test_every_spike_arrives_once(delay, dt, one_step):
    """Caught: the delay counted in steps and not in ms; samples mixed; a buffer that is
    one step too short; ``one_step`` left out of the way."""
    spikes = random_spikes(60, 2, SOURCE)
    given = run(network(delay, dt=dt), spikes, one_step=one_step)
    late = moved(spikes, delay[0], dt)
    if not one_step:
        late = torch.cat((torch.zeros_like(late[:1]), late[:-1]))
    torch.testing.assert_close(given, late.flatten(2).float() @ W)


def test_rounding():
    """Caught: delays cut off and not rounded."""
    for ms, steps in ((2.4, 2), (2.6, 3), (0.3, 0)):
        net = network((ms, 5.0))
        run(net, random_spikes(3, 2, SOURCE))
        assert connection(net).pipeline[0]._steps()[0] == steps


# --------------------------------------------------------------------------- #
# Learning                                                                    #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("delay", [(0.0,), (0.0, 6.0)], ids=["0", "0 of 6"])
@pytest.mark.parametrize("name", LEARNING)
def test_a_delay_of_0_changes_nothing(name, delay, batch):
    """On every shape: the spikes, voltages and weights of a network without the feature,
    bit for bit, also when the buffer is in use.

    Caught: rules that read the step before.
    """
    _, source, target, options = MCC_SPECS[name]
    runs = []
    for features in ([], [tf.Delay("d", *delay)]):
        torch.manual_seed(0)
        np.random.seed(0)  # the starting weights of MCC_LocalConnection
        net = Network(batch_size=batch)
        net.add_layer(Input(shape=source, traces=True), "in")
        net.add_layer(LIFNodes(shape=target, traces=True, thresh=-60.0), "out")
        given = {"nu": (1e-2, 1e-2), "wmin": 0.0, "wmax": 1.0, **options}
        conn = MCC_FUNCTIONS[name](
            net.layers["in"], net.layers["out"], update_rule=M.PostPre, **given
        )
        for feature in features:
            conn.append_pipeline(feature)
        net.add_connection(conn)
        net.add_monitor(Monitor(net.layers["out"], ["s", "v"]), "out")
        start = conn.w.to_dense().clone()
        net.run({"in": random_spikes(60, batch, source, p=0.4)}, time=60)
        monitor = net.monitors["out"]
        runs.append((monitor.get("s"), monitor.get("v"), conn.w.to_dense()))
    for plain, delayed in zip(*runs, strict=True):
        assert torch.equal(plain, delayed)
    assert runs[0][0].any() and not torch.equal(start, runs[0][2])


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("delay", [4.0, MIXED], ids=["one", "each"])
@pytest.mark.parametrize("rule", RULES)
def test_rules_act_on_arrivals(rule, delay, additive, one_step):
    """A network with a delay gives the output spikes and the weights of one without, whose
    input was moved by the delay by hand. That is Sect. A.3 of the paper, for every rule.

    Caught: a rule that reads the plain spikes, the plain trace, or the plain delivered
    trace; the trace kept one step apart from the spikes; no copy of the trace.
    """
    spikes, results = random_spikes(80, 2, SOURCE), []
    for given, d in ((moved(spikes, delay), None), (spikes, (delay,))):
        torch.manual_seed(1)  # SRM0Nodes draw their spikes
        net = network(d, rule=rule, additive=additive)
        activity = run(net, given, one_step=one_step, reward=0.7)
        results.append((net.monitors["spikes"].get("s"), activity, connection(net).w))
    for by_hand, delayed in zip(*results, strict=True):
        torch.testing.assert_close(by_hand, delayed, rtol=1e-6, atol=1e-6)
    assert not torch.allclose(results[1][2], W, atol=1e-3)


def test_learning_switched_off_and_on():
    """While learning is off the spikes go on, so a rule finds them when it is on again.

    Caught: spikes kept for the rules only while they learn.
    """
    spikes, weights = random_spikes(60, 2, SOURCE), []
    for given, d in ((moved(spikes, MIXED), None), (spikes, (MIXED,))):
        net = network(d, rule=M.PostPre)
        for part, learning in zip(given.split(20), (True, False, True)):
            net.learning = learning
            run(net, part)
        weights.append(connection(net).w.clone())
    torch.testing.assert_close(*weights, rtol=1e-6, atol=1e-6)


def test_what_a_rule_of_your_own_may_read():
    """Caught: another variable given as it is now, without a word."""

    class Reads(M.MCC_LearningRule):
        def update(self, **kwargs):
            self.connection.pre("summed")

    net = network((2.0,), rule=Reads)
    net.layers["in"].sum_input, net.layers["in"].summed = True, torch.zeros(2, *SOURCE)
    with pytest.raises(NotImplementedError, match="summed"):
        run(net, random_spikes(3, 2, SOURCE))
    with pytest.raises(RuntimeError, match="kept nothing"):
        net = network((2.0,))
        run(net, random_spikes(3, 2, SOURCE))
        connection(net).pre("s")


def test_rmax_does_not_warn(recwarn):
    """Its trace of delivered spikes is delayed too, so it follows the gradient.

    Caught: the warning that ``ShortTermPlasticity`` gives.
    """
    network((2.0,), rule=M.Rmax)
    assert not [w for w in recwarn if "gradient" in str(w.message)]


# --------------------------------------------------------------------------- #
# State                                                                       #
# --------------------------------------------------------------------------- #


def test_runs_in_parts_reset_and_other_samples():
    """Spikes under way arrive in the next run; not after a reset, and not with another
    number of samples.

    Caught: a buffer that ends with its run; one that outlives a reset.
    """
    spikes = random_spikes(60, 2, SOURCE)
    whole = run(network((MIXED,), rule=M.PostPre), spikes)
    net = network((MIXED,), rule=M.PostPre)
    parts = [run(net, part) for part in spikes.split([25, 35])]
    assert torch.equal(torch.cat(parts), whole)
    net.reset_state_variables()
    quiet = torch.zeros(12, 2, *SOURCE, dtype=torch.bool)
    assert not run(net, quiet).any()
    run(net, spikes)
    net.reset_state_variables()
    connection(net).w = W
    late = moved(spikes[:, :1].repeat(1, 3, 1, 1), MIXED).flatten(2).float()
    assert not run(net, spikes[:20, :1].repeat(1, 3, 1, 1))[0].any()
    assert late.shape[1] == connection(net).pipeline[0].sent.shape[0] == 3


def _by_pickle(net):
    file = io.BytesIO()
    torch.save(net, file)
    file.seek(0)
    return torch.load(file, weights_only=False)


def _by_state(rule):
    def load(net):
        other = network((torch.zeros(SOURCE), 7.0), rule=rule)
        assert not other.load_state_dict(net.state_dict()).missing_keys
        return other

    return load


@pytest.mark.parametrize("rule", [None, M.PostPre, M.Rmax])
@pytest.mark.parametrize("how", ["pickle", "state", "deepcopy", "clone"])
def test_a_copy_goes_on_from_the_same_state(how, rule):
    """Caught: the place of the last step left out of the file; one of the four buffers
    left out; a copy whose connection reads the ``Delay`` of the first."""
    copied = dict(
        pickle=_by_pickle, state=_by_state(rule), deepcopy=copy.deepcopy, clone=Network.clone
    )[how]  # fmt: skip
    first, second = random_spikes(64, 2, SOURCE).split([29, 35])
    net = network((MIXED,), rule=rule)
    run(net, first, reward=0.5)
    other, results = copied(net), []
    for n in (net, other):
        for monitor in n.monitors.values():
            monitor.reset_state_variables()
        torch.manual_seed(2)
        results.append((run(n, second, reward=0.5), connection(n).w))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    assert connection(other)._delay is connection(other).pipeline[0]
    assert connection(other)._delay is not connection(net)._delay


def test_a_saved_state_stays_as_it_was():
    """Caught: buffers in the ``state_dict`` that the next steps write into."""
    net = network((MIXED,), rule=M.PostPre)
    run(net, random_spikes(20, 2, SOURCE))
    state = net.state_dict()
    keys = [k for k in state if "feature.d." in k]
    assert len(keys) == 3
    before = [state[k].clone() for k in keys]
    run(net, random_spikes(20, 2, SOURCE, seed=1))
    assert all(torch.equal(state[k], b) for k, b in zip(keys, before))


def test_a_file_with_another_longest_delay():
    """Caught: buffers of another length taken over."""
    with pytest.raises(RuntimeError, match="size mismatch"):
        network((MIXED, 9.0)).load_state_dict(network((MIXED,)).state_dict())


def test_in_and_out_of_inference_mode():
    """Caught: a buffer made in inference mode and written outside."""
    spikes = random_spikes(40, 2, SOURCE)
    whole = run(network((MIXED,)), spikes)
    net = network((MIXED,))
    with torch.inference_mode():
        first = run(net, spikes[:20])
    assert torch.equal(torch.cat((first, run(net, spikes[20:]))), whole)


def test_a_delay_changed_between_two_steps():
    """Each step delivers what was fired the present delay ago.

    Caught: steps that are not worked out again after a change in place.
    """
    conn = connection(network((1.0, 4.0)))
    fired, none = torch.ones(2, *SOURCE).bool(), torch.zeros(2, *SOURCE).bool()
    arrived = []
    for t in range(10):
        if t == 5:
            conn.pipeline[0].value.fill_(4.0)
        arrived.append(bool(conn.compute(fired if t == 2 else none).any()))
    # After 1 ms, and once more after 4.
    assert [t for t, some in enumerate(arrived) if some] == [3, 6]


def test_activity_that_is_not_0_or_1():
    """Caught: activity kept as bool."""
    size = torch.rand(20, 2, *SOURCE)
    given = run(network((3.0,)), size)
    late = torch.cat((torch.zeros(4, 2, 6), size[:-4].flatten(2)))
    torch.testing.assert_close(given, late @ W)


def test_with_short_term_plasticity():
    """The two in either order give the same, for a synapse tires at an arrival or a spike.

    Caught: released amounts kept as bool.
    """
    spikes, given = random_spikes(40, 2, SOURCE), []
    for first in (0, 1):
        net = network((MIXED,))
        tiring = tf.ShortTermPlasticity("s", U=0.5, tc_rec=50.0, tc_facil=0.0)
        connection(net).insert_pipeline(tiring, first)
        given.append(run(net, spikes))
    torch.testing.assert_close(*given)
    assert not torch.allclose(given[0], run(network((MIXED,)), spikes))


def test_window_targets():
    """A CSRM layer gets the delayed spikes in its window.

    Caught: the window of plain spikes.
    """
    target = CSRMNodes(shape=TARGET, res_window_size=5)
    source = Input(shape=SOURCE)
    for layer in (source, target):
        layer.compute_decays(1.0)
        layer.set_batch_size(2)
    weight = tf.Weight("w", W.clone())
    for old in (True, False):
        conn = T.MulticompartmentConnection(
            source, target, "cpu", [tf.Delay("d", MIXED), copy.deepcopy(weight)]
        )
        conn.dt, conn._old_habits = 1.0, old
        spikes = random_spikes(20, 2, SOURCE)
        late = moved(spikes, MIXED).flatten(2).float() @ W
        for t, s in enumerate(spikes):
            torch.testing.assert_close(conn.compute_window(s)[:, -1], late[t])


@needs_gpu
def test_on_a_graphics_card():
    """Moved there halfway, a network goes on as on the processor.

    Caught: a buffer or the steps left on the processor.
    """
    spikes, weights = random_spikes(60, 2, SOURCE), []
    for to in ("cpu", "cuda"):
        net = network((MIXED,), rule=M.PostPre)
        run(net, spikes[:30])
        net.to(to)
        for monitor in net.monitors.values():
            monitor.reset_state_variables()
        run(net, spikes[30:].to(to))
        weights.append(connection(net).w.cpu())
    torch.testing.assert_close(*weights, rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- #
# What is refused                                                             #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "delay, message",
    [
        ((-1.0,), "max_delay takes"),
        ((torch.tensor([[-1.0, 0, 0], [0, 0, 3]]),), "from 0 to"),
        ((float("nan"),), "max_delay takes"),
        ((5.0, 4.0), "from 0 to max_delay = 4"),
        ((1.0, float("inf")), "max_delay takes"),
        ((torch.ones(6),), "one per source neuron"),
        ((torch.ones(6, 4),), "one per source neuron"),
    ],
)
def test_bad_delays(delay, message):
    """Caught: each check left out."""
    with pytest.raises(ValueError, match=message):
        run(network(delay), random_spikes(3, 2, SOURCE))


def test_one_delay_per_connection_and_no_gradient():
    """Caught: a second ``Delay`` of which the rules see nothing; a gradient that is lost
    without a word."""
    net = network((1.0,))
    with pytest.raises(ValueError, match="one Delay"):
        connection(net).append_pipeline(tf.Delay("more", 1.0))
    assert len(connection(net).pipeline) == 2
    with pytest.raises(ValueError, match="gradient"):
        connection(net).compute(torch.ones(2, *SOURCE, requires_grad=True))


def test_taken_out():
    """Caught: rules that go on reading the arrivals of a ``Delay`` that is gone."""
    net = network((3.0,), rule=M.PostPre)
    spikes = random_spikes(20, 2, SOURCE)
    run(net, spikes)
    connection(net).remove_pipeline(connection(net).pipeline[0])
    run(net, spikes)
    assert connection(net)._delay is None
    assert torch.equal(connection(net).pre("s"), net.layers["in"].s.flatten(1))
