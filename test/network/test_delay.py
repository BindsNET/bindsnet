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
FORMS = {"one": 7.0, "each": MIXED, "synapse": torch.arange(24.0).view(6, 4) % 8}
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


def network(
    delay=None, batch=2, dt=1.0, rule=None, additive=False, srm=False, **options
):
    """6 input neurons to 4 neurons, with a record of what arrives and of the weights."""
    net = Network(dt=dt, batch_size=batch)
    traces = dict(traces=True, traces_additive=additive or srm or rule is M.Rmax)
    net.add_layer(Input(shape=SOURCE, tc_trace=10.0, **traces), "in")
    if srm or rule is M.Rmax:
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


@pytest.mark.parametrize("dt", [0.05, 0.1, 0.2])
def test_the_longest_delay_at_half_a_step(dt):
    """Caught: ``value`` and ``max_delay`` rounded apart, so that the longest delay is no
    delay at all, as for 0.15 ms with steps of 0.1."""
    for odd in range(1, 400, 2):
        delay = tf.Delay("d", odd * dt / 2, max_delay=odd * dt / 2)
        net = network()
        connection(net).insert_pipeline(delay, 0)
        connection(net).dt = dt
        steps, length = delay._steps()
        assert steps == length - 1 and abs(steps - odd / 2) < 0.51
        delay.max_delay += 5 * dt  # which does not change the delay itself
        delay._held = None
        assert delay._steps()[0] == steps
    spikes = torch.zeros(8, 2, *SOURCE, dtype=torch.bool)
    spikes[1] = True
    arrived = run(network((1.5 * dt, 1.5 * dt), dt=dt), spikes).abs().sum((1, 2))
    assert arrived.nonzero().flatten().tolist() == [4]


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


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("delay", [(0.0,), (0.3,), (0.0, 6.0)], ids=str)
@pytest.mark.parametrize("rule", RULES)
def test_every_rule_with_a_delay_of_0(rule, delay, one_step):
    """Bit for bit as without the feature.

    Caught: the trace of delivered spikes not copied, which the layer then changes in place
    (``Rmax``).
    """
    weights = []
    for d in (None, delay):
        torch.manual_seed(1)
        net = network(d, rule=rule)
        run(net, random_spikes(80, 2, SOURCE), one_step=one_step, reward=0.7)
        weights.append(connection(net).w)
    assert torch.equal(*weights)
    assert not torch.allclose(weights[0], W, atol=1e-3)


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("rule", [M.PostPre, M.WeightDependentPostPre, M.Hebbian])
def test_updating_acts_on_arrivals(rule, one_step):
    """``Updating`` learns while the connection computes its output. Over runs in parts, a
    reset, another number of samples and a file, as with input moved by hand.

    Caught: the spikes of the step before (one_step); a rule that finds nothing after a
    reset or with other samples; the trace left out of the file.
    """
    spikes, results = random_spikes(60, 3, SOURCE), []
    for d in (None, (MIXED,)):

        def build(batch=2):
            net = network(d, batch, rule=rule)
            weight = connection(net).pipeline[-1]
            connection(net).append_pipeline(tf.Updating("u", weight))
            return net

        net, given = build(), moved(spikes, MIXED) if d is None else spikes
        run(net, given[:, :2], one_step=one_step)
        net.reset_state_variables()
        run(net, given[:25], one_step=one_step)
        other = build(batch=3)
        other.load_state_dict(net.state_dict())
        run(other, given[25:], one_step=one_step)
        # A layer's own state is not in the file, so ``net`` goes on too.
        run(net, given[25:], one_step=one_step)
        results.append((connection(net).w, connection(other).w))
    torch.testing.assert_close(*results, rtol=1e-6, atol=1e-6)
    assert not torch.allclose(results[0][0], W, atol=1e-3)


def test_every_feature_gets_the_arrivals():
    """An adaptation reads the spikes too, and the ``Delay`` may stand behind it.

    Caught: the plain spikes for the features that stand before the ``Delay``, or for all.
    """

    class Counts(tf.Probability):
        def compute(self, s):
            seen.append(s.clone())
            return super().compute(s)

    spikes = random_spikes(30, 2, SOURCE)
    late = moved(spikes, MIXED).flatten(2)
    for place in (0, 1, 2):
        seen, net = [], network()
        connection(net).append_pipeline(Counts("p", torch.ones(6, 4)))
        connection(net).insert_pipeline(tf.Delay("d", MIXED), place)
        run(net, spikes)
        assert torch.equal(torch.stack(seen)[1:], late[:-1])


def test_a_rule_called_by_hand():
    """Straight after a reset there are no spikes, as without the feature.

    Caught: an error there.
    """
    net = network((3.0,), rule=M.PostPre)
    connection(net).manual_update = True
    run(net, random_spikes(20, 2, SOURCE))
    net.reset_state_variables()
    connection(net).pipeline[1].learning_rule.update()
    assert torch.equal(connection(net).w, W)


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
    with pytest.raises(RuntimeError, match="keeps nothing"):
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
    assert late.shape[1] == connection(net).pipeline[0].sent.shape[1] == 3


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


@pytest.mark.parametrize("batch", [1, 7, 8, 12])
@pytest.mark.parametrize("rule", [None, M.PostPre])
def test_any_number_of_samples(rule, batch):
    """Through several turns of the ring, with a file and a copy in the middle, all as with
    input moved by hand.

    Caught: samples and neurons exchanged; the ring not put in one piece when its last
    steps go over its end, or put there in another order.
    """
    spikes, results = random_spikes(90, batch, SOURCE), []
    for given, d in ((moved(spikes, MIXED), None), (spikes, (MIXED,))):
        net = network(d, batch, rule=rule)
        whole = [run(net, given[:50])]
        others = network(d, batch, rule=rule), copy.deepcopy(net)
        others[0].load_state_dict(net.state_dict())
        for n in (net, *others):
            for monitor in n.monitors.values():
                monitor.reset_state_variables()
            whole += [run(n, given[50:]), connection(n).w]
        results.append(whole)
    for by_hand, delayed in zip(*results, strict=True):
        torch.testing.assert_close(by_hand, delayed, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("batch", [1, 12])
def test_one_delay_for_all_becomes_one_for_each(batch):
    """And back, in the middle of the ring, with the spikes under way.

    Caught: places of the last delays used again.
    """
    spikes = random_spikes(80, batch, SOURCE)
    every = [3.0, MIXED, 7.0, MIXED.flip(1), 0.0, MIXED]
    for first in range(3):
        conn, plan = connection(network((every[first], 7.0), batch)), every[first:]
        late = [moved(spikes, d).flatten(2).float() @ W for d in plan]
        for t, s in enumerate(spikes):
            which = min(t // 11, len(plan) - 1)
            if t % 11 == 0:
                conn.pipeline[0].value = plan[which]
            torch.testing.assert_close(conn.compute(s), late[which][t])


@pytest.mark.parametrize("form", ["one", "each", "synapse"])
def test_another_number_of_samples(form):
    """What is under way belongs to the samples before, so the delay starts anew.

    Caught: the places that the neurons read kept from another number of samples.
    """
    conn = connection(network((FORMS[form],), 2))
    for batch in (2, 5, 2, 1):
        spikes = random_spikes(20, batch, SOURCE, seed=batch)
        fresh = connection(network((FORMS[form],), batch))
        for s in spikes:
            assert torch.equal(conn.compute(s), fresh.compute(s))


def test_what_was_read_stays_as_it_was():
    """A rule of your own may keep what it read.

    Caught: a piece of the ring handed out, which later steps write into, also only with
    one source neuron; spikes and traces in another order in memory than those of a layer,
    in which torch sums them in another order.
    """
    kept = []

    class Keeps(M.MCC_LearningRule):
        def update(self, **kwargs):
            for x in (self.connection.pre("s"), self.connection.pre("x")):
                assert x.is_contiguous()
                kept.append((x, x.clone()))

    for delay in (3.0, MIXED, torch.arange(24.0).view(6, 4) % 8):
        for batch in (1, 12):
            run(network((delay,), batch, rule=Keeps), random_spikes(40, batch, SOURCE))
    one = Network(batch_size=3)
    one.add_layer(Input(1, traces=True), "in")
    one.add_layer(LIFNodes(4, traces=True), "out")
    w = tf.Weight("w", torch.rand(1, 4), learning_rule=Keeps, nu=(0.1, 0.1))
    delay = tf.Delay("d", torch.tensor([[0.0, 1.0, 2.0, 3.0]]))
    conn = T.MulticompartmentConnection(*one.layers.values(), "cpu", [delay, w])
    one.add_connection(conn, "in", "out")
    one.run({"in": random_spikes(40, 3, (1,), p=0.5)}, time=40)
    assert len(kept) == 560 and all(torch.equal(x, then) for x, then in kept)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("steps", range(1, 18, 2))
def test_read_after_inference_mode(form, steps):
    """At every place of the ring, by a user or by a rule that is called by hand.

    Caught: reading that writes into a ring which was made in that mode.
    """
    spikes, seen = random_spikes(steps, 2, SOURCE), []
    for mode in (False, True):
        net = network((FORMS[form],), rule=M.PostPre)
        net.train(False)
        with torch.inference_mode(mode):
            net.run({"in": spikes}, time=steps)
        seen.append([connection(net).pre(var).clone() for var in ("s", "x")])
    assert all(torch.equal(a, b) for a, b in zip(*seen, strict=True))


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("change", ["max_delay", "dt"])
def test_read_after_another_time_is_kept(form, change):
    """Before the next step there is nothing that could have arrived.

    Caught: places of the new time looked up in what was kept for the old one.
    """
    net = network((FORMS[form],), rule=M.PostPre)
    run(net, random_spikes(9, 2, SOURCE, p=0.9))
    conn = connection(net)
    assert conn.pre("x").any()
    if change == "dt":
        conn.dt = 0.5
    else:
        conn.pipeline[0].max_delay = 12.0
        conn.pipeline[0].value = conn.pipeline[0].value + 5
    size = 6 * (1 if form != "synapse" else 15 if change == "dt" else 13)
    for var in ("s", "x"):
        now = conn.pre(var)
        assert now.numel() == 2 * size and not now.any()


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("change", ["max_delay", "dt"])
def test_less_time_is_kept(form, change):
    """What was under way is lost, at whatever step the change comes: the run goes on as
    one in which it was taken away by hand.

    Caught: the place in the longer ring used in the shorter one.
    """
    spikes = random_spikes(61, 2, SOURCE, p=0.4)
    for before in range(1, 62, 3):
        seen = []
        for by_hand in (False, True):
            net = network((FORMS[form], 30.0), rule=M.PostPre)
            run(net, spikes[:before])
            delay = connection(net).pipeline[0]
            if change == "dt":
                net.dt = connection(net).dt = 4.0
            else:
                delay.max_delay = 7.0
            if by_hand:
                delay._rest()
            arrived = run(net, spikes[:20])
            seen.append((arrived, connection(net).w, net.layers["out"].v))
        assert all(torch.equal(a, b) for a, b in zip(*seen, strict=True)), before


@pytest.mark.parametrize("form", FORMS)
def test_what_a_pickle_holds(form):
    """``[batch, steps, source.n]``, and where the present step is: at any place, for the
    steps go round. So were the files of the first version of this feature.

    Caught: the ring itself in the file; the place of the present step not read.
    """
    first, second = random_spikes(60, 2, SOURCE).split([25, 35])
    net = network((FORMS[form],), rule=M.PostPre)
    run(net, first)
    state = connection(net).pipeline[0].__getstate__()
    assert state["sent"].shape == state["fired_trace"].shape == (2, 8, 6)
    for key, at in state["_at"].items():
        if state[key] is not None:
            state[key], state["_at"][key] = state[key].roll(3, 1), (at + 3) % 8
    other = copy.deepcopy(net)
    connection(other).pipeline[0].__setstate__(state)
    for n in (net, other):
        for monitor in n.monitors.values():
            monitor.reset_state_variables()
    assert torch.equal(run(net, second), run(other, second))
    assert torch.equal(connection(net).w, connection(other).w)


def test_a_saved_state_stays_as_it_was():
    """Caught: buffers in the ``state_dict`` that the next steps write into."""
    net = network((MIXED,), rule=M.PostPre)
    run(net, random_spikes(20, 2, SOURCE))
    state = net.state_dict()
    keys = [k for k in state if "feature.d." in k]
    assert len(keys) == 4  # the longest delay, what was sent, and two for the rule
    before = [state[k].clone() for k in keys]
    run(net, random_spikes(20, 2, SOURCE, seed=1))
    assert all(torch.equal(state[k], b) for k, b in zip(keys, before))


@pytest.mark.parametrize("longest", [1.0, 7.0, 30.0])
def test_a_file_with_another_longest_delay(longest):
    """It is loaded with the delays, whatever the new network was built with.

    Caught: a file that is refused, or half loaded, because its delays are longer; the
    spikes under way lost.
    """
    first, second = random_spikes(50, 2, SOURCE).split([20, 30])
    net, other = network((MIXED, 9.0)), network((torch.zeros(SOURCE), longest))
    run(net, first)
    other.load_state_dict(net.state_dict())
    for monitor in net.monitors.values():
        monitor.reset_state_variables()
    assert torch.equal(run(other, second), run(net, second))
    assert connection(other).pipeline[0].max_delay == 9.0


@pytest.mark.parametrize("before", [None, M.PostPre, M.Rmax])
@pytest.mark.parametrize("after", [None, M.PostPre, M.Rmax])
def test_a_file_of_a_network_with_another_rule(before, after):
    """Trained with a rule and tested without: the spikes under way arrive.

    Caught: the missing or needless buffers of a rule reported as an error; buffers taken
    over that no rule keeps up to date.
    """
    first, second = random_spikes(40, 2, SOURCE).split(20)
    net, other = (network((MIXED,), rule=r, srm=True) for r in (before, after))
    run(net, first, reward=0.5)
    other.load_state_dict(net.state_dict())
    delay = connection(other).pipeline[0]
    assert (delay.fired is not None) == (None not in (before, after))
    w = connection(net).w.clone()
    arrived = run(other, second[:1], reward=0.5)  # before the weights change
    late = moved(torch.cat((first, second)), MIXED).flatten(2).float() @ w
    torch.testing.assert_close(arrived[0], late[19])
    run(other, second[1:], reward=0.5)


def test_a_file_at_another_time_step():
    """Caught: buffers taken over whose steps are of another length."""
    net = network((MIXED,), dt=0.5)
    run(net, random_spikes(5, 2, SOURCE))
    with pytest.raises(RuntimeError, match="time step differs"):
        network((MIXED,)).load_state_dict(net.state_dict())


def test_saved_without_a_network():
    """Caught: an error, for there is no time step yet."""
    net = network((MIXED,))
    connection(net).dt = None
    state = connection(net).state_dict()
    assert torch.equal(state["feature.d"], MIXED)
    connection(net).load_state_dict(state)


def test_number_types():
    """A delay is a time and keeps its digits when the weights change their type.

    Caught: 19.7 ms as 19.703 in half precision, which is above the longest.
    """
    for change in ("half", "double", "bfloat16"):
        conn = connection(network((19.7,)))
        getattr(conn, change)()
        assert conn.pipeline[1].value.dtype != torch.float32
        assert conn.pipeline[0].value.dtype == torch.float32
        assert conn.pipeline[0]._steps() == (20, 21)


def test_set_to_a_number():
    """Caught: an error at the next step; a number that is left out of the file."""
    net = network((MIXED,))
    connection(net).pipeline[0].value = 4.0
    assert connection(net).state_dict()["feature.d"] == 4.0
    spikes = random_spikes(20, 2, SOURCE)
    late = moved(spikes, 4.0).flatten(2).float() @ W
    torch.testing.assert_close(run(net, spikes)[1:], late[:-1])


def test_a_shallow_copy():
    """Caught: two features that move each other's place in their buffers."""
    delay, spikes = tf.Delay("d", MIXED), random_spikes(30, 2, SOURCE)
    nets = [network(), network()]
    for net, d in zip(nets, (delay, copy.copy(delay))):
        connection(net).insert_pipeline(d, 0)
    parts = [[run(net, part) for net in nets] for part in spikes.split(10)]
    whole = run(network((MIXED,)), spikes)
    for net, given in zip(nets, zip(*parts)):
        assert torch.equal(torch.cat(given), whole)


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
        ((torch.ones(4, 6),), "one per source neuron"),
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
    connection(net).pipeline.append(tf.Delay("more", 1.0))  # past the check
    for _ in range(2):  # the second time too
        with pytest.raises(ValueError, match="one Delay"):
            run(net, random_spikes(2, 2, SOURCE))
    connection(net).pipeline.pop()
    with pytest.raises(ValueError, match="gradient"):
        connection(net).compute(torch.ones(2, *SOURCE, requires_grad=True))


def test_taken_out():
    """Caught: rules that go on reading the arrivals of a ``Delay`` that is gone, for a
    step or for good."""
    net = network((3.0,), rule=M.PostPre)
    spikes = random_spikes(20, 2, SOURCE)
    run(net, spikes)
    connection(net).remove_pipeline(connection(net).pipeline[0])
    assert torch.equal(connection(net).pre("s"), net.layers["in"].s.flatten(1))
    run(net, spikes)
    assert connection(net)._delay is None
    assert torch.equal(connection(net).pre("s"), net.layers["in"].s.flatten(1))
