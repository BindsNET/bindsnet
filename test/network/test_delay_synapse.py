"""``Delay`` with one value per synapse (Izhikevich 2006, *Neural Comput.* 18:245, Fig. 2
and Sect. A.3).

It is compared with the example of the paper's Fig. 2, with a loop over single synapses, and
with a plain network that has a source neuron of its own for every synapse, whose input was
moved by hand. Each docstring names the deliberate wrong changes that its test was seen to
catch.
"""

import contextlib
import copy

import pytest
import torch
from test_delay import (
    RULES,
    SOURCE,
    TARGET,
    W,
    _by_pickle,
    connection,
    moved,
    needs_gpu,
    network,
    random_spikes,
    run,
)

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv, Dense
from bindsnet.network.shapes.dense import _DenseArrivals

# ms, one per synapse; neither 1 nor 4 ms is there, and no row or column is all alike.
EACH = torch.tensor(
    [
        [0.0, 7.0, 2.0, 3.0],
        [5.0, 0.0, 6.0, 2.0],
        [2.0, 2.0, 0.0, 7.0],
        [3.0, 5.0, 7.0, 0.0],
        [6.0, 3.0, 5.0, 5.0],
        [7.0, 6.0, 3.0, 2.0],
    ]
)
WAYS = ["entries", "product", "targets", "arrivals", "target"]


@pytest.fixture(params=[*WAYS, None], ids=lambda w: w or "cheapest")
def way(request, monkeypatch):
    """Computes everything in one way, where that way exists."""
    if request.param is not None:

        def force(self, cost):
            ways = {*cost, "product"}
            return request.param if request.param in ways else "entries"

        monkeypatch.setattr(_DenseArrivals, "_cheapest", force)
    return request.param


def by_single_synapses(spikes, delay, w, dt=1.0):
    """What arrives at each target, ``[time, batch, target]``: one spike and one synapse at
    a time."""
    steps, spikes = len(spikes), spikes.flatten(2)
    out = torch.zeros(steps, spikes.size(1), w.size(1))
    for t, b, i in spikes.nonzero().tolist():
        for j in range(w.size(1)):
            late = t + round(float(delay[i, j]) / dt)
            if late < steps:
                out[late, b, j] += float(spikes[t, b, i]) * w[i, j]
    return out


def one_neuron_per_synapse(
    batch=2, rule=None, additive=False, delayed=False, dt=1.0, **options
):
    """The network of ``test_delay.network`` with 24 source neurons in place of 6, one for
    every synapse. Neuron ``4 i + j`` reaches target ``j`` only."""
    net = Network(dt=dt, batch_size=batch)
    traces = dict(traces=True, traces_additive=additive or rule is M.Rmax)
    net.add_layer(Input(24, tc_trace=10.0, **traces), "in")
    if rule is M.Rmax:
        out = SRM0Nodes(shape=TARGET, tc_decay=10.0, **traces)
    else:
        out = LIFNodes(shape=TARGET, thresh=-64.5, refrac=0, **traces)
    net.add_layer(out, "out")
    target = torch.arange(24) % 4
    there = torch.zeros(24, 4, dtype=torch.bool)
    there[torch.arange(24), target] = True
    value = torch.zeros(24, 4)
    value[there] = W.flatten()
    options = {"nu": (0.01, 0.02), "range": [-2.0, 2.0], **options}
    nu = options["nu"]
    if isinstance(nu[0], torch.Tensor):
        large = [torch.zeros(24, 4) for _ in nu]
        for new, rate in zip(large, nu):
            new[there] = rate.flatten()
        options["nu"] = large
    weight = tf.Weight("w", value, learning_rule=rule, mask=~there, **options)
    conn = T.MulticompartmentConnection(
        *net.layers.values(), "cpu", [weight], traces=True
    )
    net.add_connection(conn)
    net.add_monitor(Monitor(conn, ["activity"]), "arrived")
    net.add_monitor(Monitor(net.layers["out"], ["s"]), "spikes")
    return net, lambda: connection(net).w[there].view(6, 4)


def moved_for_each(spikes, delay=EACH, dt=1.0):
    """The input of :func:`one_neuron_per_synapse`, moved by hand."""
    every = spikes.flatten(2).repeat_interleave(4, dim=2)
    return moved(every, delay.flatten(), dt)


# --------------------------------------------------------------------------- #
# Arrival                                                                     #
# --------------------------------------------------------------------------- #


def test_figure_2_in_one_connection():
    """Neurons b, c, d reach a after 1, 5 and 9 ms, and e after 8, 5 and 1 ms. Fired in the
    order d, c, b at 0, 4, 8 ms, they reach a together at 9 ms and e at three times; in the
    order b, c, d at 0, 3, 7 ms, e together at 8 ms. ``Network.run`` takes 1 ms of each way.

    Caught: a delay one step too long or too short; the steps in the reverse order; the
    delays of another synapse.
    """
    way = torch.tensor([[1.0, 8.0], [5.0, 5.0], [9.0, 1.0]])  # b, c, d to a, e
    for fired, together, target in (((8, 4, 0), 9, 0), ((0, 3, 7), 8, 1)):
        net = Network()
        net.add_layer(Input(3), "bcd")
        net.add_layer(LIFNodes(2), "ae")
        features = [tf.Delay("d", way - 1), tf.Weight("w", torch.ones(3, 2))]
        conn = T.MulticompartmentConnection(
            *net.layers.values(), "cpu", features, traces=True
        )
        net.add_connection(conn)
        net.add_monitor(Monitor(conn, ["activity"]), "arrived")
        spikes = torch.zeros(20, 1, 3, dtype=torch.bool)
        for neuron, t in enumerate(fired):
            spikes[t, 0, neuron] = True
        net.run({"bcd": spikes}, time=20)
        arrived = net.monitors["arrived"].get("activity")[:, 0]
        assert arrived.sum(0).tolist() == [3, 3]
        assert (arrived[:, target] == 3).nonzero().flatten().tolist() == [together]
        assert arrived[:, 1 - target].max() == 1


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("longest", [None, 11.0])
def test_every_spike_arrives_once(longest, dt, one_step, way):
    """Caught: the delay counted in steps and not in ms; samples mixed; the weights of
    another synapse; a buffer that is one step too short."""
    spikes = random_spikes(50, 2, SOURCE)
    given = run(network((EACH, longest), dt=dt), spikes, one_step=one_step)
    late = by_single_synapses(spikes, EACH, W, dt)
    if not one_step:
        late = torch.cat((torch.zeros_like(late[:1]), late[:-1]))
    torch.testing.assert_close(given, late)


def test_activity_that_is_not_0_or_1(way):
    """Caught: the size of a spike left out."""
    size = torch.rand(20, 2, *SOURCE) * random_spikes(20, 2, SOURCE, p=0.5)
    given = run(network((EACH,)), size)
    torch.testing.assert_close(given[1:], by_single_synapses(size, EACH, W)[:-1])


@pytest.mark.parametrize("rule", [None, *RULES])
def test_equal_delays_are_those_per_neuron(rule):
    """Delays that are alike for all synapses of a neuron give what one per neuron gives.

    Caught: rows and columns of the delays exchanged.
    """
    each = torch.arange(6.0).view(SOURCE)
    spikes, results = random_spikes(60, 2, SOURCE), []
    for delay in (each, each.view(6, 1).expand(6, 4)):
        torch.manual_seed(1)
        net = network((delay,), rule=rule)
        results.append((run(net, spikes, reward=0.7), connection(net).w))
    for neuron, synapse in zip(*results, strict=True):
        torch.testing.assert_close(neuron, synapse, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
# Learning                                                                    #
# --------------------------------------------------------------------------- #


def _same_as_by_hand(
    rule, batch, one_step=False, reward=0.7, additive=False, a_plus=None, **options
):
    spikes = random_spikes(60, batch, SOURCE)

    def for_each(x):  # one per source neuron, for the network with 24 of them
        several = isinstance(x, torch.Tensor) and x.size(-1) == 6
        return x.repeat_interleave(4, dim=-1) if several else x

    of_plain = dict(options)
    if "tc_plus" in options:
        of_plain["tc_plus"] = for_each(options["tc_plus"])
    torch.manual_seed(1)  # SRM0Nodes draw their spikes
    plain, weights = one_neuron_per_synapse(batch, rule, additive, **of_plain)

    def go(net, spikes, a_plus):
        sizes = {} if a_plus is None else {"a_plus": {("in", "out"): a_plus}}
        return run(net, spikes, one_step=one_step, reward=reward, **sizes)

    by_hand = go(plain, moved_for_each(spikes), for_each(a_plus))
    torch.manual_seed(1)
    net = network((EACH,), batch, rule=rule, additive=additive, **options)
    given = go(net, spikes, a_plus)
    close = dict(rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(given, by_hand, **close)
    s, expected = (n.monitors["spikes"].get("s") for n in (net, plain))
    assert torch.equal(s, expected) and s.any()
    w = connection(net).w
    torch.testing.assert_close(w.to_dense(), weights(), **close)
    assert not torch.allclose(w.to_dense(), W, atol=1e-3)


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule", RULES)
def test_rules_act_on_arrivals(rule, batch, one_step, way):
    """Every rule, computed in every way, gives the output, the spikes and the weights of a
    plain network with one source neuron per synapse.

    Caught: a rule that reads the arrivals of another delay; the plain trace; a sample's
    spikes with another's trace; the second product of the reward rules left out.
    """
    _same_as_by_hand(rule, batch, one_step)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize(
    "option", ["traces", "rates", "average", "reduction", "per sample"]
)
def test_rules_with_options(rule, option, way):
    """Traces that add up, a rate for every weight, averaged changes, a reduction that is not
    a sum, and a reward for each sample.

    Caught: the reward of another sample; changes that are taken over by a later step.
    """
    rate = torch.rand(6, 4, generator=torch.Generator().manual_seed(3)) * 0.02
    options = {
        "traces": dict(additive=True),
        "rates": dict(nu=(rate, rate.flip(0))),
        "average": dict(average_update=3, continues_update=True),
        "reduction": dict(reduction=torch.mean, nu=(0.05, 0.05)),
        "per sample": dict(reward=torch.tensor([0.9, -0.4, 0.2]).view(3, 1, 1)),
    }[option]
    if option == "average" and rule not in (M.PostPre, M.Hebbian, M.MSTDP, M.MSTDPET):
        pytest.skip("this rule does not average")
    _same_as_by_hand(rule, 3, **options)


@pytest.mark.parametrize("form", ["one", "neuron", "sample"])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule", [M.MSTDP, M.MSTDPET])
@pytest.mark.parametrize("what", ["tc_plus", "a_plus"])
def test_a_value_for_each_source_neuron(what, rule, batch, form):
    """P+ of Florian 2007, eq. 3.11, with a time constant or a size of its own for each
    source neuron: every row of arrivals takes that of its neuron.

    Caught: the value of another neuron, by delay and not by neuron; one value for all.
    """
    value = torch.tensor([2.0, 5.0, 9.0, 14.0, 30.0, 80.0])
    value = value if what == "tc_plus" else value / 20
    if form == "sample":
        value = torch.stack([value.roll(k) for k in range(batch)])
    elif form == "one":
        value = value[1:2]
    _same_as_by_hand(rule, batch, **{what: value})


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule", [None, *RULES])
def test_sparse_weights(rule, batch, way):
    """Half of the weights stored: the numbers of the dense weights with a mask.

    Caught: stored weights that read the delay of another synapse.
    """
    there = torch.rand(6, 4, generator=torch.Generator().manual_seed(2)) < 0.5
    spikes, results = random_spikes(60, batch, SOURCE), []
    for more in (dict(mask=~there), dict(sparse=True)):
        torch.manual_seed(1)
        net = network((EACH,), batch, rule=rule)
        options = {} if rule is None else dict(nu=(0.01, 0.02), range=[-2.0, 2.0])
        weight = tf.Weight("w", W * there, learning_rule=rule, **options, **more)
        old = connection(net).pipeline[1]
        connection(net).remove_pipeline(old)
        connection(net).append_pipeline(weight)
        results.append((run(net, spikes, reward=0.7), connection(net).w.to_dense()))
    for dense, sparse in zip(*results, strict=True):
        torch.testing.assert_close(dense, sparse, rtol=2e-6, atol=2e-6)
    assert rule is None or not torch.allclose(results[0][1], W * there, atol=1e-3)


@pytest.mark.parametrize("one_step", [False, True])
@pytest.mark.parametrize("rule", [M.PostPre, M.WeightDependentPostPre, M.Hebbian])
@pytest.mark.parametrize("tiring", [False, True])
def test_updating_acts_on_arrivals(rule, one_step, tiring):
    """``Updating`` learns while the connection computes its output, from the spikes, and
    not from what ``ShortTermPlasticity`` makes of them. Also after a reset.

    Caught: the spikes of the step before (one_step); a rule that finds nothing after a
    reset; the sizes in the place of the spikes.
    """
    spikes, results = random_spikes(40, 2, SOURCE), []

    def features(net):
        conn = connection(net)
        if tiring:
            short = tf.ShortTermPlasticity("s", U=0.5, tc_rec=50.0, tc_facil=20.0)
            conn.append_pipeline(short)
        conn.append_pipeline(tf.Updating("u", conn.pipeline[-1 - tiring]))
        return net

    plain, weights = one_neuron_per_synapse(rule=rule)
    for net, given in (
        (plain, moved_for_each(spikes)),
        (network((EACH,), rule=rule), spikes),
    ):
        run(features(net), spikes_first := given[:15], one_step=one_step)
        assert len(spikes_first) == 15
        net.reset_state_variables()
        results.append(run(net, given, one_step=one_step))
    torch.testing.assert_close(*results, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(connection(net).w, weights(), rtol=2e-6, atol=2e-6)


def test_a_rule_of_your_own():
    """One that hands its arrivals to ``add`` works as it is.

    Caught: ``pre`` in the form of the layer.
    """

    class Counts(M.MCC_LearningRule):
        def update(self, **kwargs):
            c = self.connection
            self.add(c.pre("s"), torch.ones_like(c.post("s")), 1.0, 1.0)

    spikes = random_spikes(30, 2, SOURCE)
    net = network((EACH,), rule=Counts, range=[-1e3, 1e3])
    run(net, spikes)
    arrived = moved_for_each(spikes).sum((0, 1)).view(6, 4)
    torch.testing.assert_close(connection(net).w, W + arrived)


# --------------------------------------------------------------------------- #
# Other features                                                              #
# --------------------------------------------------------------------------- #


def test_with_other_features(way):
    """A bias, a second factor, weights per sample, and synapses that tire, in either order
    with the ``Delay``.

    Caught: a bias once per arrival; one sample's weights for all; the sizes of the spikes
    not delayed.
    """
    spikes = random_spikes(40, 2, SOURCE)
    late = by_single_synapses(spikes, EACH, W)[:-1]
    per_sample = torch.stack((W, W.flip(0)))
    for features, expected in (
        ([tf.Bias("b", torch.arange(4.0))], late + torch.arange(4.0)),
        ([tf.Weight("v", torch.full((6, 4), 0.5))], late * 0.5),
        (
            [tf.Weight("v", torch.stack((torch.ones(6, 4), W.flip(0) / W)))],
            torch.stack(
                [
                    by_single_synapses(spikes[:, b : b + 1], EACH, per_sample[b])[
                        :-1, 0
                    ]
                    for b in (0, 1)
                ],
                1,
            ),
        ),
    ):
        net = network((EACH,))
        for f in features:
            connection(net).append_pipeline(f)
        torch.testing.assert_close(run(net, spikes)[1:], expected, rtol=1e-5, atol=1e-5)

    def tires():
        return tf.ShortTermPlasticity("s", U=0.5, tc_rec=50.0, tc_facil=20.0)

    plain, _ = one_neuron_per_synapse()
    connection(plain).append_pipeline(tires())
    by_hand = run(plain, moved_for_each(spikes))
    for place in (0, 1, 2):
        net = network((EACH,))
        connection(net).insert_pipeline(tires(), place)
        torch.testing.assert_close(run(net, spikes), by_hand)


def test_gradient_of_the_weights(way):
    """Caught: a gradient that is lost in the memory of the large matrix."""
    grads, spikes = [], random_spikes(12, 2, SOURCE, p=0.5)
    late = by_single_synapses(spikes, EACH, torch.eye(4)[:0].new_ones(6, 4))
    for by_hand in (True, False):
        w = W.clone().requires_grad_()
        if by_hand:
            out = sum(
                (moved_for_each(spikes)[t].view(2, 6, 4).float() * w)
                .sum(1)
                .pow(2)
                .sum()
                for t in range(12)
            )
        else:
            conn = connection(network((EACH,)))
            conn.pipeline[1].value = w
            out = sum(conn.compute(s).pow(2).sum() for s in spikes)
        out.backward()
        grads.append(w.grad)
    assert late.any()
    torch.testing.assert_close(*grads)


def test_window_targets():
    """A CSRM layer gets the delayed spikes in its window. Caught: plain spikes there."""
    target, source = CSRMNodes(shape=TARGET, res_window_size=5), Input(shape=SOURCE)
    for layer in (source, target):
        layer.compute_decays(1.0)
        layer.set_batch_size(2)
    for old in (True, False):
        features = [tf.Delay("d", EACH), tf.Weight("w", W.clone())]
        conn = T.MulticompartmentConnection(source, target, "cpu", features)
        conn.dt, conn._old_habits = 1.0, old
        spikes = random_spikes(20, 2, SOURCE)
        late = by_single_synapses(spikes, EACH, W)
        for t, s in enumerate(spikes):
            window = conn.compute_window(s)
            torch.testing.assert_close(window[:, -1], late[t])
        torch.testing.assert_close(window[:, 0], late[t - 4])


# --------------------------------------------------------------------------- #
# How it is computed                                                          #
# --------------------------------------------------------------------------- #


def _arrivals(n, m, length, used, batch, rate):
    source, target = Input(n), LIFNodes(m)
    plain = Dense()
    plain.bind(source, target)
    shape = _DenseArrivals(plain)
    g = torch.Generator().manual_seed(0)
    values = torch.linspace(0, length - 1, used).round().long()
    shape.set_delays(values[torch.randint(used, (n, m), generator=g)], length)
    pre = torch.rand(batch, length * n, generator=g) < rate
    return shape, pre, torch.rand(batch, m, generator=g) < rate


@pytest.mark.parametrize("n, m, batch, rate, output, spikes, trace", [
    (10, 10, 1, 0.1, "entries", "entries", "entries"),
    (300, 200, 1, 0.01, "arrivals", "arrivals", "target"),
    (300, 200, 16, 0.4, "targets", "product", "product"),
])  # fmt: skip
def test_which_way(n, m, batch, rate, output, spikes, trace, monkeypatch):
    """A small connection, few spikes, and many: for the output, and for a rule that takes
    the spikes of the source or its trace. All ways give the same, also when the synapses
    are taken in several pieces.

    Caught: the most expensive way; the last piece left out.
    """
    shape, pre, post = _arrivals(n, m, 21, 21, batch, rate)
    monkeypatch.setattr(_DenseArrivals, "_piece", 1000)
    a, chosen = torch.rand(n, m), []
    cheapest = _DenseArrivals._cheapest
    monkeypatch.setattr(
        _DenseArrivals,
        "_cheapest",
        lambda *x: chosen.append(cheapest(*x)) or chosen[-1],
    )
    out = shape.apply(pre, a)
    fired, x, y = pre.float(), torch.rand(pre.shape), torch.rand(post.shape)
    of_spikes = shape.corr_sum(fired, y, torch.sum)
    of_trace = shape.corr_sum(x, post.float(), torch.sum)
    assert chosen == [output, spikes, trace]
    for forced in WAYS:
        monkeypatch.setattr(_DenseArrivals, "_cheapest", lambda *x: forced)
        torch.testing.assert_close(shape.corr_sum(fired, y, torch.sum), of_spikes)
        now = shape.corr_sum(x, post.float(), torch.sum)
        torch.testing.assert_close(now, of_trace)
        now = shape.apply(pre, a)
        torch.testing.assert_close(now, out)
        assert now.is_contiguous()


@pytest.mark.parametrize("m, steps, batch, rate", [
    (1, 200, 32, 0.2), (2, 200, 16, 0.001), (40, 100, 16, 0.1)
])  # fmt: skip
def test_few_targets_and_many_steps(m, steps, batch, rate):
    """To go through all spikes that are held would then take many times as long as to read
    what each synapse gets.

    Caught: a cost without the search for the spikes, and one without the spikes, only
    with what they add.
    """
    shape, pre, post = _arrivals(1000, m, steps, steps, batch, rate)
    x = torch.rand(batch, m)
    for cost in (
        shape._cost_of_output(pre, torch.rand(1000, m)),
        shape._cost_of_change(pre.float(), x),
    ):
        assert shape._cheapest(cost) != "arrivals"


def test_a_file_of_another_version():
    """What is made from the delays has other names there.

    Caught: only the names of the file known after loading.
    """
    shape, pre, post = _arrivals(12, 9, 7, 7, 3, 0.3)
    state = shape.__getstate__()
    assert not {*shape._made} & {*state}
    other = _DenseArrivals.__new__(_DenseArrivals)
    other.__setstate__({**state, "_matrix_of": None})
    other.set_delays(shape._delays.clone(), 7)
    a, y = torch.rand(12, 9), post.float()
    for forced in WAYS:
        shape._cheapest = other._cheapest = lambda cost: forced
        assert torch.equal(other.apply(pre, a), shape.apply(pre, a))
        on = pre.float(), y, torch.sum
        assert torch.equal(other.corr_sum(*on), shape.corr_sum(*on))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("delays", ["mixed", "all alike", "one neuron late"])
@pytest.mark.parametrize("rate", [0.0, 0.02, 1.0])
def test_every_way_at_the_edges(device, delays, rate):
    """No spike and all of them, one delay for all synapses, spikes that carry a size, and
    the gradient of the weights: against a sum over single synapses.

    Caught: a size left out; an error where nothing arrives; a delay that no synapse has
    counted as one that some have; places from another order of the synapses.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    shape, pre, post = _arrivals(12, 9, 7, 7, 3, rate)
    if delays != "mixed":
        steps = torch.full((12, 9), 3 if delays == "all alike" else 0)
        steps[5] = 3
        shape.set_delays(steps, 7)
    shape.set_delays(shape._delays.to(device), 7)
    at = shape._delays.long().cpu() * 12 + torch.arange(12).view(-1, 1)
    sized, y = pre * (1 + torch.rand(pre.shape)), post * torch.rand(post.shape)
    a, up = torch.rand(12, 9), torch.rand(3, 9)
    for s in (pre, sized):
        read = s.float()[:, at]
        want = [(read * a).sum(1), (read * up[:, None]).sum(0)]
        want.append((read * y[:, None]).sum(0))
        for forced in WAYS:
            shape._cheapest = lambda cost: forced
            w = a.clone().to(device).requires_grad_()
            out = shape.apply(s.to(device), w)
            (out * up.to(device)).sum().backward()
            on = s.float().to(device), y.to(device)
            change = shape.corr_sum(*on, torch.sum)
            for x, expected in zip((out, w.grad, change), want, strict=True):
                torch.testing.assert_close(x.detach().cpu(), expected)


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16, torch.int64])
@pytest.mark.parametrize("rate", [0.01, 0.2])
def test_weights_in_another_number_type(dtype, rate):
    """Caught: a way that torch has only for ``float32`` and ``float64``."""
    shape, pre, _ = _arrivals(300, 200, 21, 21, 16, rate)
    a = (torch.rand(300, 200) * 9).to(dtype)
    out, slow = shape.apply(pre, a), (shape._read(pre) * a).sum(1)
    assert out.dtype == dtype
    rough = 0.1 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(out, slow, rtol=rough, atol=rough)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("forced", ["entries", "product", "arrivals", "target"])
def test_large_sums_of_small_numbers(dtype, forced):
    """In 16 bits a sum stops growing when what is added is less than half a step.

    Caught: the output, or the change of the weights, added up in the numbers it is
    given in.
    """
    shape, *_ = _arrivals(3000, 5, 4, 4, 2, 0.0)
    shape._cheapest = lambda cost: forced
    s = torch.ones(2, 4 * 3000, dtype=torch.bool)
    out = shape.apply(s, torch.full((3000, 5), 0.1, dtype=dtype))
    assert out.dtype == dtype
    torch.testing.assert_close(
        out.float(), torch.full((2, 5), 300.0), rtol=0.01, atol=0
    )
    shape, *_ = _arrivals(6, 5, 4, 4, 2, 0.0)
    shape._cheapest = lambda cost: forced
    pre = torch.full((3000, 4 * 6), 0.1, dtype=dtype)
    change = shape.corr_sum(pre, torch.ones(3000, 5, dtype=dtype), torch.sum)
    assert change.dtype == dtype
    want = torch.full((6, 5), 300.0)
    torch.testing.assert_close(change.float(), want, rtol=0.01, atol=0)


def test_weights_for_each_sample(way):
    """One set for all of them may also have a sample dimension.

    Caught: that set taken for the first sample only; a wrong number of sets let through.
    """
    shape, pre, _ = _arrivals(6, 4, 5, 5, 3, 0.5)
    a = torch.rand(3, 6, 4)
    each = [shape.apply(pre[k : k + 1], a[k]) for k in range(3)]
    torch.testing.assert_close(shape.apply(pre, a), torch.cat(each))
    torch.testing.assert_close(shape.apply(pre, a[:1]), shape.apply(pre, a[0]))
    with pytest.raises(ValueError, match="weights for 2 samples, and a batch of 3"):
        shape.apply(pre, a[:2])


def test_the_large_matrix_follows_the_weights(monkeypatch):
    """Also through ``.data`` and NumPy, which torch does not count as a change.

    Caught: old weights kept after a change in place, after a change that torch does not
    count, after a new tensor, and after another number type.
    """
    monkeypatch.setattr(_DenseArrivals, "_cheapest", lambda *x: "product")
    shape, pre, _ = _arrivals(6, 4, 5, 5, 3, 0.5)
    a = torch.rand(6, 4)
    for change in (
        lambda a: a,
        lambda a: a.mul_(2),
        lambda a: a.data.mul_(2) is None or a,
        lambda a: a.numpy().__imul__(2) is None or a,
        torch.rand_like,
        torch.Tensor.double,
    ):
        a = change(a)
        expected = (shape._read(pre) * a).sum(1)
        for _ in range(2):
            torch.testing.assert_close(shape.apply(pre, a), expected)


# --------------------------------------------------------------------------- #
# State                                                                       #
# --------------------------------------------------------------------------- #


def test_runs_in_parts_reset_and_other_samples():
    """Caught: a buffer that ends with its run; one that outlives a reset; an error or no gradient where
    a rule reads before the first step."""
    spikes = random_spikes(60, 2, SOURCE)
    whole = run(network((EACH,), rule=M.MSTDP), spikes, reward=0.5)
    net = network((EACH,), rule=M.MSTDP)
    parts = [run(net, part, reward=0.5) for part in spikes.split([25, 35])]
    torch.testing.assert_close(torch.cat(parts), whole)
    net.reset_state_variables()
    for var in ("s", "x"):
        before = connection(net).pre(var)
        assert before.shape == (2, 8 * 6) and not before.any()
    quiet = torch.zeros(12, 2, *SOURCE, dtype=torch.bool)
    assert not run(net, quiet, reward=0.5).any()
    more = random_spikes(20, 3, SOURCE)
    w = connection(net).w.clone()
    net.learning = False
    late = by_single_synapses(more, EACH, w)
    torch.testing.assert_close(run(net, more)[1:], late[:-1])


@pytest.mark.parametrize("rule", [None, *RULES])
@pytest.mark.parametrize("how", ["pickle", "state", "deepcopy", "clone"])
def test_a_copy_goes_on_from_the_same_state(how, rule):
    """Also with synapses that tire.

    Caught: a copy whose shape has no delays; the sizes on their way left out of the file.
    """

    def build(delay):
        net = network((delay, 7.0), rule=rule)
        tiring = tf.ShortTermPlasticity("s", U=0.5, tc_rec=50.0, tc_facil=20.0)
        connection(net).append_pipeline(tiring)
        return net

    def by_state(net):
        other = build(torch.zeros(6, 4))
        assert not other.load_state_dict(net.state_dict()).missing_keys
        return other

    copied = dict(
        pickle=_by_pickle, state=by_state, deepcopy=copy.deepcopy, clone=Network.clone
    )[how]  # fmt: skip
    first, second = random_spikes(50, 2, SOURCE).split([22, 28])
    net = build(EACH)
    run(net, first, reward=0.5)
    other, results = copied(net), []
    if how != "state":
        assert connection(other).topology is not connection(net).topology
    for n in (net, other):
        for monitor in n.monitors.values():
            monitor.reset_state_variables()
        torch.manual_seed(2)
        results.append((run(n, second, reward=0.5), connection(n).w))
    # A fresh network does not hold the state of the layers.
    if how == "state" and rule not in (None,):
        torch.testing.assert_close(results[0][0][0], results[1][0][0])
    else:
        torch.testing.assert_close(results[0][0], results[1][0])
        torch.testing.assert_close(results[0][1], results[1][1])


def test_nothing_large_is_pickled():
    """Caught: the large matrix or the entries in the file."""
    net = network((EACH,))
    run(net, random_spikes(5, 2, SOURCE))
    kept = vars(copy.copy(connection(net).topology))
    assert not [k for k in _DenseArrivals._made if kept[k] is not None]


def test_a_delay_changed_between_two_steps():
    """Each step delivers what was fired the present delay ago, and a rule goes on: what
    ``MSTDP`` keeps for an entry is that of the delay the synapse has now.

    Caught: entries that are not worked out again; one row per delay in use.
    """
    spikes = random_spikes(40, 1, SOURCE)
    other = EACH.flip(0)
    net = network((EACH,), 1, rule=M.MSTDP)
    run(net, spikes[:20], reward=0.0)
    connection(net).pipeline[0].value.copy_(other)
    run(net, spikes[20:21], reward=0.0)
    p_plus = connection(net).update_rule.p_plus.view(8, 6)
    decay = torch.exp(torch.tensor(-1 / 20.0))
    for i in range(6):
        for d in range(8):
            fired = spikes[: 21 - d, 0].flatten(1)[:, i].float()
            expected = sum(
                x * decay ** (len(fired) - 1 - k) for k, x in enumerate(fired)
            )
            torch.testing.assert_close(p_plus[d, i], torch.as_tensor(expected))
    arrived = run(net, spikes[21:], reward=0.0)
    late = by_single_synapses(spikes, other, W)
    torch.testing.assert_close(arrived[-19:], late[20:39])


def test_a_longer_time_kept(way):
    """The delays stay and ``max_delay`` grows: the new entries have their place.

    Caught: what was made for the old number of steps used again.
    """
    spikes, results = random_spikes(60, 2, SOURCE), []
    for longer in (False, True):
        net = network((EACH, 12.0), rule=M.PostPre)
        first = network((EACH,), rule=M.PostPre) if longer else net
        run(first, spikes[:20])
        first.reset_state_variables()
        connection(first).pipeline[0].max_delay = 12.0
        results.append((run(first, spikes[20:])[-40:], connection(first).w))
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=0)


def test_what_changes_while_the_features_stay():
    """The needs of a delay per synapse are checked again, and a new shape gets it.

    Caught: a search for the delay only when the list of features is another one.
    """
    net = network((EACH,), rule=M.PostPre)
    spikes = random_spikes(6, 2, SOURCE)
    run(net, spikes)
    conn = connection(net)
    shape = Dense()
    shape.bind(conn.source, conn.target)
    shape.connected, conn.topology = True, shape
    run(net, spikes)
    assert type(conn.topology) is _DenseArrivals and conn.topology.plain is shape
    conn.pipeline[1].op = "mean"
    with pytest.raises(ValueError, match="takes the mean of the spikes"):
        run(net, spikes)


def _more_room(net):
    delay = connection(net).pipeline[0]
    delay.max_delay, delay.value = 9.0, EACH + 2


def _other_time_step(net):
    connection(net).dt = 0.5


def _by_file(net):
    # Of a network without a rule, so it says nothing of what a rule keeps.
    net.load_state_dict(network((EACH + 2,)).state_dict(), strict=False)


def _put_in(net):
    connection(net).insert_pipeline(tf.Delay("d", EACH), 0)


def _take_out(net):
    connection(net).remove_pipeline(connection(net).pipeline[0])


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("average", [0, 3])
@pytest.mark.parametrize("rule", [M.MSTDP, M.MSTDPET])
@pytest.mark.parametrize("change, delay", [
    (_more_room, EACH + 2), (_other_time_step, EACH), (_by_file, EACH + 2),
    (_put_in, EACH), (_take_out, None),
])  # fmt: skip
def test_another_number_of_steps(change, delay, rule, average, sparse):
    """What a rule keeps for every entry of ``pre`` has another size then. It starts anew,
    as in a new network.

    Caught: the old size kept, for each of the five changes, also by a copy that has not
    run; P+ gone and the spikes that go with it not.
    """
    first, second = random_spikes(50, 2, SOURCE).split([20, 30])
    options = dict(rule=rule, average_update=average, sparse=sparse)
    if average:
        options["continues_update"] = True
    results = []
    for changed in (True, False):
        start = None if change is _put_in else (EACH,)
        if changed:
            net = network(start, **options)
            run(net, first, reward=0.5)
            net = copy.deepcopy(net)
            change(net)
        else:
            net = network(None if delay is None else (delay,), **options)
            if change is _other_time_step:
                change(net)
        conn = connection(net)
        source, target = conn.source, conn.target
        weight = next(f for f in conn.pipeline if f.name == "w")
        weight.entries.copy_(W[W != 0] if sparse else W)
        # The same layers for both; the delay is empty in both.
        for state in (source.x, target.x):
            state.zero_()
        for s in second:
            source.s, target.s = s, s.flatten(1)[:, :4]
            conn.compute(s)
            conn.update(learning=True, reward=0.5)
        results.append(weight.entries.clone())
    torch.testing.assert_close(*results)
    assert not torch.equal(results[0], W[W != 0] if sparse else W)


def test_what_a_rule_keeps_comes_with_the_file():
    """Of a network with another ``max_delay``, into one that has run.

    Caught: a rule that starts anew after its state was loaded.
    """
    spikes = random_spikes(30, 2, SOURCE)
    net = network((EACH, 9.0), rule=M.MSTDP)
    other = network((EACH,), rule=M.MSTDP)
    run(net, spikes, reward=0.5)
    run(other, spikes[:5], reward=0.5)
    other.load_state_dict(net.state_dict())
    for n in (net, other):
        connection(n).compute(spikes[0])
    p_plus = connection(net).update_rule.p_plus
    assert p_plus.shape == (2, 10 * 6) and p_plus.any()
    assert torch.equal(connection(other).update_rule.p_plus, p_plus)


def test_what_a_rule_keeps_per_weight_stays():
    """Caught: every rule starts anew with another ``max_delay``."""
    net = network((EACH,), rule=M.Rmax)
    run(net, random_spikes(20, 2, SOURCE), reward=0.0)
    conn = connection(net)
    before = {k: getattr(conn.update_rule, k) for k in conn.update_rule.state}
    kept = {k: x.clone() for k, x in before.items() if torch.is_tensor(x) and x.any()}
    assert kept
    _more_room(net)
    conn.compute(torch.zeros(2, *SOURCE, dtype=torch.bool))
    for k, x in kept.items():
        assert torch.equal(getattr(conn.update_rule, k), x)


@pytest.mark.parametrize("how", [_by_pickle, copy.deepcopy])
def test_eligibility_of_a_copy(how):
    """Read before the copy takes a step. Caught: a copy without the delays."""
    net = network((EACH,), rule=M.MSTDP)
    run(net, random_spikes(20, 2, SOURCE), reward=0.5)
    e = connection(net).update_rule.eligibility
    assert e.any() and torch.equal(connection(how(net)).update_rule.eligibility, e)


def test_synapses_that_tire_join_and_leave_during_a_run():
    """What is under way then still arrives, in the size it was sent with.

    Caught: a new, empty buffer; an old one used again after the feature was away.
    """
    spikes = random_spikes(30, 1, SOURCE).flatten(2)
    conn = connection(network((EACH,), 1))
    halving = tf.ShortTermPlasticity("s", U=0.5, tc_rec=1e-3, tc_facil=0.0)
    sent = torch.zeros(30, 1, 6)
    for t, s in enumerate(spikes):
        if t in (8, 22):
            conn.append_pipeline(halving)
        elif t == 15:
            conn.remove_pipeline(halving)
        there = 8 <= t < 15 or t >= 22
        sent[t] = s * (0.5 if there else 1.0)
        out = conn.compute(s.view(1, *SOURCE))
        if not there or t < 22:
            size = sent if there else spikes.float()
        else:  # joined at 22: what was under way counts in full
            size = torch.cat((spikes[:22].float(), sent[22:]))
        late = by_single_synapses(size[: t + 1], EACH, W)
        torch.testing.assert_close(out, late[t])


def test_a_delay_put_in_the_place_of_another():
    """By hand, in the list. Caught: the delays of the one that was there."""
    conn = connection(network((EACH, 9.0)))
    one, two = conn.pipeline[0], tf.Delay("e", EACH + 2)
    spikes = random_spikes(12, 2, SOURCE)
    conn.compute(spikes[0])
    conn.remove_pipeline(one)
    conn.insert_pipeline(two, 0)
    conn.compute(spikes[0])
    conn.pipeline[0] = one
    conn.reset_state_variables()
    late = by_single_synapses(spikes, EACH, W)
    for s, expected in zip(spikes, late):
        torch.testing.assert_close(conn.compute(s), expected)


def test_set_to_a_number_and_types():
    """Caught: a number that turns the synapses into neurons; delays that take the type of
    the weights."""
    net = network((EACH,))
    connection(net).pipeline[0].value = 4.0
    spikes = random_spikes(20, 2, SOURCE)
    late = by_single_synapses(spikes, torch.full((6, 4), 4.0), W)
    torch.testing.assert_close(run(net, spikes)[1:], late[:-1])
    for kind in ("double", "half", "bfloat16"):
        conn = connection(network((EACH,)))
        getattr(conn, kind)()
        out = conn.compute(spikes[0])
        assert (
            out.dtype == conn.w.dtype and conn.pipeline[0].value.dtype == torch.float32
        )


def test_in_and_out_of_inference_mode(way):
    """Caught: a large matrix made in inference mode and written outside."""
    spikes = random_spikes(40, 2, SOURCE)
    whole = run(network((EACH,), rule=M.PostPre), spikes)
    net = network((EACH,), rule=M.PostPre)
    with torch.inference_mode():
        first = run(net, spikes[:20])
    given = torch.cat((first, run(net, spikes[20:])))
    torch.testing.assert_close(given, whole, rtol=1e-5, atol=1e-5)


def test_a_gradient_after_inference_mode(way):
    """Caught: the places in the large matrix made in inference mode."""
    spikes = random_spikes(20, 2, SOURCE)
    conn = connection(network((EACH,)))
    with torch.inference_mode():
        for s in spikes:
            conn.compute(s)
    conn.w.requires_grad_(True)
    conn.compute(spikes[0]).sum().backward()
    past = torch.cat((spikes, spikes[:1])).flatten(2).float().sum(1)  # of both samples
    expected = past[(20 - EACH.long()), torch.arange(6).view(-1, 1)]
    torch.testing.assert_close(conn.w.grad, expected)


@needs_gpu
@pytest.mark.parametrize("batch", [1, 16])
@pytest.mark.parametrize("rule", RULES)
def test_on_a_graphics_card(rule, batch):
    """Moved there halfway, a network goes on as on the processor. No draws: the target is
    not random except for ``Rmax``, whose spikes are given by the voltage alone here.

    Caught: entries left on the processor.
    """
    spikes, results = random_spikes(60, batch, SOURCE), []
    for to in ("cpu", "cuda"):
        torch.manual_seed(1)
        net = network((EACH,), batch, rule=rule)
        run(net, spikes[:30], reward=0.5)
        net.to(to)
        for monitor in net.monitors.values():
            monitor.reset_state_variables()
        arrived = run(net, spikes[30:].to(to), reward=0.5)
        results.append((arrived[:1].cpu(), connection(net).w.cpu()))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=1e-5, atol=1e-5)
    if rule is not M.Rmax:  # the two devices draw other spikes
        torch.testing.assert_close(results[0][1], results[1][1], rtol=1e-5, atol=1e-5)


def test_taken_out_and_put_back():
    """Caught: the shape of the delays left behind, or without delays after the return;
    ``sparse_compute`` forgotten."""
    spikes = random_spikes(20, 2, SOURCE)
    net = network((EACH,), rule=M.PostPre)
    net.learning = False
    conn, delay = connection(net), connection(net).pipeline[0]
    plain = conn.topology.plain
    conn.sparse_compute = True
    late = by_single_synapses(spikes, EACH, W)
    run(net, spikes)
    conn.remove_pipeline(delay)
    assert conn.topology is plain and conn.sparse_compute
    net.reset_state_variables()
    torch.testing.assert_close(
        run(net, spikes)[-19:], (spikes.flatten(2).float() @ W)[:-1]
    )
    for put in (conn.append_pipeline, conn.pipeline.append):
        put(delay)
        net.reset_state_variables()
        torch.testing.assert_close(run(net, spikes)[-19:], late[:-1])
        conn.pipeline.remove(delay)


# --------------------------------------------------------------------------- #
# What is refused                                                             #
# --------------------------------------------------------------------------- #


def test_what_is_refused(monkeypatch):
    """Caught: each check left out."""
    spikes = random_spikes(3, 2, SOURCE)
    layers = Input(shape=(1, 4, 4)), LIFNodes(shape=(2, 3, 3))
    delay = tf.Delay("d", torch.ones(2, 1, 2, 2))
    with pytest.raises(ValueError, match="needs the Dense shape itself, not Conv"):
        weight = tf.Weight("w", torch.ones(2, 1, 2, 2))
        T.MulticompartmentConnection(
            *layers, "cpu", [delay, weight], topology=Conv(kernel_size=2)
        )

    class Own(Dense):
        pass

    layers = Input(6), LIFNodes(4)
    with pytest.raises(ValueError, match="needs the Dense shape itself, not Own"):
        T.MulticompartmentConnection(
            *layers, "cpu", [tf.Delay("d", EACH), tf.Weight("w", W)], topology=Own()
        )
    shape = Dense()
    for error in (contextlib.nullcontext(), pytest.raises(ValueError, match="shape")):
        with error:  # a shape belongs to one connection, also behind a delay
            features = [tf.Delay("d", EACH), tf.Weight("w", W.clone())]
            T.MulticompartmentConnection(*layers, "cpu", features, topology=shape)
    net = network((EACH,))
    with pytest.raises(ValueError, match="takes the mean"):
        connection(net).append_pipeline(tf.MeanField("m"))
    ann = [torch.rand(3, 2), torch.rand(2, 1)]
    with pytest.raises(ValueError, match="one row of spikes"):
        connection(net).append_pipeline(
            tf.AdaptationBaseSynapsHistory("a", torch.ones(6, 4), ann_values=ann)
        )
    run(net, spikes)  # as before
    with pytest.raises(ValueError, match="built with a delay per synapse"):
        connection(net).pipeline[0].value = torch.ones(SOURCE)
        run(net, spikes)
    net = network((torch.ones(SOURCE), 9.0))
    with pytest.raises(ValueError, match="nor given as one per synapse"):
        connection(net).pipeline[0].value = EACH
        run(net, spikes)
    monkeypatch.setattr("bindsnet.network.shapes.dense.LARGEST_DENSE", 20)
    with pytest.raises(ValueError, match="too much memory"):
        network((EACH,))


def test_one_target_and_a_source_in_a_column():
    """``[n, 1]`` is the form of both kinds; they are the same then.

    Caught: a delay for every neuron refused, or read as something else, or as one for
    every synapse, which takes longer.
    """
    source, target = Input(shape=(3, 1)), LIFNodes(1)
    delay = tf.Delay("d", torch.tensor([[2.0], [0.0], [1.0]]))
    weight = tf.Weight("w", torch.tensor([[1.0], [2.0], [4.0]]))
    conn = T.MulticompartmentConnection(source, target, "cpu", [delay, weight])
    conn.dt = 1.0
    assert not delay.per_synapse
    ones, none = torch.ones(1, 3, 1).bool(), torch.zeros(1, 3, 1).bool()
    assert [conn.compute(s).item() for s in (ones, none, none, none)] == [2, 4, 1, 0]
