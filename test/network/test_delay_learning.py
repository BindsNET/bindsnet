"""``DelaySTDP``, delays that learn (Dominijanni et al. 2025, arXiv:2506.14984, eqs. 11, 12
and Table 1).

It is compared with the closed form of the paper's Table 1 and with a loop over single
synapses, which keeps every spike time and shares no code with the library. Each docstring
names the deliberate wrong changes that its test was seen to catch.
"""

import copy
import math

import pytest
import torch
from test_delay import SOURCE, TARGET, W, needs_gpu, random_spikes

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes

N, K = W.shape
TAU = 10.0
START = torch.rand(N, K, generator=torch.Generator().manual_seed(3)) * 6
RULES = [None, M.PostPre, M.DiehlAndCook]


def network(
    nu=(0.3, 0.4),
    batch=1,
    rule=M.PostPre,
    start=START,
    longest=6.0,
    additive=False,
    dt=1.0,
    weight_first=False,
    learns=True,
    reduction=None,
):
    net = Network(dt=dt, batch_size=batch)
    traces = dict(traces=True, traces_additive=additive, tc_trace=TAU)
    net.add_layer(Input(shape=SOURCE, **traces), "in")
    net.add_layer(LIFNodes(shape=TARGET, thresh=-64.5, refrac=0, **traces), "out")
    options = dict(learning_rule=M.DelaySTDP, nu=nu, reduction=reduction)
    options = options if learns else {}
    delay = tf.Delay("d", start.clone(), max_delay=longest, **options)
    options = {} if rule is None else {"nu": (0.01, 0.02)}
    weight = tf.Weight("w", W.clone(), learning_rule=rule, range=[-2.0, 2.0], **options)
    features = [weight, delay] if weight_first else [delay, weight]
    conn = T.MulticompartmentConnection(*net.layers.values(), "cpu", features)
    net.add_connection(conn, "in", "out")
    net.add_monitor(Monitor(net.layers["out"], ["s"]), "out")
    return net


def parts(net):
    conn = net.connections["in", "out"]
    return next(f for f in conn.pipeline if f.name == "d"), conn


def run(net, spikes):
    net.run({"in": spikes.clone()}, time=len(spikes) * net.dt)
    return net.monitors["out"].get("s").flatten(2)


def one_by_one(fired_in, fired_out, d, w, nu, rule, additive, longest, dt=1.0):
    """Delays and weights after ``[time, batch, neuron]`` spikes of both layers, one synapse
    after another. A trace is a sum over the spike times, or that of the last spike."""
    d, w = d.double().clone(), w.double().clone()
    keep = math.exp(-dt / TAU)
    steps, batch = fired_in.shape[:2]

    def trace(spikes, t):
        ages = [t - q for q in range(t + 1) if spikes[q]]
        return (
            sum(keep**a for a in ages) if additive else keep ** min(ages, default=1e9)
        )

    for i in range(N):
        for j in range(K):
            for t in range(steps):
                late = t - math.floor(float(d[i, j]) / dt + 0.5)
                more_d = more_w = 0.0
                for b in range(batch):
                    a, z = fired_in[:, b, i].tolist(), fired_out[:, b, j].tolist()
                    arrives = late >= 0 and a[late]
                    x_in = trace(a, late) if late >= 0 else 0.0
                    if arrives:
                        more_d += nu[0] * trace(z, t)
                        more_w -= 0.01 * trace(z, t)
                    if z[t]:
                        more_d -= nu[1] * x_in
                        more_w += 0.02 * x_in
                if rule is M.PostPre:
                    w[i, j] = min(max(float(w[i, j]) + more_w, -2.0), 2.0)
                d[i, j] = min(max(float(d[i, j]) + more_d, 0.0), longest)
    return d.float(), w.float()


# --------------------------------------------------------------------------- #
# The paper                                                                   #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("post, sign", [(2, 1), (7, 1), (13, -1)])
def test_table_1(post, sign):
    """One pair: the source fires at 5 ms with a delay of 4 ms. The target fires before
    that, or on the way, and the delay grows when the spike arrives; or after the arrival,
    and it shrinks when the target fires.

    Caught: the two signs or the two rates exchanged; the plain spikes or the plain trace
    read; the change made at another step.
    """
    net = network(nu=(0.02, 0.05), rule=None, start=torch.full((N, K), 4.0))
    delay, conn = parts(net)
    source, target = net.layers["in"], net.layers["out"]
    seen = []
    for t in range(16):
        s = torch.zeros(1, *SOURCE, dtype=torch.bool)
        s[...] = t == 5
        source.forward(s)
        target.s = torch.full((1, *TARGET), t == post)
        target.x = target.x * target.trace_decay
        target.x[target.s] = 1.0
        conn.compute(source.s)
        conn.update(learning=True)
        seen.append(float(delay.value[0, 0]))
        assert (delay.value == delay.value[0, 0]).all()
    size = 0.02 if sign > 0 else -0.05
    at = 9 if sign > 0 else post
    expected = 4 + size * math.exp(-abs(post - 9) / TAU)
    assert seen[:at] == [4.0] * at
    assert seen[at:] == pytest.approx([expected] * (16 - at), abs=1e-6)


@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("rule", [None, M.PostPre])
def test_against_single_synapses(rule, batch, additive, dt):
    """Weights and delays learn together, for many spikes and samples.

    Caught: the delay changed before the weights; the second pair read after the first
    change; samples mixed or averaged; the bounds left out; delays in steps.
    """
    spikes, nu = random_spikes(50, batch, SOURCE), (0.5 / batch, 0.6 / batch)
    net = network(nu, batch, rule, additive=additive, dt=dt)
    out = run(net, spikes)
    delay, conn = parts(net)
    d, w = one_by_one(spikes.flatten(2), out, START, W, nu, rule, additive, 6.0, dt)
    torch.testing.assert_close(delay.value.data, d, atol=1e-4, rtol=0)
    torch.testing.assert_close(conn.w.data, w, atol=1e-4, rtol=0)
    assert (delay.value - START).abs().mean() > 0.2
    at_an_end = (delay.value == 0) | (delay.value == 6)
    assert at_an_end.any() and not at_an_end.all()


def test_a_spike_seen_twice():
    """Eq. 20: a delay that grows over a rounding edge delivers its spike again in the next
    step, and no third time.

    Caught: the delay kept in whole steps.
    """
    net = network(nu=(0.3, 0.0), rule=None, start=torch.full((N, K), 3.4), longest=9.0)
    delay, conn = parts(net)
    source, target = net.layers["in"], net.layers["out"]
    seen = []
    for t in range(10):
        source.forward(torch.full((1, *SOURCE), t == 0))
        target.x = torch.ones(1, *TARGET)
        target.s = torch.zeros(1, *TARGET, dtype=torch.bool)
        conn.compute(source.s)
        conn.update(learning=True)
        seen.append(round(float(delay.value[0, 0]), 4))
    assert seen == [3.4, 3.4, 3.4, 3.7, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]


# --------------------------------------------------------------------------- #
# Beside the other parts                                                      #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("rule", RULES)
def test_rates_of_0_and_no_learning(rule):
    """Bit for bit a network with fixed delays; and ``learning=False`` changes nothing.

    Caught: a default rate in the place of 0.
    """
    spikes, results = random_spikes(60, 2, SOURCE), []
    with pytest.warns(UserWarning, match="nu is set to"):
        still = network((0.0, 0.0), 2, rule)
    for net in (still, network(batch=2, rule=rule, learns=False)):
        results.append((run(net, spikes), parts(net)[1].w.data, parts(net)[0].value))
    for a, b in zip(*results, strict=True):
        assert torch.equal(a, b)
    net = network(batch=2, rule=rule)
    net.train(False)
    run(net, spikes)
    assert torch.equal(parts(net)[0].value.data, START)


@pytest.mark.parametrize("rule", RULES)
def test_order_in_the_pipeline(rule):
    """The weights learn from the delays of the start of the step, wherever the ``Delay``
    stands.

    Caught: features updated in the order of the pipeline.
    """
    spikes, results = random_spikes(60, 2, SOURCE), []
    for first in (False, True):
        net = network(batch=2, rule=rule, weight_first=first)
        results.append((run(net, spikes), parts(net)[1].w.data, parts(net)[0].value))
    for a, b in zip(*results, strict=True):
        assert torch.equal(a, b)


def test_a_new_longest_delay():
    """It is the new bound, also for a network that ran; and a shorter one is refused while
    a delay is above it.

    Caught: the bound of the start kept; the check left out after learning.
    """
    net = network(nu=(0.5, 0.0))
    run(net, random_spikes(60, 1, SOURCE))
    delay = parts(net)[0]
    assert delay.value.max() == 6
    delay.max_delay = 9.0
    run(net, random_spikes(60, 1, SOURCE))
    assert 6 < delay.value.max() <= 9
    parts(net)[1].update(learning=True)  # as in the middle of a run
    delay.max_delay = 5.0
    with pytest.raises(ValueError, match="from 0 to max_delay = 5 ms"):
        run(net, random_spikes(5, 1, SOURCE))


@pytest.mark.parametrize("batch", [1, 3])
def test_the_ways_to_compute(batch, monkeypatch):
    """While delays learn, another way may be the fastest; each gives the same.

    Caught: the kept delays in use or places not made again after a change.
    """
    from bindsnet.network.shapes.dense import _DenseArrivals as Shape

    spikes, results = random_spikes(60, batch, SOURCE), []
    for way in ("entries", "product", "target", "arrivals"):
        with monkeypatch.context() as m:
            pick = {"target": lambda c: "targets" if "targets" in c else "target"}
            m.setattr(Shape, "_cheapest", lambda _, c: pick.get(way, lambda c: way)(c))
            net = network(batch=batch)
            results.append((run(net, spikes), parts(net)[0].value, parts(net)[1].w))
    for other in results[1:]:
        for a, b in zip(results[0], other, strict=True):
            torch.testing.assert_close(a.float(), b.float(), atol=1e-4, rtol=0)


def test_rates_per_synapse():
    """Caught: rates per synapse taken for one number."""
    some = torch.zeros(N, K)
    some[1, 2] = some[4, 0] = 0.4
    net = network((torch.zeros(N, K), some))
    run(net, random_spikes(60, 1, SOURCE))
    changed = (parts(net)[0].value != START).nonzero().tolist()
    assert changed == [[1, 2], [4, 0]]


def test_parts_of_a_run_files_and_copies():
    """A run in two parts, with a file or a copy between them, is one run.

    Caught: learned delays that are not saved.
    """
    spikes = random_spikes(60, 1, SOURCE)
    whole = network()
    run(whole, spikes)
    first = network()
    run(first, spikes[:30])
    other = network()
    other.load_state_dict(copy.deepcopy(first.state_dict()))
    for net in (copy.deepcopy(first), other, first):
        run(net, spikes[30:])
        assert torch.equal(parts(net)[0].value, parts(whole)[0].value)
        assert torch.equal(parts(net)[1].w, parts(whole)[1].w)
    learned = parts(first)[0].value.clone()
    first.reset_state_variables()
    assert torch.equal(parts(first)[0].value, learned)


def test_defaults_are_those_of_the_paper():
    """Table 4. Caught: the rates of the base class."""
    net = network(nu=None)
    assert parts(net)[0].learning_rule.nu.tolist() == pytest.approx([1.2e-4, 1.2e-2])


@pytest.mark.parametrize(
    "value, rule, message",
    [
        (3.0, M.DelaySTDP, "per synapse can learn"),
        (torch.ones(SOURCE), M.DelaySTDP, "per synapse can learn"),
        (START, M.PostPre, "learn by DelaySTDP"),
    ],
)
def test_refused(value, rule, message):
    """Caught: each check left out."""
    layers = Input(shape=SOURCE, traces=True), LIFNodes(shape=TARGET, traces=True)
    delay = tf.Delay("d", value, max_delay=6.0, learning_rule=rule)
    with pytest.raises(ValueError, match=message):
        T.MulticompartmentConnection(*layers, "cpu", [delay, tf.Weight("w", W.clone())])


def small(rule, *more, start=2.0, nu=(0.0, 1.0), **options):
    """One neuron that fires at 1 ms, and a delay of 2 ms to one that fires at 3 ms."""
    net = Network()
    net.add_layer(Input(1, traces=True), "in")
    net.add_layer(Input(1, traces=True), "out")
    value = torch.full((1, 1), start)
    delay = tf.Delay("d", value, max_delay=5.0, learning_rule=M.DelaySTDP, nu=nu)
    weight = tf.Weight(
        "w", torch.zeros(1, 1), range=[-9.0, 9.0], learning_rule=rule, nu=(1.0, 1.0)
    )
    weight.kwargs.update(options)
    parent = {"delay": delay, "weight": weight}
    features = [delay, weight, *(tf.Updating(k, parent[k]) for k in more)]
    conn = T.MulticompartmentConnection(*net.layers.values(), "cpu", features)
    net.add_connection(conn, "in", "out")
    a = (torch.arange(8) == 1).view(8, 1, 1)
    net.run({"in": a, "out": a.roll(2, 0)}, time=8, reward=1.0)
    return weight.value.item(), delay.value.item()


@pytest.mark.parametrize("rule, more", [(M.MSTDPET, {}), (M.MSTDP, {"zero_lag": True})])
def test_reward_rules(rule, more):
    """Florian's P+ z + P- s for a spike that arrives when the target fires: 1 - 1 = 0."""
    assert small(rule, **more) == pytest.approx((0.0, 1.0), abs=1e-6)


def test_refused_beside_delays_that_learn():
    """``MSTDP`` reads the step before with the delays of this one (weight 0.95 in place of
    0), and ``Updating`` moves a change of delays or weights into the middle of a step.

    Caught: each check left out.
    """
    with pytest.raises(ValueError, match="MSTDPET or zero_lag=True"):
        small(M.MSTDP)
    for more in ("delay", "weight"):
        with pytest.raises(ValueError, match="does not go with '" + more):
            small(M.PostPre, more)


def test_a_value_set_by_hand():
    """The tensor that was given stays as it is, and what is written between two runs is
    checked, also through ``.data``.

    Caught: the tensor itself taken; the check left out after learning.
    """
    net, given = network(), START.clone()
    delay = parts(net)[0]
    delay.value = given
    run(net, random_spikes(60, 1, SOURCE))
    assert torch.equal(given, START) and not torch.equal(delay.value.data, START)
    for wrong in (50.0, -3.0):
        delay.value.data[0, 0] = wrong
        with pytest.raises(ValueError, match="from 0 to max_delay"):
            run(net, random_spikes(5, 1, SOURCE))


def test_reduction():
    """The mean over the samples, by the loop with rates divided by their number.

    Caught: ``reduction`` not passed on, or not used.
    """
    spikes = random_spikes(50, 3, SOURCE)
    net = network((0.6, 0.6), 3, None, reduction=torch.mean)
    out = run(net, spikes)
    d, _ = one_by_one(spikes.flatten(2), out, START, W, (0.2, 0.2), None, False, 6.0)
    torch.testing.assert_close(parts(net)[0].value.data, d, atol=1e-4, rtol=0)


def test_only_for_a_delay():
    """Caught: the check left out."""
    layers = Input(shape=SOURCE, traces=True), LIFNodes(shape=TARGET, traces=True)
    weight = tf.Weight("w", W.clone(), learning_rule=M.DelaySTDP, nu=(0.1, 0.1))
    with pytest.raises(ValueError, match="value of a Delay"):
        T.MulticompartmentConnection(*layers, "cpu", [weight])
    layers = Input(shape=SOURCE), LIFNodes(shape=TARGET, traces=True)
    delay = tf.Delay("d", START.clone(), learning_rule=M.DelaySTDP)
    with pytest.raises(ValueError, match="spike traces"):
        T.MulticompartmentConnection(*layers, "cpu", [delay, tf.Weight("w", W.clone())])


@needs_gpu
def test_graphics_card():
    """Caught: a tensor left on the processor."""
    spikes, results = random_spikes(60, 2, SOURCE), []
    for device in ("cpu", "cuda"):
        net = network(batch=2)
        net.to(device)
        net.run({"in": spikes.to(device)}, time=60)
        delay, conn = parts(net)
        results.append((delay.value.cpu(), conn.w.cpu()))
    for a, b in zip(*results, strict=True):
        torch.testing.assert_close(a.data, b.data, atol=1e-4, rtol=0)
