"""``MSTDP`` for the weights beside ``DelaySTDP`` for the delays of the same synapses.

The reward of a step meets the eligibility of the step before (Florian 2007, *Neural
Comput.* 19:1468, eqs. 3.9 to 3.12), which belongs to the delays of that step, not to those
that came out of it. It is compared with a loop over single synapses that shares no code
with the library. Each docstring names the deliberate wrong changes that its test was seen
to catch.
"""

import copy
import io
import math

import pytest
import torch
from test_delay import SOURCE, TARGET, W, needs_gpu, random_spikes
from test_delay_learning import START, small

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.shapes.dense import _DenseArrivals

N, K = W.shape
TAU, TC_PLUS, TC_MINUS = 10.0, 8.0, 15.0  # of the layers, of P+ and of P-
LONGEST = 6.0
STEPS = 40


def network(
    batch=1,
    dt=1.0,
    additive=False,
    learns=True,
    nu=0.03,
    delay_nu=(0.5, 0.6),
    weight=None,
    device="cpu",
    longest=LONGEST,
    **options,
):
    net = Network(dt=dt, batch_size=batch)
    traces = dict(traces=True, traces_additive=additive, tc_trace=TAU)
    net.add_layer(Input(shape=SOURCE, **traces), "in")
    net.add_layer(LIFNodes(shape=TARGET, thresh=-64.5, refrac=0, **traces), "out")
    late = dict(learning_rule=M.DelaySTDP, nu=[x / batch for x in delay_nu])
    late = late if learns else {}
    delay = tf.Delay("d", START.clone(), max_delay=longest, **late)
    options = {"tc_plus": TC_PLUS, "tc_minus": TC_MINUS, **options}
    weight = W.clone() if weight is None else weight
    feature = tf.Weight(
        "w", weight, learning_rule=M.MSTDP, range=[-1.0, 1.0], nu=(nu, nu), **options
    )
    conn = T.MulticompartmentConnection(*net.layers.values(), device, [delay, feature])
    net.add_connection(conn, "in", "out")
    net.add_monitor(Monitor(net.layers["out"], ["s"]), "out")
    return net.to(device)


def parts(net):
    conn = net.connections["in", "out"]
    return conn.pipeline[0], conn


def learned(net):
    delay, conn = parts(net)
    w = conn.w.data
    return delay.value.data.cpu(), (w.to_dense() if w.is_sparse else w).cpu()


def run(net, spikes, reward, **options):
    """One step at a time, each with its own reward. Returns the spikes of the targets."""
    fired = []
    device = parts(net)[1].w.device
    for s, r in zip(spikes.to(device), reward, strict=True):
        net.run({"in": s.unsqueeze(0).clone()}, time=net.dt, reward=r, **options)
        fired.append(net.layers["out"].s.flatten(1).cpu().clone())
    return torch.stack(fired)


def rewards(steps=STEPS, *shape, seed=1):
    return torch.randn(steps, *shape, generator=torch.Generator().manual_seed(seed))


def one_by_one(
    fired_in,
    fired_out,
    reward,
    *,
    nu=0.03,
    delay_nu=(0.5, 0.6),
    additive=False,
    dt=1.0,
    learning=None,
    a_plus=1.0,
    a_minus=-1.0,
    average=0,
    continues=False,
    reduce=sum,
    zero_lag=False,
    start=(START, W),
):
    """Delays and weights after ``[time, batch, neuron]`` spikes of both layers, one synapse
    after another, in double precision.

    P+ and P- are sums over the spikes of every step in which the rule learned: P+ over
    those that a synapse with the present delay would have received. ``reward`` broadcasts
    to ``[time, batch, source, target]``.
    """
    steps, batch = fired_in.shape[:2]
    form = (steps, batch, N, K)
    reward = torch.as_tensor(reward).double().expand(form).tolist()
    learning = [True] * steps if learning is None else learning
    nu = torch.as_tensor(nu).double().expand(N, K).tolist()
    d, w = (x.double().clone() for x in start)
    keep, plus, minus = (math.exp(-dt / tc) for tc in (TAU, TC_PLUS, TC_MINUS))

    def trace(spikes, t):  # of a layer: a sum, or the last spike only
        ages = [t - q for q in range(t + 1) if spikes[q]]
        if additive:
            return sum(keep**a for a in ages)
        return keep ** ages[-1] if ages else 0.0

    def summed(spikes, times, late, kept):  # over the steps that were learned
        return sum(
            kept ** (len(times) - 1 - k)
            for k, q in enumerate(times)
            if q >= late and spikes[q - late]
        )

    for i in range(N):
        for j in range(K):
            pre = [fired_in[:, b, i].tolist() for b in range(batch)]
            post = [fired_out[:, b, j].tolist() for b in range(batch)]
            before, times, changes = None, [], []
            for t in range(steps):
                if not learning[t]:
                    continue
                times.append(t)
                late = math.floor(float(d[i, j]) / dt + 0.5)
                arrives = [t >= late and p[t - late] for p in pre]
                now = [
                    a_plus * summed(pre[b], times, late, plus) * post[b][t]
                    + a_minus * summed(post[b], times, 0, minus) * arrives[b]
                    for b in range(batch)
                ]
                used, before = (now if zero_lag else before), now
                change = 0.0
                if used is not None:
                    change = reduce(reward[t][b][i][j] * used[b] for b in range(batch))
                if average:
                    changes.append(change)
                    full = len(changes) % average == 0
                    change = sum(changes[-average:]) / average
                    change = change if continues or full else 0.0
                w[i, j] = min(max(float(w[i, j]) + nu[i][j] * change, -1.0), 1.0)
                more = 0.0
                for b in range(batch):
                    if arrives[b]:
                        more += delay_nu[0] / batch * trace(post[b], t)
                    if post[b][t] and t >= late:
                        more -= delay_nu[1] / batch * trace(pre[b], t - late)
                d[i, j] = min(max(float(d[i, j]) + more, 0.0), LONGEST)
    return d.float(), w.float()


def assert_as_the_loop(net, spikes, out, reward, **options):
    expected = one_by_one(spikes.flatten(2), out, reward, **options)
    for a, b in zip(learned(net), expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=0)
    start_d, start_w = options.get("start", (START, W))
    assert (expected[0] - start_d).abs().mean() > 0.2  # both have learned
    assert (expected[1] - start_w).abs().mean() > 0.01


# --------------------------------------------------------------------------- #
# One pair                                                                    #
# --------------------------------------------------------------------------- #


def pair(fires, nu=(0.0, 1.0)):
    """A source spike at 1 ms, 2 ms on the way, and a target spike at ``fires`` ms."""
    net = Network()
    for name in ("in", "out"):
        net.add_layer(Input(1, traces=True), name)
    late = dict(max_delay=5.0, learning_rule=M.DelaySTDP, nu=nu)
    delay = tf.Delay("d", torch.full((1, 1), 2.0), **late)
    weight = tf.Weight(
        "w", torch.zeros(1, 1), range=[-9.0, 9.0], learning_rule=M.MSTDP, nu=(1.0, 1.0)
    )
    conn = T.MulticompartmentConnection(*net.layers.values(), "cpu", [delay, weight])
    net.add_connection(conn, "in", "out")
    source, target = net.layers.values()
    for t in range(10):
        # By hand: in a run the synapse would add its output to the target's input.
        source.forward(torch.full((1, 1), t == 1))
        target.forward(torch.full((1, 1), t == fires))
        conn.compute(source.s)
        conn.update(learning=True, reward=1.0)
    return weight.value.item(), delay.value.item()


KEEP = math.exp(-1 / 20)


@pytest.mark.parametrize(
    "target, weight, delay",
    [(3, 0.0, 1.0), (4, KEEP, 2 - KEEP), (2, -KEEP, 2.0)],
    ids=["together", "after", "before"],
)
def test_one_pair(target, weight, delay):
    """The spike arrives at 3 ms. The target fires then, and P+ z + P- s is 1 - 1; a step
    later, and it is P+; or a step before, and it is P-.

    Caught: the eligibility read with the delays of the next step (0.951 for the first).
    """
    assert pair(target) == pytest.approx((weight, delay), abs=1e-6)


def test_a_spike_seen_again():
    """Eq. 20 of Dominijanni et al. 2025: the delay grows by more than half a step each time,
    so the same spike arrives at 3, 4, 5 and 6 ms, and then has the longest delay. The
    target fired at 2 ms, so each arrival costs what P- is by then.

    Caught: the eligibility read with the delays of the next step.
    """
    weight, delay = pair(2, nu=(1.0, 0.0))
    assert weight == pytest.approx(-sum(KEEP**k for k in (1, 2, 3, 4)), abs=1e-6)
    assert delay == 5.0


# --------------------------------------------------------------------------- #
# Against the loop                                                            #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("dt", [0.5, 1.0])
@pytest.mark.parametrize("additive", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
def test_against_single_synapses(batch, additive, dt):
    """Another reward at each step.

    Caught: the delays of the next step, of the start or of two steps before; the reward of
    another step.
    """
    spikes, reward = random_spikes(STEPS, batch, SOURCE), rewards()
    net = network(batch, dt, additive)
    out = run(net, spikes, reward.tolist())
    reward = reward.view(-1, 1, 1, 1)
    assert_as_the_loop(net, spikes, out, reward, additive=additive, dt=dt)


RATES = torch.rand(N, K, generator=torch.Generator().manual_seed(8)) * 0.05
CASES = {
    "per sample": (dict(), (3, 1, 1), dict()),
    "per target": (dict(), (K,), dict()),
    "per synapse": (dict(), (N, K), dict()),
    "all": (dict(), (3, N, K), dict()),
    "rates": (dict(nu=RATES), (1,), dict(nu=RATES)),
    "rates, per sample": (dict(nu=RATES), (3, 1, 1), dict(nu=RATES)),
    "average": (dict(average_update=4), (1,), dict(average=4)),
    "average, each step": (
        dict(average_update=4, continues_update=True, nu=RATES),
        (3, 1, 1),
        dict(average=4, continues=True, nu=RATES),
    ),
    "mean": (
        dict(reduction=torch.mean, nu=0.09),
        (3, 1, 1),
        dict(reduce=lambda x: sum(x) / 3, nu=0.09),
    ),
    "largest": (dict(reduction=torch.amax), (3, 1, 1), dict(reduce=max)),
    "no lag": (dict(zero_lag=True), (3, 1, 1), dict(zero_lag=True)),
}


@pytest.mark.parametrize("case", CASES)
def test_options(case):
    """A reward for each sample, target or synapse; rates per synapse; averages; reductions
    that need each sample.

    Caught: samples summed before the reward or the reduction; the delays of the next step
    in any one of the three ways to add a change.
    """
    options, form, expected = CASES[case]
    spikes, reward = random_spikes(STEPS, 3, SOURCE), rewards(STEPS, *form)
    net = network(3, **options)
    out = run(net, spikes, reward)
    reward = reward.view(STEPS, *[1] * (3 - len(form)), *form)
    assert_as_the_loop(net, spikes, out, reward, **expected)


def test_sizes_of_the_traces():
    """``a_plus`` and ``a_minus``. Caught: either left out."""
    spikes, reward = random_spikes(STEPS, 2, SOURCE), rewards()
    net, sizes = network(2), dict(a_plus=0.6, a_minus=-1.4)
    out = run(net, spikes, reward.tolist(), **sizes)
    assert_as_the_loop(net, spikes, out, reward.view(-1, 1, 1, 1), **sizes)


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("way", ["entries", "product", "target", "arrivals"])
def test_the_ways_to_compute(way, batch, monkeypatch):
    """Caught: what was made of the delays of one step used for those of another."""
    pick = {"target": lambda c: "targets" if "targets" in c else "target"}
    choose = pick.get(way, lambda c: way)
    monkeypatch.setattr(_DenseArrivals, "_cheapest", lambda _, c: choose(c))
    spikes, reward = random_spikes(STEPS, batch, SOURCE), rewards(STEPS, batch, 1, 1)
    net = network(batch)
    out = run(net, spikes, reward)
    assert_as_the_loop(net, spikes, out, reward)


@pytest.mark.parametrize("batch", [1, 3])
def test_sparse_weights(batch):
    """Half of the weights stored: each learns as in the loop. In the middle of the run the
    other half takes their place, and the next step gives them their own eligibility.

    Caught: stored weights that read the delays of the next step.
    """
    there = torch.rand(N, K, generator=torch.Generator().manual_seed(2)) < 0.5
    first, second = (W * there).to_sparse(), (W * ~there).to_sparse()
    spikes, reward = random_spikes(STEPS, batch, SOURCE), rewards(STEPS, batch, 1, 1)
    net, at = network(batch, weight=first, sparse=True), 15
    out = [run(net, spikes[:at], reward[:at])]
    halfway = learned(net)[1]
    parts(net)[1].pipeline[1].value = second.to_dense()[None].to_sparse()
    out.append(run(net, spikes[at:], reward[at:]))
    d, w = learned(net)

    def loop(steps, reward):
        return one_by_one(spikes[:steps].flatten(2), torch.cat(out)[:steps], reward)

    later = reward.clone()
    later[:at] = 0  # these rewards met the weights of the first half
    expected = loop(at, reward[:at])[1] * there
    torch.testing.assert_close(halfway, expected, atol=1e-4, rtol=0)
    torch.testing.assert_close(d, loop(STEPS, reward)[0], atol=1e-4, rtol=0)
    expected = loop(STEPS, later)[1] * ~there
    torch.testing.assert_close(w, expected, atol=1e-4, rtol=0)
    assert (w - W * ~there).abs().mean() > 0.01


# --------------------------------------------------------------------------- #
# Between two steps                                                           #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("on", range(22, 28))
def test_learning_off_and_on(on):
    """The rule rests while learning is off: P+, P- and the eligibility of the last learned
    step stay, and so do the delays that it belongs to. Also if the first steps do not learn.

    Caught: the delays of the next step.
    """
    spikes, reward = random_spikes(STEPS, 2, SOURCE), rewards()
    learning = [5 <= t < 18 or t >= on for t in range(STEPS)]
    net, out = network(2), []
    for t, learns in enumerate(learning):
        net.train(learns)
        out.append(run(net, spikes[t : t + 1], reward[t : t + 1].tolist()))
    reward = reward.view(-1, 1, 1, 1)
    assert_as_the_loop(net, spikes, torch.cat(out), reward, learning=learning)


@pytest.mark.parametrize("batch", [2, 3])
def test_reset_and_another_batch_size(batch):
    """After a reset, with the same or another number of samples, it is a new network with
    the weights and delays that were learned; and what the network kept of the delays is not
    written over.

    Caught: the eligibility of before the reset used after it; the kept delays set to 0.
    """
    net = network(2)
    run(net, random_spikes(STEPS, 2, SOURCE), rewards().tolist())
    start = [x.clone() for x in learned(net)]
    steps = parts(net)[1].topology._delays.clone()
    net.reset_state_variables()
    assert torch.equal(parts(net)[1].topology._delays, steps) and steps.any()
    spikes, reward = random_spikes(STEPS, batch, SOURCE, seed=4), rewards(seed=5)
    out = run(net, spikes, reward.tolist())
    # The rates of the delays are those for two samples.
    expected = one_by_one(
        spikes.flatten(2),
        out,
        reward.view(-1, 1, 1, 1),
        delay_nu=(0.5 * batch / 2, 0.6 * batch / 2),
        start=start,
    )
    for a, b in zip(learned(net), expected, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=0)


def test_another_batch_size_without_a_reset():
    """The rule starts anew, as with fixed delays: no change in the first step.

    Caught: the eligibility of the old samples used.
    """
    net = network(2)
    run(net, random_spikes(STEPS, 2, SOURCE), rewards().tolist())
    before = learned(net)[1].clone()
    run(net, random_spikes(1, 3, SOURCE), [1.0])
    assert torch.equal(learned(net)[1], before)
    run(net, random_spikes(STEPS, 3, SOURCE), rewards().tolist())
    assert not torch.equal(learned(net)[1], before)


def into_one_that_ran(net):
    other = network(2)
    run(other, random_spikes(20, 2, SOURCE, seed=9), rewards(20, seed=9).tolist())
    return through_a_file(net, other)


def through_a_file(net, other=None):
    file, other = io.BytesIO(), other or network(2)
    torch.save(net.state_dict(), file)
    file.seek(0)
    other.load_state_dict(torch.load(file))
    return other


def pickled(net):
    file = io.BytesIO()
    torch.save(net, file)  # as ``Network.save``
    file.seek(0)
    return torch.load(file, weights_only=False)


@pytest.mark.parametrize(
    "way", [through_a_file, into_one_that_ran, pickled, copy.deepcopy]
)
@pytest.mark.parametrize("at", range(12, 18))
def test_files_and_copies(way, at):
    """A run with a file or a copy in the middle is one run, bit for bit, and the network
    that was copied is not touched.

    Caught: the delays of the last step left out of the file; those of another run used.
    """
    spikes, reward = random_spikes(STEPS, 2, SOURCE), rewards().tolist()
    whole, first = network(2), network(2)
    run(whole, spikes, reward)
    run(first, spikes[:at], reward[:at])
    other = way(first)
    for net in (other, first):
        run(net, spikes[at:], reward[at:])
        for a, b in zip(learned(net), learned(whole), strict=True):
            assert torch.equal(a, b)


def test_a_file_for_fixed_delays_and_back():
    """The step after loading uses the delays of the file's last step, also where the delays
    do not learn; and a file of a network with fixed delays loads into one that learns them.

    Caught: the kept delays ignored where they do not learn.
    """
    spikes, reward = random_spikes(STEPS, 2, SOURCE), rewards().tolist()
    for at in range(12, 20):
        learns, still = network(2), network(2, learns=False)
        run(learns, spikes[:at], reward[:at])
        still.load_state_dict(learns.state_dict())
        for net in (learns, still):
            run(net, spikes[at : at + 1], reward[at : at + 1])
        assert torch.equal(learned(learns)[1], learned(still)[1])
        learns.load_state_dict(still.state_dict())
        run(learns, spikes[at + 1 :], reward[at + 1 :])


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("learns", [True, False])
def test_delays_set_between_two_steps(learns, batch):
    """Also delays that do not learn: the reward meets what arrived by the old ones.

    Caught: the delays set by hand used for the step before.
    """
    spikes, reward = random_spikes(STEPS, batch, SOURCE), rewards().tolist()
    changed, same = (network(batch, learns=learns) for _ in range(2))
    for net in (changed, same):
        run(net, spikes[:20], reward[:20])
    before = learned(changed)[1].clone()
    parts(changed)[0].value = START.flip(0)
    for net in (changed, same):
        run(net, spikes[20:21], reward[20:21])
    assert torch.equal(learned(changed)[1], learned(same)[1])
    assert not torch.equal(learned(changed)[1], before)


def test_a_new_longest_delay():
    """The rule starts anew, for it keeps one P+ for every delay that is possible.

    Caught: the old eligibility used after the change.
    """
    net = network(2)
    run(net, random_spikes(STEPS, 2, SOURCE), rewards().tolist())
    before = learned(net)[1].clone()
    parts(net)[0].max_delay = 9.0
    run(net, random_spikes(1, 2, SOURCE), [1.0])
    assert torch.equal(learned(net)[1], before)
    run(net, random_spikes(STEPS, 2, SOURCE), rewards().tolist())


@pytest.mark.parametrize("one_step", [False, True])
def test_one_long_run(one_step):
    """Many runs of one step, as in the other tests, are one run of many steps.

    Caught: the delays of the next step, except in the first step of a run.
    """
    spikes = random_spikes(STEPS, 2, SOURCE)
    whole, parted = network(2), network(2)
    whole.run({"in": spikes.clone()}, time=STEPS, reward=0.7, one_step=one_step)
    run(parted, spikes, [0.7] * STEPS, one_step=one_step)
    for a, b in zip(learned(whole), learned(parted), strict=True):
        assert torch.equal(a, b)


@pytest.mark.parametrize("longest", [0.0, 0.4, 3.0])
@pytest.mark.parametrize("then", [None, 0.0])
def test_a_delay_taken_out(longest, then):
    """Or one for all in its place. A ``Delay`` that holds no whole step leaves the rule its
    state, and the network goes on as one with no delay.

    Caught: a plain shape asked for the delays of an earlier step.
    """
    spikes, reward = random_spikes(STEPS, 2, SOURCE), rewards().tolist()
    results = []
    for learns in (True, False):
        late = dict(learning_rule=M.DelaySTDP, nu=(0.1, 0.1)) if learns else {}
        net = network(2)
        conn = parts(net)[1]
        conn.remove_pipeline(conn.pipeline[0])
        start = torch.full((N, K), longest)
        conn.insert_pipeline(tf.Delay("d", start, max_delay=longest, **late), 0)
        run(net, spikes[:20], reward[:20])
        conn.remove_pipeline(conn.pipeline[0])
        if then is not None:
            conn.insert_pipeline(tf.Delay("e", then), 0)
        run(net, spikes[20:], reward[20:])
        results.append(conn.w.data)
    if longest < 0.5:
        assert torch.equal(*results)
    assert not torch.equal(results[0], W)


def test_eligibility_can_be_read():
    """The property gives the eligibility of the last step, before and after the next one
    has delivered its spikes.

    Caught: the present delays used.
    """
    spikes, reward = random_spikes(STEPS, 2, SOURCE), rewards().tolist()
    differs = 0
    for at in range(12, 20):
        net = network(2)
        run(net, spikes[:at], reward[:at])
        conn = parts(net)[1]
        rule, w = conn.update_rule, conn.w.data.clone()
        first = rule.eligibility.clone()
        conn.compute(net.layers["in"].s)
        assert torch.equal(rule.eligibility, first)
        differs += not torch.equal(
            first, conn.topology.eligibility(*rule._past(), True)
        )
        net = network(2)
        run(net, spikes[: at + 1], reward[:at] + [0.5])
        expected = (w + 0.03 * 0.5 * first.sum(0)).clamp(-1, 1)
        torch.testing.assert_close(learned(net)[1], expected, atol=1e-6, rtol=0)
    assert differs


# --------------------------------------------------------------------------- #
# Without delays that learn, and on a graphics card                           #
# --------------------------------------------------------------------------- #


def test_delays_that_rest():
    """With rates of 0 it is a network with fixed delays, bit for bit; and while delays stay
    as they are, no second shape is made for the step before.

    Caught: a copy of the delays kept.
    """
    spikes, reward = random_spikes(STEPS, 2, SOURCE), rewards().tolist()
    with pytest.warns(UserWarning, match="nu is set to"):
        still = network(2, delay_nu=(0.0, 0.0))
    fixed = network(2, learns=False)
    for net in (still, fixed):
        run(net, spikes, reward)
    for a, b in zip(learned(still), learned(fixed), strict=True):
        assert torch.equal(a, b)
    assert parts(fixed)[1].topology._earlier is None


@needs_gpu
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("form", [(1,), (1, 1)])
def test_graphics_card(batch, form):
    """Also when the network moves in the middle of a run.

    Caught: the kept delays left on the other device.
    """
    form = (batch, *form) if len(form) == 2 else form
    spikes, reward = random_spikes(STEPS, batch, SOURCE), rewards(STEPS, *form)
    net, moves = network(batch, device="cuda"), network(batch)
    out = {
        net: run(net, spikes, reward.cuda()),
        moves: run(moves, spikes[:20], reward[:20]),
    }
    moves.to("cuda")
    out[moves] = torch.cat((out[moves], run(moves, spikes[20:], reward[20:].cuda())))
    reward = reward.view(STEPS, *[1] * (3 - len(form)), *form)
    for net, fired in out.items():
        assert_as_the_loop(net, spikes, fired, reward)


def test_not_refused():
    """The example that was wrong. Caught: the refusal left in."""
    assert small(M.MSTDP) == pytest.approx((0.0, 1.0), abs=1e-6)
