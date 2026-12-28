"""
Large dense weights on a CPU, one sample, few spikes: a pair rule then changes only the
weights of the neurons that spiked, and holds only those within the limits
(``MCC_LearningRule._few`` and ``_step_of_few``). These tests hold that way against the
formula on the whole matrix, and check when it is taken.
"""

import copy
import pickle

import numpy as np
import pytest
import torch

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.topology import MulticompartmentConnection
from bindsnet.network.topology_features import Weight, change_count

N_IN, N_OUT = 30, 20
RULES = ["PostPre", "Hebbian", "WeightDependentPostPre", "DiehlAndCook", "MSTDP"]
X_TAR, MU, REWARD = 0.2, 0.5, 0.7
BIG = 2.0**24


@pytest.fixture
def taken(monkeypatch):
    """Every network counts as large and every number of spikes as few, but a test may
    change that. The list gets one entry per step that took the way for few spikes."""
    steps = []
    way = M.MCC_LearningRule._step_of_few

    def counted(self, *args):
        steps.append(type(self).__name__)
        return way(self, *args)

    monkeypatch.setattr(M.MCC_LearningRule, "_step_of_few", counted)
    monkeypatch.setattr(M.MCC_LearningRule, "_few_from", 0)
    monkeypatch.setattr(M.MCC_LearningRule, "_few_part", float("inf"))
    return steps


def _limits(kind, g):
    wide = torch.rand(N_IN, N_OUT, generator=g) * 0.1
    return {
        "none": None,
        "numbers": (0.2, 0.6),
        "per weight": (wide + 0.1, wide + 0.5),
        "per source": (wide[:, :1] + 0.1, wide[:, :1] + 0.5),
        "per target": (wide[0] + 0.1, wide[0] + 0.5),
    }[kind]


def _connection(rule, limits, g, **options):
    source = Input(n=N_IN, traces=True, traces_additive=rule == "Rmax")
    nodes = SRM0Nodes if rule == "Rmax" else LIFNodes
    target = nodes(n=N_OUT, traces=True)
    if rule == "DiehlAndCook":
        options = dict(x_tar=X_TAR, mu=MU, **options)
    weight = Weight(
        "w",
        torch.rand(N_IN, N_OUT, generator=g) * 0.3 + 0.2,
        range=limits,
        learning_rule=getattr(M, rule),
        **{"nu": [0.05, 0.08], **options},
    )
    conn = MulticompartmentConnection(source, target, "cpu", [weight])
    conn.dt = 1.0
    return conn, weight


def _spikes(n, how_many, g):
    return (torch.rand(1, n, generator=g).argsort(1) < how_many).float()


def _show(conn, g, n_pre, n_post, values=False):
    """One time step of activity: ``n_pre`` and ``n_post`` neurons spike."""
    s_pre, s_post = _spikes(N_IN, n_pre, g), _spikes(N_OUT, n_post, g)
    if values:  # an Input layer passes any number on
        s_pre = s_pre * torch.rand(1, N_IN, generator=g) * 2
    conn.source.s = s_pre if values else s_pre.bool()
    conn.target.s = s_post.bool()
    conn.source.x = torch.rand(1, N_IN, generator=g)
    conn.target.x = torch.rand(1, N_OUT, generator=g)


def _formula(rule, w, conn, past, nu, low, high):
    """The weights after one step, before the limits, as each rule's docstring says, on
    the whole matrix in double precision."""
    x_pre, x_post = conn.source.x.double(), conn.target.x.double()
    s_pre, s_post = conn.source.s.double(), conn.target.s.double()
    w = w.double()
    before, after = s_pre.t() @ x_post * nu[0], x_pre.t() @ s_post * nu[1]
    if rule == "PostPre":
        return w - before + after
    if rule == "Hebbian":
        return w + before + after
    if rule == "WeightDependentPostPre":
        return w - before * (w - low) + after * (high - w)
    if rule == "DiehlAndCook":
        room = (high - w).clamp(min=0) ** MU
        return w + nu[1] * ((x_pre - X_TAR).t() @ s_post) * room
    return w if past is None else w + nu[0] * REWARD * past


ENDS = ["none", "numbers", "per weight", "per source", "per target"]


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("ends", ENDS)
@pytest.mark.parametrize("rule", RULES)
def test_a_step_is_the_formula_on_the_whole_matrix(
    rule, ends, threads, taken, monkeypatch
):
    """Each rule, one step after another, with no, one, a few and all neurons spiking, on
    either side, and with spikes that are numbers. Every step starts from the weights that
    the last one left, so rounding does not add up. The columns are read in one way with
    one or two threads, and in another with more.

    Caught: the columns without the change by source spikes; the rows written after the
    columns; limits of other neurons; a limit not transposed for the columns; the spikes
    counted as 1; the room to a limit from the weights after the first term.
    """
    if ends == "none" and rule in ("WeightDependentPostPre", "DiehlAndCook"):
        pytest.skip("needs limits")
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads)
    g = torch.Generator().manual_seed(3)
    limits, nu = _limits(ends, g), (0.05, 0.08)
    conn, weight = _connection(rule, limits, g)
    low, high = (-torch.inf, torch.inf) if limits is None else limits
    decay = torch.exp(torch.tensor(-1.0 / 20.0)).double()
    p_plus = torch.zeros(1, N_IN).double()
    p_minus, past, largest = torch.zeros(1, N_OUT).double(), None, 0.0
    sides = [(3, 2), (0, 0), (1, 0), (0, 1), (5, 1), (N_IN, 0), (0, N_OUT), (4, 3)]
    for i, (n_pre, n_post) in enumerate(sides + [(N_IN, N_OUT)] + sides):
        _show(conn, g, n_pre, n_post, values=i % 3 == 2)
        w = weight.value.clone()
        want = _formula(rule, w, conn, past, nu, low, high)
        want = want if limits is None else want.clamp(low, high)
        conn.update(learning=True, reward=REWARD)
        assert torch.allclose(weight.value.double(), want, rtol=0, atol=2e-7), i
        largest = max(largest, float((weight.value - w).abs().max()))
        # Florian 2007, eqs. 3.9 to 3.12: a reward meets the spikes of the step before.
        p_plus = p_plus * decay + conn.source.s.double()
        p_minus = p_minus * decay - conn.target.s.double()
        past = p_plus.t() @ conn.target.s.double()
        past = past + conn.source.s.double().t() @ p_minus
    assert largest > 0.01
    # The first step of MSTDP has no past: nothing to do. For the other one see
    # test_diehl_and_cook_with_one_thread.
    first = rule == "MSTDP" or (rule == "DiehlAndCook" and threads == 1)
    assert len(taken) == 17 - first


@pytest.mark.parametrize("rule", ["PostPre", "WeightDependentPostPre", "MSTDP"])
@pytest.mark.parametrize("nu", [[0.0, 0.08], [0.05, 0.0], [0.0, 0.0]])
def test_a_rate_of_zero(rule, nu, taken):
    """A side whose rate is 0 changes nothing, whoever spiked there.

    Caught: the rate of the other side asked; the two rates exchanged.
    """
    g = torch.Generator().manual_seed(5)
    conn, weight = _connection(rule, (0.2, 0.6), g, nu=nu)
    for _ in range(4):
        _show(conn, g, 4, 3)
        w = weight.value.clone()
        conn.update(learning=True, reward=REWARD)
        if rule == "MSTDP":  # only nu[0] is read
            assert nu[0] or torch.equal(weight.value, w)
            continue
        want = _formula(rule, w, conn, None, nu, 0.2, 0.6).clamp(0.2, 0.6)
        assert torch.allclose(weight.value.double(), want, rtol=0, atol=2e-7)
    assert taken or nu == [0.0, 0.0]


@pytest.mark.parametrize(
    "rule, x_post", [("PostPre", BIG), ("Hebbian", 1), ("MSTDP", 1)]
)
def test_the_two_sides_are_added_in_the_old_order(rule, x_post, taken, monkeypatch):
    """Where source and target both spiked, the last digits depend on which side comes
    first. Traces of 2^24 make that visible: 1 + 2^24 - 2^24 is 0 in single precision.

    Caught: the order of the two sides not passed on, or not used.
    """
    results = []
    for least in (0, float("inf")):
        monkeypatch.setattr(M.MCC_LearningRule, "_few_from", least)
        g = torch.Generator().manual_seed(23)
        conn, weight = _connection(rule, None, g, nu=[1.0, 1.0])
        weight.value.fill_(1.0)
        _show(conn, g, 4, 3)
        conn.source.x.fill_(BIG), conn.target.x.fill_(x_post)
        for _ in range(1 + (rule == "MSTDP")):  # its reward meets the spikes before
            conn.update(learning=True, reward=1.0, a_plus=BIG, a_minus=-BIG)
        results.append(weight.value.clone())
    assert taken and torch.equal(*results)


def test_a_reward_of_zero_writes_nothing(taken):
    """Most steps have none.

    Caught: the weights of the neurons that spiked written all the same.
    """
    g = torch.Generator().manual_seed(24)
    conn, weight = _connection("MSTDP", (0.2, 0.6), g)
    for reward in (REWARD, REWARD, 0.0, 0.0):
        _show(conn, g, 3, 2)
        before = change_count(weight.value)
        conn.update(learning=True, reward=reward)
        assert (change_count(weight.value) == before) == (not reward)
    assert len(taken) == 3


def test_a_step_on_the_whole_matrix_holds_every_limit(taken, monkeypatch):
    """As before, also if torch did not count what was written.

    Caught: the limits believed to hold after a step on the whole matrix; the step before
    taken for this one.
    """
    g = torch.Generator().manual_seed(25)
    conn, weight = _connection("PostPre", (0.2, 0.6), g, nu=[0.0, 0.0])
    for least in (0, 0, float("inf")):
        monkeypatch.setattr(M.MCC_LearningRule, "_few_from", least)
        _show(conn, g, 3, 2)
        weight.value.data[7, 5] = 9.0
        conn.update(learning=True)
    assert len(taken) == 2 and weight.value.max() <= 0.6


class Tighter(Weight):
    top = 0.6
    bounds = property(lambda self: (0.2, self.top))


def test_limits_that_a_feature_of_ones_own_makes(taken, monkeypatch):
    """Caught: limits believed to hold that ``bounds`` of a subclass has changed."""
    monkeypatch.setitem(globals(), "Weight", Tighter)
    g = torch.Generator().manual_seed(26)
    conn, weight = _connection("PostPre", (0.2, 0.6), g)
    for top in (0.6, 0.6, 0.3):
        weight.top = top
        _show(conn, g, 3, 2)
        conn.update(learning=True)
        assert weight.value.max() <= top
    assert len(taken) == 3


def _write(conn, weight):
    weight.value[7, 5] = 9.0


def _write_past_torch(conn, weight):
    # torch does not count it; the end of a run makes the connection look again.
    weight.value.data[7, 5] = 9.0
    conn.normalize()


def _replace(conn, weight):
    weight.value = weight.value.clone()
    weight.value[7, 5] = 9.0


def _load(conn, weight):
    state = {k: v.clone() for k, v in conn.state_dict().items()}
    state["feature.w"][7, 5] = 9.0
    conn.load_state_dict(state)


def _new_range(conn, weight):
    weight.range = [0.2, 0.3]


def _new_limit_in_place(conn, weight):
    weight.range[1][7, 5] = 0.25


def _new_limit_past_torch(conn, weight):
    weight.range[1].data[7, 5] = 0.25
    conn.normalize()


CHANGES = [_write, _write_past_torch, _replace, _load, _new_range]


@pytest.mark.parametrize("silent", [True, False])
@pytest.mark.parametrize("rule", ["PostPre", "MSTDP", "DiehlAndCook"])
@pytest.mark.parametrize(
    "change", [*CHANGES, _new_limit_in_place, _new_limit_past_torch]
)
def test_limits_hold_after_a_change_from_outside(change, rule, silent, taken):
    """A weight or a limit that something else changed between two steps: the next step
    brings every weight within the limits, also of neurons that did not spike.

    Caught: only the weights of the neurons that spiked are held within the limits,
    whatever happened since the last step; the memory of that not cleared by
    ``normalize``; the limits not compared.
    """
    g = torch.Generator().manual_seed(6)
    limits = (torch.full((N_IN, N_OUT), 0.2), torch.full((N_IN, N_OUT), 0.6))
    conn, weight = _connection(rule, limits, g)
    for _ in range(3):
        _show(conn, g, 3, 2)
        conn.update(learning=True, reward=REWARD)
    change(conn, weight)
    low, high = weight.range
    assert ((weight.value < low) | (weight.value > high)).any()
    for _ in range(2):
        _show(conn, g, 3 * (not silent), 2 * (not silent))
        conn.source.s[0, 7] = conn.target.s[0, 5] = False
        conn.update(learning=True, reward=REWARD)
        assert (weight.value >= low).all() and (weight.value <= high).all()
    assert len(taken) >= 3


@pytest.mark.parametrize("rule", ["PostPre", "MSTDP"])
def test_only_the_weights_of_the_spiking_neurons_are_written(rule, taken, monkeypatch):
    """Between two steps with nothing changed from outside, the limits are held only where
    a neuron spiked: that is most of what this way saves. ``MSTDP`` rewards the spikes of
    the step before.

    Caught: every step ends with the clamp of the whole matrix; the neurons with a trace
    taken in place of those that spiked.
    """
    g = torch.Generator().manual_seed(7)
    conn, weight = _connection(rule, (0.2, 0.6), g)
    sizes, clamp = [], torch.Tensor.clamp_

    def seen(x, *args):
        sizes[-1].append(x.numel())
        return clamp(x, *args)

    monkeypatch.setattr(torch.Tensor, "clamp_", seen)
    for n_pre, n_post in [(3, 2), (3, 2), (0, 0), (2, 0), (0, 1), (0, 0)]:
        _show(conn, g, n_pre, n_post)
        sizes.append([])
        conn.update(learning=True, reward=REWARD)
    both, late = [3 * N_OUT, 2 * N_IN], rule == "MSTDP"
    assert N_IN * N_OUT in sizes[0]
    want = [both, both, [], [2 * N_OUT], [N_IN], []]
    assert sizes[1:] == (want[:-1] if late else want[1:])


@pytest.mark.parametrize("signs", [True, False])
def test_mask_and_signs(signs, taken, monkeypatch):
    """A weight that a mask holds at 0 stays there, and no weight takes the other sign.
    The mask is written once: each step ends with it, as the network then knows.

    Caught: the limits of the rows used for the columns; the network not told, so that it
    writes the mask, and holds every limit, at every step; a written mask taken for a
    step that held the limits.
    """
    g = torch.Generator().manual_seed(8)
    mask = torch.rand(N_IN, N_OUT, generator=g) < 0.3
    positive = torch.rand(N_IN, 1, generator=g) < 0.5
    options = dict(enforce_polarity=positive) if signs else dict(mask=mask)
    conn, weight = _connection("PostPre", (-0.5, 0.5), g, **options)
    weight.value.copy_(torch.where(positive, 0.01, -0.01) if signs else weight.value)
    writes, write = [], Weight.apply_mask
    monkeypatch.setattr(Weight, "apply_mask", lambda f: (writes.append(1), write(f)))
    for _ in range(20):
        _show(conn, g, 4, 3)
        conn.compute(conn.source.s)
        conn.update(learning=True)
        if signs:
            assert (weight.value[positive[:, 0]] >= 0).all()
            assert (weight.value[~positive[:, 0]] <= 0).all()
        else:
            assert (weight.value[mask] == 0).all()
    assert len(taken) == 20 and (weight.value.abs() > 0.02).any()
    assert len(writes) == (not signs)

    weight.value[(~mask).nonzero()[0].tolist()] = 9.0
    conn.compute(conn.source.s)  # writes the mask, and says nothing of the limits
    _show(conn, g, 0, 0)
    conn.update(learning=True)
    assert weight.value.max() <= 0.5


@pytest.mark.parametrize("how", ["deepcopy", "pickle"])
def test_a_copy_looks_at_every_weight_first(how, taken):
    """What a rule remembers about its limits belongs to one tensor: a copy starts afresh,
    and the first one goes on by itself.

    Caught: the memory copied with the feature.
    """
    g = torch.Generator().manual_seed(9)
    conn, weight = _connection("PostPre", (0.2, 0.6), g)
    net = Network()
    net.add_layer(conn.source, "a"), net.add_layer(conn.target, "b")
    net.add_connection(conn, "a", "b")
    _show(conn, g, 3, 2)
    conn.update(learning=True)
    assert "_held" in vars(weight)
    twin = copy.deepcopy(net) if how == "deepcopy" else pickle.loads(pickle.dumps(net))
    new = twin.connections["a", "b"]
    assert "_held" not in vars(new.pipeline[0])
    new.w.data[7, 5] = 9.0
    _show(new, g, 0, 0)
    new.update(learning=True)
    assert new.w.max() <= 0.6 and weight.value.max() <= 0.6


def _no(**options):
    return options


DOUBLE = torch.ones(N_IN, N_OUT, dtype=torch.float64)


@pytest.mark.parametrize(
    ("rule", "options"),
    [
        ("PostPre", _no(nu=[torch.full((N_IN, N_OUT), 0.05)] * 2)),
        ("PostPre", _no(average_update=2)),
        ("PostPre", _no(decay=0.1)),
        ("PostPre", _no(reduction=torch.amax)),
        ("PostPre", _no(value_dtype=torch.float64)),
        ("WeightDependentPostPre", _no(limits=(DOUBLE * 0.2, DOUBLE * 0.6))),
        ("PostPre", _no(sparse=True)),
        ("Hebbian", _no(enforce_polarity=True)),
        ("MSTDP", _no(average_update=2)),
        ("MSTDP", _no(nu=2.0)),  # a factor above 1: the changes are added up first
        ("MSTDP", _no(nu=[torch.full((N_IN, N_OUT), 0.05)] * 2)),
        ("MSTDPET", _no()),
        ("Rmax", _no()),
        ("NoOp", _no()),
    ],
)
def test_other_cases_go_on_as_before(rule, options, taken, monkeypatch):
    """What the way for few spikes cannot do takes the old way, with the same bits.

    Caught: each question left out of ``_few`` (another result, or an error).
    """
    results = []
    for least in (0, float("inf")):
        monkeypatch.setattr(M.MCC_LearningRule, "_few_from", least)
        g = torch.Generator().manual_seed(10)
        given = {"limits": (0.2, 0.6), **options}
        conn, weight = _connection(rule, given.pop("limits"), g, **given)
        if rule == "Rmax":
            conn.keep_delivered_trace = True
            conn.target.s_prob = torch.rand(1, N_OUT, generator=g)
        for _ in range(4):
            _show(conn, g, 3, 2)
            conn.compute(conn.source.s)
            conn.update(learning=True, reward=REWARD)
        results.append(weight.entries.clone())
    assert not taken and torch.equal(*results)


@pytest.mark.parametrize("reward", [torch.tensor([[[0.7]]]), torch.rand(N_OUT)])
def test_a_reward_that_is_a_tensor_goes_on_as_before(reward, taken):
    """Caught: a reward per target neuron given to every weight of a source neuron."""
    g = torch.Generator().manual_seed(11)
    conn, _ = _connection("MSTDP", (0.2, 0.6), g)
    for _ in range(3):
        _show(conn, g, 3, 2)
        conn.update(learning=True, reward=reward)
    assert not taken


def test_several_samples_go_on_as_before(taken):
    """Caught: the spikes of the first sample counted for the batch."""
    g = torch.Generator().manual_seed(12)
    conn, weight = _connection("PostPre", (0.0, 1.0), g)
    s_pre, s_post = torch.rand(3, N_IN) < 0.2, torch.rand(3, N_OUT) < 0.2
    conn.source.s, conn.target.s = s_pre, s_post
    conn.source.x, conn.target.x = torch.rand(3, N_IN), torch.rand(3, N_OUT)
    conn.update(learning=True)
    assert not taken


def test_a_gradient_goes_on_as_before(taken):
    """Weights that autograd made keep their graph.

    Caught: the question about gradients left out.
    """
    g = torch.Generator().manual_seed(13)
    conn, weight = _connection("PostPre", (0.0, 1.0), g)
    leaf = weight.value.clone().requires_grad_()
    weight.value = leaf * 1.0
    _show(conn, g, 3, 2)
    conn.update(learning=True)
    weight.value.sum().backward()
    assert not taken and leaf.grad is not None


def test_a_rule_or_a_shape_of_ones_own_goes_on_as_before(taken):
    """A subclass that changes how a term is added, or what a shape correlates, is asked.

    Caught: ``isinstance`` in place of the exact class of the shape; ``add`` not asked.
    """
    from bindsnet.network.shapes.dense import Dense

    calls = []

    class MyRule(M.PostPre):
        def add(self, *args, **kwargs):
            calls.append("rule")
            super().add(*args, **kwargs)

    class MyShape(Dense):
        def add_corr_(self, *args, **kwargs):
            calls.append("shape")
            super().add_corr_(*args, **kwargs)

    g = torch.Generator().manual_seed(14)
    for rule, shape in ((MyRule, Dense()), (M.PostPre, MyShape())):
        weight = Weight("w", torch.rand(N_IN, N_OUT), learning_rule=rule, nu=[0.1, 0.1])
        source, target = Input(n=N_IN, traces=True), LIFNodes(n=N_OUT, traces=True)
        conn = MulticompartmentConnection(
            source, target, "cpu", [weight], topology=shape
        )
        _show(conn, g, 3, 2)
        conn.update(learning=True)
    assert calls == ["rule"] * 2 + ["shape"] * 2 and not taken


def test_a_trace_with_a_gradient_goes_on_as_before(taken):
    """Caught: the activity left out of the question about gradients."""
    g = torch.Generator().manual_seed(17)
    conn, weight = _connection("PostPre", (0.2, 0.6), g)
    _show(conn, g, 3, 2)
    trace = conn.source.x = conn.source.x.requires_grad_()
    conn.update(learning=True)
    weight.value.sum().backward()
    assert not taken and trace.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_gpu_goes_on_as_before(taken):
    """Caught: the device not asked."""
    g = torch.Generator().manual_seed(18)
    conn, _ = _connection("PostPre", (0.2, 0.6), g)
    net = Network()
    net.add_layer(conn.source, "a"), net.add_layer(conn.target, "b")
    net.add_connection(conn, "a", "b")
    net.to("cuda").run({"a": torch.ones(5, 1, N_IN).cuda()}, time=5)
    assert not taken


@pytest.mark.parametrize("rule", RULES)
def test_a_rule_built_by_hand(rule, taken, monkeypatch):
    """A rule without a feature takes the way too, and holds its own limits.

    Caught: what only a feature has asked of the bare value.
    """
    # With one thread DiehlAndCook needs known limits, which this one never has.
    monkeypatch.setattr(torch, "get_num_threads", lambda: 4)
    g = torch.Generator().manual_seed(19)
    conn, _ = _connection("NoOp", None, g)
    more = dict(x_tar=X_TAR, mu=MU) if rule == "DiehlAndCook" else {}
    w = torch.rand(N_IN, N_OUT, generator=g)
    rule = getattr(M, rule)(
        connection=conn, feature_value=w, range=(0.0, 0.7), nu=[0.1, 0.1], **more
    )
    for _ in range(3):
        _show(conn, g, 3, 2)
        rule.update(reward=REWARD)
        assert rule.feature_value.max() <= 0.7
    assert len(taken) >= 2


@pytest.mark.parametrize("past", [True, False])
@pytest.mark.parametrize("how", [None, copy.deepcopy])
def test_a_rule_built_by_hand_believes_nothing(how, past, taken):
    """Nobody tells it that the weights were normalized or written to, and a copy counts
    its writes from 0.

    Caught: the limits of a bare tensor believed to hold.
    """
    g = torch.Generator().manual_seed(28)
    conn, weight = _connection("NoOp", None, g)
    value = weight.value.data if past else weight.value
    rule = M.PostPre(
        connection=conn, feature_value=value, range=(0.0, 0.7), nu=[0.1, 0.1]
    )
    for _ in range(3):
        _show(conn, g, 3, 2)
        rule.update()
    rule = rule if how is None else how(rule)
    w = rule.feature_value
    for write in (w.data, w, weight.value if how is None else w):
        for _ in range(2):  # a copy with as many writes as the rule had seen
            write[7, 5] = 9.0
        rule.connection.source.s[:] = rule.connection.target.s[:] = False
        rule.update()
        assert w.max() <= 0.7
    assert len(taken) == 6


class Stop(Monitor):
    def record(self):
        raise KeyboardInterrupt


@pytest.mark.parametrize("mask", [False, True])
def test_a_run_that_was_stopped(mask, taken):
    """It did not end with ``normalize``, and the next run looks at every weight and limit
    all the same.

    Caught: only the end of a run forgets what is known of the weights; the start forgets
    them, but not the limits.
    """
    g = torch.Generator().manual_seed(29)
    limits = (0.0, torch.full((N_IN, N_OUT), 0.6))
    more = dict(mask=torch.rand(N_IN, N_OUT, generator=g) < 0.3) if mask else {}
    conn, weight = _connection("PostPre", limits, g, **more)
    net = Network(dt=1.0)
    net.add_layer(conn.source, "a"), net.add_layer(conn.target, "b")
    net.add_connection(conn, "a", "b")
    spikes = {"a": torch.rand(5, 1, N_IN, generator=g) < 0.2}
    spikes["a"][:, :, 7] = False
    net.run(spikes, time=5)
    net.add_monitor(Stop(conn, ["w"]), "stop")
    with pytest.raises(KeyboardInterrupt):
        net.run(spikes, time=5)
    del net.monitors["stop"]
    weight.value.data[7] = 9.0
    limits[1].data[8] = 0.1
    net.run(spikes, time=5)
    assert len(taken) == 11
    assert (weight.value <= weight.range[1]).all() and weight.value[8].max() <= 0.1
    assert not mask or (weight.value[more["mask"]] == 0).all()


class Leaks(Weight):
    def compute(self, s):
        self.value.data.add_(0.05)  # torch does not count it
        return super().compute(s)


class Logarithm(Weight):
    # Learns ``raw``, of which the weight is the exponential.
    raw = None
    entries = property(lambda self: self.raw)


def test_a_feature_of_ones_own(taken, monkeypatch):
    """One that writes past torch, and one whose learned numbers are not its value.

    Caught: the limits believed to hold in the first; the second not asked for its
    ``entries``, so that it learned nothing.
    """
    monkeypatch.setitem(globals(), "Weight", Leaks)
    g = torch.Generator().manual_seed(30)
    conn, weight = _connection("PostPre", (0.2, 0.6), g)
    for _ in range(8):
        _show(conn, g, 3, 2)
        conn.compute(conn.source.s)
        conn.update(learning=True)
        assert weight.value.max() <= 0.6
    assert len(taken) == 8
    monkeypatch.setitem(globals(), "Weight", Logarithm)
    conn, weight = _connection("PostPre", (0.2, 0.6), g)
    weight.raw, value = weight.value.log(), weight.value.clone()
    before = weight.raw.clone()
    _show(conn, g, 3, 2)
    conn.update(learning=True)
    assert len(taken) == 8 and torch.equal(weight.value, value)
    assert not torch.equal(weight.raw, before)


@pytest.mark.parametrize("zero_lag", [True, False])
@pytest.mark.parametrize("reward", [-0.5, True, np.float32(0.7), np.array(0.3), 1e3])
def test_rewards(reward, zero_lag, taken, monkeypatch):
    """Both ways of a step of MSTDP, for what a reward may be.

    Caught: the spikes of the step before with ``zero_lag``; the size of a negative factor.
    """
    results = []
    for least in (0, float("inf")):
        monkeypatch.setattr(M.MCC_LearningRule, "_few_from", least)
        g = torch.Generator().manual_seed(31)
        conn, weight = _connection("MSTDP", None, g, zero_lag=zero_lag)
        start = weight.value.clone()
        for _ in range(8):
            _show(conn, g, 3, 2)
            conn.update(learning=True, reward=reward)
        results.append(weight.value.clone())
    large = reward == 1e3  # a factor above 1 goes on as before
    assert len(taken) == (0 if large else 8 if zero_lag else 7)
    assert torch.allclose(*results, rtol=1e-6, atol=1e-6)
    assert (results[0] - start).abs().max() > 0.01


@pytest.mark.parametrize("mu", [0.0, 0.3, 1.0, 2.0])
def test_exponents_of_diehl_and_cook(mu, taken, monkeypatch):
    """Caught: the exponent asked the wrong way round (1 taken for all, or for none)."""
    monkeypatch.setitem(globals(), "MU", mu)
    results = []
    for least in (0, float("inf")):
        monkeypatch.setattr(M.MCC_LearningRule, "_few_from", least)
        g = torch.Generator().manual_seed(32)
        conn, weight = _connection("DiehlAndCook", (0.2, 0.6), g)
        for _ in range(8):
            _show(conn, g, 3, 2)
            conn.update(learning=True)
        results.append(weight.value.clone())
    assert len(taken) >= 7 and torch.allclose(*results, rtol=0, atol=1e-6)


def test_another_type_between_two_steps(taken):
    """Caught: the limits believed to hold for the tensor of another type."""
    g = torch.Generator().manual_seed(33)
    conn, weight = _connection("PostPre", (0.2, 0.6), g)
    for change in (conn.float, conn.double, conn.float, conn.float):
        change()
        weight.value.data[7, 5] = 9.0
        _show(conn, g, 0, 2)
        conn.target.s[0, 5] = False
        conn.update(learning=True)
        assert weight.value.max() <= 0.6
    assert len(taken) == 3


def test_weights_made_in_inference_mode(taken):
    """They learn outside it, as before.

    Caught: the columns written through ``w.t()``, which torch refuses there.
    """
    with torch.inference_mode():
        value = torch.rand(N_IN, N_OUT)
    source, target = Input(n=N_IN, traces=True), LIFNodes(n=N_OUT, traces=True)
    weight = Weight(
        "w", value, range=(0.0, 1.0), learning_rule=M.PostPre, nu=[0.1, 0.1]
    )
    conn = MulticompartmentConnection(source, target, "cpu", [weight])
    g = torch.Generator().manual_seed(20)
    _show(conn, g, 3, 2)
    conn.update(learning=True)
    assert not taken


class Tenth(M.WeightDependentPostPre):
    def learning_rate(self, i):
        return super().learning_rate(i) * 0.1


class NuTenth(M.PostPre):
    nu = M.PostPre.nu.getter(lambda self: self._nu * 0.1)


class Counts(M.MCC_LearningRule):
    calls = 0

    def update(self, **kwargs):
        Counts.calls += 1
        super().update(**kwargs)


class Both(M.PostPre, Counts):
    pass


class Writes(M.PostPre):
    def update(self, **kwargs):
        self.feature.value.data.add_(0.05)  # torch does not count it
        super().update(**kwargs)


@pytest.mark.parametrize("rule", [Tenth, NuTenth, Both, Writes])
def test_what_a_rule_of_ones_own_overrides_counts(rule, taken, monkeypatch):
    """Rates, a second base class, and a write that torch does not count.

    Caught: the rates read from ``_nu``; the step ended without ``super().update``; the
    limits believed to hold in a rule of one's own.
    """
    results, Counts.calls = [], 0
    monkeypatch.setattr(M, rule.__name__, rule, raising=False)
    ways = [
        (rule.__name__, 0, [0.05, 0.08]),
        (rule.__name__, float("inf"), [0.05, 0.08]),
    ]
    if rule in (Tenth, NuTenth):
        # Both ways could read the wrong rates: the library's rule with a tenth of them.
        ways.append((rule.__base__.__name__, float("inf"), [0.005, 0.008]))
    for name, least, nu in ways:
        monkeypatch.setattr(M.MCC_LearningRule, "_few_from", least)
        g = torch.Generator().manual_seed(21)
        conn, weight = _connection(name, (0.2, 0.6), g, nu=nu)
        for _ in range(8):
            _show(conn, g, 3, 2)
            conn.update(learning=True)
        results.append(weight.value.clone())
    assert len(taken) == 8 and Counts.calls == 16 * (rule is Both)
    for other in results[1:]:
        assert torch.allclose(results[0], other, rtol=0, atol=1e-6)


def test_a_changed_add_of_one_object_is_asked(taken):
    """Caught: only the class asked for its ``add``."""
    g = torch.Generator().manual_seed(22)
    conn, weight = _connection("PostPre", (0.2, 0.6), g)
    calls = []
    weight.learning_rule.add = lambda *a: calls.append(1)
    _show(conn, g, 3, 2)
    conn.update(learning=True)
    assert not taken and len(calls) == 2


def test_when_it_is_taken(monkeypatch):
    """The sizes and the numbers of spikes as users have them: a small layer never, a
    large one if few neurons spiked, and both depend on the number of threads.

    Caught: the size asked the wrong way round; the spikes of one side not counted, or
    counted with the size of its own side; a column counted once; the threads not asked.
    """
    steps, threads = [], [1]
    way = M.MCC_LearningRule._step_of_few
    monkeypatch.setattr(
        M.MCC_LearningRule,
        "_step_of_few",
        lambda self, *a: (steps.append(1), way(self, *a))[1],
    )
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads[0])

    def step(n_in, n_out, pre, post, n=1):
        steps.clear()
        threads[0] = n
        source, target = Input(n=n_in, traces=True), LIFNodes(n=n_out, traces=True)
        weight = Weight(
            "w",
            torch.full((n_in, n_out), 0.5),
            range=(0.0, 1.0),
            learning_rule=M.PostPre,
            nu=[0.1, 0.1],
        )
        conn = MulticompartmentConnection(source, target, "cpu", [weight])
        source.s = (torch.arange(n_in) < pre)[None]
        target.s = (torch.arange(n_out) < post)[None]
        source.x, target.x = torch.ones(1, n_in), torch.ones(1, n_out)
        conn.update(learning=True)
        return bool(steps)

    assert not step(100, 100, 1, 1)
    assert step(784, 6400, 0, 0)
    # At most 6% of the weights: 47 sources, or 192 targets, which count twice.
    assert step(784, 6400, 47, 0) and not step(784, 6400, 48, 0)
    assert step(784, 6400, 0, 192) and not step(784, 6400, 0, 193)
    assert step(784, 6400, 23, 96) and not step(784, 6400, 24, 97)
    # 3% with four threads, and enough weights for nine.
    assert step(784, 6400, 23, 0, 4) and not step(784, 6400, 24, 0, 4)
    assert step(784, 6400, 0, 0, 9) and not step(784, 6400, 0, 0, 10)


def test_a_sparse_weight_is_not_asked_for_its_spikes(taken, monkeypatch):
    """Its size is that of the whole matrix, but its step can be a short one.

    Caught: the form of the weights asked after the spikes.
    """
    asked, count = [], torch.Tensor.count_nonzero
    monkeypatch.setattr(
        torch.Tensor, "count_nonzero", lambda x, *a: (asked.append(1), count(x, *a))[1]
    )
    for sparse in (True, False):
        g = torch.Generator().manual_seed(34)
        conn, _ = _connection("PostPre", (0.2, 0.6), g, sparse=sparse)
        _show(conn, g, 3, 2)
        asked.clear()
        conn.update(learning=True)
        assert bool(asked) != sparse and bool(taken) != sparse


@pytest.mark.parametrize("mask", [False, True])
def test_diehl_and_cook_with_one_thread(mask, taken, monkeypatch):
    """It works on the columns of the neurons that spiked anyway, so only known limits make
    the other way faster: not the first step, nor the first of every run.

    Caught: the limits not asked; the threads not asked; a mask that was just written taken
    for known limits.
    """
    threads = [1]
    monkeypatch.setattr(torch, "get_num_threads", lambda: threads[0])
    g = torch.Generator().manual_seed(27)
    more = dict(mask=torch.rand(N_IN, N_OUT, generator=g) < 0.3) if mask else {}
    conn, _ = _connection("DiehlAndCook", (0.0, 0.6), g, **more)
    for n, new_run, steps in ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 0, 2), (2, 1, 3)):
        threads[0] = n
        if new_run:
            conn.normalize()  # as the end of a run does
        _show(conn, g, 3, 2)
        conn.compute(conn.source.s)
        conn.update(learning=True)
        assert len(taken) == steps


def test_a_network_learns_the_same(taken, monkeypatch):
    """A whole network, both ways: the same spikes, and weights that differ by rounding.

    Caught: the limits not held after the normalization that ends a run.
    """
    results = []
    for least in (0, float("inf")):
        monkeypatch.setattr(M.MCC_LearningRule, "_few_from", least)
        torch.manual_seed(15)
        net = Network(dt=1.0)
        source, target = Input(n=N_IN, traces=True), LIFNodes(n=N_OUT, traces=True)
        weight = Weight(
            "w",
            torch.rand(N_IN, N_OUT) * 1.5,
            range=(0.0, 1.5),
            norm=40.0,
            learning_rule=M.PostPre,
            nu=[0.01, 0.02],
        )
        net.add_layer(source, "a"), net.add_layer(target, "b")
        conn = MulticompartmentConnection(source, target, "cpu", [weight])
        net.add_connection(conn, "a", "b")
        spikes = 0
        for _ in range(3):
            net.run({"a": torch.rand(60, 1, N_IN) < 0.2}, time=60)
            spikes += int(target.s.sum()) + int(target.x.count_nonzero())
        results.append((spikes, conn.w.clone()))
    assert len(taken) == 180 and results[0][0] == results[1][0] > 0
    assert torch.allclose(results[0][1], results[1][1], rtol=0, atol=2e-5)
