"""Paths of the multicompartment system that no other test took: 2,000 small errors were
planted in the code one at a time, and these are the places where one went unseen.
"""

import copy

import numpy as np
import pytest
import torch

from bindsnet.learning import MCC_learning as M
from bindsnet.learning import learning
from bindsnet.network import Network, topology
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import CSRMNodes, Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import Conv
from bindsnet.network.topology import (
    Connection,
    MCC_Connection,
    MCC_Conv1dConnection,
    MCC_Conv2dConnection,
    MCC_LocalConnection,
    MCC_LocalConnection2D,
    MCC_MaxPool1dConnection,
    MCC_MeanFieldConnection,
    MCC_SparseConnection,
    MulticompartmentConnection,
)

N_IN, N_OUT = 6, 4
FORM = (N_IN, N_OUT)
PAIR = dict(learning_rule=M.PostPre, nu=(0.01, 0.02))
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
devices = pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=needs_gpu)]
)


def _uniform(*shape, seed=0):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def _layers(n=N_IN, m=N_OUT, **target):
    source = Input(n, traces=True, traces_additive=True)
    return source, LIFNodes(m, **{"traces": True, "thresh": -60.0, **target})


def _connect(*pipeline, layers=None, **options):
    layers = layers or _layers()
    return MulticompartmentConnection(*layers, "cpu", list(pipeline), **options)


def _in_network(conn):
    net = Network(dt=1.0)
    net.add_layer(conn.source, "a")
    net.add_layer(conn.target, "b")
    net.add_connection(conn, "a", "b")
    return net


def _activity(conn, seed=0, batch=1):
    """Spikes and traces for both layers, without a run."""
    conn.dt = 1.0
    for i, layer in enumerate((conn.source, conn.target)):
        layer.batch_size = batch
        layer.s = _uniform(batch, *layer.shape, seed=seed + i) < 0.6
        layer.x = _uniform(batch, *layer.shape, seed=seed + i + 100)


def _spikes(steps, seed=1):
    return _uniform(steps, 1, N_IN, seed=seed) < 0.5


# --- Learning rules -------------------------------------------------------------------


def test_a_rule_with_the_name_of_one_of_ours_is_not_taken_for_it():
    """Only a class of ``bindsnet.learning`` itself is replaced by its new version."""
    mine = type("PostPre", (learning.LearningRule,), {})
    with pytest.raises(TypeError, match="not a multicompartment learning rule"):
        tf.Weight("w", torch.ones(FORM), learning_rule=mine)


def test_a_rule_refuses_an_old_connection():
    source, target = _layers()
    old = Connection(source, target, w=torch.ones(FORM))
    with pytest.raises(NotImplementedError, match="not supported for this Conn"):
        M.PostPre(old, feature_value=old.w, nu=0.1)


def test_assigning_the_value_of_a_rule_writes_into_the_weights():
    conn = _connect(tf.Weight("w", torch.ones(FORM), **PAIR))
    rule, held, new = conn.update_rule, conn.w, _uniform(*FORM)
    rule.feature_value = new
    assert conn.w is held and torch.equal(conn.w, new)
    rule.feature_value *= 2
    assert conn.w is held and torch.equal(conn.w, new * 2)


@pytest.mark.parametrize("sparse", [False, True])
def test_a_rule_of_your_own_may_give_a_plain_number_as_rate(sparse):
    class PreOnly(M.MCC_LearningRule):
        def update(self, **kwargs):
            c = self.connection
            self.add(c.pre("s"), c.post("x"), 0.5, -1.0)
            super().update(**kwargs)

    rule = dict(learning_rule=PreOnly, nu=0.1)
    conn = _connect(tf.Weight("w", torch.ones(FORM), sparse=sparse, **rule))
    _activity(conn)
    conn.update(learning=True)
    change = 0.5 * conn.source.s[0].float()[:, None] * conn.target.x[0]
    assert change.any()
    torch.testing.assert_close(conn.w.to_dense(), 1 - change)


@pytest.mark.parametrize("signs", [False, True])
@pytest.mark.parametrize("end", ["wmin", "wmax"])
def test_a_limit_on_one_side_only(end, signs):
    """``None`` on the other side stands for no limit."""
    grows = end == "wmax"
    rule = dict(learning_rule=M.Hebbian, nu=5.0 if grows else -5.0)
    rule["enforce_polarity"] = signs
    conn = _connect(tf.Weight("w", torch.full(FORM, 0.5), **rule))
    conn.wmin = conn.wmax = None
    setattr(conn, end, 0.75 if grows else 0.25)
    _activity(conn)
    conn.update(learning=True)
    w = conn.w
    assert (w.max() == 0.75) if grows else (w.min() == 0.25)
    assert (w == 0.5).any()  # where neither side spiked


def test_the_first_rates_come_back_after_two_files():
    """A file without rates brings back the rates of the constructor, also when a file
    with scaled rates was loaded into an already scaled network.
    """

    def build():
        return _connect(tf.Weight("w", torch.ones(FORM), **PAIR))

    plain, scaled, conn = build().state_dict(), build(), build()
    scaled.update_rule.scale_learning_rates(0.25)
    conn.update_rule.scale_learning_rates(0.5)
    conn.load_state_dict(scaled.state_dict())
    torch.testing.assert_close(conn.update_rule.nu, torch.tensor([0.0025, 0.005]))
    conn.load_state_dict(plain)
    assert torch.equal(conn.update_rule.nu, torch.tensor([0.01, 0.02]))


@pytest.mark.parametrize("copies", [False, True])
def test_the_old_state_of_a_sparse_rule_becomes_one_number_per_weight(copies):
    """0.3.5 kept ``[batch, source, target]``, or one more dimension of equal copies."""
    value = _uniform(*FORM) * (_uniform(*FORM, seed=1) < 0.5)
    rule = dict(learning_rule=M.MSTDPET, nu=0.1)
    conn = _connect(tf.Weight("w", value, sparse=True, **rule))
    rule, full = conn.update_rule, _uniform(3, *FORM, seed=2)
    rule.eligibility_trace = full[:, None].expand(3, 2, *FORM) if copies else full
    rule._adopt_old_state()
    row, column = value.nonzero(as_tuple=True)
    assert torch.equal(rule.eligibility_trace, full[:, row, column])


def test_the_decay_of_a_value_without_a_feature():
    value = torch.ones(FORM)
    M.NoOp(None, feature_value=value, decay=0.25).update()
    assert torch.equal(value, torch.full(FORM, 0.75))


def test_a_decay_may_be_given_before_there_is_a_value():
    assert M.NoOp(decay=0.25).decay == 0.75


@pytest.mark.parametrize("missing", ["source", "target"])
@pytest.mark.parametrize("rule", ["PostPre", "WeightDependentPostPre", "Hebbian"])
def test_a_rule_that_reads_both_traces_asks_for_both(rule, missing):
    layers = [
        Input(N_IN, traces=missing != "source"),
        LIFNodes(N_OUT, traces=missing != "target"),
    ]
    options = dict(learning_rule=getattr(M, rule), nu=0.1, range=(0.0, 1.0))
    with pytest.raises(AssertionError, match="must record spike traces"):
        _connect(tf.Weight("w", torch.ones(FORM), **options), layers=layers)


def test_diehl_and_cook_built_by_hand_has_weights_from_0_to_1():
    conn, value = _connect(tf.Weight("w", torch.ones(FORM))), torch.full(FORM, 0.25)
    _activity(conn)
    rule = M.DiehlAndCook(conn, feature_value=value, nu=0.1)
    assert (rule.min, rule.max) == (0.0, 1.0)
    rule.update()
    x, s = conn.source.x[0], conn.target.s[0].float()
    torch.testing.assert_close(value, 0.25 + 0.1 * 0.75 * x[:, None] * s)


@pytest.mark.parametrize("sizes", [dict(a_plus=0.5), dict(a_minus=-3.0), "both"])
@pytest.mark.parametrize("rule", ["MSTDP", "MSTDPET"])
def test_a_plus_and_a_minus_reach_the_rule(rule, sizes):
    """The same weights as the older class, and others than with the defaults."""
    sizes = dict(a_plus=0.5, a_minus=-3.0) if sizes == "both" else sizes
    made = []
    for build, module, given in (
        (MCC_Connection, M, sizes),
        (Connection, learning, sizes),
        (MCC_Connection, M, {}),
    ):
        source, target = _layers()
        conn = build(
            source,
            target,
            nu=0.01,
            w=torch.ones(FORM),
            update_rule=getattr(module, rule),
        )
        net = _in_network(conn)
        net.run({"a": _spikes(20)}, time=20, reward=1.0, **given)
        made.append(conn.w.detach().clone())
    new, old, default = made
    torch.testing.assert_close(new, old)
    assert (new - default).abs().max() > 1e-3


def test_the_point_eligibility_without_the_lag():
    """It is there to be read; the trace takes ``1 / tc_e_trace`` of it."""
    options = dict(learning_rule=M.MSTDPET, nu=0.1, zero_lag=True, tc_e_trace=4.0)
    conn = _connect(tf.Weight("w", torch.ones(FORM), **options))
    for step in range(2):  # that of the first is 0: the two halves cancel
        _activity(conn, seed=step)
        conn.update(learning=True, reward=1.0)
    s, t = conn.source.s.float(), conn.target.s.float()
    rule = conn.update_rule
    want = (rule.p_plus.t() @ t + s.t() @ rule.p_minus)[None]
    assert want.any()
    torch.testing.assert_close(rule.eligibility, want)
    torch.testing.assert_close(rule.eligibility_trace, want / 4)


@pytest.mark.parametrize("rule", ["PostPre", "MSTDP", "MSTDPET"])
def test_averaging_waits_for_the_full_buffer_by_default(rule):
    options = dict(learning_rule=getattr(M, rule), nu=0.1, average_update=3)
    conn = _connect(tf.Weight("w", torch.ones(FORM), **options))
    changed = []
    for step in range(6):
        _activity(conn, seed=step)
        before = conn.w.clone()
        conn.update(learning=True, reward=1.0)
        changed.append(not torch.equal(conn.w, before))
    assert changed == [False, False, True] * 2


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("batch", [1, 3])
def test_rmax_with_a_time_constant_per_target(batch):
    """Each target neuron learns as in a connection where all have its constant, and a
    tensor gives no warning.
    """

    def learn(tc):
        source = Input(N_IN, traces=True, traces_additive=True, tc_trace=10.0)
        options = dict(learning_rule=M.Rmax, nu=0.1, tc_e_trace=tc)
        weight = tf.Weight("w", torch.ones(FORM), **options)
        conn = _connect(weight, layers=(source, SRM0Nodes(N_OUT)))
        for step in range(4):
            _activity(conn, seed=step, batch=batch)
            conn.target.s_prob = _uniform(batch, N_OUT, seed=step + 50)
            conn.compute(conn.source.s)
            conn.update(learning=True, reward=1.0)
        return conn.w

    tcs = [2.0, 5.0, 25.0, 100.0]
    alone = torch.stack([learn(tc)[:, i] for i, tc in enumerate(tcs)], 1)
    torch.testing.assert_close(learn(torch.tensor(tcs)), alone)


@pytest.mark.parametrize("continues", [False, True])
def test_averaging_with_one_rate_per_weight(continues):
    """The same rate for every weight gives what one number gives."""

    def learn(nu):
        options = dict(average_update=3, continues_update=continues)
        options.update(learning_rule=M.PostPre, nu=nu)
        conn = _connect(tf.Weight("w", torch.ones(FORM), **options))
        after = []
        for step in range(6):
            _activity(conn, seed=step)
            conn.update(learning=True)
            after.append(conn.w.clone())
        return torch.stack(after)

    want = learn((0.01, 0.02))
    assert (want[-1] != 1).any()
    rates = torch.full(FORM, 0.01), torch.full(FORM, 0.02)
    torch.testing.assert_close(learn(rates), want)


@pytest.mark.parametrize("rule", ["MSTDP", "MSTDPET"])
def test_a_trace_without_memory(rule):
    """A time constant of 0: the trace holds the present spikes only."""
    options = dict(learning_rule=getattr(M, rule), nu=0.1, tc_plus=0.0, tc_minus=0.0)
    conn = _connect(tf.Weight("w", torch.ones(FORM), **options))
    for step in range(3):
        _activity(conn, seed=step)
        conn.update(learning=True, reward=1.0)
    s, t = conn.source.s.float(), conn.target.s.float()
    assert torch.equal(conn.update_rule.p_plus, s)
    assert torch.equal(conn.update_rule.p_minus, -t)


def test_the_rates_of_a_rule_built_without_any():
    conn, value = _connect(tf.Weight("w", torch.ones(FORM))), torch.ones(FORM)
    rule = M.PostPre(conn, feature_value=value)
    torch.testing.assert_close(torch.as_tensor(rule.nu), torch.tensor([0.2, 0.1]))


def test_a_rule_of_your_own_need_not_pass_its_feature_on():
    class Own(M.MCC_LearningRule):
        def __init__(self, connection, feature_value, feature=None, **kwargs):
            super().__init__(connection, feature_value, **kwargs)

        def update(self, **kwargs):
            pass

    weight = tf.Weight("w", torch.ones(FORM), learning_rule=Own, nu=0.1)
    conn = _connect(weight)
    assert conn.update_rule.feature is weight


def test_one_factor_in_a_list_scales_both_rates():
    rule = _connect(tf.Weight("w", torch.ones(FORM), **PAIR)).update_rule
    rule.scale_learning_rates([2.0])
    torch.testing.assert_close(torch.as_tensor(rule.nu), torch.tensor([0.02, 0.04]))


def test_a_reward_per_synapse_on_two_stored_weights():
    """As on the full matrix, where the other weights are held at 0."""
    w = torch.tensor([[0.5, 0.0], [0.0, 0.7]])
    reward = torch.tensor([[[1.0], [-2.0]]])  # one per source neuron

    def learn(**form):
        options = dict(learning_rule=M.MSTDP, nu=0.1)
        conn = _connect(
            tf.Weight("w", w.clone(), **options, **form), layers=_layers(2, 2)
        )
        for step in range(4):
            _activity(conn, seed=step)
            conn.update(learning=True, reward=reward)
        return conn.w.to_dense()

    dense = learn(mask=w == 0)
    assert ((dense != w) == (w != 0)).all()
    torch.testing.assert_close(learn(sparse=True), dense)


def test_diehl_and_cook_refuses_an_open_upper_limit_when_built():
    rule = dict(learning_rule=M.DiehlAndCook, nu=0.1)
    with pytest.raises(ValueError, match="finite"):
        _connect(tf.Weight("w", torch.ones(FORM), range=[0.0, np.inf], **rule))


def test_the_old_name_for_no_learning_gives_no_warning(recwarn):
    conn = _connect(tf.Weight("w", torch.ones(FORM), learning_rule=learning.NoOp))
    assert isinstance(conn.update_rule, M.NoOp) and not recwarn.list


@pytest.mark.parametrize("takes_all", [False, True])
def test_only_a_rule_that_takes_any_option_is_asked_nothing(takes_all, recwarn):
    class Any(M.MCC_LearningRule):
        def __init__(self, connection=None, feature_value=None, **kwargs):
            kwargs.pop("mine", None)
            super().__init__(connection, feature_value, **kwargs)

    class Fixed(M.MCC_LearningRule):
        def __init__(self, connection=None, feature_value=None, nu=None, feature=None):
            super().__init__(connection, feature_value, nu=nu, feature=feature)

    assert M._unread_options(Any if takes_all else Fixed, ["mine"]) == (
        [] if takes_all else ["mine"]
    )


# --- Shapes ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "source, target", [((2, 8), (3, 6, 1)), ((2, 8, 8), (3, 6)), ((8,), (3, 6))]
)
def test_a_convolution_needs_the_same_dimensions_on_both_sides(source, target):
    layers = Input(shape=source), LIFNodes(shape=target)
    with pytest.raises(ValueError, match="the same number on both sides"):
        _connect(tf.Weight("w"), layers=layers, topology=Conv(3))


def test_a_convolution_with_a_bias_of_another_type():
    layers = Input(shape=(2, 5, 5)), LIFNodes(shape=(3, 3, 3))
    w, b = _uniform(3, 2, 3, 3).double(), _uniform(3, seed=1)
    conn = MCC_Conv2dConnection(*layers, 3, w=w, b=b, w_dtype=torch.float64)
    s = _uniform(2, 2, 5, 5, seed=2) < 0.5
    want = torch.nn.functional.conv2d(s.double(), w, b.double())
    torch.testing.assert_close(conn.compute(s), want)


def test_a_source_neuron_whose_weights_sum_to_0_is_excitatory():
    w = torch.tensor([[0.5, -0.5], [-0.5, 0.25]])
    conn = _connect(tf.Weight("w", w, enforce_polarity=True), layers=_layers(2, 2))
    assert torch.equal(conn.w, torch.tensor([[0.5, 0.0], [-0.5, 0.0]]))


@pytest.mark.parametrize("batch", [1, 3])
def test_a_reward_times_rate_of_1_is_not_special(batch):
    def change(nu):
        rule = dict(learning_rule=M.MSTDP, nu=nu, reduction=torch.sum)
        conn = _connect(tf.Weight("w", torch.zeros(FORM), **rule))
        for step in range(3):
            _activity(conn, seed=step, batch=batch)
            conn.update(learning=True, reward=1.0)
        return conn.w

    assert change(1.0).any()
    torch.testing.assert_close(change(1.0), 2 * change(0.5))


@pytest.mark.parametrize("w", [torch.tensor(0.5), _uniform(N_OUT)])
def test_a_mean_field_connection_with_a_bias(w):
    b = _uniform(N_OUT, seed=1)
    conn = MCC_MeanFieldConnection(*_layers(), w=w, b=b)
    s = _uniform(2, N_IN, seed=2) < 0.5
    want = s.float().mean(1, keepdim=True) * w + b
    torch.testing.assert_close(conn.compute(s), want)


def test_a_mean_field_connection_with_a_plain_number():
    conn = MCC_MeanFieldConnection(*_layers(), w=0.5)
    s = _uniform(2, N_IN, seed=2) < 0.5
    want = (s.float().mean(1, keepdim=True) * 0.5).expand(2, N_OUT)
    torch.testing.assert_close(conn.compute(s).expand(2, N_OUT), want)


def test_only_a_dense_connection_computes_sparsely():
    layers = Input(shape=(2, 5)), LIFNodes(shape=(1, 4))
    assert (
        _connect(tf.Weight("w"), layers=layers, topology=Conv(2)).sparse_compute
        is False
    )


def test_a_convolution_from_a_layer_without_channels_is_refused():
    layers = Input(shape=(8,)), LIFNodes(shape=(1, 4))
    with pytest.raises(ValueError, match=r"channels first; not \(8,\)"):
        MCC_Conv1dConnection(*layers, 3)


@pytest.mark.parametrize("form", [(), (2,), (2, 1)])
def test_an_offset_for_all_weights_of_a_convolution(form):
    """One number per weight, or fewer that stand for all of them."""
    layers = Input(shape=(2, 5)), LIFNodes(shape=(1, 4))
    shape = _connect(tf.Weight("w"), layers=layers, topology=Conv(2)).topology
    b = _uniform(*form) if form else torch.tensor(0.5)
    want = b.expand(1, 2, 2).sum().expand(1, 4)
    torch.testing.assert_close(shape.offset(b).view(1, 4), want)


def test_a_channel_whose_weights_sum_to_0_is_excitatory():
    w = torch.tensor([[[0.5, -0.5], [-0.5, 0.25]]])  # one filter, two channels
    layers = Input(shape=(2, 5)), LIFNodes(shape=(1, 4))
    conn = _connect(
        tf.Weight("w", w, enforce_polarity=True), layers=layers, topology=Conv(2)
    )
    assert torch.equal(conn.w, torch.tensor([[[0.5, 0.0], [-0.5, 0.0]]]))


def test_a_reward_times_rate_of_1_is_not_special_for_a_convolution():
    def change(nu):
        layers = (
            Input(shape=(2, 5), traces=True),
            LIFNodes(shape=(1, 4), traces=True),
        )
        options = dict(learning_rule=M.MSTDP, nu=nu, reduction=torch.sum)
        weight = tf.Weight("w", torch.zeros(1, 2, 2), **options)
        conn = _connect(weight, layers=layers, topology=Conv(2))
        for step in range(3):
            _activity(conn, seed=step)
            conn.update(learning=True, reward=1.0)
        return conn.w

    assert change(1.0).any()
    torch.testing.assert_close(change(1.0), 2 * change(0.5))


@pytest.mark.parametrize("batch", [2, 3])
def test_one_set_of_weights_for_a_batch(batch):
    """Also as ``[1, source, target]``, which a feature of your own may give."""

    class Copies(tf.AbstractFeature):
        is_static = value_only = True

        def __init__(self, name, value):
            super().__init__(name=name, value=value)

        def compute(self, s):
            return self.value[None]

        def initialize_value(self):
            return torch.ones(FORM)

    w, s = _uniform(*FORM), _uniform(batch, N_IN, seed=2) < 0.5
    conn = _connect(Copies("w", w.clone()))
    torch.testing.assert_close(conn.compute(s), s.float() @ w)


def test_the_number_of_filters_may_be_a_list_of_one():
    source, target = Input(shape=(1, 6, 6)), LIFNodes(3 * 4)
    for build in (MCC_LocalConnection, MCC_LocalConnection2D):
        assert build(source, target, 4, 2, [3]).topology.n_filters == 3


def test_a_local_matrix_of_another_size_is_refused():
    source, target = Input(shape=(1, 6, 6)), LIFNodes(3 * 4)
    with pytest.raises(ValueError, match=r"w has shape \(36, 1\), not \(36, 12\)"):
        MCC_LocalConnection(source, target, 4, 2, 3, w=torch.ones(36, 1))


def test_a_local_connection_tells_its_geometry():
    source, target = Input(shape=(1, 6, 6)), LIFNodes(3 * 4)
    conn = MCC_LocalConnection(source, target, 4, 2, 3)
    shape = conn.topology
    assert (shape.kernel_size, shape.stride, shape.n_filters) == ((4, 4), (2, 2), 3)
    assert shape.conv_size == (2, 2)


def test_old_arguments_without_a_rate_do_not_learn():
    """As ``Connection``: a rule without ``nu`` changes nothing, and says so."""
    with pytest.warns(UserWarning, match="disable the learning"):
        conn = MCC_Connection(*_layers(), w=torch.ones(FORM), update_rule=M.PostPre)
    _in_network(conn).run({"a": _spikes(10)}, time=10)
    assert torch.equal(conn.w, torch.ones(FORM))


def test_old_arguments_in_other_forms():
    """A sparse matrix, a list and a numpy array of weights, a list for the bias."""
    w, b = (_uniform(*FORM) * (_uniform(*FORM, seed=1) < 0.5)), [0.5, 1.0, 1.5, 2.0]
    for given in (w.to_sparse(), w.tolist(), w.numpy()):
        for limits in ({}, dict(wmin=0.0, wmax=1.0)):
            conn = MCC_Connection(*_layers(), w=given, b=b, **limits)
            assert torch.equal(conn.w, w) and torch.equal(conn.b, torch.tensor(b))


def test_one_number_for_all_weights():
    """It acts for every weight, and cannot learn."""

    def dense(w, **rule):
        return MCC_Connection(*_layers(), w=w, **rule)

    def conv(w, **rule):
        layers = (
            Input(shape=(2, 5), traces=True),
            LIFNodes(shape=(1, 4), traces=True),
        )
        return MCC_Conv1dConnection(*layers, 2, w=w, **rule)

    for build, form in ((dense, FORM), (conv, (1, 2, 2))):
        conn, full = build(0.5), build(torch.full(form, 0.5))
        s = _uniform(3, *conn.source.shape) < 0.5
        assert s.any() and torch.equal(conn.compute(s), full.compute(s))
        with pytest.raises(ValueError, match="needs"):
            build(0.5, update_rule=M.PostPre, nu=0.1)


@pytest.mark.parametrize("limits", [{}, dict(wmin=0.0, wmax=1.0)])
@pytest.mark.parametrize("build", [Connection, MCC_Connection])
def test_weights_without_limits_are_those_of_the_caller(build, limits):
    """As in ``Connection``: only limits make a copy."""
    w = _uniform(*FORM)
    conn = build(*_layers(), w=w, **limits)
    with torch.no_grad():
        conn.w.fill_(0.5)
    assert bool((w == 0.5).all()) == (not limits)


def test_a_numpy_array_as_norm():
    want = 1.0 + np.arange(N_OUT)
    conn = MCC_Connection(*_layers(), w=_uniform(*FORM), norm=want)
    conn.normalize()
    torch.testing.assert_close(conn.w.sum(0), torch.tensor(want).float())


def test_a_target_that_is_no_layer_is_named():
    with pytest.raises(AssertionError, match="Target is not a Nodes object"):
        MCC_Connection(_layers()[0], "b")


# --- Moves, saving and loading --------------------------------------------------------


@devices
def test_everything_of_a_feature_moves_with_the_connection(device):
    """The mask, the limits, the norm, the signs and the rates per weight take the device
    of the connection; the state of the rule too, and that keeps its type.
    """
    weight = tf.Weight(
        "w",
        _uniform(*FORM),
        range=(torch.zeros(FORM), torch.ones(FORM)),
        norm=torch.full((1, N_OUT), 2.0),
        mask=_uniform(*FORM, seed=1) < 0.3,
        enforce_polarity=True,
        learning_rule=M.MSTDPET,
        nu=(torch.full(FORM, 0.01), torch.full(FORM, 0.02)),
    )
    conn = _connect(weight, tf.Normalization("n", weight))
    net = _in_network(conn)
    net.run({"a": _spikes(5)}, time=5, reward=1.0)
    net.to(device).double()
    rule = weight.learning_rule
    double = [weight.value, weight.norm, *weight.range]
    kept = [rule.p_plus, rule.p_minus, rule.eligibility_trace, rule.nu]
    others = [weight.mask, weight.positive]
    for x in double + kept + others:
        assert x.device.type == device
    assert {x.dtype for x in double} == {torch.float64}
    assert {x.dtype for x in kept} == {torch.float32}
    assert {x.dtype for x in others} == {torch.bool}
    before = conn.w.clone()
    net.run({"a": _spikes(5, seed=2).to(device)}, time=5, reward=1.0)
    assert not torch.equal(conn.w, before)
    assert not conn.w[weight.mask].any()
    torch.testing.assert_close(conn.w.abs().sum(0), weight.norm[0])


@needs_gpu
@pytest.mark.parametrize("how", ["feature", "function", "moved"])
@pytest.mark.parametrize("limits", ["numbers", "tensors", "signs"])
def test_a_connection_on_the_gpu_from_parts_on_the_cpu(limits, how):
    """The same weights as on the CPU, whether it is built there or moves there after some
    steps. Two learning rates stay on the CPU, also those of a file.
    """

    def learn(device):
        w, mask = _uniform(*FORM) - 0.3, _uniform(*FORM, seed=1) < 0.3
        low, high, rule = -0.2, 0.5, M.PostPre
        if limits == "tensors":
            rule = M.WeightDependentPostPre  # reads them itself
            low, high = torch.full(FORM, low), torch.full(FORM, high)
        norm = torch.full((1, N_OUT), 1.0)
        signs = _uniform(N_IN, 1, seed=2) < 0.5 if limits == "signs" else None
        w = w.clamp(low, high) * ~mask
        first = "cpu" if how == "moved" else device
        layers = [layer.to(first) for layer in _layers()]
        if how == "function":
            options = dict(wmin=low, wmax=high, update_rule=rule, Dales_rule=signs)
            conn = MCC_Connection(
                *layers, 0.1, w=w, norm=norm, mask=mask, device=first, **options
            )
        else:
            options = dict(range=(low, high), learning_rule=rule, nu=0.1)
            signs = False if signs is None else signs
            weight = tf.Weight(
                "w", w, norm=norm, mask=mask, enforce_polarity=signs, **options
            )
            conn = MulticompartmentConnection(*layers, first, [weight])
        net = _in_network(conn)
        for part in range(2):
            net.run({"a": _spikes(10, seed=part).to(first)}, time=10)
            conn.update_rule.scale_learning_rates(0.5)
            conn.load_state_dict(conn.state_dict())
            assert conn.update_rule.nu.device.type == "cpu"
            conn.update(learning=True)  # the end of a run forgets the kept bounds
            net.to(device)
            first = device
        assert conn.w.device.type == torch.device(device).type
        return conn.w.cpu(), w

    (gpu, start), (cpu, _) = learn("cuda"), learn("cpu")
    assert (cpu - start).abs().max() > 0.05
    torch.testing.assert_close(gpu, cpu)


@devices
def test_a_connection_without_a_device_takes_that_of_its_weights(device):
    source, target = (layer.to(device) for layer in _layers())
    conn = MCC_Connection(source, target, w=_uniform(*FORM).to(device))
    conn.append_pipeline(tf.Bias("late", torch.ones(N_OUT)))
    s = _spikes(1)[0].to(device)
    torch.testing.assert_close(conn.compute(s), s.float() @ conn.w + 1)


def test_a_sparse_matrix_with_a_place_twice_is_added_up():
    w = _uniform(*FORM) * (_uniform(*FORM, seed=1) < 0.5)
    conn = MCC_SparseConnection(*_layers(), w=w)
    places = torch.tensor([[0, 0, 3], [1, 1, 2]])
    conn.w = torch.sparse_coo_tensor(
        places, torch.tensor([1.0, 2.0, 4.0]), FORM, check_invariants=True
    )
    want = torch.zeros(FORM)
    want[0, 1], want[3, 2] = 3.0, 4.0
    assert torch.equal(conn.w.to_dense(), want)
    assert conn.w._nnz() == 2  # one number per weight, which learns once
    s = torch.ones(1, N_IN, dtype=torch.bool)
    assert torch.equal(conn.compute(s)[0], want.sum(0))


@pytest.mark.parametrize("batch", [1, 3])
def test_a_sparse_weight_too_large_for_a_full_matrix(monkeypatch, batch):
    """``test_shape_dense.py`` measures its memory, with several samples."""
    monkeypatch.setattr(topology, "LARGEST_DENSE", 0)
    w = _uniform(*FORM) * (_uniform(*FORM, seed=1) < 0.5)
    conn = _connect(tf.Weight("w", w.clone(), sparse=True))
    s = _uniform(batch, N_IN, seed=2) < 0.5
    torch.testing.assert_close(conn.compute(s), s.float() @ w)


@pytest.mark.parametrize("rule", ["MSTDPET", "Rmax"])
def test_a_full_matrix_in_place_of_a_sparse_value(rule):
    """The rule starts afresh with it. (The first change of ``MSTDPET`` is 0.)"""
    options = dict(learning_rule=getattr(M, rule), nu=0.1, sparse=True)
    weight = tf.Weight("w", _uniform(*FORM), **options)
    source = Input(N_IN, traces=True, traces_additive=True, tc_trace=10.0)
    conn = _connect(weight, layers=(source, SRM0Nodes(N_OUT, traces=True)))
    for step in range(6):
        if step == 2:
            before = weight.value = weight.value.to_dense()
            before = before.clone()
        _activity(conn, seed=step)
        conn.target.s_prob = _uniform(1, N_OUT, seed=step + 50)
        conn.compute(conn.source.s)
        conn.update(learning=True, reward=1.0)
    assert weight.value.isfinite().all() and not torch.equal(weight.value, before)


def test_the_places_of_sparse_weights_can_be_read():
    """Torch gives them only of a matrix that is marked as sorted, without doubles."""
    w = _uniform(*FORM) * (_uniform(*FORM, seed=1) < 0.5)
    conn = _connect(tf.Weight("w", w.clone(), sparse=True))
    assert torch.equal(conn.w.indices(), w.nonzero().t())
    assert torch.equal(conn.w.values(), w[w != 0])


def test_a_connection_of_0_3_5_with_a_linked_feature():
    """The release kept no shape. (``test_shape_dense.py`` reads real files, without a
    linked feature.)
    """
    weight = tf.Weight("w", _uniform(*FORM), **PAIR)
    conn = _connect(weight, tf.Weight("v", parent_feature=weight))
    state = {k: v for k, v in vars(conn).items() if k != "topology"}
    old = MulticompartmentConnection.__new__(MulticompartmentConnection)
    old.__setstate__({**state, "sparse_compute": False})
    s = _spikes(1)[0]
    assert torch.equal(old.compute(s), conn.compute(s))


def test_a_plain_tensor_takes_the_sparse_weights_in_place():
    w = _uniform(*FORM) * (_uniform(*FORM, seed=1) < 0.5)
    conn = MCC_SparseConnection(*_layers(), w=w)
    total = torch.ones(FORM)
    total.add_(conn.w)
    torch.testing.assert_close(total, 1 + w)


def test_one_limit_leaves_the_other():
    conn = MCC_Connection(*_layers(), w=torch.ones(FORM), wmin=-1.0, wmax=2.0)
    conn.wmin = 0.5
    assert (conn.wmin, conn.wmax) == (0.5, 2.0)
    conn.wmax = 1.5
    assert (conn.wmin, conn.wmax) == (0.5, 1.5)


def test_sparse_compute_is_an_option_of_the_dense_shape():
    conn = MCC_Connection(*_layers(), w=_uniform(*FORM))
    s = _spikes(1)[0]
    want = conn.compute(s)
    conn.sparse_compute = True
    assert conn.topology.sparse_compute and conn.sparse_compute
    torch.testing.assert_close(conn.compute(s), want)
    layers = Input(shape=(2, 5, 5)), LIFNodes(shape=(3, 3, 3))
    conv = MCC_Conv2dConnection(*layers, 3)
    with pytest.raises(ValueError, match="only on the Dense shape"):
        conv.sparse_compute = True


def _with_all_kinds(seed=0):
    weight = tf.Weight("w", _uniform(*FORM, seed=seed), norm=1.0, **PAIR)
    bias = tf.Bias("b", _uniform(N_OUT, seed=seed + 1))
    return _connect(weight, tf.Normalization("n", weight), tf.MeanField(), bias)


def test_a_sub_feature_has_nothing_to_save():
    first, second = _with_all_kinds(), _with_all_kinds(seed=5)
    state = first.state_dict()
    assert {"feature.w", "feature.b"} <= set(state)
    assert not any(k.startswith("feature.n") for k in state)
    second.load_state_dict(state)
    s = _spikes(1)[0]
    torch.testing.assert_close(first.compute(s), second.compute(s))


def test_a_state_dict_may_hold_the_weights_themselves():
    conn = _with_all_kinds()
    assert conn.state_dict(keep_vars=True)["feature.w"] is conn.w
    assert conn.state_dict()["feature.w"] is not conn.w


@pytest.mark.parametrize("key", ["feature.w", "feature.b"])
def test_a_file_without_a_value_is_refused(key):
    conn = _with_all_kinds()
    state = conn.state_dict()
    del state[key]
    with pytest.raises(RuntimeError, match=f'Missing key.*"{key}"'):
        _with_all_kinds().load_state_dict(state)
    assert conn.load_state_dict(state, strict=False).missing_keys == [key]


def test_limits_per_weight_of_an_old_file():
    low, high = -_uniform(*FORM), 1 + _uniform(*FORM, seed=1)
    old = Connection(*_layers(), w=torch.ones(FORM), wmin=low, wmax=high)
    new = MCC_Connection(*_layers(), w=torch.zeros(FORM))
    new.load_state_dict(old.state_dict())
    assert torch.equal(new.w, old.w)
    assert torch.equal(new.wmin, low) and torch.equal(new.wmax, high)


def test_a_mask_of_another_form_in_a_file():
    def build():
        mask = _uniform(*FORM, seed=1) < 0.3
        return _connect(tf.Weight("w", _uniform(*FORM), mask=mask))

    state, conn = build().state_dict(), build()
    state["feature.w.mask"] = torch.ones(1, N_OUT, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="the mask in the file has shape"):
        conn.load_state_dict(state)
    assert conn.w.any()


def _masked(seed, w_seed=0):
    mask = _uniform(*FORM, seed=seed) < 0.3
    return _connect(tf.Weight("w", _uniform(*FORM, seed=w_seed), mask=mask))


def test_the_mask_of_a_file_warns_only_if_it_frees_a_weight(recwarn):
    conn = _masked(seed=1)
    conn.load_state_dict(_masked(seed=1, w_seed=5).state_dict())
    assert not recwarn.list
    with pytest.warns(UserWarning, match="lets weights act that this connection held"):
        conn.load_state_dict(_masked(seed=2).state_dict())


def test_a_sparse_weight_takes_no_mask_from_a_file():
    w = _uniform(*FORM)
    state = _connect(tf.Weight("w", w.clone(), sparse=True)).state_dict()
    state["feature.w.mask"] = torch.ones(1, *FORM, dtype=torch.bool)
    with pytest.raises(RuntimeError, match="a sparse weight takes no mask"):
        _connect(tf.Weight("w", w.clone(), sparse=True)).load_state_dict(state)


def _adapting(window):
    hidden = [_uniform(3, window), _uniform(1, 3, seed=1)]
    start = _uniform(*FORM) < 0.5
    return _connect(tf.AdaptationBaseSynapsHistory("a", start, ann_values=hidden))


@pytest.mark.parametrize("change", ["double", "half"])
def test_an_adaptation_feature_after_a_change_of_type(change):
    """The weights change their type, the small network that decides does not."""
    same, other = _adapting(4), getattr(_adapting(4), change)()
    for s in _spikes(12):
        want, got = same.compute(s), other.compute(s)
        assert torch.equal(want, got.to(want.dtype))
    assert want.any()


def test_what_a_feature_keeps_has_to_fit_and_to_be_there():
    state, key = _adapting(4).state_dict(), "feature.a.spike_buffer"
    with pytest.raises(RuntimeError, match=f"size mismatch for {key}"):
        _adapting(5).load_state_dict(state)
    del state[key]
    with pytest.raises(RuntimeError, match=f'Missing key.*"{key}"'):
        _adapting(4).load_state_dict(state)


def test_what_a_shape_keeps_has_to_fit_and_to_be_there():
    def build(n):
        return MCC_MaxPool1dConnection(
            Input(shape=(1, n)), LIFNodes(shape=(1, n - 1)), 2
        )

    state, key = build(6).state_dict(), "topology.firing_rates"
    with pytest.raises(RuntimeError, match=f"size mismatch for {key}"):
        build(7).load_state_dict(state)
    del state[key]
    with pytest.raises(RuntimeError, match=f'Missing key.*"{key}"'):
        build(6).load_state_dict(state)


def test_an_old_file_without_limits_leaves_the_present_ones():
    old = Connection(*_layers(), w=torch.ones(FORM), wmin=0.0, wmax=1.0)
    state = {k: v for k, v in old.state_dict().items() if k not in ("wmin", "wmax")}
    new = MCC_Connection(*_layers(), w=torch.zeros(FORM), wmin=-3.0, wmax=3.0)
    new.load_state_dict(state)
    assert (float(new.wmin), float(new.wmax)) == (-3.0, 3.0)


def test_a_linked_feature_of_0_3_5_learns_with_its_parent():
    """There each of the two rules held the value; only the parent's may learn."""

    def build():
        weight = tf.Weight("w", _uniform(*FORM), range=[0.0, 1.0], **PAIR)
        return _connect(weight, tf.Weight("v", parent_feature=weight))

    conn, before = build(), build()
    for f in before.pipeline:
        f.learning_rule.feature = M._BareValue(f.value, (0.0, 1.0))
    state = {k: v for k, v in vars(before).items() if k != "topology"}
    old = MulticompartmentConnection.__new__(MulticompartmentConnection)
    old.__setstate__({**state, "sparse_compute": False})
    for c in (conn, old):
        _activity(c)
        c.update(learning=True)
    assert not torch.equal(conn.w, _uniform(*FORM))
    assert torch.equal(old.w, conn.w)
    assert old.pipeline[1].learning_rule.feature is None


def test_a_connection_of_0_3_5_without_a_rule_has_no_limits():
    conn = _connect(tf.Weight("w", _uniform(*FORM)))
    del conn.pipeline[0].range
    state = {k: v for k, v in vars(conn).items() if k != "topology"}
    old = MulticompartmentConnection.__new__(MulticompartmentConnection)
    old.__setstate__({**state, "sparse_compute": False})
    assert (float(old.wmin), float(old.wmax)) == (-np.inf, np.inf)


# --- A window of past spikes ----------------------------------------------------------


def _windowed(new_habits, **options):
    source = Input(N_IN, traces=True)
    target = CSRMNodes(N_OUT, res_window_size=3)
    if new_habits:
        weight = tf.Weight("w", _uniform(*FORM), **options)
        return _connect(weight, layers=(source, target))
    return MCC_Connection(source, target, w=_uniform(*FORM), **options)


@pytest.mark.parametrize("new_habits", [False, True])
def test_a_reset_empties_the_window(new_habits):
    conn = _windowed(new_habits)
    fresh = [conn.compute_window(s) for s in _spikes(4)]
    assert (conn.out_w is None, conn.s_w is None) == (not new_habits, new_habits)
    conn.reset_state_variables()
    again = [conn.compute_window(s) for s in _spikes(4)]
    assert all(torch.equal(a, b) for a, b in zip(fresh, again))


@pytest.mark.parametrize("new_habits", [False, True])
def test_a_window_normalizes_after_each_step(new_habits):
    conn = _windowed(new_habits, norm=1.0, norm_frequency="time step")
    assert (conn.w.sum(0) - 1).abs().max() > 0.1
    conn.compute_window(_spikes(1)[0])
    torch.testing.assert_close(conn.w.sum(0), torch.ones(N_OUT))


# --- Features -------------------------------------------------------------------------


def test_a_class_that_computes_by_itself_says_what_it_reads():
    """The connection keeps a result through a learning step only if it follows from the
    value alone. A class with its own ``compute`` or ``update`` has to say that itself.
    """

    def compute(self, s):
        return self.value * 2

    def kind(**of_class):
        return type("Mine", (tf.Weight,), of_class)

    assert kind().value_only
    assert not kind(compute=compute).value_only
    assert not kind(update=lambda self, **kwargs: None).value_only
    assert kind(compute=compute, value_only=True).value_only
    assert not type("Child", (kind(compute=compute),), {}).value_only


@pytest.mark.parametrize("value", [-1.5, 1.5, torch.full(FORM, 1.5)])
@pytest.mark.parametrize("cls", [tf.Intensity, tf.Degradation])
def test_a_value_outside_the_range_is_refused(cls, value):
    """Without a range it is that from -1 to 1, with both ends."""
    with pytest.raises(AssertionError, match="out of range"):
        cls("f", value)
    cls("f", -1.0), cls("f", 1.0)


def test_a_bias_keeps_to_its_range():
    tf.Bias("b", 100.0)
    tf.Bias("b", 0.5, range=(0.5, 1.0))
    with pytest.raises(AssertionError, match="out of range"):
        tf.Bias("b", 1.5, range=(0.5, 1.0))


def test_a_probability_starts_within_its_range():
    torch.manual_seed(0)
    feature = tf.Probability("p", range=(0.2, 0.4))
    _connect(feature, layers=_layers(20, 20))
    p = feature.value
    assert p.min() == 0.2 and p.max() == 0.4 and len(p.unique()) > 10
    limits = [torch.zeros(FORM), torch.full(FORM, 0.5)]
    tf.Probability("p", torch.full(FORM, 0.5), range=limits)
    with pytest.raises(AssertionError, match="less than 0"):
        tf.Probability("p", torch.full(FORM, 0.5), range=[limits[0] - 0.1, limits[1]])


@pytest.mark.parametrize("cls", [tf.Weight, tf.Probability])
def test_one_end_of_a_range_may_be_a_tensor(cls):
    low, high = torch.zeros(FORM), torch.full(FORM, 0.5)
    for limits in ((0.0, high), (low, 0.5)):
        for value in (0.0, 0.5, high):
            cls("f", value, range=limits)
        with pytest.raises(AssertionError, match="out of range"):
            cls("f", 0.75, range=limits)


@pytest.mark.parametrize("limits", [None, (0.0, 1.0)])
def test_random_intensities_keep_to_the_range(limits):
    torch.manual_seed(0)
    feature = tf.Intensity("i", range=limits)
    _connect(feature, layers=_layers(100, 100))
    want = [-1.0, 0.0, 1.0] if limits is None else [0.0, 1.0]
    values, counts = feature.value.unique(return_counts=True)
    assert values.tolist() == want
    # Each sign has a third of the draws; what is out of range goes to its end.
    share = counts / counts.sum()
    torch.testing.assert_close(share[-1], torch.tensor(1 / 3), atol=0.02, rtol=0)


@pytest.mark.parametrize(
    "build",
    [
        lambda: tf.Probability("f", torch.ones(3, 3)),
        lambda: tf.Mask("f", torch.ones(3, 3, dtype=torch.bool)),
    ],
)
def test_a_value_of_another_size_is_refused(build):
    with pytest.raises(ValueError, match=r"has a value of shape \(3, 3\)"):
        _connect(build())


def test_a_feature_cannot_be_linked_to_one_of_another_size():
    mine, other = tf.Weight("m", torch.ones(FORM)), tf.Weight("o", torch.ones(5, 3))
    held = [_connect(mine), _connect(other, layers=_layers(5, 3))]
    with pytest.raises(ValueError, match=r"has a value of shape \(5, 3\)"):
        mine.link(other)
    del held


@pytest.mark.parametrize("value", [None, 0.5])
@pytest.mark.parametrize("form", [(3, 3), (N_OUT,)])
def test_a_mask_of_another_size_is_refused(form, value):
    """Also one row, which would hold whole target neurons at 0."""
    weight = tf.Weight("w", value, mask=_uniform(*form) < 0.5)
    with pytest.raises(ValueError, match="this connection needs"):
        _connect(weight)


@pytest.mark.parametrize("frequency", ["sample", "time step"])
def test_weights_are_normalized_when_asked(frequency):
    """At every time step or after every sample, not both."""
    w, s = _uniform(*FORM), _spikes(1)[0]
    conn = _connect(tf.Weight("w", w.clone(), norm=1.0, norm_frequency=frequency))

    def is_normal():
        return bool(((conn.w.sum(0) - 1).abs() < 1e-5).all())

    conn.compute(s)
    assert is_normal() == (frequency == "time step")
    conn.w = w
    conn.normalize()
    assert is_normal() == (frequency == "sample")


def test_a_reset_reads_the_features_again():
    """A function of your own may give something else after it."""
    factor, d = [1.0], _uniform(*FORM)
    feature = tf.Degradation("d", d, degrade_function=lambda x: x * factor[0])
    conn, s = _connect(feature), _spikes(1)[0]
    first = conn.compute(s).clone()
    factor[0] = 2.0
    conn.reset_state_variables()
    torch.testing.assert_close(conn.compute(s), first - d.sum(0))


def test_parts_without_a_connection():
    """A shape without layers says so, and a feature may be reset."""
    assert Conv(3).source is None and Conv(3).target is None
    weight = tf.Weight("w", _uniform(*FORM))
    weight.reset_state_variables()
    assert torch.equal(weight.value, _uniform(*FORM))


def test_a_sub_feature_runs_at_every_step():
    class Count(tf.AbstractSubFeature):
        def __init__(self, name, parent):
            super().__init__(name, parent)
            self.n = 0
            self.sub_feature = self.count

        def count(self):
            self.n += 1

    weight = tf.Weight("w", _uniform(*FORM))
    counter = Count("c", weight)
    conn = _connect(weight, counter)
    for s in _spikes(5):
        conn.compute(s)
    assert counter.n == 5


@pytest.mark.parametrize("value", [-0.5, 1.5])
def test_a_probability_is_between_0_and_1(value):
    with pytest.raises(AssertionError, match="out of range"):
        tf.Probability("p", torch.full(FORM, value))


def test_a_mask_without_a_value_lets_a_few_synapses_through():
    torch.manual_seed(0)
    conn = _connect(tf.Mask("m"), layers=_layers(200, 200))
    assert 0.008 < conn.pipeline[0].value.float().mean() < 0.012


def test_a_value_of_another_type_is_converted_with_a_warning():
    with pytest.warns(UserWarning, match="data type torch.float64 but parameter"):
        weight = tf.Weight("w", _uniform(*FORM).double())
    assert weight.value.dtype == torch.float32


@pytest.mark.parametrize("low", [1.0, torch.full(FORM, 1.0)])
def test_a_reversed_range_is_refused_when_the_feature_is_built(low):
    with pytest.raises(AssertionError, match="larger than"):
        tf.Weight("w", torch.ones(FORM), range=[low, 0.5])


def test_the_ends_of_what_a_feature_takes():
    assert tf.Weight("w", torch.zeros(FORM), range=[0, 0]).range == [0, 0]
    low = torch.zeros(FORM)
    assert tf.Weight("w", low.clone(), range=[low, low + 0.0]).range[0] is low
    assert tf.Weight("w", torch.ones(FORM), decay=None).value.all()
    with pytest.raises(AssertionError, match="decay should be of type float"):
        tf.Weight("w", torch.ones(FORM), decay=1)
    conn = _connect(tf.Weight("w", torch.ones(FORM), decay=1.0))
    conn.update(learning=True)
    assert not conn.w.any()


# --- The adaptation features ----------------------------------------------------------


class _Slow:
    """The two adaptation features, one synapse at a time. ``first`` is ``[hidden,
    window]`` and ``second`` ``[1, hidden]``.
    """

    def __init__(self, start, first, second, rate, decay):
        self.mask, self.first, self.second = start.clone(), first, second
        self.start, self.rate, self.decay = start, rate, decay
        self.reset()
        self.value, self.decided = torch.zeros_like(start), True

    def reset(self):
        self.window = torch.zeros(*self.start.shape, self.first.shape[1])
        self.n, self.value, self.decided = 0, self.start.clone(), False

    def step(self, s):
        """``s``: ``[batch, source]``."""
        size = self.first.shape[1]
        # The first step counts always, a later one only if there was a spike.
        if self.n == 0 or s.any():
            for i in range(len(self.start)):
                self.window[i, :, self.n % size] = float(s[:, i].any())
            self.n += 1
        if self.n % size == 0:
            for i in range(self.start.shape[0]):
                for j in range(self.start.shape[1]):
                    hidden = (self.first @ self.window[i, j]).clamp(min=0)
                    decision = torch.tanh(self.second @ hidden)[0]
                    new = self.mask[i, j] + self.rate * decision + self.decay
                    self.mask[i, j] = min(1.0, max(-1.0, float(new)))
            self.value, self.decided = (self.mask > 0).float(), True
        return self.value


@pytest.mark.parametrize("rates", [(), (0.7, 0.05), (0.0, 0.0)])
@pytest.mark.parametrize("m", [1, N_OUT])
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize(
    "cls, decay",
    [(tf.AdaptationBaseSynapsHistory, 0.001), (tf.AdaptationBaseOtherSynaps, 0.01)],
)
def test_adaptation_follows_the_slow_version(cls, decay, sparse, m, rates):
    """Over silent steps, single spikes, batches and a reset."""
    start = _uniform(N_IN, m) * 2 - 1
    start[2] = 0.0  # closed
    first, second = _uniform(5, 3, seed=1) * 4 - 2, _uniform(1, 5, seed=2) * 4 - 2
    slow = _Slow(start, first, second, *(rates or (0.1, decay)))
    options = dict(zip(("const_update_rate", "const_decay"), rates))
    ann = [first.clone(), second.clone()]
    feature = cls("a", start.clone(), ann_values=ann, sparse=sparse, **options)
    conn = _connect(feature, layers=_layers(N_IN, m))
    seen = set()
    for step in range(60):
        if step in (21, 41):  # in the middle of a window, once before a silent step
            conn.reset_state_variables()
            slow.reset()
        s = _uniform(1 + step % 2, N_IN, seed=step) < (0.0, 0.1, 0.4)[step % 3]
        want = s.float() @ slow.step(s)
        torch.testing.assert_close(conn.compute(s), want)
        torch.testing.assert_close(feature.mask, slow.mask)
        # The starting mask, which a reset brings back, is stored dense.
        assert feature.value.is_sparse == (sparse and slow.decided)
        seen.add(tuple(slow.value.flatten().tolist()))
    assert len(seen) > 2
    torch.testing.assert_close(feature.ann.fc1.weight, first)


def test_adaptation_goes_on_from_a_file():
    """A network that loads the state in the middle of a window goes on as the first."""

    def build():
        ann = [_uniform(5, 3, seed=1) * 4 - 2, _uniform(1, 5, seed=2) * 4 - 2]
        start = _uniform(*FORM) * 2 - 1
        return _connect(
            tf.AdaptationBaseSynapsHistory("a", start, ann_values=ann, const_decay=0.05)
        )

    first, second = build(), build()
    spikes = _spikes(20)
    spikes[7] = False  # skipped by one that knows that it has started
    for s in spikes[:7]:
        first.compute(s)
    second.load_state_dict(copy.deepcopy(first.state_dict()))
    for s in spikes[7:]:
        assert torch.equal(first.compute(s), second.compute(s))
    a, b = (c.pipeline[0] for c in (first, second))
    assert torch.equal(a.mask, b.mask) and a.counter == b.counter
