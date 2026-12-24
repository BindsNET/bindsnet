"""Wrong use and unusual use of a ``MulticompartmentConnection``: a right result, or an
error that names the mistake, and nothing half done after a refusal.

Each test failed on the code before the repair it belongs to.
"""

import io
import math

import pytest
import torch

from bindsnet.learning import MCC_learning as M
from bindsnet.network import Network, nodes
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.topology import MCC_Conv2dConnection, MulticompartmentConnection

N_IN, N_OUT = 6, 4
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _uniform(*shape, seed=0):
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def _network(*pipeline, target=None):
    """A network whose one connection, ``a`` to ``b``, has this pipeline."""
    net = Network()
    net.add_layer(Input(N_IN, traces=True, traces_additive=True), "a")
    net.add_layer(target or LIFNodes(N_OUT, traces=True, thresh=-60.0), "b")
    conn = MulticompartmentConnection(
        net.layers["a"], net.layers["b"], "cpu", list(pipeline)
    )
    net.add_connection(conn, "a", "b")
    return net, conn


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


# --- Arguments ------------------------------------------------------------------------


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


# --- Devices --------------------------------------------------------------------------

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
