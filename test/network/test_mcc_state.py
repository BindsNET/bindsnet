"""MulticompartmentConnection pipeline bookkeeping: saving and loading feature state,
sub-features, and pipeline edits."""

import pytest
import torch

from bindsnet.learning import MCC_learning
from bindsnet.models import DiehlAndCook2015
from bindsnet.network import Network
from bindsnet.network import topology_features as tf
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MulticompartmentConnection


def _net(pipeline, n_in=6, n_out=4, batch=1):
    net = Network(dt=1.0, batch_size=batch)
    net.add_layer(Input(n=n_in, traces=True), "in")
    net.add_layer(LIFNodes(n=n_out, traces=True, thresh=-60.0), "out")
    conn = MulticompartmentConnection(
        net.layers["in"], net.layers["out"], device="cpu", pipeline=pipeline
    )
    net.add_connection(conn, "in", "out")
    return net, conn


def _spikes(steps, n=6, batch=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(steps, batch, n, generator=g) < 0.5


def test_duplicate_feature_names_refuse_to_save():
    """Two features named "w" would share one state_dict key.

    Caught: saving without the name check (the Bias value overwrote the Weight's).
    """
    _, conn = _net(
        [tf.Weight("w", torch.ones(6, 4)), tf.Bias("w", torch.full((6, 4), 7.0))]
    )
    with pytest.raises(ValueError, match="unique"):
        conn.state_dict()


def test_load_rejects_wrong_shape():
    """A feature value of another shape is an error, as for a normal Parameter.

    Caught: loading with a plain copy_ (a [1, 4] row was broadcast over [6, 4]).
    """
    _, conn = _net([tf.Weight("w", torch.rand(6, 4))])
    state = conn.state_dict()
    state["feature.w"] = torch.ones(1, 4)
    with pytest.raises(RuntimeError, match="size mismatch for feature.w"):
        conn.load_state_dict(state)


def test_adaptation_feature_state_round_trip():
    """The adaptation features' mask, spike buffer and counter are saved and loaded,
    so a reloaded copy continues exactly.

    Caught: saving only ``value`` (the copy's mask and counter restarted).
    """

    def build():
        torch.manual_seed(0)
        ann = [torch.rand(4, 4) - 0.5, torch.rand(1, 4) - 0.5]
        adapt = tf.AdaptationBaseSynapsHistory(
            "a", value=torch.rand(6, 4) - 0.5, ann_values=ann
        )
        return _net([tf.Weight("w", torch.rand(6, 4) * 4, range=[0, 10]), adapt])

    net, _ = build()
    x = _spikes(80)
    net.run(inputs={"in": x[:40]}, time=40)
    copy, _ = build()
    copy.load_state_dict(net.state_dict())
    net.run(inputs={"in": x[40:]}, time=40)
    copy.run(inputs={"in": x[40:]}, time=40)
    a, b = net.connections[("in", "out")], copy.connections[("in", "out")]
    assert torch.equal(a.feature_index["a"].mask, b.feature_index["a"].mask)
    assert torch.equal(a.feature_index["a"].value, b.feature_index["a"].value)
    assert torch.equal(net.layers["out"].v, copy.layers["out"].v)


def test_updating_parent_learns_once_per_step():
    """With an Updating sub-feature in the pipeline, its parent learns when that
    entry runs, not a second time in the connection's update.

    Caught: the connection's update also updating the driven parent (the weight
    change doubled).
    """
    x = _spikes(20)

    def change(with_updating):
        torch.manual_seed(0)
        w = tf.Weight(
            "w",
            torch.rand(6, 4) * 4,
            range=[0, 10],
            nu=(1e-2, 1e-2),
            learning_rule=MCC_learning.PostPre,
        )
        pipeline = [w, tf.Updating("u", parent_feature=w)] if with_updating else [w]
        net, conn = _net(pipeline)
        w0 = w.value.clone()
        net.run(inputs={"in": x}, time=20)
        return (w.value - w0).sum()

    once, via_updating = change(False), change(True)
    assert once != 0
    # Updating runs during compute, so the schedule differs slightly; the change
    # must be that of one update per step, not two.
    assert (via_updating - once).abs() < (via_updating - 2 * once).abs()


def test_sub_feature_parent_must_be_in_pipeline():
    """A sub-feature runs a method of its parent, which must be primed in the same
    pipeline; otherwise the constructor says so.

    Caught: building it (Network.run later raised an unclear TypeError).
    """
    w = tf.Weight(
        "w", torch.rand(6, 4), nu=(1e-2, 1e-2), learning_rule=MCC_learning.PostPre
    )
    with pytest.raises(ValueError, match="must be in the same pipeline"):
        _net([tf.Weight("v", torch.rand(6, 4)), tf.Updating("u", parent_feature=w)])


def test_insert_pipeline_inserts_at_index():
    """insert_pipeline(feature, index) puts the feature at ``index``.

    Caught: list.insert called with its arguments swapped (TypeError).
    """
    w = tf.Weight("w", torch.rand(6, 4))
    _, conn = _net([w])
    bias = tf.Bias("b", torch.rand(6, 4))
    conn.insert_pipeline(bias, 0)
    assert conn.pipeline[0] is bias and conn.feature_index["b"] is bias


def test_connections_built_without_a_pipeline_do_not_share_one():
    """Caught: ``pipeline=[]`` as the default, one list for every connection."""
    conns = [
        MulticompartmentConnection(Input(n=6), LIFNodes(n=4), device="cpu")
        for _ in range(2)
    ]
    conns[0].append_pipeline(tf.Weight("w", torch.ones(6, 4)))
    assert len(conns[0].pipeline) == 1 and conns[1].pipeline == []


@pytest.mark.parametrize("edit", ["append", "insert", "remove"])
def test_pipeline_edits_take_effect_at_once(edit):
    """A static pipeline is folded once and kept. Editing the pipeline must drop it.

    Caught: append, insert and remove leaving the fold in place (a halving feature
    added between two calls of ``compute`` did nothing).
    """
    halve = tf.Intensity("half", torch.full((6, 4), 0.5))
    pipeline = [tf.Weight("w", torch.ones(6, 4))]
    if edit == "remove":
        pipeline.append(halve)
    _, conn = _net(pipeline)
    s = torch.ones(1, 6)
    before = conn.compute(s).clone()
    if edit == "append":
        conn.append_pipeline(halve)
    elif edit == "insert":
        conn.insert_pipeline(halve, 0)
    else:
        conn.remove_pipeline(halve)
    factor = 2.0 if edit == "remove" else 0.5
    assert torch.equal(conn.compute(s), factor * before)


def test_linked_feature_has_a_working_rule():
    """A feature that shares its parent's value gets a multicompartment ``NoOp``, also
    when ``link`` is called directly.

    Caught: ``link`` assigning the class ``bindsnet.learning.NoOp`` (update raised).
    """
    parent = tf.Probability("p", torch.full((6, 4), 0.5))
    child = tf.Probability("c", parent_feature=parent)
    other = tf.Probability("o", torch.full((6, 4), 0.25))
    _net([parent, child, other])
    other.link(parent)
    for feature in (child, other):
        assert feature.value is parent.value
        assert isinstance(feature.learning_rule, MCC_learning.NoOp)
        feature.update()
        feature.reset_state_variables()


# --- Sparse weights: one shared copy, or one per sample ------------------------------


def _sparse_net(value, batch, learn=True, seed=0):
    kw = dict(nu=(1e-3, 2e-3), learning_rule=MCC_learning.PostPre) if learn else {}
    w = tf.Weight("w", value, range=[0, 10], sparse=True, batch_size=batch, **kw)
    net, _ = _net([w], batch=batch)
    return net, w


def test_sparse_weight_is_stored_once():
    """A ``[source, target]`` value is shared by the batch, whatever ``batch_size`` says.

    Caught: one copy per sample.
    """
    value = torch.rand(6, 4) * 4
    _, w = _sparse_net(value, batch=5)
    assert w.value.shape == (1, 6, 4)
    assert torch.equal(w.value.to_dense()[0], value)
    model = DiehlAndCook2015(n_inpt=6, n_neurons=4, sparse=True, batch_size=5)
    for conn in model.connections.values():
        assert conn.pipeline[0].value.shape[0] == 1


def test_sparse_probability_still_draws_per_sample():
    """A sparse ``Probability`` is stored once too, but each sample has its own draw: the
    draws that one stored copy per sample gave.

    Caught: one draw shared by the batch.
    """
    value = 0.1 + 0.8 * torch.rand(6, 4, generator=torch.Generator().manual_seed(1))
    p = tf.Probability("p", value, sparse=True, batch_size=3)
    _net([p], batch=3)
    assert p.value.shape == (1, 6, 4)
    torch.manual_seed(0)
    draw = p.compute(None).to_dense()
    torch.manual_seed(0)
    assert torch.equal(draw, torch.bernoulli(value.repeat(3, 1, 1)))
    assert not torch.equal(draw[0], draw[1])


def test_linked_sparse_probability_draws_per_sample():
    """Also when its value is that of a sparse ``Weight``, which is stored once.

    Caught: one draw shared by the batch.
    """
    w = tf.Weight("w", torch.full((6, 4), 0.5), sparse=True, batch_size=3)
    p = tf.Probability("p", parent_feature=w, sparse=True, batch_size=3)
    _net([w, p], batch=3)
    assert p.value is w.value
    draw = p.compute(None).to_dense()
    assert draw.shape == (3, 6, 4)
    assert not torch.equal(draw[0], draw[1])


def test_sparse_probability_of_each_sample():
    """A ``[batch, source, target]`` value gives each sample its own probabilities.

    Caught: using the first sample's for all.
    """
    value = torch.stack([torch.ones(6, 4), torch.full((6, 4), 1e-6)])
    p = tf.Probability("p", value, sparse=True, batch_size=2)
    _net([p], batch=2)
    draw = p.compute(None).to_dense()
    assert draw[0].all() and not draw[1].any()


def test_per_sample_sparse_weights():
    """A ``[batch, source, target]`` value gives each sample its own weights: without
    learning, each sample has the voltages of its own separate run; with learning,
    every copy gets the same change (away from the bounds).

    Caught: using the first copy for the whole batch; each copy learning alone.
    """
    batch, steps = 3, 30
    g = torch.Generator().manual_seed(3)
    value = 1.0 + 2.0 * torch.rand(batch, 6, 4, generator=g)
    x = _spikes(steps, batch=batch)
    together, _ = _sparse_net(value, batch, learn=False)
    together.add_monitor(Monitor(together.layers["out"], ["v"], time=steps), "out")
    together.run(inputs={"in": x.clone()}, time=steps)
    v = together.monitors["out"].get("v")
    for b in range(batch):
        alone, _ = _sparse_net(value[b], 1, learn=False)
        alone.add_monitor(Monitor(alone.layers["out"], ["v"], time=steps), "out")
        alone.run(inputs={"in": x[:, b : b + 1].clone()}, time=steps)
        torch.testing.assert_close(v[:, b], alone.monitors["out"].get("v")[:, 0])
    assert not torch.equal(v[:, 0], v[:, 1])

    learning, w = _sparse_net(value, batch)
    learning.run(inputs={"in": x.clone()}, time=steps)
    change = w.value.to_dense() - value
    assert change[0].abs().max() > 1e-3
    for b in range(1, batch):
        torch.testing.assert_close(change[b], change[0], rtol=0, atol=2e-6)


def test_weights_learn_from_every_sample_when_the_batch_grows():
    """Built for one sample and run with three: sparse weights, and the average of the
    last one update, learn as plain dense weights do.

    Caught: the update of the first sample only.
    """
    value, x = 1.0 + torch.rand(6, 4), _spikes(20, batch=3)
    learned = []
    for sparse, average in ((False, 0), (True, 0), (False, 1), (True, 1)):
        w = tf.Weight(
            "w",
            value.clone(),
            range=[0, 10],
            sparse=sparse,
            nu=(1e-3, 2e-3),
            learning_rule=MCC_learning.PostPre,
            average_update=average,
        )
        net, _ = _net([w])
        net.run(inputs={"in": x.clone()}, time=20)
        learned.append(w.value.to_dense().reshape(6, 4) if sparse else w.value)
    assert (learned[0] - value).abs().max() > 1e-2
    for other in learned[1:]:
        torch.testing.assert_close(other, learned[0])


@pytest.mark.parametrize("copies", ["identical", "rounded", "different"])
def test_load_sparse_weights_saved_with_one_copy_per_sample(copies):
    """Networks saved before 0.4.0 hold one copy per sample. Identical copies, and copies
    that normalization rounded differently (up to 1.6e-6 of the value after 2,000 runs),
    become the shared one; different copies are kept. Either way the network continues as
    the saved one would, learning included.

    Caught: refusing the shape; keeping the first copy only; comparing bit for bit;
    replacing the tensor that the learning rule holds.
    """
    batch, steps = 3, 20
    g = torch.Generator().manual_seed(4)
    one = 1.0 + 2.0 * torch.rand(6, 4, generator=g)
    saved = one.repeat(batch, 1, 1)
    if copies == "different":
        saved[1:] += 0.5 * torch.rand(batch - 1, 6, 4, generator=g)
    elif copies == "rounded":
        saved[1:] *= 1 + 2e-6 * torch.rand(batch - 1, 6, 4, generator=g)
        assert not torch.equal(saved[0], saved[1])
    source, _ = _sparse_net(saved, batch)  # an explicit value keeps its copies
    state = source.state_dict()
    assert state["in_to_out.feature.w"].shape == (batch, 6, 4)

    loaded, w = _sparse_net(torch.rand(6, 4), batch)
    loaded.load_state_dict(state)
    assert w.value.shape[0] == (batch if copies == "different" else 1)
    assert w.learning_rule.feature_value is w.value
    x = _spikes(steps, batch=batch)
    for net in (source, loaded):
        net.run(inputs={"in": x.clone()}, time=steps)
    a, b = source.layers["out"], loaded.layers["out"]
    assert torch.equal(a.s, b.s)
    torch.testing.assert_close(a.v, b.v)
    after = source.connections[("in", "out")].pipeline[0].value.to_dense()
    assert not torch.equal(after, saved)
    torch.testing.assert_close(w.value.to_dense().expand_as(after), after)


def test_load_sparse_probability_saved_with_one_copy_per_sample():
    """Also for a ``Probability``, linked or not.

    Caught: refusing the shape.
    """
    one = 0.1 + 0.8 * torch.rand(6, 4)
    p = tf.Probability("p", torch.rand(6, 4), sparse=True, batch_size=3)
    child = tf.Probability("c", parent_feature=p, sparse=True, batch_size=3)
    net, _ = _net([p, child], batch=3)
    state = net.state_dict()
    for name in ("p", "c"):
        state[f"in_to_out.feature.{name}"] = one.repeat(3, 1, 1).to_sparse()
    net.load_state_dict(state)
    assert torch.equal(p.value.to_dense(), one[None])
    assert torch.equal(child.value.to_dense(), one[None])


def test_load_still_rejects_other_sparse_shapes():
    """Only the number of copies may differ, and a dense matrix loads only if every
    weight is stored.

    Caught: adopting any saved shape; loading any dense matrix.
    """
    start = torch.rand(6, 4)
    start[2, 1] = 0
    net, _ = _sparse_net(start, 2)
    state = net.state_dict()
    for wrong in (torch.rand(2, 6, 5).to_sparse(), torch.rand(6, 4)):
        state["in_to_out.feature.w"] = wrong
        with pytest.raises(RuntimeError, match="size mismatch for .*feature.w"):
            net.load_state_dict(state)


def test_degradation_flags_by_keyword_only():
    """``parent_feature`` stood before ``sparse``. A call that still passes it by position
    must fail, not read it as ``sparse``.

    Caught: ``sparse`` and ``batch_size`` accepted by position.
    """
    v = torch.rand(6, 4)
    with pytest.raises(TypeError):
        tf.Degradation("d", v, torch.float32, None, None, True)
    assert tf.Degradation("d", v, sparse=True).value.is_sparse
