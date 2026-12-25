"""
On a CPU, large matrices of samples times weights are written into the same memory at every
step (``Topology._memory``). Here: the bits are those of the plain formula, no step makes
such a matrix anew, and nothing that a caller holds is written over.
"""

import pickle
from copy import deepcopy

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from bindsnet.learning import MCC_learning
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes, SRM0Nodes
from bindsnet.network.shapes import base
from bindsnet.network.topology import (
    MCC_LocalConnection1D,
    MCC_LocalConnection2D,
    MulticompartmentConnection,
)
from bindsnet.network.topology_features import Weight

RULES = ["Rmax", "MSTDP", "MSTDPET"]
SHAPES = ["sparse", "sparse, few", "local1d", "local2d"]


def _net(shape, rule, batch, seed=0):
    torch.manual_seed(seed)
    sizes = {"local1d": ((3, 20), (4, 9)), "local2d": ((1, 9, 9), (6, 4, 4))}
    source, target = sizes.get(shape, ((120,), (100,)))
    nodes = SRM0Nodes if rule == "Rmax" else LIFNodes
    traces = dict(traces=True, traces_additive=rule == "Rmax")
    net = Network(dt=1.0, batch_size=batch)
    net.add_layer(Input(shape=list(source), **traces), "in")
    net.add_layer(nodes(shape=list(target), **traces), "out")
    layers = net.layers["in"], net.layers["out"]
    rule, nu = getattr(MCC_learning, rule), (1e-2, 1e-2)
    if shape.startswith("sparse"):
        kept = 0.03 if "few" in shape else 0.3
        w = torch.rand(120, 100) * (torch.rand(120, 100) < kept)
        w = Weight("w", w, sparse=True, learning_rule=rule, nu=nu, range=[0.0, 1.0])
        conn = MulticompartmentConnection(*layers, "cpu", [w])
    else:
        cls = MCC_LocalConnection1D if shape == "local1d" else MCC_LocalConnection2D
        size = (4, 2, 4) if shape == "local1d" else (3, 2, 6)
        conn = cls(*layers, *size, nu=nu, update_rule=rule, wmin=0.0, wmax=1.0)
    net.add_connection(conn, "in", "out")
    return net, conn


def _run(net, batch, reward, steps=12, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(steps, batch, *net.layers["in"].shape, generator=g) < 0.3
    torch.manual_seed(seed)
    net.run({"in": x}, time=steps, reward=reward)


def _reward(kind, batch):
    r = torch.linspace(-0.5, 1.0, batch)
    return {
        "number": 0.7,
        "sample": r.view(-1, 1, 1),
        "double": r.double().view(-1, 1, 1),
        "target": 0.7 * torch.ones(1),
    }[kind]


@pytest.fixture
def kept(monkeypatch):
    """Kept memory for a matrix of any size (True), or for none (False)."""

    def use(yes):
        monkeypatch.setattr(
            base.Topology, "_large_from", 0 if yes else float("inf"), raising=False
        )

    use(True)
    return use


@pytest.mark.parametrize("batch", [1, 7])
@pytest.mark.parametrize("reward", ["number", "sample", "double", "target"])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rule", RULES)
def test_a_network_learns_the_same_bits(rule, shape, reward, batch, kept):
    """The weights and what the rule keeps, against the same network without kept memory.

    Caught: both factors written into the same memory; the second product subtracted; a
    reward in double precision multiplied in single.
    """
    seen = []
    for yes in (False, True):
        kept(yes)
        net, conn = _net(shape, rule, batch)
        start = conn.pipeline[0].entries.clone()
        _run(net, batch, _reward(reward, batch))
        r = conn.pipeline[0].learning_rule
        tensors = {k: v.clone() for k, v in r.state_tensors().items()}
        seen.append(dict(tensors, w=conn.pipeline[0].entries.clone()))
        assert not torch.equal(start, seen[-1]["w"])
        assert yes or conn.topology._kept is None
    assert seen[0].keys() == seen[1].keys()
    for name, value in seen[0].items():
        assert torch.equal(value, seen[1][name]), name


@pytest.mark.parametrize("batch", [1, 7])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_products_are_the_plain_formula(shape, batch, kept):
    """``P+ s_post + s_pre P-`` and ``trace = d * trace + pre * post``, written out.

    Caught: the trace not decayed; the samples of one side in another order.
    """
    _, conn = _net(shape, "MSTDPET", batch)
    topology, stored = conn.topology, conn.pipeline[0].stored
    g = torch.Generator().manual_seed(2)
    n, m = conn.source.n, conn.target.n
    a, b, c, d = (torch.rand(batch, k, generator=g) - 0.4 for k in (n, m, n, m))

    def each(pre, post):
        if stored is not None:
            return pre[:, stored[0]] * post[:, stored[1]]
        channels, filters, places, kernel = topology._split
        reads = topology._windows(torch.arange(n)[None])[0].flatten()
        pre = pre[:, reads].view(batch, channels, 1, places, kernel)
        out = post.view(batch, 1, filters, places, 1) * pre
        return out.view(batch, *topology.param_shape)

    want = each(a, b) + each(c, d)
    sides = [
        x if stored is not None else x.view(-1, *conn.source.shape) for x in (a, c)
    ]
    past = sides[0], b, sides[1], d
    first = topology.eligibility(*past, True, stored)
    assert torch.equal(first, want)
    # A second result does not write over the first, unless it is given as room.
    other = topology.eligibility(*past[2:], *past[:2], True, stored)
    assert torch.equal(first, want) and torch.equal(other, each(c, d) + each(a, b))
    again = topology.eligibility(*past, True, stored, out=other)
    assert again is other and torch.equal(again, want)

    trace = torch.rand(want.shape, generator=g)
    want = trace * 0.9 + each(a, b)
    topology.add_to_trace_(trace, 0.9, sides[0], b, stored)
    if stored is not None:
        assert torch.equal(trace, want)
    else:  # it may round the product and the sum in one operation
        assert torch.allclose(trace, want, rtol=0, atol=2e-7)


@pytest.mark.parametrize("shape", ["sparse, few", "local2d"])
def test_a_rewarded_sum_belongs_to_the_caller(shape, kept):
    """Caught: a result for one sample, or for a reduction of the user, left in the kept
    memory.
    """
    for batch in (1, 5):
        _, conn = _net(shape, "MSTDP", batch)
        topology, stored = conn.topology, conn.pipeline[0].stored
        g = torch.Generator().manual_seed(3)
        source = (conn.source.n,) if stored is not None else conn.source.shape
        x = torch.rand(batch, *source, generator=g)
        y = torch.rand(batch, conn.target.n, generator=g)
        mean = lambda e, dim: e.mean(dim)
        for reduction in (torch.sum, torch.squeeze, mean, lambda e, dim: e[0]):
            first = topology.rewarded_sum((x, y, x, y), 0.5, reduction, stored)
            copy = first.clone()
            topology.rewarded_sum((x + 1, y, x, y), 0.5, reduction, stored)
            assert torch.equal(first, copy)


class _Largest(TorchDispatchMode):
    """The most bytes that one operation wrote into new memory."""

    def __init__(self):
        super().__init__()
        self.bytes, self.by = 0, None

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        def places(x):
            if isinstance(x, torch.Tensor):
                return {} if x.is_sparse else {x.untyped_storage()._cdata: x}
            if isinstance(x, (list, tuple)):
                return {k: v for y in x for k, v in places(y).items()}
            return {}

        out = func(*args, **(kwargs or {}))
        old = {**places(args), **places(list((kwargs or {}).values()))}
        for key, x in places(out).items():
            size = x.untyped_storage().nbytes()
            if key not in old and size > self.bytes:
                self.bytes, self.by = size, str(func)
        return out


@pytest.mark.parametrize("reward", ["number", "sample"])
@pytest.mark.parametrize("shape", ["sparse", "sparse, few", "local2d"])
@pytest.mark.parametrize("rule", RULES)
def test_no_step_makes_a_matrix_of_samples_times_weights(rule, shape, reward, kept):
    """After the first steps, nothing new is half as large as samples times weights.

    Caught: the code before the change.
    """
    batch = 16
    net, conn = _net(shape, rule, batch)
    weights = conn.pipeline[0].entries.numel() * 4
    _run(net, batch, _reward(reward, batch), steps=3)
    s = torch.rand(batch, *conn.source.shape) < 0.3
    conn.compute(s)
    with _Largest() as largest:
        conn.update(learning=True, reward=_reward(reward, batch))
    if rule == "MSTDP" and shape == "sparse":
        weights = conn.source.n * conn.target.n * 4  # one full matrix for the batch
    assert largest.bytes < batch * weights / 2, largest.by


def test_the_kept_memory_is_not_saved_and_not_shared(kept):
    """Copies and files of a network leave it out, and learn on.

    Caught: a shape without ``__getstate__``.
    """
    net, conn = _net("local2d", "MSTDP", 5)
    _run(net, 5, 0.5)
    assert conn.topology._kept is not None
    copies = deepcopy(net), pickle.loads(pickle.dumps(net))
    for other in copies:
        assert next(iter(other.connections.values())).topology._kept is None
    for other in (net, *copies):
        _run(other, 5, 0.5, seed=3)
    w = conn.pipeline[0].value
    for other in copies:
        assert torch.equal(next(iter(other.connections.values())).pipeline[0].value, w)


def test_autograd_gets_new_memory(kept):
    """A result that autograd saw is not written over.

    Caught: the question for autograd left out.
    """
    _, conn = _net("local2d", "MSTDPET", 5)
    x = torch.rand(5, *conn.source.shape, requires_grad=True)
    y = torch.rand(5, conn.target.n)
    room = conn.topology.eligibility(x.detach(), y, x.detach(), y, True)
    e = conn.topology.eligibility(x, y, x, y, True, out=room)
    assert e.data_ptr() != room.data_ptr()
    e.sum().backward()
    assert x.grad is not None


def test_sides_of_different_batches_are_refused(kept):
    """Caught: the number of samples not compared before the kept memory is used."""
    for shape in ("sparse", "local2d"):
        _, conn = _net(shape, "MSTDPET", 5)
        stored = conn.pipeline[0].stored
        x = torch.rand(5, *conn.source.shape)
        x = x if stored is None else x.flatten(1)
        y = torch.rand(4, conn.target.n)
        with pytest.raises(ValueError):
            conn.topology.eligibility(x, y, x, y, True, stored)
        trace = torch.ones(5, *conn.pipeline[0].entries.shape)
        with pytest.raises(ValueError):
            conn.topology.add_to_trace_(trace, 0.5, x, y, stored)
        assert (trace == 1).all()
