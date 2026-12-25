"""What a step of the multicompartment rule ``DiehlAndCook`` costs, and the memory it keeps.

The rule changes only the weights of target neurons that spike (Diehl & Cook (2015),
*Front. Comput. Neurosci.* 9:99, Sect. 2.3). Its numbers are tested elsewhere: against the
equations on every shape in ``test_shape_dense.py``, ``test_shape_conv.py`` and
``test_shape_local.py``, and against the plain formula, bit for bit, in
``test_perf_equivalence.py``. Each docstring names deliberate errors that its test was seen
to catch.
"""

import copy
import io

import pytest
import torch
from shape_reference import conv, dense, local
from torch.utils._python_dispatch import TorchDispatchMode

from bindsnet.learning import MCC_learning as M
from bindsnet.network import topology as T
from bindsnet.network import topology_features as tf
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.shapes import Conv, Dense, Local

N_IN, N_OUT = 30, 40
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(autouse=True)
def every_size_is_large(monkeypatch):
    """So that the small matrices of these tests take the step of the large ones."""
    monkeypatch.setattr(M.MCC_LearningRule, "_large_from", 0)


@pytest.fixture(autouse=True)
def two_threads():
    """With one, few spikes take another way: ``test_few_spikes_with_one_thread``."""
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def _dense(batch=1, limit=1.0, nu=0.05, dtype=torch.float32, **options):
    source, target = Input(n=N_IN, traces=True), LIFNodes(n=N_OUT)
    for layer in (source, target):
        layer.set_batch_size(batch)
    g = torch.Generator().manual_seed(0)
    weight = tf.Weight(
        "w",
        (torch.rand(N_IN, N_OUT, generator=g) * 0.5).to(dtype),
        range=[0.0 * limit, limit],
        nu=nu,
        value_dtype=dtype,
        learning_rule=M.DiehlAndCook,
        **options,
    )
    return T.MulticompartmentConnection(source, target, "cpu", [weight])


def _learn(c, spikes, seed=0):
    """One step in which the first ``spikes`` target neurons spike."""
    g = torch.Generator().manual_seed(seed)
    batch, device = c.source.batch_size, c.w.device
    c.source.x = torch.rand(batch, N_IN, generator=g).to(device)
    c.target.s = (torch.arange(N_OUT, device=device) < spikes).repeat(batch, 1)
    c.update(learning=True)


class _Results(TorchDispatchMode):
    """The size of every result that is not in the memory of an argument."""

    def __init__(self):
        super().__init__()
        self.made = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        given = {
            x.untyped_storage()._cdata
            for x in (*args, *kwargs.values())
            if isinstance(x, torch.Tensor)
        }
        if isinstance(out, torch.Tensor) and out.untyped_storage()._cdata not in given:
            self.made.append(out.numel())
        return out


def _moved(a, b):
    assert (a - b).abs().max() > 1e-3


def test_a_step_without_spikes_makes_no_matrix():
    """In a network with few output spikes that is most of the steps. One sample only: the
    question costs time, and in a batch some neuron nearly always spikes.

    Caught: the correlation made all the same.
    """
    c = _dense()
    start = c.w.clone()
    with _Results() as results:
        _learn(c, 0)
    assert max(results.made) <= max(N_IN, N_OUT)
    assert torch.equal(c.w, start)
    _learn(c, 1)
    _moved(c.w, start)


@pytest.mark.parametrize("form", ["numbers", "one per weight"])
@pytest.mark.parametrize("mu", [1.0, 0.5])
@pytest.mark.parametrize("batch, spikes", [(1, 1), (1, N_OUT), (3, 1)])
def test_a_step_with_spikes_makes_no_new_matrix(batch, spikes, mu, form):
    """The system may take a large matrix back when it is freed, and fills a new one with
    fresh pages: that took three quarters of a step with 784 by 400 weights.

    Caught: either of the two matrices made anew; the weights of silent neurons changed.
    """
    limit, nu = 1.0, 0.05
    if form == "one per weight":
        limit, nu = torch.ones(N_IN, N_OUT), [0.0, torch.full((N_IN, N_OUT), 0.05)]
    c = _dense(batch, limit, nu, mu=mu)
    _learn(c, spikes)  # makes the memory, and looks at the limits and the rates once
    start = c.w.clone()
    with _Results() as results:
        _learn(c, spikes, seed=1)
    assert max(results.made) < N_IN * N_OUT
    assert torch.equal(c.w[:, spikes:], start[:, spikes:])
    _moved(c.w[:, :spikes], start[:, :spikes])
    assert len(c.update_rule._kept) == 2


@pytest.mark.parametrize("form", ["numbers", "one per weight"])
@pytest.mark.parametrize("spikes", [1, N_OUT // 10])
def test_few_spikes_with_one_thread(spikes, form):
    """Only the weights of the neurons that spiked are read, up to a tenth of them.

    Caught: a matrix of the size of all weights; the other weights changed.
    """
    torch.set_num_threads(1)
    limit, nu = 1.0, 0.05
    if form == "one per weight":
        limit, nu = torch.ones(N_IN, N_OUT), [0.0, torch.full((N_IN, N_OUT), 0.05)]
    c = _dense(limit=limit, nu=nu)
    _learn(c, spikes)  # looks at the limits and the rates once
    start = c.w.clone()
    with _Results() as results:
        _learn(c, spikes, seed=1)
    assert max(results.made) <= max(N_OUT, N_IN * spikes)
    assert torch.equal(c.w[:, spikes:], start[:, spikes:])
    _moved(c.w[:, :spikes], start[:, :spikes])
    assert c.update_rule._kept is None
    _learn(c, spikes + N_OUT // 10)  # too many
    assert len(c.update_rule._kept) == 2


@pytest.mark.parametrize("rule", [M.DiehlAndCook, M.WeightDependentPostPre])
@pytest.mark.parametrize("n, kept", [(181, False), (182, True)])
def test_memory_is_kept_from_128_kib(n, kept, rule, monkeypatch):
    """Below it nothing was won, and a step of 100 by 50 weights took up to 11% longer.

    Caught: another size; the size counted in weights, not in bytes.
    """
    monkeypatch.undo()
    source, target = Input(n=181, traces=True), LIFNodes(n=n, traces=True)
    options = {"range": [0.0, 1.0], "nu": 0.05, "learning_rule": rule}
    w = tf.Weight("w", torch.rand(181, n), **options)
    c = T.MulticompartmentConnection(source, target, "cpu", [w])
    assert (4 * 181 * n >= 2**17) == kept
    source.s, source.x = torch.ones(1, 181, dtype=torch.bool), torch.rand(1, 181)
    target.s, target.x = torch.ones(1, n, dtype=torch.bool), torch.rand(1, n)
    c.update(learning=True)
    assert isinstance(c.update_rule, rule) and bool(c.update_rule._kept) == kept


# Source layer, target layer, topology, reference, form of the weight
OTHERS = {
    "sparse": ((N_IN,), (N_OUT,), Dense, lambda: dense(N_IN, N_OUT), None),
    "batch dimension": (
        *((N_IN,), (N_OUT,), Dense, lambda: dense(N_IN, N_OUT)),
        (1, N_IN, N_OUT),
    ),
    "conv": (
        *((2, 6, 6), (3, 4, 4), lambda: Conv(kernel_size=3)),
        lambda: conv(2, (6, 6), 3, (3, 3), (1, 1), (0, 0), (1, 1)),
        None,
    ),
    "local": (
        *((2, 6, 6), (3, 4, 4), lambda: Local(kernel_size=3, stride=1, n_filters=3)),
        lambda: local(2, (6, 6), 3, (3, 3), (1, 1)),
        None,
    ),
}


def _other(name, **options):
    """The connection, its reference and its weights, one of them above its limit."""
    source, target, topology, reference, form = OTHERS[name]
    source, target = Input(shape=source, traces=True), LIFNodes(shape=target)
    for layer in (source, target):
        layer.set_batch_size(1)
    synapses, g = reference(), torch.Generator().manual_seed(0)
    w = torch.rand(form or synapses.param_shape, generator=g) * 0.5
    if name == "sparse":
        w[torch.rand(w.shape, generator=g) < 0.5] = 0.0
    f = tf.Weight(
        "w",
        w.clone(),
        range=[0.0, 1.0],
        nu=0.05,
        sparse=name == "sparse",
        learning_rule=M.DiehlAndCook,
        **options,
    )
    c = T.MulticompartmentConnection(source, target, "cpu", [f], topology=topology())
    f.entries.view(-1)[0] = 1.2
    return c, synapses, c.w.to_dense().clone()


@pytest.mark.parametrize("mu", [1.0, 0.5])
@pytest.mark.parametrize("spikes", [0, 1, 3, None])
@pytest.mark.parametrize("name", OTHERS)
@pytest.mark.parametrize("threads", [1, 2])
def test_other_weights_with_few_and_many_spikes(threads, name, spikes, mu):
    """Only a dense connection keeps memory.

    Caught: memory kept for a sparse weight or a convolution; one spike taken for none; the
    room below the limit not cut at 0; the weights of one neuron looked for in the wrong
    dimension.
    """
    torch.set_num_threads(threads)
    c, synapses, w = _other(name, mu=mu)
    source, target = c.source, c.target
    g = torch.Generator().manual_seed(1)
    source.x = torch.rand(1, *source.shape, generator=g)
    s = torch.zeros(1, target.n, dtype=torch.bool)
    s[0, torch.randperm(target.n, generator=g)[:spikes]] = True
    target.s = s.view(1, *target.shape)
    change = 0.05 * synapses.corr(source.x, s).view(w.shape)
    change = change * (1.0 - w.double()).clamp(min=0.0) ** mu
    want = (w + change).clamp(0.0, 1.0) * (w != 0)
    if spikes == 0 and name == "batch dimension":  # nothing is computed for the weights
        c.topology.corr_sum = None
    c.update(learning=True)
    torch.testing.assert_close(
        c.w.to_dense().double(), want.double(), rtol=1e-6, atol=1e-6
    )
    if spikes != 0:
        _moved(want, w)
    kept = c.update_rule._kept
    if name == "batch dimension" and spikes != 0:
        assert len(kept) == 2
    else:
        assert kept is None


@pytest.mark.parametrize("name", ["dense", "conv"])
def test_own_reduction_gets_every_weight(name):
    """It may do more than add up, so it is called in every step and for all weights.

    Caught: no call in a step without spikes; its result left aside.
    """
    seen = []

    def reduction(x, dim):
        seen.append(tuple(x.shape))
        return x.sum(dim)

    made = [
        _dense(**options) if name == "dense" else _other(name, **options)[0]
        for options in ({"reduction": reduction}, {})
    ]
    n, param = made[0].target.n, made[0].topology.param_shape
    x, start = torch.rand(made[0].source.x.shape), made[0].w.clone()
    for spikes in (0, 1):
        for c in made:
            c.source.x = x
            c.target.s = (torch.arange(n) < spikes).view(1, *c.target.shape)
            c.update(learning=True)
        assert torch.equal(made[0].w, made[1].w)
    assert seen == [(1, *param)] * 2
    _moved(made[0].w, start)


@pytest.mark.parametrize("how", ["deepcopy", "file"])
def test_a_copy_has_its_own_memory(how):
    """Caught: the matrices left in the state of the rule."""
    c = _dense()
    _learn(c, N_OUT)
    if how == "deepcopy":
        other = copy.deepcopy(c)
    else:
        file = io.BytesIO()
        torch.save(c, file)
        file.seek(0)
        other = torch.load(file, weights_only=False)
    assert other.update_rule._kept is None
    for step in range(1, 4):
        _learn(c, N_OUT, step)
        _learn(other, N_OUT, step)
        assert torch.equal(c.w, other.w)
    mine = {id(m) for m in c.update_rule._kept.values()}
    assert mine.isdisjoint(id(m) for m in other.update_rule._kept.values())


@pytest.mark.parametrize("name", ["dense", "conv"])
@pytest.mark.parametrize("spikes", [0, 1, N_OUT])
def test_traces_that_ask_for_a_gradient(spikes, name):
    """torch refuses to write a result into given memory if it has to remember it.

    Caught: the memory used all the same (an error); a step without spikes left out, after
    which nothing leads from the weights to the trace.
    """
    made = [_dense() if name == "dense" else _other(name)[0] for _ in range(2)]
    n = made[0].target.n
    for c in made:
        c.source.x = torch.rand(
            c.source.x.shape, generator=torch.Generator().manual_seed(1)
        )
        c.target.s = (torch.arange(n) < spikes).view(1, *c.target.shape)
    made[0].source.x.requires_grad_()
    for c in made:
        c.update(learning=True)
    assert made[0].pipeline[0].value.requires_grad
    assert torch.equal(made[0].w, made[1].w)
    # A step whose own trace asks for nothing, with weights that lead to the first one.
    for c in made:
        c.source.x = torch.rand(
            c.source.x.shape, generator=torch.Generator().manual_seed(2)
        )
        c.update(learning=True)
    assert torch.equal(made[0].w, made[1].w)


def test_memory_is_used_while_autograd_is_off():
    """Caught: a tensor that asks for a gradient refused where nothing records it."""
    c = _dense()
    c.pipeline[0].value.requires_grad_()
    with torch.no_grad():
        _learn(c, 1)
    assert len(c.update_rule._kept) == 2


@needs_gpu
def test_no_memory_is_kept_on_a_gpu(monkeypatch):
    """Caught: memory on the CPU for weights on a GPU (an error); memory that stays after
    the move; the GPU asked who spiked, for which it has to finish its work.
    """
    c = _dense()
    _learn(c, N_OUT)
    c.to("cuda")
    start = c.w.clone()
    monkeypatch.setattr(torch, "count_nonzero", None)  # an error if it is called
    _learn(c, N_OUT, 1)
    assert c.update_rule._kept is None
    _moved(c.w, start)
