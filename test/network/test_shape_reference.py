"""Tests of ``shape_reference.py``, the plain reference other tests compare against."""

import math
import random

import pytest
import torch
import torch.nn.functional as F
from shape_reference import (
    MaxPoolReference,
    RuleReference,
    Synapses,
    conv,
    dense,
    local,
)

CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
MAX_POOL = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}


def rand(*shape):
    return torch.randn(*shape, dtype=torch.float64)


def close(actual, expected):
    expected = torch.as_tensor(expected, dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)


def random_conv(dims, seed):
    """Random arguments for ``conv``, every one drawn separately per dimension."""
    rng = random.Random(seed)

    def draw(low, high):
        return tuple(rng.randint(low, high) for _ in range(dims))

    kernel, dilation = draw(1, 3), draw(1, 2)
    # At least as large as the dilated kernel, so there is always an output.
    size = tuple(
        d * (k - 1) + 1 + more
        for k, d, more in zip(kernel, dilation, draw(0, 3), strict=True)
    )
    return dict(
        in_channels=rng.randint(1, 3),
        size=size,
        n_filters=rng.randint(1, 3),
        kernel=kernel,
        stride=draw(1, 3),
        padding=draw(0, 2),
        dilation=dilation,
    )


def test_dense_matrix_is_the_weight():
    """
    The matrix of a dense shape is the weight itself, also with a batch of weights.

    Caught: weight index ``(j, i)`` in ``(n_target, n_source)`` in ``dense``.
    """
    w = rand(4, 3, 5)
    close(dense(3, 5).matrix(w[0]), w[0])
    close(dense(3, 5).matrix(w), w)


def test_coinciding_synapses_add_up():
    """
    Two synapses between the same two neurons add their weights, 2 + 3.

    Caught: ``index_add`` replaced by ``index_copy`` in ``matrix``.
    """
    zeros = torch.tensor([0, 0])
    synapses = Synapses(zeros, zeros, torch.tensor([0, 1]), 1, 1, (2,))
    close(synapses.matrix([2.0, 3.0]), [[5.0]])


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_conv_matches_torch(dims):
    """
    Output with a bias per filter equals ``torch.nn.functional.convNd``.

    Caught: ``k[d] * dilation[d]`` replaced by ``k[d]`` in ``conv``.
    """
    torch.manual_seed(dims)
    for seed in range(12):
        a = random_conv(dims, seed)
        synapses = conv(**a)
        s, w = rand(2, a["in_channels"], *a["size"]), rand(*synapses.param_shape)
        bias = rand(a["n_filters"])
        expected = CONV[dims](s, w, bias, a["stride"], a["padding"], a["dilation"])
        per_target = bias.repeat_interleave(expected[0, 0].numel())
        close(synapses.output(s, w, per_target), expected.flatten(1))


SHAPES = {
    "dense": lambda: dense(4, 3),
    "conv": lambda: conv(2, (5, 4), 3, (3, 2), (2, 1), (1, 0), (1, 2)),
    "local": lambda: local(2, (5, 4), 3, (3, 2), (2, 1)),
}


@pytest.mark.parametrize("shape", SHAPES)
def test_corr_is_the_gradient_of_the_output(shape):
    """
    ``corr`` equals autograd's gradient of ``(output * post).sum()``, per sample.

    Caught: ``self.source`` replaced by ``self.source.flip(0)`` in ``corr``.
    """
    torch.manual_seed(0)
    synapses = SHAPES[shape]()
    pre, post = rand(3, synapses.n_source), rand(3, synapses.n_target)

    w = rand(*synapses.param_shape).requires_grad_()
    (synapses.output(pre, w) * post).sum().backward()
    close(synapses.corr(pre, post).sum(0), w.grad)

    # One weight array per sample keeps the samples' gradients apart.
    w = rand(3, *synapses.param_shape).requires_grad_()
    (synapses.output(pre, w) * post).sum().backward()
    close(synapses.corr(pre, post), w.grad)


@pytest.mark.parametrize("dims", [1, 2, 3])
def test_local_with_one_kernel_is_conv(dims):
    """
    The same kernel at every location gives the convolution without padding.

    Caught: the kernel positions of ``local`` taken in reverse order.
    """
    torch.manual_seed(dims)
    for seed in range(6):
        a = random_conv(dims, seed)
        a.update(padding=(0,) * dims, dilation=(1,) * dims)
        as_conv = conv(**a)
        del a["padding"], a["dilation"]
        as_local = local(**a)

        kernel = rand(*as_conv.param_shape)  # [filter, channel, *kernel]
        n_locations = as_conv.n_target // a["n_filters"]
        w = kernel.flatten(2).transpose(0, 1)  # [channel, filter, K]
        w = w.repeat_interleave(n_locations, dim=1)  # [channel, filter * L, K]
        assert as_local.param_shape == tuple(w.shape)
        s = rand(2, a["in_channels"], *a["size"])
        close(as_local.output(s, w), as_conv.output(s, kernel))


def test_local_weights_belong_to_one_target():
    """
    Weights ``[:, t, :]`` reach target ``t`` only, so locations are not mixed up.

    Caught: weight index ``place * n_filters + f`` in ``local``.
    """
    synapses = local(2, (4, 3), 2, (2, 2), (1, 1))
    assert len(synapses.source) == 2 * 12 * 4  # channels * targets * kernel
    for t in range(synapses.n_target):
        w = torch.zeros(synapses.param_shape)
        w[:, t] = 1
        reached = synapses.matrix(w).sum(0)
        close(reached, 8 * torch.eye(synapses.n_target)[t])


# ---------------------------------------------------------------------------
# Max pooling
# ---------------------------------------------------------------------------


def random_pool(dims, seed):
    """Random arguments for ``MaxPoolReference``, drawn separately per dimension."""
    rng = random.Random(seed)

    def draw(low, high):
        return tuple(rng.randint(low, high) for _ in range(dims))

    kernel, dilation = draw(1, 4), draw(1, 3)
    padding = tuple(rng.randint(0, k // 2) for k in kernel)  # torch allows no more
    # Large enough that every window holds a neuron.
    size = tuple(
        d * (k - 1) + 1 - p + more
        for k, d, p, more in zip(kernel, dilation, padding, draw(0, 3), strict=True)
    )
    return dict(
        channels=rng.randint(1, 3),
        size=size,
        kernel=kernel,
        stride=draw(1, 3),
        padding=padding,
        dilation=dilation,
    )


def test_max_pool_by_hand():
    """
    Three neurons, windows (0, 1) and (1, 2), no decay.

    spikes    counts    winners   output
    1, 1, 0   1, 1, 0   0*, 1     1, 1
    1, 0, 0   2, 1, 0   0, 1      1, 0
    1, 0, 0   3, 1, 0   0, 1      1, 0
    0, 1, 0   3, 2, 0   0, 1      0, 1    neuron 1 spikes but loses the first window
    0, 1, 1   3, 3, 1   0*, 1     0, 1    the same on a tie (*)
    0, 0, 1   3, 3, 2   0*, 1     0, 0
    1, 0, 1   4, 3, 3   0, 1*     1, 0

    Caught: ``>`` replaced by ``>=`` where the winner is chosen.
    """
    pool = MaxPoolReference(1, (3,), (2,), (1,), (0,), (1,))
    assert pool.target_shape == (1, 2)
    for s, counts, winners, out, margin in [
        ([1, 1, 0], [1, 1, 0], [0, 1], [1, 1], 1),
        ([1, 0, 0], [2, 1, 0], [0, 1], [1, 0], 1),
        ([1, 0, 0], [3, 1, 0], [0, 1], [1, 0], 1),
        ([0, 1, 0], [3, 2, 0], [0, 1], [0, 1], 1),
        ([0, 1, 1], [3, 3, 1], [0, 1], [0, 1], 2),
        ([0, 0, 1], [3, 3, 2], [0, 1], [0, 0], 1),
        ([1, 0, 1], [4, 3, 3], [0, 1], [1, 0], 1),
    ]:
        close(pool.step(torch.tensor([[s]])), [[out]])
        close(pool.counts, [[counts]])
        assert pool.winners.tolist() == [[winners]]
        assert pool.margin == margin


def test_max_pool_decay():
    """
    Neuron 0 spikes twice, then neuron 1 once. A plain sum keeps neuron 0 (2 against 1),
    decay 1/2 lets neuron 1 win (0.75 against 1), until neuron 0 spikes again.

    Caught: the spikes added before the decay.
    """
    spikes = [[1, 0], [1, 0], [0, 1], [0, 0], [1, 0]]
    decayed = [[1, 0], [1.5, 0], [0.75, 1], [0.375, 0.5], [1.1875, 0.25]]
    for decay, winners, out in [
        (None, [0, 0, 0, 0, 0], [1, 1, 0, 0, 1]),
        (0.5, [0, 0, 1, 1, 0], [1, 1, 1, 0, 1]),
    ]:
        pool = MaxPoolReference(1, (2,), (2,), (1,), (0,), (1,), decay)
        for t, s in enumerate(spikes):
            close(pool.step(torch.tensor([[s]])), [[[out[t]]]])
            assert pool.winners.item() == winners[t]
            if decay is not None:
                close(pool.counts, [[decayed[t]]])
                assert pool.margin == abs(decayed[t][0] - decayed[t][1])


def test_max_pool_starts_again():
    """
    After a reset, and with another number of samples, neuron 0's old lead is gone.

    Caught: ``reset`` without effect; also counts kept when the samples change.
    """
    pool = MaxPoolReference(1, (2,), (2,), (1,), (0,), (1,))
    lead, other = torch.tensor([[[1, 0]]]), torch.tensor([[[0, 1]]])

    pool.step(lead)
    pool.step(lead)
    close(pool.step(other), [[[0]]])
    pool.reset()
    close(pool.counts, [[[0, 0]]])
    close(pool.step(other), [[[1]]])

    pool.step(lead)
    pool.step(lead)
    close(pool.step(other.expand(3, 1, 2)), [[[1]]] * 3)
    close(pool.counts, [[[0, 1]]] * 3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dims", [1, 2, 3])
def test_max_pool_matches_torch(dims, device):
    """
    The winners are the ``return_indices`` of ``torch.nn.functional.max_poolNd`` of the
    counts, ties included, and the output is what they do in this step.

    Caught: ``k[d] * dilation[d]`` replaced by ``k[d]`` in ``MaxPoolReference``.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(dims)
    ties = 0
    for seed in range(40):
        a = random_pool(dims, seed)
        pool = MaxPoolReference(**a)
        # Few different whole numbers, so ties are frequent and float32 is exact.
        shape = (2, a["channels"], *a["size"])
        before, s = torch.randint(-2, 3, shape), torch.randint(0, 2, shape)
        pool.step(before)
        out = pool.step(s)

        counts = (before + s).to(device, torch.float32)
        geometry = a["kernel"], a["stride"], a["padding"], a["dilation"]
        _, indices = MAX_POOL[dims](counts, *geometry, return_indices=True)
        indices = indices.cpu()
        assert torch.equal(pool.winners, indices), a
        close(out, s.flatten(2).gather(2, indices.flatten(2)).reshape(out.shape))

        for count in counts.flatten(2).flatten(0, 1).tolist():
            for window in pool.windows:
                values = [count[i] for i in window]
                ties += values.count(max(values)) > 1
    assert ties > 20


def test_max_pool_keeps_channels_and_samples_apart():
    """
    Every channel of every sample gives what it gives alone.

    Caught: ``counts[b][c]`` replaced by ``counts[0][c]``; also by ``counts[b][0]``.
    """
    torch.manual_seed(0)
    geometry = (5, 4), (3, 2), (2, 1), (1, 0), (1, 2), 0.1
    together = MaxPoolReference(2, *geometry)
    alone = {(b, c): MaxPoolReference(1, *geometry) for b in range(3) for c in range(2)}
    for _ in range(20):
        s = torch.randint(0, 2, (3, 2, 5, 4))
        out = together.step(s)
        for (b, c), pool in alone.items():
            close(out[b, c], pool.step(s[b, c][None, None])[0, 0])
        assert together.margin == min(pool.margin for pool in alone.values())


def test_max_pool_padding_never_wins():
    """
    Places in the padding lose against negative counts too. The windows of the first
    case hold one neuron each; those of the second hold (0, 1), (0, 1, 2) and (1, 2).

    Caught: a padding place taking part with count 0 and activity 0.
    """
    pool = MaxPoolReference(1, (2,), (2,), (2,), (1,), (1,))
    close(pool.step(torch.tensor([[[-3.0, -2.0]]])), [[[-3, -2]]])
    pool = MaxPoolReference(1, (3,), (3,), (1,), (1,), (1,))
    close(pool.step(torch.tensor([[[-3.0, -4.0, -2.0]]])), [[[-3, -2, -2]]])


# ---------------------------------------------------------------------------
# Rules on one synapse. Each list holds one value per sample of the batch.
# ---------------------------------------------------------------------------


def one_synapse(rule, nu, w0=0.5, **kwargs):
    """The rule on one synapse; the returned function takes a list per argument."""
    reference = RuleReference(dense(1, 1), [[w0]], rule, nu, **kwargs)

    def step(s_pre, s_post, x_pre=None, x_post=None, reward=0.0):
        silent = [0.0] * len(s_pre)
        values = s_pre, s_post, x_pre or silent, x_post or silent
        columns = [torch.tensor(v).unsqueeze(1) for v in values]
        return reference.step(*columns, reward=reward).item()

    return step


def test_post_pre():
    """
    Sample 1: -0.1 * 0.25 + 0.2 * 0.5 = 0.075. Sample 2: -0.1 * 2 = -0.2.

    Caught: ``-nu0`` replaced by ``nu0``.
    """
    spikes = dict(s_pre=[1, 1], s_post=[1, 0], x_pre=[0.5, 3.0], x_post=[0.25, 2.0])
    step = one_synapse("PostPre", (0.1, 0.2))
    assert step(**spikes) == pytest.approx(0.5 - 0.125)
    assert step(**spikes) == pytest.approx(0.5 - 0.250)
    step = one_synapse("PostPre", (0.1, 0.2), reduction="mean")
    assert step(**spikes) == pytest.approx(0.5 - 0.0625)


def test_hebbian():
    """
    Sample 1: 0.1 * 0.25 + 0.2 * 0.5 = 0.125. Sample 2: 0.1 * 2 = 0.2.

    Caught: ``nu0`` and ``nu1`` swapped.
    """
    spikes = dict(s_pre=[1, 1], s_post=[1, 0], x_pre=[0.5, 3.0], x_post=[0.25, 2.0])
    assert one_synapse("Hebbian", (0.1, 0.2))(**spikes) == pytest.approx(0.825)


def test_hebbian_with_signs_learns_the_size():
    """
    Both signs grow by 0.125, a zero weight takes its sign from ``positive``, and the
    sign is back before the decay and the limits.

    Caught: ``w = w + change`` used with ``positive`` too.
    """
    synapses = dense(1, 4)
    reference = RuleReference(
        synapses,
        [[0.5, -0.5, 0.0, -1.5]],
        "Hebbian",
        (0.1, 0.2),
        wmin=-1.0,
        decay=0.2,
        positive=[[True, False, False, False]],
    )
    ones = torch.ones(1, 4)
    w = reference.step(ones[:, :1], ones, 0.5 * ones[:, :1], 0.25 * ones)
    close(w, [[0.625 * 0.8, -0.625 * 0.8, -0.125 * 0.8, -1.0]])


def test_diehl_and_cook():
    """
    With x_tar = 0.4 the samples give 1 - 0.4 = 0.6, 0.2 - 0.4 = -0.2 and, without a
    target spike, 0; their sum 0.4 times nu1 = 0.2 is 0.08.

    Caught: ``.clamp(min=0)`` applied for mu = 1 too.
    """
    spikes = dict(
        s_pre=[1, 1, 1], s_post=[1, 1, 0], x_pre=[1.0, 0.2, 5.0], x_post=[9.0, 9.0, 9.0]
    )
    rule = dict(rule="DiehlAndCook", nu=(7.0, 0.2), wmax=1.0)
    # Room 1 - 0.5 = 0.5, or 0.25 with mu = 2.
    assert one_synapse(**rule, x_tar=0.4)(**spikes) == pytest.approx(0.54)
    assert one_synapse(**rule, x_tar=0.4, mu=2)(**spikes) == pytest.approx(0.52)

    # Above wmax the room is -0.5: 1.5 + 0.2 * 10 * -0.5 = 0.5. With mu = 2 it is 0, and
    # the limit alone acts.
    spikes = dict(s_pre=[0], s_post=[1], x_pre=[10.0], x_post=[0.0])
    assert one_synapse(**rule, w0=1.5)(**spikes) == pytest.approx(0.5)
    assert one_synapse(**rule, w0=1.5, mu=2)(**spikes) == pytest.approx(1.0)


def test_mstdp():
    """
    Default options over five steps, e = exp(-1/20).

    pre, post   P+            P-         zeta
    1, 0        1             0          0
    0, 1        e             -1         e
    1, 0        e^2 + 1       -e         -e
    1, 1        e^3 + e + 1   -e^2 - 1   e^3 + e - e^2
    0, 0                                 0

    Caught: zeta computed before P+ and P- are updated.
    """
    e = math.exp(-1 / 20)
    zeta = [0, e, -e, e**3 + e - e**2, 0]
    for zero_lag, used in [(True, zeta), (False, [0] + zeta[:-1])]:
        options = {"zero_lag": True} if zero_lag else {}
        step = one_synapse("MSTDP", (0.1, 7.0), **options)
        w = 0.5
        for t, (pre, post) in enumerate([(1, 0), (0, 1), (1, 0), (1, 1), (0, 0)]):
            reward = t + 1.0
            w += 0.1 * reward * used[t]
            assert step([pre], [post], reward=reward) == pytest.approx(w)


def test_mstdp_reward_per_sample():
    """
    Coinciding spikes give zeta = 2 - 0.5 = 1.5; only the first two samples have them:
    0.1 * (1 * 1.5 + 3 * 1.5 + 100 * 0) = 0.6, and a third of it as a mean.

    Caught: ``reward`` replaced by ``reward.mean()`` in the MSTDP line.
    """
    for reduction, change in [("sum", 0.6), ("mean", 0.2)]:
        step = one_synapse(
            "MSTDP",
            (0.1, 7.0),
            a_plus=2.0,
            a_minus=-0.5,
            zero_lag=True,
            reduction=reduction,
        )
        reward = torch.tensor([1.0, 3.0, 100.0])
        assert step([1, 1, 1], [1, 1, 0], reward=reward) == pytest.approx(0.5 + change)


def test_mstdpet():
    """
    dt = 2 ln 2 makes the factors per step 1/2 (tc_plus = 2), 1/4 (tc_minus = 1) and
    1/2 (tc_e_trace = 2); a_plus = 2, a_minus = -3.

    pre, post   P+     P-        zeta      z of this step's zeta
    1, 1        2      -3        -1        -1/2
    0, 1        1      -3.75     1         -1/4 + 1/2 = 1/4
    1, 0        2.5    -0.9375   -0.9375   1/8 - 0.46875 = -0.34375

    Caught: ``self.dt`` left out of the weight line of MSTDPET.
    """
    dt = 2 * math.log(2)
    z = [-0.5, 0.25, -0.34375]
    for zero_lag, used in [(True, z), (False, [0] + z[:-1])]:
        step = one_synapse(
            "MSTDPET",
            (0.1, 7.0),
            dt=dt,
            tc_plus=2.0,
            tc_minus=1.0,
            tc_e_trace=2.0,
            a_plus=2.0,
            a_minus=-3.0,
            zero_lag=zero_lag,
        )
        w = 0.5
        for t, (pre, post) in enumerate([(1, 1), (0, 1), (1, 0)]):
            reward = [1.0, 2.0, -1.0][t]
            w += 0.1 * dt * reward * used[t]
            assert step([pre], [post], reward=reward) == pytest.approx(w)


def test_decay_sign_limits_and_stored():
    """
    Without spikes only the last steps act, in the order decay, sign, limits.

    Caught: the limits moved before the decay.
    """
    reference = RuleReference(
        dense(1, 5),
        [[2.0, 9.0, -1.0, 1.0, 9.0]],
        "PostPre",
        (0.1, 0.2),
        wmin=0.25,
        wmax=1.75,
        decay=0.25,
        positive=[[True, True, True, False, True]],
        stored=[[True, True, True, True, False]],
    )
    silent = torch.zeros(1, 1), torch.zeros(1, 5)
    # Decay only; upper limit; sign then lower limit (twice); not stored.
    close(reference.step(*silent, *silent), [[1.5, 1.75, 0.25, 0.25, 9.0]])
