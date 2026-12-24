"""
Slow, plain reference for connection shapes and learning rules.

Tests compare BindsNET against this file, so it shares no code with ``bindsnet``. A
shape is a list of synapses built with index loops; everything else is a sum over that
list. All numbers are float64 on the CPU.
"""

import itertools
import math
from dataclasses import dataclass

import torch


def _f64(x):
    """``x`` (number or tensor) as a float64 tensor on the CPU."""
    return torch.as_tensor(x).to("cpu", torch.float64)


def _per_sample(x):
    """``[batch, *anything]`` as float64 ``[batch, n]``."""
    x = _f64(x)
    return x.reshape(x.shape[0], -1)


def _flat(index, shape):
    """Row-major flat position of ``index`` in an array of size ``shape``."""
    position = 0
    for i, n in zip(index, shape, strict=True):
        assert 0 <= i < n, f"index {index} is outside {shape}"
        position = position * n + i
    return position


def _positions(shape):
    """Every index of an array of size ``shape``, in row-major order."""
    return itertools.product(*(range(n) for n in shape))


# ---------------------------------------------------------------------------
# Part 1: synapses
# ---------------------------------------------------------------------------


@dataclass(eq=False)
class Synapses:
    """
    Synapse ``i`` goes from neuron ``source[i]`` to neuron ``target[i]`` and uses the
    weight at flat position ``weight[i]`` of an array of size ``param_shape``.
    """

    source: torch.Tensor
    target: torch.Tensor
    weight: torch.Tensor
    n_source: int
    n_target: int
    param_shape: tuple

    def matrix(self, w):
        """
        ``[n_source, n_target]`` matrix of ``w``; coinciding synapses add up. A ``w`` of
        ``[batch, *param_shape]`` gives ``[batch, n_source, n_target]``.
        """
        w = _f64(w)
        if tuple(w.shape) == self.param_shape:
            return self.matrix(w.unsqueeze(0)).squeeze(0)
        assert tuple(w.shape[1:]) == self.param_shape, f"wrong weight shape {w.shape}"

        batch = w.shape[0]
        value = w.reshape(batch, -1)[:, self.weight]  # [batch, synapses]
        cell = self.source * self.n_target + self.target
        m = torch.zeros(batch, self.n_source * self.n_target, dtype=torch.float64)
        m = m.index_add(1, cell, value)  # m[b, cell[i]] += value[b, i]
        return m.reshape(batch, self.n_source, self.n_target)

    def output(self, s, w, bias=None):
        """``[batch, n_target]``: ``s @ matrix(w) + bias``, one bias per target."""
        s = _per_sample(s)
        out = torch.einsum("bi,bij->bj", s, self.matrix(w).expand(len(s), -1, -1))
        if bias is None:
            return out
        return out + _f64(bias).reshape(self.n_target)

    def corr(self, pre, post):
        """
        ``[batch, *param_shape]``: for each weight, the sum over the synapses that use
        it of ``pre[b, source] * post[b, target]``.
        """
        pre, post = _per_sample(pre), _per_sample(post)
        batch = pre.shape[0]
        assert pre.shape == (batch, self.n_source)
        assert post.shape == (batch, self.n_target)

        product = pre[:, self.source] * post[:, self.target]  # [batch, synapses]
        c = torch.zeros(batch, math.prod(self.param_shape), dtype=torch.float64)
        c = c.index_add(1, self.weight, product)  # c[b, weight[i]] += product[b, i]
        return c.reshape(batch, *self.param_shape)


def _synapses(triples, n_source, n_target, param_shape):
    """``Synapses`` from a list of ``(source, target, weight)``."""
    # The reshape keeps three columns when there is no synapse at all.
    table = torch.tensor(triples, dtype=torch.long).reshape(-1, 3)
    source, target, weight = table.unbind(1)
    return Synapses(source, target, weight, n_source, n_target, tuple(param_shape))


def dense(n_source, n_target):
    """Every source to every target, each with its own weight."""
    param_shape = (n_source, n_target)
    triples = []
    for i in range(n_source):
        for j in range(n_target):
            triples.append((i, j, _flat((i, j), param_shape)))
    return _synapses(triples, n_source, n_target, param_shape)


def conv(in_channels, size, n_filters, kernel, stride, padding, dilation):
    """
    Cross-correlation as in ``torch.nn.functional.convNd``, 1 to 3 dimensions. Synapses
    that would read the padding do not exist.
    """
    assert len(size) == len(kernel) == len(stride) == len(padding) == len(dilation)
    dims = range(len(size))
    out_size = []
    for d in dims:
        reach = dilation[d] * (kernel[d] - 1) + 1  # inputs the kernel spans
        out_size.append((size[d] + 2 * padding[d] - reach) // stride[d] + 1)

    source_shape = (in_channels, *size)
    target_shape = (n_filters, *out_size)
    param_shape = (n_filters, in_channels, *kernel)

    triples = []
    for f in range(n_filters):
        for location in _positions(out_size):
            for c in range(in_channels):
                for k in _positions(kernel):
                    # The input this kernel tap reads, counted without the padding.
                    at = [
                        location[d] * stride[d] + k[d] * dilation[d] - padding[d]
                        for d in dims
                    ]
                    if any(at[d] < 0 or at[d] >= size[d] for d in dims):
                        continue
                    source = _flat((c, *at), source_shape)
                    target = _flat((f, *location), target_shape)
                    weight = _flat((f, c, *k), param_shape)
                    triples.append((source, target, weight))
    return _synapses(
        triples, math.prod(source_shape), math.prod(target_shape), param_shape
    )


def local(in_channels, size, n_filters, kernel, stride):
    """Like ``conv`` without padding, but every location has its own weights."""
    assert len(size) == len(kernel) == len(stride)
    dims = range(len(size))
    out_size = [(size[d] - kernel[d]) // stride[d] + 1 for d in dims]

    n_locations = math.prod(out_size)  # L
    source_shape = (in_channels, *size)
    n_target = n_filters * n_locations
    param_shape = (in_channels, n_target, math.prod(kernel))

    triples = []
    for f in range(n_filters):
        for place, location in enumerate(_positions(out_size)):
            for c in range(in_channels):
                for k, tap in enumerate(_positions(kernel)):
                    at = [location[d] * stride[d] + tap[d] for d in dims]
                    source = _flat((c, *at), source_shape)
                    target = f * n_locations + place
                    weight = _flat((c, f * n_locations + place, k), param_shape)
                    triples.append((source, target, weight))
    return _synapses(triples, math.prod(source_shape), n_target, param_shape)


class MaxPoolReference:
    """
    Spiking max pooling, 1 to 3 dimensions: each target copies the activity of the
    source neuron in its window that has been most active so far. Channels never mix.

    :param channels: Channels of the source and of the target.
    :param size: Source size without the channels, one entry per dimension.
    :param kernel: Window size; it and the next three have one entry per dimension.
    :param stride: Step between windows.
    :param padding: Places added at both ends; they hold no neuron and never win.
    :param dilation: Distance between the places of a window.
    :param decay: Share of each count lost at every step, or None.
    """

    def __init__(self, channels, size, kernel, stride, padding, dilation, decay=None):
        assert len(size) == len(kernel) == len(stride) == len(padding) == len(dilation)
        dims = range(len(size))
        out_size = []
        for d in dims:
            reach = dilation[d] * (kernel[d] - 1) + 1  # inputs the kernel spans
            out_size.append((size[d] + 2 * padding[d] - reach) // stride[d] + 1)

        self.source_shape = (channels, *size)
        self.target_shape = (channels, *out_size)
        self.decay = decay

        # Per location the neurons it looks at, in the order of the kernel taps, as flat
        # positions within one channel.
        self.windows = []
        for location in _positions(out_size):
            window = []
            for k in _positions(kernel):
                at = [
                    location[d] * stride[d] + k[d] * dilation[d] - padding[d]
                    for d in dims
                ]
                if any(at[d] < 0 or at[d] >= size[d] for d in dims):
                    continue
                window.append(_flat(at, size))
            assert window, f"the window at {location} holds no neuron"
            self.windows.append(window)

        # Running count of every source neuron, [batch, channels, *size]; no sample yet.
        self.counts = torch.zeros(0, *self.source_shape, dtype=torch.float64)
        # Of the last step: who won, [batch, *target_shape], as a flat position within
        # the channel, and the smallest gap above 0 between a winner's count and another
        # count in its window (inf if there is none).
        self.winners = None
        self.margin = math.inf

    def reset(self):
        """Set all counts to 0."""
        self.counts = torch.zeros_like(self.counts)

    def step(self, s):
        """
        One time step, ``[batch, *target_shape]``.

        :param s: Source activity of this step, ``[batch, channels, *size]``.
        """
        s = _f64(s)
        assert tuple(s.shape[1:]) == self.source_shape, f"wrong input shape {s.shape}"
        if len(s) != len(self.counts):  # another number of samples starts again
            self.counts = torch.zeros_like(s)
        if self.decay is not None:
            self.counts = self.counts - self.decay * self.counts
        self.counts = self.counts + s

        # Nested lists [sample][channel][position]; Python floats are float64.
        counts, activity = self.counts.flatten(2).tolist(), s.flatten(2).tolist()
        out, winners, self.margin = [], [], math.inf
        for b in range(len(s)):
            for c in range(self.source_shape[0]):
                count = counts[b][c]
                for window in self.windows:
                    winner = window[0]
                    for i in window:
                        if count[i] > count[winner]:  # so on a tie the first one stays
                            winner = i
                    for i in window:
                        gap = count[winner] - count[i]
                        if gap > 0:
                            self.margin = min(self.margin, gap)
                    winners.append(winner)
                    out.append(activity[b][c][winner])

        shape = (len(s), *self.target_shape)
        self.winners = torch.tensor(winners, dtype=torch.long).reshape(shape)
        return torch.tensor(out, dtype=torch.float64).reshape(shape)


# ---------------------------------------------------------------------------
# Part 2: learning rules
# ---------------------------------------------------------------------------

_MSTDP = dict(tc_plus=20.0, tc_minus=20.0, a_plus=1.0, a_minus=-1.0, zero_lag=False)

# The options of each rule and their defaults.
RULES = {
    "PostPre": {},
    "WeightDependentPostPre": {},
    "Hebbian": {},
    "DiehlAndCook": dict(x_tar=0.0, mu=1.0),
    "MSTDP": _MSTDP,
    "MSTDPET": dict(_MSTDP, tc_e_trace=25.0),
    "Rmax": dict(tc_c=5.0, tc_e_trace=25.0),
}


class RuleReference:
    """
    One learning rule on one connection; ``step`` applies one time step.

    :param synapses: The connection's shape.
    :param w0: Start weights, ``param_shape``.
    :param rule: A name in ``RULES``.
    :param nu: Learning rates ``(nu0, nu1)``.
    :param wmin: Lower limit, a number or one value per weight.
    :param wmax: Upper limit, a number or one value per weight.
    :param decay: Share of the weight lost at every step.
    :param dt: Length of a step.
    :param reduction: ``"sum"`` or ``"mean"`` over the batch.
    :param positive: Bool per weight: True stays >= 0, False stays <= 0.
    :param stored: Bool per weight: False never changes.
    :param options: The rule's own options, see ``RULES``.
    """

    def __init__(
        self,
        synapses,
        w0,
        rule,
        nu,
        wmin=-math.inf,
        wmax=math.inf,
        decay=0.0,
        dt=1.0,
        reduction="sum",
        positive=None,
        stored=None,
        **options,
    ):
        unknown = set(options) - set(RULES[rule])
        assert not unknown, f"{rule} has no option {unknown}"
        assert reduction in ("sum", "mean")
        self.synapses = synapses
        self.w0 = _f64(w0).detach().clone()
        assert tuple(self.w0.shape) == synapses.param_shape
        self.w = self.w0
        self.rule = rule
        self.nu0, self.nu1 = nu
        self.wmin, self.wmax = _f64(wmin), _f64(wmax)
        self.decay = decay
        self.dt = dt
        self.reduction = reduction
        self.positive = self._mask(positive)
        self.stored = self._mask(stored)
        self.options = {**RULES[rule], **options}
        if rule == "DiehlAndCook" and self.options["mu"] != 0:
            assert self.wmax.isfinite().all(), "DiehlAndCook needs a finite wmax"
        if rule == "WeightDependentPostPre":
            for limit in (self.wmin, self.wmax):
                assert limit.isfinite().all(), f"{rule} needs finite limits"

        # MSTDP and MSTDPET; all start at zero.
        self.p_plus = 0.0  # P+, [batch, n_source]
        self.p_minus = 0.0  # P-, [batch, n_target]
        self.last_zeta = None  # zeta of the previous step, [batch, *param_shape]
        self.z = 0.0  # MSTDPET's trace, [batch, *param_shape]
        self.e = 0.0  # Rmax's trace, [batch, *param_shape]

    def step(self, s_pre, s_post, x_pre, x_post, reward=0.0, p_post=None):
        """
        Apply one step and return the new weights.

        :param s_pre: Source spikes of this step, ``[batch, *source shape]``.
        :param s_post: Target spikes of this step, ``[batch, *target shape]``.
        :param x_pre: Source traces at this step. For ``Rmax`` as they were when the
            spikes that this step's voltage holds were delivered.
        :param x_post: Target traces at this step.
        :param reward: A number, one value per sample, or one per sample and weight.
        :param p_post: Probability of each target neuron to spike at this step.
        """
        s_pre, s_post = _per_sample(s_pre), _per_sample(s_post)
        x_pre, x_post = _per_sample(x_pre), _per_sample(x_post)
        reward = self._reward(reward, batch=len(s_pre))
        C, reduce = self.synapses.corr, self._reduce
        nu0, nu1, option = self.nu0, self.nu1, self.options
        w = self.w

        if self.rule == "PostPre":
            w = w + reduce(-nu0 * C(s_pre, x_post) + nu1 * C(x_pre, s_post))

        elif self.rule == "WeightDependentPostPre":
            # Morrison et al. (2008), eqs. 13 and 14, with F+ = nu1 (wmax - w) and
            # F- = nu0 (w - wmin). Both read the weight from before the step.
            up = nu1 * (self.wmax - w) * reduce(C(x_pre, s_post))
            down = nu0 * (w - self.wmin) * reduce(C(s_pre, x_post))
            w = w + up - down

        elif self.rule == "Hebbian":
            change = reduce(nu0 * C(s_pre, x_post) + nu1 * C(x_pre, s_post))
            if self.positive is None:
                w = w + change
            else:  # learn the size |w|, then put the sign back
                size = w.abs() + change
                w = torch.where(self.positive, size, -size)

        elif self.rule == "DiehlAndCook":
            room = self.wmax - w
            if option["mu"] != 1:
                room = room.clamp(min=0) ** option["mu"]
            w = w + nu1 * reduce(C(x_pre - option["x_tar"], s_post)) * room

        elif self.rule == "MSTDP":
            zeta = self._zeta(s_pre, s_post)
            w = w + nu0 * reduce(reward * zeta)

        elif self.rule == "MSTDPET":
            zeta = self._zeta(s_pre, s_post)
            tc = option["tc_e_trace"]
            self.z = self.z * math.exp(-self.dt / tc) + zeta / tc
            w = w + nu0 * self.dt * reduce(reward * self.z)

        elif self.rule == "Rmax":
            # Vasilaki et al. (2009). One Euler step of eq. 8,
            #   de/dt = -e / tc_e + [Y - rho / (1 + tc_c rho)] sum_f eps(t - t_f),
            # with a spike as Y dt = 1, x_pre as the sum over eps, and the probability of
            # a spike in the step as rho dt. Then eq. 7, with the new e.
            rho = _per_sample(p_post) / self.dt
            if math.isinf(option["tc_c"]):
                expected = torch.zeros_like(rho)  # the limit, also where rho is 0
            else:
                expected = rho / (1 + option["tc_c"] * rho)
            leak = self.e / option["tc_e_trace"]
            self.e = self.e - self.dt * leak + C(x_pre, s_post - self.dt * expected)
            w = w + nu0 * reduce(reward * self.e)

        self.w = self._after(w)
        return self.w.clone()

    def _zeta(self, s_pre, s_post):
        """Point eligibility: of the previous step, or of this one if ``zero_lag``."""
        option, C = self.options, self.synapses.corr
        decay_plus = math.exp(-self.dt / option["tc_plus"])
        decay_minus = math.exp(-self.dt / option["tc_minus"])
        self.p_plus = self.p_plus * decay_plus + option["a_plus"] * s_pre
        self.p_minus = self.p_minus * decay_minus + option["a_minus"] * s_post
        zeta = C(self.p_plus, s_post) + C(s_pre, self.p_minus)

        last_zeta, self.last_zeta = self.last_zeta, zeta
        if option["zero_lag"]:
            return zeta
        return torch.zeros_like(zeta) if last_zeta is None else last_zeta

    def _after(self, w):
        """What follows every rule: decay, then sign, then limits, then ``stored``."""
        w = w * (1 - self.decay)
        if self.positive is not None:
            w = torch.where(self.positive, w.clamp(min=0), w.clamp(max=0))
        w = torch.minimum(torch.maximum(w, self.wmin), self.wmax)
        if self.stored is not None:
            w = torch.where(self.stored, w, self.w0)
        return w

    def _reduce(self, per_sample):
        """Sum or mean over the batch."""
        total = per_sample.sum(0)
        return total / len(per_sample) if self.reduction == "mean" else total

    def _reward(self, reward, batch):
        """A number as it is; one value per sample as ``[batch, 1, ..., 1]``."""
        reward = _f64(reward)
        if reward.dim() == 0 or reward.shape == (batch, *self.synapses.param_shape):
            return reward
        assert reward.numel() == batch, "reward needs one value per sample"
        return reward.reshape(batch, *(1 for _ in self.synapses.param_shape))

    def _mask(self, mask):
        """A bool per weight on the CPU, or None."""
        if mask is None:
            return None
        mask = torch.as_tensor(mask).cpu()
        assert mask.dtype == torch.bool
        assert tuple(mask.shape) == self.synapses.param_shape
        return mask
