from typing import Optional, Sequence, Tuple, Union

import torch

from bindsnet.network.shapes.base import (
    DEFAULT_REDUCTIONS,
    Topology,
    from_old_arguments,
    mean_per_sample,
    one_per_sample,
    spread,
)

# Between layers with more pairs of neurons than this (1 GiB of float32), a sparse
# feature is never written out as a full matrix. With fewer, a connection keeps the full
# matrix of its weights while it runs, because that is several times faster.
LARGEST_DENSE = 2**28


def _too_large(pairs: int) -> bool:
    return pairs > LARGEST_DENSE


class Dense(Topology):
    # language=rst
    """
    One weight for every pair of a source and a target neuron, ``[source.n, target.n]``.
    The default shape of a ``MulticompartmentConnection``.
    """

    fills_out = True

    def __init__(self, sparse_compute: bool = False) -> None:
        # language=rst
        """
        :param sparse_compute: Set to :code:`True` to read only the rows of the effective
            weight for source neurons that spiked. A win when few sources are active;
            on CUDA it is applied only for large connections
            (``source.n * target.n >= 4e6``), where the required device sync pays
            for itself. Ignored otherwise.
        """
        self.sparse_compute = sparse_compute

    def bind(self, source, target) -> None:
        super().bind(source, target)
        self.param_shape = (source.n, target.n)
        self.bias_shape = (target.n,)
        self._large = _too_large(source.n * target.n)

    @property
    def target_form(self) -> Tuple[int, int]:
        return 1, self.target.n

    def layout(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1).float()

    def apply(
        self, s: torch.Tensor, a: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        s = s.flatten(1)
        if a.dim() == 3 and len(a) == 1 and len(s) > 1:
            a = a[0]  # one set of weights for every sample
        if a.dim() == 3:  # one weight copy per sample
            if a.size(0) != s.size(0):
                # WAITING FOR PYTORCH: from 2.13.0 (still in 2.16.0 and the 2.17 nightly of
                # 2026-12-23), torch.bmm on a GPU does not check this for one source
                # neuron, and gives the extra samples foreign memory as weights. This
                # check can go once every torch version that BindsNET supports has it.
                raise ValueError(
                    f"weights for {len(a)} samples, and a batch of {len(s)} samples"
                )
            if a.is_sparse:
                out = self._apply_sparse(s, a)
            else:
                out = torch.bmm(s.unsqueeze(1).to(a.dtype), a).squeeze(1)
        elif a.is_sparse:
            out = self._apply_sparse(s, a)
        # The gather pays for its ``nonzero()`` only where that sync is expensive
        # relative to the matmul: on CUDA it needs a large weight matrix to win;
        # on CPU there is no device sync, so it helps even at small sizes.
        elif self.sparse_compute and (not a.is_cuda or a.numel() >= 4_000_000):
            # Read only the rows of A for source neurons that spiked this step
            # (numerically identical; faster only when few are active).
            active = s.any(dim=0).nonzero(as_tuple=False).squeeze(1)
            if active.numel() == 0:
                out = torch.zeros(s.size(0), a.size(1), device=a.device, dtype=a.dtype)
            else:
                out = s[:, active].to(a.dtype) @ a.index_select(0, active)
        else:
            out = s.to(a.dtype) @ a
        return self.in_target_form(out if bias is None else out + bias)

    @staticmethod
    def _apply_sparse(s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # In half precision torch has no sparse product on a GPU.
        half = a.is_cuda and a.dtype in (torch.float16, torch.bfloat16)
        kind = torch.float32 if half else a.dtype
        s, w = s.to(kind), a.to(kind)
        if a.dim() == 2:
            return (s @ w).to(a.dtype)
        # One matrix per sample. torch.bmm takes them only on the left, so transposed,
        # and took 17 to 35 times as long on a CPU.
        n, targets = a.size(0), a.size(2)
        sample, i, j = w._indices()
        out = s.new_zeros(n * targets)
        out.index_add_(0, sample * targets + j, s[sample, i] * w._values())
        return out.view(n, targets).to(a.dtype)

    def offset(self, b: torch.Tensor) -> torch.Tensor:
        # One row, ``[1, target.n]``, counts once per target, not once per synapse.
        b = b if b.dim() >= 2 else spread(b, self.param_shape)
        total = b.sum(-2)
        return self.in_target_form(total.to_dense() if total.is_sparse else total)

    def abs_sum(self, w: torch.Tensor) -> torch.Tensor:
        return w.abs().sum(-2, keepdim=True)

    def source_positive(self, w: torch.Tensor) -> torch.Tensor:
        return w.sum(-1, keepdim=True) >= 0

    @staticmethod
    def _check_samples(pre: torch.Tensor, post: torch.Tensor) -> None:
        if pre.size(0) != post.size(0):
            # torch.bmm on a GPU does not check this (see ``apply``), and for ``stored``
            # one sample would count for all.
            raise ValueError(
                f"{pre.size(0)} samples on one side, {post.size(0)} on the other"
            )

    def corr(self, pre: torch.Tensor, post: torch.Tensor, stored=None) -> torch.Tensor:
        self._check_samples(pre, post)
        if stored is not None:
            # ``pre[:, i]`` gives the same, 3 to 6 times slower on a CPU.
            return pre.index_select(1, stored[0]).mul_(post.index_select(1, stored[1]))
        return torch.bmm(pre.unsqueeze(2), post.unsqueeze(1))

    def add_to_trace_(self, trace, decay: float, pre, post, stored=None) -> None:
        if stored is not None:
            super().add_to_trace_(trace, decay, pre, post, stored)
            return
        self._check_samples(pre, post)
        pre, post = pre.unsqueeze(2), post.unsqueeze(1)
        if len(trace) == 1 and not trace.is_cuda:
            # One sample gives the bits of ``learning.Rmax`` on every CPU: the product is
            # rounded before the sum, which a matrix product need not do.
            trace.mul_(decay).add_(pre * post)
        else:
            trace.baddbmm_(pre, post, beta=decay)

    def corr_sum(self, pre, post, reduction, stored=None, out=None) -> torch.Tensor:
        if reduction not in DEFAULT_REDUCTIONS:
            return super().corr_sum(pre, post, reduction, stored)
        if stored is None:
            return torch.mm(pre.t(), post, out=out)
        if not self._by_product(pre, stored):
            return super().corr_sum(pre, post, reduction, stored)
        return (pre.t() @ post)[stored]

    def _by_product(self, pre, stored) -> bool:
        # Whether to make one full matrix for the batch and read the stored entries from
        # it, instead of reading them from every sample. On a CPU it is slower for less
        # than about 5% stored, up to 15 times at 1% (2000 by 2000, batch 4).
        pairs = self.source.n * self.target.n
        few = 20 * len(stored[0]) < pairs and not pre.is_cuda
        return len(pre) > 1 and not few and not self._large

    @staticmethod
    def _fused(w, reduction, stored) -> bool:
        # One ``addmm_`` can hold the products, the sum over the batch and the update.
        return (
            stored is None
            and w.dtype == torch.float32
            and w.dim() == 2
            and reduction in DEFAULT_REDUCTIONS
        )

    def add_corr_(self, w, pre, post, rate, sign, reduction, stored=None) -> None:
        # The rate goes on one side first, so with one sample both forms, and the old
        # ``Connection`` rules, round alike.
        if self._fused(w, reduction, stored):
            w.addmm_(pre.t(), post * rate, alpha=sign)
        else:
            w.add_(self.corr_sum(pre, post * rate, reduction, stored), alpha=sign)

    # In the next two methods the second product is added in the same call only above
    # batch 1: for spikes that are not 0 or 1 (an ``Input`` layer passes any number on)
    # that rounds once less, and one sample must give the bits of the older formula.

    def eligibility(
        self, p_plus, s_post, s_pre, p_minus, per_sample, stored=None, out=None
    ) -> torch.Tensor:
        size = (len(p_plus), *self.param_shape)
        past = (p_plus, s_post, s_pre, p_minus)
        if stored is not None:
            many = 2 * len(stored[0]) > self.source.n * self.target.n
            if len(p_plus) == 1 or not many or p_plus.is_cuda or self._large:
                return super().eligibility(*past, per_sample, stored)
            # One read from the full matrices is faster on a CPU than four from the sides.
            e = self.eligibility(*past, per_sample).flatten(1)
            return e.index_select(1, stored[0] * self.target.n + stored[1])
        if torch.is_grad_enabled() and any(x.requires_grad for x in past):
            # torch.bmm(out=...) refuses it.
            return super().eligibility(*past, per_sample)
        if out is None or out.shape != size:
            out = p_plus.new_empty(size)
        # A large tensor made at every step costs more than the products, so there is
        # none above batch 1.
        torch.bmm(p_plus.unsqueeze(2), s_post.unsqueeze(1), out=out)
        s_pre, p_minus = s_pre.unsqueeze(2), p_minus.unsqueeze(1)
        if len(out) > 1:
            return out.baddbmm_(s_pre, p_minus)
        return out.add_(torch.bmm(s_pre, p_minus))

    @staticmethod
    def _summed(past, reward, stored=None) -> tuple:
        # The eligibility summed over the batch by two matrix products, and the reward
        # that is left to multiply it with.
        p_plus, s_post, s_pre, p_minus = past
        if one_per_sample(reward, 2 if stored is None else 1):
            # Weigh each sample's rows with its reward.
            r = reward.view(-1, 1).to(p_plus)
            p_plus, s_pre, reward = p_plus * r, s_pre * r, 1.0
        e = p_plus.t() @ s_post
        if len(p_plus) > 1:
            e.addmm_(s_pre.t(), p_minus)
        else:
            e.add_(s_pre.t() @ p_minus)
        return (e if stored is None else e[stored]), reward

    @staticmethod
    def _times(e: torch.Tensor, factor) -> torch.Tensor:
        # In place, unless the factor is a double tensor: then the product is one too.
        if isinstance(factor, torch.Tensor) and factor.dim():
            if torch.promote_types(e.dtype, factor.dtype) != e.dtype:
                return e * factor
        return e.mul_(factor)

    def _batch_first(self, past, reward, reduction, stored) -> bool:
        # Whether the batch can be summed before the reward multiplies it.
        if reduction not in DEFAULT_REDUCTIONS:
            return False
        if stored is not None and not self._by_product(past[0], stored):
            return False
        n_dims = 2 if stored is None else 1
        one_for_all = not isinstance(reward, torch.Tensor) or reward.dim() <= n_dims
        return one_for_all or one_per_sample(reward, n_dims)

    def rewarded_sum(self, past, reward, reduction, stored=None) -> torch.Tensor:
        if isinstance(reward, torch.Tensor) and reward.dim() == 3 and len(reward) == 1:
            reward = reward[0]  # the same for every sample
        if not self._batch_first(past, reward, reduction, stored):
            return super().rewarded_sum(past, reward, reduction, stored)
        return self._times(*self._summed(past, reward, stored))

    def add_rewarded_(self, w, past, rate, reward, reduction, stored=None) -> None:
        if (
            isinstance(reward, torch.Tensor)
            and stored is None
            and self._batch_first(past, reward, reduction, None)
        ):
            # The reward stays on its device (no sync).
            e, reward = self._summed(past, reward)
            w.add_(self._times(e, rate.to(w.device) * reward))
            return
        if isinstance(reward, torch.Tensor) or not self._fused(w, reduction, stored):
            super().add_rewarded_(w, past, rate, reward, reduction, stored)
            return
        p_plus, s_post, s_pre, p_minus = past
        alpha = float(rate) * reward
        if alpha == 0.0:
            return
        large = abs(alpha) > 1.0
        if p_plus.size(0) == 1 and not large:
            w.addmm_(p_plus.t(), s_post, alpha=alpha)
            w.addmm_(s_pre.t(), p_minus, alpha=alpha)
            return
        # Both products in one call, so the weights are rounded once per step. Two
        # calls round twice: over a batch of 64 the error grew to 1.5 times that of
        # ``learning.MSTDP``. With one sample it stays within 1.15 times, and two
        # calls are faster. (Measured on CUDA and on MKL's normal paths. With
        # MKL_CBWR=COMPATIBLE one call can round as badly as two. For fewer than about 16
        # target neurons MKL rounds once per sample: 3.5 times the error of
        # ``learning.MSTDP`` for a batch of 64, 1.6e-6 after 1,000 steps. Adding up the
        # change first would avoid it, and takes up to twice the time.)
        pre, post = torch.cat((p_plus, s_pre)), torch.cat((s_post, p_minus))
        if large:
            # Parts far larger than the weights, which may cancel: added up first, or the
            # weights would lose their digits on the way.
            w.add_(pre.t() @ post, alpha=alpha)
        else:
            w.addmm_(pre.t(), post, alpha=alpha)


class Mean(Topology):
    # language=rst
    """
    Each target neuron gets the mean of its sample's source spikes, times its own weight:
    ``out[b, j] = mean(s[b]) * w[j]``. No synapse has its own weight, so no learning rule
    works on this shape.
    """

    learns = False

    def __init__(self, shared: bool = False) -> None:
        # language=rst
        """
        :param shared: One weight for all targets, instead of one per target.
        """
        self.shared = shared

    def bind(self, source, target) -> None:
        super().bind(source, target)
        self.param_shape = () if self.shared else tuple(target.shape)
        self.bias_shape = tuple(target.shape)

    def _per_target(self, x: torch.Tensor) -> torch.Tensor:
        # ``[1 or batch, 1 or target.n]``
        return x.reshape(len(x) if x.dim() > len(self.param_shape) else 1, -1)

    def apply(
        self, s: torch.Tensor, a: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        out = mean_per_sample(s) * self._per_target(a)
        if self.shared:
            out = out.expand(-1, self.target.n)
        return self.in_target_form(out if bias is None else out + bias.flatten())

    def offset(self, b: torch.Tensor) -> torch.Tensor:
        return self.in_target_form(self._per_target(b).expand(-1, self.target.n))

    def abs_sum(self, w: torch.Tensor) -> torch.Tensor:
        # A shared weight counts once per target neuron.
        return w.abs().sum() * (self.target.n / w.numel())

    def corr(self, pre, post, stored=None) -> torch.Tensor:
        raise NotImplementedError("a mean-field weight has no source neuron")

    def source_positive(self, w: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("a mean-field weight has no source neuron")


def MCC_Connection(
    source,
    target,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with one weight per pair of neurons, from the
    arguments of ``Connection``.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`.
    """
    return from_old_arguments(
        source, target, Dense(), nu, reduction, weight_decay, w_dtype, **kwargs
    )


def MCC_SparseConnection(
    source,
    target,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` that stores only the weights that are not 0,
    from the arguments of ``SparseConnection``. Learning changes the stored weights and
    adds none.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`.
    """
    return from_old_arguments(
        source,
        target,
        Dense(),
        nu,
        reduction,
        weight_decay,
        w_dtype,
        sparse=True,
        **kwargs,
    )


def MCC_MeanFieldConnection(
    source,
    target,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` in which each target gets the mean of the
    source spikes times its own weight, from the arguments of ``MeanFieldConnection``.
    ``w`` holds one number, or one per target neuron. No learning rule works on it.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param nu: Not used: no learning rule works on this shape.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`.
    """
    w = kwargs.pop("w", None)
    if w is None:
        w = (torch.randn(1)[0] + 1) / 10
        low, high = (
            torch.as_tensor(kwargs.get(k, d), dtype=torch.float32)
            for k, d in (("wmin", -torch.inf), ("wmax", torch.inf))
        )
        if torch.isfinite(low).all() and torch.isfinite(high).all():
            w = low + w * (high - low)
    w = torch.as_tensor(w)
    if w.numel() == 1 and w.shape != target.shape:
        # One weight for all targets, unless the limits differ between them.
        limits = (torch.as_tensor(kwargs.get(k, 0.0)) for k in ("wmin", "wmax"))
        several = any(limit.numel() > 1 for limit in limits)
        w = w.expand(target.shape).clone() if several else w.reshape(())
    shape = Mean(shared=w.dim() == 0)
    reduction = kwargs.pop("reduction", None)
    return from_old_arguments(
        source, target, shape, nu, reduction, weight_decay, w_dtype, w=w, **kwargs
    )
