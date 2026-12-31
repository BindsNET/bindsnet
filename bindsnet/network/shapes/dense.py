from typing import Optional, Sequence, Union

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


class _DenseArrivals(Dense):
    # language=rst
    """
    ``Dense`` behind a ``Delay`` with one value per synapse, which puts it in the place of
    the connection's own shape, ``plain``.

    A synapse with a delay is a plain one from a larger source layer, that holds every
    neuron once per delay: entry ``d * source.n + i`` of ``pre`` and ``s`` is neuron ``i``
    as it was ``d`` steps ago, ``[batch, steps * source.n]``, and synapse ``(i, j)`` reads
    the entry of its own delay. Learning rules see only this form, so they need not know of
    the delays. All steps up to the longest have their entry, whether a synapse uses them
    or not, so what a rule keeps for an entry stays right when a delay changes.
    """

    fills_out = False
    length = 1  # number of steps that ``pre`` holds
    _delays = None  # of each synapse, in steps
    # Whether they learn now: then what is made of them serves one step only, and the
    # choice of a way counts the time to make it.
    changing = False
    # Not pickled or copied: made again from the delays. A move of the connection moves
    # those that are tensors.
    _made = ("_entry", "_used", "_rows", "_place", "_matrix", "_by_target", "_in_order")
    _earlier = None  # this shape with the delays it had before, see with_delays
    # Elements of the largest tensor that is made for some of the synapses at a time: it
    # stays in the cache of a processor.
    _piece = 2**17

    def __init__(self, plain: Dense) -> None:
        super().__init__(plain.sparse_compute)
        self.bind(plain.source, plain.target)
        self.plain, self.connected = plain, True
        self._forget()

    def _forget(self) -> None:
        self.__dict__.update(dict.fromkeys(self._made))

    def __getstate__(self) -> dict:
        left_out = (*self._made, "_earlier")
        return {k: v for k, v in self.__dict__.items() if k not in left_out}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._forget()  # a file of another version may name others

    def set_delays(self, steps: torch.Tensor, length: int) -> None:
        # language=rst
        """
        :param steps: Delay of each synapse in time steps, ``param_shape``.
        :param length: Number of steps that ``pre`` holds, more than the longest delay.
        """
        before, now, self.length = self.length, self._delays, length
        kind = torch.int16 if length < 2**15 else torch.int32  # fast to compare
        steps = steps.to(kind)
        same = now is not None and now.device == steps.device
        if same and length == before and torch.equal(now, steps):
            return
        if self._earlier is not None:
            # What was made of the old ones is still good there.
            made = {k: getattr(self, k) for k in self._made if k != "_matrix"}
            self._earlier.__dict__.update(made, _delays=now, length=before)
        self._forget()
        self._delays = steps

    def with_delays(self, steps: Optional[torch.Tensor]) -> "_DenseArrivals":
        # language=rst
        """
        This shape as it was when its synapses had the delays ``steps``, for a rule that
        goes back to an earlier step. None stands for the present ones.
        """
        if steps is None or steps is self._delays:
            return self
        if self._earlier is None:
            self._earlier = _DenseArrivals(self.plain)
        self._earlier.changing = self.changing
        there = self._earlier
        if there._delays is not steps or there.length != self.length:
            there.set_delays(steps, self.length)
        return there

    def _entries(self) -> torch.Tensor:
        # The entry of ``pre`` that each synapse reads, ``param_shape``.
        if self._entry is None:
            steps, n = self._delays.long(), self.source.n
            source = torch.arange(n, device=steps.device).view(-1, 1)
            self._entry = steps * n + source
        return self._entry

    def _delays_in_use(self) -> torch.Tensor:
        # Those that some synapse has.
        if self._used is None:
            steps = self._delays.long().flatten()
            self._used = torch.bincount(steps).nonzero().flatten()
        return self._used

    @torch.inference_mode(False)  # a gradient may need them after that mode
    def _for_product(self) -> tuple:
        # The entries of ``pre`` whose delay some synapse has, and the place of each synapse
        # in the matrix ``[those entries, target.n]``.
        if self._rows is None:
            entry = self._entries()
            n, m = self.param_shape
            used = self._delays_in_use()
            device = used.device
            every = used.view(-1, 1) * n + torch.arange(n, device=device)
            order = torch.searchsorted(used, self._delays.long())
            row = order * n + entry % n
            self._place = (row * m + torch.arange(m, device=device)).view(-1)
            self._rows = every.view(-1)
        return self._rows, self._place

    def _cheapest(self, cost: dict) -> str:
        return min(cost, key=cost.get)

    def _in_use(self) -> int:
        # The number of delays that some synapse has, at most.
        return self.length if self.changing else len(self._delays_in_use())

    # Below, the cost of each way in us: on one thread of a CPU, and on a GPU, where counting
    # the spikes would cost a sync. Measured from 1 to 1000 targets of up to 1000 neurons, 1
    # to 64 samples, 5 to 201 delays and 1% to 20% spikes, on a Xeon of 2023 and an A100. A
    # CPU of 2018 took two to three times as long, and seven times for the product.

    def _cost_of_arrivals(self, pre, others) -> float:
        # To search ``pre``, to look up each spike in it, and to add what arrives: a spike
        # arrives once at each of its synapses while ``pre`` holds it.
        search, look = (0.0015, 0.028) if pre.dtype == torch.bool else (0.0025, 0.054)
        cost = search * pre.numel()
        if self.changing:  # and to sort the synapses
            cost += 0.04 * self.source.n * self.target.n
        if cost >= min(others):
            return cost  # the count alone may cost more than the cheapest of the others
        spikes = int(torch.count_nonzero(pre))
        arrive = 0.009 * self.target.n / self.length
        return cost + (spikes and 70 + spikes * (look + arrive))

    def _cost_of_output(self, s, a) -> dict:
        batch, size = len(s), self.source.n * self.target.n
        if not s.is_cpu:
            product = 110 + 0.8 * batch + 5.7e-6 * self._in_use() * size
            return {"entries": 65 + 1.5e-5 * batch * size, "product": product}
        cost = {"entries": 25 + 0.0056 * batch * size}
        if a.dim() == 2 and a.dtype in (torch.float32, torch.float64):
            cost["targets"] = 44 + (0.0035 + 5e-5 * batch) * size + 0.0022 * s.numel()
        cost["arrivals"] = self._cost_of_arrivals(s, cost.values())
        return cost

    def _cost_of_change(self, pre, post) -> dict:
        batch, size = len(pre), self.source.n * self.target.n
        if not pre.is_cpu:
            product = 55 + 0.8 * batch + 3.3e-6 * self._in_use() * size
            return {"entries": 49 + 8.6e-6 * batch * size, "product": product}
        spikes = int(torch.count_nonzero(post))
        cost = {
            "entries": 19 + 0.0015 * batch * size,
            "product": 19 + (4e-4 + 2e-5 * batch) * self._in_use() * size,
            "target": spikes and 62 + 0.0058 * spikes * self.source.n,
        }
        cost["arrivals"] = self._cost_of_arrivals(pre, cost.values())
        return cost

    def _for_entries(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 0 or x.size(-1) != self.source.n:
            return x
        return x.repeat(*[1] * (x.dim() - 1), self.length)

    def _read(self, pre: torch.Tensor) -> torch.Tensor:
        # What each synapse gets, ``[batch, *param_shape]``.
        found = pre.index_select(1, self._entries().view(-1))
        return found.view(len(pre), *self.param_shape)

    @staticmethod
    def _zeros(size, like: torch.Tensor) -> torch.Tensor:
        # To add to one by one: numbers of 16 bits would stop growing at a small sum.
        small = like.dtype in (torch.float16, torch.bfloat16)
        return like.new_zeros(size, dtype=torch.float32 if small else like.dtype)

    def _pieces(self, count: int, size: int):
        step = max(1, self._piece // size)
        return (slice(k, k + step) for k in range(0, count, step))

    @torch.inference_mode(False)
    def _sorted(self) -> tuple:
        # The synapses of each source neuron in the order of their delays, as places in the
        # weights; and for each entry of ``pre`` the first of its synapses in that order,
        # and their number.
        if self._in_order is None:
            n, m = self.param_shape
            row = torch.arange(n, device=self._delays.device).view(-1, 1) * m
            order = torch.argsort(self._delays, dim=1, stable=True) + row
            number = torch.bincount(self._entries().view(-1), minlength=self.length * n)
            number = number.view(self.length, n)
            first = number.cumsum(0) - number + row.t()
            self._in_order = tuple(self._short(x) for x in (order, first, number))
        return self._in_order

    def _short(self, x: torch.Tensor) -> torch.Tensor:
        # Flat, in the smallest numbers that can hold every place in the weights and in
        # ``pre``: half the memory, and up to 1.5 times faster to look up.
        largest = self.source.n * max(self.target.n, self.length)
        return x.reshape(-1).to(torch.int32 if largest < 2**31 else torch.int64)

    def _arrivals(self, pre: torch.Tensor):
        # For every synapse that gets something now, some at a time: its place in the
        # weights, the place of its sample and target in ``[batch, target.n]``, and what it
        # gets, None if that is 1 for all.
        synapses, first, number = self._sorted()
        n, m = self.param_shape
        sample, entry = pre.nonzero().unbind(1)
        if len(entry) == 0:
            return
        size = None if pre.dtype == torch.bool else pre[sample, entry]
        if size is not None and bool((size == 1).all()):
            size = None
        kind = synapses.dtype if len(pre) * m < 2**31 else torch.int64
        first, number = first.index_select(0, entry), number.index_select(0, entry)
        row = ((sample - entry % n) * m).to(kind)  # from the weights to the samples
        for q in self._pieces(len(entry), 1 + int(number.max())):
            many = number[q]
            end = many.cumsum(0, dtype=many.dtype)
            count = int(end[-1])
            spike = torch.repeat_interleave(many, output_size=count)
            k = (first[q] - end + many).index_select(0, spike)
            k += torch.arange(count, dtype=k.dtype, device=k.device)
            synapse = synapses.index_select(0, k)
            target = row[q].index_select(0, spike).add_(synapse)
            got = None if size is None else size[q].index_select(0, spike)
            yield synapse, target, got

    def apply(self, s, a, bias=None) -> torch.Tensor:
        s = s.flatten(1)
        if a.dim() == 3 and len(a) == 1:
            a = a[0]
        if a.dim() == 3 and len(a) != len(s):
            raise ValueError(
                f"weights for {len(a)} samples, and a batch of {len(s)} samples"
            )
        way = self._cheapest(self._cost_of_output(s, a))
        if way == "targets":
            out = self._to_each_target(s.to(a.dtype), a)
        elif way == "product" and a.dim() == 2:
            entries, _ = self._for_product()
            out = s.index_select(1, entries).to(a.dtype) @ self._as_matrix(a)
        elif way == "arrivals":
            n, m = self.param_shape
            out = self._zeros(len(s) * m, a)
            if a.requires_grad:  # a gradient of 0 where nothing arrives, not none
                out = out + a.flatten()[:0].sum()
            for synapse, target, size in self._arrivals(s):
                if a.dim() == 3:  # weights for each sample
                    sample = target.long().div(m, rounding_mode="floor")
                    synapse = synapse + sample * (n * m)
                got = a.reshape(-1).index_select(0, synapse)
                got = got if size is None else got * size.to(a.dtype)
                out = out.index_add_(0, target, got.to(out.dtype))
            out = out.to(a.dtype).view(-1, m)
        else:
            out = (self._read(s) * a).sum(1)
        return self.in_target_form(out if bias is None else out + bias)

    @torch.inference_mode(False)
    def _of_targets(self) -> torch.Tensor:
        # The entry of ``pre`` that each synapse reads, ``[target.n, source.n]``.
        if self._by_target is None:
            entry = self._short(self._entries().t())
            self._by_target = entry.view(self.target.n, self.source.n)
        return self._by_target

    def _to_each_target(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        # One sum over its synapses for each target. All samples of an entry lie together, so
        # a synapse reads them in one piece.
        entries = s.t().contiguous()
        weights = a.t().contiguous()
        out = torch.nn.functional.embedding_bag(
            self._of_targets(), entries, mode="sum", per_sample_weights=weights
        )
        return out.t().contiguous()

    def _as_matrix(self, a: torch.Tensor) -> torch.Tensor:
        # The weights in the rows of their delays, ``[entries in use, target.n]``.
        entries, place = self._for_product()
        size = len(entries) * self.target.n
        if a.requires_grad and torch.is_grad_enabled():
            matrix = a.new_zeros(size).index_copy(0, place, a.flatten())
            return matrix.view(len(entries), -1)
        matrix = self._matrix
        if matrix is None or matrix.dtype != a.dtype or matrix.device != a.device:
            with torch.inference_mode(False):  # it may outlive that mode
                self._matrix = torch.zeros(size, dtype=a.dtype, device=a.device)
        self._matrix[place] = a.detach().flatten()
        return self._matrix.view(len(entries), -1)

    def corr(self, pre, post, stored=None) -> torch.Tensor:
        self._check_samples(pre, post)
        if stored is None:
            return self._read(pre) * post.unsqueeze(1)
        read = pre.index_select(1, self._entries()[stored])
        return read.mul_(post.index_select(1, stored[1]))

    def corr_sum(self, pre, post, reduction, stored=None, out=None) -> torch.Tensor:
        if stored is not None or reduction not in DEFAULT_REDUCTIONS:
            return Topology.corr_sum(self, pre, post, reduction, stored)
        self._check_samples(pre, post)
        n, m = self.param_shape
        way = self._cheapest(self._cost_of_change(pre, post))
        if way == "product":
            entries, place = self._for_product()
            every = pre.index_select(1, entries).t() @ post
            return every.view(-1).index_select(0, place).view(n, m)
        if way == "entries":
            return self.corr(pre, post).sum(0)
        if way == "arrivals":
            total = self._zeros((n, m), pre)
            for synapse, target, size in self._arrivals(pre):
                got = post.reshape(-1).index_select(0, target)
                got = got if size is None else got * size
                total.view(-1).index_add_(0, synapse, got.to(total.dtype))
            return total.to(pre.dtype)
        total = pre.new_zeros(n, m)
        # The spikes of the targets, each with what its synapses hold; the other targets
        # stay 0.
        sample, target = post.nonzero().unbind(1)
        if len(target) == 0:
            return total
        size = post[sample, target].view(-1, 1)
        start = sample.view(-1, 1) * pre.size(1)
        fired, row = target.unique(return_inverse=True)
        change = pre.new_zeros(len(fired), n)
        for q in self._pieces(len(target), n):
            entry = self._of_targets().index_select(0, target[q]) + start[q]
            change.index_add_(0, row[q], pre.take(entry) * size[q])
        return total.index_copy_(1, fired, change.t())

    # What ``Dense`` does in one matrix product goes through the two above.
    add_to_trace_ = Topology.add_to_trace_
    eligibility = Topology.eligibility

    def _by_product(self, pre, stored) -> bool:
        return False

    def _fused(self, w, reduction, stored) -> bool:
        return False

    def _summed(self, past, reward, stored=None) -> tuple:
        p_plus, s_post, s_pre, p_minus = past
        if one_per_sample(reward, 2):
            r = reward.view(-1, 1).to(p_plus)
            p_plus, s_pre, reward = p_plus * r, s_pre * r, 1.0
        e = self.corr_sum(p_plus, s_post, torch.sum)
        return e.add_(self.corr_sum(s_pre, p_minus, torch.sum)), reward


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
