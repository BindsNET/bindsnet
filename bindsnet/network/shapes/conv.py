from math import prod
from numbers import Integral
from operator import index
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.grad as conv_grad

from bindsnet.network.shapes.base import (
    DEFAULT_REDUCTIONS,
    Topology,
    from_old_arguments,
    one_per_sample,
    reduce_batch,
)

# By the number of dimensions.
CONV = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}
CONV_WEIGHT = {
    1: conv_grad.conv1d_weight,
    2: conv_grad.conv2d_weight,
    3: conv_grad.conv3d_weight,
}


def _per_dimension(name: str, value, n: int, least: int) -> Tuple[int, ...]:
    given = value.tolist() if isinstance(value, (torch.Tensor, np.ndarray)) else value
    try:
        one = isinstance(given, Integral)
        values = tuple(index(v) for v in ((given,) * n if one else given))
    except TypeError:
        values = ()
    if len(values) != n or min(values) < least:
        raise ValueError(
            f"{name} takes one whole number of at least {least}, or {n} of them, one "
            f"per dimension of the layers; not {value!r}"
        )
    return values


def _check_samples(pre: torch.Tensor, post: torch.Tensor) -> None:
    # On a GPU, neither torch.bmm nor torch.nn.grad.convNd_weight always checks this, and
    # both then read past the end of the smaller tensor (torch 2.14.1).
    n, m = pre.size(0), post.size(0)
    if n != m:
        raise ValueError(f"{n} samples on one side, {m} on the other")


class Conv(Topology):
    # language=rst
    """
    Convolution in one, two or three dimensions: the neurons of an output channel share
    one kernel per input channel. The weights are ``[out_channels, in_channels,
    *kernel_size]``, as in ``torch.nn.functional.conv2d``, and the number of dimensions is
    that of the layers, ``(channels, *size)``.

    A feature has one value per kernel entry, for all positions at once: ``Probability``,
    for example, drops an entry everywhere. The change of a weight by learning is the sum
    over the positions of the kernel.

    A reward with one number per channel needs all its dimensions, ``[1, out_channels, 1,
    1, 1]`` in 2D: ``[n, 1, 1]`` and ``[n, 1, 1, 1]`` are one per sample.
    """

    # The reward rules sum the batch before they keep a trace.
    keeps_samples = False

    def __init__(
        self,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]] = 1,
        padding: Union[int, Sequence[int]] = 0,
        dilation: Union[int, Sequence[int]] = 1,
    ) -> None:
        # language=rst
        """
        Each argument is one number, or one per dimension. Once the shape is in a
        connection, the attributes of the same names hold one per dimension.

        :param kernel_size: Size of the convolutional kernel.
        :param stride: Stride of the convolution.
        :param padding: Zeros added on both sides of the input.
        :param dilation: Distance between the inputs that neighbouring kernel entries
            read.
        """
        self.kernel_size, self.stride = kernel_size, stride
        self.padding, self.dilation = padding, dilation

    _reads = (
        None  # what the numbers of _columns depend on, and their places in the input
    )

    def bind(self, source, target) -> None:
        super().bind(source, target)
        n = len(source.shape) - 1
        if n not in CONV or len(target.shape) != n + 1:
            raise ValueError(
                "a convolution needs layers of shape (channels, *size) with 1 to 3 "
                f"sizes, the same number on both sides; not {tuple(source.shape)} and "
                f"{tuple(target.shape)}"
            )
        self.kernel_size = _per_dimension("kernel_size", self.kernel_size, n, 1)
        self.stride = _per_dimension("stride", self.stride, n, 1)
        self.padding = _per_dimension("padding", self.padding, n, 0)
        self.dilation = _per_dimension("dilation", self.dilation, n, 1)
        self.in_channels, *size = source.shape
        self.out_channels, *given = target.shape
        self.conv_size = tuple(
            (i + 2 * p - d * (k - 1) - 1) // s + 1
            for i, k, s, p, d in zip(
                size, self.kernel_size, self.stride, self.padding, self.dilation
            )
        )
        if self.conv_size != tuple(given):
            raise ValueError(
                f"the target layer has shape {tuple(target.shape)}, this convolution "
                f"gives {(self.out_channels, *self.conv_size)}"
            )
        self.param_shape = (self.out_channels, self.in_channels, *self.kernel_size)
        self.bias_shape = (self.out_channels,)

    def apply(
        self, s: torch.Tensor, a: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        s = s if s.dim() == len(self.param_shape) else self._one_sample(s)
        # ``float()`` is faster than ``to()``: 1% of a small step.
        s = s.float() if a.dtype == torch.float32 else s.to(a.dtype)
        if bias is not None:  # into the call: added later, it changes the last bits
            bias = bias.to(a.dtype)
        if a.dim() > len(self.param_shape):
            if len(a) > 1:
                return self._apply_each(s, a, bias)
            a = a[0]  # one set of kernels for every sample
        conv = CONV[len(self.conv_size)]
        return conv(s, a, bias, self.stride, self.padding, self.dilation)

    def layout(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return x if x.dim() == len(self.param_shape) else self._one_sample(x)

    @staticmethod
    def _one_sample(x: torch.Tensor) -> torch.Tensor:
        # ``Network.run`` also takes ``[time, *source.shape]``, and then reads the channels
        # as the batch. For one channel that is one sample, which is right.
        if len(x) != 1:
            raise ValueError(
                f"activity of shape {tuple(x.shape)} has no batch dimension: give the "
                "input as [time, batch, channels, *size]"
            )
        return x.unsqueeze(0)

    def _apply_each(self, s, a, bias) -> torch.Tensor:
        # One set of kernels per sample: the samples become groups of channels of one.
        n = len(s)
        if len(a) != n:
            raise ValueError(f"weights for {len(a)} samples, the batch has {n}")
        bias = None if bias is None else bias.repeat(n)
        conv, geometry = CONV[len(self.conv_size)], self._geometry()
        out = conv(s.flatten(0, 1)[None], a.flatten(0, 1), bias, *geometry, n)
        return out.view(n, *self.target.shape)

    def _geometry(self) -> tuple:
        return self.stride, self.padding, self.dilation

    def abs_sum(self, w: torch.Tensor) -> torch.Tensor:
        # One group per kernel: the weights from one input to one output channel.
        n = len(self.kernel_size)
        return w.abs().flatten(-n).sum(-1)[(..., *[None] * n)]

    def source_positive(self, w: torch.Tensor) -> torch.Tensor:
        # The neurons of an input channel share their weights, so they share a sign.
        n = len(self.kernel_size)
        return w.sum((-n - 2, *range(-n, 0)), keepdim=True) >= 0

    def _columns(self, x: torch.Tensor) -> torch.Tensor:
        # What the kernel reads at each position, ``[batch, positions, in_channels *
        # kernel]``.
        n = len(self.kernel_size)
        if n == 2:
            # Kept apart on purpose. The product in ``corr`` rounds by the layout of its
            # factors in memory, and the rules of ``Conv2dConnection`` had this one.
            columns = F.unfold(
                x, self.kernel_size, self.dilation, self.padding, self.stride
            )
            return columns.transpose(1, 2)
        if any(self.padding):
            x = F.pad(x, [p for p in reversed(self.padding) for _ in range(2)])
        reads = prod(self.conv_size) * self.in_channels * prod(self.kernel_size)
        # The gradient of an index adds in another order than that of ``_unfold``.
        if x.requires_grad or not self._by_index(x, len(x) * reads):
            return self._unfold(x)
        geometry = *self.kernel_size, *self.stride, *self.dilation
        key = x.shape, x.stride(), x.device, geometry
        if self._reads is None or self._reads[0] != key:
            columns = self._unfold(x)
            self._reads = key, self._places(x, columns)
            return columns
        places = self._reads[1]
        if places is None:
            return self._unfold(x)
        columns = x.flatten(1).index_select(1, places)
        return columns.view(len(x), -1, self.in_channels * prod(self.kernel_size))

    def _places(self, x: torch.Tensor, columns: torch.Tensor) -> Optional[torch.Tensor]:
        # Where in a sample of ``x`` the numbers of ``columns`` are. None if ``columns`` is
        # a view, with another layout or place in memory than the result of an index: by
        # these the product in ``corr`` may round in another way.
        _, positions, reads = columns.shape
        packed = columns.stride() == (positions * reads, reads, 1)
        memory = x.untyped_storage().data_ptr()
        if not packed or columns.untyped_storage().data_ptr() == memory:
            return None
        with torch.inference_mode(False):  # they may outlive that mode
            n = x.shape[1:].numel()
            places = torch.arange(n, dtype=torch.int32, device=x.device)
            return self._unfold(places.view(1, *x.shape[1:])).flatten()

    def __getstate__(self):
        # Neither a file nor a copy needs the places: they are made again when missing.
        state = super().__getstate__()
        own, *slots = state if isinstance(state, tuple) else (state,)
        own = {k: v for k, v in own.items() if k != "_reads"}
        return (own, *slots) if slots else own

    @staticmethod
    def _by_index(x: torch.Tensor, numbers: int) -> bool:
        # Whether one index gives the ``numbers`` that the kernels read faster than the
        # copy of ``_unfold``. On a GPU it takes two thirds of the time. On a CPU a seventh
        # to two thirds with one thread; with 8 or 16 up to 3.6 times as long, unless the
        # result is small.
        return x.is_cuda or (
            x.is_cpu and (numbers < 2**17 or torch.get_num_threads() == 1)
        )

    def _unfold(self, x: torch.Tensor) -> torch.Tensor:
        # Channels last, for ``[batch, *positions, in_channels, *kernel]``. The copy that
        # ``reshape`` makes is faster from here than from channels first.
        x = x.movedim(1, -1).contiguous()
        sizes = zip(self.kernel_size, self.stride, self.dilation)
        for dim, (k, step, gap) in enumerate(sizes, 1):
            x = x.unfold(dim, gap * (k - 1) + 1, step)
            if gap > 1:
                x = x[..., ::gap]
        return x.reshape(len(x), -1, self.in_channels * prod(self.kernel_size))

    def corr(self, pre: torch.Tensor, post: torch.Tensor, stored=None) -> torch.Tensor:
        _check_samples(pre, post)
        out = torch.bmm(post.flatten(2), self._columns(pre))
        return out.view(-1, *self.param_shape)

    def add_to_trace_(self, trace, decay: float, pre, post, stored=None) -> None:
        _check_samples(pre, post)
        columns = self._columns(pre)
        flat = trace.view(len(trace), self.out_channels, -1)
        flat.baddbmm_(post.flatten(2), columns, beta=decay)

    # The reward rules take torch's gradient of the convolution instead of ``corr``: the
    # same numbers up to rounding, and those of the ``MSTDP`` and ``MSTDPET`` of the
    # older classes to the last bit. Neither way is faster for every size.

    def eligibility(
        self, p_plus, s_post, s_pre, p_minus, per_sample, stored=None, out=None
    ) -> torch.Tensor:
        if per_sample and len(p_plus) > 1:
            return super().eligibility(p_plus, s_post, s_pre, p_minus, per_sample)
        return self._batch_eligibility(p_plus, s_post, s_pre, p_minus).unsqueeze(0)

    def _batch_eligibility(self, p_plus, s_post, s_pre, p_minus) -> torch.Tensor:
        # Summed over the batch, ``param_shape``.
        _check_samples(p_plus, s_post)
        _check_samples(s_pre, p_minus)
        grad = CONV_WEIGHT[len(self.conv_size)]
        shape, geometry = self.param_shape, self._geometry()
        e = grad(p_plus, shape, s_post, *geometry)
        return e.add_(grad(s_pre, shape, p_minus, *geometry))

    def rewarded_sum(self, past, reward, reduction, stored=None) -> torch.Tensor:
        n = len(self.param_shape)
        each = isinstance(reward, torch.Tensor) and reward.dim() > n
        if each and len(reward) == 1:
            reward, each = reward[0], False  # the same for every sample
        if reduction in DEFAULT_REDUCTIONS:
            if not each:
                return reward * self._batch_eligibility(*past)
            if one_per_sample(reward, n):
                # Weigh the source side of each sample with its reward.
                p_plus, s_post, s_pre, p_minus = past
                r = reward.view(-1, *[1] * (n - 1)).to(p_plus)
                return self._batch_eligibility(p_plus * r, s_post, s_pre * r, p_minus)
        e = self.eligibility(*past, per_sample=True)
        return reduce_batch(reduction, reward * e)

    def add_rewarded_(self, w, past, rate, reward, reduction, stored=None) -> None:
        # The rate and the reward first, as in the older rule.
        if not isinstance(reward, torch.Tensor) and float(rate) * reward == 0.0:
            return
        w.add_(self.rewarded_sum(past, rate * reward, reduction))


def _conv(dims: int, source, *geometry) -> Conv:
    if len(source.shape) != dims + 1:
        raise ValueError(
            f"MCC_Conv{dims}dConnection needs a source layer with {dims + 1} dimensions, "
            f"channels first; not {tuple(source.shape)}"
        )
    return Conv(*geometry)


def MCC_Conv1dConnection(
    source,
    target,
    kernel_size: int,
    stride: int = 1,
    padding: int = 0,
    dilation: int = 1,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with one-dimensional convolutional synapses,
    from the arguments of ``Conv1dConnection``.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: the size of 1-D convolutional kernel.
    :param stride: stride for convolution.
    :param padding: padding for convolution.
    :param dilation: dilation for convolution.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`.
    """
    shape = _conv(1, source, kernel_size, stride, padding, dilation)
    return from_old_arguments(
        source, target, shape, nu, reduction, weight_decay, w_dtype, **kwargs
    )


def MCC_Conv2dConnection(
    source,
    target,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[int, Tuple[int, int]] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with two-dimensional convolutional synapses,
    from the arguments of ``Conv2dConnection``. The size of the target layer counts the
    dilation.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Vertical and horizontal size of convolutional kernels.
    :param stride: Vertical and horizontal stride for convolution.
    :param padding: Vertical and horizontal padding for convolution.
    :param dilation: Vertical and horizontal dilation for convolution.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`.
    """
    shape = _conv(2, source, kernel_size, stride, padding, dilation)
    return from_old_arguments(
        source, target, shape, nu, reduction, weight_decay, w_dtype, **kwargs
    )


def MCC_Conv3dConnection(
    source,
    target,
    kernel_size: Union[int, Tuple[int, int, int]],
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int]] = 0,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with three-dimensional convolutional
    synapses, from the arguments of ``Conv3dConnection``.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Depth-wise, vertical and horizontal size of convolutional
        kernels.
    :param stride: Depth-wise, vertical and horizontal stride for convolution.
    :param padding: Depth-wise, vertical and horizontal padding for convolution.
    :param dilation: Depth-wise, vertical and horizontal dilation for convolution.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`.
    """
    shape = _conv(3, source, kernel_size, stride, padding, dilation)
    return from_old_arguments(
        source, target, shape, nu, reduction, weight_decay, w_dtype, **kwargs
    )
