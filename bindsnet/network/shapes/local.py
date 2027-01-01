import warnings
from math import prod
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch

from bindsnet.network.shapes.base import (
    Topology,
    _check_fit,
    _read_tensor,
    from_old_arguments,
    spread,
)
from bindsnet.network.shapes.conv import _check_samples, _per_dimension
from bindsnet.network.shapes.dense import Dense


class Local(Topology):
    # language=rst
    """
    Local connection in one, two or three dimensions: like a convolution without padding,
    but every location has kernels of its own. The number of dimensions is that of the
    source layer, ``(channels, *size)``.

    The target neurons are ordered by filter, then by location: neuron ``f * locations +
    l`` belongs to filter ``f`` at location ``l``. The target layer may have any shape with
    that number of neurons. The weights are ``[in_channels, target.n, kernel]``, with the
    dimensions of the kernel in one.
    """

    # In 3D: the source neurons that the kernels read. In a tuple, so that a move of the
    # connection does not take them along: they are made again on the new device, and
    # ``to_empty`` would leave any numbers in them.
    _reads: Optional[Tuple[torch.Tensor]] = None

    def __init__(
        self,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int]],
        n_filters: int,
    ) -> None:
        # language=rst
        """
        Sizes are one number, or one per dimension. Once the shape is in a connection, the
        attributes of the same names hold one per dimension, and ``conv_size`` the number
        of locations in each.

        :param kernel_size: Size of the part of the input that a target neuron reads.
        :param stride: Distance between neighbouring locations.
        :param n_filters: Number of target neurons per location.
        """
        self.kernel_size, self.stride = kernel_size, stride
        self.n_filters = n_filters

    def bind(self, source, target) -> None:
        super().bind(source, target)
        self.in_channels, *size = source.shape
        n = len(size)
        if n not in (1, 2, 3):
            raise ValueError(
                "a local connection needs a source layer of shape (channels, *size) with "
                f"1 to 3 sizes, not {tuple(source.shape)}"
            )
        (self.n_filters,) = _per_dimension("n_filters", self.n_filters, 1, 1)
        self.kernel_size = _per_dimension("kernel_size", self.kernel_size, n, 1)
        self.stride = _per_dimension("stride", self.stride, n, 1)
        self.conv_size = _locations(size, self.kernel_size, self.stride)
        _check_target(target, self.n_filters, self.conv_size)
        self.param_shape = (self.in_channels, target.n, prod(self.kernel_size))
        self.bias_shape = (target.n,)
        # The weights with filters and locations apart, as the spikes need them.
        self._split = (
            self.in_channels,
            self.n_filters,
            prod(self.conv_size),
            prod(self.kernel_size),
        )
        self._reads = None

    def _windows(self, x: torch.Tensor) -> torch.Tensor:
        # What the kernels read at each location, ``[batch, in_channels, 1, locations,
        # kernel]``: the filters share it.
        if x.shape[1:].numel() != self.source.n:
            # ``Network.run`` also takes ``[time, *source.shape]``, and then reads the
            # channels as the batch. For one channel that is one sample, which is right.
            raise ValueError(
                f"activity of shape {tuple(x.shape)} has no batch dimension: give the "
                "input as [time, batch, channels, *size]"
            )
        channels, _, locations, kernel = self._split
        if len(self.kernel_size) < 3:
            x = self._unfold(x)
        else:
            # In 3D one index is faster than the copy of three unfolds.
            if self._reads is None or self._reads[0].device != x.device:
                neurons = torch.arange(self.source.n, device=x.device)
                self._reads = (self._unfold(neurons).flatten(),)
            (reads,) = self._reads
            x = x.reshape(-1, self.source.n)
            # The same numbers either way. On a CPU ``index_select`` works with one thread,
            # and is faster unless several can share a large result. Its gradient adds in
            # another order, which on a GPU changes from call to call.
            large = x.is_cpu and len(x) * len(reads) >= 2**15
            if x.requires_grad or (large and torch.get_num_threads() > 1):
                x = x[:, reads]
            else:
                x = x.index_select(1, reads)
        return x.reshape(-1, channels, 1, locations, kernel)

    def _unfold(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, *self.source.shape)
        for dim, (k, step) in enumerate(zip(self.kernel_size, self.stride), 2):
            x = x.unfold(dim, k, step)
        return x

    def apply(
        self, s: torch.Tensor, a: torch.Tensor, bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if a.dim() > len(self.param_shape) and len(a) not in (1, len(s)):
            raise ValueError(f"weights for {len(a)} samples, the batch has {len(s)}")
        s = s.float() if a.dtype == torch.float32 else s.to(a.dtype)
        # The order of the older classes, which decides the last bit: first the kernel,
        # then the channels. The weights are the first factor because the product takes
        # its order in memory, and with it that of the sums, from there.
        out = a.view(*a.shape[:-3], *self._split) * self._windows(s)
        out = out.sum(-1).sum(1).flatten(1)
        return self.in_target_form(out if bias is None else out + bias)

    @property
    def target_form(self) -> Tuple[int, int, int]:
        return 1, self.target.n, 1

    def layout(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1).float()

    def offset(self, b: torch.Tensor) -> torch.Tensor:
        return self.in_target_form(spread(b, self.param_shape).sum((-3, -1)))

    def abs_sum(self, w: torch.Tensor) -> torch.Tensor:
        # One group per kernel: the weights from one input channel to one target.
        return w.abs().sum(-1, keepdim=True)

    def source_positive(self, w: torch.Tensor) -> torch.Tensor:
        # The source neuron of each weight, and the sum of the weights that leave it.
        n = self.source.n
        i = self._windows(torch.arange(n, device=w.device)[None])
        i = i.expand(-1, *self._split).flatten()
        sums = w.new_zeros(*w.shape[:-3], n).index_add_(-1, i, w.flatten(-3))
        return (sums >= 0)[..., i].view(w.shape)

    def corr(self, pre: torch.Tensor, post: torch.Tensor, stored=None) -> torch.Tensor:
        _check_samples(pre, post)
        _, filters, locations, _ = self._split
        out = post.reshape(-1, 1, filters, locations, 1) * self._windows(pre)
        return out.reshape(-1, *self.param_shape)

    def add_to_trace_(self, trace, decay: float, pre, post, stored=None) -> None:
        _check_samples(pre, post)
        _, filters, locations, _ = self._split
        post = post.reshape(-1, 1, filters, locations, 1)
        trace.mul_(decay).view(-1, *self._split).addcmul_(post, self._windows(pre))

    def rewarded(self, rate, reward, e: torch.Tensor) -> torch.Tensor:
        # The order of the older ``MSTDPET``.
        return rate * (reward * e)


def _locations(size, kernel, stride, hint: str = "") -> Tuple[int, ...]:
    if any(k > n for n, k in zip(size, kernel)):
        raise ValueError(
            f"kernel_size {kernel} is larger than the input, {tuple(size)}{hint}"
        )
    return tuple((n - k) // s + 1 for n, k, s in zip(size, kernel, stride))


def _check_target(target, n_filters: int, conv_size: Tuple[int, ...]) -> None:
    if target.n != n_filters * prod(conv_size):
        raise ValueError(
            f"the target layer has {target.n} neurons, {n_filters} filters at "
            f"{conv_size} locations need {n_filters * prod(conv_size)}"
        )


def _local(
    dims: int,
    source,
    target,
    kernel_size,
    stride,
    n_filters,
    nu,
    reduction,
    weight_decay,
    w_dtype,
    kwargs: dict,
):
    if len(source.shape) != dims + 1:
        raise ValueError(
            f"MCC_LocalConnection{dims}D needs a source layer with {dims + 1} "
            f"dimensions, channels first; not {tuple(source.shape)}"
        )
    shape = Local(kernel_size, stride, n_filters)
    if kwargs.get("w") is None:
        # From 0 to 1, then cut to the limits, as in the older classes: two finite
        # limits do not spread it.
        shape.bind(source, target)
        kwargs = {**kwargs, "w": torch.rand(shape.param_shape).to(w_dtype)}
    return from_old_arguments(
        source, target, shape, nu, reduction, weight_decay, w_dtype, **kwargs
    )


def MCC_LocalConnection1D(
    source,
    target,
    kernel_size: int,
    stride: int,
    n_filters: int,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with one-dimensional local synapses, from the
    arguments of ``LocalConnection1D``. For the order of the target neurons and the form
    of the weights see :class:`Local`.

    :param source: A layer of nodes from which the connection originates, of shape
        ``(channels, size)``.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Size of the part of the input that a target neuron reads.
    :param stride: Distance between neighbouring locations.
    :param n_filters: Number of target neurons per location.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`. Without ``w`` the weights are drawn
    between 0 and 1 and then cut to ``wmin`` and ``wmax``.
    """
    sizes = kernel_size, stride, n_filters
    rest = nu, reduction, weight_decay, w_dtype
    return _local(1, source, target, *sizes, *rest, kwargs)


def MCC_LocalConnection2D(
    source,
    target,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]],
    n_filters: int,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with two-dimensional local synapses, from the
    arguments of ``LocalConnection2D``. For the order of the target neurons and the form
    of the weights see :class:`Local`.

    :param source: A layer of nodes from which the connection originates, of shape
        ``(channels, height, width)``.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Vertical and horizontal size of the part of the input that a
        target neuron reads.
    :param stride: Vertical and horizontal distance between neighbouring locations.
    :param n_filters: Number of target neurons per location.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`. Without ``w`` the weights are drawn
    between 0 and 1 and then cut to ``wmin`` and ``wmax``.
    """
    sizes = kernel_size, stride, n_filters
    rest = nu, reduction, weight_decay, w_dtype
    return _local(2, source, target, *sizes, *rest, kwargs)


def MCC_LocalConnection3D(
    source,
    target,
    kernel_size: Union[int, Tuple[int, int, int]],
    stride: Union[int, Tuple[int, int, int]],
    n_filters: int,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with three-dimensional local synapses, from
    the arguments of ``LocalConnection3D``. For the order of the target neurons and the
    form of the weights see :class:`Local`.

    :param source: A layer of nodes from which the connection originates, of shape
        ``(channels, *size)`` with three sizes.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Size of the part of the input that a target neuron reads, in the
        order of the sizes of the source layer.
    :param stride: Distance between neighbouring locations, likewise.
    :param n_filters: Number of target neurons per location.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor

    Keyword arguments: see :func:`from_old_arguments`. Without ``w`` the weights are drawn
    between 0 and 1 and then cut to ``wmin`` and ``wmax``.
    """
    sizes = kernel_size, stride, n_filters
    rest = nu, reduction, weight_decay, w_dtype
    return _local(3, source, target, *sizes, *rest, kwargs)


def _input_shape(source, given) -> Tuple[int, int]:
    # Height and width of the input: as given, or those of the layer, or a square.
    if given is not None:
        size = _per_dimension("input_shape", given, 2, 1)
    else:
        size = tuple(source.shape)
        while len(size) > 1 and size[0] == 1:
            size = size[1:]
        if len(size) == 1:
            side = round(source.n**0.5)
            size = (side, side)
    if len(size) != 2 or prod(size) != source.n:
        raise ValueError(
            f"input_shape: a source layer of shape {tuple(source.shape)} is not an input "
            f"of {size}; give input_shape=(height, width)"
        )
    return size


def MCC_LocalConnection(
    source,
    target,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]],
    n_filters: int,
    nu: Optional[Union[float, Sequence[Union[float, torch.Tensor]]]] = None,
    reduction: Optional[callable] = None,
    weight_decay: float = 0.0,
    w_dtype: torch.dtype = torch.float32,
    input_shape: Optional[Tuple[int, int]] = None,
    **kwargs,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with two-dimensional local synapses that are
    kept as a full ``[source.n, target.n]`` matrix, from the arguments of
    ``LocalConnection``. The ``mask`` of the ``Weight`` feature holds the weights outside
    the receptive fields at 0, and those of a given ``w`` that are 0, or that ``wmin`` and
    ``wmax`` set to 0.
    ``MCC_LocalConnection2D`` stores only the receptive fields, and also takes several
    input channels.

    The target neurons are ordered by filter, then by location. The connection's
    ``topology`` holds ``kernel_size``, ``stride``, ``n_filters``, ``conv_size`` (the number
    of locations in each dimension) and ``locations``, the source neurons that each
    location reads, ``[kernel, locations]``.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Vertical and horizontal size of the part of the input that a
        target neuron reads.
    :param stride: Vertical and horizontal distance between neighbouring locations.
    :param n_filters: Number of target neurons per location.
    :param nu: Learning rate for pre- and post-synaptic events: one number, or a pair of
        which each is a number or a tensor with one rate per weight.
    :param reduction: Method for reducing parameter updates along the minibatch
        dimension.
    :param weight_decay: Constant multiple to decay weights by on each iteration.
    :param w_dtype: Data type for :code:`w` tensor
    :param input_shape: Height and width of the input. By default those of the source
        layer; a layer with one dimension, not counting ones in front, is taken for a
        square.

    Keyword arguments: see :func:`from_old_arguments`. ``norm`` is multiplied with the
    number of weights in a receptive field.
    """
    size = _input_shape(source, input_shape)
    (n_filters,) = _per_dimension("n_filters", n_filters, 1, 1)
    kernel = _per_dimension("kernel_size", kernel_size, 2, 1)
    stride = _per_dimension("stride", stride, 2, 1)
    hint = "; give input_shape=(height, width) if it has another form"
    conv_size = _locations(size, kernel, stride, hint)
    _check_target(target, n_filters, conv_size)

    # The source neurons that each location reads, [kernel, locations].
    locations = torch.arange(source.n).view(size)
    locations = locations.unfold(0, kernel[0], stride[0]).unfold(
        1, kernel[1], stride[1]
    )
    locations = locations.reshape(prod(conv_size), prod(kernel)).t()
    # Row and column of each weight in the matrix, [filters, locations, kernel].
    rows = locations.t().expand(n_filters, -1, -1)
    columns = torch.arange(target.n).view(n_filters, -1, 1).expand(rows.shape)
    mask = torch.ones(source.n, target.n, dtype=torch.bool)
    mask[rows, columns] = False

    w = kwargs.pop("w", None)
    low, high = (
        _read_tensor(k, kwargs.get(k, d), dtype=torch.float32)
        for k, d in (("wmin", -torch.inf), ("wmax", torch.inf))
    )
    _check_fit("wmin", low, mask.shape)
    _check_fit("wmax", high, mask.shape)
    if w is None:
        # Drawn with numpy, as in ``LocalConnection``: one seed gives the same weights.
        w = torch.zeros(source.n, target.n)
        w[rows, columns] = torch.from_numpy(np.random.rand(*rows.shape)).float()
        if torch.isfinite(low).all() and torch.isfinite(high).all():
            w = low + w * (high - low)
        w = w.to(w_dtype)
    else:
        w = _read_tensor("w", w)
        if w.shape != mask.shape:
            raise ValueError(f"w has shape {tuple(w.shape)}, not {tuple(mask.shape)}")
        mask = mask.to(w.device)
        if w[mask].any():
            warnings.warn(
                "w has weights outside the receptive fields; they are set to 0",
                stacklevel=2,
            )
    # A weight that is given as 0 is a missing synapse. As in the older class, so is one
    # that the limits set to 0.
    mask = mask | (w == 0) | (w.clamp(low.to(w.device), high.to(w.device)) == 0)

    norm = kwargs.pop("norm", None)
    shape = Dense()
    shape.kernel_size, shape.stride, shape.n_filters = kernel, stride, n_filters
    shape.conv_size, shape.locations = conv_size, locations
    return from_old_arguments(
        source,
        target,
        shape,
        nu,
        reduction,
        weight_decay,
        w_dtype,
        w=w,
        norm=None if norm is None else norm * prod(kernel),
        mask=mask,
        **kwargs,
    )
