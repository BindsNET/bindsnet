from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from bindsnet.network.shapes.base import Topology
from bindsnet.network.shapes.conv import Conv, _per_dimension

# By the number of dimensions.
MAX_POOL = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}


class MaxPool(Topology):
    # language=rst
    """
    Max pooling in one, two or three dimensions; the layers, ``(channels, *size)``, say
    which. At every step a target neuron gets the activity of one source neuron in its
    window: the one with the largest running count of spikes, this step included, or the
    first of several with the same count. Channels are kept apart.

    The counts are in :attr:`firing_rates`. A reset sets them to 0, and so does a run with
    another number of samples. They are ``float32`` numbers: a neuron that reaches 2**24
    (16.8 million) spikes without ``decay`` or a reset is counted no further. The shape has
    no weights, so it takes no feature and no learning rule.
    """

    learns = False
    state = ("firing_rates",)

    def __init__(
        self,
        kernel_size: Union[int, Sequence[int]],
        stride: Union[int, Sequence[int], None] = 1,
        padding: Union[int, Sequence[int]] = 0,
        dilation: Union[int, Sequence[int]] = 1,
        decay: Optional[float] = None,
    ) -> None:
        # language=rst
        """
        The first four are one number, or one per dimension. Once the shape is in a
        connection, the attributes of the same names hold one per dimension.

        :param kernel_size: Size of the window.
        :param stride: Distance between neighbouring windows; None for the size of one.
        :param padding: Places added on both sides of the input, at most half the kernel;
            they never win.
        :param dilation: Distance between neighbouring places of a window.
        :param decay: Share of the counts that is lost at every step; by default nothing.
        """
        self.kernel_size, self.stride = kernel_size, stride
        self.padding, self.dilation, self.decay = padding, dilation, decay

    def bind(self, source, target) -> None:
        super().bind(source, target)
        self._size, given = tuple(source.shape), tuple(target.shape)
        n = len(self._size) - 1
        if n not in MAX_POOL or len(given) != n + 1:
            raise ValueError(
                "max pooling needs layers of shape (channels, *size) with 1 to 3 sizes, "
                f"the same number on both sides; not {self._size} and {given}"
            )
        self.kernel_size = _per_dimension("kernel_size", self.kernel_size, n, 1)
        stride = self.kernel_size if self.stride is None else self.stride
        self.stride = _per_dimension("stride", stride, n, 1)
        self.padding = _per_dimension("padding", self.padding, n, 0)
        self.dilation = _per_dimension("dilation", self.dilation, n, 1)
        self.firing_rates = torch.zeros(
            1, *self._size, dtype=torch.float32, device=source.s.device
        )
        try:
            largest, _ = self._pool(self.firing_rates)
        except RuntimeError as e:  # torch's own limits on these numbers
            raise ValueError(f"max pooling of a layer {self._size}: {e}") from e
        if largest.shape[1:] != given:
            raise ValueError(
                f"the target layer has shape {given}, this max pooling gives "
                f"{tuple(largest.shape[1:])}"
            )
        if largest.isinf().any():
            # Torch gives such a window the place of a neuron outside of it, or none.
            raise ValueError(
                "a window holds only padding: its places, dilation "
                f"{self.dilation} apart, all lie outside a layer of shape {self._size}"
            )

    def _pool(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # The largest value of each window, and its place in the flat input of a channel.
        geometry = self.kernel_size, self.stride, self.padding, self.dilation
        return MAX_POOL[len(self._size) - 1](x, *geometry, return_indices=True)

    def apply(
        self,
        s: torch.Tensor,
        a: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # language=rst
        """
        Count the activity of this step, and carry that of the winners.

        :param s: Spikes, ``[batch, *source.shape]``.
        :param a: Not used: there are no weights.
        :param bias: Not used.
        :return: Input to the target layer, ``[batch, *target.shape]``.
        """
        if s.shape != self.firing_rates.shape:
            s = self._samples(s)
        s, counts = s.float(), self.firing_rates
        if self.decay is not None:
            counts -= self.decay * counts
        counts += s
        _, winners = self._pool(counts)
        return s.flatten(2).gather(2, winners.flatten(2)).view_as(winners)

    def _samples(self, s: torch.Tensor) -> torch.Tensor:
        # For activity in another form than the counts.
        if s.dim() == len(self._size):
            s = Conv._one_sample(s)
        if s.shape[1:] != self._size:
            raise ValueError(
                f"activity of shape {tuple(s.shape)}, [batch, *size], does not fit a "
                f"source layer of shape {self._size}"
            )
        if s.shape != self.firing_rates.shape:  # another number of samples
            self.firing_rates = torch.zeros_like(s, dtype=torch.float32)
        return s

    def _no_weights(self, *args, **kwargs):
        raise NotImplementedError("max pooling has no weights")

    corr = abs_sum = source_positive = offset = _no_weights


def _max_pool(dims: int, source, target, geometry, decay, device, traces):
    from bindsnet.network.topology import MulticompartmentConnection

    if len(source.shape) != dims + 1:
        raise ValueError(
            f"MCC_MaxPool{dims}dConnection needs a source layer with {dims + 1} "
            f"dimensions, channels first; not {tuple(source.shape)}"
        )
    shape = MaxPool(*geometry, decay=decay)
    device = source.s.device if device is None else device
    connection = MulticompartmentConnection(
        source, target, device, traces=traces, topology=shape
    )
    shape.firing_rates = shape.firing_rates.to(device)
    # Without ``_old_habits``: a CSRM target gets the window of past outputs. Past spikes,
    # sent again at every step, would be counted again.
    return connection


def MCC_MaxPool1dConnection(
    source,
    target,
    kernel_size: int,
    stride: Optional[int] = 1,
    padding: int = 0,
    dilation: int = 1,
    *,
    decay: Optional[float] = None,
    device=None,
    traces: bool = False,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with one-dimensional max pooling, from the
    arguments of ``MaxPool1dConnection``: a target neuron gets the spikes of the source
    neuron in its window that fired most so far. Nothing about weights or learning is
    accepted, because there are none.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Size of the window.
    :param stride: Distance between neighbouring windows; None for the size of one.
    :param padding: Places added on both sides of the input, which never win.
    :param dilation: Distance between neighbouring places of a window.
    :param decay: Decay rate of online estimates of average firing activity; by default
        spikes are counted without a decay.
    :param device: Device of the counts; by default that of the source layer.
    :param traces: Set to :code:`True` to record the connection's activity.
    """
    geometry = kernel_size, stride, padding, dilation
    return _max_pool(1, source, target, geometry, decay, device, traces)


def MCC_MaxPool2dConnection(
    source,
    target,
    kernel_size: Union[int, Tuple[int, int]],
    stride: Union[int, Tuple[int, int]] = 1,
    padding: Union[int, Tuple[int, int]] = 0,
    dilation: Union[int, Tuple[int, int]] = 1,
    *,
    decay: Optional[float] = None,
    device=None,
    traces: bool = False,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with two-dimensional max pooling, from the
    arguments of ``MaxPool2dConnection``: a target neuron gets the spikes of the source
    neuron in its window that fired most so far. Nothing about weights or learning is
    accepted, because there are none.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Vertical and horizontal size of the window.
    :param stride: Vertical and horizontal distance between neighbouring windows.
    :param padding: Places added above and below, and left and right, which never win.
    :param dilation: Vertical and horizontal distance between places of a window.
    :param decay: Decay rate of online estimates of average firing activity; by default
        spikes are counted without a decay.
    :param device: Device of the counts; by default that of the source layer.
    :param traces: Set to :code:`True` to record the connection's activity.
    """
    geometry = kernel_size, stride, padding, dilation
    return _max_pool(2, source, target, geometry, decay, device, traces)


def MCC_MaxPool3dConnection(
    source,
    target,
    kernel_size: Union[int, Tuple[int, int, int]],
    stride: Union[int, Tuple[int, int, int]] = 1,
    padding: Union[int, Tuple[int, int, int]] = 0,
    dilation: Union[int, Tuple[int, int, int]] = 1,
    *,
    decay: Optional[float] = None,
    device=None,
    traces: bool = False,
):
    # language=rst
    """
    Returns a ``MulticompartmentConnection`` with three-dimensional max pooling, from the
    arguments of ``MaxPoo3dConnection``: a target neuron gets the spikes of the source
    neuron in its window that fired most so far. Nothing about weights or learning is
    accepted, because there are none.

    :param source: A layer of nodes from which the connection originates.
    :param target: A layer of nodes to which the connection connects.
    :param kernel_size: Depth-wise, vertical and horizontal size of the window.
    :param stride: Depth-wise, vertical and horizontal distance between neighbouring
        windows.
    :param padding: Depth-wise, vertical and horizontal places added on both sides, which
        never win.
    :param dilation: Depth-wise, vertical and horizontal distance between places of a
        window.
    :param decay: Decay rate of online estimates of average firing activity; by default
        spikes are counted without a decay.
    :param device: Device of the counts; by default that of the source layer.
    :param traces: Set to :code:`True` to record the connection's activity.
    """
    geometry = kernel_size, stride, padding, dilation
    return _max_pool(3, source, target, geometry, decay, device, traces)
