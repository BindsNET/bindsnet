from typing import Iterable, Sequence, Tuple

import torch
import torch.nn.functional as F

from bindsnet.network import nodes, topology
from bindsnet.network.shapes import Topology


class _NoWeights(Topology):
    # A shape that only rearranges the spikes of its source layer: nothing to learn.
    learns = False

    def bind(self, source: nodes.Nodes, target: nodes.Nodes) -> None:
        super().bind(source, target)
        shape = self.output_shape(source.shape)
        if tuple(target.shape) != shape:
            raise ValueError(
                f"the target layer has shape {tuple(target.shape)}, "
                f"the connection gives {shape}"
            )

    def _no_weights(self, *args, **kwargs):
        raise NotImplementedError("this connection has no weights")

    corr = abs_sum = source_positive = offset = _no_weights


class _Permuted(_NoWeights):
    def __init__(self, dims: Sequence[int]) -> None:
        self.dims = tuple(dims)

    def output_shape(self, shape: Sequence[int]) -> Tuple[int, ...]:
        # ``shape`` of one sample; the dimensions count the batch, which stays first.
        n = len(shape) + 1
        dims = [d + n if d < 0 else d for d in self.dims]
        if sorted(dims) != list(range(n)) or dims[0] != 0:
            raise ValueError(
                f"dims {self.dims} do not permute activity [batch, *{tuple(shape)}] "
                "with the batch kept first"
            )
        return tuple(shape[d - 1] for d in dims[1:])

    def apply(self, s, a=None, bias=None) -> torch.Tensor:
        # Contiguous, as ``Permute`` gives it: the next connection may take a view.
        return s.permute(self.dims).contiguous().float()


class _Padded(_NoWeights):
    def __init__(self, padding: Sequence[int]) -> None:
        self.padding = tuple(padding)

    def output_shape(self, shape: Sequence[int]) -> Tuple[int, ...]:
        # ``padding`` is (left, right, top, bottom): the last dimension comes first.
        left, right, top, bottom = self.padding
        return (*shape[:-2], shape[-2] + top + bottom, shape[-1] + left + right)

    def apply(self, s, a=None, bias=None) -> torch.Tensor:
        return F.pad(s, self.padding).float()


class PermuteConnection(topology.MulticompartmentConnection):
    # language=rst
    """
    Special-purpose connection for emulating the custom ``Permute`` module in
    spiking neural networks. It has no weights.
    """

    def __init__(
        self, source: nodes.Nodes, target: nodes.Nodes, dims: Iterable[int]
    ) -> None:
        # language=rst
        """
        Constructor for ``PermuteConnection``.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param dims: Order of the dimensions of ``[batch, *source.shape]``, as
            ``torch.permute`` takes it. The batch dimension stays first.
        """
        super().__init__(source, target, source.s.device, topology=_Permuted(dims))


class ConstantPad2dConnection(topology.MulticompartmentConnection):
    # language=rst
    """
    Special-purpose connection for emulating the ``ConstantPad2d`` PyTorch
    module with the value 0 in spiking neural networks. It has no weights.
    """

    def __init__(
        self, source: nodes.Nodes, target: nodes.Nodes, padding: Sequence[int]
    ) -> None:
        # language=rst
        """
        Constructor for ``ConstantPad2dConnection``.

        :param source: A layer of nodes from which the connection originates.
        :param target: A layer of nodes to which the connection connects.
        :param padding: ``(left, right, top, bottom)``, as ``torch.nn.ConstantPad2d``
            holds it.
        """
        super().__init__(source, target, source.s.device, topology=_Padded(padding))
