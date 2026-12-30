from copy import deepcopy
from typing import Dict, Iterable, Iterator, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair

import bindsnet.network.nodes as nodes
import bindsnet.network.topology as topology
from bindsnet.conversion.nodes import PassThroughNodes, SubtractiveResetIFNodes
from bindsnet.conversion.topology import (
    ConstantPad2dConnection,
    PermuteConnection,
    _Padded,
    _Permuted,
)
from bindsnet.network import Network


class Permute(nn.Module):
    # language=rst
    """
    PyTorch module for the explicit permutation of a tensor's dimensions in a
    parent module's ``forward`` pass (as opposed to ``torch.permute``).
    """

    def __init__(self, dims):
        # language=rst
        """
        Constructor for ``Permute`` module.

        :param dims: Ordering of dimensions for permutation.
        """
        super(Permute, self).__init__()

        self.dims = dims

    def forward(self, x):
        # language=rst
        """
        Forward pass of permutation module.

        :param x: Input tensor to permute.
        :return: Permuted input tensor.
        """
        return x.permute(*self.dims).contiguous()


class FeatureExtractor(nn.Module):
    # language=rst
    """
    Special-purpose PyTorch module for the extraction of child module's
    activations.
    """

    def __init__(self, submodule):
        # language=rst
        """
        Constructor for ``FeatureExtractor`` module.

        :param submodule: The module who's children modules are to be
            extracted.
        """
        super(FeatureExtractor, self).__init__()

        self.submodule = submodule

    def forward(self, x: torch.Tensor) -> Dict[nn.Module, torch.Tensor]:
        # language=rst
        """
        Forward pass of the feature extractor.

        :param x: Input data for the ``submodule``.
        :return: A dictionary mapping the name of each layer to its output.
        """
        activations = {"input": x}
        for name, module in self.submodule._modules.items():
            if isinstance(module, nn.Linear):
                x = x.view(-1, module.in_features)

            x = module(x)
            activations[name] = x

        return activations


def _largest(activations: torch.Tensor, percentile: float) -> float:
    # What a layer is scaled by. One that was silent on all of the data is not scaled.
    return np.percentile(activations.cpu(), percentile) or 1.0


def _in_order(module: nn.Module, repeats: bool) -> Iterator[nn.Module]:
    # language=rst
    """
    The modules in ``module`` in the order in which they are applied. Those in a
    ``Sequential``, at any depth, come in its place.

    :param module: The network, or a list of modules in it.
    :param repeats: Whether a module that a list holds twice comes twice.
    """
    for child in module._modules.values() if repeats else module.children():
        if isinstance(child, nn.Sequential):
            yield from _in_order(child, repeats)
        elif child is not None:
            yield child


def _normalize_list(
    modules: Iterable[nn.Module], x: torch.Tensor, percentile: float
) -> None:
    # language=rst
    """
    Scale a list of modules, each applied to the output of the one before: every
    layer is divided by its own largest output and multiplied by that of the layer before,
    so the list computes what it did, divided by the largest output of its last layer.

    Outputs below 0 count as 0, also if a module applies its ReLU in ``forward``, where it
    is not seen: the neurons that replace a layer do not pass them on.

    :param modules: The modules in order.
    :param x: Data that the first one takes.
    :param percentile: Which of the outputs of a layer counts as its largest.
    """
    before = 1.0
    for module in modules:
        layer = isinstance(module, (nn.Linear, nn.Conv2d))
        if isinstance(module, nn.Linear):
            x = x.view(-1, module.in_features)
        x = module(x)
        if layer:
            x = x.clamp(min=0)
            largest = _largest(x, percentile)
            module.weight *= before / largest
            if module.bias is not None:
                module.bias /= largest
            before = largest


def data_based_normalization(
    ann: Union[nn.Module, str], data: torch.Tensor, percentile: float = 99.9
):
    # language=rst
    """
    Use a dataset to rescale ANN weights and biases such that that the max ReLU
    activation is less than 1.

    .. warning::
        When ``ann`` is a path, the file is loaded with :func:`torch.load`
        using ``weights_only=False``, which runs code stored in the file. Only
        pass a path to a file you created yourself or otherwise trust. Pass an
        already-loaded ``torch.nn.Module`` to avoid this.

    :param ann: Artificial neural network implemented in PyTorch. Accepts
        either ``torch.nn.Module`` or path to network saved using
        ``torch.save()``.
    :param data: Data to use to perform data-based weight normalization of
        shape ``[n_examples, ...]``.
    :param percentile: Percentile (in ``[0, 100]``) of activations to scale by
        in data-based normalization scheme.
    :return: Artificial neural network with rescaled weights and biases
        according to activations on the dataset.
    """
    if isinstance(ann, str):
        # weights_only=False is required to load a whole nn.Module. PyTorch 2.6
        # changed the default to True, which cannot read these files.
        ann = torch.load(ann, weights_only=False)

    assert isinstance(ann, nn.Module)

    def set_requires_grad(module, value):
        for param in module.parameters():
            param.requires_grad = value

    set_requires_grad(ann, value=False)
    _normalize_list(_in_order(ann, repeats=True), data, percentile)
    return ann


def _size_after(size: int, module: nn.Module, i: int) -> int:
    # Size of dimension ``i`` behind a convolution or a pooling, as torch computes it.
    kernel = module.dilation[i] * (module.kernel_size[i] - 1) + 1
    return (size + 2 * module.padding[i] - kernel) // module.stride[i] + 1


def _ann_to_snn_helper(prev, current, node_type, last=False, **kwargs):
    # language=rst
    """
    Helper function for main ``ann_to_snn`` method.

    :param prev: Previous PyTorch module in artificial neural network.
    :param current: Current PyTorch module in artificial neural network.
    :param node_type: Type of ``bindsnet.network.nodes`` to use.
    :param last: Whether this connection and layer is the last to be converted.
    :return: Spiking neural network layer and connection corresponding to
        ``prev`` and ``current`` PyTorch modules.
    """
    if isinstance(current, nn.Linear):
        layer = node_type(
            n=current.out_features,
            reset=0,
            thresh=1,
            refrac=0,
            sum_input=last,
            **kwargs,
        )
        w = current.weight.detach().t()
        bias = current.bias if current.bias is not None else w.new_zeros(layer.n)
        connection = topology.MCC_Connection(
            source=prev, target=layer, w=w, b=bias.detach()
        )

    elif isinstance(current, nn.Conv2d):
        input_height, input_width = prev.shape[1], prev.shape[2]
        out_channels = current.out_channels

        width = _size_after(input_height, current, 0)
        height = _size_after(input_width, current, 1)
        shape = (out_channels, width, height)

        layer = node_type(
            shape=shape, reset=0, thresh=1, refrac=0, sum_input=last, **kwargs
        )
        w = current.weight.detach()
        bias = current.bias if current.bias is not None else w.new_zeros(out_channels)
        connection = topology.MCC_Conv2dConnection(
            source=prev,
            target=layer,
            kernel_size=current.kernel_size,
            stride=current.stride,
            padding=current.padding,
            dilation=current.dilation,
            w=w,
            b=bias.detach(),
        )

    elif isinstance(current, nn.MaxPool2d):
        input_height, input_width = prev.shape[1], prev.shape[2]
        current.kernel_size = _pair(current.kernel_size)
        current.padding = _pair(current.padding)
        current.stride = _pair(current.stride)
        current.dilation = _pair(current.dilation)

        width = _size_after(input_height, current, 0)
        height = _size_after(input_width, current, 1)
        shape = (prev.shape[0], width, height)

        layer = PassThroughNodes(shape=shape)
        connection = topology.MCC_MaxPool2dConnection(
            source=prev,
            target=layer,
            kernel_size=current.kernel_size,
            stride=current.stride,
            padding=current.padding,
            dilation=current.dilation,
            decay=1,
        )

    elif isinstance(current, Permute):
        layer = PassThroughNodes(shape=_Permuted(current.dims).output_shape(prev.shape))

        connection = PermuteConnection(source=prev, target=layer, dims=current.dims)

    elif isinstance(current, nn.ConstantPad2d):
        if current.value != 0:
            raise NotImplementedError(
                f"ann_to_snn converts ConstantPad2d with the value 0, not {current.value}"
            )
        layer = PassThroughNodes(
            shape=_Padded(current.padding).output_shape(prev.shape)
        )

        connection = ConstantPad2dConnection(
            source=prev, target=layer, padding=current.padding
        )

    else:
        return None, None

    return layer, connection


def ann_to_snn(
    ann: Union[nn.Module, str],
    input_shape: Sequence[int],
    data: Optional[torch.Tensor] = None,
    percentile: float = 99.9,
    node_type: Optional[nodes.Nodes] = SubtractiveResetIFNodes,
    **kwargs,
) -> Network:
    # language=rst
    """
    Converts an artificial neural network (ANN) written as a
    ``torch.nn.Module`` into a near-equivalent spiking neural network.

    .. warning::
        When ``ann`` is a path, the file is loaded with :func:`torch.load`
        using ``weights_only=False``, which runs code stored in the file. Only
        pass a path to a file you created yourself or otherwise trust. Pass an
        already-loaded ``torch.nn.Module`` to avoid this.

    :param ann: Artificial neural network implemented in PyTorch. Accepts
        either ``torch.nn.Module`` or path to network saved using
        ``torch.save()``.
    :param input_shape: Shape of input data.
    :param data: Data to use to perform data-based weight normalization of
        shape ``[n_examples, ...]``.
    :param percentile: Percentile (in ``[0, 100]``) of activations to scale by
        in data-based normalization scheme.
    :param node_type: Class of ``Nodes`` to use in replacing
        ``torch.nn.Linear`` layers in original ANN.
    :return: Spiking neural network implemented in PyTorch.
    """
    if isinstance(ann, str):
        # weights_only=False is required to load a whole nn.Module. PyTorch 2.6
        # changed the default to True, which cannot read these files.
        ann = torch.load(ann, weights_only=False)
    else:
        ann = deepcopy(ann)

    assert isinstance(ann, nn.Module)

    if data is None:
        import warnings

        warnings.warn("Data is None. Weights will not be scaled.", RuntimeWarning)
    else:
        ann = data_based_normalization(
            ann=ann, data=data.detach(), percentile=percentile
        )

    snn = Network()

    input_layer = nodes.Input(shape=input_shape)
    snn.add_layer(input_layer, name="Input")

    children = list(_in_order(ann, repeats=False))

    i = 0
    prev = input_layer
    while i < len(children) - 1:
        current, nxt = children[i : i + 2]
        layer, connection = _ann_to_snn_helper(prev, current, node_type, **kwargs)

        i += 1

        if layer is None or connection is None:
            continue

        snn.add_layer(layer, name=str(i))
        snn.add_connection(connection)

        prev = layer

    current = children[-1]
    layer, connection = _ann_to_snn_helper(
        prev, current, node_type, last=True, **kwargs
    )

    i += 1

    if layer is not None or connection is not None:
        snn.add_layer(layer, name=str(i))
        snn.add_connection(connection)

    return snn
