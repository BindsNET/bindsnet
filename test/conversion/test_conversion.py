import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from bindsnet.conversion import (
    ConstantPad2dConnection,
    PassThroughNodes,
    Permute,
    PermuteConnection,
    SubtractiveResetIFNodes,
    ann_to_snn,
    data_based_normalization,
)
from bindsnet.network import Network, topology
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class FullyConnectedNetwork(nn.Module):
    # language=rst
    """
    Simply fully-connected network implemented in PyTorch.
    """

    def __init__(self):
        super(FullyConnectedNetwork, self).__init__()

        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def test_conversion_1():
    ann = FullyConnectedNetwork()
    snn = ann_to_snn(ann, input_shape=(784,))


def test_conversion_2():
    data = torch.rand(784, 20)
    ann = FullyConnectedNetwork()
    snn = ann_to_snn(ann, data=data, input_shape=(784,))


def test_conversion_from_path(tmp_path):
    """
    ``ann_to_snn`` accepts a path to a saved network.

    Regression test: this path called ``torch.load`` without
    ``weights_only=False``, so it broke outright when PyTorch 2.6 changed that
    default to ``True``. Only the in-memory ``nn.Module`` form was tested, so
    the breakage went unnoticed.
    """
    ann = FullyConnectedNetwork()
    file_path = str(tmp_path / "ann.pt")
    torch.save(ann, file_path)

    snn = ann_to_snn(file_path, input_shape=(784,))

    assert snn is not None


def test_connections_carry_the_names_of_their_layers():
    """
    Regression test: the first connection was called ``("0", "1")`` although the input
    layer is called ``"Input"``, and after a skipped module (here ``nn.ReLU``) a source
    name was used that no layer has.

    Caught: the name of the source counted down from that of the target.
    """
    ann = nn.Sequential(
        nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 3)
    )
    with warnings.catch_warnings():
        # Only the warning about names: a layer that is silent for all of the random data
        # gives another one.
        warnings.simplefilter("error", FutureWarning)
        snn = ann_to_snn(nn.Sequential(ann), input_shape=(6,), data=torch.rand(20, 6))

    assert list(snn.layers) == ["Input", "1", "3", "5"]
    assert list(snn.connections) == [("Input", "1"), ("1", "3"), ("3", "5")]
    for (source, target), connection in snn.connections.items():
        assert snn.layers[source] is connection.source
        assert snn.layers[target] is connection.target


def test_data_based_normalization_from_path(tmp_path):
    """
    ``data_based_normalization`` accepts a path to a saved network. Same
    PyTorch 2.6 regression as ``test_conversion_from_path``.
    """
    ann = FullyConnectedNetwork()
    file_path = str(tmp_path / "ann.pt")
    torch.save(ann, file_path)

    normalized = data_based_normalization(file_path, data=torch.rand(20, 784))

    assert isinstance(normalized, nn.Module)


def test_a_silent_layer_is_not_divided_by_0():
    """A layer without activity on all of the data has nothing to be scaled by."""
    layers = [nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 4)]
    layers[2].bias.data.fill_(-1000.0)
    ann = nn.Sequential(nn.Sequential(*layers))
    data = torch.rand(20, 8)
    want = ann(data)
    first = layers[0].weight.clone()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = data_based_normalization(ann, data=data)
    assert all(p.isfinite().all() for p in got.parameters())
    assert not torch.equal(layers[0].weight, first)  # the others are scaled
    assert layers[1](layers[0](data)).max() < 1.1
    assert got(data).shape == want.shape and got(data).isfinite().all()


def _layers(kind, bias=True):
    if kind == "linear":
        return [nn.Linear(8, 6, bias), nn.ReLU(), nn.Linear(6, 5, bias), nn.ReLU()] + [
            nn.Linear(5, 4, bias)
        ]
    return [nn.Conv2d(1, 3, 3, bias=bias), nn.ReLU(), nn.MaxPool2d(2)] + [
        nn.Linear(27, 4, bias)
    ]


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("relu_at_the_end", [True, False])
@pytest.mark.parametrize("kind", ["linear", "conv"])
@torch.no_grad()
def test_a_plain_list_is_normalized(kind, relu_at_the_end, bias):
    """
    Every layer of a plain ``Sequential`` gets a largest output of 1, and the list gives
    what it gave, divided by one number.

    Caught: no factor of the layer before; the bias divided twice; the last layer left out.
    """
    torch.manual_seed(0)
    layers = _layers(kind, bias) + [nn.ReLU()] * relu_at_the_end
    ann = nn.Sequential(*layers).double()
    data = torch.rand(300, *((8,) if kind == "linear" else (1, 8, 8))).double()

    def outputs():
        x, seen = data, []
        for module in layers:
            x = module(x.flatten(1) if isinstance(module, nn.Linear) else x)
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                seen.append(x)
        return seen, x

    _, want = outputs()
    got = data_based_normalization(ann, data=data)
    assert got is ann
    seen, end = outputs()
    for x in seen:
        largest = np.percentile(x.clamp(min=0), 99.9)
        assert largest == pytest.approx(1.0) or largest == 0
    factor = np.percentile(want.clamp(min=0), 99.9) or 1.0
    assert torch.allclose(end * factor, want)


NESTED = {
    "one inner list": lambda a, b, c, d, e: [nn.Sequential(a, b, c, d, e)],
    "two inner lists": lambda a, b, c, d, e: [
        nn.Sequential(a, b),
        nn.Sequential(c, d, e),
    ],
    "layers after a list": lambda a, b, c, d, e: [nn.Sequential(a, b), c, d, e],
    "three levels": lambda a, b, c, d, e: [a, nn.Sequential(nn.Sequential(b, c), d), e],
}


@pytest.mark.parametrize("relu_at_the_end", [True, False])
@pytest.mark.parametrize("form", list(NESTED))
def test_nested_lists_are_read_as_one(form, relu_at_the_end):
    """
    Lists in lists give the weights, layers and connections of the plain list, which
    ``test_a_plain_list_is_normalized`` checks.

    Caught: only one level read, by the normalization or by the conversion; an inner list
    that starts from the data again.
    """
    results, data = [], torch.rand(200, 8)
    for nest in (lambda *layers: layers, NESTED[form]):
        torch.manual_seed(0)
        layers = _layers("linear")
        if relu_at_the_end:
            layers = [*layers[:3], nn.Linear(5, 4), nn.ReLU()]
        ann = nn.Sequential(*nest(*layers))
        snn = ann_to_snn(ann, input_shape=(8,), data=data)
        got = data_based_normalization(ann, data=data)
        results.append((list(got.parameters()), snn))
    (plain, one), (nested, other) = results
    assert len(plain) == len(nested) >= 4
    assert all(torch.equal(a, b) for a, b in zip(plain, nested))
    assert list(one.layers) == list(other.layers)
    assert len(one.connections) == len(plain) // 2
    for name, connection in one.connections.items():
        assert torch.equal(connection.w, other.connections[name].w)


@torch.no_grad()
def test_a_module_that_applies_relu_itself_is_normalized():
    """``FullyConnectedNetwork`` shows no ReLU. Caught: outputs below 0 passed on."""
    torch.manual_seed(0)
    ann = FullyConnectedNetwork()
    data = torch.rand(50, 784)
    want = ann(data)
    got = data_based_normalization(ann, data=data)
    x = F.relu(got.fc1(data))
    assert np.percentile(x, 99.9) == pytest.approx(1.0, abs=1e-4)
    assert np.percentile(F.relu(got.fc2(x)), 99.9) == pytest.approx(1.0, abs=1e-4)
    ratio = (want / got(data)).flatten()
    assert torch.allclose(ratio, ratio[:1].expand_as(ratio), rtol=1e-2)


def _if(last=False, **size):
    return SubtractiveResetIFNodes(reset=0, thresh=1, refrac=0, sum_input=last, **size)


def _as_before(ann):
    # The network that ``ann_to_snn`` built of ``ann`` from the older classes.
    conv, pool, linear = ann[0], ann[2], ann[3]
    snn = Network()
    x = snn.add_layer(Input(shape=(2, 10, 10)), name="Input")
    a = snn.add_layer(_if(shape=(3, 8, 8)), name="1")
    b = snn.add_layer(PassThroughNodes(shape=(3, 4, 4)), name="3")
    c = snn.add_layer(_if(n=5, last=True), name="4")
    snn.add_connection(
        topology.Conv2dConnection(x, a, kernel_size=3, w=conv.weight, b=conv.bias)
    )
    snn.add_connection(
        topology.MaxPool2dConnection(
            a, b, kernel_size=pool.kernel_size, stride=2, padding=1, decay=1
        )
    )
    snn.add_connection(
        topology.Connection(b, c, w=linear.weight.t(), b=linear.bias.clone())
    )
    return snn


def _spikes(snn, batches, shape, device, one_step=False):
    # Spikes and voltages of every layer at every step, sample after sample.
    for name, layer in snn.layers.items():
        variables = ["s", "v"] if isinstance(layer, SubtractiveResetIFNodes) else ["s"]
        snn.add_monitor(Monitor(layer, variables, time=None, device=device), name)
    draw = torch.Generator().manual_seed(1)
    seen = []
    for batch in batches:
        snn.reset_state_variables()
        x = (torch.rand(30, batch, *shape, generator=draw) < 0.4).float()
        snn.run(inputs={"Input": x.to(device)}, time=30, one_step=one_step)
        for monitor in snn.monitors.values():
            seen += [monitor.get(v).clone() for v in monitor.state_vars]
            monitor.reset_state_variables()
    return seen


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_conversion_gives_the_spikes_of_the_older_classes(device):
    """
    Also from a ``state_dict`` of the network with the older classes.

    Caught: ``padding`` of the pooling not passed on; the bias left out.
    """
    torch.manual_seed(0)
    ann = nn.Sequential(
        nn.Conv2d(2, 3, 3), nn.ReLU(), nn.MaxPool2d(3, 2, 1), nn.Linear(48, 5)
    ).to(device)
    ann[0].weight.abs_(), ann[3].weight.abs_()  # so that every layer fires
    old = _as_before(ann).to(device)
    new = ann_to_snn(ann, input_shape=(2, 10, 10)).to(device)
    old_state = {k: v.clone() for k, v in old.state_dict().items()}
    want = _spikes(old, [1, 4, 1], (2, 10, 10), device)
    got = _spikes(new, [1, 4, 1], (2, 10, 10), device)
    assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))
    assert want[-2].sum() > 0  # the last layer fired

    torch.manual_seed(1)
    other = ann_to_snn(
        nn.Sequential(
            nn.Conv2d(2, 3, 3), nn.ReLU(), nn.MaxPool2d(3, 2, 1), nn.Linear(48, 5)
        ),
        input_shape=(2, 10, 10),
    )
    other.load_state_dict(old_state)
    got = _spikes(other.to(device), [1, 4, 1], (2, 10, 10), device)
    assert all(torch.equal(a, b) for a, b in zip(want, got, strict=True))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "dims", [(0, 2, 3, 1), (0, 3, 1, 2), (0, -1, -2, -3), (0, 1, 2, 3)]
)
def test_permute_connection_permutes(dims, device):
    """Caught: the batch dimension left out of ``dims``; a result that is a view."""
    x = torch.rand(3, 2, 4, 5, device=device) < 0.5
    source = Input(shape=(2, 4, 5))
    target = PassThroughNodes(shape=x.permute(dims).shape[1:])
    connection = PermuteConnection(source, target, dims)
    out = connection.compute(x)
    assert torch.equal(out, x.permute(dims).float()) and out.is_contiguous()
    connection.update(learning=True)
    connection.normalize()
    connection.reset_state_variables()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("padding", [(1, 1, 1, 1), (2, 0, 1, 3), (0, 3, 0, 0)])
def test_constant_pad_connection_pads(padding, device):
    """Caught: the padding of height and width exchanged; the padding left out."""
    x = torch.rand(3, 2, 4, 5, device=device) < 0.5
    want = nn.ConstantPad2d(padding, 0)(x.float())
    connection = ConstantPad2dConnection(
        Input(shape=(2, 4, 5)), PassThroughNodes(shape=want.shape[1:]), padding
    )
    assert torch.equal(connection.compute(x), want)


def test_weightless_connections_refuse_what_does_not_fit():
    """Caught: the size of the target layer not checked; ``dims`` not checked."""
    source = Input(shape=(2, 4, 5))
    with pytest.raises(ValueError, match="target layer"):
        ConstantPad2dConnection(source, PassThroughNodes(shape=(2, 4, 5)), (1, 1, 0, 0))
    for dims in [(1, 0, 2, 3), (2, 0, 1), (0, 1, 1, 2)]:
        with pytest.raises(ValueError, match="batch kept first"):
            PermuteConnection(source, PassThroughNodes(shape=(2, 4, 5)), dims)
    with pytest.raises(NotImplementedError, match="value 0"):
        ann = nn.Sequential(nn.ConstantPad2d(1, 0.5), nn.Conv2d(1, 2, 3))
        ann_to_snn(ann, input_shape=(1, 5, 5))


def _eighths(module):
    # Weights whose sums are exact in every order, large enough to fire.
    for p in module.parameters():
        p.data = torch.randint(-2, 5, p.shape, generator=EIGHTHS).float() / 8
    return module


EIGHTHS = torch.Generator()


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_converted_padding_equals_padding_of_the_convolution(device):
    """
    ``ConstantPad2d`` before a convolution, uneven on the two dimensions, gives the
    spikes of the same convolution with its own padding.

    Caught: height and width of the padded layer exchanged.
    """
    conv = _eighths(nn.Conv2d(1, 2, 3, padding=(2, 1)))
    plain = nn.Conv2d(1, 2, 3)
    plain.load_state_dict(conv.state_dict())
    padded = ann_to_snn(
        nn.Sequential(nn.ConstantPad2d((1, 1, 2, 2), 0), plain), input_shape=(1, 5, 6)
    )
    direct = ann_to_snn(nn.Sequential(conv), input_shape=(1, 5, 6))
    a = _spikes(padded.to(device), [1, 3], (1, 5, 6), device, one_step=True)
    b = _spikes(direct.to(device), [1, 3], (1, 5, 6), device, one_step=True)
    # Without the padded layer: the input and the convolution of each sample.
    for i in range(2):
        first, last = a[4 * i : 4 * i + 1], a[4 * i + 2 : 4 * i + 4]
        assert all(map(torch.equal, first + last, b[3 * i : 3 * i + 3]))
    assert b[-2].sum() > 0


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_converted_permute_equals_permuted_weights(device):
    """
    A ``Permute`` between a convolution and a linear layer gives the spikes of the
    linear layer with its weights in the other order.

    Caught: the permuted layer built with another shape; ``dims`` not applied.
    """
    conv, linear = _eighths(nn.Conv2d(1, 3, 3)), _eighths(nn.Linear(36, 4))
    plain = nn.Linear(36, 4)
    plain.weight.data = linear.weight.view(4, 3, 4, 3).permute(0, 3, 1, 2).flatten(1)
    plain.bias.data = linear.bias.clone()
    x = torch.rand(2, 1, 6, 5)
    ann = nn.Sequential(conv, Permute((0, 2, 3, 1)), linear)
    same = nn.Sequential(conv, nn.Flatten(), plain)
    with torch.no_grad():
        want = ann[2](ann[1](ann[0](x)).flatten(1))
    assert torch.allclose(want, plain(conv(x).flatten(1)))  # the reference is right
    a = ann_to_snn(ann, input_shape=(1, 6, 5)).to(device)
    b = ann_to_snn(same, input_shape=(1, 6, 5)).to(device)
    a = _spikes(a, [1, 3], (1, 6, 5), device, one_step=True)
    b = _spikes(b, [1, 3], (1, 6, 5), device, one_step=True)
    # Each sample: the input, the convolution (spikes and voltages), then in ``a`` the
    # permuted layer, then the output (spikes and voltages).
    assert len(a) == 12 and len(b) == 10
    for i in range(2):
        assert all(map(torch.equal, a[6 * i : 6 * i + 3], b[5 * i : 5 * i + 3]))
        assert all(map(torch.equal, a[6 * i + 4 : 6 * i + 6], b[5 * i + 3 : 5 * i + 5]))
    assert a[-2].sum() > 0


@pytest.mark.parametrize(
    "layers",
    [
        [nn.Conv2d(1, 3, 3, bias=False), nn.Linear(90, 4)],
        [nn.Conv2d(1, 3, 3, dilation=2), nn.Linear(36, 4)],
        [nn.MaxPool2d(2, 2, dilation=2), nn.Linear(9, 4)],
    ],
    ids=["no bias", "dilated convolution", "dilated pooling"],
)
def test_conversion_runs_where_the_sizes_were_wrong(layers):
    """
    Caught: a missing bias with one number per column; the dilation not counted in the
    size of a layer.
    """
    ann = nn.Sequential(*layers)
    snn = ann_to_snn(ann, input_shape=(1, 8, 7))
    snn.run(inputs={"Input": torch.ones(3, 2, 1, 8, 7)}, time=3)
    with torch.no_grad():
        assert snn.layers["1"].shape == ann[0](torch.zeros(1, 1, 8, 7)).shape[1:]


def main():
    test_conversion_1()
    test_conversion_2()


if __name__ == "__main__":
    main()
