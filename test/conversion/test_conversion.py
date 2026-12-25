import warnings

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from bindsnet.conversion import ann_to_snn, data_based_normalization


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


def main():
    test_conversion_1()
    test_conversion_2()


if __name__ == "__main__":
    main()
