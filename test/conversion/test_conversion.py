import warnings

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


def main():
    test_conversion_1()
    test_conversion_2()


if __name__ == "__main__":
    main()
