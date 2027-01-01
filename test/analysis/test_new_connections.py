"""
The functions that draw or summarize connection weights, given a connection of an older
class and the one that its ``MCC_`` function returns, built from the same seed: the same
arrays, the same drawn image.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from bindsnet.analysis.pipeline_analysis import MatplotlibAnalyzer, TensorboardAnalyzer
from bindsnet.analysis.plotting import (
    plot_conv2d_weights,
    plot_local_connection_2d_weights,
    plot_locally_connected_weights,
    plot_weights,
)
from bindsnet.analysis.visualization import summary
from bindsnet.network import Network, topology
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.utils import (
    get_square_weights,
    reshape_conv2d_weights,
    reshape_local_connection_2d_weights,
    reshape_locally_connected_weights,
)

LOCAL = dict(kernel_size=3, stride=1, n_filters=4, wmin=0.0, wmax=1.0)


def pair(old: str, source, target, **kwargs):
    """The connection of the older class and of its function, and the layers of each."""
    built = []
    for name in (old, "MCC_" + old.replace("MaxPoo3d", "MaxPool3d")):
        torch.manual_seed(0)
        np.random.seed(0)
        a, b = Input(shape=source), LIFNodes(shape=target)
        built.append(getattr(topology, name)(a, b, **kwargs))
    return built


def drawn(im):
    """What an image shows: its array, colour limits and the lines on its axes."""
    lines = [(tuple(l.get_xdata()), tuple(l.get_ydata())) for l in im.axes.lines]
    array, limits = np.array(im.get_array()), im.get_clim()
    plt.close("all")
    return array, limits, lines


def same(old, new):
    np.testing.assert_array_equal(old[0], new[0])
    assert old[1:] == new[1:]


def test_dense_weights():
    """
    Caught: ``MCC_Connection`` draws its default weights as ``[target, source]`` and
    transposes them.
    """
    old, new = pair("Connection", [16], [9], wmin=0.0, wmax=1.0)
    same(drawn(plot_weights(old.w)), drawn(plot_weights(new.w)))
    assert torch.equal(get_square_weights(old.w, 3, 4), get_square_weights(new.w, 3, 4))


def test_convolution_weights():
    """
    Caught: ``MCC_Conv2dConnection`` draws its default weights with the two channel
    dimensions exchanged.
    """
    old, new = pair(
        "Conv2dConnection", [2, 6, 6], [4, 4, 4], kernel_size=3, wmin=0.0, wmax=1.0
    )
    assert torch.equal(reshape_conv2d_weights(old.w), reshape_conv2d_weights(new.w))
    same(drawn(plot_conv2d_weights(old.w)), drawn(plot_conv2d_weights(new.w)))

    analyzers = MatplotlibAnalyzer(), MatplotlibAnalyzer()
    images = []
    for analyzer, connection in zip(analyzers, (old, new)):
        analyzer.plot_conv2d_weights(connection.w)
        images.append(drawn(analyzer.plots["conv2d"]))
    same(*images)


def test_convolution_weights_to_tensorboard(tmp_path, monkeypatch):
    """
    Caught: ``MCC_Conv2dConnection`` draws its default weights with the two channel
    dimensions exchanged.
    """
    old, new = pair(
        "Conv2dConnection", [2, 6, 6], [4, 4, 4], kernel_size=3, wmin=0.0, wmax=1.0
    )
    analyzer, images = TensorboardAnalyzer(str(tmp_path)), []
    monkeypatch.setattr(
        analyzer.writer, "add_image", lambda tag, img, step: images.append(img)
    )
    analyzer.plot_conv2d_weights(old.w)
    analyzer.plot_conv2d_weights(new.w)
    analyzer.writer.close()
    assert torch.equal(*images)


def test_locally_connected_weights():
    """
    Caught: ``MCC_LocalConnection`` gives its ``locations`` as ``[locations, kernel]``.
    """
    old, new = pair("LocalConnection", [1, 6, 6], [4, 4, 4], **LOCAL)
    arguments = [
        (c.w, 4, 3, 4, sizes.locations, 6)
        for c, sizes in ((old, old), (new, new.topology))
    ]
    assert torch.equal(*(reshape_locally_connected_weights(*a) for a in arguments))
    same(*(drawn(plot_locally_connected_weights(*a)) for a in arguments))


@pytest.mark.parametrize("output_channel", [None, 2])
def test_local_connection_2d_weights(output_channel):
    """
    Caught: ``plot_local_connection_2d_weights`` reads ``n_filters`` from the connection
    and not from its ``topology``.
    """
    old, new = pair("LocalConnection2D", [2, 6, 6], [4, 4, 4], **LOCAL)
    images = [
        drawn(
            plot_local_connection_2d_weights(
                c, input_channel=1, output_channel=output_channel
            )
        )
        for c in (old, new)
    ]
    same(*images)

    slices = [c.w.view(2, 4, 4, 4, 3, 3)[1] for c in (old, new)]
    squares = [
        reshape_local_connection_2d_weights(x, 4, (3, 3), (4, 4), (6, 6))
        for x in slices
    ]
    assert torch.equal(*squares)


@pytest.mark.parametrize(
    "old_name, source, target, kwargs, synapses",
    [
        ("Connection", [16], [9], {}, 144),
        ("SparseConnection", [16], [9], {}, 144),
        ("MeanFieldConnection", [16], [9], {}, 1),
        ("Conv2dConnection", [2, 6, 6], [4, 4, 4], {"kernel_size": 3}, 72),
        ("LocalConnection2D", [2, 6, 6], [4, 4, 4], LOCAL, 1152),
        ("MaxPool2dConnection", [2, 6, 6], [2, 4, 4], {"kernel_size": 3}, 0),
    ],
)
def test_summary(old_name, source, target, kwargs, synapses):
    """
    Caught: ``summary`` reads ``w`` of a max pooling connection, which has none.
    """
    texts = []
    for connection in pair(old_name, source, target, **kwargs):
        network = Network()
        network.add_layer(connection.source, "A")
        network.add_layer(connection.target, "B")
        network.add_connection(connection, "A", "B")
        texts.append(summary(network))
    assert texts[0] == texts[1]
    assert f"Total synapses weights: {synapses:,} " in texts[0]
