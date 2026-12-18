import pytest
import torch

from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import Connection
from bindsnet.pipeline.environment_pipeline import EnvironmentPipeline

H = W = 6
OVERLAY = 3


def _pipeline():
    # Only the attributes ``step_`` reads; ``__init__`` needs a gym environment.
    torch.manual_seed(0)
    net = Network(dt=1.0)
    net.add_layer(Input(shape=[H, W]), "X")
    net.add_layer(LIFNodes(n=4), "out")
    net.add_connection(
        Connection(net.layers["X"], net.layers["out"], w=torch.rand(H * W, 4)),
        "X",
        "out",
    )
    p = EnvironmentPipeline.__new__(EnvironmentPipeline)
    p.network, p.inputs, p.time, p.output = net, ["X"], 2, None
    p.overlay_t, p.overlay_start = OVERLAY, True
    p.device = torch.device("cpu")
    p.overlay_time_effect = torch.tensor(
        [i / OVERLAY for i in range(1, OVERLAY + 1)], dtype=torch.float
    )
    p.encode_factor, p.encoding = 1.0, None
    return p


@pytest.mark.parametrize("dtype", [torch.uint8, torch.bool, torch.float32])
def test_overlay_of_spike_frames_stays_zero_one(dtype):
    """``overlay_input > 1`` with 0/1 frames (an Environment encoder returns uint8 or
    bool) builds the same 0/1 overlay as float frames. Before, uint8 frames gave 255
    (``0 - 1`` wraps around) and bool frames raised on subtraction."""
    torch.manual_seed(3)
    frames = [torch.bernoulli(0.5 * torch.ones(1, 1, H, W)) for _ in range(5)]
    buffers = {}
    for d in (dtype, torch.float32):
        p = _pipeline()
        for f in frames:
            p.step_((f.to(d), 0.0, False, {}))
        buffers[d] = p.overlay_buffer
    assert set(buffers[dtype].unique().tolist()) <= {0.0, 1.0}
    assert torch.equal(buffers[dtype], buffers[torch.float32])
