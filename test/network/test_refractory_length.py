"""The pause after a spike lasts ``refrac``: the smallest whole number of steps that covers it.

The layers subtract ``dt`` from a counter at every step. ``dt`` = 0.1 is not exact in binary,
so a rest of about 1e-7 could stay above zero and the pause was one step too long (5 ms at
0.1 ms: 51 steps). The expected number comes from exact fractions, not from the library.

Caught: ``_REFRAC_TOL = 0`` (one step too long), ``_REFRAC_TOL = 0.5`` (5 ms at 2 ms and
2.25 ms at 1 ms one step too short), the tolerance not scaled by ``dt``, and any one of the
layers compared with 0 again.
"""

import math
import pickle
from fractions import Fraction

import pytest
import torch

from bindsnet.conversion.nodes import SubtractiveResetIFNodes
from bindsnet.network.nodes import (
    AdaptiveLIFNodes,
    BoostedLIFNodes,
    ConductanceNodes,
    CurrentLIFNodes,
    DiehlAndCookNodes,
    IFNodes,
    LIFNodes,
    SRM0Nodes,
)

LAYERS = {
    IFNodes: {},
    LIFNodes: {},
    BoostedLIFNodes: {},
    CurrentLIFNodes: {},
    AdaptiveLIFNodes: {"theta_plus": 0.0},
    DiehlAndCookNodes: {"theta_plus": 0.0, "one_spike": False},
    ConductanceNodes: {"theta_plus": 0.0, "one_spike": False},
    SRM0Nodes: {"d_thresh": 0.01},  # without this it also fires by chance in the pause
    SubtractiveResetIFNodes: {},
}
# As text, so that the fraction is exact. Rows 1 to 4 and 7 were one step too long in
# single precision, the fifth in double; the last two are no multiple of the step.
PAUSES = [
    ("5", "0.1"),
    ("3", "0.05"),
    ("30", "0.025"),
    ("1", "0.01"),
    ("10", "0.1"),
    ("2", "0.1"),
    ("5", "0.2"),
    ("5", "0.25"),
    ("5", "0.5"),
    ("5", "1"),
    ("2", "1"),
    ("5", "2"),
    ("2.25", "1"),
]


def paused_steps(kind, refrac, dt):
    """Steps between two spikes of a neuron with a very strong constant input."""
    layer = kind(n=2, refrac=float(refrac), **LAYERS[kind])
    layer.compute_decays(float(dt))
    layer.set_batch_size(1)
    if kind is SubtractiveResetIFNodes:
        layer.thresh.fill_(1.0)  # it only subtracts the threshold: one input, one spike
        x = torch.tensor([[1.0, 0.0]])
        layer.v.zero_()
    else:
        x = torch.tensor([[1e5, 0.0]])
    spikes = []
    for t in range(2 * math.ceil(Fraction(refrac) / Fraction(dt)) + 10):
        layer.forward(x.clone())
        assert not layer.s[0, 1]
        if layer.s[0, 0]:
            spikes.append(t)
        if len(spikes) == 2:
            return spikes[1] - spikes[0] - 1
    raise AssertionError(f"{len(spikes)} spikes")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("refrac, dt", PAUSES)
@pytest.mark.parametrize("kind", LAYERS, ids=lambda k: k.__name__)
def test_pause_is_exact(kind, refrac, dt, dtype):
    want = math.ceil(Fraction(refrac) / Fraction(dt))
    if kind is CurrentLIFNodes:
        want -= 1  # it counts down before it takes its input
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)  # before the layer is built: it makes its own ``dt``
    try:
        assert paused_steps(kind, refrac, dt) == want
    finally:
        torch.set_default_dtype(before)


def test_layer_saved_before_the_repair():
    """A layer from an older file has no ``_refrac_rest`` and gets it when it is loaded.

    Caught: no ``__setstate__`` (51 steps)."""
    layer = LIFNodes(n=1, refrac=5.0)
    layer.compute_decays(0.1)
    layer.set_batch_size(1)
    del layer.__dict__["_refrac_rest"]
    layer = pickle.loads(pickle.dumps(layer))
    spikes = []
    for t in range(60):
        layer.forward(torch.full((1, 1), 1e5))
        spikes += [t] * int(layer.s)
    assert spikes[:2] == [0, 51]
