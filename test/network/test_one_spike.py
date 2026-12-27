"""The ``one_spike`` draw of ``DiehlAndCookNodes``: its groups and what losing costs."""

import pytest
import torch

from bindsnet.network.nodes import DiehlAndCookNodes

THRESH, REST, RESET, REFRAC, PLUS = -52.0, -65.0, -60.0, 5, 0.05


def _layer(n, batch, **options):
    layer = DiehlAndCookNodes(n=n, traces=True, reset=RESET, **options)
    layer.compute_decays(1.0)
    layer.set_batch_size(batch)
    return layer


def _step(layer, crossing):
    # One step in which exactly the neurons in ``crossing`` reach the threshold.
    layer.forward(torch.where(crossing, 20.0, 1.0))


@pytest.mark.parametrize("groups", [1, 3, 4, 12])
def test_one_spike_per_group(groups):
    """
    Neuron i is in group i % groups. A group in which neurons reach the threshold has one
    spike, drawn among them, whatever the other groups do.

    Caught: neurons next to each other taken as a group (i // size); one draw per sample.
    """
    torch.manual_seed(0)
    n, batch = 12, 5
    seen = torch.zeros(n)
    for _ in range(300):
        crossing = torch.rand(batch, n) < 0.4
        layer = _layer(n, batch, one_spike_groups=groups)
        _step(layer, crossing)
        assert not (layer.s & ~crossing).any()
        for sample in range(batch):
            for group in range(groups):
                members = [i for i in range(n) if i % groups == group]
                wanted = int(crossing[sample, members].any())
                assert int(layer.s[sample, members].sum()) == wanted
        seen += layer.s.sum(0)
    # All neurons are alike, so they win equally often.
    assert seen.max() / seen.min() < 1.8


def test_groups_need_equal_sizes():
    """Caught: the check left out."""
    for groups in (5, 0, -1):
        with pytest.raises(ValueError, match="one_spike_groups"):
            DiehlAndCookNodes(n=12, one_spike_groups=groups)


@pytest.mark.parametrize("charge", [True, False])
@pytest.mark.parametrize("groups", [1, 2])
def test_what_a_neuron_pays_that_loses_the_draw(charge, groups):
    """
    With ``charge_losers=False`` it keeps its voltage and its threshold and is not
    refractory, as if it had not reached the threshold.

    Caught: the draw after the reset for ``charge_losers=False``; only the threshold spared.
    """
    torch.manual_seed(0)
    layer = _layer(6, 1, charge_losers=charge, one_spike_groups=groups)
    crossing = torch.tensor([[True, True, True, True, False, False]])
    _step(layer, crossing)
    won = layer.s.clone()
    assert int(won.sum()) == groups
    paid = crossing if charge else won
    unpaid = torch.where(crossing, REST + 20.0, REST + 1.0)
    assert torch.equal(layer.v, torch.where(paid, torch.tensor(RESET), unpaid))
    assert torch.equal(layer.refrac_count > 0, paid)
    assert torch.allclose(layer.theta, PLUS * paid[0].float())


def test_a_layer_saved_before_the_options_existed():
    """Caught: the two attributes set only in ``__init__``."""
    layer = _layer(6, 1)
    for name in ("one_spike_groups", "charge_losers"):
        layer.__dict__.pop(name)
    _step(layer, torch.ones(1, 6, dtype=torch.bool))
    assert int(layer.s.sum()) == 1
    assert (layer.v == RESET).all()
