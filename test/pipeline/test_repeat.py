"""
Showing an example again, stronger, until the layer fires: Diehl & Cook (2015), Sect. 2.5.
"""

import pytest
import torch

from bindsnet.encoding import poisson
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MulticompartmentConnection
from bindsnet.network.topology_features import Weight
from bindsnet.pipeline import run_until_spikes

TIME, DT = 40, 0.5
STEPS = int(TIME / DT)


def build(batch_size=1, time=STEPS, dt=DT, sparse=False):
    network = Network(dt=dt, batch_size=batch_size)
    network.add_layer(Input(shape=(1, 2, 3)), "X")
    network.add_layer(LIFNodes(shape=(2,), thresh=-60.0), "Y")
    weight = Weight("weight", value=torch.full((6, 2), 1.5))
    network.add_connection(
        MulticompartmentConnection(
            network.layers["X"], network.layers["Y"], device="cpu", pipeline=[weight]
        ),
        "X",
        "Y",
    )
    monitors = {}
    for layer in "XY":
        monitors[layer] = Monitor(
            network.layers[layer],
            ["s"],
            time=time,
            batch_size=batch_size,
            sparse=sparse,
        )
        network.add_monitor(monitors[layer], layer)
    return network, monitors


def slow(rates, min_spikes, stronger, max_repeats):
    # The rule by hand, for one example at a time.
    network, monitors = build()
    for again in range(max_repeats + 1):
        network.reset_state_variables()
        shown = (rates * (1 + stronger * again)).clamp(max=1000 / DT)
        train = poisson(shown, time=TIME, dt=DT, spike_dtype=torch.bool)
        network.run({"X": train}, time=TIME)
        out = monitors["Y"].get("s")
        if out.sum() >= min_spikes:
            break
    return out, again


@pytest.mark.parametrize("stronger, max_repeats", [(0.5, 19), (1.0, 3)])
def test_one_example_is_the_rule_by_hand(stronger, max_repeats):
    """Fails if the rate grows from the last rate (1.5, 2.25) and not by equal steps."""
    seen = set()
    for seed, rate in enumerate([5.0, 20.0, 60.0, 400.0]):
        rates = torch.full((1, 1, 2, 3), rate)
        torch.manual_seed(seed)
        expected, again = slow(rates, 5, stronger, max_repeats)
        network, monitors = build()
        torch.manual_seed(seed)
        found, repeats = run_until_spikes(
            network,
            rates,
            TIME,
            monitors["Y"],
            min_spikes=5,
            stronger=stronger,
            max_repeats=max_repeats,
        )
        assert torch.equal(found, expected)
        assert repeats.tolist() == [again]
        seen.add(again)
    assert 0 in seen and len(seen) > 2


def test_in_a_batch_only_weak_examples_are_shown_again():
    """Fails if an example that fired is shown again, or its first spikes are lost."""
    network, monitors = build(batch_size=3)
    rates = torch.tensor([400.0, 0.0, 30.0]).view(3, 1, 1, 1).expand(3, 1, 2, 3)

    shown = []
    run = network.run
    network.run = lambda inputs, **k: (shown.append(inputs["X"]), run(inputs, **k))
    torch.manual_seed(0)
    spikes, repeats = run_until_spikes(
        network, rates, TIME, monitors["Y"], min_spikes=5, stronger=0.5, max_repeats=6
    )

    assert spikes.shape == (STEPS, 3, 2) and len(shown) == 7
    assert repeats[0] == 0 and repeats[1] == 6 and 0 < repeats[2] < 6
    counts = spikes.sum((0, 2))
    assert counts[0] >= 5 and counts[1] == 0 and counts[2] >= 5
    for again, train in enumerate(shown):
        assert train[:, 0].any() == (again == 0)
        assert train[:, 2].any() == (again <= repeats[2])


def test_the_rate_stops_at_one_spike_per_step():
    """Fails without the upper limit: the encoder refuses a rate above 1000 / dt."""
    torch.manual_seed(0)
    network, monitors = build()
    rates = torch.full((1, 1, 2, 3), 1500.0)
    _, repeats = run_until_spikes(
        network,
        rates,
        TIME,
        monitors["Y"],
        min_spikes=10**6,
        stronger=1.0,
        max_repeats=2,
    )
    assert repeats.tolist() == [2]
    assert monitors["X"].get("s").all()


def test_a_monitor_that_keeps_everything():
    """Fails if spikes of an earlier run, still in the monitor, are counted."""
    network, monitors = build(time=None)
    strong = torch.full((1, 1, 2, 3), 400.0)
    train = poisson(strong, time=TIME, dt=DT, spike_dtype=torch.bool)
    network.run({"X": train}, time=TIME)
    spikes, repeats = run_until_spikes(
        network,
        0 * strong,
        TIME,
        monitors["Y"],
        min_spikes=5,
        stronger=1.0,
        max_repeats=1,
    )
    assert spikes.shape[0] == STEPS and repeats.tolist() == [1]


def test_a_monitor_that_is_too_short_stops():
    """Fails if the spikes of a part of the run are taken for all."""
    network, monitors = build(time=STEPS - 1)
    with pytest.raises(ValueError, match="monitor"):
        run_until_spikes(
            network,
            torch.zeros(1, 1, 2, 3),
            TIME,
            monitors["Y"],
            min_spikes=5,
            stronger=1.0,
            max_repeats=1,
        )


def test_exactly_enough_spikes_is_enough():
    """Fails with ``<=``: an example with ``min_spikes`` spikes is not shown again."""
    rates = torch.full((1, 1, 2, 3), 400.0)
    torch.manual_seed(0)
    train = poisson(rates, time=TIME, dt=DT, spike_dtype=torch.bool)
    network, monitors = build()
    network.run({"X": train}, time=TIME)
    enough = int(monitors["Y"].get("s").sum())
    assert enough > 0
    for min_spikes, expected in ((enough, 0), (enough + 1, 1)):
        network, monitors = build()
        torch.manual_seed(0)
        _, repeats = run_until_spikes(
            network,
            rates,
            TIME,
            monitors["Y"],
            min_spikes=min_spikes,
            stronger=0.0,
            max_repeats=1,
        )
        assert repeats.tolist() == [expected]


SETTINGS = dict(min_spikes=5, stronger=1.0, max_repeats=2)


@pytest.mark.parametrize("dt", [0.024, 0.875, 3.5])
def test_the_highest_rate_is_never_refused(dt):
    """Fails with the limit 1000 / dt: rounded, it is above what the encoder takes."""
    network, monitors = build(time=None, dt=dt)
    rates = torch.full((1, 1, 2, 3), 900 / dt)
    settings = dict(SETTINGS, min_spikes=10**6)
    _, repeats = run_until_spikes(network, rates, 10 * dt, monitors["Y"], **settings)
    assert repeats.tolist() == [2]


@pytest.mark.parametrize("time", [STEPS, None])
def test_a_sparse_monitor(time):
    """Fails if the steps are cut out before the record is made dense."""
    answers = []
    for sparse in (False, True):
        network, monitors = build(time=time, sparse=sparse)
        torch.manual_seed(1)
        rates = torch.full((1, 1, 2, 3), 20.0)
        answers.append(
            run_until_spikes(network, rates, TIME, monitors["Y"], **SETTINGS)
        )
    (dense, again), (sparse, sparse_again) = answers
    assert torch.equal(dense, sparse) and torch.equal(again, sparse_again)
    assert dense.any() and again > 0


def test_the_first_showing_goes_on_from_the_state_of_the_network():
    """Fails with a reset before the first showing."""
    network, monitors = build()
    network.layers["Y"].v += 2.0
    before = network.layers["Y"].v.clone()
    seen = []
    run = network.run
    network.run = lambda *a, **k: (
        seen.append(network.layers["Y"].v.clone()),
        run(*a, **k),
    )
    run_until_spikes(network, torch.zeros(1, 1, 2, 3), TIME, monitors["Y"], **SETTINGS)
    assert torch.equal(seen[0], before) and not torch.equal(seen[1], before)


def test_further_arguments_and_the_name_of_the_input():
    """Fails if ``kwargs`` or ``input_layer`` is dropped."""
    network = Network(dt=DT)
    network.add_layer(Input(shape=(2,)), "eye")
    network.add_layer(LIFNodes(shape=(2,)), "Y")
    monitor = Monitor(network.layers["Y"], ["s"], time=STEPS)
    network.add_monitor(monitor, "Y")
    eye = Monitor(network.layers["eye"], ["s"], time=STEPS)
    network.add_monitor(eye, "eye")
    spikes, repeats = run_until_spikes(
        network,
        torch.full((1, 2), 400.0),
        TIME,
        monitor,
        input_layer="eye",
        clamp={"Y": torch.tensor([True, False])},
        **SETTINGS,
    )
    assert spikes[:, 0, 0].all() and not spikes[:, 0, 1].any()
    assert repeats.tolist() == [0]
    assert eye.get("s").any()


def test_wrong_arguments_stop():
    """Fails if a negative limit, or rates without a batch, are taken."""
    network, monitors = build()
    with pytest.raises(ValueError, match="max_repeats"):
        run_until_spikes(
            network,
            torch.zeros(1, 1, 2, 3),
            TIME,
            monitors["Y"],
            **dict(SETTINGS, max_repeats=-1),
        )
    with pytest.raises(ValueError, match="shape"):
        run_until_spikes(network, torch.zeros(1, 2, 3), TIME, monitors["Y"], **SETTINGS)
