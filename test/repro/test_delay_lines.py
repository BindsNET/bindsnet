"""The example ``examples/delay_lines/delay_lines.py``: its wiring does what its text says."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from bindsnet.learning.MCC_learning import DiehlAndCook
from bindsnet.models import DiehlAndCook2015

FILE = (
    Path(__file__).resolve().parents[2] / "examples" / "delay_lines" / "delay_lines.py"
)
_spec = importlib.util.spec_from_file_location("delay_lines_example", FILE)
example = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(example)

INPUTS = {"shd": 700, "mnist": 784}
CASES = [(data, name) for data in example.DESIGNS for name in example.DESIGNS[data]]


def _small(data, name, **changes):
    # Fewer neurons for speed: the same number in every group.
    design = {**example.DESIGNS[data][name], **changes}
    return {**design, "n": 4 * design["groups"] if design["groups"] > 1 else 40}


def _wire(design, data, seed=0):
    return example.wire(design, INPUTS[data], torch.Generator().manual_seed(seed))


def _spikes(data, steps=80, rate=0.05, seed=1):
    draw = torch.Generator().manual_seed(seed)
    return torch.rand(steps, INPUTS[data], generator=draw) < rate


def _raster(network, design, spikes):
    """The spikes ``[steps, neurons]``, not only their number."""
    x = example.prepare(spikes, design)[:, None]
    x = torch.cat([x, x.new_zeros(int(max(design["delays"])) + 10, *x.shape[1:])])
    network.run({"X": x}, time=len(x))
    raster = network.monitors["spikes"].get("s").flatten(1)
    network.reset_state_variables()
    return raster


@pytest.mark.parametrize("data, name", CASES)
def test_sum_of_the_input_weights(data, name):
    """
    Every neuron has the same sum of input weights, none negative or above 1. Only one that
    listens to one or two delays may have less: its few inputs are at 1 already.

    Caught: the loop of ``wire`` run once in place of 100 times.
    """
    design = example.DESIGNS[data][name]
    w = _wire(design, data)["input"]
    assert w.min() >= 0 and w.max() <= 1
    full = torch.isclose(w.sum(0), torch.tensor(design["norm"]), rtol=1e-4)
    if (data, name) == ("shd", "example"):
        delays = w.view(8, 70, 400).any(1).sum(0)
        assert (w.sum(0) <= design["norm"] * (1 + 1e-4)).all()
        assert (delays[~full] <= 2).all() and full.float().mean() > 0.9
    else:
        assert full.all()


def test_patches():
    """
    A group hears nothing 2.5 widths away from its centre or farther, and its neurons share
    the patch; every neuron listens to at least one delay, and not all to all of them.

    Caught: ``~closed`` left out of the product.
    """
    design = example.DESIGNS["shd"]["example"]
    wiring = _wire(design, "shd")
    assert not wiring["input"][wiring["closed"]].any()
    centre = (torch.arange(400) % 5 + 0.5) * 140
    channel = (torch.arange(70) * 10 + 4.5).repeat(8)
    far = (channel[:, None] - centre).abs() >= 150
    assert torch.equal(wiring["closed"], far)
    delays = wiring["input"].view(8, 70, 400).any(1).sum(0)
    assert delays.min() >= 1 and delays.max() <= 8 and 3 < delays.float().mean() < 5

    design = example.DESIGNS["mnist"]["example"]
    closed = _wire(design, "mnist")["closed"].view(28, 28, 400)
    # Group 7 of 25 is in row 1 and column 2 of the square: its centre is (10, 14).
    row, column = torch.meshgrid(torch.arange(28), torch.arange(28), indexing="ij")
    far = (row - 10) ** 2 + (column - 14) ** 2 >= 6.25**2
    assert torch.equal(closed[..., 7], far) and torch.equal(closed[..., 32], far)


def test_same_wiring_from_the_same_seed():
    """
    Caught: ``generator`` left out of one ``torch.rand``.
    """
    design = example.DESIGNS["shd"]["example"]
    a, b, other = (_wire(design, "shd", seed) for seed in (3, 3, 4))
    for key in a:
        assert torch.equal(a[key], b[key]), key
    assert not torch.equal(a["input"], other["input"])
    assert not torch.equal(a["recurrent"], other["recurrent"])


@pytest.mark.parametrize("learns", [False, True])
def test_delays_are_copies_that_come_later(learns):
    """
    The network with ``Delay`` spikes at the same steps, and learns the same weights, as one
    without it whose input was shifted by hand.

    Caught: ``repeat_interleave`` for ``repeat`` in ``prepare``; delays in reverse order.
    """
    design = _small("shd", "example", rate=0.01)
    wiring = _wire(design, "shd")
    late = example.build(design, wiring, learns)
    # The builder leaves the feature out when there is one delay.
    by_hand = example.build({**design, "delays": [0.0]}, wiring, learns)
    spikes = _spikes("shd")
    x = example.prepare(spikes, design)
    x = torch.cat([x, x.new_zeros(220, x.shape[1])])
    shifted = torch.zeros_like(x)
    for k in range(8):
        part = slice(70 * k, 70 * (k + 1))
        shifted[30 * k :, part] = x[: len(x) - 30 * k, part]
    late.run({"X": x[:, None]}, time=len(x))
    by_hand.run({"X": shifted[:, None]}, time=len(x))
    a, b = (net.monitors["spikes"].get("s") for net in (late, by_hand))
    assert a.any() and torch.equal(a, b)
    w = example.input_weights(late)
    assert torch.equal(w, example.input_weights(by_hand))
    # Scaling to ``norm`` alone moves weights by rounding only.
    assert ((w - wiring["input"]).abs().max() > 1e-3) == learns


@pytest.mark.parametrize("data", ["shd", "mnist"])
def test_groups(data):
    """
    A neuron inhibits the others of its group and nobody else, and not itself. On digits a
    group has one spike per step at most, while two groups may spike in the same step.

    Caught: ``==`` replaced by ``>=`` in ``rivals``; ``one_spike_groups`` left out.
    """
    design = _small(data, "example")
    network = example.build(design, _wire(design, data), learns=False)
    n, groups = design["n"], design["groups"]
    w = network.connections["Ai", "Ae"].pipeline[0].value
    for i in range(n):
        rivals = [j for j in range(n) if j % groups == i % groups and j != i]
        assert (w[i, rivals] == -30).all() and w[i].sum() == -30 * len(rivals)
    if data == "mnist":
        raster = _raster(network, design, _spikes(data, steps=250, rate=0.1))
        per_group = raster.view(len(raster), -1, groups).sum(1)
        assert per_group.max() == 1 and per_group.sum(1).max() > 1


@pytest.mark.parametrize("data", ["shd", "mnist"])
def test_learning_stays_in_the_patch(data):
    """
    Learning changes weights, keeps their sum, and gives none to a closed input.

    Caught: ``mask`` left out; ``nu`` with a second rate of 0.
    """
    design = _small(data, "example", rate=0.01)
    wiring = _wire(design, data)
    examples = [_spikes(data, seed=k) for k in range(3)]
    learned = example.learn(design, wiring, examples, range(3))
    w = learned["input"]
    assert (w - wiring["input"]).abs().max() > 1e-3
    assert not w[wiring["closed"]].any()
    norm = torch.full((design["n"],), design["norm"])
    torch.testing.assert_close(w.sum(0), norm, rtol=1e-4, atol=0)


@pytest.mark.parametrize("data", ["shd", "mnist"])
def test_usual_network_is_the_model(data):
    """
    The usual network is ``DiehlAndCook2015`` with the constants of the design: the same
    spikes and the same learned weights.

    Caught: ``reset=-65.0`` for the excitatory neurons.
    """
    design = _small(data, "usual")
    wiring = _wire(design, data)
    model = DiehlAndCook2015(
        n_inpt=INPUTS[data],
        n_neurons=design["n"],
        exc=22.5,
        inh=design["inh"],
        nu=(0.0, design["rate"]),
        norm=design["norm"],
        theta_plus=design["theta_plus"],
        learning_rule=DiehlAndCook,
        learning_rule_kwargs={"x_tar": design["x_tar"]},
    )
    example.input_weights(model).copy_(wiring["input"])
    ae = model.layers["Ae"]
    ae.tc_decay = torch.tensor(design["tc_decay"])
    for layer in (ae, model.layers["X"]):
        layer.tc_trace = torch.tensor(design["tc_trace"])
        layer.compute_decays(model.dt)
    model.add_monitor(example.Monitor(ae, ["s"]), "spikes")
    network = example.build(design, wiring, learns=True)
    for k in range(2):
        rasters = []
        for net in (network, model):
            torch.manual_seed(k)  # one spike per step is drawn at random
            rasters.append(_raster(net, design, _spikes(data, rate=0.1, seed=k)))
        assert rasters[0].any() and torch.equal(*rasters)
    assert torch.equal(example.input_weights(network), example.input_weights(model))


def test_nothing_changes_while_it_is_measured():
    """
    The thresholds adapt first and then stay; an example gets the same counts alone and beside
    others.

    Caught: ``network.train(False)`` left out (the check in ``answers`` stops the run).
    """
    design = _small("shd", "example")
    data = [_spikes("shd", steps=40 + 20 * k, seed=k) for k in range(4)]
    network = example.adapt(design, _wire(design, "shd"), data, range(4))
    assert network.layers["Ae"].theta.max() > 0
    together = example.answers(network, design, data, range(4))
    alone = torch.cat([example.answers(network, design, data, [k]) for k in range(4)])
    assert together.any() and torch.equal(together, alone)


def test_pooled_channels_and_silence():
    """
    Caught: ``any`` replaced by ``all`` over the pooled channels.
    """
    design = example.DESIGNS["shd"]["example"]
    spikes = torch.zeros(50, 700, dtype=torch.bool)
    spikes[3, 19] = spikes[20, 0] = spikes[20, 9] = True
    x = example.prepare(spikes, design)
    assert x.shape == (21, 560)
    assert x.nonzero().tolist() == [[3, 1 + 70 * k] for k in range(8)] + [
        [20, 70 * k] for k in range(8)
    ]


def test_readouts():
    """
    Both readouts find a class that one group of neurons answers.

    Caught: the training counts given to ``logreg_predict``.
    """
    draw = torch.Generator().manual_seed(0)
    labels, truth = torch.arange(60) % 3, torch.randint(3, (30,), generator=draw)
    a, b = (
        torch.poisson(1.0 + 20.0 * (torch.arange(9) % 3 == y[:, None]), generator=draw)
        for y in (labels, truth)
    )
    assert torch.equal(example.linear(a, labels, b), truth)
    assert torch.equal(example.vote(a, labels, b, 3), truth)


class _MadeUp:
    """Two classes that fire in two halves of the channels, in the form of ``Speech``."""

    n_inputs, n_classes = 700, 2

    def __init__(self, path, train, seed):
        self.labels, self.train = torch.arange(30 if train else 10) % 2, train

    def __getitem__(self, i):
        spikes = _spikes("shd", steps=60, rate=0.1, seed=i + 100 * self.train)
        half = torch.arange(700) // 350
        return spikes & (half == self.labels[i])


def test_main(tmp_path, monkeypatch):
    """
    The whole script on made-up recordings: all rows, the same numbers from the same seed,
    and an answer to an easy question. The rows do not depend on which others are asked for.

    Caught: ``torch.manual_seed`` left out of the loop over the rows (they then depend on
    their order: one spike per step is drawn at random).
    """
    monkeypatch.setitem(example.DATA, "shd", (_MadeUp, ""))
    for name in ("example", "usual"):
        design = {**example.DESIGNS["shd"][name], "n": 40}
        monkeypatch.setitem(example.DESIGNS["shd"], name, design)
    results = []
    for rows in ([], ["--rows", "usual", "example", "counts"]):
        out = tmp_path / "out.json"
        few = ["--n_train", "20", "--n_adapt", "3", "--n_test", "8"]
        monkeypatch.setattr("sys.argv", ["x", *few, *rows, "--out", str(out)])
        example.main()
        results.append(json.loads(out.read_text())["results"])
        for row in results[-1].values():
            row.pop("minutes")
    assert list(results[0]) == [*example.ROWS["shd"], "counts"]
    assert results[1] == {
        row: results[0][row] for row in ("usual", "example", "counts")
    }
    assert results[0]["counts"]["linear"] == results[0]["example"]["linear"] == 1


def _write_shd(folder):
    h5py = pytest.importorskip("h5py")
    draw = np.random.default_rng(0)
    for part, n in (("train", 30), ("test", 10)):
        with h5py.File(folder / f"shd_{part}.h5", "w") as f:
            for key, kind in (("times", np.float16), ("units", np.uint16)):
                cells = f.create_dataset(f"spikes/{key}", (n,), h5py.vlen_dtype(kind))
                for i in range(n):
                    values = draw.random(400) * (0.1 if key == "times" else 700)
                    cells[i] = np.sort(values) if key == "times" else values
            f["labels"] = np.arange(n) % 2
            f["extra/speaker"] = np.zeros(n, np.int64)
            f["extra/keys"] = np.array([b"zero", b"one"])


def test_script_reads_the_recordings(tmp_path):
    """
    The command of the documentation, with files in the form of the real ones.

    Caught: ``self.data.speakers`` for ``self.data.labels`` in ``Speech``.
    """
    _write_shd(tmp_path)
    command = [sys.executable, FILE, "--data", "shd", "--data_path", tmp_path]
    command += ["--n_train", 20, "--n_adapt", 3, "--n_test", 6, "--rows", "counts"]
    said = subprocess.run(
        list(map(str, command)), check=True, timeout=300, capture_output=True, text=True
    ).stdout
    assert "20 for training, 6 for the test" in said and "counts" in said
