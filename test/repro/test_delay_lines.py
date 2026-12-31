"""The example ``examples/delay_lines/delay_lines.py``: its wiring does what its text says."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    pooled = spikes.view(80, 70, 10).any(2)
    for k in range(8):
        shifted[30 * k : 30 * k + 80, 70 * k : 70 * (k + 1)] = pooled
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
    others. (With one spike per step the winner is drawn at random, so there only the numbers
    of single neurons differ.)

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


def test_vote():
    """
    Caught: the vote read from the training counts.
    """
    draw = torch.Generator().manual_seed(0)
    labels, truth = torch.arange(60) % 3, torch.randint(3, (30,), generator=draw)
    a, b = (
        torch.poisson(1.0 + 20.0 * (torch.arange(9) % 3 == y[:, None]), generator=draw)
        for y in (labels, truth)
    )
    assert torch.equal(example.vote(a, labels, b, 3), truth)


def test_linear_readout():
    """
    The linear readout is scikit-learn's classifier on scaled square roots of the counts, on
    data where the details change answers.

    Caught: the square root left out; the scale taken from the test counts; ``C=1``.
    """
    draw = torch.Generator().manual_seed(0)
    labels = torch.randint(4, (80,), generator=draw)
    rate = (1 + 0.4 * torch.rand(4, 30, generator=draw)) * torch.logspace(0, 2, 30)
    a = torch.poisson(rate[labels] + 1, generator=draw)
    other = rate[torch.randint(4, (400,), generator=draw)] * torch.logspace(1, -1, 30)
    b = torch.poisson(other, generator=draw)
    reference = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)
    )
    reference.fit(np.sqrt(a.numpy()), labels.numpy())
    expected = torch.from_numpy(reference.predict(np.sqrt(b.numpy())))
    assert torch.equal(example.linear(a, labels, b), expected)


def test_recurrent_connections():
    """
    A tenth of the pairs of neurons, none with itself, with the spread of the design; they are
    in the network. The usual network has none.

    Caught: the connection left out; ``0.1 * n`` without the square root.
    """
    design = example.DESIGNS["shd"]["example"]
    wiring = _wire(design, "shd")
    w = wiring["recurrent"]
    assert not w.diagonal().any()
    assert w.count_nonzero() / w.numel() == pytest.approx(0.1, abs=0.005)
    assert w[w != 0].std().item() == pytest.approx(2 / 40**0.5, rel=0.03)
    network = example.build(design, wiring, learns=False)
    assert torch.equal(network.connections["Ae", "Ae"].pipeline[0].value, w)
    usual = _small("shd", "usual")
    network = example.build(usual, _wire(usual, "shd"), learns=False)
    assert ("Ae", "Ae") not in network.connections


def test_settings_that_were_chosen():
    """
    The settings with which the numbers of the documentation were measured.

    Caught: ``rate`` of the digits ten times higher.
    """
    keys = "n groups width pool recurrent inh one_spike tc_decay tc_trace theta_plus norm rate x_tar"
    chosen = {
        ("shd", "example"): (400, 5, 60, 10, 2, 30, False, 30, 20, 0.2, 47.7, 1e-4 / 3, 3),
        ("shd", "usual"): (400, 1, None, 1, 0, 30, True, 100, 20, 0.05, 58.1, 0.00472, 0.181),
        ("mnist", "example"): (400, 25, 2.5, 1, 0, 30, True, 100, 50, 0.2, 12.6, 0.00155, 0.589),
        ("mnist", "usual"): (400, 1, None, 1, 0, 30, True, 10, 50, 0.05, 90, 0.0296, 0.789),
    }  # fmt: skip
    for (data, name), values in chosen.items():
        design = dict(example.DESIGNS[data][name])
        delays = design.pop("delays")
        assert design == dict(zip(keys.split(), values)), (data, name)
        eight = (data, name) == ("shd", "example")
        assert delays == ([0, 30, 60, 90, 120, 150, 180, 210] if eight else [0])


def _write_mnist(folder):
    # Image k is lit in row k only, and its label is 9 - k; the same in both parts.
    raw = folder / "TorchvisionDatasetWrapper" / "raw"
    raw.mkdir(parents=True)
    images = np.zeros((10, 28, 28), np.uint8)
    images[np.arange(10), np.arange(10)] = 255
    for part in ("train", "t10k"):
        head = np.array([2051, 10, 28, 28], ">i4").tobytes()
        (raw / f"{part}-images-idx3-ubyte").write_bytes(head + images.tobytes())
        head = np.array([2049, 10], ">i4").tobytes()
        labels = np.arange(9, -1, -1, dtype=np.uint8).tobytes()
        (raw / f"{part}-labels-idx1-ubyte").write_bytes(head + labels)


def test_digits(tmp_path):
    """
    Label and image belong together, a white pixel fires at 128 Hz, and the spikes repeat for
    the same seed, part and image only.

    Caught: brightness 12; labels shifted by one; ``+ train`` left out of ``first_seed``.
    """
    _write_mnist(tmp_path)
    train, test = (example.Digits(tmp_path, part, 0) for part in (True, False))
    assert train.data.train and not test.data.train
    assert train.labels.tolist() == list(range(9, -1, -1))
    total = 0
    for k in range(10):
        spikes = train[k]
        assert spikes.shape == (250, 784) and spikes.dtype == torch.bool
        lit = spikes.any(0).view(28, 28).any(1)
        assert lit.nonzero().tolist() == [[k]]
        total += spikes.sum().item()
        assert torch.equal(spikes, train[k]) and not torch.equal(spikes, test[k])
        assert not torch.equal(spikes, example.Digits(tmp_path, True, 1)[k])
    # 32 spikes per pixel are expected; 280 pixels.
    assert total / 280 == pytest.approx(32, rel=0.05)


class _MadeUp:
    """Two classes that fire in two halves of the channels, in the form of ``Speech``."""

    n_inputs, n_classes = 700, 2

    def __init__(self, path, train, seed):
        self.labels, self.train = torch.arange(30 if train else 10) % 2, train

    def __getitem__(self, i):
        spikes = _spikes("shd", steps=60, rate=0.1, seed=i + 100 * self.train)
        half = torch.arange(700) // 350
        return spikes & (half == self.labels[i])


@pytest.mark.parametrize("data", ["shd", "mnist"])
def test_main(data, tmp_path, monkeypatch):
    """
    The whole script on made-up recordings. Every row has the design of its name, learns or
    does not, adapts to the first training examples, and is fitted on the training part and
    measured on the test part. The rows do not depend on which others are asked for.

    Caught: the weights that ``learn`` returns thrown away; a row with the wrong design, or
    that does not learn; the training part read for the test; thresholds adapted to the last
    examples; ``torch.manual_seed`` left out of the loop over the rows; the wiring drawn
    without the seed.
    """
    monkeypatch.setitem(example.DATA, data, (_MadeUp, ""))
    for name in ("example", "usual"):
        design = {**example.DESIGNS[data][name], "n": 100, "rate": 0.01}
        monkeypatch.setitem(example.DESIGNS[data], name, design)
    if data == "mnist":  # the made-up inputs lie in a line, not in an image
        design = {**example.DESIGNS[data]["example"], "width": 60.0}
        monkeypatch.setitem(example.DESIGNS[data], "example", design)
    calls = {"wire": [], "adapt": [], "answers": [], "input_counts": []}

    def spy(name):
        function = getattr(example, name)

        def call(*args):
            result = function(*args)
            seed = args[2].initial_seed() if name == "wire" else None
            calls[name].append((args, result, seed))
            return result

        monkeypatch.setattr(example, name, call)

    for name in calls:
        spy(name)
    learning = "example_learning" if data == "shd" else "example_no_learning"
    expected = {
        "example": ("example", data == "mnist"),
        learning: ("example", data == "shd"),
        "usual": ("usual", True),
        "usual_no_learning": ("usual", False),
    }
    results = []
    for rows in ([], ["--rows", "usual", "example", "counts"]):
        out = tmp_path / "out.json"
        few = ["--n_train", "20", "--n_adapt", "3", "--n_test", "8", "--seed", "5"]
        command = ["x", "--data", data, *few, *rows, "--out", str(out)]
        monkeypatch.setattr("sys.argv", command)
        example.main()
        results.append(json.loads(out.read_text())["results"])
        for row in results[-1].values():
            row.pop("minutes")
    assert list(results[0]) == [*expected, "counts"]
    assert results[1] == {
        row: results[0][row] for row in ("usual", "example", "counts")
    }
    assert results[0]["counts"]["linear"] == results[0]["example"]["linear"] == 1

    (part_a, chosen), (part_b, asked) = (
        args for args, _, _ in calls["input_counts"][:2]
    )
    assert part_a.train and not part_b.train
    assert len(set(chosen)) == 20 and len(set(asked)) == 8
    for k, (name, learns) in enumerate(expected.values()):
        (design, *_), drawn, seed = calls["wire"][k]
        assert design is example.DESIGNS[data][name] and seed == 5
        (design, used, shown, some), _, _ = calls["adapt"][k]
        assert design is example.DESIGNS[data][name]
        assert shown.train and some == chosen[:3]
        moved = (used["input"] - drawn["input"]).abs().max()
        assert moved > 1e-3 if learns else torch.equal(used["input"], drawn["input"])
        fitted, measured = (args for args, _, _ in calls["answers"][2 * k : 2 * k + 2])
        assert fitted[2].train and fitted[3] == chosen
        assert not measured[2].train and measured[3] == asked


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
