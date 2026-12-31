"""
Two networks whose wiring does much of the work, beside the usual network of Diehl & Cook
(2015), on spoken digits (Spiking Heidelberg Digits) or on handwritten digits (MNIST).

    python examples/delay_lines/delay_lines.py --data shd
    python examples/delay_lines/delay_lines.py --data mnist

Speech: every channel reaches the neurons eight times, each time 30 ms later, so that WHEN a
sound came becomes WHICH input is active. The neurons form five small groups. Each group hears
its own stretch of channels, and only neurons of the same group inhibit each other. Nothing
learns: the weights are random. Handwritten digits: 25 groups that each see one round patch of
the image, and weights that learn with the rule of Diehl & Cook.

Beside the example stand the same network with learning switched (on for speech, off for
digits), the usual network where every neuron receives every input, with learning and without,
and a classifier that sees only how many spikes each input had. The usual network without
learning keeps the settings that were chosen for learning, so it shows what learning does to
that network and not the best that can be had without learning. Two readouts turn the spike
counts of the neurons into an answer: the vote of the neurons, each for the class it fired most
for, and a linear classifier.

How a run goes: the weights learn from ``--n_train`` examples, shown once (if the network
learns). Then they are fixed, and the thresholds start again from 0 and adapt to the first
``--n_adapt`` of these examples. Then nothing changes any more; the readouts are fitted to the
answers to the training examples and measured on the test part.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torchvision import transforms

from bindsnet.datasets import MNIST, SHD
from bindsnet.encoding import PoissonEncoder
from bindsnet.evaluation import all_activity, assign_labels, logreg_fit, logreg_predict
from bindsnet.learning.MCC_learning import DiehlAndCook
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import DiehlAndCookNodes, Input, LIFNodes
from bindsnet.network.topology import MulticompartmentConnection
from bindsnet.network.topology_features import Delay, Weight

DT = 1.0  # ms
AFTER = 10  # steps that go on after the last spike has arrived
BATCH = 100  # examples side by side while nothing changes

# Times in ms, potentials and weights in mV. ``norm``: sum of the input weights of a neuron.
# ``width``: size of the patch of a group, in channels or pixels; None: a neuron receives every
# input. ``recurrent``: spread of random weights among the neurons. ``rate`` and ``x_tar``: the
# learning rule. All values were chosen by random search on training data: for speech among 600
# designs of the example and 200 of the usual network, for digits among 200 of each.
DESIGNS = {
    "shd": {
        "example": dict(
            n=400, groups=5, width=60.0, delays=[30.0 * k for k in range(8)], pool=10,
            recurrent=2.0, inh=30.0, one_spike=False, tc_decay=30.0, tc_trace=20.0,
            theta_plus=0.2, norm=47.7, rate=1e-4 / 3, x_tar=3.0,
        ),
        "usual": dict(
            n=400, groups=1, width=None, delays=[0.0], pool=1,
            recurrent=0.0, inh=30.0, one_spike=True, tc_decay=100.0, tc_trace=20.0,
            theta_plus=0.05, norm=58.1, rate=0.00472, x_tar=0.181,
        ),
    },
    "mnist": {
        "example": dict(
            n=400, groups=25, width=2.5, delays=[0.0], pool=1,
            recurrent=0.0, inh=30.0, one_spike=True, tc_decay=100.0, tc_trace=50.0,
            theta_plus=0.2, norm=12.6, rate=0.00155, x_tar=0.589,
        ),
        "usual": dict(
            n=400, groups=1, width=None, delays=[0.0], pool=1,
            recurrent=0.0, inh=30.0, one_spike=True, tc_decay=10.0, tc_trace=50.0,
            theta_plus=0.05, norm=90.0, rate=0.0296, x_tar=0.789,
        ),
    },
}  # fmt: skip
# The networks that are compared: name, design, whether the input weights learn.
ROWS = {
    "shd": {
        "example": ("example", False),
        "example_learning": ("example", True),
        "usual": ("usual", True),
        "usual_no_learning": ("usual", False),
    },
    "mnist": {
        "example": ("example", True),
        "example_no_learning": ("example", False),
        "usual": ("usual", True),
        "usual_no_learning": ("usual", False),
    },
}


class Speech:
    """Spoken digits: ``self[i]`` is a bool tensor ``[steps, 700]``."""

    n_inputs, n_classes = 700, 20

    def __init__(self, path, train, seed):
        self.data = SHD(str(path), train=train, download=True, dt=DT)
        self.labels = self.data.labels

    def __getitem__(self, i):
        return self.data[i]["spikes"]


class Digits:
    """
    Handwritten digits as Poisson spikes, ``self[i]`` is a bool tensor ``[steps, 784]``. The
    spikes of an image depend on the seed and the image, so every network sees the same.
    """

    n_inputs, n_classes = 784, 10

    def __init__(self, path, train, seed):
        self.data = MNIST(
            PoissonEncoder(time=250, dt=DT, spike_dtype=torch.bool),
            None,
            root=str(path),
            train=train,
            download=True,
            transform=transforms.Compose(
                [transforms.ToTensor(), transforms.Lambda(lambda x: x * 128.0)]
            ),
        )
        self.labels = self.data.targets
        self.first_seed = 100_000 * (2 * seed + train)

    def __getitem__(self, i):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.first_seed + i)
            return self.data[i]["encoded_image"].flatten(1)


DATA = {"shd": (Speech, "SHD"), "mnist": (Digits, "MNIST")}


def positions(n_inputs):
    """Where each input lies: its channel, or the row and column of its pixel."""
    if n_inputs == 784:
        return torch.cartesian_prod(torch.arange(28.0), torch.arange(28.0))
    return torch.arange(float(n_inputs))[:, None]


def wire(design, n_inputs, generator):
    """
    Draws the weights of a network: ``input`` ``[inputs * delays, neurons]``, ``closed``, where
    an input is outside the patch of the neuron's group and never gets a weight, and
    ``recurrent`` ``[neurons, neurons]``.
    """
    n, groups, n_delays = design["n"], design["groups"], len(design["delays"])
    if n_inputs % design["pool"] or n % groups:
        raise ValueError("pool must divide the inputs, and groups the neurons")
    at = positions(n_inputs).unflatten(0, (-1, design["pool"])).mean(1)
    w = 0.3 * torch.rand(len(at) * n_delays, n, generator=generator)
    closed = torch.zeros_like(w, dtype=torch.bool)
    if design["width"] is not None:
        group = torch.arange(n) % groups
        if at.shape[1] == 2:  # the groups form a square over the middle 20 x 20 pixels
            side = math.isqrt(groups)
            if side**2 != groups:
                raise ValueError("on images the number of groups is a square")
            place = torch.stack([group // side, group % side], 1)
            centre = 4 + (place + 0.5) * 20 / side
        else:
            centre = (group[:, None] + 0.5) * n_inputs / groups
        distance = torch.cdist(at, centre) / design["width"]
        closed = (distance >= 2.5).repeat(n_delays, 1)
        if n_delays > 1:
            # Every neuron listens around another channel at every delay, and to a random
            # half of the delays, to one at least.
            moved = centre.T + design["width"] * torch.randn(
                n_delays, 1, n, generator=generator
            )
            distance = ((at - moved) / design["width"]).flatten(0, 1)
            open_ = torch.rand(n_delays, n, generator=generator) < 0.5
            always = torch.randint(n_delays, (n,), generator=generator)
            open_[always, torch.arange(n)] = True
            w = w * open_.repeat_interleave(len(at), 0)
        w = w * torch.exp(-0.5 * distance**2) * ~closed
    # The sum of every neuron is ``norm`` and no weight is above 1. A neuron that listens to
    # one or two delays can have too few inputs for both: its sum stays smaller.
    for _ in range(100):
        w = (w * design["norm"] / w.sum(0)).clamp(max=1.0)
    recurrent = torch.randn(n, n, generator=generator)
    recurrent *= torch.rand(n, n, generator=generator) < 0.1
    recurrent *= design["recurrent"] / math.sqrt(0.1 * n)
    return dict(input=w, closed=closed, recurrent=recurrent.fill_diagonal_(0))


def build(design, wiring, learns):
    """The network: input ``X``, excitatory neurons ``Ae``, one inhibitory neuron each ``Ai``."""
    n = design["n"]
    x = Input(
        n=len(wiring["input"]),
        traces=True,
        traces_additive=True,
        tc_trace=design["tc_trace"],
    )
    ae = DiehlAndCookNodes(
        n=n,
        traces=True,
        tc_trace=design["tc_trace"],
        rest=-65.0,
        reset=-60.0,
        thresh=-52.0,
        refrac=5,
        tc_decay=design["tc_decay"],
        theta_plus=design["theta_plus"],
        tc_theta_decay=1e7,
        one_spike=design["one_spike"],  # one spike per step, in every group
        one_spike_groups=design["groups"],
    )
    ai = LIFNodes(n=n, rest=-60.0, reset=-45.0, thresh=-40.0, tc_decay=10.0, refrac=2)
    network = Network(dt=DT)
    for name, layer in (("X", x), ("Ae", ae), ("Ai", ai)):
        network.add_layer(layer, name=name)

    def connect(source, target, *features):
        connection = MulticompartmentConnection(
            source=network.layers[source],
            target=network.layers[target],
            device="cpu",
            pipeline=list(features),
        )
        network.add_connection(connection, source=source, target=target)

    learning = {}
    if learns:
        learning = dict(
            learning_rule=DiehlAndCook,
            nu=(0.0, design["rate"]),
            x_tar=design["x_tar"],
            norm=design["norm"],
            range=[0.0, 1.0],
        )
    features = [
        Weight(
            "weight",
            wiring["input"].clone(),
            mask=wiring["closed"],
            **learning,
        )
    ]
    if len(design["delays"]) > 1:
        # The input layer holds the channels once for each delay.
        late = torch.tensor(design["delays"])
        late = late.repeat_interleave(x.n // len(design["delays"]))
        features.insert(0, Delay("delay", late))
    connect("X", "Ae", *features)
    connect("Ae", "Ai", Weight("weight", 22.5 * torch.eye(n), range=[0.0, 22.5]))
    group = torch.arange(n) % design["groups"]
    rivals = (group[:, None] == group) & ~torch.eye(n, dtype=torch.bool)
    inhibition = -design["inh"] * rivals.float()
    connect("Ai", "Ae", Weight("weight", inhibition, range=[-design["inh"], 0.0]))
    if design["recurrent"]:
        connect("Ae", "Ae", Weight("weight", wiring["recurrent"].clone()))
    network.add_monitor(Monitor(ae, ["s"]), "spikes")
    return network


def prepare(spikes, design):
    """
    One example as the input layer takes it: silence at the end is cut, ``pool`` neighbouring
    channels become one, which fires when any of them does, and are there once per delay.
    """
    spikes = spikes[: int(spikes.any(1).nonzero().max()) + 1]
    spikes = spikes.unflatten(1, (-1, design["pool"])).any(2)
    return spikes.repeat(1, len(design["delays"]))


def show(network, design, examples):
    """Shows examples side by side; the number of spikes ``[example, neuron]``."""
    x = torch.nn.utils.rnn.pad_sequence([prepare(e, design) for e in examples])
    silence = int(max(design["delays"]) / DT) + AFTER
    x = torch.cat([x, x.new_zeros(silence, *x.shape[1:])])
    network.run({"X": x}, time=len(x) * DT)
    counts = network.monitors["spikes"].get("s").flatten(2).sum(0)
    network.reset_state_variables()
    return counts.float()


def input_weights(network):
    return network.connections["X", "Ae"].pipeline[-1].value


def learn(design, wiring, data, chosen):
    """The weights after every chosen example was shown once, one at a time."""
    network = build(design, wiring, learns=True)
    for i in chosen:
        show(network, design, [data[i]])
    return {**wiring, "input": input_weights(network).clone()}


def adapt(design, wiring, data, chosen):
    """A network with fixed weights whose thresholds adapted to the chosen examples."""
    network = build(design, wiring, learns=False)
    for i in chosen:
        show(network, design, [data[i]])
    network.train(False)
    return network


def answers(network, design, data, chosen):
    """The spike counts of the neurons for every chosen example; nothing may change."""
    weights, theta = input_weights(network).clone(), network.layers["Ae"].theta.clone()
    counts = [
        show(network, design, [data[i] for i in chosen[k : k + BATCH]])
        for k in range(0, len(chosen), BATCH)
    ]
    assert torch.equal(weights, input_weights(network)), "the weights changed"
    assert torch.equal(theta, network.layers["Ae"].theta), "the thresholds changed"
    return torch.cat(counts)


def input_counts(data, chosen):
    """How many spikes each input has in every chosen example, all there is without a network."""
    counts = torch.empty(len(chosen), data.n_inputs)
    for k, i in enumerate(chosen):
        counts[k] = data[i].sum(0)
    return counts


def linear(counts, labels, test_counts):
    """A linear classifier on the square roots of spike counts."""
    scale = StandardScaler().fit(counts.sqrt().numpy())
    a, b = (torch.from_numpy(scale.transform(c.sqrt())) for c in (counts, test_counts))
    return logreg_predict(
        b, logreg_fit(a, labels, LogisticRegression(C=0.1, max_iter=5000))
    )


def vote(counts, labels, test_counts, n_classes):
    """Every neuron votes for the class that it fired most for in training."""
    assigned, _, _ = assign_labels(counts[:, None], labels, n_classes)
    return all_activity(test_counts[:, None], assigned, n_classes)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", choices=DATA, default="shd")
    parser.add_argument(
        "--data_path", help="default: data/SHD or data/MNIST of BindsNET"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_train", type=int, default=3000)
    parser.add_argument("--n_adapt", type=int, default=300)
    parser.add_argument("--n_test", type=int, help="default: the whole test part")
    parser.add_argument("--rows", nargs="+", help="only these networks, and 'counts'")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", help="also write the results into this JSON file")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    kind, folder = DATA[args.data]
    path = args.data_path or Path(__file__).resolve().parents[2] / "data" / folder
    train, test = (kind(path, part, args.seed) for part in (True, False))
    n_test = len(test.labels) if args.n_test is None else args.n_test
    for name, asked, there in (
        ("n_train", args.n_train, len(train.labels)),
        ("n_adapt", args.n_adapt, args.n_train),
        ("n_test", n_test, len(test.labels)),
    ):
        if not 0 < asked <= there:
            parser.error(f"--{name} {asked}: there are {there}")
    rows = args.rows or [*ROWS[args.data], "counts"]
    if unknown := set(rows) - {*ROWS[args.data], "counts"}:
        parser.error(f"no rows {sorted(unknown)}; there are {[*ROWS[args.data]]}")

    draw = torch.Generator().manual_seed(args.seed)
    chosen = torch.randperm(len(train.labels), generator=draw)[: args.n_train].tolist()
    asked = torch.randperm(len(test.labels), generator=draw)[:n_test].tolist()
    labels, truth = train.labels[chosen], test.labels[asked]

    print(
        f"{args.data}, seed {args.seed}: {len(chosen)} for training, {n_test} for the test"
    )
    print(f"{'':20s}{'vote':>8s}{'linear':>8s}{'spikes':>8s}{'minutes':>9s}")
    results = {}
    for row in rows:
        start = time.perf_counter()
        torch.manual_seed(args.seed)  # so that no row depends on the rows before it
        if row == "counts":
            a, b = input_counts(train, chosen), input_counts(test, asked)
            result = {}
        else:
            name, learns = ROWS[args.data][row]
            design = DESIGNS[args.data][name]
            # The same random weights whether the network learns or not.
            wiring = wire(
                design, kind.n_inputs, torch.Generator().manual_seed(args.seed)
            )
            if learns:
                wiring = learn(design, wiring, train, chosen)
            network = adapt(design, wiring, train, chosen[: args.n_adapt])
            a = answers(network, design, train, chosen)
            b = answers(network, design, test, asked)
            guess = vote(a, labels, b, kind.n_classes)
            result = {"vote": (guess == truth).float().mean().item()}
        result["linear"] = (linear(a, labels, b) == truth).float().mean().item()
        result["spikes"] = b.sum(1).mean().item()
        result["minutes"] = (time.perf_counter() - start) / 60
        results[row] = result
        cells = f"{result['vote']:8.3f}" if "vote" in result else f"{'':8s}"
        print(
            f"{row:20s}{cells}{result['linear']:8.3f}{result['spikes']:8.0f}"
            f"{result['minutes']:9.1f}",
            flush=True,
        )
    if args.out:
        what = {k: v for k, v in vars(args).items() if k not in ("out", "data_path")}
        Path(args.out).write_text(json.dumps({**what, "results": results}, indent=1))


if __name__ == "__main__":
    main()
