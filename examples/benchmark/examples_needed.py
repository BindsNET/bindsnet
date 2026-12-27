"""
How many training examples does a learning rule need?

Trains ``DiehlAndCook2015`` (100 neurons) on a small number of MNIST digits, starting
from new weights, and measures the accuracy on the 10,000 test digits. ``run`` does this
once, for one rule, one number of digits and one seed; ``table`` collects many runs::

    python examples_needed.py run --rule PostPre --nu 1e-4 1e-2 --n_train 1000 --seed 0 \
        --intensity 128 --measure_on test --data ../../data --out runs/
    python examples_needed.py run --rule DiehlAndCook --rule_arg x_tar=0.4 --nu 0 1e-2 ...
    python examples_needed.py run --rule PostPre --clamp_label --intensity 32 ...
    python examples_needed.py table runs/

One run:

1. ``n_train`` digits are drawn at random, without repeats, from the first 50,000 training
   digits. Each is shown once, for 250 ms, one at a time.
2. Learning is switched off, thresholds included. The same digits are shown once more, and
   each neuron gets the label of the class it answers most (Diehl & Cook 2015, Sect. 2.6).
   No other digit gives a label. If the settings of a rule were chosen with
   ``--measure_on validation``, those labels were used too, and ``n_train`` does not count
   them.
3. The 10,000 digits of ``--measure_on`` are shown once: the test digits (``test``), or the
   last 10,000 training digits (``validation``), which are for choosing the settings of a
   rule, so that the test digits are not used for that.

With ``--clamp_label`` one neuron of the ten that belong to the digit's class is made to
spike at every step of the training, as in ``examples/mnist/supervised_mnist.py``. Such a
rule gets the label while it learns; the table keeps it apart from rules that do not.

The digits and the first weights of a run depend only on ``--seed`` and ``--n_train``, and
its input spikes on ``--intensity`` too: rules with the same three numbers get the same
ones. Seeds, and sizes with one seed, are drawn independently, but from the same 50,000
digits: at 20,000, two seeds share 40% of their digits.

``own_groups`` in the results is the accuracy with fixed labels (neurons 0 to 9 for digit
0, and so on) in place of step 2. It shows whether the label reached the training: a rule
that does not get it has 0.1 on average over many seeds (one seed: 0.03 to 0.22). A rule
with both rates 0 is the floor: its weights stay, only the thresholds of the neurons adapt.
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import MNIST

import bindsnet
import bindsnet.learning.MCC_learning as learning_rules
from bindsnet.evaluation import all_activity, assign_labels, proportion_weighting
from bindsnet.models import DiehlAndCook2015
from bindsnet.network.monitors import Monitor

LEVELS = (0.5, 0.6, 0.7)
N_CLASSES = 10
# The same for every rule: the settings of examples/mnist/eth_mnist.py.
PROTOCOL = dict(
    n_neurons=100,
    exc=22.5,
    inh=120.0,
    theta_plus=0.05,
    norm=78.4,
    steps=250,  # of 1 ms
    train_pool=50000,  # training digits 0 to 49,999; the others are for validation
    test_batch=100,  # digits shown side by side while nothing learns
)


def seeds_of(seed, n_train):
    """One independent seed for each random part of a run."""
    parts = ("digits", "network", "train", "clamp", "label", "measure")
    children = np.random.SeedSequence([seed, n_train]).spawn(len(parts))
    return {p: int(c.generate_state(1)[0]) for p, c in zip(parts, children)}


def load(root):
    """Digits as bytes ``[n, 28, 28]`` and labels: training pool, validation, test."""
    train, test = (MNIST(root, train=t, download=True) for t in (True, False))
    pool = PROTOCOL["train_pool"]
    return {
        "pool": (train.data[:pool], train.targets[:pool]),
        "validation": (train.data[pool:], train.targets[pool:]),
        "test": (test.data, test.targets),
    }


def build(rule, nu, rule_args, batch_size):
    p = PROTOCOL
    net = DiehlAndCook2015(
        n_inpt=784,
        n_neurons=p["n_neurons"],
        exc=p["exc"],
        inh=p["inh"],
        theta_plus=p["theta_plus"],
        norm=p["norm"],
        nu=nu,
        inpt_shape=(1, 28, 28),
        batch_size=batch_size,
        learning_rule=rule,
        learning_rule_kwargs=rule_args,
    )
    spikes = Monitor(net.layers["Ae"], ["s"], time=p["steps"], batch_size=batch_size)
    net.add_monitor(spikes, "spikes")
    return net, spikes


def show(net, spikes, digits, intensity, generator, **kwargs):
    """Shows the digits side by side; the number of spikes ``[digit, neuron]``."""
    steps, k = PROTOCOL["steps"], len(digits)
    # A Poisson process in steps of 1 ms; a white pixel has the rate ``intensity`` in Hz.
    p = digits.float() / 255 * intensity / 1000
    x = torch.rand(steps, k, 1, 28, 28, generator=generator) < p[None, :, None]
    net.run({"X": x}, time=steps, **kwargs)
    counts = spikes.get("s").view(steps, k, -1).float().sum(0)
    net.reset_state_variables()
    return counts


def frozen_copy(net, rule, nu, rule_args):
    """The trained network, for many digits side by side, with nothing that learns."""
    copy, spikes = build(rule, nu, rule_args, PROTOCOL["test_batch"])
    for key, connection in net.connections.items():
        copy.connections[key].w.copy_(connection.w)
    copy.layers["Ae"].theta.copy_(net.layers["Ae"].theta)
    copy.train(False)
    return copy, spikes


def answers(net, spikes, digits, intensity, generator):
    batch = PROTOCOL["test_batch"]
    assert len(digits) % batch == 0, f"{len(digits)} digits, {batch} side by side"
    before = net.connections["X", "Ae"].w.clone(), net.layers["Ae"].theta.clone()
    counts = torch.cat(
        [show(net, spikes, d, intensity, generator) for d in digits.split(batch)]
    )
    # The network brings the sum of the weights to ``norm`` after every digit, also when
    # nothing learns: that rounds the last digit (6e-8, and it does not grow).
    change = (net.connections["X", "Ae"].w - before[0]).abs().max()
    assert change < 1e-6, f"weights changed by {change:.2g}"
    assert torch.equal(before[1], net.layers["Ae"].theta), "thresholds changed"
    return counts


def run(rule, nu, rule_args, clamp_label, intensity, n_train, seed, measure_on, data):
    """One rule, one number of digits, one seed: see the top of this file."""
    p = PROTOCOL
    if not 0 < n_train <= len(data["pool"][0]) or n_train % p["test_batch"]:
        raise ValueError(
            f"n_train={n_train}: give a multiple of {p['test_batch']}, at most "
            f"{len(data['pool'][0])}"
        )
    seeds = seeds_of(seed, n_train)
    make = lambda part: torch.Generator().manual_seed(seeds[part])  # noqa: E731
    digits, labels = data["pool"]
    chosen = torch.randperm(len(digits), generator=make("digits"))[:n_train]
    digits, labels = digits[chosen], labels[chosen]
    others, truth = data[measure_on]

    # 1. Training. The first weights, then the draws of the layer "Ae" while it runs.
    torch.manual_seed(seeds["network"])
    net, spikes = build(rule, nu, rule_args, 1)
    first = net.connections["X", "Ae"].w.clone()
    first *= p["norm"] / first.sum(0)  # as the network does after the first digit
    train_spikes, pick = make("train"), np.random.default_rng(seeds["clamp"])
    per_class = p["n_neurons"] // N_CLASSES
    trained_with = 0.0
    start = time.perf_counter()
    for digit, label in zip(digits, labels):
        kwargs = {}
        if clamp_label:
            neuron = per_class * int(label) + int(pick.integers(per_class))
            kwargs["clamp"] = {"Ae": torch.tensor([neuron])}
        counts = show(net, spikes, digit[None], intensity, train_spikes, **kwargs)
        trained_with += counts.sum().item()
    seconds_train = time.perf_counter() - start

    # 2. Labels for the neurons, from the same digits.
    start = time.perf_counter()
    net, spikes = frozen_copy(net, rule, nu, rule_args)
    counts = answers(net, spikes, digits, intensity, make("label"))
    assigned, proportions, _ = assign_labels(counts[:, None], labels, N_CLASSES)
    seconds_label = time.perf_counter() - start

    # 3. Accuracy. A digit without a spike counts as wrong.
    counts = answers(net, spikes, others, intensity, make("measure"))
    groups = torch.arange(p["n_neurons"]) // per_class
    guesses = {
        "all_activity": all_activity(counts[:, None], assigned, N_CLASSES),
        "proportion": proportion_weighting(
            counts[:, None], assigned, proportions, N_CLASSES
        ),
        "own_groups": all_activity(counts[:, None], groups, N_CLASSES),
    }
    w = net.connections["X", "Ae"].w
    return dict(
        **{name: (g == truth).float().mean().item() for name, g in guesses.items()},
        n_measured=len(truth),
        silent=(counts.sum(1) == 0).float().mean().item(),
        spikes_per_digit=counts.sum(1).mean().item(),
        spikes_per_digit_training=trained_with / n_train,
        labels_of_neurons=assigned.tolist(),  # -1: never fired, no vote
        digits_per_class=torch.bincount(labels, minlength=N_CLASSES).tolist(),
        weight_change=(w - first).abs().mean().item(),
        theta_mean=net.layers["Ae"].theta.mean().item(),
        seconds_per_example=seconds_train / n_train,
        seconds_per_example_label=seconds_label / n_train,
        seeds=seeds,
    )


SETTINGS = ("rule", "nu", "rule_args", "clamp_label", "intensity", "protocol")


def cells(results):
    """``{(arm, measured on): {n_train: runs}}``; stops if a cell mixes unlike runs."""
    out = {}
    for r in results:
        row = out.setdefault((r["arm"], r["measure_on"]), {})
        row.setdefault(r["n_train"], []).append(r)
    for key, row in out.items():
        for n, runs in row.items():
            if len({json.dumps([r[s] for s in SETTINGS]) for r in runs}) > 1:
                raise ValueError(f"{key}, {n} digits: runs with different settings")
            if len({r["seed"] for r in runs}) < len(runs):
                raise ValueError(f"{key}, {n} digits: one seed more than once")
    return out


def digits_for(level, means):
    """The smallest size with this mean accuracy; a star if a larger size is below it."""
    enough = [n for n in sorted(means) if means[n] >= level]
    if not enough:
        return "not reached"
    kept = all(means[n] >= level for n in means if n > enough[0])
    return f"{enough[0]:,}" + ("" if kept else "*")


def table(results):
    """Text tables: rules without the label in training, and rules that get it."""
    lines = []
    for clamped, title in (
        (False, "Rules without labels during training"),
        (True, "Rules that get the label during training"),
    ):
        rows = sorted(cells(r for r in results if r["clamp_label"] == clamped).items())
        if not rows:
            continue
        sizes = sorted({n for _, row in rows for n in row})
        lines += [f"## {title}", ""]
        for score in ("all_activity", "proportion", "own_groups"):
            lines.append(
                f"Accuracy, {score}: mean (standard deviation; lowest to highest; seeds)"
            )
            head = ["rule"] + [f"{n:,}" for n in sizes]
            if score != "own_groups":
                head += [f"digits for {level:.0%}" for level in LEVELS]
            lines += ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
            for (arm, measured), row in rows:
                line, means = [f"{arm} ({measured})"], {}
                for n in sizes:
                    values = [r[score] for r in row.get(n, [])]
                    if not values:
                        line.append("no run")
                        continue
                    means[n] = statistics.mean(values)
                    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
                    line.append(
                        f"{means[n]:.3f} ({sd:.3f}; {min(values):.3f} to "
                        f"{max(values):.3f}; {len(values)})"
                    )
                if score != "own_groups":
                    line += [digits_for(level, means) for level in LEVELS]
                lines.append("| " + " | ".join(line) + " |")
            lines.append("")
        lines.append("Seconds per example in training (median), and the settings")
        for (arm, measured), row in rows:
            runs = [r for n in row for r in row[n]]
            seconds = statistics.median(r["seconds_per_example"] for r in runs)
            lines.append(f"- {arm} ({measured}): {seconds:.4f} s, {len(runs)} runs")
            for n in sorted(row):
                r = row[n][0]
                lines.append(
                    f"  - {n:,}: {r['rule']}, nu {r['nu']}, {r['rule_args']}, "
                    f"{r['intensity']:g} Hz"
                )
        lines.append("")
    return "\n".join(lines)


def rule_argument(text):
    name, value = text.split("=")
    return name, float(value)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    # No defaults: every setting that can change a result is written in the command.
    p = commands.add_parser("run")
    p.add_argument(
        "--rule", required=True, help="a class of bindsnet.learning.MCC_learning"
    )
    p.add_argument("--nu", type=float, nargs=2, required=True, metavar=("PRE", "POST"))
    p.add_argument(
        "--rule_arg", type=rule_argument, action="append", metavar="NAME=VALUE"
    )
    p.add_argument("--clamp_label", action="store_true")
    p.add_argument("--intensity", type=float, required=True, help="Hz of a white pixel")
    p.add_argument("--n_train", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--measure_on", choices=("test", "validation"), required=True)
    p.add_argument("--data", required=True, help="the folder that holds MNIST/raw")
    p.add_argument(
        "--arm", help="name in the table and in the file name (default: rule)"
    )
    p.add_argument("--out", required=True, help="a folder, one file per run")
    p.add_argument("--threads", type=int, default=1)
    p = commands.add_parser("table")
    p.add_argument("runs", help="the folder of the runs, one part only")
    args = parser.parse_args()

    if args.command == "table":
        files = sorted(Path(args.runs).glob("*.json"))
        print(table([json.loads(f.read_text()) for f in files]))
        return
    torch.set_num_threads(args.threads)
    rule_args = dict(args.rule_arg or [])
    arm = args.arm or args.rule + ("_clamped" if args.clamp_label else "")
    result = dict(
        arm=arm,
        rule=args.rule,
        nu=args.nu,
        rule_args=rule_args,
        clamp_label=args.clamp_label,
        intensity=args.intensity,
        n_train=args.n_train,
        seed=args.seed,
        measure_on=args.measure_on,
        protocol=PROTOCOL,
        threads=args.threads,
        torch=str(torch.__version__),
        bindsnet=bindsnet.__file__,
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    values = "_".join(f"{v:g}" for v in (*args.nu, *rule_args.values()))
    file = out / f"{arm}_{values}_{args.measure_on}_{args.n_train}_{args.seed}.json"
    if file.exists():
        old = json.loads(file.read_text())
        same = all(old[k] == json.loads(json.dumps(result[k])) for k in SETTINGS)
        sys.exit(None if same else f"{file} has other settings: give another --arm")
    result.update(
        run(
            getattr(learning_rules, args.rule),
            args.nu,
            rule_args,
            args.clamp_label,
            args.intensity,
            args.n_train,
            args.seed,
            args.measure_on,
            load(args.data),
        )
    )
    part = file.with_suffix(".part")
    with open(part, "w") as f:
        json.dump(result, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, file)  # a file that exists is a finished run
    print(file, {k: result[k] for k in ("all_activity", "proportion", "own_groups")})


if __name__ == "__main__":
    main()
