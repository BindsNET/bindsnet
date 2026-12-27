"""``examples/benchmark/examples_needed.py``: what a run may see, and what the table says.

Small made-up digits (ten patterns with noise), 60 steps of 1 ms, 10 digits of training.

Caught, one planted change at a time: training on the digits that are measured; labels
of the neurons from the measured digits; learning left on while digits are measured; the
same seed for two parts of a run; input spikes from the generator that the layer uses; the
clamped neuron one class too high; a table that takes the larger size, that mixes settings
or counts a seed twice.
"""

import importlib.util
from pathlib import Path

import pytest
import torch

from bindsnet.learning import MCC_learning

FILE = Path(__file__).parents[1] / "examples" / "benchmark" / "examples_needed.py"
N = 10


@pytest.fixture()
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("examples_needed", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(module.PROTOCOL, "steps", 60)
    monkeypatch.setitem(module.PROTOCOL, "test_batch", 10)
    return module


def _digits(n, seed):
    g = torch.Generator().manual_seed(seed)
    pattern = torch.rand(10, 28, 28, generator=torch.Generator().manual_seed(0)) < 0.15
    labels = torch.randint(10, (n,), generator=g)
    noise = torch.randint(100, 256, (n, 28, 28), generator=g)
    return (pattern[labels] * noise).byte(), labels


def _data():
    return {
        "pool": _digits(60, 1),
        "validation": _digits(30, 2),
        "test": _digits(30, 3),
    }


def _run(
    script, data=None, rule="PostPre", nu=(1e-4, 1e-2), clamp=False, seed=0, **args
):
    rule = getattr(MCC_learning, rule)
    data = data or _data()
    return script.run(rule, nu, args, clamp, 128, N, seed, "test", data)


def _watch(script, monkeypatch):
    """What each call of ``show`` got: learning on or off, digits, spikes, weights."""
    seen, show = [], script.show

    def spy(net, spikes, digits, intensity, generator, **kwargs):
        first = net.connections["X", "Ae"].w.clone()
        sent = {}
        run = net.run
        net.run = lambda x, **kw: (sent.update(x=x["X"]), run(x, **kw))
        counts = show(net, spikes, digits, intensity, generator, **kwargs)
        del net.run
        seen.append((net.learning, digits, sent["x"], first, kwargs))
        return counts

    monkeypatch.setattr(script, "show", spy)
    return seen


def test_only_the_training_digits_train_and_label(script, monkeypatch):
    seen = _watch(script, monkeypatch)
    data = _data()
    _run(script, data)
    learning = [on for on, *_ in seen]
    assert learning == [True] * N + [False] * (len(seen) - N)
    trained = torch.cat([d for on, d, *_ in seen if on])
    labelled = torch.cat([d for on, d, *_ in seen[N : N + 1]])
    measured = torch.cat([d for on, d, *_ in seen[N + 1 :]])
    assert torch.equal(trained, labelled)
    assert torch.equal(measured, data["test"][0])
    pool = {d.numpy().tobytes() for d in data["pool"][0]}
    drawn = {d.numpy().tobytes() for d in trained}
    assert len(drawn) == N and drawn <= pool


@pytest.mark.parametrize("clamp", [False, True])
def test_labels_of_the_measured_digits_change_only_the_scores(script, clamp):
    data = _data()
    a = _run(script, data, clamp=clamp)
    digits, labels = data["test"]
    b = _run(script, {**data, "test": (digits, (labels + 1) % 10)}, clamp=clamp)
    scores = {"all_activity", "proportion", "own_groups"}
    timings = {"seconds_per_example", "seconds_per_example_label"}
    for key in a.keys() - scores - timings:
        assert a[key] == b[key], key
    assert a["all_activity"] != b["all_activity"]


def test_rules_get_the_same_digits_weights_and_spikes(script, monkeypatch):
    seen = _watch(script, monkeypatch)
    _run(script)
    _run(script, rule="DiehlAndCook", nu=(0.0, 1e-2), x_tar=0.1)
    _run(script, seed=1)
    third = len(seen) // 3
    a, b, c = seen[:third], seen[third : 2 * third], seen[2 * third :]
    assert torch.equal(a[0][3], b[0][3]) and not torch.equal(a[0][3], c[0][3])
    assert not torch.equal(a[-1][3], b[-1][3])  # the two rules did learn something else
    for (_, digit, x, *_), (_, digit2, x2, *_) in zip(a, b, strict=True):
        assert torch.equal(digit, digit2) and torch.equal(x, x2)
    assert not torch.equal(a[0][2], c[0][2])


def test_seeds_of_a_run_are_all_different(script):
    seeds = [script.seeds_of(s, n) for s in range(20) for n in (100, 300, 1000)]
    values = [v for d in seeds for v in d.values()]
    assert len(set(values)) == len(values)


def test_the_clamped_neuron_belongs_to_the_label(script, monkeypatch):
    seen = _watch(script, monkeypatch)
    data = _data()
    _run(script, data, clamp=True)
    label_of = {d.numpy().tobytes(): int(y) for d, y in zip(*data["pool"])}
    for on, digit, _, _, kwargs in seen:
        if on:
            neuron = int(kwargs["clamp"]["Ae"])
            assert neuron // 10 == label_of[digit[0].numpy().tobytes()]
        else:
            assert not kwargs


def test_no_learning_keeps_the_weights(script):
    assert _run(script, nu=(0.0, 0.0))["weight_change"] < 1e-6
    assert _run(script)["weight_change"] > 1e-3


def test_number_of_digits_is_checked_first(script):
    for n in (0, 15, 70):
        with pytest.raises(ValueError, match="multiple of 10, at most 60"):
            script.run(None, (0, 0), {}, False, 128, n, 0, "test", _data())


def _result(n, seed, accuracy, nu=(0.0, 0.1), arm="A", clamp=False):
    scores = dict.fromkeys(("all_activity", "proportion", "own_groups"), accuracy)
    same = dict(rule="R", rule_args={}, intensity=128, protocol={}, measure_on="test")
    head = dict(arm=arm, nu=nu, clamp_label=clamp, n_train=n, seed=seed)
    return dict(**head, **same, **scores, seconds_per_example=0.1)


def test_table(script):
    runs = [_result(100, 0, 0.4), _result(100, 1, 0.5), _result(300, 0, 0.6)]
    runs += [
        _result(300, 1, 0.5),
        _result(1000, 0, 0.52),
        _result(100, 0, 0.9, clamp=True),
    ]
    text = script.table(runs)
    free, clamped = text.split("## Rules that get the label")
    row = next(x for x in free.splitlines() if x.startswith("| A"))
    assert "0.450 (0.071; 0.400 to 0.500; 2)" in row and "0.550 (0.071" in row
    assert row.endswith("| 300 | not reached | not reached |")
    assert "0.900" not in free and "0.900" in clamped
    assert script.digits_for(0.5, {100: 0.4, 300: 0.55, 1000: 0.45}) == "300*"


@pytest.mark.parametrize(
    "second, message",
    [
        (_result(100, 1, 0.5, nu=(0.0, 0.2)), "different settings"),
        (_result(100, 0, 0.5), "one seed more than once"),
    ],
)
def test_table_refuses_runs_that_do_not_belong_together(script, second, message):
    with pytest.raises(ValueError, match=message):
        script.table([_result(100, 0, 0.4), second])
