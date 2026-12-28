"""``examples/benchmark/examples_needed.py``: what a run may see, and what the table says.

Small made-up digits (ten patterns with noise), 60 steps of 1 ms, 10 digits of training.

Caught, one planted change at a time: training on the digits that are measured; labels
of the neurons from the measured digits; learning left on while digits are measured; the
same seed for two parts of a run; input spikes from the generator that the layer uses; the
clamped neuron one class too high; a table that takes the larger size, that mixes settings
or counts a seed twice. For plateaus: one before the digit, at every step or in the wrong
class; weights that start at another sum. For learning inhibition: neurons that inhibit
themselves; traces that do not add up; source and target the wrong way round; a start at
another strength; a copy for measuring that has the inhibition of the start. For parts
that are left out: weights that start at another sum, a sum or a threshold that is still
kept or raised, a copy for measuring without the option; traces of the other kind.
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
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
    script,
    data=None,
    rule="PostPre",
    nu=(1e-4, 1e-2),
    clamp=False,
    seed=0,
    options=None,
    **args,
):
    rule = getattr(MCC_learning, rule)
    data = data or _data()
    options = options or {}
    return script.run(rule, nu, args, clamp, 128, N, seed, "test", data, **options)


def _needs(rule):
    return pytest.mark.skipif(not hasattr(MCC_learning, rule), reason=f"no {rule} yet")


def _same(a, b):
    """Two results without their timings."""
    timings = {"seconds_per_example", "seconds_per_example_label"}
    return {k: a[k] for k in a.keys() - timings} == {
        k: b[k] for k in b.keys() - timings
    }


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


PLATEAU = dict(rule="BTSP", options=dict(plateau_label=True))


def _record(script, monkeypatch, *layers):
    """The network that learns, the input of each of its runs, and what ``layers`` did."""
    seen, build = [], script.build

    def spy(*args, **kwargs):
        net, spikes = build(*args, **kwargs)
        run = net.run

        def watched(x, time, **kw):
            w = {key: c.w.clone() for key, c in net.connections.items()}
            steps = {name: [] for name in layers}
            for name in layers:
                forward = net.layers[name].forward
                net.layers[name].forward = lambda x, n=name, f=forward: (
                    f(x),
                    steps[n].append(net.layers[n].s[0].flatten().double()),
                )
            run(x, time=time, **kw)
            for name in layers:
                del net.layers[name].forward
            after = {key: c.w.clone() for key, c in net.connections.items()}
            spiked = {name: torch.stack(s) for name, s in steps.items()}
            seen.append((net.learning, x, w, after, spiked))

        net.run = watched
        return net, spikes

    monkeypatch.setattr(script, "build", spy)
    return seen


@_needs("BTSP")
def test_a_plateau_follows_the_digit_in_the_neuron_that_would_be_clamped(
    script, monkeypatch
):
    clamped = _watch(script, monkeypatch)
    _run(script, clamp=True)
    neurons = [int(kw["clamp"]["Ae"]) for on, *_, kw in clamped if on]
    monkeypatch.undo()
    monkeypatch.setitem(script.PROTOCOL, "steps", 60)
    monkeypatch.setitem(script.PROTOCOL, "test_batch", 10)

    seen = _record(script, monkeypatch)
    _run(script, nu=(0.02, 0.02), **PLATEAU)
    training = [s for s in seen if s[0]]
    assert len(training) == 2 * N
    for (_, x, *_), (_, end, *_), i in zip(training[::2], training[1::2], neurons):
        assert "plateau" not in x and x["X"].any()
        assert not end["X"].any() and end["plateau"].shape == (1, 1, 100)
        assert end["plateau"].sum() == 1 and end["plateau"][0, 0, i] == 1
    assert not any("plateau" in x for on, x, *_ in seen if not on)


@_needs("BTSP")
def test_weights_after_a_plateau_are_those_of_the_equations(script, monkeypatch):
    # Madar et al. 2025, eqs. 11, 16 and 18, by hand: the plateau comes one step after the
    # last step of the digit. The limit of a weight, 1, is not reached here.
    seen = _record(script, monkeypatch)
    _run(script, nu=(0.02, 0.02), **PLATEAU)
    (_, x, before, *_), (_, end, _, after, _) = [s for s in seen if s[0]][:2]
    w = before["X", "Ae"].double()
    assert w.sum(0) == pytest.approx(78.4, rel=1e-5)
    age = torch.arange(60, 0, -1).double()  # of the spikes of each step, in ms
    p = (x["X"][:, 0].flatten(1).double() * torch.exp(-age / 1310)[:, None]).sum(0)
    i = int(end["plateau"][0, 0].argmax())
    grown = w[:, i] + 0.02 * p
    w[:, i] = grown * w[:, i].sum() / grown.sum()
    assert w[:, i].max() < 1
    assert torch.allclose(after["X", "Ae"].double(), w, rtol=0, atol=1e-6)


@_needs("BTSP")
def test_plateaus_without_a_rate_change_nothing(script):
    assert _run(script, nu=(0.0, 0.0), **PLATEAU)["weight_change"] < 1e-6
    assert _run(script, nu=(0.02, 0.02), **PLATEAU)["weight_change"] > 1e-3


def _inhibition(rate, start=120.0, largest=480.0):
    learns = dict(strength=start, rate=rate, target_rate=5.0, largest=largest)
    return dict(rule="DiehlAndCook", nu=(0.0, 1e-2), x_tar=0.1), dict(inhibition=learns)


@_needs("InhibitorySTDP")
def test_inhibition_that_learns_nothing_is_the_fixed_one(script):
    # Although its two connections and one layer are built again.
    rule, options = _inhibition(0.0)
    a, b = _run(script, **rule), _run(script, **rule, options=options)
    assert b.pop("inhibition_mean") == 120
    assert b.pop("inhibition_at_0") == b.pop("inhibition_at_largest") == 0
    assert _same(a, b) and a["weight_change"] > 1e-3
    c = _run(script, **rule, options=_inhibition(2000.0)[1])  # enough to be felt
    assert c["inhibition_mean"] != 120 and c["weight_change"] != a["weight_change"]
    d = _run(script, **rule, options=_inhibition(2000.0, largest=121.0)[1])
    assert d["inhibition_at_largest"] > 0 and d["inhibition_at_0"] > 0


@_needs("InhibitorySTDP")
def test_inhibition_after_a_digit_is_that_of_the_equations(script, monkeypatch):
    # Agnes et al. 2020, eq. 17, by hand from the spikes of the two layers.
    seen = _record(script, monkeypatch, "Ae", "Ai")
    rule, options = _inhibition(5.0)
    _run(script, **rule, options=options)
    training = [s for s in seen if s[0]]
    assert len(training) == N
    others = 1 - torch.eye(100).double()
    for k, (_, _, before, after, spiked) in enumerate(training):
        size = -before["Ai", "Ae"].double()
        assert torch.equal(size, 120 * others) == (k == 0)
        keep = math.exp(-1 / 20)
        alpha = 2 * 5 * 1e-3 / (1 - keep)
        x_i, x_e = torch.zeros(100).double(), torch.zeros(100).double()
        for s_i, s_e in zip(spiked["Ai"], spiked["Ae"]):
            x_i, x_e = keep * x_i + s_i, keep * x_e + s_e
            size += 5.0 * (torch.outer(x_i, s_e) + torch.outer(s_i, x_e - alpha))
            size = size.clamp(0, 480) * others
        assert torch.allclose(-after["Ai", "Ae"].double(), size, rtol=0, atol=2e-3)
    measured = [s for s in seen if not s[0]]
    for _, _, before, after, _ in measured:
        for w in (before, after):
            assert torch.equal(w["Ai", "Ae"], training[-1][3]["Ai", "Ae"])


def test_strength_of_the_fixed_inhibition(script, monkeypatch):
    at = lambda strength: dict(inhibition=dict(strength=strength))  # noqa: E731
    seen = _record(script, monkeypatch)
    a, b = _run(script), _run(script, options=at(120.0))
    assert _same(a, b)
    seen.clear()
    _run(script, options=at(3.0))
    assert all(w["Ai", "Ae"].min() == -3 for _, _, w, *_ in seen)


def _core(x, before, spiked, add):
    """Weights after one digit by hand: only a target spike changes them, by the trace."""
    w, trace = before["X", "Ae"].double(), torch.zeros(784).double()
    for s_x, s_e in zip(x["X"][:, 0].flatten(1).double(), spiked["Ae"]):
        trace = trace * math.exp(-1 / 20)
        trace = trace + s_x if add else torch.where(s_x > 0, s_x, trace)
        w = (w + 1e-2 * torch.outer(trace, s_e.double())).clamp(0, 1)
    return w


@pytest.mark.parametrize("add", [False, True])
def test_a_network_without_normalization_or_adaptation(script, monkeypatch, add):
    # Every weight of every digit by hand, so neither part is still there.
    seen = _record(script, monkeypatch, "Ae")
    options = dict(without=["normalization", "adaptation"])
    options["input_traces"] = "add" if add else "set"
    result = _run(script, nu=(0.0, 1e-2), options=options)
    training, measured = [s for s in seen if s[0]], [s for s in seen if not s[0]]
    assert training[0][2]["X", "Ae"].sum(0) == pytest.approx(78.4, rel=1e-5)
    for _, x, before, after, spiked in training:
        w = _core(x, before, spiked, add)
        assert torch.allclose(after["X", "Ae"].double(), w, rtol=0, atol=1e-5)
    last = training[-1][3]["X", "Ae"]
    assert last.sum(0).max() > 79 and result["theta_mean"] == 0
    assert all(torch.equal(s[2]["X", "Ae"], last) for s in measured)


def test_each_part_can_be_left_out_alone(script, monkeypatch):
    seen = _record(script, monkeypatch, "Ae")
    a = _run(script, options=dict(without=["normalization"]))
    sums = [s[3]["X", "Ae"].sum(0) for s in seen]
    assert a["theta_mean"] > 0 and (sums[-1] - 78.4).abs().max() > 0.1
    seen.clear()
    b = _run(script, options=dict(without=["adaptation"]))
    assert b["theta_mean"] == 0
    assert all((s[3]["X", "Ae"].sum(0) - 78.4).abs().max() < 1e-3 for s in seen)
    assert _same(_run(script), _run(script, options=dict(without=[])))


def test_the_two_rules_meet_where_their_formulas_do(script):
    # Without weakening, x_tar and mu the two formulas are one. In the network they still
    # differ in the trace that they read, unless it is given.
    pair = dict(rule="PostPre", nu=(0.0, 1e-2))
    paper = dict(rule="DiehlAndCook", nu=(0.0, 1e-2), x_tar=0.0, mu=0.0)
    run = lambda rule, **o: _run(script, **rule, options=o)  # noqa: E731
    same, other = run(pair, input_traces="set"), run(pair, input_traces="add")
    assert _same(run(pair), same) and _same(run(paper), other)
    assert _same(run(paper, input_traces="set"), same)
    assert same["weight_change"] != other["weight_change"]


def test_weights_are_saved(script, monkeypatch, tmp_path):
    seen = _record(script, monkeypatch)
    _run(script, options=dict(weights_to=tmp_path / "w.npy"))
    saved = torch.from_numpy(np.load(tmp_path / "w.npy"))
    assert torch.equal(saved, seen[-1][3]["X", "Ae"])
    assert [f.name for f in tmp_path.iterdir()] == ["w.npy"]


def test_options_that_do_not_go_together(script):
    for wrong in (dict(without=["inhibition"]), dict(input_traces="both")):
        with pytest.raises(ValueError, match="without="):
            _run(script, options=wrong)
    with pytest.raises(ValueError, match="keeps the sum"):
        _run(script, options=dict(plateau_label=True, without=["normalization"]))
    with pytest.raises(ValueError, match="not as both"):
        _run(script, clamp=True, options=dict(plateau_label=True))
    with pytest.raises(ValueError, match="needs --rule DiehlAndCook"):
        _run(script, options=_inhibition(1.0)[1])


def test_command_line_writes_the_options_down(script, monkeypatch, tmp_path):
    got = []
    scores = dict.fromkeys(("all_activity", "proportion", "own_groups"), 0.5)
    monkeypatch.setattr(script, "run", lambda *a, **kw: got.append(kw) or scores)
    monkeypatch.setattr(script, "load", lambda root: None)
    head = "x run --rule DiehlAndCook --nu 0 0.01 --rule_arg x_tar=0.1 --intensity 128"
    head += f" --n_train 100 --seed 0 --measure_on test --data . --out {tmp_path}"
    learns = dict(strength=30.0, rate=0.5, target_rate=5.0, largest=480.0)
    for line, options, name in (
        ("", {}, "DiehlAndCook_0_0.01_0.1_test"),
        ("--inh 30", {"inhibition": {"strength": 30.0}}, "DiehlAndCook_0_0.01_0.1_30_"),
        (
            "--inh 30 --learn_inhibition 0.5 5 480",
            {"inhibition": learns},
            "DiehlAndCook_0_0.01_0.1_30_0.5_5_480_",
        ),
        (
            "--plateau_label",
            {"plateau_label": True},
            "DiehlAndCook_plateau_0_0.01_0.1_",
        ),
        (
            "--no_normalization --no_adaptation --input_traces set --arm A",
            {"without": ["normalization", "adaptation"], "input_traces": "set"},
            "A_0_0.01_0.1_test",
        ),
    ):
        monkeypatch.setattr("sys.argv", (head + " " + line).split())
        before = set(tmp_path.iterdir())
        script.main()
        (file,) = set(tmp_path.iterdir()) - before
        result = json.loads(file.read_text())
        assert file.name.startswith(name) and got.pop() == options
        assert {k: result[k] for k in script.OPTIONS if k in result} == options
        with pytest.raises(SystemExit) as stop:  # a finished run is kept
            script.main()
        assert stop.value.code is None and not got


def test_no_learning_keeps_the_weights(script):
    assert _run(script, nu=(0.0, 0.0))["weight_change"] < 1e-6
    assert _run(script)["weight_change"] > 1e-3


def test_number_of_digits_is_checked_first(script):
    for n in (0, 15, 70):
        with pytest.raises(ValueError, match="multiple of 10, at most 60"):
            script.run(None, (0, 0), {}, False, 128, n, 0, "test", _data())


def _result(n, seed, accuracy, nu=(0.0, 0.1), arm="A", clamp=False, **options):
    scores = dict.fromkeys(("all_activity", "proportion", "own_groups"), accuracy)
    same = dict(rule="R", rule_args={}, intensity=128, protocol={}, measure_on="test")
    head = dict(arm=arm, nu=nu, clamp_label=clamp, n_train=n, seed=seed)
    return dict(**head, **same, **scores, **options, seconds_per_example=0.1)


def test_table(script):
    runs = [_result(100, 0, 0.4), _result(100, 1, 0.5), _result(300, 0, 0.6)]
    runs += [
        _result(300, 1, 0.5),
        _result(1000, 0, 0.52),
        _result(100, 0, 0.9, clamp=True),
        _result(100, 0, 0.8, arm="B", plateau_label=True),
    ]
    text = script.table(runs)
    free, clamped = text.split("## Rules that get the label")
    row = next(x for x in free.splitlines() if x.startswith("| A"))
    assert "0.450 (0.071; 0.400 to 0.500; 2)" in row and "0.550 (0.071" in row
    assert row.endswith("| 300 | not reached | not reached |")
    assert "0.900" not in free and "0.900" in clamped
    assert "0.800" not in free and "0.800" in clamped
    assert script.digits_for(0.5, {100: 0.4, 300: 0.55, 1000: 0.45}) == "300*"


@pytest.mark.parametrize(
    "second, message",
    [
        (_result(100, 1, 0.5, nu=(0.0, 0.2)), "different settings"),
        (_result(100, 1, 0.5, inhibition={"strength": 3.0}), "different settings"),
        (_result(100, 0, 0.5), "one seed more than once"),
    ],
)
def test_table_refuses_runs_that_do_not_belong_together(script, second, message):
    with pytest.raises(ValueError, match=message):
        script.table([_result(100, 0, 0.4), second])
