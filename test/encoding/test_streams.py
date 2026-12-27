"""
Streams (``bindsnet.encoding.streams``): input made one step at a time during a run. Here:
equality with the encoders, ``Network.run``, errors and memory. The statistics of the random
ones are in ``test_stream_statistics.py``.
"""

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from bindsnet.encoding import (
    BernoulliStream,
    PoissonStream,
    RankOrderStream,
    RepeatStream,
    SingleStream,
    Stream,
    bernoulli,
    poisson,
    rank_order,
    repeat,
    single,
)
from bindsnet.learning.MCC_learning import PostPre
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import CSRMNodes, IFNodes, Input, LIFNodes
from bindsnet.network.topology import Connection, MulticompartmentConnection
from bindsnet.network.topology_features import Weight

DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()
STEPS = 30


def _steps(stream, n=STEPS):
    return torch.stack([stream[t].clone() for t in range(n)])


def _batch(batch=3, shape=(2, 5), scale=1.0, zeros=True):
    torch.manual_seed(1)
    # Samples of different brightness: their largest values differ.
    x = torch.rand(batch, *shape) * torch.linspace(0.4, 1, batch).view(-1, 1, 1)
    if zeros:
        x[x < 0.1] = 0
    return x * scale


class TestEqualToTheEncoder:
    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("dt", [1.0, 0.5])
    @pytest.mark.parametrize("name", ["single", "repeat", "rank_order"])
    def test_deterministic(self, name, dt, device):
        # Every sample gets the spikes that the encoder gives it alone.
        # Wrong changes that fail: spikes one step late; the largest value or the quantile
        # taken over the batch; ``time`` without ``dt``; ``repeat`` as bool.
        x = _batch()
        kw = dict(time=STEPS * dt, dt=dt, device=device, spike_dtype=torch.bool)
        encode, stream = {
            "single": (
                lambda s: single(s, sparsity=0.3, **kw),
                SingleStream(x, sparsity=0.3, device=device),
            ),
            "repeat": (
                lambda s: repeat(s, time=STEPS * dt, dt=dt).to(device),
                RepeatStream(x, device=device),
            ),
            "rank_order": (
                lambda s: rank_order(s, **kw),
                RankOrderStream(x, time=STEPS * dt, dt=dt, device=device),
            ),
        }[name]
        expected = torch.stack([encode(s) for s in x], dim=1)
        spikes = _steps(stream)
        assert expected.any()
        assert spikes.dtype == expected.dtype
        assert torch.equal(spikes, expected)

    def test_rank_order_by_hand(self):
        # The encoder and the stream share the code of the spike times, so this compares
        # both with numbers worked out by hand. 1 / intensity is 1, 2 and 4, stretched so
        # that the largest is 8, the length: spikes in the 2nd and the 4th step, and none
        # for the weakest input, whose spike would come in the last step.
        # Wrong change that fails: ``times <= time`` in ``_rank_order_times``.
        x = torch.tensor([1.0, 0.5, 0.25, 0.0])
        expected = [[1, 0], [3, 1]]
        spikes = rank_order(x, time=8, spike_dtype=torch.bool)
        assert spikes.nonzero().tolist() == expected
        spikes = _steps(RankOrderStream(x.unsqueeze(0), time=8), 8)[:, 0]
        assert spikes.nonzero().tolist() == expected

    @pytest.mark.parametrize("device", DEVICES)
    @pytest.mark.parametrize("name", ["rank_order", "poisson"])
    def test_double_precision(self, name, device):
        # Data made with NumPy is in double precision. These intensities and rates have no
        # rounding error in either precision, so the spikes are those of single precision.
        # (On a GPU the two precisions draw other random numbers.)
        # Wrong change that fails: gaps or times in single precision whatever the input.
        x = torch.tensor([[1.0, 0.5, 0.25, 0.0, 0.125, 0.5]])
        if name == "poisson":
            x, kw = x * 500, dict(device=device, true_poisson=False)
            encode, stream = poisson, PoissonStream
        else:
            kw = dict(device=device, time=STEPS)
            encode, stream = rank_order, RankOrderStream
        got = []
        for datum in (x.double(), x):
            torch.manual_seed(5)
            kw_encoder = {**kw, "time": STEPS, "spike_dtype": torch.bool}
            got.append((encode(datum, **kw_encoder), _steps(stream(datum, **kw))))
        for double, float_ in zip(*got, strict=True):
            assert double.any() and not double[..., 3].any()
            if name == "rank_order" or device == "cpu":
                assert torch.equal(double, float_)

    @pytest.mark.parametrize("name", ["bernoulli", "poisson"])
    def test_one_draw_per_step_repeats_the_encoder_on_a_cpu(self, name):
        # The encoder draws the steps one after the other from the same generator, so one
        # seed gives the same bits. On a GPU it does not; there only the statistics agree.
        # Wrong changes that fail: ``dt`` or ``max_prob`` left out; one draw for the whole
        # batch.
        x = _batch(scale=1.0 if name == "bernoulli" else 400.0)
        torch.manual_seed(5)
        if name == "bernoulli":
            expected = bernoulli(x, time=STEPS, max_prob=0.7, spike_dtype=torch.bool)
            stream = BernoulliStream(x, max_prob=0.7)
        else:
            expected = poisson(x, time=STEPS / 2, dt=0.5, spike_dtype=torch.bool)
            stream = PoissonStream(x, dt=0.5)
        torch.manual_seed(5)
        spikes = _steps(stream)
        assert expected.any() and spikes.dtype == torch.bool
        assert torch.equal(spikes, expected)


def _streams(device="cpu"):
    """Each stream, twice the same, as a function that makes it."""

    def seeded(cls, x, **kw):
        return lambda: cls(
            x, device=device, generator=torch.Generator(device).manual_seed(3), **kw
        )

    x, rates = _batch(), _batch(scale=300.0)
    return {
        "bernoulli": seeded(BernoulliStream, x),
        "poisson": seeded(PoissonStream, rates),
        "poisson_regular": seeded(PoissonStream, rates, true_poisson=False),
        "rank_order": lambda: RankOrderStream(x, time=STEPS, device=device),
        "single": lambda: SingleStream(x, device=device),
        "repeat": lambda: RepeatStream(x, device=device),
    }


NAMES = list(_streams())


class TestStream:
    @pytest.mark.parametrize("name", NAMES)
    def test_generator_and_caller_data(self, name):
        # Wrong changes that fail: the generator not passed on, for the first gap or for
        # the later ones; ``RepeatStream`` without its own copy of the data.
        make = _streams()[name]
        torch.manual_seed(0)
        before = torch.get_rng_state()
        expected = _steps(make())
        assert torch.equal(torch.get_rng_state(), before)
        assert torch.equal(_steps(make()), expected)

        x = _batch()
        stream = RepeatStream(x)
        x.zero_()
        assert stream[0].any()

    @pytest.mark.parametrize("name", NAMES)
    def test_a_step_is_not_kept_by_the_stream(self, name):
        # The layer keeps the step as its spikes, and ``load_state_dict`` writes there.
        # Wrong change that fails: ``RepeatStream`` or ``SingleStream`` gives out the
        # tensor it keeps.
        make = _streams()[name]
        expected, stream = _steps(make()), make()
        for _ in range(2):  # the second time from step 0 again
            for t in range(STEPS):
                stream[t].fill_(True)
        if name not in ("bernoulli", "poisson", "poisson_regular"):
            assert torch.equal(_steps(stream), expected)
        kept = [x for x in vars(stream).values() if isinstance(x, torch.Tensor)]
        x = stream[0]
        assert all(x.data_ptr() != k.data_ptr() for k in kept)

    def test_one_step_at_a_time(self):
        # Wrong change that fails: the check of ``t`` removed; ``stream[0:5]`` then gives
        # one step, and ``stream[-1]`` any step.
        for name, make in _streams().items():
            for t in (slice(0, 5), -1, 1.0):
                with pytest.raises(IndexError, match="one step at a time"):
                    make()[t]

    def test_steps_of_the_regular_trains_come_in_order(self):
        # Wrong change that fails: the check left out, which skips or repeats steps.
        stream = _streams()["poisson_regular"]()
        with pytest.raises(ValueError, match="in order"):
            stream[3]
        stream[0]
        stream[1]
        for t in (1, 3):
            with pytest.raises(ValueError, match="step 2 or 0 is next"):
                stream[t]
        stream[2]
        stream[0]
        stream[1]

    def test_rank_order_ends(self):
        # Wrong change that fails: no end, so a longer run gets silence without a message.
        stream = _streams()["rank_order"]()
        stream[STEPS - 1]
        with pytest.raises(IndexError, match="of 30 steps"):
            stream[STEPS]

    def test_wrong_data_is_refused(self):
        # Wrong change that fails: any of these checks removed.
        for cls in (BernoulliStream, PoissonStream, SingleStream, RepeatStream):
            with pytest.raises(ValueError, match="unsqueeze"):
                cls(torch.rand(5))
        for true_poisson in (True, False):
            with pytest.raises(AssertionError, match="non-negative"):
                PoissonStream(torch.tensor([[-1.0]]), true_poisson=true_poisson)
        with pytest.raises(ValueError, match="1000 / dt"):
            PoissonStream(torch.tensor([[1001.0]]))
        PoissonStream(torch.tensor([[1001.0]]), dt=0.5)

    @pytest.mark.parametrize("device", DEVICES)
    def test_extreme_rates_of_the_regular_trains(self, device):
        # Wrong changes that fail: gaps without an upper limit, which overflow and fire at
        # a wrong step; an endless rate, whose mean gap is 0, taken for a rate of 0.
        rates = torch.tensor([[0.0, 1e-38, 1e-9, 1e9, float("inf")]])
        stream = PoissonStream(rates, true_poisson=False, device=device)
        assert _steps(stream).sum(0).tolist() == [[0, 0, 0, STEPS, STEPS]]


def _network(shape=(2, 5), dt=1.0, device="cpu"):
    torch.manual_seed(2)
    network = Network(dt=dt)
    network.add_layer(Input(shape=shape, traces=True), "X")
    network.add_layer(LIFNodes(n=6, traces=True, thresh=-60.0), "Y")
    weight = Weight(
        "weight",
        value=torch.rand(torch.Size(shape).numel(), 6) * 6,
        range=[0.0, 8.0],
        nu=(1e-2, 1e-2),
        learning_rule=PostPre,
    )
    network.add_connection(
        MulticompartmentConnection(
            network.layers["X"], network.layers["Y"], device, [weight]
        ),
        "X",
        "Y",
    )
    for name in "XY":
        network.add_monitor(Monitor(network.layers[name], ["s"]), name)
    network.to(device)
    return network


def _result(network):
    return {
        "X": network.monitors["X"].get("s"),
        "Y": network.monitors["Y"].get("s"),
        "v": network.layers["Y"].v,
        "x": network.layers["X"].x,
        "w": network.connections["X", "Y"].pipeline[0].value,
    }


def _assert_same(a, b):
    a, b = _result(a), _result(b)
    assert a["Y"].any()
    for k in a:
        assert torch.equal(a[k], b[k]), k


class TestNetworkRun:
    @pytest.mark.parametrize(
        "device,one_step", [("cpu", True)] + [(d, False) for d in DEVICES]
    )
    @pytest.mark.parametrize("name", NAMES)
    def test_same_run_as_with_a_tensor(self, name, device, one_step):
        # Two runs, so that the second one starts the stream again.
        # Wrong changes that fail: the stream asked for step ``t + 1``, or for a step
        # more than once; the batch size not taken from the stream.
        make = _streams(device)[name]
        expected, network = _network(device=device), _network(device=device)
        collected, stream = make(), make()
        for _ in range(2):
            x = _steps(collected)
            expected.run({"X": x}, time=STEPS, one_step=one_step)
            network.run({"X": stream}, time=STEPS, one_step=one_step)
        assert network.batch_size == 3
        _assert_same(network, expected)

    @pytest.mark.parametrize("steps", [1, STEPS])
    def test_tensors_without_a_batch(self, steps):
        # ``[n]`` for a run of one step and ``[time, n]``: streams are left out of the loop
        # that gives tensors their batch dimension.
        # Wrong change that fails: either of the two does not get it.
        torch.manual_seed(4)
        x = torch.rand(STEPS, 10) < 0.4
        expected, network = _network(shape=(10,)), _network(shape=(10,))
        expected.run({"X": x.unsqueeze(1)}, time=STEPS)
        for part in x if steps == 1 else [x]:
            network.run({"X": part}, time=steps)
        _assert_same(network, expected)

    def test_permuted_data(self):
        # Images as [batch, height, width, channels], permuted, into an older connection.
        # Wrong change that fails: ``RepeatStream`` keeps the order in memory.
        x = torch.rand(2, 4, 3, 2).permute(0, 3, 1, 2)
        network = Network()
        network.add_layer(Input(shape=(2, 4, 3)), "X")
        network.add_layer(LIFNodes(n=5), "Y")
        network.add_connection(Connection(network.layers["X"], network.layers["Y"]))
        for stream in (RepeatStream(x), PoissonStream(x), SingleStream(x)):
            network.run({"X": stream}, time=2)

    def test_a_layer_with_a_window(self):
        # ``CSRMNodes`` take steps of shape [batch, window, *shape].
        # Wrong change that fails: the window left out of the shape that is asked for.
        x = torch.rand(3, 4, 5) * 20

        def network():
            network = Network()
            layer = CSRMNodes(n=5, res_window_size=4)
            network.add_monitor(Monitor(network.add_layer(layer, "C"), ["s"]), "C")
            return network

        a, b = network(), network()
        a.run({"C": repeat(x, STEPS)}, time=STEPS)
        b.run({"C": RepeatStream(x)}, time=STEPS)
        spikes = a.monitors["C"].get("s")
        assert spikes.any()
        assert torch.equal(b.monitors["C"].get("s"), spikes)
        with pytest.raises(ValueError, match=r"\[3, 5\].*\[3, 4, 5\]"):
            b.run({"C": RepeatStream(x[:, 0])}, time=2)

    def test_input_added_to_that_of_a_connection(self):
        # A stream straight into a layer that also gets spikes. By hand: these cells add up
        # their input, twice the current and, one step late, the first spikes of X.
        # Wrong change that fails: the input replaces that of the connection.
        summed = Network()
        summed.add_layer(Input(2), "X")
        summed.add_layer(IFNodes(2, thresh=1e3, rest=0.0, reset=0.0), "Y")
        summed.add_connection(
            MulticompartmentConnection(
                summed.layers["X"],
                summed.layers["Y"],
                "cpu",
                [Weight("weight", value=torch.tensor([[1.0, 2.0], [3.0, 4.0]]))],
            ),
            "X",
            "Y",
        )
        spikes = RepeatStream(torch.ones(1, 2, dtype=torch.bool))
        summed.run({"X": spikes, "Y": RepeatStream(torch.tensor([[10.0, 20.0]]))}, 2)
        assert summed.layers["Y"].v.tolist() == [[24.0, 46.0]]

        # And next to a tensor, in a network that learns.
        torch.manual_seed(4)
        x = torch.rand(STEPS, 3, 2, 5) < 0.3
        current = torch.rand(3, 6) * 5
        expected, network = _network(), _network()
        expected.run({"X": x, "Y": repeat(current, STEPS)}, time=STEPS)
        network.run({"X": x, "Y": RepeatStream(current)}, time=STEPS)
        _assert_same(network, expected)

    def test_batch_size_changes_between_runs(self):
        network = _network()
        for batch in (1, 4, 2):
            network.run({"X": PoissonStream(torch.full((batch, 2, 5), 50.0))}, time=3)
            assert network.batch_size == batch
            assert network.layers["Y"].v.shape == (batch, 6)
            network.reset_state_variables()

    def test_a_stream_of_ones_own(self):
        # The case of a file of events that is read step by step.
        class Events(Stream):
            def __init__(self, events):
                super().__init__(batch_size=1, shape=(2, 5))
                self.events = events

            def step(self, t):
                spikes = torch.zeros(1, 2, 5, dtype=torch.bool)
                for step, i, j in self.events:
                    if step == t:
                        spikes[0, i, j] = True
                return spikes

        network = _network()
        network.run({"X": Events([(0, 1, 4), (2, 0, 0)])}, time=4)
        spikes = network.monitors["X"].get("s")
        assert spikes.nonzero().tolist() == [[0, 0, 1, 4], [2, 0, 0, 0]]

        # Wrong change that fails: the shape of a step not checked. A step without its
        # batch dimension, or with one sample for many, would spread over the batch.
        class Wrong(Events):
            def step(self, t):
                return super().step(t)[0]

        with pytest.raises(ValueError, match=r"Wrong gave .*\[2, 5\].*\[1, 2, 5\]"):
            network.run({"X": Wrong([])}, time=1)

    def test_wrong_streams_are_refused(self):
        # Wrong change that fails: any of the checks in ``Network._check_streams``
        # removed. Without them ``dt`` changes the rate, and one stream for two layers
        # gives them different spikes, both without a message.
        rates = torch.full((3, 2, 5), 50.0)
        network = _network()
        stream = PoissonStream(rates)
        for wrong, message in [
            ({"X": PoissonStream(rates.view(3, 10))}, r"\[3, 10\].*\[3, 2, 5\]"),
            ({"X": PoissonStream(rates, dt=0.5)}, "dt=0.5.*dt=1.0"),
            ({"X": RankOrderStream(rates, time=9, dt=2.0)}, "dt=2.0.*dt=1.0"),
            (
                {"X": stream, "Y": RepeatStream(torch.ones(2, 6))},
                r"'Y'.*\[2, 6\].*\[3, 6\]",
            ),
            (
                {"Y": torch.ones(4, 2, 6), "X": stream},
                r"'X'.*\[3, 2, 5\].*\[2, 2, 5\]",
            ),
        ]:
            with pytest.raises(ValueError, match=message):
                network.run(wrong, time=2)
        assert network.batch_size == 1  # nothing was changed yet

        two = Network()
        two.add_layer(Input(shape=(2, 5)), "A")
        two.add_layer(Input(shape=(2, 5)), "B")
        with pytest.raises(ValueError, match="'A' and 'B' have the same stream"):
            two.run({"A": stream, "B": stream}, time=2)

        # A step of the network other than 1, and streams that do not depend on it.
        network = _network(dt=0.5)
        network.run({"X": PoissonStream(rates, dt=0.5)}, time=2)
        network.run({"X": BernoulliStream(rates)}, time=2)


class _LargestTensor(TorchDispatchMode):
    """The number of bytes of the largest tensor that any operation returns."""

    bytes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for x in tree_leaves(out):
            if isinstance(x, torch.Tensor):
                self.bytes = max(self.bytes, x.untyped_storage().nbytes())
        return out


class TestMemory:
    @pytest.mark.parametrize("name", ["bernoulli", "poisson", "poisson_regular"])
    def test_memory_does_not_grow_with_the_run(self, name):
        # No tensor made for a run is larger than 8 bytes for each input (the step of the
        # next spike, as float64), however long the run, and the stream holds at most three
        # of them. The encoder needs at least 1 byte for each input and step.
        # Wrong change that fails: a stream that calls the encoder for the whole run.
        n = 4096
        make = {
            "bernoulli": lambda x: BernoulliStream(x),
            "poisson": lambda x: PoissonStream(x * 100),
            "poisson_regular": lambda x: PoissonStream(x * 100, true_poisson=False),
        }[name]

        def held(stream):
            tensors = [x for x in vars(stream).values() if isinstance(x, torch.Tensor)]
            return sum(x.untyped_storage().nbytes() for x in tensors)

        for steps in (10, 200):
            network = Network()
            network.add_layer(Input(n=n), "X")
            with _LargestTensor() as largest:
                stream = make(torch.rand(1, n))
                network.run({"X": stream}, time=steps)
            assert largest.bytes <= 8 * n
            assert held(stream) <= (8 + 4 + 4) * n

        with _LargestTensor() as largest:
            poisson(torch.rand(1, n) * 100, time=200, spike_dtype=torch.bool)
        assert largest.bytes >= 200 * n
