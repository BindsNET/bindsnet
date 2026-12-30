import math
import warnings

import pytest
import torch

from bindsnet.encoding import *


class TestEncodings:
    """
    Tests all stable encoding functions and generators.
    """

    def test_bernoulli(self):
        for n in [1, 100]:  # number of nodes in layer
            for t in [1, 100]:  # number of timesteps
                for m in [0.1, 1.0]:  # maximum spiking probability
                    datum = torch.empty(n).uniform_(0, m)
                    spikes = bernoulli(datum, time=t, max_prob=m)

                    assert spikes.size() == torch.Size((t, n))

    def test_multidim_bernoulli(self):
        for shape in [[5, 5], [10, 10], [25, 25]]:  # shape of nodes in layer
            for t in [1, 100]:  # number of timesteps
                for m in [0.1, 1.0]:  # maximum spiking probability
                    datum = torch.empty(shape).uniform_(0, m)
                    spikes = bernoulli(datum, time=t, max_prob=m)

                    assert spikes.size() == torch.Size((t, *shape))

    def test_bernoulli_loader(self):
        for s in [1, 100]:  # number of data samples
            for n in [1, 100]:  # number of nodes in layer
                for m in [0.1, 1.0]:  # maximum spiking probability
                    for t in [1, 100]:  # number of timesteps
                        data = torch.empty(s, n).uniform_(0, 1)
                        spike_loader = bernoulli_loader(data, time=t, max_prob=m)

                        for i, spikes in enumerate(spike_loader):
                            assert spikes.size() == torch.Size((t, n))

    def test_bernoulli_loader_max_prob(self):
        # Regression test (PR #743): bernoulli_loader must honor the ``max_prob``
        # keyword argument. Previously it read ``kwargs.get("dt")``, which never
        # exists in kwargs (``dt`` is a named parameter), so max_prob was silently
        # ignored and the spike rate stayed at 1.0 regardless of the argument.
        torch.manual_seed(0)

        # All-ones input over many trials: the empirical spike rate should track
        # max_prob, not the dt default of 1.0.
        data = torch.ones(1, 20000)
        for m in [0.0, 0.25, 0.5, 0.75]:
            spikes = next(bernoulli_loader(data, time=1, max_prob=m))
            assert abs(spikes.float().mean().item() - m) < 0.02

        # dt must not leak into max_prob: with dt set but max_prob explicit,
        # the rate follows max_prob.
        spikes = next(bernoulli_loader(data, time=1, dt=0.5, max_prob=0.3))
        assert abs(spikes.float().mean().item() - 0.3) < 0.02

        # Back-compat: omitting max_prob defaults to 1.0.
        spikes = next(bernoulli_loader(data, time=1))
        assert spikes.float().mean().item() == 1.0

    def test_poisson(self):
        for n in [1, 100]:  # number of nodes in layer
            for t in [1000]:  # number of timesteps
                datum = torch.empty(n).uniform_(20, 100)  # Generate firing rates.
                spikes = poisson(datum, time=t)  # Encode as spikes.

                assert spikes.size() == torch.Size((t, n))

    def test_poisson_loader(self):
        for s in [1, 10]:  # number of data samples
            for n in [1, 100]:  # number of nodes in layer
                for t in [1000]:  # number of timesteps
                    data = torch.empty(s, n).uniform_(20, 100)  # Generate firing rates.
                    spike_loader = poisson_loader(data, time=t)  # Encode as spikes.

                    for i, spikes in enumerate(spike_loader):
                        assert spikes.size() == torch.Size((t, n))


class TestSpikeDtype:
    """
    ``spike_dtype`` (deprecated default, 0.4.0): unset keeps ``torch.uint8`` and warns
    that the default becomes ``torch.bool`` in 0.5.0; ``torch.bool`` and
    ``torch.uint8`` give the same spike values; anything else is refused.
    """

    @staticmethod
    def _calls():
        torch.manual_seed(0)
        img = torch.rand(6, 7)
        rates = img * 128
        return {
            "single": lambda **kw: single(img, time=20, **kw),
            "bernoulli": lambda **kw: bernoulli(img, time=20, **kw),
            "bernoulli_no_time": lambda **kw: bernoulli(img, **kw),
            "poisson": lambda **kw: poisson(rates, time=20, **kw),
            "poisson_approx": lambda **kw: poisson(rates, time=20, approx=True, **kw),
            "rank_order": lambda **kw: rank_order(img.clone(), time=20, **kw),
            "SingleEncoder": lambda **kw: SingleEncoder(time=20, **kw)(img),
            "BernoulliEncoder": lambda **kw: BernoulliEncoder(time=20, **kw)(img),
            "PoissonEncoder": lambda **kw: PoissonEncoder(time=20, **kw)(rates),
            "RankOrderEncoder": lambda **kw: RankOrderEncoder(time=20, **kw)(
                img.clone()
            ),
            "bernoulli_loader": lambda **kw: next(
                bernoulli_loader(img.unsqueeze(0), time=20, **kw)
            ),
            "poisson_loader": lambda **kw: next(
                poisson_loader(rates.unsqueeze(0), time=20, **kw)
            ),
            "rank_order_loader": lambda **kw: next(
                rank_order_loader(img.clone().unsqueeze(0), time=20, **kw)
            ),
        }

    def test_default_is_uint8_and_warns_at_the_callers_line(self):
        for name, call in self._calls().items():
            with pytest.warns(
                FutureWarning, match="from 0.5.0 the default is"
            ) as record:
                spikes = call()
            assert spikes.dtype == torch.uint8, name
            # The warning names this file, not bindsnet's encoder or loader code.
            future = [w for w in record if issubclass(w.category, FutureWarning)]
            assert len(future) == 1, name
            assert future[0].filename == __file__, name

    def test_explicit_dtype_is_silent_and_values_match(self):
        for name, call in self._calls().items():
            out = {}
            for dtype in (torch.uint8, torch.bool):
                torch.manual_seed(1)
                with warnings.catch_warnings():
                    warnings.simplefilter("error", FutureWarning)
                    out[dtype] = call(spike_dtype=dtype)
                assert out[dtype].dtype == dtype, name
            torch.manual_seed(1)
            with pytest.warns(FutureWarning):
                default = call()
            assert torch.equal(out[torch.bool].to(torch.uint8), out[torch.uint8]), name
            assert torch.equal(default, out[torch.uint8]), name
            assert out[torch.bool].any() or name.startswith("single"), name

    def test_other_dtypes_are_refused(self):
        for name, call in self._calls().items():
            with pytest.raises(ValueError, match="spike_dtype"):
                call(spike_dtype=torch.float32)


class TestCallerData:
    """
    An encoder leaves the tensor it is given as it was.
    """

    @pytest.mark.parametrize("encode", [bernoulli, rank_order])
    def test_input_is_unchanged(self, encode):
        # Wrong change that fails: ``datum /= datum.max()`` in the encoder.
        datum = torch.tensor([[2.0, 4.0], [8.0, 16.0]])
        before = datum.clone()
        encode(datum, time=10, spike_dtype=torch.bool)
        assert torch.equal(datum, before)

    @pytest.mark.parametrize("loader", [bernoulli_loader, rank_order_loader])
    def test_loader_leaves_the_data_set_unchanged(self, loader):
        # Wrong change that fails: ``datum /= datum.max()`` in the encoder. The loaders
        # pass views of the data set, so every sample was scaled by its own maximum.
        data = torch.tensor([[2.0, 4.0], [8.0, 16.0]])
        before = data.clone()
        for _ in loader(data, time=10, spike_dtype=torch.bool):
            pass
        assert torch.equal(data, before)


class TestPoissonStatistics:
    """
    Rate and regularity of the trains of ``poisson``, against the exact distribution of
    the gaps between spikes. Regularity is the coefficient of variation (CV) of the
    gaps: their standard deviation ``sd`` divided by their mean ``m``.

    Sample size: one train of ``STEPS`` = 2,000,000 steps per rate. That gives about
    ``STEPS * rate * dt / 1000`` gaps: 5,000 in the smallest case (5 Hz, ``dt`` 0.5) and
    800,000 in the largest (400 Hz, ``dt`` 1; 775,000 for the regular trains).

    Limits: ``Z`` = 5 standard errors, computed from that sample size. A correct encoder
    with another seed or torch version fails one comparison with a chance of about 6e-7,
    or 2e-6 for the CV with the fewest gaps. For independent gaps with skewness ``S`` and kurtosis ``K`` (3 for a normal
    distribution), to first order:

    - spikes per step in ``STEPS`` steps: ``sd / sqrt(m**3 * STEPS)``
    - CV of ``n`` gaps: ``CV * sqrt(((K - 1) / 4 - S * CV + CV**2) / n)``
    """

    STEPS = 2_000_000
    RATES = [5.0, 20.0, 100.0, 400.0]
    Z = 5.0

    @staticmethod
    def _gap_probabilities(hz, dt, true_poisson):
        """Gap lengths in steps, and the probability of each."""
        p = hz * dt / 1000
        # A longer gap has a probability below 1e-17 with either distribution.
        k = torch.arange(1, int(40 / p) + 1, dtype=torch.float64)
        if true_poisson:
            return k, p * (1 - p) ** (k - 1)
        # Poisson-distributed with mean 1 / p; a gap of 0 becomes 1.
        prob = torch.exp(-k * math.log(p) - 1 / p - torch.lgamma(k + 1))
        prob[0] += math.exp(-1 / p)
        return k, prob

    @pytest.mark.parametrize("dt", [1.0, 0.5])
    @pytest.mark.parametrize("true_poisson", [False, True])
    def test_rate_and_regularity(self, true_poisson, dt):
        # Wrong changes that fail with ``true_poisson``: the argument is ignored; the
        # chance per step without ``dt``, or as 1 - exp(-rate * dt / 1000). Without it:
        # the argument is always on; a gap of 0 is not made 1.
        torch.manual_seed(0)
        spikes = poisson(
            torch.tensor(self.RATES),
            time=self.STEPS * dt,
            dt=dt,
            true_poisson=true_poisson,
            spike_dtype=torch.bool,
        )
        assert spikes.shape == (self.STEPS, len(self.RATES))
        for hz, train in zip(self.RATES, spikes.unbind(1)):
            k, prob = self._gap_probabilities(hz, dt, true_poisson)
            assert abs(prob.sum().item() - 1) < 1e-9
            m = (k * prob).sum().item()
            sd = ((k - m) ** 2 * prob).sum().sqrt().item()
            S, K = ((((k - m) / sd) ** i * prob).sum().item() for i in (3, 4))
            cv = sd / m

            gaps = train.nonzero().squeeze(1).diff().double()
            rate_error = train.double().mean().item() - 1 / m
            cv_error = (gaps.std() / gaps.mean()).item() - cv
            rate_se = sd / math.sqrt(m**3 * self.STEPS)
            cv_se = cv * math.sqrt(((K - 1) / 4 - S * cv + cv**2) / len(gaps))
            assert abs(rate_error) < self.Z * rate_se, f"rate at {hz} Hz"
            assert abs(cv_error) < self.Z * cv_se, f"CV at {hz} Hz"

    @pytest.mark.parametrize("true_poisson", [False, True])
    def test_chance_of_a_spike_at_each_step(self, true_poisson):
        # In a Poisson process every step has the same chance. The regular trains count
        # their first gap from the start, so their first steps are nearly silent.
        # Sample size: 100,000 inputs at each of 40 steps; limit: ``Z`` binomial standard
        # errors of the share of inputs that spike.
        # Wrong changes that fail: the train starts one step late; one draw shared by all
        # inputs; for the regular trains, too few gaps to fill the train.
        n, steps, hz = 100_000, 40, 200.0
        torch.manual_seed(0)
        spikes = poisson(
            torch.full((n,), hz),
            time=steps,
            true_poisson=true_poisson,
            spike_dtype=torch.bool,
        )
        # A spike at step i follows one at step i - k (or the start) by a gap of k.
        _, prob = self._gap_probabilities(hz, 1.0, true_poisson)
        chance = [1.0]
        for i in range(1, steps + 1):
            chance.append(
                sum(prob[k - 1].item() * chance[i - k] for k in range(1, i + 1))
            )
        for i, c in enumerate(chance[1:]):
            limit = self.Z * math.sqrt(c * (1 - c) / n)
            assert abs(spikes[i].double().mean().item() - c) < limit, f"step {i}"

    def test_a_rate_above_one_spike_per_step_is_refused(self):
        # Wrong change that fails: the check removed.
        rates = torch.tensor([10.0, 1001.0])
        with pytest.raises(ValueError, match="1000 / dt.*true_poisson=False"):
            poisson(rates, time=10, spike_dtype=torch.bool)
        poisson(rates, time=10, dt=0.5, spike_dtype=torch.bool)
        poisson(rates, time=10, true_poisson=False, spike_dtype=torch.bool)

    def test_poisson_process_is_the_default(self):
        # Wrong change that fails: ``true_poisson=False`` as the default of ``poisson`` or
        # of ``PoissonEncoder``.
        rates = torch.full((1, 50), 100.0)
        kwargs = dict(time=200, spike_dtype=torch.bool)
        calls = [
            lambda **kw: poisson(rates[0], **kwargs, **kw),
            lambda **kw: PoissonEncoder(**kwargs, **kw)(rates[0]),
            lambda **kw: next(poisson_loader(rates, **kwargs, **kw)),
        ]
        for call in calls:
            out = []
            for kw in ({}, dict(true_poisson=True), dict(true_poisson=False)):
                torch.manual_seed(0)
                out.append(call(**kw))
            assert torch.equal(out[0], out[1])
            assert not torch.equal(out[0], out[2])

    def test_approx_is_used_when_asked_for(self):
        # Wrong change that fails: ``true_poisson``, on by default, checked before
        # ``approx``.
        rates = torch.full((50,), 100.0)
        kwargs = dict(time=200, approx=True, spike_dtype=torch.bool)
        torch.manual_seed(0)
        expected = torch.randn(200, 50).abs() ** ((rates * 0.11 + 5) / 50) < 0.6
        for encode in (
            lambda: poisson(rates, **kwargs),
            lambda: PoissonEncoder(**kwargs)(rates),
        ):
            torch.manual_seed(0)
            assert torch.equal(encode(), expected)

    def test_true_poisson_through_encoder_and_loader(self):
        # Wrong change that fails: the loader or the encoder drops the argument.
        rates = torch.tensor([[0.0, 50.0], [100.0, 1000.0]])
        kwargs = dict(time=200, dt=0.5, true_poisson=True, spike_dtype=torch.bool)
        torch.manual_seed(0)
        expected = poisson(rates, **kwargs)
        assert expected.shape == (400, 2, 2)
        assert not expected[:, 0, 0].any()
        torch.manual_seed(0)
        assert torch.equal(PoissonEncoder(**kwargs)(rates), expected)
        torch.manual_seed(0)
        loaded = next(poisson_loader(rates.unsqueeze(0), **kwargs))
        assert torch.equal(loaded, expected)


class TestDeviceAndLoaderOptions:
    """
    Every encoder works with ``device="cuda"``, and a loader passes all its options on.
    """

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    @pytest.mark.parametrize("input_device", ["cpu", "cuda"])
    @pytest.mark.parametrize("encode", [single, rank_order])
    def test_spikes_on_the_gpu_equal_those_on_the_cpu(self, encode, input_device):
        # Wrong change that fails: ``torch.ones(shape)`` in ``single`` or
        # ``torch.zeros(size)`` in ``rank_order`` without ``device``.
        torch.manual_seed(0)
        datum = torch.rand(6, 7) * 9
        datum[0, 0] = 0
        expected = encode(datum, time=50, spike_dtype=torch.bool)
        assert expected.any()
        spikes = encode(
            datum.to(input_device), time=50, device="cuda", spike_dtype=torch.bool
        )
        assert spikes.device.type == "cuda"
        assert torch.equal(spikes.cpu(), expected)

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    @pytest.mark.parametrize(
        "loader, encode, options",
        [
            (bernoulli_loader, bernoulli, dict(max_prob=0.5)),
            (poisson_loader, poisson, dict(approx=True)),
            (poisson_loader, poisson, dict(true_poisson=True)),
            (rank_order_loader, rank_order, dict()),
        ],
    )
    def test_loader_passes_its_options_on(self, loader, encode, options, device):
        # Wrong change that fails: a loader that leaves out ``device`` (on a machine
        # with a GPU) or one of ``options``.
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        data = torch.rand(2, 6, 7) * 100
        options = dict(time=50, device=device, spike_dtype=torch.bool, **options)
        torch.manual_seed(0)
        expected = [encode(datum, **options) for datum in data]
        torch.manual_seed(0)
        loaded = list(loader(data, **options))
        assert len(loaded) == len(expected)
        for spikes, e in zip(loaded, expected):
            assert spikes.device.type == device
            assert torch.equal(spikes, e)
