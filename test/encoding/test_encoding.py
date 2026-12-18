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
    ``spike_dtype`` (deprecated default, 0.3.6): unset keeps ``torch.uint8`` and warns
    that the default becomes ``torch.bool`` in 0.4.0; ``torch.bool`` and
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
            with pytest.warns(FutureWarning, match="0.4.0") as record:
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
