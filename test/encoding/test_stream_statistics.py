"""
Statistics of the spikes that ``PoissonStream`` and ``BernoulliStream`` make one step at
a time, against exact probabilities and against the encoders that make the whole train
at once.

Limits: ``Z`` = 5 standard errors (SE). The docstring of each test gives its sample size
and the formula of the SE. A correct stream fails one comparison with a chance of about
6e-7 (normal distribution). The file makes about 320 comparisons per device, so with new seeds
or another torch version all of them pass except with a chance of about 2e-4 per device.

Exact probabilities: the gaps between spikes are independent draws from one distribution
(``gap_probabilities``), and the first gap is counted from the start, so that a gap of
``g`` puts the first spike at step index ``g - 1``. This is a renewal process, and
``chance_of_a_spike`` follows from it. Steps are numbered from 1 in the formulas.
"""

import math

import pytest
import test_encoding
import torch

from bindsnet.encoding import BernoulliStream, PoissonStream, bernoulli, poisson

Z = 5.0
# On a GPU the draws are others, and the regular trains have code of their own there.
DEVICES = ["cpu"] + ["cuda"] * torch.cuda.is_available()

# Gap lengths in steps and the probability of each, for (hz, dt, true_poisson).
gap_probabilities = test_encoding.TestPoissonStatistics._gap_probabilities


def check(error, se, what):
    """Every comparison of this file goes through here."""
    assert abs(error) <= Z * se, f"{what}: {error:.3g} is {error / se:.1f} SE"


def run(stream, steps):
    """A new train of ``stream``, ``[steps, batch, *shape]``."""
    first = stream[0]
    spikes = torch.empty(steps, *first.shape, dtype=torch.bool, device=first.device)
    spikes[0] = first
    for t in range(1, steps):
        spikes[t] = stream[t]
    return spikes.cpu()


def chance_of_a_spike(prob, steps):
    """
    ``u[i]``, the probability of a spike at step ``i``, where ``u[0]`` = 1 is the start.
    A spike at step ``i`` follows one at step ``i - k`` by a gap of ``k``.
    """
    u = torch.zeros(steps + 1, dtype=torch.float64)
    u[0] = 1
    for i in range(1, steps + 1):
        k = min(i, len(prob))
        u[i] = prob[:k] @ u[i - k : i].flip(0)
    return u


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dt", [1.0, 0.5])
@pytest.mark.parametrize("true_poisson", [False, True])
def test_rate_and_gaps(true_poisson, dt, device):
    """
    Rate, mean gap and coefficient of variation (CV) of the gaps at 5, 20, 100 and
    400 Hz.

    Sample size: ``n`` = 2,500 inputs per rate for 2,000 steps, which is 12,500 spikes
    or a little less in the smallest case (5 Hz, ``dt`` 0.5).

    A window of ``T`` steps misses the gaps that do not end in it, mostly long ones, so
    the gaps seen are shorter than the real ones. The expected values here are those of
    the window: a gap of ``k`` with probability ``prob[k]`` is seen once for every spike
    (or start) at steps 0 to ``T - k``, so ``prob[k] * sum(u[0 : T - k + 1])`` times per
    input. No gap that is seen is left out of the comparison.

    SE: each value is a function ``f`` of the means over the inputs of the number of
    gaps, their sum and their sum of squares. To first order the SE is ``s / sqrt(n)``,
    with ``s`` the standard deviation over the inputs of the gradient of ``f`` times
    these three numbers. The inputs are independent, the gaps in one window are not.

    Wrong changes that fail: ``dt`` left out; the chance per step as
    1 - exp(-rate * dt / 1000); a gap of 0 not made 1; the next gap counted from one
    step too late; the regular trains in place of the Poisson process, and the reverse.
    """
    rates, n, steps = [5.0, 20.0, 100.0, 400.0], 2_500, 2_000
    torch.manual_seed(0)
    datum = torch.tensor(rates).unsqueeze(1).expand(-1, n)
    spikes = run(
        PoissonStream(datum, dt=dt, true_poisson=true_poisson, device=device), steps
    )

    for hz, trains in zip(rates, spikes.unbind(1)):
        k, prob = gap_probabilities(hz, dt, true_poisson)
        k, prob = k[:steps], prob[:steps]
        starts = chance_of_a_spike(prob, steps).cumsum(0)
        seen = prob * starts[steps - k.long()]
        expected = torch.stack([seen.sum(), (k * seen).sum(), (k**2 * seen).sum()])

        # The gaps of all inputs in one row; the first of an input is its first time.
        inputs, times = trains.T.nonzero().unbind(1)
        times = times.double() + 1
        gaps = times.clone()
        gaps[1:] -= torch.where(inputs[1:] == inputs[:-1], times[:-1], 0.0)
        sums = torch.stack(
            [torch.bincount(inputs, gaps**i, minlength=n) for i in range(3)]
        )

        for what, f in {
            "rate": lambda count, total, squares: count / steps,
            "mean gap": lambda count, total, squares: total / count,
            "CV": lambda count, total, squares: (
                (squares * count / total**2 - 1).sqrt()
            ),
        }.items():
            at = expected.clone().requires_grad_()
            value = f(*at)
            value.backward()
            se = (at.grad @ sums).std().item() / math.sqrt(n)
            error = f(*sums.mean(1)) - value.detach()
            check(error.item(), se, f"{what} at {hz} Hz")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("true_poisson", [False, True])
def test_chance_of_a_spike_at_each_step(true_poisson, device):
    """
    Every step of a Poisson process has the same chance of a spike; the regular trains
    start nearly silent. ``stream[0]`` starts a second train with the same chances,
    independent of the first: an input spikes at step ``i`` of both with probability
    ``u[i]**2``.

    Sample size: ``n`` = 100,000 inputs at each of 40 steps, at 200 Hz. SE of a share of
    inputs with probability ``p``: ``sqrt(p * (1 - p) / n)``.

    Wrong changes that fail: the first gap starts one step late or early; the regular
    trains not started again at ``stream[0]``; ``stream[0]`` repeats the
    train before.
    """
    n, steps, hz = 100_000, 40, 200.0
    u = chance_of_a_spike(gap_probabilities(hz, 1.0, true_poisson)[1], steps)[1:]
    torch.manual_seed(1)
    rates = torch.full((10, n // 10), hz)
    stream = PoissonStream(rates, true_poisson=true_poisson, device=device)
    first, second = run(stream, steps), run(stream, steps)
    for what, spikes, p in [
        ("first train", first, u),
        ("second train", second, u),
        ("both trains", first & second, u**2),
    ]:
        error = spikes.flatten(1).double().mean(1) - p
        se = (p * (1 - p) / n).sqrt()
        for t in range(steps):
            check(error[t].item(), se[t].item(), f"{what}, step {t}")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["regular", "poisson", "bernoulli"])
def test_independence(kind, device):
    """
    No correlation between neighbouring inputs, between neighbouring samples of the
    batch and, for the two processes without memory, between consecutive steps.

    Sample size: 50 samples of 200 inputs for 100 steps, each with a mean chance of a
    spike of about 0.1; ``n`` = 9,950 pairs of inputs, 9,800 pairs of samples, or
    990,000 pairs of steps.

    ``d`` is a spike (0 or 1) minus its probability. The sum of ``d * d'`` over the
    steps of two independent trains has mean 0 and variance ``sum(C**2)``, with ``C``
    the covariance of the steps of one train: ``C[i, j] = u[i] * (u[j - i] - u[j])``
    for ``i <= j``. The SE of the sum over ``n`` pairs is ``sqrt(n * sum(C**2))``, for
    pairs of steps without memory ``sqrt(n) * p * (1 - p)``. Both are exact. An input
    belongs to two pairs, but the products of these are not correlated.

    Wrong changes that fail: one draw shared by all samples of a batch, by all inputs of
    a sample, or by two steps.
    """
    samples, inputs, steps, p = 50, 200, 100, 0.1
    torch.manual_seed(2)
    if kind == "bernoulli":
        stream = BernoulliStream(torch.full((samples, inputs), p), device=device)
    else:
        rates = torch.full((samples, inputs), 1000 * p)
        stream = PoissonStream(rates, true_poisson=kind == "poisson", device=device)
    # A Bernoulli process and a Poisson process in steps are the same thing.
    prob = gap_probabilities(1000 * p, 1.0, kind != "regular")[1]
    u = chance_of_a_spike(prob, steps)
    d = run(stream, steps).double() - u[1:, None, None]

    i = torch.arange(1, steps + 1)
    lag = i - i[:, None]
    C = (u[i][:, None] * (u[lag.abs()] - u[i])).triu()
    C = C + C.triu(1).T
    for what, a, b in [
        ("neighbouring inputs", d[:, :, 1:], d[:, :, :-1]),
        ("neighbouring samples", d[:, 1:], d[:, :-1]),
    ]:
        se = math.sqrt(a[0].numel() * (C**2).sum().item())
        check((a * b).sum().item(), se, what)
    if kind != "regular":
        products = d[1:] * d[:-1]
        se = math.sqrt(products.numel()) * p * (1 - p)
        check(products.sum().item(), se, "consecutive steps")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("max_prob", [1.0, 0.4])
def test_bernoulli_rate(max_prob, device):
    """
    The chance of a spike is ``max_prob`` times the value, after a sample with a value
    above 1 is divided by its own largest value. The other samples stay as they are.

    Sample size: ``n`` = 200,000 per value (1,000 inputs, 200 steps). SE of a share with
    probability ``p``: ``sqrt(p * (1 - p) / n)``, so ``p`` 0 or 1 must be exact.

    Wrong changes that fail: the batch divided by its largest value, all samples or only
    those above 1; every sample divided by its largest value; no division; ``max_prob``
    left out; the probability as 1 - exp(-p).
    """
    values = torch.tensor([[0.0, 0.1, 0.5, 0.8], [0.0, 0.5, 1.0, 2.0], [0, 1, 3, 4]])
    scale = torch.tensor([1.0, 2.0, 4.0])
    n, steps = 200_000, 200
    torch.manual_seed(3)
    datum = values.unsqueeze(2).expand(-1, -1, n // steps)
    spikes = run(BernoulliStream(datum, max_prob=max_prob, device=device), steps)
    shares = spikes.double().mean((0, 3))
    for sample in range(3):
        for value, share in zip(values[sample], shares[sample]):
            p = max_prob * (value / scale[sample]).item()
            se = math.sqrt(p * (1 - p) / n)
            check(share.item() - p, se, f"value {value:g} of sample {sample}")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["regular", "poisson", "bernoulli"])
def test_same_spike_counts_as_the_encoder(kind, device):
    """
    The number of spikes of an input has the same distribution as with the encoder.

    Sample size: ``n`` = 50,000 inputs from each, 50 steps, 5 spikes per input or a
    little less. With ``a`` and ``b`` inputs that have a given count,
    ``sum((a - b)**2 / (a + b))`` over the counts follows a chi-squared distribution
    with one degree of freedom less than there are counts (rare counts, ``a + b`` < 20,
    are taken together). Its probability is turned into the standard normal value with
    the same probability, so the limit is ``Z`` with an SE of 1.

    Wrong changes that fail: the first gap starts one step late or early; the next gap
    counted from one step too late; the chance as 1 - exp(-p).
    """
    n, steps, p = 50_000, 50, 0.1
    torch.manual_seed(4)
    if kind == "bernoulli":
        datum = torch.full((10, n // 10), p)
        stream = BernoulliStream(datum, device=device)
        encoded = bernoulli(datum, time=steps, spike_dtype=torch.bool)
    else:
        options = dict(true_poisson=kind == "poisson")
        datum = torch.full((10, n // 10), 1000 * p)
        stream = PoissonStream(datum, device=device, **options)
        encoded = poisson(datum, time=steps, spike_dtype=torch.bool, **options)
    a, b = (
        torch.bincount(spikes.sum(0).flatten(), minlength=steps + 1).double()
        for spikes in (run(stream, steps), encoded)
    )
    rare = a + b < 20
    a, b = (torch.cat([x[~rare], x[rare].sum().view(1)]) for x in (a, b))
    a, b = a[a + b > 0], b[a + b > 0]
    chi2 = ((a - b) ** 2 / (a + b)).sum()
    degrees = torch.tensor((len(a) - 1) / 2, dtype=torch.float64)
    z = -torch.special.ndtri(torch.special.gammaincc(degrees, chi2 / 2))
    check(z.item(), 1.0, "spike counts")


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("true_poisson", [False, True])
def test_rate_zero_is_silent(true_poisson, device):
    """
    An input of rate 0 never spikes, in two trains of 1,000 steps, also in a sample that
    has nothing else; its neighbour of 100 Hz does. No limit is needed: a correct stream
    leaves the neighbour silent with a chance below 1e-45.

    Wrong change that fails: for the regular trains, the gap of 0 made 1 for these
    inputs too; for the Poisson process, any chance above 0.01 at rate 0.
    """
    torch.manual_seed(5)
    rates = torch.tensor([[0.0, 0.0], [0.0, 100.0]])
    stream = PoissonStream(rates, true_poisson=true_poisson, device=device)
    for _ in range(2):
        assert torch.equal(run(stream, 1_000).any(0), rates > 0)
