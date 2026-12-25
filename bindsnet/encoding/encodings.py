import os
import sys
import warnings
from typing import Optional

import torch

from bindsnet.utils import time_steps

_ENCODING_DIR = os.path.dirname(os.path.abspath(__file__))


def _caller_stacklevel() -> int:
    # language=rst
    """
    ``stacklevel`` for a warning raised in :func:`_spike_dtype` that points at the
    first caller outside ``bindsnet/encoding`` (so ``Encoder.__call__`` and the
    loaders are skipped and the user's own line is reported).
    """
    level, frame = 2, sys._getframe(2)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
        _ENCODING_DIR + os.sep
    ):
        frame, level = frame.f_back, level + 1
    return level


def _spike_dtype(spike_dtype: Optional[torch.dtype], name: str) -> torch.dtype:
    # language=rst
    """
    Resolve the ``spike_dtype`` argument of the spike encoders.

    ``None`` keeps the old ``torch.uint8`` output and warns that the default becomes
    ``torch.bool`` in BindsNET 0.4.0 (deprecated in 0.3.6). Spike values are the same
    with either type; only arithmetic on the returned tensor differs.
    """
    if spike_dtype is None:
        warnings.warn(
            f"bindsnet.encoding.{name} returns torch.uint8 spikes by default; "
            "from BindsNET 0.4.0 the default becomes torch.bool (deprecated in 0.3.6). "
            "With torch.bool, `1 - spikes` raises an error and `spikes + spikes` is a "
            "logical OR, not a count. Pass spike_dtype=torch.bool to use the new type "
            "now, or spike_dtype=torch.uint8 to keep the old one and silence this "
            "warning.",
            FutureWarning,
            stacklevel=_caller_stacklevel(),
        )
        return torch.uint8
    if spike_dtype not in (torch.bool, torch.uint8):
        raise ValueError(
            f"spike_dtype must be torch.bool or torch.uint8, not {spike_dtype}"
        )
    return spike_dtype


# What an encoder works out from its input before it makes spikes. The streams in
# ``streams.py`` use the same functions.


def _single_spikes(datum: torch.Tensor, sparsity: float) -> torch.Tensor:
    # Which inputs spike in the first step.
    return datum > torch.quantile(datum, 1 - sparsity)


def _bernoulli_probability(datum: torch.Tensor, max_prob: float) -> torch.Tensor:
    # Probability of a spike in a step.
    assert 0 <= max_prob <= 1, "Maximum firing probability must be in range [0, 1]"
    assert (datum >= 0).all(), "Inputs must be non-negative"

    # Normalize inputs and rescale (spike probability proportional to input intensity).
    if datum.max() > 1.0:
        datum = datum / datum.max()
    return max_prob * datum


def _poisson_probability(datum: torch.Tensor, dt: float) -> torch.Tensor:
    # Probability of a spike in a step, of a Poisson process with rates in Hz.
    assert (datum >= 0).all(), "Inputs must be non-negative"
    spike_prob = datum * (dt / 1000)
    if (spike_prob > 1).any():
        raise ValueError(
            f"A Poisson train has at most one spike per step, so rates must not be "
            f"above 1000 / dt = {1000 / dt:g} Hz; the highest is {datum.max():g} "
            f"Hz. Lower the rates or dt, or pass true_poisson=False for the trains "
            f"of the versions before 0.4.0, which stay below the rate asked for."
        )
    return spike_prob


def _poisson_mean_gap(datum: torch.Tensor, dt: float) -> torch.Tensor:
    # Mean number of steps between the spikes of the regular trains, from rates in Hz;
    # 0 where the rate is 0.
    assert (datum >= 0).all(), "Inputs must be non-negative"
    rate = torch.zeros(datum.shape, device=datum.device)
    rate[datum != 0] = 1 / datum[datum != 0] * (1000 / dt)
    return rate


def _rank_order_times(datum: torch.Tensor, time: int) -> torch.Tensor:
    # Step of the spike of each input, counted from 1, in order of decreasing intensity;
    # 0 for an input without a spike.
    assert (datum >= 0).all(), "Inputs must be non-negative"
    datum = datum / datum.max()
    times = torch.zeros(datum.shape, device=datum.device)
    times[datum != 0] = 1 / datum[datum != 0]
    times *= time / times.max()  # Extended through simulation time.
    times = torch.ceil(times).long()
    return torch.where((times > 0) & (times < time), times, 0)


def single(
    datum: torch.Tensor,
    time: int,
    dt: float = 1.0,
    sparsity: float = 0.5,
    device="cpu",
    spike_dtype: Optional[torch.dtype] = None,
    **kwargs,
) -> torch.Tensor:
    # language=rst
    """
    Generates timing based single-spike encoding. Spike occurs earlier if the
    intensity of the input feature is higher. Features whose value is lower than
    the threshold remain silent.

    :param datum: Tensor of shape ``[n_1, ..., n_k]``.
    :param time: Length of the input and output.
    :param dt: Simulation time step.
    :param sparsity: Sparsity of the input representation. 0 for no spikes and 1 for all
        spikes.
    :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
        ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
        default becomes ``torch.bool`` in 0.4.0.
    :return: Tensor of shape ``[time, n_1, ..., n_k]``.
    """
    spike_dtype = _spike_dtype(spike_dtype, "single")
    time = time_steps(time, dt)
    shape = list(datum.shape)
    datum = torch.tensor(datum, device=device)
    s = torch.zeros([time, *shape], device=device)
    s[0] = _single_spikes(datum, sparsity)
    return s.to(spike_dtype)


def repeat(datum: torch.Tensor, time: int, dt: float = 1.0, **kwargs) -> torch.Tensor:
    # language=rst
    """
    :param datum: Repeats a tensor along a new dimension in the 0th position for
        ``time / dt`` timesteps.
    :param time: Tensor of shape ``[n_1, ..., n_k]``.
    :param dt: Simulation time step.
    :return: Tensor of shape ``[time, n_1, ..., n_k]`` of repeated data along the 0-th
        dimension.
    """
    time = time_steps(time, dt)
    return datum.repeat([time, *([1] * len(datum.shape))])


def bernoulli(
    datum: torch.Tensor,
    time: Optional[int] = None,
    dt: float = 1.0,
    device="cpu",
    spike_dtype: Optional[torch.dtype] = None,
    **kwargs,
) -> torch.Tensor:
    # language=rst
    """
    Generates Bernoulli-distributed spike trains based on input intensity. Inputs must
    be non-negative. Spikes correspond to successful Bernoulli trials, with success
    probability equal to (normalized in [0, 1]) input value.

    :param datum: Tensor of shape ``[n_1, ..., n_k]``.
    :param time: Length of Bernoulli spike train per input variable.
    :param dt: Simulation time step.
    :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
        ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
        default becomes ``torch.bool`` in 0.4.0.
    :return: Tensor of shape ``[time, n_1, ..., n_k]`` of Bernoulli-distributed spikes.

    Keyword arguments:

    :param float max_prob: Maximum probability of spike per Bernoulli trial.
    """
    spike_dtype = _spike_dtype(spike_dtype, "bernoulli")
    shape = datum.shape
    spike_prob = _bernoulli_probability(
        datum.flatten().to(device), kwargs.get("max_prob", 1.0)
    )

    if time is not None:
        time = time_steps(time, dt)

    # Make spike data from Bernoulli sampling.
    if time is None:
        spikes = torch.bernoulli(spike_prob)
        spikes = spikes.view(*shape)
    else:
        spikes = torch.bernoulli(spike_prob.repeat([time, 1]))
        spikes = spikes.view(time, *shape)

    return spikes.to(spike_dtype)


def poisson(
    datum: torch.Tensor,
    time: int,
    dt: float = 1.0,
    device="cpu",
    approx=False,
    spike_dtype: Optional[torch.dtype] = None,
    true_poisson: bool = True,
    **kwargs,
) -> torch.Tensor:
    # language=rst
    """
    Generates Poisson spike trains based on input intensity. Inputs must be
    non-negative, and give the firing rate in Hz.

    Each step is a draw of its own, with probability ``rate * dt / 1000`` of a spike: a
    Poisson process in steps of ``dt``, with at most one spike per step. The rate is
    exact from the first step on. The coefficient of variation of the gaps between
    spikes (standard deviation divided by mean) is ``sqrt(1 - rate * dt / 1000)``, which
    is near 1, the value of a Poisson process, when spikes are rare.

    ``true_poisson=False`` gives the trains of the versions before 0.4.0, which are
    **not** a Poisson process but more regular. Their gaps, counted in time steps, are
    drawn from a Poisson distribution with mean ``m = 1000 / (rate * dt)``, so their
    coefficient of variation is ``1 / sqrt(m)``: 0.07 at 5 Hz and 0.32 at 100 Hz with
    ``dt=1``. Two more effects follow:

    - The first gap is counted from the start, so the first steps are nearly silent and
      a train has up to half a spike less than ``rate`` times its length: 4.5 instead of
      5 at 20 Hz over 250 ms.
    - A gap of 0 becomes 1, which lowers high rates: with ``dt=1``, 400 Hz gives 387 Hz
      and 1000 Hz gives 731 Hz.

    :param datum: Tensor of shape ``[n_1, ..., n_k]``.
    :param time: Length of the spike train per input variable.
    :param dt: Simulation time step.
    :param device: target destination of poisson spikes.
    :param approx: Bool: use a rough approximation instead, whatever ``true_poisson``
        says.
    :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
        ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
        default becomes ``torch.bool`` in 0.4.0.
    :param true_poisson: ``True`` for a Poisson process, where a rate above
        ``1000 / dt`` Hz (one spike per step) raises an error; ``False`` for the more
        regular trains of the versions before 0.4.0.
    :return: Tensor of shape ``[time, n_1, ..., n_k]`` of spikes.
    """
    spike_dtype = _spike_dtype(spike_dtype, "poisson")
    assert (datum >= 0).all(), "Inputs must be non-negative"

    # Get shape and size of data.
    shape, size = datum.shape, datum.numel()
    datum = datum.flatten().to(device)
    time = time_steps(time, dt)

    if approx:
        # random normal power awful approximation
        x = torch.randn((time, size), device=device).abs()
        x = torch.pow(x, (datum * 0.11 + 5) / 50)
        y = torch.tensor(x < 0.6, dtype=torch.bool, device=device)

        return y.view(time, *shape).to(spike_dtype)
    elif true_poisson:
        spikes = torch.bernoulli(_poisson_probability(datum, dt).expand(time, size))
        return spikes.view(time, *shape).to(spike_dtype)
    else:
        # Create Poisson distribution and sample inter-spike intervals
        # (incrementing by 1 to avoid zero intervals).
        dist = torch.distributions.Poisson(
            rate=_poisson_mean_gap(datum, dt), validate_args=False
        )
        intervals = dist.sample(sample_shape=torch.Size([time + 1]))
        intervals[:, datum != 0] += (intervals[:, datum != 0] == 0).float()

        # Calculate spike times by cumulatively summing over time dimension.
        times = torch.cumsum(intervals, dim=0).long()
        times[times >= time + 1] = 0

        # Create tensor of spikes.
        spikes = torch.zeros(time + 1, size, device=device, dtype=spike_dtype)
        spikes[times, torch.arange(size)] = 1
        spikes = spikes[1:]

        return spikes.view(time, *shape)


def rank_order(
    datum: torch.Tensor,
    time: int,
    dt: float = 1.0,
    device="cpu",
    spike_dtype: Optional[torch.dtype] = None,
    **kwargs,
) -> torch.Tensor:
    # language=rst
    """
    Encodes data via a rank order coding-like representation. One spike per neuron,
    temporally ordered by decreasing intensity. Inputs must be non-negative.

    :param datum: Tensor of shape ``[n_samples, n_1, ..., n_k]``.
    :param time: Length of rank order-encoded spike train per input variable.
    :param dt: Simulation time step.
    :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
        ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
        default becomes ``torch.bool`` in 0.4.0.
    :return: Tensor of shape ``[time, n_1, ..., n_k]`` of rank order-encoded spikes.
    """
    spike_dtype = _spike_dtype(spike_dtype, "rank_order")
    shape, size = datum.shape, datum.numel()
    time = time_steps(time, dt)
    times = _rank_order_times(datum.flatten().to(device), time)

    # Create spike times tensor (at most one spike per neuron; vectorised form of the
    # per-neuron loop).
    spikes = torch.zeros(time, size, device=device, dtype=spike_dtype)
    idx = times.nonzero(as_tuple=False).squeeze(1)
    spikes[times[idx] - 1, idx] = 1

    return spikes.reshape(time, *shape)
