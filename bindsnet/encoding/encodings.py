import os
import sys
import warnings
from typing import Optional

import torch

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
    time = int(time / dt)
    shape = list(datum.shape)
    datum = torch.tensor(datum, device=device)
    quantile = torch.quantile(datum, 1 - sparsity)
    s = torch.zeros([time, *shape], device=device)
    s[0] = torch.where(datum > quantile, torch.ones(shape), torch.zeros(shape))
    return s.to(spike_dtype)


def repeat(datum: torch.Tensor, time: int, dt: float = 1.0, **kwargs) -> torch.Tensor:
    # language=rst
    """
    :param datum: Repeats a tensor along a new dimension in the 0th position for
        ``int(time / dt)`` timesteps.
    :param time: Tensor of shape ``[n_1, ..., n_k]``.
    :param dt: Simulation time step.
    :return: Tensor of shape ``[time, n_1, ..., n_k]`` of repeated data along the 0-th
        dimension.
    """
    time = int(time / dt)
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
    # Setting kwargs.
    max_prob = kwargs.get("max_prob", 1.0)

    assert 0 <= max_prob <= 1, "Maximum firing probability must be in range [0, 1]"
    assert (datum >= 0).all(), "Inputs must be non-negative"

    shape, size = datum.shape, datum.numel()
    datum = datum.flatten().to(device)

    if time is not None:
        time = int(time / dt)

    # Normalize inputs and rescale (spike probability proportional to input intensity).
    if datum.max() > 1.0:
        datum /= datum.max()

    # Make spike data from Bernoulli sampling.
    if time is None:
        spikes = torch.bernoulli(max_prob * datum).to(device)
        spikes = spikes.view(*shape)
    else:
        spikes = torch.bernoulli(max_prob * datum.repeat([time, 1]))
        spikes = spikes.view(time, *shape)

    return spikes.to(spike_dtype)


def poisson(
    datum: torch.Tensor,
    time: int,
    dt: float = 1.0,
    device="cpu",
    approx=False,
    spike_dtype: Optional[torch.dtype] = None,
    **kwargs,
) -> torch.Tensor:
    # language=rst
    """
    Generates Poisson-distributed spike trains based on input intensity. Inputs must be
    non-negative, and give the firing rate in Hz. Inter-spike intervals (ISIs) for
    non-negative data incremented by one to avoid zero intervals while maintaining ISI
    distributions.

    :param datum: Tensor of shape ``[n_1, ..., n_k]``.
    :param time: Length of Poisson spike train per input variable.
    :param dt: Simulation time step.
    :param device: target destination of poisson spikes.
    :param approx: Bool: use alternate faster, less accurate computation.
    :param spike_dtype: Type of the returned spikes, ``torch.bool`` or
        ``torch.uint8``. Unset means ``torch.uint8`` with a ``FutureWarning``: the
        default becomes ``torch.bool`` in 0.4.0.
    :return: Tensor of shape ``[time, n_1, ..., n_k]`` of Poisson-distributed spikes.
    """
    spike_dtype = _spike_dtype(spike_dtype, "poisson")
    assert (datum >= 0).all(), "Inputs must be non-negative"

    # Get shape and size of data.
    shape, size = datum.shape, datum.numel()
    datum = datum.flatten().to(device)
    time = int(time / dt)

    if approx:
        # random normal power awful approximation
        x = torch.randn((time, size), device=device).abs()
        x = torch.pow(x, (datum * 0.11 + 5) / 50)
        y = torch.tensor(x < 0.6, dtype=torch.bool, device=device)

        return y.view(time, *shape).to(spike_dtype)
    else:
        # Compute firing rates in seconds as function of data intensity,
        # accounting for simulation time step.
        rate = torch.zeros(size, device=device)
        rate[datum != 0] = 1 / datum[datum != 0] * (1000 / dt)

        # Create Poisson distribution and sample inter-spike intervals
        # (incrementing by 1 to avoid zero intervals).
        dist = torch.distributions.Poisson(rate=rate, validate_args=False)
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
    assert (datum >= 0).all(), "Inputs must be non-negative"

    shape, size = datum.shape, datum.numel()
    datum = datum.flatten().to(device)
    time = int(time / dt)

    # Create spike times in order of decreasing intensity.
    datum /= datum.max()
    times = torch.zeros(size)
    times[datum != 0] = 1 / datum[datum != 0]
    times *= time / times.max()  # Extended through simulation time.
    times = torch.ceil(times).long()

    # Create spike times tensor (one spike per neuron whose time lies in
    # ``(0, time)``; vectorised form of the per-neuron loop).
    spikes = torch.zeros(time, size, device=device, dtype=spike_dtype)
    fire = (times > 0) & (times < time)
    idx = fire.nonzero(as_tuple=False).squeeze(1)
    spikes[(times[fire] - 1).to(device), idx.to(device)] = 1

    return spikes.reshape(time, *shape)
