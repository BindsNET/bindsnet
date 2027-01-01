from typing import Iterable, Optional

import torch

from bindsnet.encoding.encodings import (
    _bernoulli_probability,
    _poisson_mean_gap,
    _poisson_probability,
    _rank_order_times,
    _single_spikes,
)
from bindsnet.utils import time_steps


class Stream:
    # language=rst
    """
    Input that is made one time step at a time while the network runs. It goes into the
    ``inputs`` of ``Network.run`` where a tensor of shape ``[time, batch, n_1, ..., n_k]``
    goes, and keeps one step in memory where the tensor keeps the whole run.

    ``stream[t]`` is the input of step ``t``. ``Network.run`` asks for the steps in order
    from 0, so every run starts the stream again, as it starts a tensor again.

    To feed a layer from another source, such as a file of events too large to load,
    write a subclass: call ``super().__init__`` and return the input of step ``t`` from
    ``step``.

    :param batch_size: Number of samples.
    :param shape: Shape of one sample, that of the layer which gets it.
    :param dt: Time step the stream was made for, which must be that of the network.
        ``None`` if its steps do not depend on it.
    """

    def __init__(
        self, batch_size: int, shape: Iterable[int], dt: Optional[float] = None
    ) -> None:
        self.batch_size = batch_size
        self.shape = tuple(shape)
        self.dt = dt
        self._step_shape = (batch_size, *self.shape)

    def step(self, t: int) -> torch.Tensor:
        # language=rst
        """
        Called once for each step, in order from 0.

        :param t: Number of the time step.
        :return: Tensor of shape ``[batch, n_1, ..., n_k]``. Not one that the stream
            keeps: the layer keeps it, and others may write into it.
        """
        raise NotImplementedError

    def __getitem__(self, t: int) -> torch.Tensor:
        if not isinstance(t, int) or t < 0:
            raise IndexError(f"A stream gives one step at a time, from 0; not [{t}]")
        x = self.step(t)
        if x.shape != self._step_shape:
            raise ValueError(
                f"{type(self).__name__} gave a step of shape {list(x.shape)}, not "
                f"[batch, *shape] = {list(self._step_shape)}"
            )
        return x


class _DatumStream(Stream):
    """A stream made from one tensor, ``datum``, with a sample per row."""

    def __init__(self, datum, device, dt=None):
        if datum.dim() < 2:
            raise ValueError(
                "A stream takes a tensor of shape [batch, n_1, ..., n_k], not "
                f"{list(datum.shape)}; for one sample, pass datum.unsqueeze(0)"
            )
        super().__init__(len(datum), datum.shape[1:], dt)
        self.device = datum.device if device is None else torch.device(device)

    def _per_sample(self, encode, datum, *args):
        # Each sample by itself: its spikes do not depend on the rest of its batch.
        return torch.stack([encode(x, *args) for x in datum.to(self.device)])


def _draw(probability, generator):
    # The same draws as ``torch.bernoulli(probability)``, but straight into bool.
    spikes = torch.empty(probability.shape, dtype=torch.bool, device=probability.device)
    return spikes.bernoulli_(probability, generator=generator)


class BernoulliStream(_DatumStream):
    # language=rst
    """
    The spikes of ``bindsnet.encoding.bernoulli``, made one step at a time. It has no
    end: it lasts as long as the run.
    """

    def __init__(
        self,
        datum: torch.Tensor,
        max_prob: float = 1.0,
        device=None,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        # language=rst
        """
        :param datum: Tensor of shape ``[batch, n_1, ..., n_k]``, not negative. A sample
            with a value above 1 is divided by its largest value.
        :param max_prob: Maximum probability of a spike per step.
        :param device: Device of the spikes; that of ``datum`` if left out.
        :param generator: Source of the random numbers, on the same device; the global
            one if left out. See ``PoissonStream``.
        """
        super().__init__(datum, device)
        self.generator = generator
        self._probability = self._per_sample(_bernoulli_probability, datum, max_prob)

    def step(self, t: int) -> torch.Tensor:
        return _draw(self._probability, self.generator)


class PoissonStream(_DatumStream):
    # language=rst
    """
    The spikes of ``bindsnet.encoding.poisson``, made one step at a time. It has no end:
    it lasts as long as the run.
    """

    def __init__(
        self,
        datum: torch.Tensor,
        dt: float = 1.0,
        true_poisson: bool = True,
        device=None,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        # language=rst
        """
        :param datum: Tensor of shape ``[batch, n_1, ..., n_k]`` of firing rates in Hz.
        :param dt: Simulation time step, that of the network.
        :param true_poisson: ``True`` for a Poisson process, ``False`` for the more
            regular trains of the versions before 0.4.0; see
            ``bindsnet.encoding.poisson``. The regular trains start again with every
            run, and their first steps are nearly silent, so a long simulation cut into
            short runs has fewer spikes. A Poisson process can be cut anywhere.
        :param device: Device of the spikes; that of ``datum`` if left out.
        :param generator: Source of the random numbers, on the same device; the global
            one if left out. The global one is shared with everything random in the
            network, so with one seed two different networks can get different spikes.
            A generator of the stream's own gives both the same.
        """
        super().__init__(datum, device, dt)
        self.generator = generator
        self.true_poisson = true_poisson
        if true_poisson:
            self._probability = _poisson_probability(datum.to(self.device), dt)
        else:
            # At most 2 ** 31 steps, less than one spike in 24 days with ``dt=1``: on a
            # GPU, torch.poisson does not go beyond 2 ** 32.
            rates = datum.to(self.device)
            self._mean_gap = _poisson_mean_gap(rates, dt).clamp(max=2.0**31)
            self._least_gap = (rates > 0).to(self._mean_gap)  # 0: never a spike
            # Step of the next spike of each input, counted from 1; whole numbers in
            # float64, which holds them exactly and takes float32 gaps in one operation.
            self._times = None
            self._next = 0  # step to be asked for, counted from 0

    def _gaps(self, mean, least):
        # Steps from one spike to the next one.
        return torch.poisson(mean, generator=self.generator).clamp_(min=least)

    def step(self, t: int) -> torch.Tensor:
        if self.true_poisson:
            return _draw(self._probability, self.generator)
        if t == 0:
            self._times = self._gaps(self._mean_gap, self._least_gap).double()
        elif t != self._next:
            raise ValueError(
                f"The steps of a PoissonStream with true_poisson=False come in order: "
                f"step {self._next} or 0 is next, not {t}"
            )
        self._next = t + 1
        spikes = self._times == t + 1
        if spikes.is_cuda:
            # A gap for every input, most of them for nothing: to pick out those that
            # spike, the program would have to wait for the GPU at every step.
            gaps = self._gaps(self._mean_gap, self._least_gap)
            self._times.addcmul_(gaps, spikes)
        else:
            gaps = self._gaps(self._mean_gap[spikes], 1)
            self._times[spikes] = gaps.double() + (t + 1)
        return spikes


class RankOrderStream(_DatumStream):
    # language=rst
    """
    The spikes of ``bindsnet.encoding.rank_order``, made one step at a time.
    """

    def __init__(
        self, datum: torch.Tensor, time: int, dt: float = 1.0, device=None
    ) -> None:
        # language=rst
        """
        :param datum: Tensor of shape ``[batch, n_1, ..., n_k]``, not negative. The order
            and the times of the spikes are those of each sample by itself.
        :param time: Length of the spike train, over which the spikes are spread. A
            longer run raises an error.
        :param dt: Simulation time step, that of the network.
        :param device: Device of the spikes; that of ``datum`` if left out.
        """
        super().__init__(datum, device, dt)
        self.steps = time_steps(time, dt)
        self._times = self._per_sample(_rank_order_times, datum, self.steps)

    def step(self, t: int) -> torch.Tensor:
        if t >= self.steps:
            raise IndexError(f"step {t} of a RankOrderStream of {self.steps} steps")
        return self._times == t + 1


class SingleStream(_DatumStream):
    # language=rst
    """
    The spikes of ``bindsnet.encoding.single``, made one step at a time: all of them in
    the first step, and silence for the rest of the run.
    """

    def __init__(self, datum: torch.Tensor, sparsity: float = 0.5, device=None) -> None:
        # language=rst
        """
        :param datum: Tensor of shape ``[batch, n_1, ..., n_k]``.
        :param sparsity: Share of the inputs of each sample that spike.
        :param device: Device of the spikes; that of ``datum`` if left out.
        """
        super().__init__(datum, device)
        self._first = self._per_sample(_single_spikes, datum, sparsity)

    def step(self, t: int) -> torch.Tensor:
        return self._first.clone() if t == 0 else torch.zeros_like(self._first)


class RepeatStream(_DatumStream):
    # language=rst
    """
    The same input at every step, as ``bindsnet.encoding.repeat`` gives. Its values and
    their type are those of ``datum``, not spikes.
    """

    def __init__(self, datum: torch.Tensor, device=None) -> None:
        # language=rst
        """
        :param datum: Tensor of shape ``[batch, n_1, ..., n_k]``.
        :param device: Device of the input; that of ``datum`` if left out.
        """
        super().__init__(datum, device)
        # In the usual order in memory, which a permuted ``datum`` does not have and the
        # older connections need.
        self._datum = datum.to(self.device).clone(memory_format=torch.contiguous_format)

    def step(self, t: int) -> torch.Tensor:
        return self._datum.clone()
