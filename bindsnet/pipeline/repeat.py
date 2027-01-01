from typing import Tuple

import torch

from bindsnet.encoding import poisson
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.utils import time_steps


def run_until_spikes(
    network: Network,
    rates: torch.Tensor,
    time: int,
    monitor: Monitor,
    *,
    min_spikes: int,
    stronger: float,
    max_repeats: int,
    input_layer: str = "X",
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # language=rst
    """
    Shows examples to a network as Poisson spike trains. An example to which the layer
    answers with too few spikes is shown again with higher rates, until there are enough.

    A network with adaptive thresholds needs this: as the thresholds rise, a weak example
    gives no spike any more, so nothing is learned from it and it has no vote. Published
    settings, all with a highest rate of 63.75 Hz:

    - `Diehl & Cook (2015) <https://doi.org/10.3389/fncom.2015.00099>`_: at least five
      spikes, 32 Hz more each time: ``min_spikes=5, stronger=0.5``, with no limit to the
      repeats.
    - The program of `Saunders et al. (2018) <https://arxiv.org/abs/1808.08173>`_, whose
      text does not name it: ``min_spikes=5, stronger=1.0, max_repeats=3``.

    Both programs count the spikes of each showing alone, as is done here. They let the
    network rest for 150 ms between two showings; here its state variables are reset
    before each repeat, but not before the first showing nor after the last. Learning goes
    on in every repeat, if it is on.

    In a batch the network runs until every example has its spikes. An example that has
    them gets an empty input from then on, and its answer is the one it gave before. What
    ``kwargs`` passes to the network, such as ``clamp``, still acts on it.

    :param network: The network, with a layer of inputs.
    :param rates: Firing rates in Hz, of shape ``[batch_size, *shape of the input]``.
        The rates of repeats stay just below one spike per time step, ``1000 /
        network.dt`` Hz.
    :param time: How long an example is shown, each time.
    :param monitor: A monitor of the network that records the spikes, ``"s"``, of the layer
        that has to answer.
    :param min_spikes: An example with fewer spikes in this layer is shown again.
    :param stronger: What each repeat adds to the rates, as a part of the first ones: with
        0.5 they are 1.5, 2, 2.5 times ``rates``.
    :param max_repeats: How many times an example is shown again at most, 0 or more. An
        example without any input never gives a spike, so there has to be a limit.
    :param input_layer: The name of the layer of inputs.
    :param kwargs: Further arguments of ``network.run``.
    :return: The spikes of the layer, of shape ``[time steps, batch_size, *shape of the
        layer]``, each example's from the last time it was shown, and how often each
        example was shown again, of shape ``[batch_size]``.
    """
    if max_repeats < 0:
        raise ValueError(f"max_repeats must be 0 or more, not {max_repeats}")
    size = network.layers[input_layer].shape
    if rates.shape[1:] != torch.Size(size):
        raise ValueError(
            f"rates must have the shape [batch_size, {', '.join(map(str, size))}], not "
            f"{list(rates.shape)}"
        )
    rates = rates.float()
    # The small distance keeps the rounding of 32-bit numbers from passing the limit.
    highest = 1000 / network.dt * (1 - 1e-6)
    steps = time_steps(time, network.dt)
    device = network.layers[input_layer].s.device
    n_examples = rates.size(0)
    repeats = torch.zeros(n_examples, dtype=torch.long)
    weak = torch.ones(n_examples, dtype=torch.bool)
    per_example = (n_examples,) + (1,) * (rates.dim() - 1)
    answer = None

    for again in range(max_repeats + 1):
        shown = rates
        if again > 0:
            network.reset_state_variables()
            repeats[weak] = again
            shown = (rates * (1 + stronger * again)).clamp(max=highest)
            shown = shown * weak.view(per_example).to(rates.device)

        train = poisson(
            shown, time=time, dt=network.dt, device=rates.device, spike_dtype=torch.bool
        )
        network.run({input_layer: train.to(device)}, time=time, **kwargs)

        recorded = monitor.get("s")
        if recorded.size(0) < steps:
            raise ValueError(
                f"the monitor holds {recorded.size(0)} of the {steps} time steps"
            )
        if recorded.is_sparse:
            recorded = recorded.to_dense()
        recorded = recorded[-steps:]

        if answer is None:
            answer = recorded.clone()
        else:
            answer[:, weak] = recorded[:, weak]
        weak = answer.transpose(0, 1).reshape(n_examples, -1).sum(1).cpu() < min_spikes
        if not weak.any():
            break

    return answer, repeats
