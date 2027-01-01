from abc import ABC, abstractmethod
from typing import Tuple

import torch


class AbstractReward(ABC):
    # language=rst
    """
    Abstract base class for reward computation.
    """

    @abstractmethod
    def compute(self, **kwargs) -> None:
        # language=rst
        """
        Computes/modifies reward.
        """

    @abstractmethod
    def update(self, **kwargs) -> None:
        # language=rst
        """
        Updates internal variables needed to modify reward. Usually called once per
        episode.
        """


class MovingAvgRPE(AbstractReward):
    # language=rst
    """
    Computes reward prediction error (RPE) based on an exponential moving average (EMA)
    of past rewards.
    """

    def __init__(self, **kwargs) -> None:
        # language=rst
        """
        Constructor for EMA reward prediction error.
        """
        self.reward_predict = torch.tensor(0.0)  # Predicted reward (per step).
        self.reward_predict_episode = torch.tensor(0.0)  # Predicted reward per episode.
        self.rewards_predict_episode = (
            []
        )  # List of predicted rewards per episode (used for plotting).

    def compute(self, **kwargs) -> torch.Tensor:
        # language=rst
        """
        Computes the reward prediction error using EMA.

        Keyword arguments:

        :param Union[float, torch.Tensor] reward: Current reward.
        :return: Reward prediction error.
        """
        # Get keyword arguments.
        reward = kwargs["reward"]

        return reward - self.reward_predict

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Updates the EMAs. Called once per episode.

        Keyword arguments:

        :param Union[float, torch.Tensor] accumulated_reward: Reward accumulated over
            one episode.
        :param int steps: Steps in that episode.
        :param float ema_window: Width of the averaging window.
        """
        # Get keyword arguments.
        accumulated_reward = kwargs["accumulated_reward"]
        steps = torch.tensor(kwargs["steps"]).float()
        ema_window = torch.tensor(kwargs.get("ema_window", 10.0))

        # Compute average reward per step.
        reward = accumulated_reward / steps

        # Update EMAs.
        self.reward_predict = (
            1 - 1 / ema_window
        ) * self.reward_predict + 1 / ema_window * reward
        self.reward_predict_episode = (
            1 - 1 / ema_window
        ) * self.reward_predict_episode + 1 / ema_window * accumulated_reward
        self.rewards_predict_episode.append(self.reward_predict_episode.item())


class StimulusRPE(AbstractReward, torch.nn.Module):
    # language=rst
    """
    Reward prediction error with an expected reward of its own for every stimulus:
    `Fremaux, Sprekeler & Gerstner (2010)
    <https://doi.org/10.1523/JNEUROSCI.6249-09.2010>`_. The error of a trial with stimulus
    :math:`m` and reward :math:`R` is :math:`R - E_m`, and after the trial

    .. math::

        E_m \\leftarrow E_m + (R - E_m) / \\tau_R,

    while the expected rewards of the other stimuli stay what they are. With one average
    for all stimuli, as in ``MovingAvgRPE``, reward-modulated STDP (``MSTDP``, ``MSTDPET``)
    punishes a stimulus that brings less reward than the others, whatever the network does.
    (``n_stimuli=1`` gives such an average. For :math:`N` stimuli the paper makes its
    :math:`\\tau_R` :math:`N` times as long.)

    Build it, and give the object to the network. The stimulus is a number from 0, one for
    every sample of a batch. A reward that is known only when the trial is over comes in a
    run of one more step, and until then ``reward=None`` says that there is no error yet
    (``reward=0.0`` would be a reward of 0, and :math:`0 - E_m` would act at every step).
    This needs a rule that remembers the trial: ``MSTDPET`` or ``Rmax``, with a
    ``tc_e_trace`` that is not short against the trial. ``MSTDP`` keeps nothing for a late
    reward.

    .. code-block:: python

        network = Network(reward_fn=StimulusRPE(n_stimuli=2))
        ...
        network.run(inputs, time=1000, reward=None, stimulus=label)
        network.run(silence, time=1, reward=reward, stimulus=label)
        network.reward_fn.update(reward=reward, stimulus=label)

    The expected rewards are part of ``network.state_dict()``, and
    ``network.reset_state_variables()`` leaves them alone. ``tau_r`` and ``warm_up`` are
    settings, and are not in it. ``EnvironmentPipeline`` tells no stimulus, so it cannot use
    this class.
    """

    def __init__(self, n_stimuli: int, tau_r: float = 5.0, warm_up: int = 0) -> None:
        # language=rst
        """
        :param n_stimuli: Number of stimuli.
        :param tau_r: Over how many trials of a stimulus its reward is averaged.
        :param warm_up: For so many trials of each stimulus the error is 0, so nothing is
            learned from it, while its expected reward settles: it starts at 0, and every
            reward looks better than that. The paper does not say how it starts.
        """
        super().__init__()
        if int(n_stimuli) != n_stimuli or n_stimuli < 1:
            raise ValueError(f"n_stimuli takes a whole number above 0, not {n_stimuli}")
        if not tau_r >= 1:
            raise ValueError(f"tau_r takes a number of trials, 1 or more, not {tau_r}")
        if int(warm_up) != warm_up or warm_up < 0:
            raise ValueError(f"warm_up takes a number of trials, not {warm_up}")
        self.tau_r = float(tau_r)
        self.warm_up = int(warm_up)
        self.register_buffer("expected", torch.zeros(int(n_stimuli)))
        self.register_buffer("trials", torch.zeros(int(n_stimuli), dtype=torch.long))

    def _read(self, given: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        # One reward and one stimulus per sample.
        for name in ("reward", "stimulus"):
            if given.get(name) is None:
                hint = ", or reward=None in a run before it is known"
                raise ValueError(
                    f"StimulusRPE needs a {name}: give {name}=..."
                    + (hint if name == "reward" else "")
                )
        reward = torch.as_tensor(
            given["reward"], dtype=torch.float, device=self.expected.device
        )
        if not reward.isfinite().all():
            raise ValueError(f"reward takes finite numbers, not {reward.tolist()}")
        stimulus = self._read_stimulus(given["stimulus"])
        sizes = {reward.numel(), len(stimulus)} - {1} or {1}
        if len(sizes) > 1 or reward.numel() == 0:
            raise ValueError(
                f"{reward.numel()} rewards for {len(stimulus)} stimuli: give one for all "
                "samples, or one each"
            )
        return reward.reshape(-1).expand(*sizes), stimulus.expand(*sizes)

    def _read_stimulus(self, given) -> torch.Tensor:
        stimulus = torch.as_tensor(given, device=self.expected.device).reshape(-1)
        if stimulus.is_floating_point() or stimulus.dtype == torch.bool:
            raise TypeError(f"stimulus takes whole numbers, not {stimulus.dtype}")
        n = len(self.expected)
        if len(stimulus) == 0 or stimulus.min() < 0 or stimulus.max() >= n:
            raise ValueError(
                f"stimulus takes numbers from 0 to {n - 1}, not {stimulus.tolist()}"
            )
        return stimulus.long()  # as an index, uint8 would be a mask

    def compute(self, **kwargs) -> torch.Tensor:
        # language=rst
        """
        The reward minus what is expected for the stimulus, ``[batch, 1, 1]``.

        Keyword arguments:

        :param Union[float, torch.Tensor] reward: One reward, or one per sample. None: it
            is not known yet, and the error is 0.
        :param Union[int, torch.Tensor] stimulus: The stimulus, or one per sample. With
            ``reward=None`` it may be left out, but for a batch on a convolution
            ``MSTDPET`` has to know from the start that every sample will get its own
            reward.
        :return: Reward prediction error, 0 during the warm-up of a stimulus.
        """
        if "reward" in kwargs and kwargs["reward"] is None:
            stimulus = kwargs.get("stimulus")
            n = 1 if stimulus is None else len(self._read_stimulus(stimulus))
            return self.expected.new_zeros(n, 1, 1)
        reward, stimulus = self._read(kwargs)
        error = reward - self.expected[stimulus]
        error = error.masked_fill(self.trials[stimulus] < self.warm_up, 0.0)
        return error.view(-1, 1, 1)

    def update(self, **kwargs) -> None:
        # language=rst
        """
        Take the reward of a trial into the average of its stimulus. Call it once after
        each trial. The samples of a batch count one after the other; one reward with one
        stimulus counts as one trial, whatever the batch size. It counts also while
        ``network.learning`` is off: leave it out where the averages should stay.

        Keyword arguments as for :meth:`compute`.
        """
        reward, stimulus = self._read(kwargs)
        for r, m in zip(reward.tolist(), stimulus.tolist()):
            self.expected[m] += (r - self.expected[m]) / self.tau_r
            self.trials[m] += 1
