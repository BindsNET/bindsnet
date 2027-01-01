"""One expected reward for all stimuli, or one for each: Fremaux, Sprekeler & Gerstner
(2010), *J. Neurosci.* 30:13326, Figure 3, B and C.

Five neurons learn to answer each of two input patterns with spikes at given times. Only one
number tells them how well a trial went, and the rule (``MSTDPET``) learns from that reward
minus the reward it expected. The two patterns differ in how well they can be learned. With
one expected reward for both, the harder pattern is punished whatever the neurons do, and
what was learned is lost. With an expected reward for each pattern both are learned. In the
paper (Fig. 3D, two patterns; read off the figure) the reward at the end is about 0.72 with
one for each, 0.38 with one for both, and 0.42 without learning. This script gave 0.73, 0.36
and 0.46 (seeds 0 to 19; standard deviations 0.05, 0.10 and 0.09).

    python expected_reward.py --expected each --seed 0
    python expected_reward.py --expected shared --seed 0

What differs from the paper: a step of 1 ms and not 0.1 ms, in which a spike also takes one
step to arrive; the first trials teach nothing, while the expected reward settles, because
the paper does not say where it starts; and a neuron that should be silent and is gets a
reward of 1, for which the paper's formula has no value.
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from bindsnet.learning.MCC_learning import MSTDPET
from bindsnet.learning.reward import StimulusRPE
from bindsnet.network import Network
from bindsnet.network.monitors import Monitor
from bindsnet.network.nodes import Input, SRM0Nodes
from bindsnet.network.topology import MCC_Connection

PATTERNS, INPUTS, OUTPUTS = 2, 50, 5
TRIAL = 1000  # ms
INPUT_RATE = 0.006  # spikes per ms: 6 Hz
SHIFT_COST = 20.0  # ms: moving a spike by so much costs as much as adding one
TAU_R = 5.0  # trials
WARM_UP = 20  # trials of each pattern; not in the paper


class Neurons(SRM0Nodes):
    """The neurons of the paper (eqs. 1 to 4): an input spike adds 5 mV * (exp(-t / 20 ms) -
    exp(-t / 5 ms)), an output spike sets the potential 5 mV below rest and forgets the input
    before it, and the rate is 60 Hz * exp((potential - 16 mV) / 1 mV)."""

    def __init__(self, n):
        potential = dict(rest=0.0, reset=-5.0, thresh=16.0, tc_decay=20.0, eps_0=5.0)
        super().__init__(n=n, rho_0=0.06, d_thresh=1.0, refrac=0, **potential)
        self.fast = 0.0

    def forward(self, x):
        # The part that is subtracted counts as a threshold that is so much higher.
        self.fast = self.fast * math.exp(-self.dt / 5.0) + self.eps_0 * x
        self.thresh = 16.0 + self.fast
        super().forward(x)
        self.fast = self.fast.masked_fill(self.s, 0.0)

    def reset_state_variables(self):
        super().reset_state_variables()
        self.fast = 0.0


def reward_of(spikes, wanted):
    """1 minus the distance of Victor & Purpura (1997) between two sets of spike times, in
    parts of the number of spikes: 1 for the wanted times, 0 for none of them."""
    if len(spikes) + len(wanted) == 0:
        return 1.0
    before = list(range(len(wanted) + 1))
    for i, a in enumerate(spikes):
        now = [i + 1.0]
        for j, b in enumerate(wanted):
            move = before[j] + abs(a - b) / SHIFT_COST
            now.append(min(before[j + 1] + 1, now[j] + 1, move))
        before = now
    return 1 - before[-1] / (len(spikes) + len(wanted))


def build(expected, eta):
    if expected == "each":
        reward_fn = StimulusRPE(n_stimuli=PATTERNS, tau_r=TAU_R, warm_up=WARM_UP)
    else:  # over as many trials of each pattern as above
        reward_fn = StimulusRPE(1, tau_r=PATTERNS * TAU_R, warm_up=PATTERNS * WARM_UP)
    network = Network(dt=1.0, reward_fn=reward_fn)
    source = network.add_layer(Input(n=INPUTS), "X")
    target = network.add_layer(Neurons(OUTPUTS), "Y")
    connection = MCC_Connection(
        source,
        target,
        w=torch.full((INPUTS, OUTPUTS), 0.5),
        wmin=0.0,
        wmax=1.0,
        update_rule=MSTDPET,
        nu=eta * 1000,  # the paper counts seconds, and the rule milliseconds
        tc_plus=20.0,
        tc_minus=40.0,
        tc_e_trace=500.0,
    )
    network.add_connection(connection, "X", "Y")
    network.add_monitor(Monitor(target, ["s"], time=TRIAL), "Y")
    return network, connection


def show(network, pattern):
    """One trial, in which the reward is not known yet: the times of the spikes."""
    network.reset_state_variables()
    network.run({"X": pattern}, time=TRIAL, reward=None, a_plus=0.188, a_minus=-0.094)
    spikes = network.monitors["Y"].get("s").view(TRIAL, OUTPUTS)
    return [spikes[:, i].nonzero().flatten().tolist() for i in range(OUTPUTS)]


def mean_reward(network, pattern, wanted):
    spikes = show(network, pattern)
    return sum(reward_of(*pair) for pair in zip(spikes, wanted)) / OUTPUTS


def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    network, connection = build(args.expected, args.eta)
    patterns = (torch.rand(PATTERNS, TRIAL, 1, INPUTS) < INPUT_RATE).float()

    # The wanted spikes are what the same neurons do with other, random weights.
    network.learning = False
    connection.w.copy_(torch.rand(INPUTS, OUTPUTS))
    wanted = [show(network, pattern) for pattern in patterns]
    levels = {}
    for name in ("with the weights that made them", "before learning"):
        rewards = [
            mean_reward(network, patterns[m], wanted[m])
            for m in range(PATTERNS)
            for _ in range(50)
        ]
        levels[name] = sum(rewards) / len(rewards)
        connection.w.fill_(0.5)
    print({name: round(level, 3) for name, level in levels.items()}, flush=True)

    network.learning = True
    order = torch.randint(PATTERNS, (args.trials,)).tolist()
    silence = torch.zeros(1, 1, INPUTS)
    history, start = [], time.time()
    for n, m in enumerate(order):
        reward = mean_reward(network, patterns[m], wanted[m])
        trial = {"reward": reward, "stimulus": m if args.expected == "each" else 0}
        # One more step brings the reward, and the weights change.
        network.run({"X": silence}, time=1, **trial)
        network.reward_fn.update(**trial)
        history.append(reward)
        if (n + 1) % 500 == 0:
            last = list(zip(order, history))[-100:]
            means = [
                sum(r for k, r in last if k == m) / sum(k == m for k, _ in last)
                for m in range(PATTERNS)
            ]
            print(
                f"trial {n + 1}: reward {means[0]:.3f} and {means[1]:.3f}, "
                f"{(time.time() - start) / (n + 1):.2f} s per trial",
                flush=True,
            )
    end = sum(history[-100:]) / len(history[-100:])
    print(f"mean reward of the last 100 trials: {end:.3f}")
    if args.out:
        result = dict(
            vars(args),
            end=end,
            levels=levels,
            order=order,
            rewards=history,
            weights=connection.w.tolist(),
            torch=torch.__version__,
        )
        Path(args.out).write_text(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--expected", choices=["each", "shared"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--trials", type=int, default=10_000, help="5,000 per pattern")
    parser.add_argument("--eta", type=float, default=0.33, help="learning rate, per s")
    parser.add_argument("--out", help="a JSON file for the result")
    main(parser.parse_args())
