"""Slow reference for two published ideas about reward, written from the two papers alone.

A. Izhikevich 2007, Cereb. Cortex 17:2443-2452, doi 10.1093/cercor/bhl152 (Materials and Methods, p. 2444-2445)

   eq. 1   dc/dt = -c/tau_c + STDP(tau) delta(t - t_pre/post)     c: eligibility of one synapse; tau = t_post - t_pre
   eq. 2   ds/dt = c d                                            s: weight of the synapse
   eq. 3   dd/dt = -d/tau_d + DA(t)                               d: dopamine (uM), the same for all synapses

   Printed numbers: tau_c = 1 s; tau_d = 0.2 s; a reward is DA(t) = 0.5 delta(t - t_rew), a jump of d by 0.5 uM; tonic
   source DA(t) = 0.01 uM/s, "so that the baseline (tonic) concentration of DA is 2 nM" (0.01 * 0.2 = 0.002 uM);
   s clipped to 0..4 mV; STDP peaks +1 and -1.5 (Fig. 1b only).

B. Fremaux, Sprekeler & Gerstner 2010, J. Neurosci. 30:13326-13337, doi 10.1523/JNEUROSCI.6249-09.2010

   eq. 6   tau_e de/dt = -e + eta UL                              e: eligibility; UL: the STDP term, eq. 9
   eq. 7   dw/dt = S(R(t)) e
   eq. 8   Delta w = S(R) e(T)                                    success signal given at the end T of a trial
   p. 13328, no number:  S(R) = R - Rbar + C  (C = 0 unless stated)
                         Rbar_{n+1} = Rbar_n + (R_n - Rbar_n) / tau_R,  tau_R = 5 trials
   eq. 12  the same mean kept for each pattern mu, changed only in the trials that show mu, tau_R = 5
   p. 13328, "Multipattern learning": the single mean for all patterns uses tau_R * N_pattern, NOT tau_R
   eq. 18  why the single mean fails: for two stimuli the mean success of A is (Rbar(A) - Rbar(B)) / 2, not 0

What the papers leave open
   A1. The scale of the weight change. The STDP time constants are not printed, nor is a learning rate, although the
       Results speak of "increasing the learning rate". As printed the numbers do not give Fig. 1d: one pairing of
       size 1 rewarded after 1 to 3 s gives 0.0133 mV on average, so 40 rewards give about 0.5 mV, not the 4 mV shown
       (own arithmetic; other pairings are left out). So this file returns the plain integral of c d, with no rate.
   A2. The time step, the order of events inside a step, and the start of d.
   B1. The start of Rbar. The only hint is for block learning: Rbar is reset "to the value of the reward for the first
       trial in the following block". The paper does NOT say that Rbar settles before learning starts; the Discussion
       only calls the need for an accurate prediction "one severe obstacle for R-STDP".

What the papers print wrongly or loosely (nothing here changes the code)
   B, "Reward scheme": the spike-count score |N - N*| / max(N, N*) is 0 for a perfect match, so it must be 1 minus that.
   B, below eq. 9: the "exp" of W(t) = A exp(-t/tau) is set as a subscript of A.
   In eqs. 1 to 3, 12 and 18 no error was found.

Choices made here
   1. Decay is exact, exp(-dt/tau), not the Euler factor 1 - dt/tau.
   2. The order in a step is: decay, add STDP, add reward, multiply (reasons in dopamine_weight_change).
   3. `background` is the tonic SOURCE of eq. 3 (concentration per time), not the level; the level is background * tau_d.
      d starts at that level, so the tonic dopamine is constant.
   4. No clipping of the weight: the functions return the change, before any bound.
   5. Several events on one step add up. An event off the grid or outside the run is an error, never rounded silently.
   6. The start of Rbar must be given. start_at_first_reward gives the nearest thing to a rule in paper B.

Units: tau_c, tau_d, dt and all times share one unit. The weight change is in (STDP amount) x (concentration) x (that
unit), so the same run in ms is 1000 times larger than in s. The paper works in s.
"""

import math

import numpy as np


def _amounts_per_step(times, amounts, dt, steps):
    """The sum of the amounts on each step; an event at time t belongs to step t / dt, which must be a whole number."""
    if len(times) != len(amounts):
        raise ValueError("times and amounts differ in length")
    per_step = np.zeros(steps, dtype=np.float64)
    for time, amount in zip(times, amounts):
        step = int(round(time / dt))
        if abs(time / dt - step) > 1e-6:
            raise ValueError(f"event at {time} is not on the grid of dt = {dt}")
        if step < 0 or step >= steps:
            raise ValueError(f"event at {time} is outside the run")
        per_step[step] += amount
    return per_step


def dopamine_weight_change(
    stdp_times,
    stdp_amounts,
    reward_times,
    reward_amounts,
    tau_c,
    tau_d,
    dt,
    steps,
    background,
):
    """Izhikevich 2007, eqs. 1 to 3, on a time grid: the weight change after every step (array of length `steps`).

    Step k stands for the time t_k = k dt and pays for the interval [t_k, t_k + dt). In this order:

        1. decay   c <- c exp(-dt/tau_c)
                   d <- d exp(-dt/tau_d) + background tau_d (1 - exp(-dt/tau_d))
        2. STDP    c <- c + the STDP amounts of step k
        3. reward  d <- d + the rewards of step k
        4. weight  s <- s + c d dt

    Why this order. The decay takes c and d from t_{k-1} to t_k. The deltas of eqs. 1 and 3 are jumps, so an event of
    time t_k acts in full from t_k on: it comes after the decay (or it would be one step old at once) and before the
    product (or it would miss its own interval). Steps 2 and 3 can be swapped. The product uses the values at the START
    of the interval, so with positive amounts the grid is always a little too large.

    background: tonic source of eq. 3, concentration per time (paper: 0.01 uM/s). d starts at background tau_d.

    Exact values in continuous time, one STDP event A followed after a delay R >= 0 by one reward D, no background:

        A D exp(-R/tau_c) / (1/tau_c + 1/tau_d)            A = 1, D = 0.5, tau_c = 1 s, tau_d = 0.2 s: exp(-R) / 12

    and for a reward that comes R BEFORE the event, the same with exp(-R/tau_d). dopamine_weight_change_exact gives the
    general case. The grid sums a geometric series, so with x = dt (1/tau_c + 1/tau_d) its final value is the exact one
    times

        x / (1 - exp(-x)) = 1 + x/2 + x^2/12 - ...          for every delay R.

    At dt = 1 ms and the paper's constants x = 0.006: 0.3003 % too large. Other choices, same constants: product before
    the events of the step (or after the decay of the next one): times x / (exp(x) - 1), 0.2997 % too small. Euler decay
    1 - dt/tau with the order above: 0.083 % too large at R = 0, 0.033 % at R = 1 s, and 0.067 % too small at R = 3 s.
    """
    stdp = _amounts_per_step(stdp_times, stdp_amounts, dt, steps)
    reward = _amounts_per_step(reward_times, reward_amounts, dt, steps)
    keep_c = math.exp(-dt / tau_c)
    keep_d = math.exp(-dt / tau_d)
    level = background * tau_d
    c = 0.0
    d = level
    s = 0.0
    change = np.zeros(steps, dtype=np.float64)
    for k in range(steps):
        c = c * keep_c
        d = d * keep_d + level * (1.0 - keep_d)
        c = c + stdp[k]
        d = d + reward[k]
        s = s + c * d * dt
        change[k] = s
    return change


def dopamine_weight_change_exact(
    stdp_times,
    stdp_amounts,
    reward_times,
    reward_amounts,
    tau_c,
    tau_d,
    background,
    until,
):
    """The weight change of eqs. 1 to 3 at time `until` (may be math.inf) in continuous time, with no grid.

    c and d are sums of decaying exponentials, so the integral of c d is a sum over pairs (STDP event i, reward j). From
    b = max(t_i, r_j) on, the product falls with the rate q = 1/tau_c + 1/tau_d:

        A_i exp(-(b - t_i)/tau_c)  D_j exp(-(b - r_j)/tau_d)  (1 - exp(-q (until - b))) / q

    and each STDP event also meets the constant level background tau_d:

        A_i background tau_d tau_c (1 - exp(-(until - t_i)/tau_c))

    Compare change[k] of dopamine_weight_change with until = (k + 1) dt.
    """
    q = 1.0 / tau_c + 1.0 / tau_d
    total = 0.0
    for t, a in zip(stdp_times, stdp_amounts):
        if until <= t:
            continue
        total += a * background * tau_d * tau_c * (1.0 - math.exp(-(until - t) / tau_c))
        for r, amount in zip(reward_times, reward_amounts):
            b = max(t, r)
            if until <= b:
                continue
            c = a * math.exp(-(b - t) / tau_c)
            d = amount * math.exp(-(b - r) / tau_d)
            total += c * d * (1.0 - math.exp(-q * (until - b))) / q
    return total


def expected_rewards(rewards, stimuli, tau_r, start):
    """Fremaux et al. 2010, eq. 12: one running mean of the reward for each stimulus (the "critic").

    Returns (used, after), one value per trial, both for the stimulus shown in that trial:

        used[n]  = Rbar_n(mu_n)       the value BEFORE its own update; the success signal of trial n is
                                      S = rewards[n] - used[n]  (p. 13328; Fig. 1D caption: S = R_n - Rbar_n)
        after[n] = Rbar_{n+1}(mu_n)   used[n] + (rewards[n] - used[n]) / tau_r

    tau_r: in trials OF THAT STIMULUS (paper: 5). The mean of a stimulus that is not shown stays as it is.
    start: the first value, one number for all stimuli or a dictionary {stimulus: number}. The paper gives none.
    """
    if len(rewards) != len(stimuli):
        raise ValueError("rewards and stimuli differ in length")
    mean = {}
    for stimulus in stimuli:
        if stimulus not in mean:
            mean[stimulus] = (
                float(start[stimulus]) if isinstance(start, dict) else float(start)
            )
    used = np.zeros(len(rewards), dtype=np.float64)
    after = np.zeros(len(rewards), dtype=np.float64)
    for n in range(len(rewards)):
        stimulus = stimuli[n]
        used[n] = mean[stimulus]
        mean[stimulus] = mean[stimulus] + (float(rewards[n]) - mean[stimulus]) / tau_r
        after[n] = mean[stimulus]
    return used, after


def shared_expected_rewards(rewards, tau_r, n_patterns, start):
    """One running mean for all stimuli, the version with which R-STDP fails (Fig. 3B). Returns (used, after) as above.

        Rbar_{n+1} = Rbar_n + (R_n - Rbar_n) / (tau_r n_patterns)

    The paper stretches the time constant "to account for the reduced occurrence of each pattern": tau_r = 5 and two
    patterns give 10 trials. n_patterns = 1 gives the plain mean of the single-pattern task.
    start: one number; the paper gives none.
    """
    mean = float(start)
    used = np.zeros(len(rewards), dtype=np.float64)
    after = np.zeros(len(rewards), dtype=np.float64)
    for n in range(len(rewards)):
        used[n] = mean
        mean = mean + (float(rewards[n]) - mean) / (tau_r * n_patterns)
        after[n] = mean
    return used, after


def start_at_first_reward(rewards, stimuli):
    """{stimulus: its first reward}, for the `start` of expected_rewards. The success of that first trial is then 0.

    A choice, carried over from the block-learning rule of the paper (B1 above). For one shared mean use rewards[0].
    """
    first = {}
    for reward, stimulus in zip(rewards, stimuli):
        if stimulus not in first:
            first[stimulus] = float(reward)
    return first
