"""
Slow reference for behavioral timescale synaptic plasticity with a constant total.

Written from the paper only, in plain loops and double precision, so that a fast
implementation can be tested against it.

**The paper**

Madar, Jiang, Dong & Sheffield 2025, *Nat. Neurosci.* 28:848, Methods, "BTSP +
homeostasis model". A plateau potential in the dendrite of the target (a complex spike,
CS, in the paper) strengthens the synapses whose input came within seconds before or
after it. W_j is the weight from source j, and W_j^P its potentiation::

    d P_j^prepost / dt = -P_j^prepost(t) / tau_prepost + delta(t - t_j^input)  (11)
    d P_postpre / dt   = -P_postpre(t) / tau_postpre + delta(t - t_CS)         (17)
    d W_j^P / dt = A P_j^prepost(t) delta(t - t_CS)
                   + A b P_postpre(t) delta(t - t_j^input)                     (18)

    W_j(t + 1) = (W_j(t) + dW_j^P) * sum_j W_j(t_0) / sum_j (W_j(t) + dW_j^P)  (16)

A plateau reads the trace of the inputs that came before it (time constant tau_prepost,
here ``tau_pre_ms``). An input spike reads the trace of the plateaus that came before it
(tau_postpre, here ``tau_post_ms``). Both strengthen: the rule has no depression of its
own. Eq. 16 then brings the total of the weights onto the target back to its starting
value, so the synapses that did not grow become weaker.

"delta(x) is 1 for x = 0 and 0 otherwise": every event adds 1 to its trace, and the
traces of several events add up.

**Eq. 15 is misprinted**

The paper also gives the growth caused by one pair, with Dt = t_input - t_CS (defined
below its eq. 10)::

    dW_j^P = A exp(-Dt / tau_prepost)  if Dt <= 0
             A exp(-Dt / tau_postpre)  if Dt >= 0                              (15)

- The first line has the wrong sign. For an input before the plateau Dt is negative, so
  as printed the growth rises without limit as the two move apart. The paper calls A
  "the maximum potentiation", its Fig. 3a falls on both sides of 0, and eqs. 11 and 18
  give ``A exp(+Dt / tau_prepost)``. Eq. 10 has the same slip.
- The second line has no b. Eqs. 17 and 18 give ``A b exp(-Dt / tau_postpre)``.

This reference follows eqs. 11 and 16 to 18.

**Values in the paper**

- Fig. 3 (CA1): tau_prepost = 1.31 s, tau_postpre = 0.69 s, A = 20 pA, b = 1.1.
- Fig. 4 (CA3): the same A and b, tau_prepost = 1 s, tau_postpre from 20 ms to 1.3 s.
- Fig. 7: tau_prepost = 1.5 s, tau_postpre = 0.2 s, A = 80 pA, b = 1.1.
- Steps of 1 ms. 100 inputs, with a largest starting weight of 85 pA.

**What the paper does not have**

- No largest weight. The weights "were not bounded like for the STDP model but obeyed a
  simple homeostatic rule keeping the total sum of weights constant at each time step".
  There is none here either. With the scaling no weight can pass the starting total;
  without it the weights grow without limit.
- No plateau with a length. In this model a CS is one output spike, so one event at one
  time. Here every step in which ``plateau`` is 1 is an event of its own: a plateau
  held at 1 for 300 steps counts as 300 events. To follow the paper, set one step per
  plateau. (The 300 ms plateau of the paper belongs to its other model, eq. 19.)

In Fig. 7 the weights approach the result of the rule slowly (as in eq. 14, with 15 s).
That is not part of this reference: here they change at once, as in Figs. 3 and 4.

**Time steps**

One step of length dt is, in this order:

1. every trace decays: ``p <- p * exp(-dt / tau)``;
2. each input spike of this step adds 1 to the trace of its source;
3. the growth is computed. A plateau reads the input trace of step 2, which already
   holds the input spikes of this step. An input spike reads the plateau trace of step
   1, which does not yet hold the plateau of this step:
   ``growth = a * p_pre * plateau + a * b * p_plateau * s_pre``;
4. a plateau of this step adds 1 to the trace of its target;
5. the growth of all samples of the batch is summed and added to the one shared weight,
   and the weights onto each target are scaled once to their starting total. A target
   without growth in this step is not touched.

These points are choices of this reference:

- **Decay.** The paper solves its equations with "Euler's forward method", where a trace
  shrinks by ``1 - dt / tau`` in a step. Here it shrinks by ``exp(-dt / tau)``, the
  exact solution between events, so that the growth of one pair does not depend on dt.
  With the values of Fig. 3 and steps of 1 ms, Euler gives 0.12 % less growth for an
  input 4 s before the plateau, and 0.21 % less for an input 2 s after it.
- **Both events in one step.** The paper does not say what happens. Here they are one
  pair with the input first, and the growth is A, not A + A b. Both lines of eq. 15 also
  give A at Dt = 0.
- **Batch.** The paper has one sample. The sum over samples is a choice.
- **Untouched targets.** The paper scales at each time step. Without growth the factor
  of eq. 16 is 1, because the total already has its starting value, so leaving the
  target alone gives the same weights without a rounding error in every step.
"""

import math

import numpy as np


def growth_of_one_pair(
    delay_ms: float, a: float, b: float, tau_pre_ms: float, tau_post_ms: float
) -> float:
    """
    Growth caused by one input spike and one plateau, before any scaling.

    Derivation. Both traces start at 0 and each event adds 1 to its own trace.

    Input first, plateau ``delay`` later: at the plateau the input trace has decayed to
    ``exp(-delay / tau_pre)``, and the first term of eq. 18 gives::

        growth = a * exp(-delay / tau_pre)

    At the time of the input the plateau trace was still 0, so the second term adds
    nothing.

    Plateau first, input ``-delay`` later: the plateau found an empty input trace. At
    the input the plateau trace has decayed to ``exp(delay / tau_post)``, and the second
    term of eq. 18 gives::

        growth = a * b * exp(delay / tau_post)

    Both at once: one pair with the input first, by the choice in the module docstring,
    so ``growth = a``.

    :param delay_ms: Time of the plateau minus time of the input spike, in ms. This is
        minus the Dt of the paper.
    :param a: Largest growth of one pair with the input first, in units of the weight.
    :param b: Factor on the growth when the plateau comes first, without unit.
    :param tau_pre_ms: Time constant of the input trace, in ms.
    :param tau_post_ms: Time constant of the plateau trace, in ms.
    :return: Growth of the weight.
    """
    if delay_ms >= 0:
        return a * math.exp(-delay_ms / tau_pre_ms)
    return a * b * math.exp(delay_ms / tau_post_ms)


def reference(
    s_pre: np.ndarray,
    plateau: np.ndarray,
    w0: np.ndarray,
    a: float,
    b: float,
    tau_pre_ms: float,
    tau_post_ms: float,
    dt_ms: float,
    scale: bool,
) -> np.ndarray:
    """
    Run the rule step by step, as set out in the module docstring.

    All traces start at 0.

    :param s_pre: Input spikes, 0 or 1, ``[time, batch, n_source]``.
    :param plateau: Plateaus of the targets, 0 or 1, ``[time, batch, n_target]``. Every
        step at 1 is an event of its own.
    :param w0: Weights at the start, ``[n_source, n_target]``. Must be 0 or more if
        ``scale`` is True. Not changed.
    :param a: Largest growth of one pair with the input first, in units of the weight.
    :param b: Factor on the growth when the plateau comes first, without unit.
    :param tau_pre_ms: Time constant of the input traces, in ms.
    :param tau_post_ms: Time constant of the plateau traces, in ms.
    :param dt_ms: Length of one step, in ms.
    :param scale: True scales the weights onto each target back to their starting total
        (eq. 16). False leaves this out, to compare the growth alone (eq. 18).
    :return: Weights after every step, ``[time, n_source, n_target]``.
    """
    time, batch, n_source = s_pre.shape
    n_target = plateau.shape[2]
    assert plateau.shape == (time, batch, n_target)
    assert w0.shape == (n_source, n_target)
    assert not scale or np.all(w0 >= 0)

    decay_pre = math.exp(-dt_ms / tau_pre_ms)
    decay_post = math.exp(-dt_ms / tau_post_ms)

    p_pre = np.zeros((batch, n_source), dtype=np.float64)
    p_plateau = np.zeros((batch, n_target), dtype=np.float64)
    w = np.array(w0, dtype=np.float64)
    weights = np.zeros((time, n_source, n_target), dtype=np.float64)

    # The total of eq. 16 that every target keeps: sum_j W_j(t_0).
    start_total = np.zeros(n_target, dtype=np.float64)
    for j in range(n_target):
        for i in range(n_source):
            start_total[j] += w[i, j]

    for t in range(time):
        # Steps 1 and 2: every trace decays, then the input traces take in the spikes
        # of this step.
        for n in range(batch):
            for i in range(n_source):
                p_pre[n, i] = p_pre[n, i] * decay_pre + float(s_pre[t, n, i])
            for j in range(n_target):
                p_plateau[n, j] = p_plateau[n, j] * decay_post

        # Step 3: the growth, summed over the samples.
        growth = np.zeros((n_source, n_target), dtype=np.float64)
        for n in range(batch):
            for i in range(n_source):
                for j in range(n_target):
                    at_plateau = float(plateau[t, n, j])
                    at_input = float(s_pre[t, n, i])
                    growth[i, j] += a * p_pre[n, i] * at_plateau  # eq. 18, term 1
                    growth[i, j] += a * b * p_plateau[n, j] * at_input  # eq. 18, term 2

        # Step 4: only now do the plateau traces take in the plateaus of this step.
        for n in range(batch):
            for j in range(n_target):
                p_plateau[n, j] += float(plateau[t, n, j])

        # Step 5: one update of the shared weights, one target at a time.
        for j in range(n_target):
            grew = False
            for i in range(n_source):
                if growth[i, j] != 0.0:
                    grew = True
            if not grew:
                continue

            new_total = 0.0
            for i in range(n_source):
                w[i, j] += growth[i, j]
                new_total += w[i, j]

            if scale:
                for i in range(n_source):
                    w[i, j] = w[i, j] * start_total[j] / new_total  # eq. 16

        for i in range(n_source):
            for j in range(n_target):
                weights[t, i, j] = w[i, j]

    return weights
