"""
Slow reference for spike-timing-dependent plasticity of inhibitory synapses.

Written from the papers only, in plain loops and double precision, so that a fast
implementation can be tested against it.

**The papers**

Vogels, Sprekeler, Zenke, Clopath & Gerstner 2011, *Science* 334:1569, eq. 1 (with the
erratum of 18 May 2012, which corrects the experiments cited for the rule and leaves
eq. 1 as it is)::

    dw = eta (pre * post - rho_0 * pre)                                        (1)

"near-coincident pre- and postsynaptic spikes induce potentiation of the synapse", and
"every presynaptic spike leads to synaptic depression". rho_0 "acts as a target rate for
the postsynaptic neuron".

Agnes, Luppi & Vogels 2020, *J. Neurosci.* 40:9634, give the same rule spike by spike::

    d x_j / dt    = -x_j(t) / tau_STDP + S_j(t)                               (15)
    d x_post / dt = -x_post(t) / tau_STDP + S_post(t)                         (16)
    d w_j / dt    = eta_H [ x_j(t) S_post(t) + x_post(t) S_j(t)
                            - alpha_H S_j(t) ]                                (17)
    rho_0 ~ alpha_H / (2 tau_STDP)                                            (18)
    < d w_j / dt > = eta_H [ 2 tau_STDP nu_j nu_post - alpha_H nu_j ]         (24)
    nu_post = alpha_H / (2 tau_STDP) = rho_0                                  (26)

S_j and S_post are sums of Dirac deltas, one for each spike of source j and of the
target; nu_j and nu_post are their rates. Their Table 4: tau_STDP = 20 ms, eta_H = 1e-3,
alpha_H = 0.2, rho_0 = 5 Hz.

**The weight is a size.** In both papers w is 0 or more and multiplies an inhibitory
conductance, so a larger w is stronger inhibition. Potentiation raises w, depression
lowers it. An implementation that stores inhibitory weights as negative numbers must be
compared through their size, -w.

**Time steps**

The equations above are in continuous time and leave open what happens when source and
target spike at the same instant, where the traces jump. Here one step of length dt is,
in this order:

1. every trace decays: ``x <- x * exp(-dt / tau)``;
2. each spike of this step adds 1 to the trace of its neuron: ``x <- x + s``;
3. the change of the weight is computed from the traces of step 2, which already include
   the spikes of this step:
   ``dw = eta * (x_pre * s_post + x_post * s_pre - alpha * s_pre)``;
4. the changes of all samples of the batch are summed and added to the one shared
   weight, which is then held between 0 and w_max.

One pair of spikes k steps apart therefore changes the weight by
``eta * exp(-k * dt / tau)`` when k > 0, in either order, and by ``2 * eta`` when both
fall in the same step, because each spike finds the other in its trace. The depression
``-eta * alpha`` comes on top, once for every source spike.

The bounds of step 4 belong to this reference: eqs. 15 to 17 do not contain them.

**What alpha is, and where the target settles**

alpha is the depression caused by one source spike, in units of eta. It has no unit; it
is compared with the target's trace, whose mean is proportional to the target's rate.
While the mean of the two potentiation terms is below alpha the weight falls and the
target is released; above alpha the weight grows and the target is held back. The rate
at which the two cancel is where the target settles. In continuous time it is
alpha / (2 tau). In steps of dt it is::

    rate = alpha * (1 - exp(-dt / tau)) / (2 * dt)

which is lower than alpha / (2 tau) by a fraction of about dt / (2 tau), because pairs
in the same step count twice. For alpha = 0.2 and tau = 20 ms it is 4.9875 Hz at
dt = 0.1 ms and 4.8771 Hz at dt = 1 ms, not 5 Hz. ``alpha_for`` returns the alpha that
puts it exactly at the wanted rate; the derivation is there.
"""

import math

import numpy as np


def alpha_for(rate_hz: float, tau_ms: float, dt_ms: float) -> float:
    """
    Depression constant that makes the expected weight change zero at a target rate.

    Derivation, for the steps of the module docstring and one tau for both traces. In
    every step the source spikes with probability ``p_pre = rate_pre * dt`` and the
    target with ``p_post = rate_post * dt``, independently of each other and of all
    other steps. With ``q = exp(-dt / tau)`` the trace after step n is::

        x[n] = q * x[n - 1] + s[n] = s[n] + q * s[n - 1] + q**2 * s[n - 2] + ...

    so that, once the start is forgotten, its mean is the geometric sum::

        E[x] = p * (1 + q + q**2 + ...) = p / (1 - q)

    The trace of one neuron is independent of the spikes of the other, so each mean of a
    product is the product of the means::

        E[x_pre * s_post] = p_pre / (1 - q) * p_post
        E[x_post * s_pre] = p_post / (1 - q) * p_pre
        E[alpha * s_pre]  = alpha * p_pre

        E[dw] / eta = p_pre * (2 * p_post / (1 - q) - alpha)

    This is zero, whatever the rate of the source, when::

        alpha = 2 * p_post / (1 - q) = 2 * rate * dt / (1 - exp(-dt / tau))

    For small dt this is ``2 * rate * tau * (1 + dt / (2 * tau) + ...)``, and as dt goes
    to 0 it becomes ``2 * rate * tau``, eqs. 18 and 26 of Agnes et al. 2020.

    :param rate_hz: Rate of the target at which the weight should stop changing, in Hz.
    :param tau_ms: Time constant of both traces, in ms.
    :param dt_ms: Length of one step, in ms.
    :return: The depression constant alpha, without unit.
    """
    p_post = rate_hz * dt_ms / 1000.0
    one_minus_q = -math.expm1(-dt_ms / tau_ms)
    return 2.0 * p_post / one_minus_q


def drift_per_second(
    rate_pre_hz: float,
    rate_post_hz: float,
    alpha: float,
    tau_ms: float,
    dt_ms: float,
) -> float:
    """
    Expected change of the weight in one second, divided by eta.

    The spikes are independent, with a fixed probability in every step. ``alpha_for``
    derives the mean change of one step::

        E[dw] / eta = p_pre * (2 * p_post / (1 - q) - alpha)

    One second has ``1000 / dt`` steps (dt in ms) and ``p_pre * 1000 / dt`` is the rate
    of the source in Hz, so::

        drift = rate_pre * (2 * p_post / (1 - q) - alpha)

    with ``p_post = rate_post * dt / 1000`` and ``q = exp(-dt / tau)``. As dt goes to 0
    it becomes ``2 * tau * rate_pre * rate_post - alpha * rate_pre``, eq. 24 of Agnes et
    al. 2020 divided by eta (tau in seconds).

    It holds for one sample, after the traces have forgotten their start (a few tau),
    and while the weight touches neither of its bounds.

    :param rate_pre_hz: Rate of the source, in Hz.
    :param rate_post_hz: Rate of the target, in Hz.
    :param alpha: Depression per source spike, without unit.
    :param tau_ms: Time constant of both traces, in ms.
    :param dt_ms: Length of one step, in ms.
    :return: Mean of dw / eta per second.
    """
    p_post = rate_post_hz * dt_ms / 1000.0
    one_minus_q = -math.expm1(-dt_ms / tau_ms)
    return rate_pre_hz * (2.0 * p_post / one_minus_q - alpha)


def reference(
    s_pre: np.ndarray,
    s_post: np.ndarray,
    w0: np.ndarray,
    eta: float,
    alpha: float,
    tau_pre_ms: float,
    tau_post_ms: float,
    dt_ms: float,
    w_max: float,
) -> np.ndarray:
    """
    Run the rule step by step, as set out in the module docstring.

    All traces start at 0. The papers use one time constant for both traces; here each
    side has its own.

    :param s_pre: Source spikes, 0 or 1, ``[time, batch, n_source]``.
    :param s_post: Target spikes, 0 or 1, ``[time, batch, n_target]``.
    :param w0: Sizes of the inhibitory weights at the start, 0 or more, ``[n_source,
        n_target]``. Not changed.
    :param eta: Learning rate.
    :param alpha: Depression per source spike, without unit.
    :param tau_pre_ms: Time constant of the source traces, in ms.
    :param tau_post_ms: Time constant of the target traces, in ms.
    :param dt_ms: Length of one step, in ms.
    :param w_max: Largest size of a weight.
    :return: Sizes of the weights after every step, ``[time, n_source, n_target]``.
    """
    time, batch, n_source = s_pre.shape
    n_target = s_post.shape[2]
    assert s_post.shape == (time, batch, n_target)
    assert w0.shape == (n_source, n_target)

    decay_pre = math.exp(-dt_ms / tau_pre_ms)
    decay_post = math.exp(-dt_ms / tau_post_ms)

    x_pre = np.zeros((batch, n_source), dtype=np.float64)
    x_post = np.zeros((batch, n_target), dtype=np.float64)
    w = np.array(w0, dtype=np.float64)
    sizes = np.zeros((time, n_source, n_target), dtype=np.float64)

    for t in range(time):
        # Steps 1 and 2: every trace decays, then takes in the spikes of this step.
        for b in range(batch):
            for i in range(n_source):
                x_pre[b, i] = x_pre[b, i] * decay_pre + float(s_pre[t, b, i])
            for j in range(n_target):
                x_post[b, j] = x_post[b, j] * decay_post + float(s_post[t, b, j])

        for i in range(n_source):
            for j in range(n_target):
                # Step 3: the change, summed over the samples.
                change = 0.0
                for b in range(batch):
                    pre = float(s_pre[t, b, i])
                    post = float(s_post[t, b, j])
                    change += x_pre[b, i] * post  # target spike: eq. 17, term 1
                    change += x_post[b, j] * pre  # source spike: eq. 17, term 2
                    change -= alpha * pre  # source spike: eq. 17, term 3

                # Step 4: one update of the shared weight, held in its bounds.
                w[i, j] = min(max(w[i, j] + eta * change, 0.0), w_max)
                sizes[t, i, j] = w[i, j]

    return sizes


def controlled_target(
    s_post: np.ndarray, rate_hz: float, speed: float, dt_ms: float
) -> np.ndarray:
    """
    The slow control of the average rate, an addition of BindsNET: the target rate that
    each neuron uses at every step. Not from the papers above. In continuous time::

        d mean / dt   = (S_post(t) - mean) / 2.5 s
        d target / dt = speed * (rate - mean),    0 <= target <= 5 * rate

    Both start at ``rate``. In a step the mean decays and takes in the spikes of the
    step, then the target moves, and the weights of the step use this new target.

    :param s_post: Spikes of the neurons, ``[time, copies, n]``. Copies are what shares
        the target of a neuron: the samples of a batch, or the positions of a channel.
    :param speed: Per second.
    :return: The target rates in Hz, ``[time, n]``.
    """
    steps, copies, n = s_post.shape
    decay = math.exp(-dt_ms / 2500.0)
    out = np.zeros((steps, n))
    for j in range(n):
        mean = target = rate_hz
        for t in range(steps):
            spikes = sum(float(s_post[t, c, j]) for c in range(copies)) / copies
            # ``spikes`` in one step are a rate of 1000 / dt times as many per second.
            mean = mean * decay + (1 - decay) * spikes * 1000.0 / dt_ms
            target += speed * dt_ms / 1000.0 * (rate_hz - mean)
            target = min(max(target, 0.0), 5 * rate_hz)
            out[t, j] = target
    return out
