"""Slow reference for a cell that sets the depression rate of STDP, from the paper alone.

Ivanov & Michmizos 2021, "Increasing Liquid State Machine Performance with Edge-of-Chaos
Dynamics Organized by Astrocyte-modulated Plasticity", NeurIPS 2021, arXiv 2111.01760
(Sect. 2.1, Sect. 2.2.1, Appendix A.4). "Liquid" is the paper's word for the recurrent
network that the cell watches.

   eq. 4   dw/dt = A_plus T_pre SUM_o delta(t - t_post^o)
                   - A_minus T_post SUM_i delta(t - t_pre^i)
   eq. 5   tau_plus  dT_pre/dt  = -T_pre  + a_plus  SUM_i delta(t - t_pre^i)
   eq. 6   tau_minus dT_post/dt = -T_post + a_minus SUM_o delta(t - t_post^o)
   eq. 7   tau_astro dA/dt = -A + w_astro SUM_{i in liquid} delta(t - t_i)
                                - w_astro SUM_{j in input}  delta(t - t_j) + b_astro
           The value A of the cell IS the rate A_minus of eq. 4. The cell never spikes.
   eq. 8   BF_proxy(t) = SUM_{i in liquid} delta(t - t_i) / SUM_{j in input} delta(t - t_j)
           Explains the idea only; no rule uses it, so it is not coded here.

   Printed numbers: A_plus = A_minus = 0.15 (without the cell); a_plus = a_minus = 0.1;
   tau_plus = tau_minus = 10 ms; b_astro = A_plus; best accuracy near w_astro = 0.01
   (A.4), and w_astro = 0.0075 in the paragraph on larger liquids; weights kept in
   [-3, 3] (input to liquid), [0, 3] (excitatory, inside the liquid), [-3, 0]
   (inhibitory, inside the liquid). During a sample A_plus and b_astro "were both
   initialized to 0.15 and decayed at a rate of 0.99" (Sect. 2.2.1).

What the paper leaves open, and where it is settled here
   1. tau_astro is not printed: the argument `tau`.
   2. The time step, and exact decay exp(-dt/tau) or Euler 1 - dt/tau: `dt`, `decay`.
   3. The jump of the cell at one spike. Eq. 7 divided by tau_astro and integrated over
      the delta gives w_astro / tau_astro. The text never says so in words: `jump`.
   4. The jump of a trace at one spike. Eqs. 5 and 6 give a / tau in the same way, but the
      text calls a "the discrete contributions of each spike to the trace variable", which
      is a jump of a. The two readings differ by the factor tau = 10: `trace_jump`.
   5. A source and a target spike on one step: does each trace already contain the spike
      of that step? `same_step_pairs`.
   6. Whether the rule reads the cell before or after the cell took in the spikes of the
      step: `read` in depression_rate.
   7. The value of the cell when a run starts: `start`. The paper does not say either
      whether cell and traces are reset between two samples.
   8. "a rate of 0.99" has no unit. It is read as a factor per step. Whether the first step
      has 0.15 or already 0.15 * 0.99: `first_step_decayed` in decaying_rate.

What the paper prints wrongly or loosely (nothing here changes the code)
   a. Eqs. 5 and 6 against their own text, point 4 above.
   b. The text calls the difference of eq. 7 functionally "equivalent" to the ratio of
      eq. 8. They agree only on which group fired more; the ratio has no value when the
      input is silent.
   c. b_astro = A_plus is said to fit the cell to the potentiation rate. That holds for a
      constant b_astro. When both decay during a sample the cell follows late, so even with
      equal numbers of spikes it stays ABOVE A_plus (check 4 at the bottom: with
      tau = 100 steps about twice A_plus after 100 steps).
   d. The time constant in eq. 7 is printed "tau_asto", and the sums over the neurons leave
      out the sum over the spikes of each neuron.

Choices made here
   A. Order in a step: decay first, then the full jumps of the spikes of that step. The
      decay brings the value from t_{k-1} to t_k, and a spike at t_k acts from t_k on.
   B. b is constant during one step: step k uses b[k].
   C. The cell has no bounds, the paper gives none. When the input fires more than the
      liquid its value can fall below 0, and depression then strengthens.
   D. Eq. 4 is applied to the signed weight as printed. "Depression" lowers w also when w is
      negative, so it makes an inhibitory synapse stronger.
   E. Every spike pair counts (eqs. 5 and 6 sum over all spikes). Traces start at 0.
   F. Both terms of a step are added first, then the weight is clipped once.
   G. No delay between source and target: the times in eq. 4 are the spike times.
   H. Every source is connected to every target.

Units: tau, tau_plus, tau_minus and dt share one unit (ms in the paper). Step k stands for
the time k dt. Spikes are arrays [time, neurons] of 0 and 1.
"""

import math

import numpy as np

DECAYS = ("exact", "euler")
CELL_JUMPS = ("w_over_tau", "w")
TRACE_JUMPS = ("a_over_tau", "a")
READS = ("before_step", "after_step")


def _number(name, value):
    if np.ndim(value) != 0 or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be one finite number, not {value!r}")
    return float(value)


def _positive(name, value):
    value = _number(name, value)
    if value <= 0.0:
        raise ValueError(f"{name} must be above 0, not {value}")
    return value


def _choice(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, not {value!r}")


def _flag(name, value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, not {value!r}")


def _array(name, value, shape):
    """A finite float64 copy of exactly this shape (no broadcasting)."""
    value = np.array(value, dtype=np.float64)
    if value.shape != shape:
        raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} has numbers that are not finite")
    return value


def _spikes(name, value):
    value = np.array(value, dtype=np.float64)
    if value.ndim != 2:
        raise ValueError(f"{name} must be [time, neurons], not {value.shape}")
    if value.shape[0] == 0:
        raise ValueError(f"{name} has no time steps")
    if not np.all((value == 0.0) | (value == 1.0)):
        raise ValueError(f"{name} must hold only 0 and 1")
    return value


def _keep(decay, dt, tau):
    """What is left after one step of a value that decays with tau."""
    _choice("decay", decay, DECAYS)
    if decay == "exact":
        return math.exp(-dt / tau)
    if dt > tau:
        raise ValueError(f"the Euler factor 1 - {dt}/{tau} is below 0")
    return 1.0 - dt / tau


def cell_values(
    liquid_spikes, input_spikes, w_astro, b, tau, dt, start, *, decay, jump
):
    """Eq. 7: the value of the cell after every step, array [time].

    In step k, with q the decay factor and J the jump:

        1. A <- q A + (1 - q) b[k]
        2. A <- A + J for every liquid spike of step k, A - J for every input spike

    With b constant over the step, q = exp(-dt/tau) solves eq. 7 exactly between spikes.
    q = 1 - dt/tau is the Euler step A <- A + (dt/tau) (b - A).

    liquid_spikes, input_spikes: [time, neurons], only the neurons that the cell watches.
    b: one number, or one value per step.
    start: the value before the first step.
    decay: "exact" or "euler".
    jump: "w_over_tau" is what eq. 7 says: dA = (1/tau) INTEGRAL w delta dt = w/tau.
        "w" is the other reading, in which one spike adds w_astro itself. It makes the
        effect of the spikes tau times larger: with spike rates r (spikes per unit of time,
        summed over neurons) the mean value settles near b + w (r_liquid - r_input) for the
        first and near b + w tau (r_liquid - r_input) for the second.
    """
    liquid = _spikes("liquid_spikes", liquid_spikes)
    inputs = _spikes("input_spikes", input_spikes)
    steps = liquid.shape[0]
    if inputs.shape[0] != steps:
        raise ValueError(
            f"{steps} steps of liquid but {inputs.shape[0]} of input spikes"
        )
    w_astro = _number("w_astro", w_astro)
    tau = _positive("tau", tau)
    dt = _positive("dt", dt)
    if np.ndim(b) == 0:
        b = [_number("b", b)] * steps
    else:
        b = _array("b", b, (steps,))
    _choice("jump", jump, CELL_JUMPS)
    size = w_astro / tau if jump == "w_over_tau" else w_astro
    q = _keep(decay, dt, tau)

    value = _number("start", start)
    values = np.zeros(steps, dtype=np.float64)
    for k in range(steps):
        value = q * value + (1.0 - q) * b[k]
        for i in range(liquid.shape[1]):
            if liquid[k, i] == 1.0:
                value = value + size
        for j in range(inputs.shape[1]):
            if inputs[k, j] == 1.0:
                value = value - size
        values[k] = value
    return values


def depression_rate(values, start, *, read):
    """The A_minus that eq. 4 uses in every step, from the values of the cell.

    values, start: the result of cell_values and the start it was given.
    read: "after_step": step k uses the value after step k, with the spikes of step k.
        "before_step": step k uses the value left by step k - 1 (the first step uses
        `start`): neither the decay nor the spikes of step k are in it.
    """
    values = np.array(values, dtype=np.float64)
    if values.ndim != 1 or values.shape[0] == 0:
        raise ValueError(f"values must be [time], not {values.shape}")
    values = _array("values", values, values.shape)
    start = _number("start", start)
    _choice("read", read, READS)
    if read == "after_step":
        return values
    rate = np.zeros(len(values), dtype=np.float64)
    rate[0] = start
    for k in range(1, len(values)):
        rate[k] = values[k - 1]
    return rate


def decaying_rate(start, factor, steps, *, first_step_decayed):
    """Sect. 2.2.1: A_plus and b_astro during one sample, one value per step.

    Paper: start = 0.15, factor = 0.99. Step k has start * factor^k, or, with
    first_step_decayed, start * factor^(k + 1).
    """
    start = _number("start", start)
    factor = _number("factor", factor)
    if int(steps) != steps or steps < 1:
        raise ValueError(f"steps must be a whole number above 0, not {steps!r}")
    _flag("first_step_decayed", first_step_decayed)
    rate = np.zeros(int(steps), dtype=np.float64)
    for k in range(int(steps)):
        rate[k] = start * factor ** (k + 1 if first_step_decayed else k)
    return rate


def _trace(spikes_of_one, k, size, q, with_step_k):
    """Eq. 5 or 6 at step k: the sum over all earlier spikes of what is left of each."""
    total = 0.0
    for f in range(k + 1 if with_step_k else k):
        if spikes_of_one[f] == 1.0:
            total += size * q ** (k - f)
    return total


def stdp_weights(
    source_spikes,
    target_spikes,
    start_weights,
    depression,
    potentiation,
    a_plus,
    a_minus,
    tau_plus,
    tau_minus,
    dt,
    w_min,
    w_max,
    *,
    decay,
    trace_jump,
    same_step_pairs,
):
    """Eqs. 4 to 6: the weights after every step, array [time, n_source, n_target].

    For the synapse from i to j, in step k:

        target j spikes:  w <- w + potentiation[k] * T_pre of i  at step k
        source i spikes:  w <- w - depression[k]   * T_post of j at step k
        then w is clipped to [w_min, w_max]

    A trace is not carried along but summed anew from the spikes: a spike on step f leaves
    J q^(k - f) on step k, with J the jump and q the decay factor of one step.

    source_spikes [time, n_source], target_spikes [time, n_target]
    start_weights [n_source, n_target], signed, already inside the limits
    depression, potentiation: A_minus and A_plus, [time], the value used in each step
    w_min, w_max: one number, or [n_source, n_target] (excitatory and inhibitory sources)
    decay: "exact" or "euler", for both traces
    trace_jump: "a_over_tau" is what eqs. 5 and 6 say; "a" is what their text says
    same_step_pairs: True: the traces of step k contain the spikes of step k, so a pair on
        one step changes w by potentiation J_plus - depression J_minus. False: they do not,
        and such a pair changes nothing; the older spikes still decayed up to step k.
    """
    source = _spikes("source_spikes", source_spikes)
    target = _spikes("target_spikes", target_spikes)
    steps, n_source = source.shape
    n_target = target.shape[1]
    if target.shape[0] != steps:
        raise ValueError(
            f"{steps} steps of source but {target.shape[0]} of target spikes"
        )
    shape = (n_source, n_target)
    weights = _array("start_weights", start_weights, shape)
    depression = _array("depression", depression, (steps,))
    potentiation = _array("potentiation", potentiation, (steps,))
    if np.ndim(w_min) == 0:
        w_min = np.full(shape, _number("w_min", w_min))
    if np.ndim(w_max) == 0:
        w_max = np.full(shape, _number("w_max", w_max))
    w_min = _array("w_min", w_min, shape)
    w_max = _array("w_max", w_max, shape)
    if np.any(w_min > w_max):
        raise ValueError("w_min is above w_max")
    if np.any(weights < w_min) or np.any(weights > w_max):
        raise ValueError("start_weights lie outside the limits")
    dt = _positive("dt", dt)
    tau_plus = _positive("tau_plus", tau_plus)
    tau_minus = _positive("tau_minus", tau_minus)
    size_plus = _number("a_plus", a_plus)
    size_minus = _number("a_minus", a_minus)
    _choice("trace_jump", trace_jump, TRACE_JUMPS)
    if trace_jump == "a_over_tau":
        size_plus = size_plus / tau_plus
        size_minus = size_minus / tau_minus
    _flag("same_step_pairs", same_step_pairs)
    q_plus = _keep(decay, dt, tau_plus)
    q_minus = _keep(decay, dt, tau_minus)

    after = np.zeros((steps, n_source, n_target), dtype=np.float64)
    for i in range(n_source):
        for j in range(n_target):
            w = weights[i, j]
            for k in range(steps):
                change = 0.0
                if target[k, j] == 1.0:
                    t_pre = _trace(source[:, i], k, size_plus, q_plus, same_step_pairs)
                    change += potentiation[k] * t_pre
                if source[k, i] == 1.0:
                    t_post = _trace(
                        target[:, j], k, size_minus, q_minus, same_step_pairs
                    )
                    change -= depression[k] * t_post
                w = min(max(w + change, w_min[i, j]), w_max[i, j])
                after[k, i, j] = w
    return after


def _train(steps, *at):
    """One neuron [steps, 1] that spikes on the steps `at`."""
    spikes = np.zeros((steps, 1))
    for k in at:
        spikes[k, 0] = 1.0
    return spikes


def _close(name, got, expected, tolerance=1e-12):
    worst = float(np.max(np.abs(np.asarray(got) - np.asarray(expected))))
    if not worst <= tolerance:
        raise AssertionError(f"{name}: off by {worst}")
    print(f"ok  {name}")


def _fails(name, call):
    try:
        call()
    except ValueError:
        print(f"ok  refuses {name}")
        return
    raise AssertionError(f"{name} was accepted")


def _self_check():
    silent = _train(100)

    # 1. No spikes: A - b shrinks by q in every step. Start 0.4, b = 0.15, tau = 100 dt,
    #    after 100 steps: 0.15 + 0.25 exp(-1) = 0.24196986, and with Euler
    #    0.15 + 0.25 * 0.99^100 = 0.15 + 0.25 * 0.36603234 = 0.24150809.
    for decay, last in (("exact", 0.24196986), ("euler", 0.24150809)):
        got = cell_values(
            silent, silent, 0.01, 0.15, 100.0, 1.0, 0.4, decay=decay, jump="w"
        )
        _close(f"cell relaxes to b, {decay}", got[-1], last, 1e-8)

    # 2. w = 0, b constant, start at b: the rate stays b whatever the spikes do.
    busy = np.ones((100, 3))
    for decay in DECAYS:
        got = cell_values(
            busy, silent, 0.0, 0.15, 100.0, 1.0, 0.15, decay=decay, jump="w"
        )
        _close(f"w = 0 gives a constant rate, {decay}", got, 0.15)

    # 3. One liquid spike on step 2, start at b: b before it, b + J on step 2, then
    #    b + J q^(k - 2). J = 0.01 / 100 = 0.0001 or J = 0.01. An input spike: b - J q^...
    #    Both on the same step: nothing.
    for jump, size in (("w_over_tau", 0.0001), ("w", 0.01)):
        shape = [0.0, 0.0] + [math.exp(-m / 100.0) for m in range(98)]
        expected = 0.15 + size * np.array(shape)
        args = (0.01, 0.15, 100.0, 1.0, 0.15)
        one = _train(100, 2)
        up = cell_values(one, silent, *args, decay="exact", jump=jump)
        down = cell_values(silent, one, *args, decay="exact", jump=jump)
        level = cell_values(one, one, *args, decay="exact", jump=jump)
        _close(f"one liquid spike, {jump}", up, expected)
        _close(f"one input spike, {jump}", down, 0.3 - expected)
        _close(f"one of each, {jump}", level, 0.15)
    #    The integral of eq. 7 over one response is w (all of it, no tau). On the Euler
    #    grid: dt J SUM q^m = dt (w/tau) / (dt/tau) = w exactly. dt = 0.5, tau = 5.
    got = cell_values(
        _train(2000, 0),
        _train(2000),
        0.01,
        0.0,
        5.0,
        0.5,
        0.0,
        decay="euler",
        jump="w_over_tau",
    )
    _close("area of one response is w", 0.5 * sum(got), 0.01)

    # 4. No spikes, b[k] = b0 r^k, start b0. Step 0 leaves b0, and after that
    #    A[k] = b0 q^k + (1 - q) b0 SUM_{m=1..k} q^(k-m) r^m
    #         = b0 q^k + (1 - q) b0 r (r^k - q^k) / (r - q).
    #    With r = 0.99 and q = exp(-0.01) this is close to b0 exp(-k/100) (1 + k/100): at
    #    k = 99 the cell is about twice b, although no neuron spiked.
    b = decaying_rate(0.15, 0.99, 100, first_step_decayed=False)
    _close("decaying rate", [b[0], b[1], b[2]], [0.15, 0.1485, 0.147015])
    late = decaying_rate(0.15, 0.99, 2, first_step_decayed=True)
    _close("decaying rate, first step decayed", late, [0.1485, 0.147015])
    got = cell_values(
        silent, silent, 0.01, b, 100.0, 1.0, 0.15, decay="exact", jump="w"
    )
    r, q = 0.99, math.exp(-0.01)
    expected = [
        0.15 * q**k + (1 - q) * 0.15 * r * (r**k - q**k) / (r - q) for k in range(100)
    ]
    _close("cell behind a decaying b", got, expected, 1e-11)
    _close("  its ratio to b on step 99", got[-1] / b[-1], 1.99, 0.02)

    # 5. The value that the rule reads.
    _close("read after", depression_rate([2, 3, 5], 1, read="after_step"), [2, 3, 5])
    _close("read before", depression_rate([2, 3, 5], 1, read="before_step"), [1, 2, 3])

    # 6. One pair 3 ms apart, tau = 10 ms, a = 0.1, exp(-0.3) = 0.74081822.
    #    Source on step 2, target on step 5: + A_plus[5] a exp(-0.3)
    #        = 0.15 * 0.074081822 = 0.011112273.
    #    Target on step 2, source on step 5: - A_minus[5] a exp(-0.3)
    #        = -0.25 * 0.074081822 = -0.018520456.
    #    The jump a / tau makes both 10 times smaller; Euler has 0.9^3 = 0.729.
    #    The rates of all other steps are set to 9 and must not matter.
    first, second = _train(8, 2), _train(8, 5)
    plus, minus = np.full(8, 9.0), np.full(8, 9.0)
    plus[5], minus[5] = 0.15, 0.25
    trace = (0.1, 0.1, 10.0, 10.0, 1.0, -3.0, 3.0)
    kwargs = {"decay": "exact", "trace_jump": "a", "same_step_pairs": True}
    for w in (1.0, -1.0):
        got = stdp_weights(first, second, [[w]], minus, plus, *trace, **kwargs)
        _close(f"source 3 ms first, w = {w}, before", got[:5], w)
        _close(f"source 3 ms first, w = {w}", got[5:], w + 0.011112273, 1e-9)
        got = stdp_weights(second, first, [[w]], minus, plus, *trace, **kwargs)
        _close(f"target 3 ms first, w = {w}", got[5:], w - 0.018520456, 1e-9)
    other = dict(kwargs, trace_jump="a_over_tau")
    got = stdp_weights(first, second, [[0.0]], minus, plus, *trace, **other)
    _close("the same with the jump a / tau", got[-1], 0.0011112273, 1e-10)
    other = dict(kwargs, decay="euler")
    got = stdp_weights(first, second, [[0.0]], minus, plus, *trace, **other)
    _close("the same with Euler decay", got[-1], 0.15 * 0.0729)

    # 7. Both spikes on step 2: (0.15 - 0.25) * 0.1 = -0.01, or nothing.
    plus, minus = np.full(8, 0.15), np.full(8, 0.25)
    for together, change in ((True, -0.01), (False, 0.0)):
        other = dict(kwargs, same_step_pairs=together)
        got = stdp_weights(first, first, [[1.0]], minus, plus, *trace, **other)
        _close(f"pair on one step, same_step_pairs={together}", got[-1], 1.0 + change)

    # 8. Two sources (steps 2 and 5), two targets (steps 5 and never), all from 0:
    #    only 0 -> 0 (3 ms) and 1 -> 0 (same step, -0.01) change.
    source = np.hstack([first, second])
    target = np.hstack([second, _train(8)])
    got = stdp_weights(source, target, np.zeros((2, 2)), minus, plus, *trace, **kwargs)
    _close("four synapses", got[-1], [[0.011112273, 0.0], [-0.01, 0.0]], 1e-9)

    # 9. Limits: an excitatory weight at 3 cannot rise, an inhibitory one at -3 cannot fall.
    #    Synapse 0 -> 0 has the pair "source first", 1 -> 0 has "target first".
    source = np.hstack([_train(8, 2), _train(8, 6)])
    limits = ([[0.0], [-3.0]], [[3.0], [0.0]])
    got = stdp_weights(
        source, second, [[3.0], [-3.0]], minus, plus, *trace[:5], *limits, **kwargs
    )
    _close("limits", got[-1], [[3.0], [-3.0]], 0.0)

    # 10. Wrong input is refused.
    ok = (0.01, 0.15, 100.0, 1.0, 0.15)
    how = {"decay": "exact", "jump": "w"}
    nan_b = np.full(100, np.nan)
    _fails("a spike of 2", lambda: cell_values(2 * busy, silent, *ok, **how))
    _fails("a spike of nan", lambda: cell_values(np.nan * busy, silent, *ok, **how))
    _fails("one dimension", lambda: cell_values(busy[:, 0], silent, *ok, **how))
    _fails("two lengths", lambda: cell_values(busy[:9], silent, *ok, **how))
    _fails(
        "b that is nan",
        lambda: cell_values(busy, silent, 0.01, nan_b, *ok[2:], **how),
    )
    _fails(
        "b of a wrong length",
        lambda: cell_values(busy, silent, 0.01, [0.15], *ok[2:], **how),
    )
    _fails(
        "an unknown choice",
        lambda: cell_values(busy, silent, *ok, decay="Euler", jump="w"),
    )
    _fails(
        "weights of a wrong shape",
        lambda: stdp_weights(first, second, [1.0], minus, plus, *trace, **kwargs),
    )
    _fails(
        "a start outside the limits",
        lambda: stdp_weights(first, second, [[4.0]], minus, plus, *trace, **kwargs),
    )
    print("all checks passed")


if __name__ == "__main__":
    _self_check()
