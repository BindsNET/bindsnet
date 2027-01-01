"""
Slow, plain reference for triplet STDP, from Pfister & Gerstner (2006), *J. Neurosci.*
26:9673. It shares no code with ``bindsnet``: no traces, but sums over spike times.

Equations 1 to 4 of the paper, with its detectors written out. At a source spike at ``t``
the weight falls by ``o1 (A2- + A3- r2)``, at a target spike it rises by ``r1 (A2+ + A3+
o2)``, where a detector is the sum of ``exp(-(t - t') / tau)`` over the spikes ``t'`` of
its own side, or only the last of them ("nearest spike"). ``r2`` and ``o2`` are read just
before the spike itself counts (the paper's epsilon). Two spikes in the same step form a
pair on both sides, as in every pair rule of BindsNET; the paper does not say.
"""

import math

# The measured means and standard errors below are those of the paper's Figures 3 and 4, and
# the errors E those of Figure 6, read from the vector graphics of the authors
# (lcnwww.epfl.ch/gerstner/PUBLICATIONS/jneuro_triplet_figures_caption.pdf) to about 0.0004.
# The tables print the same numbers with two digits. With the means and standard errors of
# Tables 1 and 2, and the printed parameters, none of the errors E comes out.

# Weight changes measured in slices of visual cortex, Table 1: repetition frequency in Hz,
# target time minus source time in ms, mean and standard error. 60 pairs each.
CORTEX = [
    (0.1, 10, -0.0361, 0.0483),
    (10, 10, 0.1407, 0.0964),
    (20, 10, 0.2854, 0.1444),
    (40, 10, 0.5264, 0.1125),
    (50, 10, 0.5585, 0.2571),
    (0.1, -10, -0.2930, 0.0803),
    (10, -10, -0.4133, 0.1124),
    (20, -10, -0.3412, 0.0964),
    (40, -10, 0.5584, 0.3212),
    (50, -10, 0.7512, 0.1927),
]

# Table 3: A2+, A3+, A2-, A3-, tau_x, tau_y, and the error E of the fit, for which the table
# prints 0.33, 0.34, 0.22, 0.34. "nearest" and "all" say which spikes interact.
CORTEX_FITS = {
    ("all", "full"): (5e-10, 6.2e-3, 7e-3, 2.3e-4, 101.0, 125.0, 0.3332),
    ("all", "minimal"): (0.0, 6.5e-3, 7.1e-3, 0.0, None, 114.0, 0.3465),
    ("nearest", "full"): (8.8e-11, 5.3e-2, 6.6e-3, 3.1e-3, 714.0, 40.0, 0.2253),
    ("nearest", "minimal"): (0.0, 5e-2, 8e-3, 0.0, None, 40.0, 0.3446),
}


def _four(middle):
    """A target-source pair around 0 and a source-target pair around ``middle``, each 5 ms
    long: the paper's quadruplet, with its ``T`` as ``middle``."""
    return [2.5, middle - 2.5], [-2.5, middle + 2.5]


# Weight changes measured in cultures of hippocampus, Table 2: source times and target times
# of one repetition in ms, mean and standard error. 60 repetitions, one per second.
HIPPOCAMPUS = [
    ([0], [10], 0.2500, 0.0500),
    ([0], [-10], -0.1700, 0.0500),
    (*_four(-88.5), -0.0029, 0.0300),
    (*_four(83.7), 0.0635, 0.0350),
    (*_four(20), 0.2067, 0.0408),
    ([-5, 5], [0], -0.0054, 0.0435),
    ([-10, 10], [0], 0.0327, 0.0354),
    ([-15, 5], [0], 0.0055, 0.0299),
    ([-5, 15], [0], 0.2392, 0.0570),
    ([0], [-5, 5], 0.3261, 0.0380),
    ([0], [-10, 10], 0.3425, 0.0380),
    ([0], [-5, 15], 0.2175, 0.0761),
    ([0], [-15, 5], 0.2881, 0.0489),
]

# Table 4, in the order of Table 3. For E it prints 2.9, 3.4, 2.9, 2.9.
HIPPOCAMPUS_FITS = {
    ("all", "full"): (6.1e-3, 6.7e-3, 1.6e-3, 1.4e-3, 946.0, 27.0, 2.9446),
    ("all", "minimal"): (5.3e-3, 8e-3, 3.5e-3, 0.0, None, 40.0, 3.4246),
    ("nearest", "full"): (4.6e-3, 9.1e-3, 3e-3, 7.5e-9, 575.0, 47.0, 2.8566),
    ("nearest", "minimal"): (4.6e-3, 9.1e-3, 3e-3, 0.0, None, 48.0, 2.8566),
}

# Figure 6, A and B: the best error of a rule of pairs, which no table prints.
PAIR_ERRORS = {"cortex": (7.589, 7.389), "hippocampus": (9.231, 10.467)}  # all, nearest
TAU_PLUS, TAU_MINUS = 16.8, 33.7  # ms, from Bi & Poo (2001), the same in all fits


def detector(times, t, tau, nearest, before):
    """What the spikes at ``times`` have left at ``t``; ``before``: without one at ``t``."""
    past = [u for u in times if (u < t if before else u <= t)]
    if nearest:
        past = past[-1:]
    return sum(math.exp(-(t - u) / tau) for u in past)


def change(source, target, fit, tau_plus, tau_minus, nearest):
    """Weight change of one synapse from the sorted spike times of its two neurons."""
    a2_plus, a3_plus, a2_minus, a3_minus, tau_x, tau_y = fit[:6]
    w = 0.0
    for t in source:
        r2 = detector(source, t, tau_x, nearest, before=True) if a3_minus else 0.0
        o1 = detector(target, t, tau_minus, nearest, before=False)
        w -= o1 * (a2_minus + a3_minus * r2)
    for t in target:
        o2 = detector(target, t, tau_y, nearest, before=True) if a3_plus else 0.0
        r1 = detector(source, t, tau_plus, nearest, before=False)
        w += r1 * (a2_plus + a3_plus * o2)
    return w


def protocols():
    """The spike times, in ms from 0, of every row of Table 1, mean and standard error."""
    rows = []
    for rate, delay, mean, error in CORTEX:
        starts = [round(i * 1000 / rate) for i in range(60)]
        source, target = max(0, -delay), max(0, delay)
        rows.append(
            ([s + source for s in starts], [s + target for s in starts], mean, error)
        )
    return rows


def culture_protocols():
    """The same for Table 2."""
    rows = []
    for source, target, mean, error in HIPPOCAMPUS:
        first = min(source + target)
        times = [
            sorted(1000 * i + t - first for i in range(60) for t in side)
            for side in (source, target)
        ]
        rows.append((*times, mean, error))
    return rows


def fit_error(changes, rows):
    """Equation 5: the mean of the squared distances in units of the standard error."""
    return sum(((c - m) / e) ** 2 for c, (*_, m, e) in zip(changes, rows)) / len(rows)
