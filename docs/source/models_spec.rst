Neural model specifications
===========================

This page gives the **mathematical specification** of the neuron, and learning-rule
models BindsNET implements: the difference equations actually solved each timestep and
the default parameters with units. Equations and defaults below were transcribed from
the source (``bindsnet/network/nodes.py``, ``bindsnet/learning/MCC_learning.py`` and, for
the older classes, ``bindsnet/learning/learning.py``); when
in doubt, the source is authoritative. Parameter defaults are stated as of package
version 0.4.0.

Discretization
--------------

BindsNET does not integrate ODEs symbolically. Continuous-time dynamics are converted to
**difference equations** and advanced at a fixed timestep :math:`dt` (milliseconds; the
examples use :math:`dt = 1.0`). A network-wide :math:`dt` is set on the
``Network`` object. Exponential leak terms are precomputed once per :math:`dt` as a
decay factor

.. math::

   \text{decay} = \exp\!\left(-\,dt / \tau\right),

so a leaky variable :math:`y` relaxing toward a baseline :math:`y_0` updates as
:math:`y \leftarrow \text{decay}\,(y - y_0) + y_0`.

Notation: :math:`v` membrane voltage, :math:`v_\text{rest}` rest, :math:`v_\text{reset}`
post-spike reset, :math:`v_\text{thr}` threshold, :math:`s` spike (boolean),
:math:`x` spike trace, :math:`\tau` a time constant. All voltages are in millivolts and
follow the biological convention used in the code (e.g. rest :math:`-65`\ mV).

Neuron models
-------------

All neuron layers live in ``bindsnet.network.nodes``. Spikes are emitted when the
(possibly adapted) threshold is crossed; most models then apply a reset and a refractory
period ``refrac`` during which inputs are ignored and the neuron does not spike
(``SRM0Nodes`` can: its spikes are random). It lasts the smallest whole number of
steps that covers ``refrac``; a rest of less than 2% of a step, which rounding leaves at
steps such as 0.1 ms, does not count (``CurrentLIFNodes``: one step less). In single
precision this holds for pauses up to 1,500 steps. Optional spike **traces** decay with
time constant ``tc_trace`` (default 20 ms) and are used by the trace-based learning
rules.

McCulloch–Pitts (``McCullochPitts``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Stateless threshold unit; the voltage equals the input and a spike is emitted when it
reaches threshold.

.. math::

   v_t = x_t, \qquad s_t = \big[\,v_t \ge v_\text{thr}\,\big]

Defaults: ``thresh`` :math:`= 1.0`.

Integrate-and-fire (``IFNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Non-leaky accumulator with reset and refractory period.

.. math::

   v_t = v_{t-1} + \mathbb{1}[\text{refrac}\le 0]\,x_t, \qquad
   s_t = [\,v_t \ge v_\text{thr}\,], \qquad v_t \leftarrow v_\text{reset}\ \text{if}\ s_t

Defaults: ``thresh`` :math:`=-52`, ``reset`` :math:`=-65`, ``refrac`` :math:`=5`.

Leaky integrate-and-fire (``LIFNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Leak toward rest, integrate input, threshold-reset-refractory.

.. math::

   v_t = \text{decay}\,(v_{t-1} - v_\text{rest}) + v_\text{rest} + x_t,
   \qquad \text{decay} = \exp(-dt/\tau_\text{decay})

.. math::

   s_t = [\,v_t \ge v_\text{thr}\,], \qquad v_t \leftarrow v_\text{reset}\ \text{if}\ s_t

Defaults: ``thresh`` :math:`=-52`, ``rest`` :math:`=-65`, ``reset`` :math:`=-65`,
``refrac`` :math:`=5`, ``tc_decay`` :math:`=100`\ ms. Inputs are masked to zero while a
neuron is refractory.

``BoostedLIFNodes`` is a performance-oriented LIF variant (per source: no separate
rest/reset/lower-bound handling); use it when those features are not needed.

Current-based LIF (``CurrentLIFNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Adds a decaying synaptic **current** :math:`i` between input and membrane:

.. math::

   i_t = i_\text{decay}\,i_{t-1} + x_t, \qquad
   v_t = \text{decay}\,(v_{t-1} - v_\text{rest}) + v_\text{rest}
         + \mathbb{1}[\text{refrac}\le 0]\,i_t

with :math:`i_\text{decay} = \exp(-dt/\tau_{i})`. See source for the ``tc_i_decay``
default and the remaining (LIF-shared) parameters.

Adaptive-threshold LIF (``AdaptiveLIFNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
LIF with a threshold adaptation variable :math:`\theta` that increases on each spike and
decays otherwise:

.. math::

   \theta_t = \theta_\text{decay}\,\theta_{t-1} + \theta_+ \textstyle\sum s_t,
   \qquad s_t = [\,v_t \ge v_\text{thr} + \theta_t\,]

Defaults add ``theta_plus`` :math:`=0.05`, ``tc_theta_decay`` :math:`=10^{7}`\ ms (on top
of the LIF defaults). Adaptation is applied while ``learning`` is enabled.

Diehl & Cook 2015 (``DiehlAndCookNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Adaptive-threshold LIF tuned for the Diehl & Cook (2015) MNIST replication, with the
additional ``one_spike`` option (default ``True``) that permits at most one spike per
layer per timestep, or one per group with ``one_spike_groups``. ``charge_losers=False``
leaves a neuron that loses the draw as it was: not reset, and its threshold not raised. Same parameter defaults as ``AdaptiveLIFNodes``. Used by the
``DiehlAndCook2015`` model and ``examples/mnist/eth_mnist.py``.

Conductance-based LIF (``ConductanceNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``DiehlAndCookNodes`` with synapses as in eqs. (1) and (2) of Diehl & Cook (2015):

.. math::

   \tau \frac{dv}{dt} = (E_\text{rest} - v) + g_e (E_\text{exc} - v)
   + g_i (E_\text{inh} - v), \qquad
   \tau_{g_e} \frac{dg_e}{dt} = -g_e, \quad \tau_{g_i} \frac{dg_i}{dt} = -g_i

A spike raises :math:`g_e` by a positive weight, or :math:`g_i` by the size of a negative
one. All weights of one connection need the same sign. The step uses the mean
:math:`\bar g` of each conductance over the step:

.. math::

   \bar g = g\,\frac{\tau_g}{dt}\left(1 - e^{-dt/\tau_g}\right), \qquad
   G = 1 + \bar g_e + \bar g_i, \qquad
   v_\infty = (E_\text{rest} + \bar g_e E_\text{exc} + \bar g_i E_\text{inh}) / G

.. math::

   v \leftarrow v_\infty + (v - v_\infty)\, e^{-G\,dt/\tau}

Defaults: ``e_exc`` :math:`=0`, ``e_inh`` :math:`=-100`, ``tc_g_exc`` :math:`=1`\ ms,
``tc_g_inh`` :math:`=2`\ ms, from the program of the paper's authors; the paper gives no
values. ``DiehlAndCook2015``, ``DiehlAndCook2015v2`` and ``IncreasingInhibitionNetwork``
use this layer with ``conductance=True``. Tested against a fine integration of the equations
in ``test/network/test_conductance.py``.

Izhikevich (``IzhikevichNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Two-variable model (membrane :math:`v`, recovery :math:`u`) integrated with two half
Euler steps per timestep:

.. math::

   v \leftarrow v + \tfrac{dt}{2}\,(0.04 v^2 + 5 v + 140 - u + x)\quad(\text{applied twice}),
   \qquad u \leftarrow u + dt\,a\,(b v - u)

On spike (:math:`v \ge v_\text{thr}`): :math:`v \leftarrow c`, :math:`u \leftarrow u + d`.
Excitatory/inhibitory populations are parameterized as in Izhikevich (2003): excitatory
:math:`a=0.02,\,b=0.2,\,c=-65+15r^2,\,d=8-6r^2`; inhibitory
:math:`a=0.02+0.08r,\,b=0.25-0.05r,\,c=-65,\,d=2`, with :math:`r\sim U(0,1)`.

SRM0 (``SRM0Nodes``)
~~~~~~~~~~~~~~~~~~~~~
Simplified Spike Response Model with **stochastic** ("escape noise") firing:

.. math::

   v_t = \text{decay}\,(v_{t-1}-v_\text{rest}) + v_\text{rest}
         + \mathbb{1}[\text{refrac}\le 0]\,\varepsilon_0\,x_t

.. math::

   \rho = \rho_0 \exp\!\Big(\tfrac{v_t - v_\text{thr}}{\Delta_\text{thr}}\Big),
   \qquad P(\text{spike}) = 1 - e^{-\rho\,dt},
   \qquad s_t = [\,U(0,1) < P(\text{spike})\,]

On spike: :math:`v \leftarrow v_\text{reset}`, by default -75 mV, 5 mV below the default rest. There is
no pause after a spike by default (``refrac=0``): only the lower voltage makes the next spike
less likely. Both are as in Fig. 1A of Vasilaki et al. (2009), where the voltage is the same
after every spike. Their eq. (11) differs: there a spike lowers the voltage by 5 mV, so rates
under strong input would be higher. With ``refrac`` above 0 the neuron ignores its input for that
time and can still spike.

Cumulative SRM (``CSRMNodes``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Cumulative Spike Response Model (Gerstner & van Hemmen 1992; Gerstner et al. 1996):
refractoriness and adaptation arise from the summed after-potentials of several previous
spikes rather than only the most recent one. See the source for the response-kernel
implementation.

Input (``Input``)
~~~~~~~~~~~~~~~~~
Passes externally provided spike tensors (e.g. from ``bindsnet.encoding``) into the
network; it has no internal membrane dynamics.

Learning rules
--------------

Learning rules live in ``bindsnet.learning.MCC_learning``. They work on a
``MulticompartmentConnection``, which the ``MCC_`` functions such as ``MCC_Connection``
return. The older connection classes have rules of the same names in ``bindsnet.learning``;
both are deprecated and will be removed in 0.5.0 (see :ref:`guide_moving`). The rules modify connection weights ``w`` from
pre-synaptic spikes/traces (``source``) and post-synaptic spikes/traces (``target``).
``nu`` is the (pre, post) learning-rate pair; ``reduction`` aggregates over the batch;
``weight_decay`` optionally decays weights each step. Each of the two rates is a number or
a tensor with one rate per weight. On a ``MulticompartmentConnection`` the rates can be
changed during training with ``scale_learning_rates``, on a rule or on the whole
``Network``. This is a tool for training, not part of any of the models below.

Post-pre STDP (``PostPre``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Trace-based spike-timing-dependent plasticity (requires traces on both layers). For a
dense connection (``MCC_Connection``) the per-step update is

.. math::

   \Delta w = -\,\nu_\text{pre}\;(s_\text{pre} \otimes x_\text{post})
              \;+\; \nu_\text{post}\;(x_\text{pre} \otimes s_\text{post})

i.e. a pre-synaptic spike **depresses** the synapse in proportion to the post-synaptic
trace, and a post-synaptic spike **potentiates** it in proportion to the pre-synaptic
trace. Convolutional and locally-connected variants apply the same rule patch-wise.

This is the additive pair-based trace STDP of Morrison, Diesmann & Gerstner (2008),
*Biol. Cybern.* 98:459-478, eqs. (11)-(14), with :math:`F_+ = \nu_\text{post}`,
:math:`F_- = \nu_\text{pre}`. Traces follow their Sect. 2.3: ``traces_additive=True``
accumulates 1 per spike; ``traces_additive=False`` resets the trace to 1 on each spike.
Validated in ``test/network/test_learning_rule_specs.py``.

On a ``MulticompartmentConnection``, ``signal=layer`` multiplies :math:`\nu_\text{pre}` by
what that layer holds at the step. With :math:`\nu_\text{pre} = 1` and the voltage of a cell
that never spikes this is the plasticity of Ivanov & Michmizos (2021), arXiv 2111.01760,
eqs. (4)-(7). There the rate of depression follows

.. math::

   \tau \frac{dA}{dt} = -A + w \sum_{i \in \text{network}} \delta(t - t_i)
                        - w \sum_{j \in \text{input}} \delta(t - t_j) + b

so a spike moves the rate by :math:`w / \tau`. This is eq. (4) as printed, the same for
excitatory and inhibitory synapses; the authors' code turns the signs round for inhibitory
ones, which this rule does not do.

An example is in ``bindsnet/learning/README.md``. The cell and the weights are compared with
a reference written from the paper in ``test/network/test_signal_as_rate.py``. No script in
this repository measures the accuracy of such a network.

.. note::

   ``PostPre`` is **not** the rule of Diehl & Cook (2015) even though it is the rule
   used by the ``DiehlAndCook2015`` model. The paper's main rule, eq. (3), changes weights
   only on post-synaptic spikes,
   :math:`\Delta w = \eta (x_\text{pre} - x_\text{tar})(w_\max - w)^\mu`,
   with a target trace :math:`x_\text{tar}`; ``PostPre`` has no target trace and adds a
   depression term on pre-synaptic spikes instead. The paper also tests three other rules.
   One of them, eqs. (5) and (6), changes weights on pre- and post-synaptic spikes;
   ``PostPre`` is that rule with :math:`\mu = 0` and :math:`x_\text{tar} = 0`, except that
   its trace is set to 1 by a spike and not increased by 1.

Hebbian (``Hebbian``)
~~~~~~~~~~~~~~~~~~~~~~
Both pre- and post-synaptic events **increase** the weight (no depression term),
proportional to the opposite layer's trace.

Weight-dependent post-pre (``WeightDependentPostPre``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``PostPre`` whose potentiation/depression magnitudes are scaled by the distance of the
weight from its bounds (``wmin``/``wmax``), yielding soft saturation at the limits:
Morrison et al. (2008) eqs. (13)-(14) with :math:`F_+ = \nu_\text{post}(w_\max - w)` and
:math:`F_- = \nu_\text{pre}(w - w_\min)` (the multiplicative / soft-bound rule). The
multicompartment rule is validated in ``test/network/test_rule_weight_dependent.py``.

Diehl & Cook STDP (``DiehlAndCook``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The post-spike-only rule of Diehl & Cook (2015), *Front. Comput. Neurosci.* 9:99,
Sect. 2.3 "Learning": on every post-synaptic spike

.. math::

   \\Delta w = \\eta\\,(x_\\text{pre} - x_\\text{tar})\\,(w_\\max - w)^\\mu

where the pre-synaptic trace :math:`x_\\text{pre}` is increased by 1 on each
pre-synaptic spike and decays exponentially (``traces_additive=True``),
:math:`x_\\text{tar}` is the target trace value ("the higher the target value, the lower
the synaptic weight will be"), :math:`w_\\max` is ``wmax`` and :math:`\\mu` the weight
dependence. Pre-synaptic spikes do not change the weight. Keyword arguments ``x_tar``
(default 0) and ``mu`` (default 1); the paper gives no numeric values for them. Only
the post-synaptic learning rate ``nu[1]`` is used. ``MCC_learning.DiehlAndCook`` works on
every connection shape that learns (for the older classes,
``bindsnet.learning.DiehlAndCook`` works on ``Connection`` and ``LocalConnection``);
``DiehlAndCook2015(learning_rule=MCC_learning.DiehlAndCook, ...)``
switches the model to it. Validated in ``test/network/test_learning_rule_specs.py``.

Triplet STDP (``TripletSTDP``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Pfister & Gerstner (2006), *J. Neurosci.* 26:9673, eqs. (1)-(4), on a
``MulticompartmentConnection``:

.. math::

   \Delta w = -\eta_\text{pre}\,s_\text{pre}\,o_1\,[A_2^- + A_3^-\,r_2]
              + \eta_\text{post}\,s_\text{post}\,r_1\,[A_2^+ + A_3^+\,o_2],

with :math:`r_1, o_1` the traces of the source and the target layer (time constants
:math:`\tau_+, \tau_-`) and :math:`r_2, o_2` slower traces of the same spikes
(:math:`\tau_x, \tau_y`), read before the spike of the step is added. Traces that add up
give the paper's "all-to-all" version, the others its "nearest-spike" version. Compared in
``test/network/test_rule_triplet.py`` with sums over spike times. With the parameters of the
paper's Tables 3 and 4 it gives the errors of all eight fits as Figure 6 draws them, to visual
cortex (0.333, 0.347, 0.225, 0.345, within 0.003) and to hippocampus (2.94, 3.42, 2.86, 2.86,
within 0.02); the rounding of those parameters allows the rest. The measured values have to be
those that Figures 3 and 4 draw: Tables 1 and 2 print them with two digits, and with them the
errors are off by 0.004 to 0.01 and by 0.12 to 0.16.
``bindsnet/learning/README.md`` says when to use this rule and when ``PostPre``.

**Which rules use the time of a spike?** On spoken digits (Spiking Heidelberg Digits,
3,000 recordings, ``DiehlAndCook2015`` with 100 neurons, 20 seeds) three rules learned more
from the real spike times than from recordings that kept only the number of spikes per
channel: ``TripletSTDP`` with the hippocampal parameters (29% against 21% of the test
recordings), ``PostPre`` (25% against 20%) and ``DiehlAndCook`` (32% against 28%). For
``TripletSTDP`` with the parameters of the visual cortex this was not shown. All of this is
far below what a linear classifier reaches on the spike counts alone (57%, trained on all
recordings): these networks show what a rule reads, not how to recognise speech.

Inhibitory STDP (``InhibitorySTDP``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
For the negative weights of inhibitory synapses, on a ``MulticompartmentConnection``: Vogels,
Sprekeler, Zenke, Clopath & Gerstner (2011), *Science* 334:1569, eq. (1), spike by spike as
eqs. (15)-(17) of Agnes, Luppi & Vogels (2020), *J. Neurosci.* 40:9634,

.. math::

   \Delta |w| = \eta\,\big[x_\text{pre}\,s_\text{post} + s_\text{pre}\,(x_\text{post} - \alpha)\big].

It strengthens inhibition until each target neuron fires at ``target_rate`` around the
inhibitory spikes. Its average rate lies below that if excitation and inhibition follow the same
signals, by 14% with the input of the program that Vogels et al. published. In steps of
``dt`` a trace already holds the spikes of its own step, so
:math:`\alpha = 2\,\rho_0\,\delta t / (1 - e^{-\delta t/\tau})` for the target rate
:math:`\rho_0`, in place of the papers' :math:`2\,\rho_0\,\tau`. For 5 Hz, 20 ms and steps of
1 ms that is 0.2050 in place of 0.2. Neither Agnes et al. nor the main text of Vogels et al.
says how a source and a target spike in the same step count (the supplement of Vogels et al.
was not checked); here each finds the other in its trace, so the pair counts twice, as it does
in ``PostPre``. Validated in ``test/network/test_rule_inhibitory.py``.

``rate_control``, 0 by default, is an addition of BindsNET and not part of these papers: a slow
control that brings the average rate itself to :math:`\rho_0`. It is inspired by the integral
control of a neuron's threshold in Harnack, Pelko, Chaillet, Chitour & van Rossum (2015),
*PLoS Comput. Biol.* 11:e1004357, and by the moving target of the inhibitory rule in Miehl &
Gjorgjieva (2022), *PLoS Comput. Biol.* 18:e1010682, eq. (23). Each target neuron uses
:math:`f\alpha` in place of :math:`\alpha`, with

.. math::

   \dot{\bar r} = (s_\text{post} - \bar r) / 2.5\,\text{s}, \qquad
   \dot f = k\,(1 - \bar r / \rho_0), \qquad 0 \le f \le 5,

where :math:`s_\text{post}` is the train of its spikes, :math:`k` the ``rate_control`` per
second, and :math:`f = 1`, :math:`\bar r = \rho_0` at the start. The rate first falls too low,
and at high target rates it can begin to swing: ``bindsnet/learning/README.md`` says what was
tested.

Reward-modulated STDP (``MSTDP``, ``MSTDPET``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Three-factor rules: a STDP-like eligibility signal is gated by a scalar **reward**.
``MSTDP`` modulates the immediate pre/post correlation by reward; ``MSTDPET`` adds an
**eligibility trace** that accumulates the correlation over time (time constant
``tc_e_trace``) before reward gating. Reward is supplied via the pipeline / an
``AbstractReward`` (e.g. ``MovingAvgRPE``).

Both follow the discrete-time equations of Florian (2007), *Neural Comput.*
19:1468-1502: traces (3.11)-(3.12), eligibility (3.10), ``MSTDP`` update (3.9)
:math:`w(t+\delta t) = w(t) + \gamma\, r(t+\delta t)\, \zeta(t)`, and ``MSTDPET``
(2.7)-(2.8). The reward passed to ``network.run`` at a step therefore multiplies the
eligibility of the previous step (``zero_lag=False``, the default). Defaults
``tc_plus = tc_minus = 20``, ``tc_e_trace = 25``, ``a_plus = 1``, ``a_minus = -1`` are
the paper's. Validated in ``test/network/test_mstdp_florian.py``.

On a ``MulticompartmentConnection`` these two rules and ``Rmax`` can read a layer at every
step in place of ``reward``: ``signal=layer``, of one neuron or of one per target neuron,
and ``signal_var``, ``"s"``, ``"x"`` or ``"v"``. The value of the layer at a step then is
:math:`r(t+\delta t)`. An example is in ``bindsnet/learning/README.md``; tested in
``test/network/test_signal.py``.

A reward that arrives late and fades
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Izhikevich (2007), *Cereb. Cortex* 17:2443-2452, eqs. (1)-(3): :math:`\dot c = -c/\tau_c +
\text{STDP}`, :math:`\dot w = c\,d` and :math:`\dot d = -d/\tau_d + \text{reward}`. This is
``MSTDPET`` with ``tc_e_trace`` = 1,000 ms as :math:`\tau_c`, and as its ``signal`` the trace
:math:`d` of an ``Input`` layer: ``Input(n=1, traces=True, traces_additive=True,
tc_trace=200.0, trace_scale=0.5)`` and ``signal_var="x"``. A reward is an input of 1 to that
layer. The weakening peak of the paper's STDP is 1.5 times the strengthening one (Fig. 1b):
``network.run(..., a_plus=1.0, a_minus=-1.5)``. Its weights lie between 0 and 4 mV.
Differences:

* Scale: ``MSTDPET`` divides the trace by ``tc_e_trace`` and counts in ms, and the paper
  counts in seconds. So with ``nu = 1`` the weights change ``1000 / tc_e_trace`` times as much
  as in the paper: the same at 1,000 ms, and twice as much at 500 ms.
* A pair of spikes counts from the step after it, as in Florian's equations.
* ``MSTDPET`` counts every pair of spikes. The paper does not say which pairs it counts, nor
  the time constants of its STDP.
* The constant background of dopamine in the paper, 0.01 uM per second, is an input of
  0.00002 at every step of 1 ms. Without it nothing changes before the first reward. The
  trace starts at 0 and not at the level of the background, 0.002 uM.

Validated in ``test/network/test_reward_layer.py``.

Expected reward for every stimulus (``StimulusRPE``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Fremaux, Sprekeler & Gerstner (2010), *J. Neurosci.* 30:13326-13337, eq. (12). The reward
prediction error of a trial with stimulus :math:`m` is :math:`R - E_m`, with the average from
before the trial, and then :math:`E_m \leftarrow E_m + (R - E_m)/\tau_R`, with :math:`\tau_R` = 5
trials of that stimulus. Give the object to ``Network(reward_fn=...)``. The paper does not say
where :math:`E_m` starts; here it is 0, and ``warm_up`` keeps the error at 0 for the first
trials of each stimulus. Validated in ``test/network/test_reward_per_stimulus.py``.

Rmax (``Rmax``)
~~~~~~~~~~~~~~~
Reward-maximizing rule for stochastic ``SRM0Nodes``: Vasilaki, Fremaux, Urbanczik,
Senn & Gerstner (2009), *PLoS Comput. Biol.* 5(12):e1000586, eqs. (7)-(8) with the
escape rate of eq. (13). The eligibility trace decays with ``tc_e_trace`` and, on each
step, adds :math:`[Y_i - p_i / (1 + (\tau_c/\delta t)\, p_i)]` times the additive
pre-synaptic trace of the spikes that have reached neuron :math:`i`, where :math:`Y_i` is the post-synaptic spike and
:math:`p_i = 1 - e^{-\rho_i \delta t}` its spike probability; ``tc_c`` is
:math:`\tau_c` (``0`` = strict policy gradient, ``inf`` = naive Hebbian). The constant
:math:`g'/g = 1/\Delta u` of eq. (8) is absorbed into ``nu``. Validated in
``test/network/test_learning_rule_specs.py``, and ``MCC_learning.Rmax`` for every
connection shape in ``test/network/test_rule_rmax.py``. With ``tc_c = inf`` the second
term is 0, also where :math:`p_i = 0`.

Behavioral time scale plasticity (``BTSP``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
One plateau potential in a target neuron strengthens the inputs that were active in the
seconds before and after it: Madar, Jiang, Dong & Sheffield (2025), *Nat. Neurosci.* 28:848,
eqs. (11) and (16)-(18); discovered by Bittner et al. (2017), *Science* 357:1033. On a
``MulticompartmentConnection``:

.. math::

   \Delta w = A\,P_\text{pre}\,S_\text{plateau} + A\,b\,P_\text{plateau}\,S_\text{pre},
   \qquad w \leftarrow (w + \Delta w)\,\frac{\sum w(t_0)}{\sum (w + \Delta w)},

with the sums over the weights of one target neuron on this connection. The plateaus
:math:`S_\text{plateau}` are the spikes of another layer, ``signal=layer``: one step above 0
is one plateau, and its size counts. The traces :math:`P` add 1 per spike and fall with
``tc_pre`` = 1,310 ms and ``tc_plateau`` = 690 ms. :math:`A` is ``nu``, which has to be given,
and :math:`b` is ``gain_after`` = 1.1. The defaults are the paper's. While learning is off the
traces stand still, so call ``reset_state_variables()`` after a pause.

Three points where the paper leaves a choice or disagrees with itself. Its eq. (15), for one
pair of spikes, has the wrong sign in the exponent for an input before the plateau and lacks the
factor :math:`b` for one after it, so eqs. (16)-(18) count. A trace falls by
:math:`e^{-\delta t/\tau}` per step. The paper takes :math:`1 - \delta t/\tau`, which at 1 ms
gives 0.12% less growth for an input 4 s before the plateau and 0.21% less for one 2 s after
it. An input spike and a plateau in the same step are one pair, with the input first.
Validated in ``test/network/test_rule_btsp.py``.

Spike clamps and traces
~~~~~~~~~~~~~~~~~~~~~~~
``network.run(..., clamp={layer: mask}, unclamp={layer: mask})`` forces or suppresses
spikes for a step. The clamp is applied inside ``Nodes.forward`` *before* the spike
trace ``x`` is updated, so a forced spike leaves a trace and a suppressed spike does
not; the learning rules therefore treat clamped spikes exactly like natural ones. A
forced spike does not reset the neuron's voltage or start its refractory period.
(Before September 2026 the clamp was applied after the trace update, so clamped
spikes entered the same-step potentiation term but never the trace.)

Sign of the weights (``enforce_polarity``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
``enforce_polarity=True`` on a multicompartment ``Weight`` keeps every source neuron
excitatory or inhibitory (Dale's principle). The sign is that of the sum of the neuron's
starting weights; a sum of 0 counts as excitatory. Starting weights of the other sign
become 0, and no weight crosses 0 while learning: 0 is the lower limit of an excitatory
neuron's weights and the upper limit of an inhibitory one's. On a convolution the sign is
per input channel, because all neurons of a channel share one kernel. A bool tensor
(``True`` for excitatory) sets the signs by hand. The signs are saved with the weights.

Sparse weights
~~~~~~~~~~~~~~
Learning on a sparse multicompartment ``Weight`` applies the rule to the stored weights
only. A synapse that is missing at the start stays missing; a stored weight that reaches 0
stays stored and can grow again. The old ``SparseConnection`` fills in missing synapses.

Mean-field input
~~~~~~~~~~~~~~~~
``MCC_MeanFieldConnection`` (and the old ``MeanFieldConnection``) gives target :math:`j`
of sample :math:`b` the input :math:`w_j\,\langle s_b\rangle`, where
:math:`\langle s_b\rangle` is the mean over the source neurons of that sample's spikes.
The ``MeanField`` feature replaces every spike by the same mean and keeps one weight per
pair of neurons: :math:`\langle s_b\rangle \sum_i w_{ij}`. The two are equal when
:math:`w_{ij} = w_j / n_\text{source}`.

Known deviations from the papers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
* ``PostPre`` is not the Diehl & Cook (2015) rule (see the note above). The
  ``DiehlAndCook2015`` model keeps ``PostPre`` as its default because that is what the
  published BindsNET replication used; the paper's rule is available as
  ``DiehlAndCook`` and can be selected with the model's ``learning_rule`` argument.
  The same holds for ``DiehlAndCook2015v2``.
* In ``DiehlAndCook2015``, ``DiehlAndCook2015v2`` and ``IncreasingInhibitionNetwork`` a
  spike adds its weight to the voltage. The papers use synapses with conductances (Diehl &
  Cook 2015, eqs. (1) and (2); Hazan et al. 2019, eqs. (1) and (2)), which keep the
  voltage between the reversal potentials. In the models inhibition can push it far below
  them. Pass ``conductance=True`` for the synapses of the papers.
* ``DiehlAndCookNodes`` lets one neuron of the layer spike per step (``one_spike=True``),
  chosen at random among those that reach the threshold; in ``LocallyConnectedNetwork`` one
  neuron of each receptive field. The papers state no such rule. The others do not spike,
  but they are reset and raise their threshold as well; in the papers only a neuron that
  spikes does. ``charge_losers=False`` gives that: pass it to the layer, or set it on the
  layer of a model (``network.layers["Y"].charge_losers = False``).
* ``IncreasingInhibitionNetwork`` learns with ``PostPre`` by default; eq. (3) of Hazan et
  al. (2019) has the weight-dependent factors of ``WeightDependentPostPre``, which can be
  passed as ``learning_rule``. Its inhibition follows the square root of the distance, as
  the text and the figure of both papers say (Fig. 3 of 2018, Fig. 2 of 2019); one square
  root is missing in the printed eq. (4) of the 2019 paper. The growth of the inhibition
  during the training is not part of the model; ``examples/mnist/SOM_LM-SNNs.py`` does it.
* The Diehl & Cook models normalize the input weights with every learning rule; the paper
  describes it for one of its four rules.
* ``Rmax`` of the older connection classes reads the source trace of the present step,
  which already holds this step's spikes. ``Network.run`` delivers a spike to the voltage
  one step later, unless ``one_step=True``, so that rule is one step ahead of eq. (8) of
  Vasilaki et al. (2009), where both have the same kernel at the same time.
  ``MCC_learning.Rmax`` reads the trace of the delivered spikes, as eq. (8) asks.
* In both ``Rmax`` rules the kernels are equal only if ``tc_trace`` of the source layer
  equals ``tc_decay`` of the target layer; their defaults are 20 and 10.
  ``MCC_learning.Rmax`` warns when it is built with different ones. See
  ``bindsnet/learning/README.md`` for the size of both effects.
* Until September 2026 the multicompartment ``MCC_learning.PostPre`` multiplied each
  update by the simulation step ``dt`` (the classic ``PostPre`` and Morrison et al.
  (2008) eqs. (13)-(14) do not). The factor was removed; results at ``dt = 1`` are
  unchanged, and at other steps the update is now a per-spike increment like the
  classic rule.

.. note::

   Where this page does not reproduce an equation, consult
   ``bindsnet/learning/MCC_learning.py`` (for the older classes,
   ``bindsnet/learning/learning.py``) for the authoritative form. If an implementation
   deviates from a textbook model, the code is the specification, and the deviation
   is listed above.
