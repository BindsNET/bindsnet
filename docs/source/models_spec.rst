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
period ``refrac`` during which inputs are ignored. Optional spike **traces** decay with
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

Short-term plasticity
~~~~~~~~~~~~~~~~~~~~~
The ``ShortTermPlasticity`` feature makes synapses that tire with use and recover, and that
strengthen for a short time. It follows Tsodyks, Pawelzik & Markram (1998), *Neural
Computation* 10:821, eqs. (2.1) to (2.3). Each source neuron has resources :math:`x` and a
share :math:`u` of them that a spike uses. At rest :math:`x = 1` and :math:`u = 0`. Between
spikes both return to rest, :math:`x` with ``tc_rec`` and :math:`u` with ``tc_facil``. At a
spike

.. math::

   u \leftarrow u + U (1 - u), \qquad r = u\,x, \qquad x \leftarrow x - r,

and the spike reaches the weights with the size :math:`r`. With ``tc_facil=0`` this is
eq. (2) of Tsodyks & Markram (1997), *PNAS* 94:719: for a spike every :math:`\Delta t`, the
responses follow

.. math::

   E_{n+1} = E_n (1 - U)\, e^{-\Delta t/\tau_\text{rec}}
   + A\,U (1 - e^{-\Delta t/\tau_\text{rec}}).

* **The weight is** :math:`A`, the response to a spike that uses all resources. The first
  spike after a rest arrives as :math:`U` times the weight.
* The papers' third state, resources that were released and are not yet inactive, is left
  out, as in eq. (2) of the 1997 paper. For the values of that paper (:math:`U` 0.67,
  800 ms, inactivation 3 ms) this makes the steady response to regular spikes 0.1 % (1 Hz)
  to 0.4 % (50 Hz) too large.
* Other papers let :math:`u` rest at :math:`U` and release with the value before its jump
  (Maass & Markram 2002, *Neural Networks* 15:155, eqs. (1) to (5)). Every spike then has the
  same size as here.
* The decay between spikes is the exact exponential for every ``dt``, up to the rounding of
  ``float32``.
* The state is that of the source neuron, one per sample: the synapses of one connection
  that start at the same neuron are alike. A connection to another target layer may have
  others. The state starts at rest after
  ``reset_state_variables`` and with another number of samples, and goes on from one run to
  the next. ``feature.u`` and ``feature.resources`` can be recorded with a ``Monitor``.
* Learning rules read the plain spikes and traces of the layers. The papers do not say how
  the two kinds of plasticity meet. ``MCC_learning.Rmax`` warns, because it no longer
  follows the gradient of the reward: eq. (8) of its paper holds the derivative of the
  voltage by the weight, which is now in proportion to what each spike released.

Checked against both equations, and on random spike trains against a loop over single spikes,
for every connection shape with weights, in ``test/network/test_short_term_plasticity.py``.

Conduction delays
~~~~~~~~~~~~~~~~~
The ``Delay`` feature lets the spikes of source neuron :math:`i` arrive at target :math:`j`
:math:`d_{ij}` later, as in Izhikevich (2006), *Neural Computation* 18:245, and learning rules
act on the arrivals (Sect. A.3 there): they read

.. math::

   s_i(t - d_{ij}), \qquad x_i(t - d_{ij})

in place of the spikes and the trace of the source layer. This holds for every rule of
``MCC_learning``, and for one of your own that reads ``connection.pre("s")`` and ``pre("x")``.
With ``PostPre``, a target spike just after an arrival strengthens the synapse, whenever the
source spike was fired.

* ``value`` is in ms: one number, one per source neuron, or one per synapse as in the paper,
  ``[source.n, target.n]``. It is rounded to the nearest step.
* **One delay per synapse costs more**, for each synapse has to look up its own arrival. It
  needs the ``Dense`` shape, and does not go with the adaptation features or with a mean over
  the source layer. If the synapses of a neuron may share a delay, give one per neuron.
* **It is added to the step that Network.run takes** from a spike to its arrival. For a delay of
  5 ms in all, at ``dt=1``, give 4. With ``one_step=True`` and the source layer added before
  the target there is no such step: give 5.
* It acts before the other features of the connection, wherever it stands in the list.
* The connection keeps the last ``max_delay`` of every sample. Spikes that are under way
  arrive in the next run, and are lost by ``reset_state_variables`` and by a new
  ``max_delay``. A saved network holds them, with ``max_delay``.
* When ``value`` changes, each step delivers what was fired the new delay ago. A longer delay
  can deliver a spike twice, and a shorter one can leave a spike out.

Checked with the example of Fig. 2 of the paper, and against networks whose input was moved by
hand, for every rule, in ``test/network/test_delay.py``; with a delay per synapse against a loop
over single synapses, and against a network with a source neuron for each synapse, in
``test/network/test_delay_synapse.py``.

Delays that learn (``DelaySTDP``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The delays per synapse of a ``Delay`` learn with ``learning_rule=DelaySTDP``, after Dominijanni,
Ororbia & Regan (2025), `arXiv:2506.14984 <https://arxiv.org/abs/2506.14984>`_, eq. 12:

.. math::

   \Delta d_{ij} = \eta_0\, s_i(t - d_{ij})\, x_j(t) - \eta_1\, x_i(t - d_{ij})\, s_j(t)

A spike that arrived before the target fired comes earlier next time, and one that arrives after
it comes later. ``nu`` is :math:`(\eta_0, \eta_1)` in ms, by default the paper's
:math:`(1.2 \cdot 10^{-4}, 1.2 \cdot 10^{-2})`; the time constants are those of the traces of
the layers. Delays stay between 0 and ``max_delay``.

* The weights learn by a rule of their own, or not at all. With ``PostPre`` the two are the
  paper's DS-STDP; another rule makes a combination that is not in the paper.
* Both changes of a step use the delays of its start: the ``Delay`` is updated last.
* The delay itself is not rounded, only the arrival, to the nearest step. A delay that grows
  can deliver a spike twice (eqs. 19 and 20), at most twice if it changes by less than half a
  step at a time.
* ``MSTDP`` lets the reward of a step meet the eligibility of the step before (eq. 3.9 of
  Florian 2007), and reads that step with the delays it had, not with those it left behind.
  That also holds for delays per synapse that are set by hand.
* Not with ``Updating``, which would move a change of delays or weights into the middle of a
  step.

Checked against the closed form of Table 1 of the paper and a loop over single synapses, in
``test/network/test_delay_learning.py`` and, for ``MSTDP``,
``test/network/test_delay_learning_mstdp.py``.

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
