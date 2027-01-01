# Learning rules and their sources

The learning rules are in `bindsnet.learning.MCC_learning`. They work on a
`MulticompartmentConnection`, which the functions `MCC_Connection`, `MCC_Conv2dConnection`
and the others in `bindsnet.network.topology` return. The older connection classes have rules
of the same names in `bindsnet.learning`; both are deprecated and will be removed in 0.5.0. See
"Moving from the older connection classes" in the
[user guide](../../docs/source/guide/guide_moving.rst).

Every weight-changing rule is validated step by step against
the equations of the paper it implements. The equations are written out with their
numbers in [`docs/source/models_spec.rst`](../../docs/source/models_spec.rst)
("Learning rules") and pinned by the tests in the last column, which drive the rule
with the spike trains the network actually produces and compare the weights on every
step against a from-scratch transcription of the paper.

| Rule (`bindsnet.learning.MCC_learning`) | For the older classes (`bindsnet.learning`) | Paper | Test |
|---|---|---|---|
| `PostPre` | `PostPre` | Morrison, Diesmann & Gerstner (2008), *Biol. Cybern.* 98:459, eqs. 11-14: additive pair STDP with traces | `test/network/test_learning_rule_specs.py` |
| `WeightDependentPostPre` | `WeightDependentPostPre` | same, soft-bounded: F+ = nu_post (w_max - w), F- = nu_pre (w - w_min) | same |
| `Hebbian` | `Hebbian` | BindsNET's own definition: both trace terms potentiate | same |
| `DiehlAndCook` | `DiehlAndCook` | Diehl & Cook (2015), *Front. Comput. Neurosci.* 9:99, Sect. 2.3: post-spike-only rule dw = eta (x_pre - x_tar)(w_max - w)^mu | same |
| `MSTDP`, `MSTDPET` | `MSTDP`, `MSTDPET` | Florian (2007), *Neural Comput.* 19:1468, eqs. 3.9-3.12 and 2.7-2.8 | `test/network/test_mstdp_florian.py` |
| `TripletSTDP` | none | Pfister & Gerstner (2006), *J. Neurosci.* 26:9673, eqs. 1-4 | `test/network/test_rule_triplet.py` |
| `InhibitorySTDP` | none | Vogels et al. (2011), *Science* 334:1569, eq. 1; spike by spike as in Agnes, Luppi & Vogels (2020), *J. Neurosci.* 40:9634, eqs. 15-17 | `test/network/test_rule_inhibitory.py` |
| `Rmax` | `Rmax` | Vasilaki et al. (2009), *PLoS Comput. Biol.* 5:e1000586, eqs. 7, 8, 13 | `test/network/test_learning_rule_specs.py` |
| `BTSP` | none | Madar et al. (2025), *Nat. Neurosci.* 28:848, eqs. 11 and 16-18: one plateau strengthens the inputs of the seconds around it | `test/network/test_rule_btsp.py` |

The rules of `MCC_learning` are compared step by step, on every connection shape, with a
loop over all synapses in double precision (`test/network/shape_reference.py`):
`test_shape_dense.py`, `test_shape_conv.py` and `test_shape_local.py`,
`test_rule_weight_dependent.py`, `test_rule_rmax.py`, and `test_learning_rates.py` for one
rate per weight.

## Things that are easy to get wrong

- **Reward timing.** The reward passed to `network.run` at a step multiplies the
  eligibility built from the *previous* step's spikes. That is Florian's discrete
  equation 3.9 and the default (`zero_lag=False`). `zero_lag=True` is the un-lagged
  variant.
- **`PostPre` is not the Diehl & Cook rule.** `PostPre` is standard pair STDP: pre
  spikes depress by the post trace, post spikes potentiate by the pre trace. The
  `DiehlAndCook2015` model uses it by default because that is what the published
  BindsNET replication used. The paper's main rule is `DiehlAndCook` (below). `PostPre`
  comes close to another rule the paper tests (eqs. 5 and 6), without its weight
  dependence and target trace.
- **Which rules use the time of a spike?** On spoken digits (Spiking Heidelberg Digits,
  3,000 recordings, `DiehlAndCook2015` with 100 neurons, 20 seeds) three rules learned more
  from the real spike times than from recordings that kept only the number of spikes per
  channel: `TripletSTDP` with the hippocampal parameters (29% against 21% of the test
  recordings), `PostPre` (25% against 20%) and `DiehlAndCook` (32% against 28%). For
  `TripletSTDP` with the parameters of the visual cortex this was not shown. All of this is
  far below what a linear classifier reaches on the spike counts alone (57%, trained on all
  recordings): these networks show what a rule reads, not how to recognise speech.
- **`Rmax` `tc_c`.** `tc_c = 0` is the strict policy-gradient rule; `tc_c = inf` is
  naive Hebbian (Vasilaki et al. eq. 8).
- **`Rmax` needs `tc_trace` of the source equal to `tc_decay` of the target.** The paper
  uses one kernel for the voltage and for the learning rule. The defaults are 20 for the
  trace and 10 for the voltage of `SRM0Nodes`; in a test network this made the weight
  changes 1.5 to 1.9 times as large. This holds for the old rule and the new one; only
  `MCC_learning.Rmax` warns of it, when the rule is built.
- **The two `Rmax` rules read the source trace at different times.** `Network.run` delivers
  a spike to the next layer one step after it was fired. `MCC_learning.Rmax` reads the
  trace of the spikes that were delivered, so with equal time constants its changes are
  those of the paper's equation. The old `Rmax` reads the trace that already holds this
  step's spikes. Its changes correlated with the paper's by 0.94 to 0.997 at `dt = 1`, and
  by 0.993 to 0.999 at `dt = 0.1`. With `one_step=True` and the source layer added before
  the target, a spike is delivered at once, and the two rules are equal.
- **Traces.** `traces_additive=False` (default) resets the trace to `trace_scale` on
  each spike (Morrison's saturating trace with A = 1); `traces_additive=True` adds
  `trace_scale` per spike (the accumulating trace, which is what Diehl & Cook use).
- **Clamped spikes count.** Spikes forced with `network.run(clamp=...)` enter the
  spike trace and the learning rules like any other spike; `unclamp` removes a
  spike before the trace sees it.
- **Bounds hold after a learning step.** `norm` and `weight_decay` do not look at them:
  the normalization that ends a run may leave weights outside `wmin`/`wmax` until the
  next learning step, and without a learning rule a weight decays below `wmin`.
- **No `dt` factor in pair STDP.** `PostPre`, `WeightDependentPostPre`, `Hebbian`
  and `DiehlAndCook` are per-spike increments; the same spike pair changes the
  weight by the same amount at any simulation step. (`MSTDPET` does carry the
  paper's `dt` factor, eq. 2.7.)

- **The two `MSTDP` rules differ in the last digits.** `MCC_learning.MSTDP` computes
  the formula of `MSTDP` in other steps, so its weights are rounded differently. For
  weights between 0 and 1, the largest error of either rule is about 5e-6 after 10,000
  steps. In a long run a spike can then move, and from there the two runs part. In test
  runs of up to 100,000 steps on random input this did not happen before step 3,036
  with one sample, 212 with 16 and 64 with 64. `MSTDP` parts from a double-precision
  run in the same way, so neither rule is the exact one. In those runs the rounding
  error of `MCC_learning.MSTDP` was at most 1.15 times that of `MSTDP` (medians over 20
  seeds); `test/network/test_perf_equivalence.py` keeps it below 1.2 times. There are
  two exceptions, both on a CPU. With fewer than about 16 target neurons and more than
  one sample it is larger: 1.2 times for 4 samples, 1.8 for 16 and 3.5 for 64 (10 target
  neurons, mean of 5 seeds; 1.6e-6 instead of 4.5e-7 after 1,000 steps). With
  `MKL_CBWR=COMPATIBLE`, a setting for equal results on all x86 processors, it was up to
  5 times larger at batch 64. Do not expect equal
  spikes from the two in a long run; compare averages over seeds.
- **`enforce_polarity` gives each source neuron one sign.** It keeps every source neuron
  excitatory or inhibitory (Dale's principle). The sign is that of the sum of the
  neuron's starting weights; a sum of 0 counts as excitatory. Starting weights of the
  other sign become 0, and no weight crosses 0 while learning. On a convolution the sign
  is per input channel. With random weights of both signs, each neuron therefore loses
  the weights on its smaller side. A bool tensor in place of `True` (`True` for
  excitatory) sets the signs by hand. (Multicompartment features only.)
- **Learning on a sparse weight changes only stored weights.** On a
  `MulticompartmentConnection`, a synapse that is missing at the start stays missing.
  The old `SparseConnection` fills in missing synapses while it learns.
- **Reward-rule traces are cleared by a reset; the old rules do not save them.** Since 0.3.5,
  `reset_state_variables()` clears the state `MSTDP` (`p_plus`, `p_minus`,
  `eligibility`), `MSTDPET` (the same plus `eligibility_trace`) and `Rmax`
  (`eligibility_trace`) carry across time steps, so a trial after a reset equals a
  fresh network (`test/regression/test_invariants.py`). On the old connections these
  tensors are not in `state_dict()`: a network reloaded in the middle of a trial restarts
  them from zero. The rules of a `MulticompartmentConnection` save them, so such a
  network continues exactly (`test/network/test_shape_dense.py`). The CSRM spike windows (`Connection.s_w`, `MulticompartmentConnection.out_w`)
  and `MulticompartmentConnection` feature values (for example `DiehlAndCook2015`'s
  weights) are saved since 0.3.5.

## Using the Diehl & Cook (2015) rule

```python
from bindsnet.learning.MCC_learning import DiehlAndCook
from bindsnet.network.nodes import DiehlAndCookNodes, Input
from bindsnet.network.topology import MCC_Connection

source = Input(n=784, traces=True, traces_additive=True)
target = DiehlAndCookNodes(n=100, traces=True)
conn = MCC_Connection(source, target, nu=(0.0, 1e-2), update_rule=DiehlAndCook,
                      wmin=0.0, wmax=1.0, x_tar=0.4, mu=1.0)
```

`source` must record traces; use `traces_additive=True` on the source layer for the
paper's accumulating trace. Only the second learning rate (post-synaptic) is used.
`wmax` must be finite. The paper does not give numbers for `x_tar` and `mu`; the
defaults (0 and 1) are BindsNET's, so set them for your experiment.

With the `DiehlAndCook2015` model:

```python
from bindsnet.learning.MCC_learning import DiehlAndCook
from bindsnet.models import DiehlAndCook2015

net = DiehlAndCook2015(n_inpt=784, n_neurons=100, inpt_shape=(1, 28, 28),
                       learning_rule=DiehlAndCook,
                       learning_rule_kwargs={"x_tar": 0.4, "mu": 1.0})
```

This also switches the input layer to accumulating traces. Leaving `learning_rule`
unset keeps the published `PostPre` behaviour, so results in `REPRODUCING.md` are
unchanged.

For any multicompartment `Weight` feature, extra keyword arguments (`x_tar`, `mu`,
`tc_plus`, ...) are forwarded to its learning rule.

## Inhibition that matches excitation: `InhibitorySTDP`

The rule makes inhibition stronger where a target neuron fires above `target_rate` and
weaker where it fires below. So inhibition comes to match excitation input by input, and
the rate stays near a chosen value:

```python
import torch

from bindsnet.learning.MCC_learning import InhibitorySTDP
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_Connection

inhibitory = Input(n=400, traces=True, traces_additive=True)
target = LIFNodes(n=10, traces=True, traces_additive=True)
connection = MCC_Connection(inhibitory, target, w=torch.zeros(400, 10), wmin=-10.0,
                            wmax=0.0, nu=1e-3, update_rule=InhibitorySTDP,
                            target_rate=5.0)
```

**The average rate is near `target_rate`, not at it.** The rule holds the rate around the
inhibitory spikes. In a test with one neuron, set up as in the program that Vogels et al.
published with their paper (target 6.25 Hz), the average settled 14% below the target when
inhibition followed the signals of excitation, as in that program, and 52% above it when it
followed other signals. Other input gives another gap. If you need the average itself at
`target_rate`, give `rate_control=0.01`.

**`rate_control`: the average at `target_rate`.** A slow control, off by default. Each target
neuron follows its own average rate and moves its target until the average is right; the
number is the speed, per second. It is an addition of BindsNET, not part of the papers of the
rule, and inspired by two others: in
[Harnack et al. (2015)](https://doi.org/10.1371/journal.pcbi.1004357) a neuron corrects its own
average rate in the same way (integral control), through its threshold; in
[Miehl & Gjorgjieva (2022)](https://doi.org/10.1371/journal.pcbi.1010682) the target of an
inhibitory rule moves with the neuron's rate, without a wanted rate to return to. We found no
published rule that joins the two (search of 31 December 2026).
[Mindlin et al. (2026)](https://doi.org/10.64898/2026.01.12.699008), a preprint, repair the
missed target in another way, with a decay of the weights. The control was tested in
simulated networks of 16 to 128 neurons that inhibit each other, for 2 hours of simulated time,
mostly with a learning rate 8 times that of the paper. In the 77 cases in which the rule alone
had come to rest, the average over 20 minutes was within 1.5% of the target with a control of
0.01; without it 61 of them were more than 3% off, by up to 23%. Before you use it:

- **The rate first falls too low.** While the inhibition is still growing the rate is too high,
  and the control answers by lowering the target. In the main network the rate then dropped to
  about half for some seconds and was right after 6 minutes. With the paper's learning rate and
  little inhibition from outside the network it fell to 60% and needed 26 to 28 minutes; the
  rule alone settled in 12 to 14. It may help to let the rule settle first and then
  set `connection.update_rule.rate_control = 0.01`; that was tried in one small network only.
- After a change of the input the average was back within 5% in at most 4 minutes.
- **At 10 and 15 Hz the rates can begin to swing**, after 25 to 95 minutes: those of single
  neurons up to 3.6 times as much as without the control, and in some networks the mean of all
  neurons by up to 9% for some minutes. Some of these networks did the same without the
  control, but later. Record the rates of single neurons in long runs.
- It needs inhibition from outside the network. Where all of it came from the controlled
  neurons themselves the rate was wrong by 6 to 87%, and with very little from outside the
  inhibition at first matched the excitation less well than without the control.
- **Silence counts.** While the target neurons get no input their average falls, and the
  control raises the target, up to 5 times. When the input comes back the rate is too high for a
  while. Turn learning off in long pauses (`network.learning = False`): the control then rests.
- Speeds from 0.0025 to 0.04 worked in the three networks where they were compared, all at
  6.25 Hz; at 0.08 it was not clear that the neurons do not swing.
- Several such connections onto one layer need the same `target_rate`.
- What it learned (`alpha_factor`, `average_rate`) stays when the network is reset between
  samples, and is saved with the network. The samples of a batch share it, and so do the
  neurons of an output channel of a convolution.

**When to use it:** when inhibition shares the signals of excitation and should match it
input by input, or when the rate should stay steady while the input changes. Inhibition has
to arrive within about 20 ms of excitation. **When not:** to gain accuracy: in the network of
Diehl & Cook on MNIST it was 2.7 points worse than tuned fixed inhibition after 20,000 digits.

- Inhibitory weights are negative in BindsNET, and the papers' `w` is their size. So the
  range has to end at 0 or below. A range that allows positive weights is refused.
- With `enforce_polarity=True` a neuron whose weights start at 0 counts as excitatory and
  would stay at 0, so that is refused. Start below 0, or give the signs:
  `enforce_polarity=torch.zeros(400, 1, dtype=torch.bool)`.
- Both layers need traces that add up (`traces_additive=True`), each with one time
  constant. The default is 20 ms, as in Agnes et al.
- `nu` is one learning rate for the spikes of both sides. For one rate per weight give the
  same tensor twice, `nu=(rates, rates)`, and scale both sides by one factor.
- Two rates, `norm` or `weight_decay` would each make the neurons settle at another rate,
  so the rule refuses them.
- You give the rate in Hz, not the papers' constant alpha. With `alpha = 2 tau rate`, as in
  the papers, neurons would settle at 4.88 Hz in place of 5 for steps of 1 ms, because a
  trace here already holds the spikes of its own step. The rule works out the alpha that
  belongs to the step; `connection.update_rule.alpha` shows it.
- The rate is exact for spikes that are independent. With inputs that share no signal,
  neurons settle a little above it: an inhibitory spike holds back the target spikes that would follow it. In a
  test network with a target of 5 Hz this was 7% with 100 inhibitory neurons, 2% with 400
  and 1% with 1,600. A neuron that fires below the target without any inhibition stays
  there: this rule cannot excite.

## STDP that follows the firing rate: `TripletSTDP`

In slices of visual cortex, 60 pairs of spikes with the target 10 ms before the source
weaken a synapse when there are 10 pairs per second, and strengthen it when there are 50.
This rule follows the rate because it also looks at the spike before on the same side
(Pfister & Gerstner 2006). With the parameters of the paper it comes close to all ten
experiments of its Table 1: the mean squared distance is 0.23 to 0.34, in units of the
standard error. The best rule of pairs with the same time constants has 7.4; it can match
two of the experiments, but not all. Here are two:

```python
import torch

from bindsnet.learning.MCC_learning import TripletSTDP
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_Connection

change = []
for every in (100, 20):  # ms from one pair to the next: 10 and 50 pairs per second
    network = Network()
    traces = dict(traces=True, traces_additive=True)
    source = Input(n=1, tc_trace=16.8, **traces)
    target = LIFNodes(n=1, tc_trace=33.7, thresh=float("inf"), **traces)
    network.add_layer(source, "X")
    network.add_layer(target, "Y")
    connection = MCC_Connection(source, target, w=torch.zeros(1, 1), wmin=-1.0, wmax=1.0,
                                update_rule=TripletSTDP, nu=1.0, a2_plus=0.0,
                                a3_plus=6.5e-3, a2_minus=7.1e-3, a3_minus=0.0, tc_y=114.0)
    network.add_connection(connection, "X", "Y")
    x, y = torch.zeros(2, 60 * every, 1, 1)
    y[0::every] = x[10::every] = 1  # the target is made to spike 10 ms before the source
    network.run({"X": x}, time=len(x), clamp={"Y": y[:, 0].bool()})
    change.append(connection.w.item())
print(change)  # about -0.33 and 0.75; measured: -0.41 +- 0.11 and 0.75 +- 0.19
```

- **When to use it:** when learning has to follow the firing rate, as above. To learn input
  patterns, try `PostPre` first; on handwritten digits `TripletSTDP` was not reliably
  better. If you use `PostPre` without `norm`, weaken more than you strengthen: with equal
  rates all weights can grow to `wmax`. In a small test network of `LIFNodes`, a ratio of 3
  to 4 worked, such as `nu=(3e-4, 1e-4)`. Tune it for your own network.
- **The amplitudes have no defaults**, because the paper found other values for visual
  cortex (Table 3; the "minimal" fit is used above) than for cultures of hippocampus (Table
  4). They are sizes of 0 or more: the rule itself subtracts `a2_minus` and `a3_minus`.
- They are changes of the measured weight in parts of its starting value. For weights on
  another scale use `nu`, which multiplies them. Give it always: without `nu` a `Weight`
  refuses the rule, and `MCC_Connection` gives a warning and learns nothing.
- `tc_trace` of the two layers is the paper's tau+ (source) and tau- (target): 16.8 and
  33.7 ms. `tc_x` and `tc_y` belong to the slower traces, which the rule keeps itself.
- With `traces_additive=True` on both layers all spikes interact, without it on both only
  the nearest. The paper has separate amplitudes for the two.
- Two spikes in the same step form a pair on both sides, as in `PostPre`. The paper does
  not say what they do.
- A spike adds 1 to the slow traces. `trace_scale` of a layer changes only its own trace,
  so leave it at 1.
- While learning is off (`network.learning = False`) the slow traces stand still: they see
  no spikes, and they do not decay. After such a pause call
  `network.reset_state_variables()` before the rule learns again.

## Learning rates: one per weight, and changing them during training

These work for every rule on a `MulticompartmentConnection`. `nu` is one number or a
pair `(pre, post)`, and each of the two may be a tensor with one rate per weight. Use 1
for a dimension that shares its rates: on a dense connection `[source, target]`,
`[source, 1]` or `[1, target]`. Rates are tied to the weights, not to the neurons: on a
convolution they have the form of the kernels.

```python
import torch

from bindsnet.learning.MCC_learning import PostPre
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology_features import Weight

source = Input(n=100, traces=True)
target = LIFNodes(n=10, traces=True)
w = torch.rand(source.n, target.n)
nu = (1e-4, torch.linspace(0, 1e-2, target.n).view(1, -1))  # one post rate per target
weight = Weight("w", w, range=[0, 1], learning_rule=PostPre, nu=nu)
```

`scale_learning_rates` multiplies the rates, from the next learning step on. To lower them
a little after every sample:

```python
for sample in samples:
    network.run({"X": sample}, time=250)
    network.reset_state_variables()
    network.scale_learning_rates(0.99)  # or (0.99, 1.0): only the pre-synaptic rate, for
    # rules with two; InhibitorySTDP has one
```

- This is a tool for training. It is not a claim about what synapses do.
- After `n` calls the rate is `0.99 ** n` times the first: about 0.37 after 100 samples
  and 0.00004 after 1,000. Choose the factor for the number of samples.
- `network.scale_learning_rates` changes every learning rule on a
  `MulticompartmentConnection`. For one connection, use
  `conn.update_rule.scale_learning_rates(0.99)`. Connections of the older classes, such as
  `Connection`, are not changed, and a warning names those that learn.
- `reset_state_variables()` does not bring the first rates back. To set a rate, assign
  it: `conn.update_rule.nu = (1e-4, 1e-2)`.
- `state_dict()` holds the rates once `scale_learning_rates` has changed them, so a network
  that loads it goes on with them. A file without rates brings back those from before the
  first `scale_learning_rates`. Rates that were only assigned are not in the file.

## A layer in place of the reward, or of a learning rate: `signal`

`MSTDP`, `MSTDPET` and `Rmax` on a `MulticompartmentConnection` can read a layer at every
step instead of the `reward` of `network.run`, which is one value for the whole run. Here
a reward arrives at step 300 of a run of 500 steps, 200 steps after the last spike of the
input. The eligibility trace of `MSTDPET` bridges the gap:

```python
import torch

from bindsnet.learning.MCC_learning import MSTDPET
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_Connection

network = Network()
source = network.add_layer(Input(n=100, traces=True), "X")
target = network.add_layer(LIFNodes(n=10, traces=True), "Y")
reward = network.add_layer(Input(n=1), "reward")
connection = MCC_Connection(source, target, w=torch.rand(100, 10), nu=1e-2,
                            update_rule=MSTDPET, tc_e_trace=200.0, signal=reward)
network.add_connection(connection)

spikes, rewards = torch.zeros(500, 1, 100), torch.zeros(500, 1, 1)
spikes[:100] = (torch.rand(100, 1, 100) < 0.1).float()
rewards[300] = 1.0
network.run({"X": spikes, "reward": rewards}, time=500)
```

- The layer has one neuron, or one per target neuron, in their order. Any layer will do,
  also one that is driven inside the network. Add it to the network; it needs no
  connection to the others.
- `signal_var` names the variable that is read: `"s"` (the default) for spikes, or for the
  numbers that an `Input` layer is given; `"x"` for the trace; `"v"` for the voltage. With
  `Input(n=1, traces=True, traces_additive=True, tc_trace=200.0)` and `signal_var="x"` a
  short pulse becomes a signal that fades slowly.
- All layers make a step before any rule does, so a rule reads the signal of the same
  step. It meets the same eligibility as a `reward` would.
- A rule with a signal does not read `reward`. Other rules in the network still do.
- On a convolution `MSTDPET` and `Rmax` take one neuron only: there target neurons share a
  weight and its trace. `MSTDP` takes both forms.
- A layer that was never added to a network is an error. For one that this network does
  not run, because it was deleted, replaced or added to another network, `network.run`
  gives a warning: the rule goes on with what that layer held last.
- `connection.update_rule.signal = layer` changes the layer later, and `None` brings back
  the reward. Set `signal_var` of the rule first if it changes too.

### A cell that sets how strongly synapses are weakened

`PostPre` learns without a reward. There the layer multiplies `nu[0]`, the rate at which a
source spike weakens a synapse. With `nu=(1.0, a_plus)` that rate is what the layer holds.
In Ivanov & Michmizos (2021, [arXiv 2111.01760](https://arxiv.org/abs/2111.01760), eqs. 4
to 7) one cell watches a recurrent network: every spike inside it raises the value of the
cell, every input spike lowers it, and that value is the rate. The cell is a `LIFNodes`
neuron that cannot spike:

```python
import torch

from bindsnet.learning.MCC_learning import PostPre
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_Connection

b, w, tau, a_plus = 0.15, 0.015, 100.0, 0.15
traces = dict(traces=True, traces_additive=True, tc_trace=10.0, trace_scale=0.1)
network = Network()
source = network.add_layer(Input(n=50, **traces), "X")
target = network.add_layer(LIFNodes(n=100, thresh=20.0, rest=0.0, reset=0.0, **traces), "Y")
cell = network.add_layer(
    LIFNodes(n=1, thresh=float("inf"), rest=b, reset=b, refrac=0, tc_decay=tau), "cell")

network.add_connection(MCC_Connection(source, cell, w=torch.full((50, 1), -w / tau)))
network.add_connection(MCC_Connection(target, cell, w=torch.full((100, 1), w / tau)))
learning = dict(update_rule=PostPre, nu=(1.0, a_plus), signal=cell, signal_var="v")
for layer, low in ((source, -3.0), (target, 0.0)):
    start = low + (3.0 - low) * torch.rand(layer.n, 100)
    network.add_connection(
        MCC_Connection(layer, target, w=start, wmin=low, wmax=3.0, **learning))

network.run({"X": (torch.rand(250, 1, 50) < 0.05).float()}, time=250)
print(cell.v)  # the rate at the end, 0.15 at the start
```

- `signal_var="v"` is needed: the cell never spikes, so reading its spikes is an error.
- `tau`, `b` and `w` are the time constant, the resting value and the weight of the cell in
  eq. 7. One spike moves the value by `w / tau`. The paper does not print `tau`, and gives
  `w` as about 0.01 or 0.0075. 100 ms and 0.015, for 1,000 neurons, are the values of the
  authors' code. The best `w` depends on how many neurons there are.
- `trace_scale=0.1` lets a spike raise a trace by 0.1, as the paper's text and the authors'
  code have it. Read literally, eqs. 5 and 6 would give 0.1 divided by the time constant.
- As eq. 4 is printed, and in `PostPre`, a source spike lowers the weight of every synapse,
  also a negative one. The authors' code turns the signs round for inhibitory synapses:
  there a target spike lowers the weight, at the rate that the cell sets. This rule cannot
  do that.
- A spike reaches the cell one step after it was made, as it reaches any other layer.
- With a batch every sample has its own cell. `network.reset_state_variables()` brings the
  value back to `b`.
- A value below 0 turns the weakening into strengthening. The paper sets no limit.
- `nu[0]` may be one number per weight, as without a layer. To give the rule a layer while
  `nu[0]` is 0 is an error, because the layer would do nothing. Setting `nu` to 0 later
  switches the weakening off.
- With `signal = None` later, `nu[0]` is the whole rate again: here 1.0, so set `nu` too.

## What reward is expected: one average per stimulus

A rule that learns from a reward should learn from what is better or worse than expected.
With one average over all trials (`MovingAvgRPE`), `MSTDP` and `MSTDPET` punish a stimulus
that always brings less than the others, whatever the network does. `StimulusRPE` keeps an
average for every stimulus, as in Fremaux et al. (2010). By the same paper `Rmax` learns
with one average too. Here the reward is known only when the trial is over, so it comes in
a run of one more step:

```python
import torch

from bindsnet.learning.MCC_learning import MSTDPET
from bindsnet.learning.reward import StimulusRPE
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_Connection

network = Network(reward_fn=StimulusRPE(n_stimuli=2, tau_r=5.0))
source = network.add_layer(Input(n=50, traces=True), "X")
target = network.add_layer(LIFNodes(n=5, traces=True), "Y")
connection = MCC_Connection(source, target, w=torch.rand(50, 5), nu=1e-2,
                            update_rule=MSTDPET, tc_e_trace=500.0)
network.add_connection(connection)

patterns = (torch.rand(2, 200, 1, 50) < 0.05).float()
silence = torch.zeros(1, 1, 50)
for trial in range(20):
    label = trial % 2
    network.run({"X": patterns[label]}, time=200, reward=None, stimulus=label)
    reward = 1.0 if label == 0 else 0.2  # what your task gives for this trial
    network.run({"X": silence}, time=1, reward=reward, stimulus=label)
    network.reward_fn.update(reward=reward, stimulus=label)
    network.reset_state_variables()
print(network.reward_fn.expected)  # 0.8926, 0.1785
```

- `reward=None` says that the reward is not known yet: the eligibility grows, and nothing is
  learned from it. `reward=0.0` is a reward of 0. The error is then 0 minus the expected
  reward, at every step.
- For a reward after the trial use a rule that remembers the trial, `MSTDPET` or `Rmax`,
  with a `tc_e_trace` that is not short against the trial (the default is 25 ms). `MSTDP`
  keeps nothing for a late reward.
- `update` moves the average of the stimulus by `(reward - average) / tau_r`. Call it once,
  after the trial, and not in a test run, where the averages should stay. In a batch, give
  one reward and one stimulus per sample, and the stimuli also in the run with
  `reward=None`.
- The averages start at 0, so at first every reward looks better than expected.
  `warm_up=20` keeps the error at 0 for the first 20 trials of each stimulus, while its
  average settles. The paper calls a wrong expectation a severe obstacle for
  reward-modulated STDP, but says nothing about the start: the warm-up is our choice, and it
  is off by default.
- The averages are part of `network.state_dict()`, but `tau_r` and `warm_up` are not.
  `reset_state_variables()` leaves the averages. `EnvironmentPipeline` tells no stimulus, so
  it cannot use this class.
- **A reward that fades, like dopamine:** give it to a layer, as in the section above, with
  `Input(n=1, traces=True, traces_additive=True, tc_trace=200.0, trace_scale=0.5)`,
  `signal_var="x"` and `tc_e_trace=1000.0`, and `a_minus=-1.5` in `network.run`: the
  constants of Izhikevich (2007). His weights lie between 0 and 4 mV. A rule with a signal
  does not read the reward of `StimulusRPE`. To use both, put the error into the
  layer: `error = rpe.compute(reward=reward, stimulus=label)`. A negative error lowers the
  level. The two papers do not combine them.

## Plateaus: `BTSP`

In behavioral time scale plasticity one event in a target neuron, a plateau potential,
strengthens the inputs that were active in the seconds before and after it. The total
weight that the connection gives that neuron stays the same, so its other weights shrink.
Here a plateau comes at
2 s. The first input fires 1 s before it, the second 1 s after it, the third never:

```python
import torch

from bindsnet.learning.MCC_learning import BTSP
from bindsnet.network import Network
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MCC_Connection

network = Network()
source = network.add_layer(Input(n=3), "X")
target = network.add_layer(LIFNodes(n=1), "Y")
plateau = network.add_layer(Input(n=1), "plateau")
connection = MCC_Connection(source, target, w=torch.ones(3, 1), nu=0.24,
                            update_rule=BTSP, signal=plateau)
network.add_connection(connection)

spikes, plateaus = torch.zeros(3001, 1, 3), torch.zeros(3001, 1, 1)
spikes[1000, 0, 0] = spikes[3000, 0, 1] = 1.0
plateaus[2000] = 1.0
network.run({"X": spikes, "plateau": plateaus}, time=3001)
print(connection.w[:, 0])  # 1.0502, 1.0053, 0.9445
```

- **One step above 0 is one plateau.** A plateau of 300 ms is one event: give it one step,
  not 300. The rule warns once when a plateau stays on for two steps in a row. The size of
  the step counts too: a 2 adds twice what a 1 adds. A number below 0 is an error.
- The layer of plateaus has one neuron per target neuron, or one for all. It may be an
  `Input` layer or any layer whose spikes start a plateau.
- `nu` is the growth of one pair without a delay, and has no default. In the paper it is
  0.24 of the largest starting weight. `gain_after=1.1` (the paper's b), `tc_pre=1310.0` and
  `tc_plateau=690.0` are the paper's values.
- An input spike and a plateau in the same step are one pair, with the input first.
- The total is that of the weights before the first step. It stays through
  `reset_state_variables()` and is part of the `state_dict()`. To take it anew after you
  changed the weights by hand: `connection.update_rule.total = None`.
- **After a pause in learning, call `reset_state_variables()`.** With `network.learning =
  False` the traces stand still, whatever happens and however long it takes. An input from
  before the pause would count as if no time had passed.
- Synapses that do not exist belong to the weight: `mask=` of `Weight`, or `sparse=True`.
  `network.run(masks=...)` takes them away after the total was read, and the other weights
  then grow to fill it.
- A target neuron whose weights all start at 0 has a total of 0, so it learns nothing. If
  that holds for all of them, the first step is an error.
- Weights have to be 0 or more. `norm`, `weight_decay`, a `wmin` above 0 and convolutions
  are refused: the first two change the total, the scaling would go below `wmin`, and on a
  convolution target neurons share their weights.
- With several samples the growth of all is added up, then the weights are scaled once.
- Equation 15 of the paper, for one pair of spikes, disagrees with the equations used
  here: one exponent has the wrong sign in print, and the factor b is missing.

## A rule of your own on a `MulticompartmentConnection`

Write the rule once and it works on every connection shape that learns. Subclass `MCC_LearningRule`
and define `update`:

```python
import torch

from bindsnet.learning.MCC_learning import MCC_LearningRule
from bindsnet.network.nodes import Input, LIFNodes
from bindsnet.network.topology import MulticompartmentConnection
from bindsnet.network.topology_features import Weight

class SignedPostPre(MCC_LearningRule):
    """dw = nu_post x_pre s_post - nu_pre s_pre x_post, off while the reward is 0."""

    def update(self, reward=1.0, **kwargs):
        c = self.connection
        if reward:
            self.add(c.pre("s"), c.post("x"), self.nu[0], -1.0)
            self.add(c.pre("x"), c.post("s"), self.nu[1], 1.0)
        super().update(**kwargs)  # the decay and the limits

source = Input(n=100, traces=True)
target = LIFNodes(n=10, traces=True)
weight = Weight("w", torch.rand(100, 10), range=[0, 1], learning_rule=SignedPostPre,
                nu=(1e-4, 1e-2))
connection = MulticompartmentConnection(source, target, "cpu", [weight])
```

- `c.pre(name)` and `c.post(name)` give a variable of the source or target layer (`"s"`
  for spikes, `"x"` for the trace) in the form the shape needs.
  `c.delivered_trace()` is the source trace without the spikes that have not reached the
  target yet; for it, set `keep_delivered_trace = True` on the connection.
- `self.add(pre, post, rate, sign)` adds `sign * rate * pre * post` at every weight,
  reduced over the batch. Give it `self.nu[0]` or `self.nu[1]` as `rate`, and your rule
  works with one rate per weight and with `scale_learning_rates`. If your rule writes into
  `self.feature.entries` itself, multiply by `self.learning_rate(i)`, which has their
  form.
- Name what your rule carries from step to step in the class attribute `state`: tensors
  and numbers. They are then set to 0 by a reset, moved with the network and saved in
  `state_dict()`. Give a number its start as a class attribute (`strength = 0.0`).
- `network.run(..., reward=0.5)` reaches `update` as a keyword argument, as does any
  other keyword.
- With `signal=layer`, `self.read_signal()` gives what that layer holds at this step, one
  number per sample or one per sample and target neuron, in a form that multiplies
  `c.post(name)`.
