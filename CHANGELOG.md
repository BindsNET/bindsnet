# Changelog

All notable changes to BindsNET are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/). For releases prior to the entries below,
see the [GitHub releases / tags](https://github.com/BindsNET/bindsnet/releases).

## [Unreleased]

### Results changes (read this before upgrading)
- `EnvironmentPipeline` with `overlay_input > 1` keeps what appears in the picture: the new
  observation minus the one before, negative values set to 0, as in Patel et al. 2019
  (arXiv 1903.11012, Sect. 3.1.1). Before, it subtracted the other way round and kept what
  had vanished. Affects only code that sets `overlay_input` above 1. The reward of
  `examples/breakout/play_breakout_from_ANN.py` rises from 4.6 to 7.5 bricks a game
  (3 seeds, 10 games each).
- The pause after a spike (`refrac`) has its exact length at small time steps. Subtracting a
  step like 0.1 ms again and again left a tiny rest, and the neuron often ignored its input
  one step too long: 5.1 ms in place of 5 ms at `dt=0.1`. Affects all layers with `refrac`,
  at steps such as 0.2, 0.1 or 0.05 ms. Nothing changes at 0.25, 0.5 and 1 ms if `refrac` is
  a whole number of steps. `SubtractiveResetIFNodes` also paused one step too long when
  `refrac` is not a whole number of steps. A pause less than 2% of a step above a whole
  number is rounded down. Pauses of more than 1,500 steps can still be a step off. Networks
  saved by an older version get the exact pause when they are loaded. The old pause cannot
  be restored with an option.
- A neuron no longer spikes during its pause (`refrac`). It ignored its input but was
  still compared with its threshold, so a voltage at or above threshold (a `rest` or
  `reset` above it, an injected voltage, a threshold that falls) gave a spike at every
  step of the pause. All layers with `refrac` except `SRM0Nodes`. Networks whose voltage
  stays below threshold in the pause are unchanged.
- `Network.run` takes the batch size from all its inputs, not from the first. An input
  for one sample goes to every sample of the batch; before, the order of the inputs
  decided, and could silently set a running batch back to one sample. Two different
  batch sizes raise an error. A run that changes the batch size of an active network
  warns that all layers start again from rest. An input `[time, *shape]` for a layer
  with a shape of two or more dimensions is one sample.
- `run` leaves the dict of inputs it is given as it is; before, it wrote the reshaped
  tensors into it.
- A layer that wants excitation and inhibition apart (`ConductanceNodes`) refuses a
  connection whose features together give both signs, such as a positive `Weight` with a
  negative `Bias`; before, each feature was looked at alone. A `Degradation` with a
  function of its own is not checked.
- `SRM0Nodes` has no pause after a spike by default (`refrac=0`, before 5), and a spike sets
  its voltage to -75 mV (`reset`, before -70), both as in Fig. 1A of Vasilaki et al. (2009);
  their eq. (11) lowers the voltage by 5 mV at a spike instead. It fires more the stronger
  the input (at 1, 2, 4 and 8 mV a step 1.0, 1.2, 1.6 and 2.3 times as often), so networks
  that learn with `Rmax` change. `refrac=5, reset=-70.0` gives the old behaviour. Saved
  networks keep their values.

### Added
- `bindsnet.evaluation.most_spiked` and `top_percent`: the votes "most-spiked" and "top
  percent" of Saunders et al. 2018 (arXiv 1808.08173), as in the text of the paper;
  `n_groups` and `count_neurons` give the votes of its authors' program, which differ.
- `bindsnet.pipeline.run_until_spikes`: shows an example again with higher rates until a
  layer gives enough spikes, as in Diehl & Cook 2015. `examples/mnist/SOM_LM-SNNs.py` uses
  it; a seeded run of this example ends with another score than before, for the random
  numbers come in another order after the first labelling.
- A learning rule can read a layer at every step in place of the reward of a run:
  `signal=<layer>` and `signal_var=` for `MSTDP`, `MSTDPET` and `Rmax` on a
  `MulticompartmentConnection`, with one neuron or one per target neuron. A rule of your
  own reads it with `self.read_signal()`. An example is in `bindsnet/learning/README.md`.
- `SHD`, a loader for the Spiking Heidelberg Digits (Cramer et al. 2020): about 10,000
  recordings of spoken digits, already turned into spikes. It needs `h5py`, which is not
  installed with BindsNET.
- `MCC_learning.InhibitorySTDP`: a rule for inhibitory synapses (Vogels et al. 2011, eq.
  1), on a `MulticompartmentConnection`. The inhibition grows where a target neuron spikes
  above `target_rate`, in Hz, and weakens where it spikes below. The average rate settles
  near `target_rate`, not at it: 14% below in our test with the input of the program
  published with the paper. An example is in `bindsnet/learning/README.md`.
- `InhibitorySTDP(rate_control=...)`: a slow control that brings the average rate of each
  target neuron to `target_rate`; 0.01 per second was tested most. Off by default. It is an
  addition of BindsNET, inspired by Harnack et al. (2015) and Miehl & Gjorgjieva (2022). The
  rate first falls too low and needs minutes to settle, and at 10 Hz and above the rates
  can begin to swing: see `bindsnet/learning/README.md`.
- `MCC_learning.BTSP`: behavioral time scale plasticity (Madar et al. 2025), on a
  `MulticompartmentConnection`. One plateau in a target neuron, given by a layer with
  `signal=<layer>`, strengthens the inputs that were active seconds before or after it,
  and the total weight of the neuron stays the same. An example is in
  `bindsnet/learning/README.md`.
- `StimulusRPE` (in `bindsnet.learning.reward`): the reward minus the reward expected for
  that stimulus, with one running average per stimulus (Fremaux et al. 2010).
  `Network(reward_fn=...)` takes an object, such as `StimulusRPE(n_stimuli=2)`, as well as
  a class. `examples/reward/expected_reward.py` repeats a figure of the paper.
- `PostPre(signal=<layer>)` on a `MulticompartmentConnection` reads from a layer how
  strongly a source spike weakens a synapse. With a cell that never spikes and watches the
  network, this is the rule of Ivanov & Michmizos (2021). An example is in
  `bindsnet/learning/README.md`.
- `MCC_learning.TripletSTDP`: STDP that also depends on the firing rate, because a spike
  counts the last spike of its own side too (Pfister & Gerstner 2006, eqs. 1 to 4), on a
  `MulticompartmentConnection`. An example is in `bindsnet/learning/README.md`.

### Changed
- For developers: `poetry.lock` holds filelock 4.7.0 and soupsieve 4.1.6, which close
  their open security alerts. The notebook tools (`notebook`, `jupyterlab`) are installed
  from Python 3.11.5 on, because the repaired soupsieve needs it. BindsNET itself still
  runs on Python 3.11.0.

### Fixed
- A network that ran, was reset or was loaded in `torch.inference_mode()` can run, learn
  and be reset after it. Before, any reset straight after the mode, and `MSTDP` and
  `MSTDPET` at the next run, stopped with an error. A run in that mode now takes as long
  as one outside it. A network that is built in that mode can still be used only there. A
  layer, monitor or reward function of your own that keeps a tensor made in that mode, and
  writes into it during a run, now stops there: make the tensor before the mode.
- After a run that Ctrl-C or an error stopped, the next run goes on as after one that
  ended: it sees weights, limits and masked places that were written through `.data`,
  delivers the spikes the stopped run had also if the input tensor was filled again, and
  keeps no clamp. Before, with learning on, 0.4.0 went on with old combined weights where
  0.3.5 did not. The weights are not normalized after a stop.
- `refrac`, `reset` and `rest` with one value for each neuron work in every layer, in a
  run and in `reset_state_variables`.
- A `time` or `dt` in single precision no longer loses a step in long runs (up to about
  500,000 steps).
- A new batch size keeps the precision (such as `.half()`) of the layer.
- `McCullochPitts` forgets its last input at a reset.
- `logreg_predict` answers for every fitted classifier of scikit-learn, such as a pipeline
  that scales the spike counts. Before, one without `coef_` of its own answered -1 for every
  example. Labels above 16,777,216 are no longer rounded.

## [0.4.0] - 2027-01-06

### Results changes (read this before upgrading)
- `IncreasingInhibitionNetwork` inhibits by default, as in its paper (Hazan et al. 2018,
  Fig. 3): from 0 for a neuron to itself to -17.5 for the farthest pair, with the square
  root of the distance. Before, the default weights were positive (+1 to +101), so every
  spike excited all other neurons. Affects code that leaves out `start_inhib` or
  `max_inhib`. To get the old numbers, pass `start_inhib=1, max_inhib=100`.
- `LocallyConnectedNetwork` follows its paper (Saunders et al. 2019) in two more points.
  One neuron of each receptive field may spike per step, where one of the whole layer
  could before, so that the fields silenced each other. The output neurons have the
  constants of the paper's Sect. 3.1: reset to -65 mV (before -60), a voltage time constant
  of 20 ms (100) and one of the threshold of 1e6 ms (1e7). With the shorter voltage time
  constant a neuron needs more input to spike, so `norm` may need another value. In the
  test in REPRODUCING.md the accuracy on MNIST rose from 0.777 to 0.877 with the default
  `norm` and `inh`, and from 0.892 to 0.919 with both tuned (the paper: 0.917). To get the
  old numbers, pass `one_spike_per_field=False, reset=-60.0, tc_decay=100.0,
  tc_theta_decay=1e7`.
- `examples/mnist/SOM_LM-SNNs.py` follows its paper (Hazan et al. 2018). The inhibition
  grows as in Sect. II.C: linearly from `--c_min` 0.5 to `--c_max` 17.5 times the square
  root of the distance, at most 17.5. Before, it grew in jumps to about 620. The old
  schedule is gone. The synapses are conductances (`conductance=True`), as in the paper:
  added to the voltage, an inhibition of 17.5 is much weaker. A digit with fewer than five
  spikes is shown again, in training and test, up to 19 times and each time with a highest
  rate that is 32 Hz higher, as in Diehl & Cook (2015). Before, the second input held only
  the spikes that were in the first one too, so it was weaker, and the example could stop
  with an error about rates above 1000 Hz; it did with seeds 0, 1 and 2. A test of the
  model with these settings reached an accuracy of 0.83, and 0.67 with voltage jumps; the
  old schedule with a repaired second showing gave 0.83 (REPRODUCING.md). The training
  takes about four times as long as with voltage jumps.
- `LocallyConnectedNetwork` is built with `MCC_LocalConnection` now, which mends four
  faults of `LocalConnection`. Its numbers change if `input_shape` is not square (the old
  class read the wrong input neurons), if `wmin` is not 0 (the old class gave weights
  outside the receptive fields that value), if weights are negative and `norm` is set
  (`norm` now divides by the sum of the absolute weights), and if it runs with
  `Network.run(masks=...)` (the old class then let weights outside the receptive fields
  grow, whatever the mask). With the default `wmin=0`, a square input and no such mask the
  numbers are the same. The old numbers cannot be restored with an option.
- `poisson`, `PoissonEncoder` and `poisson_loader` now draw a Poisson process: every step
  has the probability `rate * dt / 1000` of a spike, whatever came before. Before, the
  trains were more regular, although the documentation called them Poisson: the standard
  deviation of the gaps between spikes was 7% of their mean at 5 Hz and 32% at 100 Hz,
  where a Poisson process has about 100%. They also started nearly silent, so a 20 Hz
  input over 250 ms gave 4.5 spikes instead of 5, and fell short of high rates (387 Hz
  for 400 Hz with `dt=1`). Affects every network with this encoder, the MNIST examples
  too: `supervised_mnist.py` reaches 0.597 instead of 0.614 (ten seeds, lower on each),
  four other examples show no clear change (`REPRODUCING.md`).
  To get the old numbers, pass `true_poisson=False`. A rate above `1000 / dt` Hz,
  more than one spike per step, now raises an error. The new trains are made about 10
  times faster on a CPU.
- Learning on a sparse multicompartment weight changes only the weights that are stored.
  Before, the first updates filled in the missing ones: a matrix that was 10% full was
  90% full after 50 steps of `PostPre`. Now a missing synapse stays missing, and a stored
  weight that reaches 0 stays stored and can grow again. Affects a `Weight` with
  `sparse=True`, a learning rule and zeros in its starting value; if every weight is
  stored, as in a new `DiehlAndCook2015(sparse=True)`, only rounding changes. It also
  affects a sparse `Probability` that learns, full or not: a stored probability of 0 now
  uses up a random number, so the later draws are others. To get the old numbers, use a
  dense weight (`sparse=False`): it learns what the sparse one learned before, up to
  rounding. The old `SparseConnection` is unchanged and still fills in.
- A network with a sparse multicompartment weight that an older version saved may go on
  differently when it learns again. The old version did not store a weight that was
  exactly 0 at that moment and filled it in at the next update; now it stays missing.
  Affects such files of every sparse network that learned, `DiehlAndCook2015(sparse=True)`
  too, whether saved whole or as a `state_dict`. To let these weights grow again, train on
  with a dense weight (`sparse=False`) made from the saved one with `to_dense()`.
- `enforce_polarity=True` now keeps every source neuron excitatory or inhibitory (Dale's
  principle). The sign is that of the sum of the neuron's starting weights; a sum of 0
  counts as excitatory. Starting weights of the other sign become 0, and no weight
  crosses 0 while learning. Before, a neuron was excitatory if more than half of its
  weights were above 0. At every step its weights of the other sign became -0.0001, for
  an inhibitory neuron too, and its weights of 0 became 0.0001 (excitatory) or -0.0001.
  Affects every network with this option, also without learning if a neuron has weights
  of both signs or of 0. A bool tensor (`True` for excitatory) sets the signs by hand,
  `weights >= 0` one for each weight. To get the old numbers, leave out the option, the
  learning rule (the weights did not learn, see below) and `decay`, and start from the
  weights that the old version used. For `w` of shape `[source, target]`, without `norm`:

  ```python
  excitatory = (w > 0).sum(1, keepdim=True) / w.size(1) > 0.5
  right = torch.where(excitatory, w > 0, w < 0)
  w = torch.where(right, w, torch.where(excitatory & (w == 0), 0.0001, -0.0001))
  ```
- `Network.run(masks={(source, target): mask})` now acts on a
  `MulticompartmentConnection`, as on the old connections: at the end of every step the
  weights where the mask is `True` are set to 0, also while learning is off. Before, the
  mask was ignored without a message. Affects code that passes `masks` for such a
  connection.
  To get the old numbers, leave the mask out.
- The `MeanField` feature is now a mean field: every spike of a sample is replaced by the
  mean of that sample's spikes, and the weights act as always, so a target gets
  `mean(s) * sum of its weights`. Before, it multiplied the usual input by that mean
  (`mean(s) * (s @ w)`), so its output grew with the square of the activity. Affects every
  network with this feature. The old numbers cannot be restored with an option. For one
  weight per target instead of a sum, use `MCC_MeanFieldConnection`.
- A copy (`copy.deepcopy`) of a network with a multicompartment `Weight` that has
  `norm_frequency="time step"` now normalizes its own weights. Before, every step of the
  copy normalized the weights of the network it was copied from, and its own never.
  Affects code that copies such a network and runs the copy. The old numbers cannot be
  restored with an option.
- `load_state_dict` on a network that has already run now clears what its
  multicompartment learning rules carry from step to step (the traces of `MSTDP` and
  `MSTDPET`, the buffers of `average_update`), unless the file holds them (see Added).
  Before, they stayed as the last run had left them, next to weights from the file.
  Affects code that loads weights into such a network in the middle of a run, without
  `reset_state_variables()`. The old numbers cannot be restored with an option.
- A `state_dict` saved in the middle of a trial holds the traces of the multicompartment
  `MSTDP` and `MSTDPET`, and the buffers of `average_update`, so a network that loads it
  goes on exactly. Before, a new network started them at 0. Affects code that saves and
  loads without a reset in between; files of older versions load as before. To get the
  old numbers, call `reset_state_variables()` of the learning rule after loading.
- The multicompartment `MSTDP` rule starts its traces afresh when the batch size changes
  between two runs. Before, this raised an error, except on a GPU for a run with one
  sample after runs with more: there a sparse weight, `average_update` and a `reduction`
  of your own learned wrong weights without a message. Affects networks that train on a
  GPU in batches and then go on learning with single samples. The old numbers cannot be
  restored with an option.
- `Network.run` no longer loses a step to rounding: `int(0.3 / 0.1)` is 2, and a run of 0.3
  ms with `dt=0.1` had 2 steps, now 3. The encoders and streams count alike. Affects old
  and new networks with a time step such as 0.1 or 0.2 and a time that is not a whole
  number of ms; `dt` of 0.25, 0.5 or 1 and whole times are unchanged. Input that your own
  code cuts to `int(time / dt)` steps can now be one step short, which raises an error:
  use `bindsnet.utils.time_steps(time, dt)`. To get the old numbers, pass
  `time=int(time / dt) * dt + dt / 2`.
- An `Input` layer no longer shares the last step of its input with the caller. Before,
  filling the same tensor again for the next run changed the spikes of the last step,
  which are delivered in the first step of that run. Affects old and new networks in
  programs that reuse one tensor for their input. A saved `state_dict` held the whole input
  of the last run, and now holds one step. Input other than 0 and 1 is loaded as it was
  saved; before, a new network read it as 0 or 1. The old numbers cannot be restored with
  an option.
- `bindsnet.network.load(file, learning=False)` also switches learning off in the layers.
  Before, the thresholds of layers such as `DiehlAndCookNodes` went on adapting.
  `learning=True` switches it on there too. Affects old and new networks. To get the old
  numbers, load without `learning` and set `network.learning` yourself.
- `data_based_normalization`, and `ann_to_snn` with `data`, normalize every layer once,
  however its lists are nested, so the output is the old network's divided by one number.
  Before, a network that is one `Sequential` inside another and ends without a ReLU came
  out right, and most others did not. `Linear` layers that are direct children, such
  as `Sequential(Linear, ReLU, Linear)` or a module with its layers as attributes, stayed
  as they were. With a ReLU at the end of an inner list, or a layer after it, a bias was
  divided twice, without a message. Two inner lists stopped with an error. A layer may now
  have no bias. A layer whose `percentile` of the outputs is 0 or less is not scaled.
  Before, it was divided by 0, or, without a ReLU at the end, by a number below 0. That
  takes a `percentile` far below the default of 99.9, or a silent layer. The old numbers
  cannot be restored with an option.
- `ann_to_snn` converts the layers in a `Sequential` at any depth. Before, it left out
  those more than one level down, without a message.
- An `Updating` sub-feature no longer learns while the learning of its network is switched
  off (`Network.train(False)`). Before, its parent feature learned at every step. The old
  numbers cannot be restored with an option.
- A `state_dict` holds the limits of a multicompartment feature that learns, as those of
  the older classes do (`<feature>.low` and `<feature>.high`). A network that was built with
  other limits goes on with those of the file, and says so in a warning. Before, it kept
  its own without a message. Files without limits load as before. To keep other limits,
  set `wmin` and `wmax` of the connection after loading. Version 0.3.5 loads such a file
  only with `strict=False`.
- `MSTDP` and `MSTDPET` on the older connection classes now stop with an error that names
  the remedy when the batch size changes between two learning runs without
  `network.reset_state_variables()`. Before, this raised an error of torch, except on a
  GPU for a run with one sample after runs with more: there the weights took numbers from
  unrelated GPU memory, without a message. Affects `Connection`, `SparseConnection` and
  `LocalConnection` with a `reduction` of your own, and `Conv1dConnection`,
  `Conv2dConnection` and `Conv3dConnection` if the program had learned with single samples
  before. Results of such runs are wrong and should be made again, with a reset before the
  batch size changes.
- `Rmax` stops with the same error. Before, a run with one sample after runs with more did
  not raise with a `reduction` of your own, on a CPU and a GPU: the new sample was added to
  the trace of every old one. After runs with 4 samples it learned 8 to 11 times too much
  with `torch.sum` and about 2 times with `torch.mean` in tests. Affects `Connection`,
  `SparseConnection` and `LocalConnection`. Results of such runs are wrong, too.
- What you change by hand on a multicompartment feature or its learning rule, after the
  connection was built, now reaches the learning. Before, three such changes were ignored
  without a message:
  - `feature.value = new_tensor`: the rule went on changing the old tensor, so the new
    weights never learned.
  - `feature.range = [low, high]`: the rule kept the old limits.
  - `rule.tc_plus`, `tc_minus` or, for `MSTDPET`, `tc_e_trace`, by a new number or in
    place (`rule.tc_plus *= 0.1`), after the first learning step: the rule kept the old
    decay of its traces. (A change before that step was used, and still is.) With
    `tc_e_trace`, only the factor `1 / tc_e_trace` changed.

  Affects code that does this and then learns. To get the old numbers, leave out the
  change; for the first one, leave out the learning rule. For `tc_e_trace` they cannot be
  restored with an option.
- Several multicompartment learning steps do the same sum in another order. The formulas
  are the same. With more than one sample per batch the weights may differ in the last
  digits (about 1e-7 of their value) for: every rule on a sparse weight; `MSTDPET`; `PostPre` and
  `MSTDP` with `average_update`; `MSTDP` with a reward that is a tensor; `Hebbian` with a
  `reduction` of your own; `PostPre` and `Hebbian` on a weight in `float64`. In a long run
  a spike can then move, and from there the run differs. With one sample per batch the
  numbers are the same bit for bit, with these exceptions:
  - A sparse weight with `decay`: on a GPU the last digits may differ. In half precision
    on a CPU the difference is larger: in `float16` up to 0.01 after 40 steps with
    `decay=0.001`, where both versions are equally far from the exact value, and in
    `bfloat16` up to 0.06 after 40 steps with `decay=0.01`, where the new one is nearer
    (largest error 0.03, before 0.05).
  - `Hebbian` with a `reduction` of your own, or on a weight that is not `float32`, when
    the spikes are not 0 or 1 (an `Input` layer passes on any number): about 1e-7.
  - `MSTDPET` after `network.to("cuda")` with a reward in `float16`: up to 2e-4 in tests.
    The learning rate is no longer rounded to `float16` first.
  - After `network.double()` or `.half()` on a network that has already run: the last
    digit, on a GPU.
- On a GPU the multicompartment `MSTDP` and `MSTDPET` now decay their traces with the factor
  that the CPU works out, as the older rules do. A GPU gives another last bit for about a
  third of the time constants from 1 to 200, and is less often the nearest number. The
  default `tc_e_trace = 25` of `MSTDPET` is one of these, the default 20 of `tc_plus` and
  `tc_minus` is not. So the weights differ in the last digits, and in a long run a spike
  can then move. Affects networks that learn with these rules on a GPU. The old numbers
  cannot be restored with an option. The time of a step is the same.
- `value_dtype` now counts for a multicompartment feature that is built without a starting
  value: `Weight("w", value_dtype=torch.float16)` holds `float16`. Before, the option was
  ignored there without a message and the value was `float32`. Affects a `Weight`, `Bias`,
  `Probability` or `Intensity` without a value, if `value_dtype` is set or PyTorch's
  default type was changed. The random starting numbers are the same ones, converted. To
  get the old numbers, leave `value_dtype` out. A type for whole numbers is refused for
  the first three, whose starting values from 0 to 1 would all become 0.
- A write that PyTorch does not count (`feature.value.data[...] = x`, or through
  `feature.value.numpy()`) is no longer seen by the next learning step of a
  `MulticompartmentConnection` whose features neither learn nor decay, if it has two or
  more of them, or one that is sparse, holds whole numbers, or is a `Bias` with one
  number per synapse. A limit in `range` is the same: a rule sees a write into the
  tensor, but not always one through `.data`. Affects code that makes such a write
  between two steps, also during `Network.run` (a layer or a reward function of your
  own). Between two runs it is seen, because each run ends with a normalization. Write to
  the tensor itself (`feature.value[...] = x`), or call `normalize()` after the write.
- `w`, `b`, `wmin`, `wmax`, `norm` and `update_rule` are now properties of a
  `MulticompartmentConnection` (see Added). Affects a subclass of your own that keeps
  something else under one of these names: `self.norm = None` switches off the
  normalization of its `Weight`, and `self.w = x` overwrites the weights. Use another
  name, and you get the old numbers.
- `Conv1dConnection`, `Conv2dConnection`, `Conv3dConnection` and `MeanFieldConnection`
  now clamp a `w` passed to the constructor into `[wmin, wmax]`, as `Connection` does.
  Before, the check was reversed (`==` instead of `!=`): a given `w` was clamped only
  when a bound was infinite, which does nothing, so with finite bounds it was never
  clamped. Affects code that passes these classes weights outside finite bounds; their
  starting weights are now clamped. No built-in model or example does this, and the
  golden-output tests are unchanged.
- `EnvironmentPipeline` with `overlay_input > 1` now converts each observation to
  float before building the overlay. Before, an observation that an `Environment`
  encoder had turned into `uint8` spikes wrapped around (`0 - 1` gave 255), so the
  overlay held 255 where it should hold 1, and `bool` spikes raised an error.
  Affects code that sets both an `Environment` encoder and `overlay_input > 1`. Float
  observations, as in `examples/breakout/play_breakout_from_ANN.py`, are unchanged.
- `append_pipeline`, `insert_pipeline` and `remove_pipeline` of a
  `MulticompartmentConnection` now take effect at once. Before, a connection whose
  features do not change from step to step kept its stored combined weight, so the edit
  was ignored until the next learning step, normalization, reset or move to another
  device. Affects code that calls the connection's `compute` itself and edits the
  pipeline between two calls. Code that only uses `Network.run` is not affected: each
  run ends with a normalization. To get the old numbers, leave out the edit.
- `Weight(enforce_polarity=True)` now learns. Before, the option replaced the weight
  tensor at every step while the learning rule went on changing the old one, so the
  weights never changed, with any learning rule. (`Hebbian` had a second fault with the
  same effect.) Affects every network that sets the option together with a learning
  rule, and a feature linked to such a weight when the weight has a `norm`. To get the
  old numbers, leave out the learning rule, and `decay` if it is set; if a source neuron
  has weights of both signs or of 0, also change the starting weights (above). A network
  that was pickled whole (`Network.save`) by 0.3.5 learns after loading too, from the
  weights it really used.
- `Network.reset_state_variables()` no longer erases the last time step that was run from
  the tensor given to `Network.run`, and `clamp` and `unclamp` on an `Input` layer no
  longer write into it. `Input` layers use the caller's tensor without a copy, and these
  actions changed it in place. Affects code that uses an input tensor again after a
  reset or after a clamped run, or gives one tensor to two layers and clamps one of
  them, with old and multicompartment connections alike. To get the old numbers after a
  reset, set the last time step that was run to zero before you use the input again.
- `Network.run` no longer lets a layer change the tensor given to it when the input goes
  straight to that layer, with no connection in between. Before, `LIFNodes` and
  `BoostedLIFNodes` set it to zero wherever a neuron was refractory, `IzhikevichNodes`
  added the current from its own neurons to it, and `McCullochPitts` with `injects_v`
  added the injected voltage. Affects code that uses such a tensor more than once: in a
  later run, for two layers of one network, or as one frame repeated over time with
  `expand`. The last two change the first run as well. The copy makes a run with such
  input about 11 to 19% slower; networks that use `Input` layers are not slower. The old
  numbers of a later run come back if you keep the tensor as the old version left it.
- `norm` on a multicompartment feature now divides by the sum of the absolute values, as
  the old connection classes do. Before, it divided by the plain sum, so weights of
  mixed sign were scaled by a wrong and sometimes very large factor, and weights that
  were all negative changed sign. Affects features with `norm` and negative values.
  Values that are all zero or positive are unchanged. The old numbers cannot be
  restored with an option. With `norm_frequency="time step"` a step is about 4% slower
  on a GPU and 10 to 15% on a CPU.
- `decay` on a multicompartment feature without a learning rule is now applied: the
  values shrink by that fraction at every learning step, as `weight_decay` does on the
  old connections. Before, it was ignored. Affects features that set `decay` and no
  `learning_rule`; a feature linked to a parent still ignores its own `decay`. Nothing
  changes while learning is off. A network pickled whole by an older version does not decay after
  loading. To get the old numbers, leave out `decay`.
- A sparse multicompartment feature given a `[source, target]` value stores it once,
  whatever the batch size, instead of once per sample. The copies were equal up to
  rounding, so results change only by rounding (about 1e-7). A learning step is much
  faster for batches (`PostPre`, 784 by 400, batch 64: 22 times on a GPU, 52 times on a
  CPU), but it still builds the update of each sample, so its memory still grows with
  the batch size. What changes shape: the feature's `value`, its entry in `state_dict`
  and a monitor on it are now `[1, source, target]`, not `[batch, source, target]`. A
  `state_dict` saved before still loads: copies that are equal up to rounding become
  one, different ones are kept. For different values per sample, pass a
  `[batch, source, target]` value, as before. A sparse `Probability` still draws
  separately for each sample, `batch_size` times. A feature class of your own that draws
  at random from a sparse value must now do the same.
- The multicompartment `MSTDP` rule with more than one sample per batch adds its update
  to the weights in one step instead of two, so the weights are rounded once. The
  formula is the same. Before, its rounding error was up to 1.5 times that of the old
  `MSTDP` rule (batch 64); now it is about the same, except on a CPU with fewer than
  about 16 target neurons or with `MKL_CBWR=COMPATIBLE`, where it can still be larger. Affects networks that use this
  rule on a dense weight, without `average_update`, with a batch above 1 and a reward
  that is a number: weights change in the last digits. In a long run a spike can then
  move, and from there the run differs from one made with an older version. A learning
  step is up to 4.4% slower. The old numbers cannot be restored with an option.
- The multicompartment `MSTDP` and `MSTDPET` stop with an error when `reward` holds
  numbers for another number of samples than the batch. Before, several rewards for one
  sample were added up without a message by `MSTDPET`, and by both rules put through a
  `reduction` of your own. Affects code that gives a run with one sample a reward
  `[n, 1, 1]` or `[n, *weights]` with n above 1. To get the old numbers, reduce the
  rewards to one before the run, for example `reward.sum(0, keepdim=True)`.
- `bernoulli_loader`, `poisson_loader` and `rank_order_loader` pass every option on to
  the encoder. Before, all three ignored `device` and returned spikes on the CPU, and
  `poisson_loader` ignored `approx`, both without a message. Affects code that gives a
  loader one of these: the spikes now lie on that device, where the random numbers are
  others, or come from the approximate computation. To get the old numbers, leave the
  option out.
- `evaluation.ngram` reads the same n-grams that `update_ngram_scores` stores. Before, it
  left out the last n-gram of every sample, so a sample with only one got label 0 (first
  seen in #715). It also read neurons that fired in the same step as a sequence, in the
  order of their numbers, and missed most of the pairs across steps: with 100 neurons that
  fire at random at 10 Hz it found 41% of the stored 2-grams. Affects predictions with
  `ngram`; the stored scores are the same as before. Nothing else in BindsNET calls it.
  The old numbers cannot be restored with an option.

### Added
- `DiehlAndCookNodes(one_spike_groups=...)`: one spike per step for each of several groups
  of neurons, such as the filters at each place of a convolution, where `one_spike` allowed
  one for the whole layer.
- `DiehlAndCookNodes(charge_losers=False)`: a neuron that reaches its threshold and loses
  the `one_spike` draw is not reset and does not raise its threshold, as in Diehl & Cook
  (2015). The default is as before. In the test described in REPRODUCING.md this lowered
  the accuracy of `eth_mnist` from 0.77 to 0.74.
- `ConductanceNodes`: neurons whose synapses are conductances, eqs. (1) and (2) of Diehl &
  Cook (2015). The voltage stays between the reversal potentials, where the other layers
  add the weight of a spike to it. The weights of one connection to such a layer must have
  one sign; both signs raise an error. `DiehlAndCook2015`, `DiehlAndCook2015v2` and
  `IncreasingInhibitionNetwork` use it with `conductance=True`, and
  `examples/mnist/eth_mnist.py` with `--conductance`. The default is as before. With
  conductances the example shows a digit with fewer than five spikes again with a stronger
  input, as the paper does; without that, half of the test digits gave no spike.
- `learning_rule` and `learning_rule_kwargs` of `DiehlAndCook2015v2` and
  `IncreasingInhibitionNetwork`, as `DiehlAndCook2015` has them: `DiehlAndCook` is the main
  rule of the first one's paper, `WeightDependentPostPre` that of the second.
- `test/network/test_mcc_equivalence.py`: compares `Connection`, `SparseConnection` and
  `MeanFieldConnection` with their `MulticompartmentConnection` versions, step by step
  with learning, at batch sizes 1 and 16, on the CPU and the GPU, and with averaged
  updates and rewards per sample.
- `MCC_Connection`, `MCC_SparseConnection` and `MCC_MeanFieldConnection` (in
  `bindsnet.network.topology`): functions that take the arguments of `Connection`,
  `SparseConnection` and `MeanFieldConnection` and return a `MulticompartmentConnection`.
  The results equal those of the old classes bit for bit with one sample, and up to
  rounding with more. The exceptions: `MSTDP` differs in the last digits, and on a GPU
  `MSTDPET` too; `MCC_SparseConnection` is equal up to rounding if the input holds numbers
  other than 0 and 1; sparse learning keeps its pattern (above); and `Dales_rule`, which
  set every weight to 0, now works.
  `MCC_MeanFieldConnection` adds `b`, which `MeanFieldConnection` accepts and ignores, and
  draws its default weights between `wmin` and `wmax`, where the old class can start
  outside them. Refused with an error, because the form is unclear or wrong: signs in one
  list (give `[source, 1]`), `norm` with one number per source neuron or per weight,
  `norm` as a tensor on a mean field, `b` with one row per sample, `wmin` above `wmax`,
  and weights that are not a number (NaN).
- `MCC_Conv1dConnection`, `MCC_Conv2dConnection` and `MCC_Conv3dConnection` (in
  `bindsnet.network.topology`): functions that take the arguments of `Conv1dConnection`,
  `Conv2dConnection` and `Conv3dConnection` and return a `MulticompartmentConnection` with
  the shape `Conv` (in `bindsnet.network.shapes`). On the CPU with one sample the results
  equal those of the old classes bit for bit; with more samples or on a GPU, up to
  rounding. A network saved with an old class as a `state_dict` loads. New for
  convolutions: the rule `DiehlAndCook`, a reward per sample, `reduction` with the reward
  rules, and every feature that is not sparse, except the two adaptation features.
  Results differ from the old classes where those are wrong:
  - `PostPre` and `Hebbian` learn the right weights with more than one input channel in 1D
    and 3D, with a kernel or a padding that differs between the dimensions in 3D, and with
    a dilation above 1 in 2D.
  - `MSTDP` and `MSTDPET` use `reduction`, which the old classes ignore here. The default
    is still the sum over the batch.
  - A dilation above 1 works in 1D and 3D, where the old classes refuse it. In 2D the size
    of the target layer has to count the dilation; the old class refuses the right size
    and accepts a wrong one.
  - `Dales_rule` keeps the sign of each input channel. In the old classes it sets every
    weight to 0.
  - `norm` divides by the sum of the absolute weights of a kernel, as `Connection` does.
    The old classes divide by the plain sum: with negative weights the factor can be very
    large or change every sign.

  Without `b` there is no bias: `conn.b` is `None`, where the old classes hold zeros. A
  file with a bias other than 0 needs a network with `b`. With `MSTDPET`, a change
  between one reward and a reward per sample needs a reset.
  Input without a batch dimension, `[time, channels, *size]`, works for one channel, with
  every rule. With more channels it is refused: `Network.run` takes the channels for the
  batch, and the old classes then give each of these samples the whole input.
- `MCC_LocalConnection1D`, `MCC_LocalConnection2D` and `MCC_LocalConnection3D` (in
  `bindsnet.network.topology`): functions that take the arguments of `LocalConnection1D`,
  `LocalConnection2D` and `LocalConnection3D` and return a `MulticompartmentConnection`
  with the shape `Local` (in `bindsnet.network.shapes`). `MCC_LocalConnection` does the
  same for `LocalConnection`: a dense connection whose weights outside the receptive
  fields are held at 0 by a mask. On the CPU with one sample the results equal those of
  the old classes bit for bit, except `MSTDP` with `MCC_LocalConnection`, which is equal
  up to rounding, as for `MCC_Connection`; with more samples or on a GPU all are equal up
  to rounding. A network saved with an old class as a `state_dict` loads. New for local
  connections: the rule `DiehlAndCook` in 1D to 3D, a reward per sample of shape
  `[batch, 1, 1]` in 1D to 3D, `zero_lag`, target layers of `CSRMNodes`, and every feature
  that is not sparse, except the two adaptation features. Results differ from the old
  classes where those are wrong:
  - `PostPre`, `Hebbian`, `MSTDP` and `MSTDPET` learn the right weights with more than one
    input channel in 1D to 3D.
  - `MSTDPET` learns the right weights with a kernel that differs between the dimensions
    in 2D and 3D, and uses `reduction`, which the old classes ignore in 1D to 3D.
  - `b` adds to the input of each target neuron in 1D to 3D. The old classes ignore it.
  - `MCC_LocalConnection` reads the right inputs when height and width differ. The old
    class reads wrong ones or raises an error. A file of such a network loads and goes on
    with the inputs it was trained on, with a warning.
  - With a `wmin` other than 0, `MCC_LocalConnection` still has no weights outside the
    receptive fields, and a weight given as 0 stays 0. In the old class every weight
    becomes at least `wmin`.
  - A `w` with weights outside the receptive fields: `MCC_LocalConnection` sets these to 0
    and gives a warning. The old class uses them.
  - `Network.run(masks=...)` adds to the mask of `MCC_LocalConnection`. In the old class it
    replaces it, so that weights outside the receptive fields grow.
  - `Dales_rule` keeps the sign of each source neuron. In the old classes in 1D to 3D it
    sets every weight to 0.
  - `norm` divides by the sum of the absolute weights, as `Connection` does. The old
    classes divide by the plain sum: with negative weights the factor can be very large or
    change every sign.

  `MCC_LocalConnection` takes the height and width of the source layer when
  `input_shape` is not given; the old class always takes a square. The number of source
  neurons that a kernel reads multiplies `norm` there, as before. The limits on bias and
  input without a batch dimension are those of the convolutions.
- `Weight` takes a `mask=`, a bool tensor in the form of the weights: where it is `True`
  the weight is held at 0, also while learning and after a write into `conn.w`, from the
  next step on (after a write through `.data`, from the next run on). It is saved in the
  `state_dict`. Not for a sparse weight, which already leaves out what is not stored.
- `MCC_MaxPool1dConnection`, `MCC_MaxPool2dConnection` and `MCC_MaxPool3dConnection` (in
  `bindsnet.network.topology`): functions that take the arguments of `MaxPool1dConnection`,
  `MaxPool2dConnection` and `MaxPoo3dConnection` and return a `MulticompartmentConnection`
  with the shape `MaxPool` (in `bindsnet.network.shapes`). The results equal those of the
  old classes bit for bit, on the CPU and on a GPU. A network saved with an old class as a
  `state_dict` loads, also with another number of samples than before. The running counts
  of spikes are in `conn.topology.firing_rates`, no longer on the connection. To record
  them, use `Monitor(conn.topology, ["firing_rates"])`: a `NetworkMonitor` that is asked
  for `firing_rates` leaves the connection out without a message. New: a CSRM target
  layer, `traces`, and input without a batch dimension, `[time, 1, *size]`, for a layer
  with one channel. Refused with an error, where the old classes go on without a message:
  - The arguments `w`, `b`, `norm`, `wmin`, `wmax` and `update_rule`: max pooling has no
    weights, and the old classes do nothing with them.
  - A target layer of another size than the pooling gives. If the pooling gives one
    value per channel, the old classes copy it to every neuron of a larger target.
  - A window that holds only padding, possible with a padding and a dilation above 1. The
    old 2D and 3D classes give such a target the spikes of an unrelated neuron, or stop
    with an error about an index.
  - Input of another size than the source layer, where the result still fits the target.
    Among it is input with one channel for a layer with several, which the old classes
    give to all channels of the target.
  - A source layer without channels, and a tuple with one number for several dimensions.

  The counts are always in `float32`. After `network.half()` the old classes count in
  `float16` until the next reset, where a count cannot grow past 2048, and after
  `network.double()` in `float64`. A `decay` given as a tensor moves with the network; in
  the old classes it stays behind and the run stops on a GPU.
- `conn.w` of a sparse weight is a tensor to read: a write into it would be lost, so it
  raises an error. `conn.w = x` and `conn.w *= 2` work. To build another connection from
  it, give `conn.w.clone()`. `conn.wmin` and `conn.wmax` are a number or a tensor, as the
  limit was given; for the older classes they are always tensors.
- `bindsnet.network.shapes`: a `MulticompartmentConnection` takes a `topology=` that says
  how its weights lie between the layers. `Dense` is the default; `Mean` is the mean
  field. A shape of your own needs `bind`, which sets the form of its weights, and four
  methods. It then works with every rule and feature, except values stored sparse and the
  two adaptation features, which need the `Dense` shape.
- A dense feature value may hold one set of weights per sample, `[batch, source, target]`,
  as a sparse one already could.
- Learning rules of your own on a `MulticompartmentConnection`: a subclass of
  `MCC_LearningRule` with an `update` method. See `bindsnet/learning/README.md`.
- `MulticompartmentConnection` has the properties `w`, `b`, `wmin`, `wmax` and `norm`,
  which read and set those of its weight and bias features, and `update_rule`, which can
  only be read. A `Monitor` can record `w`, and `NetworkMonitor(network, state_vars=["w"])`
  now includes these connections.
- `Network.state_dict()` holds the state of the multicompartment learning rules
  (`MSTDP`, `MSTDPET`, and `PostPre` with `average_update`), so a network saved in the
  middle of a trial continues exactly. The keys are `feature.<name>.rule.<tensor>`. Files
  without them load, and the rule starts from zero. Weights trained with one rule load
  into a network with another rule or none, which then starts from zero too. With
  `MSTDPET` the file holds two more tensors of the size of the weights for each sample.
  Such files do not go back to 0.3.5: these keys, and `feature.<name>.positive` for
  `enforce_polarity`, need `strict=False` there, a sparse weight from a batch above 1 has
  another shape, and a network saved whole does not open. Each of these is an error.
- `MCC_learning.WeightDependentPostPre`: the rule `WeightDependentPostPre` for a
  `MulticompartmentConnection` of every shape with weights, except the mean field, also
  with a mask or a sparse weight. On the CPU with one sample the results equal those of
  the old rule bit for bit; with more samples or on a GPU, up to rounding. They differ on
  the shapes where the old classes learn wrong weights (convolutions and local
  connections, above), and sparse learning keeps its pattern. Both limits must be finite
  for every weight, and both layers must record traces, or building the rule is an error.
  The old rule accepts limits that are finite for some of the weights only; the others
  then become NaN. For a dense connection on a CPU with 128 KiB of weights or more, the
  rule keeps the memory of its last step, up to three matrices of the size of the
  weights. Without it, most runs spent the larger part of each step on getting new memory
  from the system.
- `MCC_learning.Rmax`: the rule `Rmax` for a `MulticompartmentConnection` of every shape
  with weights, except the mean field, also with a mask or a sparse weight. The old rule
  works on dense connections, `SparseConnection` and `LocalConnection` only. Differences
  by design:
  - The rule reads the source trace of the spikes that have reached the target neuron, as
    eq. 8 of Vasilaki et al. (2009) asks. The old rule reads the trace that already holds
    this step's spikes, which `Network.run` delivers one step later. So the results differ,
    also for a network that moves from `Connection` to `MCC_Connection` with
    `update_rule=Rmax`. With `one_step=True`, and the source layer added before the target,
    the two are equal: bit for bit on the CPU with one sample, else up to rounding.
  - Building the rule warns if `tc_trace` of the source layer is not equal to `tc_decay` of
    the target layer. The paper has one time constant for both; the defaults are 20 and 10,
    so layers with default values give the warning. The old rule says nothing.
  - With `tc_c = inf` and a spike probability of exactly 0 (strong inhibition) the weights
    of the old rule become NaN. The new rule takes the limit of the paper's equation.
  - The trace starts afresh when the number of samples changes, where the old rule raises
    an error. It is saved in the `state_dict`, and sparse learning keeps its pattern.

  Every learning rule of the old connection classes now has a multicompartment version.
- `MulticompartmentConnection.delivered_trace()`: the source trace as it was when the
  connection last delivered spikes, for a learning rule that needs the spikes a target
  neuron has received. Such a rule sets `keep_delivered_trace = True` on the connection.
- `add_to_trace_` on the shapes of `bindsnet.network.shapes`: adds one step to a trace per
  sample, in place. A shape of your own inherits it.
- `nu` of a multicompartment learning rule may be a pair of which each is a number or a
  tensor with one rate per weight, for every rule, on every connection shape, and for a
  masked or sparse weight. A dimension that shares its rates may be 1, for example
  `[1, target]`. `PostPre` with one rate per weight works on dense, sparse and
  `MCC_LocalConnection` connections, where the old classes raise an error. A `nu` with
  another number of elements than two is now an error; the third was ignored before.
- `scale_learning_rates(factor)` on a multicompartment learning rule multiplies its
  learning rates, by one number or by a pair `(pre, post)`.
  `Network.scale_learning_rates(factor)` does so for all rules on
  `MulticompartmentConnection`s; older connections keep their rates, with a warning.
  A reset does not undo it, and a `state_dict` holds the rates once they were scaled. See
  `bindsnet/learning/README.md` (#291).
- A `Bias` may hold one value per target neuron.
- `value_only` on a feature class of your own: set it to `True` if `compute` depends on
  nothing but `value`. The connection then keeps the combined features through learning
  steps that do not change it, which is faster. Without it nothing changes.
- `test/network/test_shape_dense.py` and `test_shape_reference.py`: compare the shapes and
  rules with a plain double-precision loop, and test saving, loading and the interface for
  features and rules of your own. `test/network/pickled_0_3_5.pt.xz` holds networks that
  0.3.5 saved whole; they must go on exactly as they did there.
- `test/network/test_conv_equivalence.py` and `test_shape_conv.py`: compare the
  multicompartment convolutions with the old classes, and with a plain double-precision
  loop. `test_local_equivalence.py` and `test_shape_local.py` do so for local connections.
- `test/network/test_random_cases.py`: random shapes, sizes, options and spikes, drawn with
  Hypothesis, give what the plain double-precision loop gives, for every shape and rule.
  `BINDSNET_EXAMPLES=5000` searches that many new cases per test.
- `test/network/test_robustness.py`: wrong and unusual use of a multicompartment
  connection gives a right result or an error that names the mistake.
- `test/network/test_shape_pool.py`: compares the multicompartment max pooling with the
  old classes, and with a plain double-precision loop.
- `examples/benchmark/mcc_vs_old_bench.py`: time and memory of the old connection
  classes against their multicompartment versions, and of one version of the code
  against another.
- Layers know their names, so a network can be built without repeating them (#407, #408).
  `Network.add_layer`, `add_connection` and `add_monitor` return what they add, and
  `layer.name` holds the name. `add_connection(connection)` looks the two names up;
  `source` and `target` also take the layers themselves. A layer added without a name is
  called `<class name>_<k>`, for example `LIFNodes_1`, and a monitor `monitor_<k>`. The
  long style works as before and builds the same network. Networks saved whole by older
  versions get the names of their layers when they are loaded. A layer class of your own
  that uses an attribute `name` for something else finds the layer's name there. One
  where `name` is a property that cannot be set keeps its own.
- `Network.add_layer` warns when the network already has another layer of that name. The
  new layer replaces it, as before, but connections built on the first one keep it: they
  go on sending its last spikes at every step, also without input.
- Streams make the input of a run one time step at a time, while the network runs, so a
  long run with a large input no longer needs memory for all of its steps (#301).
  `PoissonStream`, `BernoulliStream`, `RankOrderStream`, `SingleStream` and
  `RepeatStream` (in `bindsnet.encoding`) go into the `inputs` of `Network.run` where a
  tensor goes: `network.run({"X": PoissonStream(rates)}, time=10_000)`. The spikes are
  `torch.bool` and have the distribution of the encoder of the same name; without random
  numbers, and on a CPU for the Poisson process and Bernoulli, they are the same bit for
  bit. Data has the shape `[batch, *shape]`, and each sample is encoded by itself. A
  subclass of `Stream` can read input from elsewhere, such as a file of events. A stream
  whose shape, batch size or `dt` does not fit the network raises an error. Runs with
  tensors are unchanged.
- `spike_dtype` argument for the spike encoders: `torch.bool` or `torch.uint8` (see
  Deprecated).
- `true_poisson` argument for `poisson`, `PoissonEncoder` and `poisson_loader`: `False`
  gives the trains of the versions before 0.4.0 (see Results changes).
- Contributor rules for AI-assisted work (`CONTRIBUTING.md`, "AI-assisted
  contributions"): AI tools are welcome, a human must have read and run every change,
  and autonomous agents may not submit. The pull request template has an "AI
  assistance" section, and the `AI statement` workflow checks that it is filled in.
- `Workflow lint` workflow: zizmor 1.30.1 and actionlint 1.7.12 audit changes to
  `.github/workflows/`.
- `Dependency review` workflow: fails a pull request that adds or updates a package
  with a known vulnerability of moderate severity or worse.
- New guide page, "Moving from the older connection classes"
  (`docs/source/guide/guide_moving.rst`). The guide, the quickstart, the model
  specification and `bindsnet/learning/README.md` show the `MCC_` connections and the
  rules of `bindsnet.learning.MCC_learning` first.

### Deprecated
- The older connection classes and their learning rules will be removed in 0.5.0. Until
  then they work as before. Each gives a `FutureWarning` the first time it is used, which
  names what replaces it and the main difference. So does loading a network saved whole
  with such a connection in it, because that file will not open in 0.5.0. "Moving from the older
  connection classes" in the guide shows how to change code and saved networks.

  | Deprecated, in `bindsnet.network.topology` | Use, from the same module |
  |---|---|
  | `Connection` | `MCC_Connection` |
  | `SparseConnection` | `MCC_SparseConnection` |
  | `MeanFieldConnection` | `MCC_MeanFieldConnection` |
  | `Conv1dConnection`, `Conv2dConnection`, `Conv3dConnection` | `MCC_Conv1dConnection`, `MCC_Conv2dConnection`, `MCC_Conv3dConnection` |
  | `MaxPool1dConnection`, `MaxPool2dConnection`, `MaxPoo3dConnection` | `MCC_MaxPool1dConnection`, `MCC_MaxPool2dConnection`, `MCC_MaxPool3dConnection` |
  | `LocalConnection` | `MCC_LocalConnection` |
  | `LocalConnection1D`, `LocalConnection2D`, `LocalConnection3D` | `MCC_LocalConnection1D`, `MCC_LocalConnection2D`, `MCC_LocalConnection3D` |

  The rules `PostPre`, `WeightDependentPostPre`, `Hebbian`, `DiehlAndCook`, `MSTDP`,
  `MSTDPET`, `Rmax` and `NoOp` of `bindsnet.learning` are replaced by the rules of the
  same names in `bindsnet.learning.MCC_learning`.

  The base classes `AbstractConnection` and `bindsnet.learning.LearningRule` go too.
  Affects connections and rules of your own: make them subclasses of a shape in
  `bindsnet.network.shapes`, and of `bindsnet.learning.MCC_learning.MCC_LearningRule`.
- The spike encoders (`single`, `bernoulli`, `poisson`, `rank_order`, their `Encoder`
  classes and loaders) will return `torch.bool` instead of `torch.uint8` from 0.5.0.
  Until then they return `torch.uint8` and raise a `FutureWarning` unless you pass
  the new `spike_dtype` argument. Spike values are the same with either type, but
  arithmetic differs: with `torch.bool`, `1 - spikes` raises an error and
  `spikes + spikes` is a logical OR instead of a count. Pass `spike_dtype=torch.bool`
  to switch now, or `spike_dtype=torch.uint8` to keep the old type.
- `Network.add_connection` with a `source` or `target` name that is not the name of the
  layer the connection was built with, or with a second connection for the same two
  layers. Both now raise a `FutureWarning` and will be errors from 0.5.0. Before, a wrong
  `target` sent the spikes to another layer, or nowhere, and a second connection replaced
  the first, without a message. What happens is still the same. Affects code that adds a
  connection before its layers too: add the layers first.

### Changed
- `TwoLayerNetwork`, `DiehlAndCook2015v2`, `IncreasingInhibitionNetwork` and
  `LocallyConnectedNetwork` are built with the `MCC_` functions and `MCC_learning.PostPre`.
  Their constructor arguments are the same, and so are their numbers, except for
  `LocallyConnectedNetwork` and the defaults of `IncreasingInhibitionNetwork`, both under
  Results changes; new ones are under Added. Code of your own that
  looks into the connections has to follow: they are `MulticompartmentConnection`s, so
  `isinstance(c, Connection)` is false, and `c.kernel_size`, `c.conv_size` and so on are at
  `c.topology`. In a `state_dict` the weights are now called `X_to_Y.feature.w`, not
  `X_to_Y.w`. A `state_dict` saved by an older version loads; a file saved by this version
  does not load into an older one. `network.parameters()` no longer lists the weights,
  which never had a gradient: read them from the connections or from `state_dict()`.
  These uses of a connection `c` now stop with an error:
  - `c.update_rule = NoOp(connection=c)`, to stop the learning: use
    `c.update_rule.nu[:] = 0`.
  - `c.wmin` and `c.wmax` as tensors (`c.wmax.fill_(0.2)`, `c.wmin.item()`): they are plain
    numbers if you gave numbers. `c.wmax = 0.2` sets the limit.
  - `c.reduction` and `c.weight_decay`: read `c.update_rule.reduction` and
    `c.update_rule.decay`. `c.Dales_rule` and `c.decay` are gone.
  - `nu` with three numbers, whose third was ignored, and `wmin` above `wmax`, which made
    every weight 0.
- The examples build their networks with the `MCC_` functions and the rules of
  `MCC_learning`. With the same seed and one sample per batch they give the same spikes and
  weights as before on a CPU, except that `MSTDP` (`breakout_stdp.py`) can differ in the
  last digits. On a GPU the numbers are equal up to rounding. `bindsnet_scaling.py` and `benchmark.py` now time `MCC_Connection`.
- `ann_to_snn` builds its connections with `MCC_Connection`, `MCC_Conv2dConnection` and
  `MCC_MaxPool2dConnection`. The spikes are the same. The connections are
  `MulticompartmentConnection`s, with the differences named above. To load a `state_dict`
  of a converted network that an older version saved, first give its entries the present
  names of the connections (`0_to_1.w` is now under `Input_to_1`, see Fixed); the new
  connections read the rest of the old names.
- A `MulticompartmentConnection` refuses what can only give a wrong number, with an error
  that names the argument. Before, each of these ran, and gave wrong weights, NaN or no
  learning without a message:
  - a list of features in the place of `device`, which left the connection without them;
  - one learning feature in two connections, or twice in one pipeline;
  - `norm` that is NaN, infinite or below 0; `decay` (`weight_decay`) outside 0 to 1;
    learning rates that are not finite; a negative time constant, or a `tc_e_trace` of 0;
    `x_tar` or `mu` of `DiehlAndCook` that is NaN; a negative `average_update`;
  - `norm_frequency` other than `"sample"` and `"time step"`; text for `enforce_polarity`;
  - limits assigned later that are NaN, of another size, or exchanged; for
    `WeightDependentPostPre` and `DiehlAndCook` also limits that are no longer finite;
  - a mask of another size on a sparse weight, and fewer values than weights on a
    convolution or local connection (a single number still works);
  - `Rmax` with a `tc_e_trace` of half a time step or less, whose trace grew to infinity;
  - an `Updating` sub-feature for `MSTDP`, `MSTDPET` or `Rmax`, which gets no reward and
    failed at the first step;
  - `nu` with three or more numbers, of which only two were used.
- The multicompartment `MSTDP` and `MSTDPET` take the reward as a number, a tensor or a
  NumPy array of numbers, and refuse anything else with an error that says so.
  `Network.run` refuses a NumPy array as `time`: pass `int(time)`.
- A `MulticompartmentConnection` gives a warning for an option that neither it nor its
  learning rule reads, such as a misspelled `tc_pluss`, and for a linked feature with a
  value or a rule of its own. `Network.run` gives one for inputs, clamps, masks and
  `a_plus`/`a_minus` under a name that the network does not have, and for a connection that
  was built between other layers than those it was added to, whose output stays 0. A
  `decay` too small to change numbers of the weights' type gives one (1e-4 with
  `torch.float16`), and `MCC_SparseConnection` with `wmin` above 0, which stores every
  synapse. Before, all of these were silent. Results do not change.
- Setting `nu`, `reduction` or `decay` of a feature, or `nu`, `reduction` or `weight_decay`
  of a `MulticompartmentConnection`, gives a warning once the connection is built. They
  are read at that moment, so setting them later never had an effect, and nothing said so.
  To change the learning rate, set `connection.update_rule.nu`. Results do not change.
- A layer gives a warning for an option it does not use, such as `tresh=-50` or a `name`.
  Before, every layer class took any keyword and dropped it without a message. Results do
  not change.
- `WeightDependentPostPre` and `DiehlAndCook` of the multicompartment system raise a
  `ValueError` for limits that are not finite, no longer an `AssertionError`.
- Faster steps with the same results to the last bit. On a GPU the neuron models no longer
  make the program wait when they reset the neurons that spiked, and the input of a layer
  takes one operation less: together 7 to 11% off the time of a step for the networks of
  `examples/benchmark/mcc_vs_old_bench.py`, with the older connection classes too. Learning on multicompartment 3D convolutions, on 1D ones with
  several channels, and local connections in 3D, read their inputs faster on a CPU with
  one thread (up to twice as fast a step in 3D) and for small layers. A sparse weight
  looks up its stored places once, and not up to four times a step.
- `MCC_learning.DiehlAndCook` is faster on a CPU for a dense connection with 128 KiB of
  weights or more. It keeps the memory of its last step, two matrices of the size of the
  weights. With one sample, a step without output spikes leaves the weights alone, and if
  torch has one thread, the rule touches only the weights of the neurons that spiked, up
  to a tenth of them. Results do not change.
- The examples pass `spike_dtype=torch.bool` to the spike encoders (the
  `EnvironmentPipeline` examples through `functools.partial`), so they show the
  0.5.0 default and print no warning. The two benchmark scripts pass
  `spike_dtype=torch.uint8` so their timings stay comparable with earlier runs.
- `Nodes.s` starts as an empty `torch.bool` buffer instead of `torch.uint8`; it already
  became `torch.bool` at the first `reset_state_variables()` or batch-size change.
- CI actions are pinned to exact commits instead of version tags, and checkouts no
  longer keep the GitHub token on disk.
- `SECURITY.md` now describes the repository controls as they are.
- `CODEOWNERS` also covers files that run automatically or define tested behaviour:
  `.vscode/`, `.devcontainer/`, `.pre-commit-config.yaml`, `Dockerfile`,
  `.dockerignore`, `.readthedocs.yaml`, `docs/source/conf.py`, every `conftest.py`,
  `bindsnet/learning/`, `SECURITY.md` and `CONTRIBUTING.md`.

### Removed
- The `parent_feature` argument of the `Degradation` feature. It raised an error for every
  parent: `Degradation` is not among the features that can be linked. Leave out
  `parent_feature=None`, and give `sparse` and `batch_size` by name.
- For code that subclasses the multicompartment features and rules. Each of these raises
  an error, except the one marked:
  - `_connection_update` in a rule of your own, or put on a rule class: name the method
    `update`.
  - Attributes of your own called `dt` in a rule; `bounds`, `entries` or `stored` in a
    feature; `pre` or `post` in a connection: these names are taken now. Exception: set
    in the body of your class, such a name raises no error and is used (`dt = 0.1` in a
    rule changes its learning). Rename it.
  - Reading `enforce_polarity` of a rule: ask its feature.
  - Assigning to `min` or `max` of a rule: set the `range` of its feature.
  - Assigning to `defer` of a `Weight`: set `norm_frequency`, or give a feature class of
    your own a `defer`.
  - Assigning to `update_rule` of a `MulticompartmentConnection`, which had no effect: give
    the `learning_rule` to the feature.
  - `assert_valid_shape`: the shape of a value is checked when the connection is built.
  - `enforce_polarity` as an argument of the connection: give it to the `Weight`. (Before,
    this raised an error too if the connection had a `Weight`.)
  - Assigning to `eligibility` of an `MSTDP` rule: it is computed from the traces when
    read. The `eligibility` of `MSTDPET` can be read as before, but it is one tensor that
    every step writes again: `clone()` it to keep it.

### Fixed
- `ann_to_snn` converts `Permute` and `nn.ConstantPad2d` layers. Before, it stopped with an
  error, because `PermuteConnection` and `ConstantPad2dConnection` could not be built.
  Both now have no `nu` and `weight_decay` arguments. `Permute` must keep the batch
  dimension first. Padding with a value other than 0 is refused.
- `ann_to_snn` converts a `Conv2d` without a bias, and convolutions and max pooling with a
  dilation above 1. Before, the layers behind them got a wrong size or bias, and nearly every
  such network stopped with an error when it was built or run. If it ran, for example with
  a dilated layer whose true output is one pixel, the spikes change.
- `ann_to_snn` gives its connections the names of the layers they connect. Before, the
  first one was called `("0", "1")`, although the input layer is called `"Input"`, and
  after a module that is skipped, such as `nn.ReLU`, the source had a name that no layer
  has, so `summary` counted no synapses. Spikes do not change. Affects code that looks these connections up by name
  (`("0", "1")` is now `("Input", "1")`), or loads a `state_dict` of a converted network
  that an older version saved (`0_to_1.w` is now `Input_to_1.w`).
- A feature that `append_pipeline`, `insert_pipeline` or the constructor of a
  `MulticompartmentConnection` refuses leaves nothing behind. Before, it stayed in the
  pipeline and was used, or was accepted without a check when it was tried again.
- A learning rule starts afresh when a sparse matrix with other stored weights is written
  into `feature.value`. Before, `MSTDPET`, `Rmax` and averaging went on with the numbers of
  the old places, if both matrices store equally many weights.
- A learning step that fails leaves the weights of `Hebbian` with their signs, and the
  traces of `MSTDP` where they were.
- A network loaded with `torch.load(..., map_location="cuda")` can be moved back to the
  CPU. Before, the time step of its layers stayed on the GPU and the next run failed.
- `AdaptationBaseSynapsHistory` and `AdaptationBaseOtherSynaps` move to a GPU with their
  network. Before, their small network stayed behind and the next step failed.
- A feature added to a connection without features gets the device of the connection, also
  after a move.
- Two features of one name can both be taken out of a pipeline.
- `Weight` takes a sparse tensor, one number as `nu`, and limits as lists or numpy arrays.
- `Network.run` names what is wrong with an input that is not a tensor or is shorter than
  the run, and with a `time` that is not a number. Rules that learn from a reward say so
  when it is missing. Before, these gave errors that named no argument.
- Normalizing weights that have nearly vanished counts their sum as 0, so they stay near 0.
  Before, if `norm` divided by the sum was more than the type of the weights holds, they
  became infinite or NaN and stayed so: after 10,000 silent steps with `weight_decay=0.01`, or in `float16`
  below a sum of about 2e-5. The old connections still do this.
- `MSTDP` on a dense connection keeps the weights when the reward times the learning rate
  is very large. Before, from about 1e8, two parts of the change that cancel took all
  digits of the weights with them. Up to a product of 1 nothing changes; above it, the last
  digit can.
- `data_based_normalization` does not scale a layer that was silent on all of the data.
  Before, it divided the weights by 0, and they became infinite or NaN.
- `Weight` accepts a masked weight that lies outside of `range`: the mask holds it at 0.
- Loading a `state_dict` no longer writes into the input of the last run. An `Input` layer
  keeps the last step of the caller's tensor, and the file was read into that place: the
  same data gave another result in the next run. Affects the old connections too.
- Loading a `state_dict` that holds the signs of `enforce_polarity` into a connection built
  without that option gives a warning. Before, the signs were dropped without a message.
- A whole network read with `torch.load(..., map_location=...)` takes new features, and
  keeps its two learning rates on the CPU, where reading them does not hold up a GPU.
- `CSRMNodes` on a GPU takes another batch size, and a file that was read to the CPU, and a
  `NetworkMonitor` without `time` works on a GPU; `MCC_Connection` and the like take
  weights on the CPU together with `device="cuda"` and limits. Before, these raised errors
  about devices.
- `import bindsnet` no longer switches off the warnings of the whole program. The ALOV300
  data set, which `bindsnet.datasets` loads, did so in every release since 2019, so no
  warning of BindsNET, or of any other package, was shown after the import. Expect
  messages that were hidden before, for example that the spike encoders will return
  `torch.bool`. Results do not change. To hide them, use Python's `warnings` filters.
- `single` and `rank_order`, with their encoders, work with `device="cuda"`. Before, they
  stopped with "Expected all tensors to be on the same device". The spikes equal those
  on the CPU.
- `bernoulli` and `rank_order` take whole numbers (`torch.uint8`, `torch.int64`), and
  `rank_order` also `torch.bool`. Before, they stopped with an error.
- `rank_order` and `poisson(true_poisson=False)`, with their encoders, take data in double
  precision (`torch.float64`), as arrays of NumPy usually are. Before, they stopped with an
  error.
- `bernoulli` and `rank_order`, with their encoders and loaders, no longer change the
  tensor they are given. Before, both divided it in place by its maximum (`bernoulli` only
  if that was above 1) when it was already on the device of the encoder, so a loader
  scaled every sample of the data set it read. The spikes are the same. Affects code that
  uses the tensor again after encoding it: it now finds the values it put there.
- A `MulticompartmentConnection` with one weight set per sample now stops with an error
  when the run has another number of samples. Before, with a source layer of one neuron on
  a GPU and torch 2.13 or later, the extra samples got whatever lay behind the weights in
  memory, without a message. 0.3.5 has this for a `Weight` with `sparse=True`. The missing
  size check is in `torch.bmm`; torch 2.16.0 still lacks it.
- The `AI statement` check now counts only a box a reviewer can see: a box ticked inside
  an HTML comment, a fenced code block, or outside the "AI assistance" section no longer
  passes, and the section's heading must be present. Before, a box ticked inside a
  hidden comment passed while the description showed no box ticked. Reported by
  aeonframework. Tested by `test/test_ai_statement.py`.
- The CUDA `test_transfer` tests in `test/network/test_nodes.py` and
  `test/network/test_connections.py` are reported as skipped on machines without a
  GPU; before, they returned early and were reported as passed.
- A connection built from weights already on a GPU (`w=` on CUDA or XPU) no longer
  fails in its constructor with "Expected all tensors to be on the same device".
  `wmin` and `wmax` are now created on the device of the given `w`; before, they were
  always on the CPU. Single-value and per-weight bounds both work. Results do not
  change.
- `LocalConnection1D`, `LocalConnection2D` and `LocalConnection3D` accept a given `w`
  and per-weight `wmin`/`wmax`, as the other connections do; their docstrings now say so.
  Before, a given `w` raised `AttributeError` (the shape check used `out_channels`,
  which these classes do not have, instead of `n_filters`), and per-weight bounds
  raised "Boolean value of Tensor with more than one value is ambiguous" (the bound
  check had no `.any()`). Both used to crash, so no working code changes results.
- The multicompartment `Hebbian` and `MSTDP` rules no longer raise an error on a sparse
  `Weight`, and neither does `PostPre` with `average_update`. They now learn the same
  weights as `SparseConnection` with the old rules.
- The multicompartment `MSTDP` rule accepts a reward of shape `[batch, 1, 1]` (one per
  sample) or `[1, 1, 1]`, as its docstring says and as the old rule does. Before, it
  raised an error.
- Two `MulticompartmentConnection`s built without a `pipeline` no longer share one list:
  a feature appended to the first one also appeared in the second.
- The stored combined weight of a `MulticompartmentConnection` is made again whenever a
  feature's value was replaced or changed in place. Before, with two or more constant
  features, it stayed out of date after an edit by hand while learning was off, and after
  `feature.update()` on a connection with `manual_update=True`. (A write through
  `tensor.data` is not seen by PyTorch, and so not here: write to the tensor itself.) The
  `defer` of a feature class of your own now runs after every step; before, only after a
  step that made the combined weight.
- A `MulticompartmentConnection` that was built inside `torch.inference_mode()` sees a
  write into its weights, such as `conn.w *= 2`, at the next step. Before, with two or
  more features or a sparse weight, and without learning, it went on with the old ones:
  PyTorch does not count the changes of a tensor made in that mode. Such a connection
  now combines its features anew at every step. One that is built before and only run in
  that mode still does so once.
- A multicompartment feature that changes its value without a learning rule has one
  place, as one that learns has: a feature with `decay`, the two adaptation features,
  and an `Updating` sub-feature whose parent learns or decays. In a second connection,
  or twice in one pipeline, it raises an error. Before, the value changed once for each
  place, without a message: `decay=0.1` in two connections left 0.81 of a value after a
  step, not 0.90. Make a new feature for each place.
- `Weight(mask=...)`, and with it `MCC_LocalConnection`, takes a gradient:
  `conn.w.requires_grad_()` works for one step and through a run, and the weights that
  the mask holds at 0 get none. Before, the first step raised PyTorch's error about a
  leaf variable and an in-place operation.
- The multicompartment `MSTDP` rule no longer raises an error for a dense weight in
  `float16` or `float64` with a reward that is a tensor.
- `NetworkMonitor` records the weights of a `SparseConnection`, as dense tensors. Before,
  it raised an error at the first step.
- Every multicompartment learning rule goes on after `network.double()` or `.half()` on a
  network that has already run. Before, most raised an error about two number types.
- `copy.deepcopy` works on a network with a sparse multicompartment weight. Before, it
  raised an error, because PyTorch cannot copy a sparse `Parameter`.
- A sparse multicompartment weight between large layers is never written out as a full
  matrix. Before, `Weight(..., sparse=True)` and `MCC_SparseConnection` did that when
  they were built, and in every run with a second feature, such as a bias: 100,000 by
  100,000 neurons with 1,000,000 synapses asked for 40 GB. That network now runs in 1.2
  GB, with Python and PyTorch, for every learning rule. "Large" means more than 2**28
  pairs of neurons (`LARGEST_DENSE` in `bindsnet.network.shapes.dense`). With fewer, a
  connection is also built without the full matrix, but keeps it while the network runs,
  because that is several times faster, and results do not change. Between large layers
  the last digits may differ, and what needs the full matrix now gives an error, where
  before it worked if the memory was large enough: a number or random values for every
  pair as the value of another feature, a dense value per synapse added to a sparse one,
  one learning rate per weight, limits that keep missing synapses from 0, and a gradient
  of the weight (which was silently missing if the weight was the only feature).
- `Network.save` works with a `Weight` built without a value or with
  `norm_frequency="time step"`.
- A feature accepts a plain number as its value, as its docstring says. The value is made
  in `value_dtype`.
- The multicompartment `DiehlAndCook` rule accepts one upper limit per weight, as the old
  rule does. Before, it raised an error.
- `MSTDP` and `MSTDPET` on a connection that is not part of a network say that the time
  step is missing, and accept `connection.dt = 1.0`. Before, an `AttributeError`.
- A multicompartment feature given a value of the wrong size raises a `ValueError` that
  names the feature and the size it needs. Before, an `AssertionError` without a message.
- A feature linked to another one with a direct call to `link` can be updated and reset.
  Before, `link` gave it a rule class made for the old connections, and the next learning
  step raised an error. Features linked with `parent_feature=` already worked.
- `bindsnet.analysis.visualization.summary` works on a network with a connection that has
  no weights, such as max pooling. Before, it raised an error.

## [0.3.5] - 2026-10-29

### Results changes (read this before upgrading)
These fixes change numbers that code produced before. Everything else in this
release either was a crash before or gives bit-identical results (checked by the
golden-output tests in `test/regression/`).
- `reset_state_variables()` now clears the state that `MSTDP`, `MSTDPET` and `Rmax`
  carry across time steps (`p_plus`, `p_minus`, `eligibility`, `eligibility_trace`).
  Before, the next trial continued the previous trial's traces. Affects any run that
  learns with these rules and resets between trials, for example
  `examples/breakout/breakout_stdp.py` and `examples/dotTracing/dot_tracing.py`.
- `CSRMNodes.reset_state_variables()` clears the neuron's refractory spike window
  (`last_spikes`), and the connection's input window is cleared too (#815). Affects
  CSRM runs with more than one trial.
- `DiehlAndCook2015(sparse=True)` now learns. Its input weights never changed before,
  because bounding the sparse weights made a new tensor that the connection did not
  read. With one sample it now learns the same weights as the dense model (bit for bit
  without weight normalisation; with it, sums differ in order by at most 6e-8).
- `MeanFieldConnection` applies `weight_decay`. It was passed by position into the
  `reduction` slot and ignored.
- `MeanFieldConnection` and the `MeanField` feature use each sample's own mean
  firing rate. Before, the mean was taken over the whole batch, so samples mixed
  (batch size 1 is unchanged).
- Sparse `MulticompartmentConnection` weights hold one copy per sample; every
  learning rule (`PostPre`, `DiehlAndCook`, `MSTDP`, `MSTDPET`) now gives every copy
  the batch's shared update, so sparse weights learn as dense ones do (batch size > 1
  crashed before, so no earlier results exist).
- `Rmax.eligibility_trace` and `MCC_learning.MSTDPET`'s state tensors now have a
  leading batch dimension (`[batch, source, target]`); code that reads them directly
  sees the new shape.
- An `Updating` sub-feature now drives its parent's learning: the connection's own
  update skips that parent, so it learns once per step (it crashed before).
- Checkpoints: `state_dict()` of a network with a `MulticompartmentConnection` now
  holds `feature.<name>` entries (and CSRM windows), so a checkpoint saved by an
  earlier version fails `load_state_dict(..., strict=True)` with missing keys. Load
  it with `strict=False`; the feature values then keep their constructed values,
  as before. Feature names in one pipeline must be unique to save.
- The published results in `REPRODUCING.md` use code paths whose golden outputs are
  bit-identical before and after (dense `DiehlAndCook2015`, `Connection` with
  `PostPre`, convolutional and Izhikevich layers); the full experiments were not rerun.

### Fixed
- Crashes, all with a reproducer kept in `test/network/test_all_classes.py`
  (`FIXED_BUGS`): `IzhikevichNodes` and `CSRMNodes` with a multi-dimensional shape;
  `LocalConnection` with batch size > 1; `MaxPool1d/2d/3dConnection` without a
  `decay` (now plain spike counts) or with one channel at batch size > 1;
  `NetworkMonitor.reset_state_variables()` with `time` set (looked connections up
  among layers); `MulticompartmentConnection` with a tuple target shape;
  `DiehlAndCook2015(sparse=True)` with batch size > 1; `Rmax` and
  `MCC_learning.MSTDPET` with batch size > 1 (both now keep one state per sample and
  reduce the update over the batch, as `MSTDP` does); `WeightDependentPostPre`,
  `DiehlAndCook` and `PostPre` with `wmin`/`wmax` on a `SparseConnection` (now the
  same weights as a dense `Connection`); the `MeanField` feature (no name);
  `Normalization` and `Updating` sub-features in a pipeline;
  `AdaptationBaseSynapsHistory` and `AdaptationBaseOtherSynaps` with batch size > 1
  (a synapse counts as active when it spiked in any sample).
- `MulticompartmentConnection` into `CSRMNodes` always raised; it now keeps a window
  of its own outputs and matches a `Connection` with the same static weights bit for
  bit.
- `state_dict()` now saves `MulticompartmentConnection` feature values (so a
  `DiehlAndCook2015` network can be saved and restored) and the CSRM spike windows.
- `LearningRule.reset_state_variables()` added; connections forward their reset to
  their learning rule.
- Reset the spike-history window of dense connections into `CSRMNodes` when
  resetting network state, so spikes from a previous trial do not drive the next one.
  Recreate the window when the input batch size changes, matching the neuron state.
- `--seed` now makes GPU runs repeatable in `eth_mnist.py`, `batch_eth_mnist.py`,
  `supervised_mnist.py`, `conv_mnist.py`, `conv1d_MNIST.py`, `conv3d_MNIST.py`,
  `SOM_LM-SNNs.py` and `breakout/random_network_baseline.py`: they call
  `torch.manual_seed(seed)` unconditionally, which seeds the CPU generator (weight
  initialisation, Poisson encoding, data shuffling) and every GPU. Before, the GPU path
  called only `torch.cuda.manual_seed_all`; two runs of
  `batch_eth_mnist.py --seed 0 --n_train 640 --n_test 320` gave 0.37 and 0.47.
  `dot_tracing.py` now uses its `--seed` for torch and the dot simulator (default
  seed 1, since the simulator reads 0 as "seed from the clock").
- `supervised_mnist.py` plots input-to-excitatory weights through
  `feature_index["weight"]` (`MulticompartmentConnection` has no `.w`), so it runs to
  the end.
- `reservoir.py` scores its readout on the MNIST test set (it reused the training
  loader before) and reports the number of images it actually scored.
- `conv_mnist.py` now tests the network: it labels output neurons from training spikes
  (`assign_labels`) and reports all-activity and proportion-weighting test accuracy,
  like `eth_mnist.py`.
- `--plot` works as a switch in `eth_mnist.py`, `supervised_mnist.py`, `conv_mnist.py`,
  `reservoir.py`, `conv1d_MNIST.py`, `conv3d_MNIST.py` and `SOM_LM-SNNs.py`: plotting is
  off unless `--plot` is given (it was `store_true` with a default of `True`).
  `conv_mnist.py` no longer pauses 1 s per sample.
- Training and test loops in the MNIST examples run exactly `--n_train` / `--n_test`
  samples (`>=` instead of `>`, which ran one more).
- The Breakout examples run with the locked `ale-py` 0.12.1: `GymEnvironment` maps
  `BreakoutDeterministic-v4` to its ale-py 0.8.1 definition, `Breakout-v4` with
  `frameskip=4` (newer ale-py no longer register that id).
- `play_breakout_from_ANN.py` loads `trained_shallow_ANN.pt` under PyTorch 2.6+: the
  file is now a `state_dict` with identical tensors, loaded with `weights_only=True`
  (it was a pickled `Net` object).
- `publish.yml` reads the version from `[project]`, where it has lived since 0.3.4, so
  a published GitHub release passes its tag check (it read `[tool.poetry]`; the last
  PyPI upload was started by hand, which skips the check).
- Dockerfile on `python:3.13-slim`, inside `requires-python = ">=3.11,<3.14"` (#810 had
  moved it to 3.14); Dependabot no longer proposes minor or major Python bumps for the
  image.
- Mean-field connection normalization preserves the registered weight parameter and
  signs, keeps zero weights finite, and counts a shared scalar once per target neuron
  when normalizing the total absolute weight. Scalar and per-target forms agree.
- API reference on Read the Docs was empty: the build never installed `bindsnet`, so
  every `automodule` failed to import (`No module named 'matplotlib'`), and
  `docs/pyproject.toml` downgraded Sphinx to 7.2.6. `.readthedocs.yaml` now installs a
  CPU build of torch and the package (Python 3.13, Ubuntu 24.04);
  `docs/pyproject.toml` removed.
- The docs build has no warnings (was 48 on Read the Docs, 53 with the package
  installed): docstring markup fixed in `topology.py`, `topology_features.py`,
  `monitors.py`, `learning.py`, `nodes.py`, `encoders.py`, `plotting.py`,
  `conversion.py`, `davis.py`, `preprocess.py`, `cue_reward.py`, `dot_simulator.py`;
  broken links in `index.rst` and the guide; `conf.py` takes the version from the
  installed package. Docstring text only; no code changed.
- API reference now includes `learning.MCC_learning`, `network.topology_features`,
  `environment.cue_reward`, `environment.dot_simulator` and
  `analysis.dotTrace_plotter`, which were missing.
- Normalizing a kernel whose weights sum to zero (for example an all-zero kernel)
  in `LocalConnection` and the 1D/2D/3D convolutional and locally connected
  connections leaves it unchanged instead of introducing NaNs or infinities.

### Added
- `test/repro/test_packaging_consistency.py`: checks that the Dockerfile's Python is in
  `requires-python`, that CI tests every supported Python, that `CITATION.cff` and
  `pyproject.toml` carry the same version, that `publish.yml` reads that version, and
  that every example with `--seed` seeds torch unconditionally.
- `.github/workflows/docker.yml`: builds the image and runs `test/repro` inside it when
  the Dockerfile, `pyproject.toml` or `poetry.lock` change.
- `examples/benchmark/bindsnet_scaling.py`: the README scaling benchmark for BindsNET
  alone (no other simulator needed).
- `examples/benchmark/benchmark.py` rewritten: every simulator (BindsNET CPU/GPU,
  BRIAN2, brian2genn, PyNEST, ANNarchy CPU/GPU) gets the network the README describes,
  each in its own process, and a simulator that is not installed is skipped. It
  replaces the 2018 script, which imported an `experiments` helper package that was not
  released and used its own input settings per simulator: BindsNET 0-1 Hz with U(0, 1)
  weights, BRIAN2 15 Hz with U(0, 0.01) weights and no `on_pre` (so its synapses did not
  drive the membrane), PyNEST 60 Hz connected one-to-one, ANNarchy 50 Hz with U(0, 1)
  weights. `annarchy.py` and `gpu_annarchy.py` merged into it; `plot_benchmark.py` reads
  its CSV.
- `test/environment/test_gym_environment.py`.

### Changed
- Release rule (`CONTRIBUTING.md`): fixes that change results may ship in any
  release and are always listed first, under "Results changes". Before, they waited
  for 0.4.0. Changes that break user code still wait for the next minor release.
- Convolutional and locally connected connections normalize all kernels in one
  operation instead of a Python loop (6 to 45 times faster on CPU). Results are
  identical on CPU; on CUDA, float32 kernels of 81 or more weights can differ by
  float32 rounding (about 1e-7) because the sum is taken in a different order.
- CI: one test workflow (`python-app.yml`: job `build` on Python 3.13 plus a 3.11/3.12
  matrix, Poetry 2.4.3 with dependency caching, superseded runs cancelled);
  `pythonpackage.yml` removed (it ran on every push to every branch and its
  `black .` step reformatted instead of checking). `black.yml` checks with the black
  version from `poetry.lock` instead of the floating `psf/black@stable`.
- Dependabot also updates the Dockerfile base image.
- Imports sorted with isort (settings already in `pyproject.toml`, never applied; 20
  files, import order only). `black.yml` and the pre-commit hook now also check isort.
- Removed from git: 59 TensorBoard event files under `logs/` (test output; `logs/*`
  was already in `.gitignore`), `.vscode/launch.json` (a local interpreter path) and
  `docs/Makefile.old`, `docs/make.bat.old`.
- Added `.pre-commit-config.yaml` (black from Poetry); `CONTRIBUTING.md` already told
  contributors to install pre-commit, but there was no configuration.
- `[tool.black] target-version` is `py311`-`py313` (was `py38`); no file changes.
- README: dead link to Markram et al. (1997) replaced with its DOI; RL example named
  correctly (Breakout, not Space Invaders); OpenAI gym text replaced (Gymnasium and
  ale-py install with BindsNET); benchmark marked as from the 2018 paper; PyPI badge
  refreshes hourly.

## [0.3.4 (PyPI)] - 2026-09-16

First PyPI upload since 0.2.7. It is built from the `master` branch on this date, not
from the GitHub tag `0.3.4`, so `pip install bindsnet==0.3.4` contains everything in
this section **in addition to** the tag. The Zenodo archive
[10.5281/zenodo.20695116](https://doi.org/10.5281/zenodo.20695116) is the tag only.
Results can differ between the two: see the `MCC_learning.PostPre` entry under Changed.

### Packaging
- Published to PyPI by `.github/workflows/publish.yml` (PyPI trusted publishing; runs
  when a GitHub Release is published, or by hand).
- Removed install requirements that no module in `bindsnet/` or `examples/` imports:
  `Cython`, `scikit-build`, `foolbox`, `numba`.
- `torch` is now `>=2.14,<3` and `torchvision` `>=0.29,<1` instead of exact pins;
  `poetry.lock` still pins the tested versions (torch 2.14.0, torchvision 0.29.0).
- README: `pip install bindsnet`, PyPI badge, and absolute links and logo URL so the
  PyPI project page renders.
- `pyproject.toml` package metadata moved from `[tool.poetry]` to the standard
  `[project]` table (Poetry 2 deprecates the old one); `[tool.poetry]` now only routes
  torch/torchvision to the CUDA 13.0 wheel index. `poetry.lock` resolves to the same
  packages and versions. Build backend `poetry-core>=2.0`; the unused `setup.py` is removed.
- Poetry 2.4.3 in CI (was 2.1.2) and in `CONTRIBUTING.md` (said 1.1.8; `poetry shell`
  replaced by `poetry env activate`, which Poetry 2 uses).
- `Dockerfile` rewritten. The old one could not build: its CUDA 11.1 base image, the
  `get-poetry.py` installer and the `.python-version` file it copied no longer exist.
  The new one uses `python:3.13-slim`, Poetry 2.4.3 and `poetry.lock`. The README no
  longer links the Docker Hub image `hqkhan/bindsnet` (last updated 2019-01-28).
- Remaining links to the old `Hananel-Hazan/bindsnet` repository point to `BindsNET/bindsnet`.

### Tests
- `test_perf_equivalence.py`: the batch-1 checks of the fused `addmm_` STDP update
  required bit-for-bit equality with the un-fused formula. That holds on some CPUs
  and not on GitHub's CI runners, where 5 tests failed. They now accept float32
  rounding (the tolerance already used for batch>1) and warn with the size of any
  difference.

### Added
- Reproducibility/transparency docs: `DATA.md` (dataset & stimulus declaration),
  `REPRODUCING.md` (model→script→command→seed map), and a
  `docs/source/models_spec.rst` neural-model specification page.
- `CITATION.cff` with the paper citation and the Zenodo software DOI.
- `CHANGELOG.md`.
- `examples/breakout/README.md` documenting the `trained_shallow_ANN.pt` provenance.

### Added
- `bindsnet.learning.DiehlAndCook` and `bindsnet.learning.MCC_learning.DiehlAndCook`:
  the post-spike-only STDP of Diehl & Cook (2015), Sect. 2.3,
  `dw = eta (x_pre - x_tar)(w_max - w)^mu` (keyword arguments `x_tar`, `mu`).
  `DiehlAndCook2015(learning_rule=..., learning_rule_kwargs=...)` selects it; the
  model's default stays `PostPre` so published results are unchanged.
- Multicompartment `Weight` features forward extra keyword arguments to their
  learning rule.
- `bindsnet/learning/README.md`: rules, source papers, equation numbers, tests and
  pitfalls (moved from the top-level README).

### Changed
- `MCC_learning.PostPre` no longer multiplies its update by the simulation step
  `dt`; like the classic `PostPre` and Morrison et al. (2008) eqs. 13-14 it is a
  per-spike increment. Identical at `dt = 1`; at other steps the effective learning
  rate is now `nu` instead of `nu * dt`.
- README Python requirement aligned to `>=3.11,<3.14`; added a reproducible-install note.
- `pyproject.toml` version bumped to 0.3.4 to match the released tag.
- Performance pass on the per-timestep hot paths (numerics unchanged; every item
  is pinned by `test/network/test_perf_equivalence.py`, and a seeded old-vs-new
  comparison of 59 networks was bit-identical except three batch>1 weight
  matrices that differ by one float32 rounding step):
  - `PostPre` / `Hebbian` on dense `Connection` and `MulticompartmentConnection`
    apply the STDP update with one fused `addmm_` instead of materialising the
    `[batch, source.n, target.n]` outer product (dense 784->1000 STDP,
    batch 16, 250 steps on CPU: 9.6 s -> 0.42 s; Diehl & Cook 784->400,
    batch 1: 1.6 s -> 0.26 s).
  - `LearningRule.update` no longer multiplies the whole weight matrix by `1.0`
    every step when no weight decay is configured.
  - `LocalConnection1D/2D/3D` learning rules scale rows directly instead of
    building an `[n, n]` identity matrix per step (64-filter local connection on
    GPU: 61 MiB -> 2.8 MiB of per-step temporaries). `MSTDP`/`MSTDPET` keep
    their post-synaptic trace as a `[batch, n, 1]` vector instead of a diagonal
    matrix.
  - `MSTDP` / `MSTDPET` cache `exp(-dt / tc)` and the default learning-rate
    tensors instead of recomputing / re-copying them to the device each step.
  - Neuron models update `v`, `refrac_count`, `theta`, `x`, ... in place with
    the same operations in the same order, avoiding a `Module.__setattr__`
    round-trip per assignment per step.
  - `rank_order` encoding is vectorised.
- Benchmark script for the above: `examples/benchmark/hot_path_bench.py`.
- Learning rules validated against their source papers, with the equations cited in
  `docs/source/models_spec.rst` and pinned by `test/network/test_learning_rule_specs.py`:
  `PostPre` / `WeightDependentPostPre` / `Hebbian` against Morrison, Diesmann &
  Gerstner (2008) eqs. (11)-(14); `MSTDP` / `MSTDPET` against Florian (2007)
  eqs. (3.9)-(3.12) and (2.7)-(2.8) (equation numbers added to
  `test_mstdp_florian.py`); `Rmax` against Vasilaki et al. (2009) eqs. (7), (8), (13).
  The `MCC_learning` `PostPre` / `Hebbian` are checked to match the classic rules.
- Docstrings corrected: `Rmax` `tc_c` limits were stated backwards (`0` is the strict
  policy-gradient rule, `inf` the naive Hebbian rule, Vasilaki et al. eq. 8); the
  `MSTDP` / `MSTDPET` `zero_lag` comments called the un-lagged variant "exact Florian",
  whereas the default one-step lag is Florian's discrete-time eq. (3.9).

### Fixed
- `network.run(clamp=...)` / `unclamp` are now applied inside `Nodes.forward` before
  the spike trace is updated, so a forced spike leaves a trace (and a suppressed one
  does not). Previously the clamp was applied after the trace update, so clamped
  spikes entered the same-step potentiation term of STDP rules but never the trace
  used by later depression terms (affected `examples/mnist/supervised_mnist.py`).
  Pinned by `TestClampEntersTraces` and the clamp-driven STDP window test.
- `network.to(device)` crashed on any `MulticompartmentConnection` (used by
  `DiehlAndCook2015`) with `_apply() takes 2 positional arguments but 3 were
  given`; `AbstractMulticompartmentConnection._apply` now accepts `recurse`.
- `Network.clone()` was broken outright: it called `torch.load` without
  `weights_only=False`, so it raised `UnpicklingError` under PyTorch 2.6+, which
  changed that default to `True`. It had no test and no caller in the tree, so the
  breakage went unnoticed. Pinned by `TestNetwork.test_clone`.
- `Network.save()` called `torch.serialization.add_safe_globals([self])` with a
  network instance where PyTorch expects a class. It did nothing useful and
  corrupted PyTorch's safe-globals registry, so any later load in the same process
  failed with `'Network' object has no attribute '__qualname__'`. Removed. Pinned by
  `TestNetwork.test_clone_after_save`.
- `bindsnet.conversion.ann_to_snn` and `data_based_normalization` were broken when
  given a path instead of a `torch.nn.Module`, for the same PyTorch 2.6 reason as
  `Network.clone()`. Only the in-memory form was tested. Pinned by
  `test_conversion_from_path` and `test_data_based_normalization_from_path`.

### Security
- Documented that loading a saved network runs code. `bindsnet.network.load`,
  `bindsnet.conversion.ann_to_snn` and `bindsnet.conversion.data_based_normalization`
  read Python pickle files via `torch.load`, so a file from an untrusted source can
  execute arbitrary code on load. This is the standard behaviour of `torch.load`
  across the PyTorch ecosystem and is not a defect specific to BindsNET, but it was
  undocumented. Added warnings to each function's docstring and a "Loading saved
  networks and models" section to `SECURITY.md`.
- `bindsnet.network.load` gained a `weights_only` parameter, passed through to
  `torch.load`. It defaults to `False`, which is required to read files written by
  `Network.save` (those store the whole network object, not a tensor state dict), so
  behaviour is unchanged. `weights_only=True` refuses code execution and is usable
  only for files holding plain tensors.
- `SpokenMNIST` now reads its processed-data cache with `weights_only=True`. That
  cache holds only tensors, so refusing code execution there costs nothing. Pinned by
  `test/datasets/test_cache_serialization.py`.
- Reported by Gavin Branaa <gbranaa4@gmail.com>, who also prompted the three
  `torch.load` fixes listed under Fixed above. Thank you.

## [0.3.4] - 2026-06-15

Archived on Zenodo — concept DOI [10.5281/zenodo.20695115](https://doi.org/10.5281/zenodo.20695115),
version DOI [10.5281/zenodo.20695116](https://doi.org/10.5281/zenodo.20695116).

### Added
- Sparse-tensor support for additional learning rules (plus a batch dimension and docs
  for `sparse=True`).
- Validation tests for the reward-modulated learning rules `MSTDP` and `MSTDPET`.
- Regression test for a preallocated `Monitor` short-run bug (PR #761).
- Read the Docs configuration for documentation builds.

### Changed
- `assign_labels` / evaluation: handle abstention for inactive samples, mark
  never-firing neurons with `-1`, and accuracy/performance improvements.
- CI: dropped Python 3.10 (project requires `>=3.11`); upgraded GitHub Actions; test on
  Python 3.11/3.12/3.13.
- Routine dependency updates via Poetry.

### Fixed
- `bernoulli_loader` now honors the `max_prob` kwarg (PR #743).
- Bug with preallocated buffers and `torch.cat`.
- `torch.save` compatibility for PyTorch 2.6.0.
- Python 3.13 support / tests.
- `eth_mnist` example.

## [0.3.3] - 2024-10-18

Baseline for this changelog. See the
[releases page](https://github.com/BindsNET/bindsnet/releases) for the history of
0.1.x–0.3.3.
