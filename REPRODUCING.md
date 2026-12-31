# Reproducing results with BindsNET

This table traces each model BindsNET describes or ships back to executable code: the
model class, the example script, an exact command, the seed, the measured output, and
the data it needs (declared in [DATA.md](DATA.md)).

> **Measured, not quoted.** Every number in the **Measured output** column was
> produced by the command next to it, at commit `f392a65`, on the machine described
> under [Measurement setup](#measurement-setup). The runs are short (one pass over
> 20,000 training images, 100 neurons), so they serve as reference points for checking
> a reproduction; Diehl & Cook (2015) report up to 95% with 6,400 neurons. The two rows on
> delay lines were measured later, with other sizes: see [Delay lines](#delay-lines).

> **Which release.** Each BindsNET release is an archived snapshot. BindsNET is a
> research package that keeps gaining features and fixes, and results can also depend
> on the hardware, so results may differ between releases. A published result is
> reproduced with the release it was produced on; please name that release in the
> publication, ideally by its version DOI (see "Citing the software" in the README).

> **Input spikes since 0.4.0.** The accuracies and rewards below were measured with the
> input spikes of 0.4.0, a Poisson process. Versions before it drew more regular trains.
> For those, add `true_poisson=False` to each `PoissonEncoder(...)` or `poisson(...)` in
> the script: the same commands then give the numbers of 0.3.5 to the last digit (checked
> in all 25 runs). [Old and new input spikes](#old-and-new-input-spikes) compares both.

## Model → code → command map

Run the MNIST commands from `examples/mnist/`, except the one of
[Delay lines](#delay-lines), which runs from the root of the repository (the scripts read and download MNIST at
`../../data/MNIST`). `CUDA_VISIBLE_DEVICES=` runs the script on the CPU; leave it out
to use a GPU. Runs with the same seed on the same device repeat exactly, and CPU and
GPU runs follow different learning trajectories (see [Determinism](#determinism)).

| Claim / source | Model class | Script | Command | Seed | Measured output | Data |
|----------------|-------------|--------|---------|------|-----------------|------|
| Diehl & Cook 2015 MNIST replication (DOI `10.3389/fncom.2015.00099`) | `DiehlAndCook2015` | `examples/mnist/eth_mnist.py` | `CUDA_VISIBLE_DEVICES= python eth_mnist.py --n_neurons 100 --n_epochs 1 --time 250 --seed 0 --n_train 20000 --n_test 10000` | `--seed 0` | CPU. Test accuracy: all-activity **0.79**, proportion-weighting **0.79**. 46 min. | MNIST |
| Batched ETH MNIST | `DiehlAndCook2015` | `examples/mnist/batch_eth_mnist.py` | `python batch_eth_mnist.py --n_neurons 100 --batch_size 32 --time 100 --seed 0 --n_train 20000 --n_test 10000` | `--seed 0` | GPU (A100). Test accuracy: all-activity **0.81**, proportion-weighting **0.82**. 1.8 min. | MNIST |
| Supervised MNIST (label-clamped) | `DiehlAndCook2015` | `examples/mnist/supervised_mnist.py` | `CUDA_VISIBLE_DEVICES= python supervised_mnist.py --n_neurons 100 --time 250 --intensity 32 --seed 0 --n_train 20000 --n_test 10000` | `--seed 0` | CPU. Test accuracy: all-activity **0.62**, proportion-weighting **0.62**. 44 min. | MNIST |
| Convolutional SNN on MNIST | (in-script conv network) | `examples/mnist/conv_mnist.py` | `CUDA_VISIBLE_DEVICES= python conv_mnist.py --time 50 --batch_size 1 --seed 0 --n_train 20000 --n_test 10000` | `--seed 0` | CPU. Test accuracy: all-activity **0.18**, proportion-weighting **0.18**. It learns early and then declines; see [conv_mnist over training](#conv_mnist-over-training). 13 min. | MNIST |
| Reservoir / liquid-state MNIST | (in-script reservoir) | `examples/mnist/reservoir.py` | `python reservoir.py --n_neurons 500 --n_epochs 100 --time 250 --seed 0` | `--seed 0` | CPU. Readout accuracy on 500 held-out test images: **56.00 %** (trained on 500 images, the script's default `--examples`). 3.8 min. | MNIST |
| Scaling benchmark (Hazan et al. 2018, DOI `10.3389/fninf.2018.00089`) | `Input` + `LIFNodes` via `MCC_Connection` | `examples/benchmark/bindsnet_scaling.py`, `examples/benchmark/benchmark.py` | `python examples/benchmark/bindsnet_scaling.py --csv bindsnet_scaling.csv` | `--seed 0` | Simulation time for 1,000 ms; see [Scaling benchmark](#scaling-benchmark). | synthetic Poisson drive (DATA.md) |
| Delay lines, small groups and two readouts, spoken digits | (in-script network) | `examples/delay_lines/delay_lines.py` | `python examples/delay_lines/delay_lines.py --data shd --seed 20 --rows example` | `--seed 20` to `39` | CPU. Test accuracy, mean of 20 seeds: linear readout **0.831**, vote **0.280**. 5 min. All rows: [Delay lines](#delay-lines). | SHD (DATA.md) |
| The same on handwritten digits | (in-script network) | `examples/delay_lines/delay_lines.py` | `python examples/delay_lines/delay_lines.py --data mnist --seed 20 --rows example` | `--seed 20` to `39` | CPU. Test accuracy, mean of 20 seeds: linear readout **0.922**, vote **0.733**. 11 min. | MNIST |
| Atari Breakout (ANN→SNN demo) | trained ANN + SNN pipeline | `examples/breakout/play_breakout_from_ANN.py` | `cd examples/breakout && python play_breakout_from_ANN.py` | `@@seed 42` (default) | GPU (A100). Reward per episode over the default 10 episodes: 5, 4, 3, 4, 5, 4, 4, 5, 3, 3 (mean **4.0**). Writes `play-breakout_results.csv` in the working directory. | Atari Breakout (DATA.md) |

Times are wall-clock times for training plus testing, the mean over the seeds. Each CPU run
had one core.

## Measurement setup

- The accuracies and rewards in the table: the code of 0.4.0 before its release, 2026-12,
  one core of an Intel Xeon Gold 6438M for each CPU run, an NVIDIA A100 for the GPU runs,
  PyTorch 2.14.1 (CUDA 12.6 build).
- The scaling benchmark and the notes below, unless they say otherwise: commit `f392a65`,
  AMD Ryzen Threadripper 2990WX (32 cores), NVIDIA GeForce RTX 2070 (driver 615.71.09),
  Python 3.11.9, PyTorch 2.14.0 (CUDA 13.0 build), the dependency versions in
  `poetry.lock`. On this machine `eth_mnist.py` gave 0.75 / 0.76 with the old input
  spikes, where the Xeon gave 0.77 / 0.78 with the same code and seed.
- MNIST as downloaded by torchvision.

## Notes

### Determinism
- Each MNIST example accepts `--seed` (default `0`) and calls `torch.manual_seed(seed)`,
  which seeds the CPU generator and every GPU (scripts that also draw from numpy seed
  it too), so weight initialisation, Poisson encoding and data shuffling all repeat.
  This holds since 2026-10; earlier releases seeded only the GPU generator on GPU
  runs. The `eth_mnist.py` figure listed in earlier versions of this file (0.81 /
  0.82) came from such a run, and the table above replaces it with a repeatable one.
- Checked with the code of commit `8dd308c`: each of the five MNIST examples, run
  twice with the same command on the GPU, printed identical accuracies (300 training
  and 100 test images; `batch_eth_mnist.py` 640 and 320; `reservoir.py` 100 and 100).
  `eth_mnist.py` and `supervised_mnist.py` also repeat exactly on the CPU, and
  `play_breakout_from_ANN.py` gave the same reward in all 10 episodes in two GPU runs.
  The input-to-excitatory weights of `DiehlAndCook2015` after 20 samples on the GPU
  were bit-for-bit equal across two runs (`torch.equal`).
- CPU and GPU runs with the same seed give different numbers (for example
  `eth_mnist.py` with 300 training images: 0.30 on the CPU, 0.19 on the GPU):
  floating-point sums round differently on the two devices, and learning carries the
  difference forward. Report the device with a result.
- `MSTDP` and `MSTDPET` on a 3D convolution do not repeat exactly on a GPU: the weights
  of two equal runs differed by up to 3e-7, with the old and the multicompartment
  connections. With `torch.backends.cudnn.deterministic = True` they repeat bit for bit.
  1D and 2D convolutions repeat without it.
- `test/repro/test_smoke_repro.py` runs a tiny network end-to-end on CPU and asserts an
  exact pre-measured output in CI. `test/repro/test_packaging_consistency.py` checks
  that every example with `--seed` seeds torch unconditionally.

### Old and new input spikes
The commands of the table with more seeds: all-activity accuracy (the reservoir: readout
accuracy; Breakout: reward per episode), mean over the seeds and lowest to highest. Each
seed ran with both kinds of spikes on the same machine.

| Script | Seeds | Poisson process (0.4.0) | Old trains (`true_poisson=False`) |
|--------|-------|-------------------------|-----------------------------------|
| `eth_mnist.py` | 0 to 2 | 0.788 (0.782 to 0.796) | 0.780 (0.769 to 0.798) |
| `batch_eth_mnist.py` | 0 to 2 | 0.809 (0.800 to 0.817) | 0.814 (0.809 to 0.818) |
| `supervised_mnist.py` | 0 to 9 | 0.597 (0.558 to 0.624) | 0.614 (0.572 to 0.643) |
| `conv_mnist.py` | 0 to 2 | 0.160 (0.147 to 0.175) | 0.150 (0.124 to 0.186) |
| `reservoir.py` | 0 to 2 | 0.551 (0.506 to 0.586) | 0.557 (0.530 to 0.574) |
| `play_breakout_from_ANN.py` | 42 to 44 | 4.6 (4.0 to 5.2) | 5.2 (5.0 to 5.4) |

`supervised_mnist.py` loses 0.017 with a Poisson process, on every one of the ten seeds
(95% interval of the mean 0.013 to 0.021). For the others three seeds do not show a
difference: it is smaller than the spread between seeds, or, for Breakout, not clear from
30 episodes (-0.6, 95% interval -1.25 to +0.05).

### Scaling benchmark
The README and the 2018 paper describe: n Poisson inputs with rates from U(0, 100) Hz,
all-to-all to n LIF neurons, weights from N(0, 1), 1,000 ms at dt = 1.0 ms, n from 250
to 10,000. `examples/benchmark/benchmark.py` runs exactly this setup in every simulator,
with the LIF parameters of BindsNET's `LIFNodes` (rest and reset -65 mV, threshold
-52 mV, membrane time constant 100 ms, refractory 5 ms; input spikes add the weight in
mV to the membrane potential), each simulator in its own process.
`examples/benchmark/bindsnet_scaling.py` runs BindsNET alone. They replace the script
written for the 2018 paper (commit `6a1168d`, first in release 0.2.2), which used its
own input settings for each simulator and a helper package that was not released, so
the published figure (`docs/BindsNET benchmark.png`) stands as the 2018 result;
details in `CHANGELOG.md`.

Measured simulation time (`network.run` or the simulator's equivalent, excluding
network construction) for 1,000 ms, same machine as above. BindsNET from
`bindsnet_scaling.py` in the project environment; the other simulators from
`benchmark.py` in a separate environment (BRIAN2 2.9.0, NEST 3.10.0, ANNarchy 5.0,
PyTorch 2.14.1 CPU build, numpy 2.3.5), each run with the machine to itself.

| Simulator (threads) | n = 1,000 | n = 5,000 | n = 10,000 |
|---------------------|-----------|-----------|------------|
| BindsNET GPU, RTX 2070 (`bindsnet_scaling.py`) | 0.43 s | 0.51 s | 1.27 s |
| BindsNET CPU, PyTorch default 32 threads (`bindsnet_scaling.py`) | 0.32 s | 6.10 s | 17.24 s |
| BindsNET CPU, PyTorch CPU build (`benchmark.py`) | 0.29 s | 5.02 s | 18.54 s |
| BRIAN2, runtime mode, 1 thread | 0.41 s | 6.69 s | 33.51 s |
| PyNEST, 64 threads | 3.71 s | 12.54 s | 22.82 s |
| ANNarchy CPU, 1 thread (its default) | 1.33 s | 36.60 s | 163.54 s |
| ANNarchy CPU, 64 threads (a test with `benchmark.py` changed to 64 threads, not the committed code) | 5.33 s | 149.30 s | 341.38 s |

The BindsNET times were measured with the older `Connection` class; both scripts now
build the network with `MCC_Connection`.

Each simulator ran with its default thread setting, except NEST with every core; none
was tuned, so the table shows these settings on this machine rather than a ranking of
the simulators. ANNarchy was also tried with all 64 threads, which was slower here and
uneven between sizes (5,000: 149 s, 6,000: 58 s).

brian2genn (needs the GeNN code generator) and ANNarchy on GPU (needs the CUDA
compiler) are included in `benchmark.py` and were not run here. This run confirms that
each simulator executes the network and reports its time; comparing spike statistics
across simulators was outside its scope. Full results:
`examples/benchmark/results_2026-10/`.

### conv_mnist over training
Same command with different training lengths (CPU, seed 0, 1,000 test images unless
noted), measured with the input spikes of the versions before 0.4.0:

| Training images | All-activity | Proportion-weighting |
|-----------------|--------------|----------------------|
| 1,000 | 0.27 | 0.28 |
| 3,000 | 0.25 | 0.28 |
| 10,000 | 0.15 | 0.17 |
| 20,000 (10,000 test images) | 0.12 | 0.14 |

Logging the convolutional layer during the first 2,750 training images located the
cause: the mean adaptive threshold `theta` kept rising, from 19.4 mV to 68.8 mV, while
recorded spikes per image went from 36.3 to 20.4 and the neurons that fired at all
from 400 to 353. In `DiehlAndCookNodes.forward` (`bindsnet/network/nodes.py`) every
neuron that crosses threshold is reset and raises `theta` before `one_spike` keeps a
single spike per time step, so neurons whose spike is not kept also raise their
threshold. Charging only the neuron that fires (now `charge_losers=False`) was measured with seeds 0, 1 and 2
(20,000 training images, 10,000 test images, all-activity accuracy). `conv_mnist`
averaged 0.17 against 0.15 with the current order, and `eth_mnist` averaged 0.74
against 0.77, lower on every seed. This release keeps the current order; the
`conv_mnist` threshold growth remains open.

### The models against their papers
Three tests of the changes that bring the models closer to their papers (100 neurons or
filters, seeds 0, 1 and 2, CPU, MNIST, 10,000 test images; mean over the seeds).

`LocallyConnectedNetwork`, set-up of Saunders et al. (2019), Sect. 4.1: images cropped to
20 x 20, kernel 12, stride 4, 250 ms, 60,000 training images, votes by pairs of spikes. The
paper reports 0.917. `norm` and `inh` were tuned for each version alike, on images kept out
of the training; the best `inh` was the highest value tried (50) for every version.

| Version | Tuned | Default `norm`, `inh` |
|---------|-------|-----------------------|
| before: one spike per step in the layer, old constants | 0.892 | 0.777 |
| one spike per step and field, old constants | 0.883 | 0.823 |
| one spike per step in the layer, constants of the paper | 0.892 | 0.825 |
| now: both | 0.919 | 0.877 |
| both, and `charge_losers=False` | 0.926 | 0.904 |

`examples/mnist/SOM_LM-SNNs.py` with voltage jumps (60,000 training images, all-activity
accuracy): 0.83 with the old, stronger inhibition and the repaired second showing of a
digit, 0.54 with the schedule of Hazan et al. (2018). The example before both changes
stopped with an error in all three runs. It now uses conductances and reaches 0.796, 0.822
and 0.834 (seeds 0, 1 and 2; mean 0.817). It gives the neurons their labels during the
training. The last table below has 0.835 for its model, with 50,000 training images and
labels given after the training.

`examples/mnist/eth_mnist.py`, 20,000 training images, all-activity accuracy: 0.79 with the
default synapses. With `--conductance`, but without the second showing of a digit with
fewer than five spikes, 0.41, and 0.27 with `--inh 17.5`: the thresholds come near to the
reversal potential, and half of the digits gave no spike. The same trained networks reach
0.81 and 0.74 if such a digit is shown again with a stronger input, as in Diehl & Cook
(2015), and the neurons get their labels anew (0.81 for the default synapses). The example
now shows such digits again with `--conductance`.

Conductances against voltage jumps, all trained and tested with that second showing (100
neurons, 250 ms, 50,000 training images, all-activity accuracy). The inhibition was tuned
for each version alike, on images kept out of the training, among 17.5, 60, 120 and 240.

| Model | Synapses | Tuned inhibition | Seeds 0, 1, 2 | Mean |
|-------|----------|------------------|---------------|------|
| `DiehlAndCook2015` | voltage jumps | 240 | 0.885, 0.857, 0.869 | 0.870 |
| `DiehlAndCook2015` | conductances | 120 | 0.822, 0.833, 0.821 | 0.825 |
| `IncreasingInhibitionNetwork`, schedule of 2018 | voltage jumps | 240 | 0.854, 0.858, 0.853 | 0.855 |
| `IncreasingInhibitionNetwork`, schedule of 2018 | conductances | 17.5 | 0.820, 0.848, 0.836 | 0.835 |

With the 17.5 of the paper, `IncreasingInhibitionNetwork` reaches 0.670 with voltage jumps
and 0.835 with conductances, and `DiehlAndCook2015` 0.593 and 0.827. The value 240 is the highest and 17.5 the lowest that was
tried, so a wider search may find better ones. Hazan et al. (2018), Table II, report 0.807
for a fixed inhibition and 0.811 for one with two levels, and give no number for the growing
schedule. With conductances a digit is shown about five times, and the training took four to
six times as long.

### Delay lines

`examples/delay_lines/delay_lines.py`, run from the root of the repository, seeds 20 to 39,
400 neurons, 3,000 training examples, the whole test part. Mean accuracy, and in brackets the standard
deviation over the seeds. `--rows` takes the name of the row. Measured 2026-12 on one core of
an Intel Xeon (Sapphire Rapids) for each run, PyTorch 2.14.1 (CUDA 12.6 build), with the first version of the example.

| Data | Row | Vote | Linear readout | Minutes |
|------|-----|------|----------------|---------|
| `shd` | `example` (does not learn) | 0.280 (0.028) | 0.831 (0.014) | 5.3 |
| `shd` | `example_learning` | 0.251 (0.031) | 0.812 (0.013) | 37.9 |
| `shd` | `usual` | 0.143 (0.015) | 0.257 (0.026) | 25.2 |
| `shd` | `usual_no_learning` | 0.115 (0.009) | 0.147 (0.013) | 3.7 |
| `shd` | `counts` (no network) | | 0.520 (0.010) | 0.1 |
| `mnist` | `example` (learns) | 0.733 (0.011) | 0.922 (0.004) | 10.8 |
| `mnist` | `example_no_learning` | 0.564 (0.016) | 0.836 (0.006) | 2.4 |
| `mnist` | `usual` | 0.785 (0.015) | 0.878 (0.007) | 10.9 |
| `mnist` | `usual_no_learning` | 0.323 (0.011) | 0.503 (0.009) | 2.3 |
| `mnist` | `counts` (no network) | | 0.896 (0.003) | 0.4 |

What the numbers say, and what they do not, is in
[the guide](docs/source/guide/guide_delay_lines.rst).

### Data
All datasets and synthetic stimuli these scripts use are declared in
[DATA.md](DATA.md), including how they are downloaded and the spike encoding applied.
