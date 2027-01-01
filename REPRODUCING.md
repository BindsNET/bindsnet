# Reproducing results with BindsNET

This table traces each model BindsNET describes or ships back to executable code: the
model class, the example script, an exact command, the seed, the measured output, and
the data it needs (declared in [DATA.md](DATA.md)).

> **Measured, not quoted.** Every number in the **Measured output** column was
> produced by the command next to it, at commit `f392a65`, on the machine described
> under [Measurement setup](#measurement-setup). The runs are short (one pass over
> 20,000 training images, 100 neurons), so they serve as reference points for checking
> a reproduction; Diehl & Cook (2015) report up to 95% with 6,400 neurons.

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

Run the MNIST commands from `examples/mnist/` (the scripts read and download MNIST at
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
| Atari Breakout (ANN→SNN demo) | trained ANN + SNN pipeline | `examples/breakout/play_breakout_from_ANN.py` | `cd examples/breakout && python play_breakout_from_ANN.py` | `@@seed 42` (default) | GPU (RTX 2070). Reward per episode over the default 10 episodes: 7, 8, 9, 4, 6, 8, 10, 9, 5, 6 (mean **7.2**; seeds 42 to 44: 7.5). One brick is 1. Before the overlay kept what appears (Patel et al. 2019, Sect. 3.1.1) it was 4.0, and 4.6 for the three seeds. Writes `play-breakout_results.csv` in the working directory. | Atari Breakout (DATA.md) |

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

The Breakout row was measured before the overlay input was corrected. With the correction and
the Poisson process the same seeds give 7.5 (7.2 to 8.1).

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

### How many examples a learning rule needs
`examples/benchmark/examples_needed.py` trains `DiehlAndCook2015` with 100 neurons on a small
number of MNIST digits, from new weights each time. Every digit is shown once for 250 ms. Then
learning is off, the same digits give each neuron its label, and the 10,000 test digits are
measured: all-activity accuracy, mean ± standard deviation over 5 seeds. "Tuned" means that the
settings were chosen for each number of digits, out of 15 for every rule, by the accuracy on
10,000 other training digits, whose labels the number of digits does not count.

Rules that never see a label while they learn (128 Hz for a white pixel):

| Rule | 100 | 300 | 1,000 | 3,000 | 10,000 | 20,000 |
|---|---|---|---|---|---|---|
| `PostPre`, tuned | 0.50 ± 0.05 | 0.59 ± 0.03 | 0.72 ± 0.03 | 0.81 ± 0.01 | 0.85 ± 0.01 | 0.82 ± 0.01 |
| `DiehlAndCook`, tuned | 0.52 ± 0.03 | 0.58 ± 0.04 | 0.70 ± 0.03 | 0.81 ± 0.00 | 0.85 ± 0.01 | 0.83 ± 0.00 |
| `PostPre`, settings of `eth_mnist.py` | 0.34 ± 0.04 | 0.41 ± 0.06 | 0.48 ± 0.07 | 0.82 ± 0.02 | 0.85 ± 0.01 | 0.82 ± 0.01 |
| weights that do not learn | 0.21 ± 0.02 | 0.26 ± 0.04 | 0.33 ± 0.01 | 0.36 ± 0.01 | 0.36 ± 0.03 | 0.34 ± 0.02 |

With the label: one neuron of the digit's class is made to spike at every step, as in
`supervised_mnist.py` (32 Hz). The input differs too, so do not compare the two tables:

| Rule | 100 | 300 | 1,000 | 3,000 | 10,000 | 20,000 |
|---|---|---|---|---|---|---|
| `PostPre`, tuned | 0.62 ± 0.03 | 0.67 ± 0.03 | 0.74 ± 0.00 | 0.71 ± 0.01 | 0.65 ± 0.02 | 0.63 ± 0.02 |
| `PostPre`, settings of `supervised_mnist.py` | 0.52 ± 0.06 | 0.67 ± 0.03 | 0.73 ± 0.01 | 0.61 ± 0.02 | 0.63 ± 0.03 | 0.60 ± 0.04 |
| weights that do not learn | 0.17 ± 0.01 | 0.19 ± 0.02 | 0.21 ± 0.01 | 0.19 ± 0.02 | 0.15 ± 0.02 | 0.17 ± 0.02 |

- **The settings matter more than the rule when digits are few.** The learning rates of
  `eth_mnist.py` suit 3,000 digits or more. With 100 to 1,000 digits the tuned ones give 0.16
  to 0.24 more.
- **`PostPre` and `DiehlAndCook` cannot be told apart** at any number of digits: they differ by
  at most 0.02, and the 95% interval of the difference (paired by seed) always holds 0.
- Without labels, tuned, 60% takes 1,000 digits, and 70% takes 1,000 (`PostPre`) or 3,000
  (`DiehlAndCook`, 0.698 at 1,000).
- With the label, tuned, 60% takes 100 digits and 70% takes 1,000.
- **More digits are not always better.** Without labels the accuracy falls by 0.02 to 0.03
  from 10,000 to 20,000 digits. With the label it falls by 0.11 to 0.13 from 1,000 to 20,000.
  Tuning for each number of digits did not prevent it. Why it falls was not measured.
- Training takes 0.08 to 0.09 s per digit on one core of an Intel Xeon Gold 6438M.

The tuned settings, for 100, 300, 1,000, 3,000, 10,000 and 20,000 digits:

| Rule | 100 | 300 | 1,000 | 3,000 | 10,000 | 20,000 |
|---|---|---|---|---|---|---|
| `PostPre`, `nu` | 3e-4, 3e-3 | 0, 3e-3 | 3e-4, 3e-3 | 1e-3, 1e-2 | 1e-3, 1e-2 | 1e-3, 1e-2 |
| `DiehlAndCook`, second `nu` and `x_tar` | 1e-3, 0 | 1e-3, 0.1 | 1e-3, 0.1 | 3e-3, 0 | 3e-3, 0.1 | 1e-3, 0 |
| `PostPre` with the label, `nu` | 1e-3, 1e-2 | 1e-3, 1e-3 | 1e-3, 1e-3 | 3e-4, 3e-4 | 1e-4, 1e-4 | 1e-4, 1e-4 |

The second rate was one of 1e-4, 3e-4, 1e-3, 3e-3 and 1e-2, the first one 0, 0.1 or 1 times the
second, and `x_tar` 0, 0.1 or 0.4. Some of the settings above lie at an end of what was tried:
the second rate of `PostPre` from 3,000 digits on, and with the label the rate at 100 and from
10,000 digits on and the equal rates from 300 on. There a wider search might find better ones.
Measured with the code of 0.4.0 before its release, 2026-12, and PyTorch 2.14.1.

**Four newer rules**, measured in the same way, with the same digits, first weights and input
spikes for each seed (mean over 5 seeds; code of these rules before their release, 2026-12):

| Rule | 100 | 300 | 1,000 | 3,000 | 10,000 | 20,000 |
|---|---|---|---|---|---|---|
| `TripletSTDP`, visual cortex | 0.484 | 0.597 | 0.712 | 0.803 | 0.858 | 0.840 |
| `TripletSTDP`, hippocampus | 0.476 | 0.578 | 0.711 | 0.809 | 0.856 | 0.828 |
| `DiehlAndCook`, fixed inhibition, its strength tuned too | 0.518 | 0.581 | 0.719 | 0.813 | 0.864 | 0.869 |
| `DiehlAndCook`, inhibition learns (`InhibitorySTDP`) | 0.518 | 0.583 | 0.698 | 0.815 | 0.851 | 0.843 |
| *with the label:* `BTSP`, one plateau after each digit | 0.606 | 0.682 | 0.769 | 0.795 | 0.807 | 0.785 |
| *with the label:* `PostPre`, label clamped, wider search | 0.619 | 0.673 | 0.738 | 0.712 | 0.650 | 0.648 |

- **`TripletSTDP` does not need fewer digits than `PostPre`.** At 20,000 both versions are
  ahead, by 0.02 and 0.01, which does not hold after correction for the six sizes.
  Tuning chose no weakening (first `nu` 0) at every size; the second `nu` was 3e-3 up to 1,000
  digits and 1e-2 or 3e-2 above. Amplitudes: Pfister & Gerstner 2006, Tables 3 and 4, the
  minimal nearest-spike fits, divided by their sum of strengthening.
- **Inhibition that learns does not help here.** At 20,000 digits it is 0.027 behind fixed
  inhibition of the best strength; the slowest rate that was tried was the best one.
- **`BTSP` is better than `PostPre` with the label from 1,000 digits on**, by 0.03 to 0.16. At
  100 and 300 digits no difference was found. It too loses accuracy from 10,000 to 20,000.
  Both rates of `--nu` were 0.5 at 100 digits, 0.02 from 300 to 10,000, and 0.01 at 20,000.
- **STDP that a non-spiking cell controls** (`PostPre(signal=...)`, Ivanov & Michmizos 2021) was
  measured in another network, a liquid of 1,000 neurons with a trained output layer, so its
  numbers do not belong beside these, and its script is not in this repository. Over a tuned
  fixed rate it was better by 0.006, 0.013 and 0.016 at 3,000, 10,000 and 20,000 digits, and
  not at fewer.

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

### Data
All datasets and synthetic stimuli these scripts use are declared in
[DATA.md](DATA.md), including how they are downloaded and the spike encoding applied.
