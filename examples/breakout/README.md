# Breakout examples

Scripts demonstrating reinforcement-learning-style use of BindsNET on the Atari
**Breakout** environment (`BreakoutDeterministic-v4`, via `gymnasium[atari]` + `ale-py`;
see [../../DATA.md](../../DATA.md)).

- `breakout.py`, `breakout_stdp.py` — run an SNN on Breakout (with/without STDP).
- `random_baseline.py`, `random_network_baseline.py` — random-action / random-network baselines.
- `play_breakout_from_ANN.py` — convert a pretrained ANN into an SNN and play (see below).

## Pretrained artifact: `trained_shallow_ANN.pt`

| Property | Value |
|----------|-------|
| File | `trained_shallow_ANN.pt` (~25 MB, tracked in git) |
| What it is | A pretrained **shallow ANN** (Q-network) for Atari Breakout |
| Architecture | `nn.Linear(6400, 1000)` → `ReLU` → `nn.Linear(1000, 4)` (class `Net` in `play_breakout_from_ANN.py`) |
| Input | 6400 features = a flattened 80×80 picture: the last four changes between preprocessed frames (what appeared), weighted 1, 0.75, 0.5, 0.25 from the newest to the oldest, as in Patel et al. 2019 (arXiv 1903.11012, eq. 6); `overlay_input=4` builds it (a game starts with the whole first frame in all four places). The training input is not documented; it was inferred in 2026-12: on this picture the network's values break the Q-learning equation least (error 0.04 of their variance; 0.56 with what vanished) |
| Output | 4 units = the Breakout discrete action space |
| Format | A `state_dict` (`fc1.weight`, `fc1.bias`, `fc2.weight`, `fc2.bias`), loaded with `weights_only=True`, PyTorch's safe default since 2.6 (it runs no pickled code). Re-saved in 2026-10 from the original pickled `Net` object, with identical tensors. |
| Consumed by | `play_breakout_from_ANN.py` (`Net().load_state_dict(torch.load(..., weights_only=True))`) |
| How it is used | Its `fc1`/`fc2` weights are transposed, scaled (`layer1scale=57.68`, `layer2scale=77.48`), and transplanted into a spiking network `Input(6400) → LIFNodes(1000) → LIFNodes(4)`, which is then run on Breakout through an `EnvironmentPipeline` with Poisson encoding — an ANN→SNN conversion demo. |

### Regeneration

**The training script that produced `trained_shallow_ANN.pt` is not included in this
repository.** The file is shipped as a pretrained weight blob. To regenerate it you would
need to train a network with the `Net` architecture above (input 6400, hidden 1000,
output 4) as a Breakout Q-network and save its `state_dict()` with `torch.save`. If you reproduce or
replace this artifact, please document the training data, hyperparameters, and seed here.
