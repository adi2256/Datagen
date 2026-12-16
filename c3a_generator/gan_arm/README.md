# Conditional GAN comparison arm (C3A)

A neural comparison arm for the static C3A generator in `../c3a/`. It generates whole wind-tunnel
runs (board 5, 520 steps at 2 Hz, S1..S8 log counts plus T and RH) for a requested
**gas, fan speed, location, heater voltage and recording day**. It uses the same counterfactual
recipe as C3A drift-only: same gas, fan, location and V as a real training run, with the recording
day taken from a run of a *different* gas. Nothing in `../c3a/`, `../experiments/` or `../results/`
was changed.

## Two variants (`c3a_gan/`)

| | `plain` | `disent` (routed + date-confound adversary) |
|---|---|---|
| generator | one 1D-conv network sees all conditions | **drift path** (day, V, noise) makes the clean-air baseline, T and RH; **response path** (gas, fan, location, V, noise) adds the gas response, gated to zero before release |
| critic | projection critic, all factors on the whole run | split critic: gas, fan and location are judged only on the run with its clean-air level removed; day and V on the whole run |
| training fakes | real condition tuples | half of each batch uses a counterfactual day (other gas, same V) |
| adversary | none | reads the pre-release window (clean air) and tries to name the requested gas; the generator is penalised by KL(prediction ‖ uniform) |

Shared choices, each fixing a failure seen while building:
- Generation at 0.5 Hz, interpolated linearly to 2 Hz. Real 2 Hz runs are very smooth, and a
  full-resolution noise path failed the 2 Hz jump check on every run.
- Hinge loss, spectral norm, minibatch-std feature, critic at 0.5 Hz with per-channel scaled first
  differences, Adam (G 2e-4, D 1e-4, betas 0/0.9), batch 64.
- Annealed instance noise (sigma 0.1 down to 0.001). Without it the critic won outright (loss 0) and
  the generator stopped learning.
- Factor-wise (additive) projection, so counterfactual combinations the data never contains are
  judged one factor at a time.

**Why the adversary targets "gas from clean air" instead of "date from the output":** a run that
shows its recording day is fine. That is drift realism. The harm in this dataset is that the
drift part of a run names the gas, because each gas was recorded in its own sessions. An adversary
that names the requested gas from the pre-release window measures exactly that. With the adversary
alone (no routing) the gas could still be named from clean air at 88 % F1. Routing the conditions
did most of the work.

## Interface

```python
from c3a_gan import fit_gan, load_gan, counterfactual_gan_batch
gm = fit_gan(runs_train, variant="disent", seed=0, steps=2000, threads=4)
X, E, tags = counterfactual_gan_batch(gm, runs_train, K=2, seed=0)  # same format as c3a.counterfactual_batch
gm.save("model.pt"); gm = load_gan("model.pt")
```

CPU cost (4 cores): plain about 0.1 s per step, disent about 0.2 s per step. 2000 steps take 5 to 10 minutes.

## Evaluation (`experiments/`)

`run_gan_experiment.py` uses the shared splits (`../c3a/splits.py`: lolo-L1..L6, timeblock,
misleading-1..4), the features in `c3a/features.py`, and an RF with 300 trees, min_samples_leaf=2 and
random_state=seed. K=2 synthetic runs per real run go through the C3A plausibility checks, and
failures are dropped. `date_leak_probe.py` trains an RF that names the gas from **baseline-only**
features of a set of runs. High = the date shortcut is present (real training runs: ~96 %),
chance = 20 %.

```
python experiments/run_gan_experiment.py wt5.npz OUTDIR --arms real c3a gan_plain gan_disent \
    --splits timeblock misleading-1 --seeds 0 1 2 --gan-steps 2000 --gan-threads 2
```

Results: `results/RESULTS.md` (summary), `results/results_long_gan_{full,response}.csv` (eval_v2 format),
`results/runs/` (raw per-worker outputs and logs). Trained generators: `models/{split}_{variant}_s{seed}.pt`
(load with `load_gan`); 42 models, 2000 steps each. `experiments/collect.py` merges run folders.
Other flags: `--which response` (response-only features), `--cache-only` (score cached GANs only).
