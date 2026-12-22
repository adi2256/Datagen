# Shared evaluation for the C3A novelty claim

One harness that scores every augmentation method on the same tests, the same classifier, the same
seeds and the same statistics. It reads the existing code in `../c3a_generator/` (it never edits it).

**Results:** `results/results_table.md` (all tables), `results/summary.csv`, `results/comparisons.csv`,
`results/per_split.csv`. A plain-language summary is in `RESULTS.md`.

## Words used here

- **Run**: one 260-second recording of the 8-sensor board while one gas is released.
- **Session**: all runs of one gas at one distance. They were recorded together over about 1.5 days.
- **Split**: a way to divide runs into training runs and test runs.
- **Seed**: a number that fixes all the randomness (the forest and the generators). 5 seeds = 5 repeats.
- **Macro-F1**: the score for each gas (how often the model is right about that gas, balancing missed
  and false detections), averaged over the gases. 100 is perfect.
- **Balanced accuracy**: for each gas, the share of its runs named correctly, averaged over gases.
- **Full features** use the clean-air level before release plus the gas response. **Response
  features** subtract each run's clean-air level first (Dennler's "offset subtraction"), so the model
  cannot see the sensor's drift state directly.
- **Shortcut**: in this dataset each gas was recorded in its own weeks, so the clean-air level (drift
  state) gives the gas away. A model can score well by learning the recording date instead of the gas.

## The tests (19 splits)

| family | splits | what is held out | does the date shortcut help? |
|---|---|---|---|
| misleading | 4 | whole sessions chosen so the training session nearest in time is a *different* gas | no, it misleads |
| combo-gv (new) | 5 | gas x heater-voltage pairs. Each gas is missing 2 of its 5 voltages in training, but every voltage is still seen with other gases | partly |
| combo-gf (new) | 3 | gas x fan-speed pairs. Each gas is missing 1 of 3 fan speeds | yes (same sessions) |
| timeblock | 1 | everything recorded 30 May - 13 Jun 2011 | partly |
| lolo | 6 | one distance | mostly yes |

### Drift-clean subset

Dennler et al. 2022 (arXiv 2108.08793) built a "drift-clean" subset by keeping gases recorded close in
time, and checked that, after offset subtraction, a classifier could not name the gas before it was
released. Their subset uses methanol, ethylene and butanol, not our gases. We ran their check on our
gases (`results/dennler_check.csv`): even in the one period where CO, Ammonia and Toluene were recorded
in alternation (24 May - 20 Jun 2011), the clean-air window still names the gas **95 %** of the time
after offset subtraction, at every distance. Matching runs on their clean-air level did not help either.
**So a Dennler-style drift-clean subset does not exist for these five gases.**

We use the standard replacement from shortcut-learning research ("bias-conflicting" samples). In each
split, a "shortcut model" is trained on the real training runs using only the clean-air window. The
drift-clean subset is the test runs that this shortcut model gets **wrong**: runs whose drift state
points to another gas. The date cannot help on these runs, so only the gas response can give the right
answer. The shortcut model is fixed per split and shared by all methods (`results/splits.csv` shows
how many runs each split has).

## Methods (arms)

Each generator makes 2 synthetic runs per real training run. Its runs go through the C3A plausibility
checks (fitted on the same training runs), which drop implausible ones. Then a random forest (300
trees) is trained on real + synthetic runs. Each generator is scored with full and with response
features.

| arm | source |
|---|---|
| shortcut only [clean-air] | diagnostic: only the clean-air window (shows how strong the shortcut is) |
| real only | no augmentation |
| conventional aug | noise, scaling, time shift (`c3a/conventional.py`) |
| static C3A (drift swap) | `c3a` generator, drift state taken from another gas's session |
| adaptive C3A (error / confusion) | `adaptive/` loop, detector-guided, same budget (full features only) |
| cGAN plain / cGAN routed | `gan_arm/`, 2000 steps; the GAN thread's saved models are reused |
| plugin resp / resp_where | improved gas-response generator (`response_arm/c3a_resp`) via the plug-in slot |

## Statistics

- Estimate per family: mean over 5 seeds of the mean macro-F1 over the family's splits.
- 95 % confidence interval: two-stage cluster bootstrap (2000 draws). Within each split and gas, whole
  sessions are resampled, then runs within them, and the 5 seeds are resampled too. This allows for
  runs in one session being alike. Splits are fixed by design, so the interval does not cover "a
  different choice of splits".
- Paired comparison: each method minus a reference on the same bootstrap draws. References: real only,
  real only [response], and conventional aug [response] (the strongest simple baseline). Two-sided
  bootstrap p-value, Holm-corrected across all methods compared with the same reference in the same
  family. "wins" = in how many (split, seed) pairs the method beats the reference.

## Plug-in slot for new generators

A package exposing either `fit_generator(runs_train, seed)` + `augment(gen, k, seed) -> (X, E, tags)`,
or `ARMS = {"name": dict(fit=..., augment=...)}`. Output format is that of
`c3a.counterfactual_batch` (tags need at least `gas` and `v`). Register with
`--plugin /parent/dir:module`; the default slot is `../c3a_generator/response_arm:c3a_resp`.
Select arms with `--arms plugins` (all) or `--arms plugin:NAME`.

## Run it

```
pip install numpy pandas scikit-learn scipy torch
python experiments/run_eval.py wt5_board5.npz results --part mypart \
    --splits misleading-1 combo-gv-1 --arms real conventional c3a plugin:resp --threads 1
bash experiments/queue.sh jobs.txt 4 logs/      # job file lines: "PART SPLIT ARM..."
python experiments/summarize.py results          # tables + tests
```

Each worker needs about 2.6-3 GB RAM (plug-in workers peak at 4.4 GB). Run at most 3-4 at once on 15 GB.
Rows are appended per (split, arm, seed), so an interrupted run resumes where it stopped. GAN 2000
steps on 1 core: plain about 13 min, routed about 20 min.

## Files

- `c3a_eval/splits.py`: all 19 splits, the drift-clean subset, the Dennler check
- `c3a_eval/arms.py`: generator registry and the plug-in loader
- `experiments/run_eval.py`: the harness; `experiments/summarize.py`: tables and tests;
  `experiments/queue.sh`: parallel job runner
- `results/parts/*/rows.jsonl`: one row per split x arm x seed; `results/preds/`: predictions per test
  run (used by the bootstrap); `results/splits/`: test runs and drift-clean mask per split
- `models/`: GAN models trained here (the GAN thread's models are read from `gan_arm/models/`)
