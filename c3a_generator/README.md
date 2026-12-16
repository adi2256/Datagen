# C3A generator prototype (wind tunnel gas data)

First working prototype of the condition-aware, counterfactual generator for the C3A proposal.
It produces multivariate MOX sensor runs for a chosen **gas** (event), **fan speed and distance**
(environment) and **heater voltage and drift state** (sensor health), checks them for plausibility,
and tests whether counterfactual runs help a gas classifier under unseen condition combinations.

Status: prototype for discussion, not a result to publish yet. Single seed, one board, random-forest
classifier (the int8 1D CNN comes later).

## Data

UCI 251 *Gas sensor arrays in open sampling settings* (wind tunnel; CC BY 4.0, research use).
Subset: sensor board 5 (8 MOX sensors), all 5 heater voltages, 6 distances (L1 near source to L6 far),
3 fan speeds, 5 target gases: CO 4000 ppm, Ammonia 10000 ppm, Methane 1000 ppm, Benzene 200 ppm,
Toluene 200 ppm. **8,747 runs** (253 files were unreadable and dropped). 260 s per run, resampled
to 10 Hz on extraction and 2 Hz for modelling. Gas is released from about 20 s to 201 s.

The zip is 8.4 GB and 107 GB unpacked, so `adapters/extract_windtunnel.py` streams it file by
file into one compact `.npz` (`data/wt5_board5.npz`, 380 MB). CO_1000 was skipped because it has
only 457 runs; CO_4000 has the full grid.

## The confound, reproduced

Each gas x location was recorded in its own 1.5-day session, and Methane only in February 2011
(`results/figures/fig1_confound.png`). A classifier that sees **only the clean-air baseline before
gas release** (plus T/RH and heater V) names the gas with **97.4 % macro-F1** on random 5-fold CV,
which is the Dennler et al. (arXiv 2108.08793) finding. The full-feature classifier gets 99.9 % on
random CV, which is inflated for the same reason.

New observation: in the same weeks, clean-air baselines still differ by gas (Ammonia sessions sit
well above interleaved CO sessions on sensor S4). So part of the "drift" is residual-gas memory
in the sensors or chamber, not only slow ageing.

## How the generator works (`c3a/`)

Each real run is split into baseline b (8), a rank-1 plume envelope g(t) with fingerprint a (8),
a rank-3 gas response E(t), and a residual r(t). Rank 1 explains a median 99.3 % of the
post-release variance on this board.

A synthetic run for `Condition(gas, fan, loc, v, drift_session)` is:

1. **Drift state**: a real donor run from the requested session at the same heater voltage, with
   its own gas response removed. It supplies the baseline, room T/RH, fan trace and sensor noise.
2. **Gas response**: a real run of the requested gas at the requested fan speed, distance and
   voltage. Its fingerprint is re-sampled from the fitted model `a = c[fan,loc] * m[gas,V] + eps`.
   The fitted dilution factors fall with distance and with stronger ventilation, as expected
   (for example fan 0: 1.59 at L1 to 0.70 at L6).
3. Optional sensor faults (stuck sensor, spikes), then 12-bit ADC saturation, as on the real board.

Because every part comes from its own source, changing one condition (for example the drift
session) changes only that part. That gives controlled counterfactuals (`fig3_counterfactual_grid.png`).

`counterfactual_batch` makes, for each real run, copies of the same gas with the drift state and/or
the ventilation and distance swapped to values seen in training (the drift donor always comes from a
session of a different gas, so gas and recording period stop being correlated).

### Assumptions (marked in the code)

- A change in drift state shifts the baseline but does not change sensitivity. A coupling was
  fitted but explains under 8 % of within-cell variance on 7 of 8 sensors, so it is stored, not used.
- Gas response shape is taken from the same gas, because the grid is fully crossed. Using
  another gas's envelope amplified noise from weak responses.
- Sensor S1 saturates at the ADC limit in about 25 % of samples, so its fingerprint is less reliable.
- Spike sizes for the fault mode are assumptions, not fitted.

## Plausibility checks (`c3a/checks.py`)

Ranges per heater voltage (real min/max + 10 %, ADC ceiling), RH/T ranges, largest 2 Hz step
(1.25 x 98th percentile of real per-run maxima), frozen-signal length, fingerprint cosine against
the gas/voltage reference, and co-movement of the strongly responding sensors during release.
Thresholds are calibrated so **94 % of real runs pass**; **77-83 % of counterfactual runs pass**
(per fold, `results/plausibility_by_fold.csv`). Runs that fail are dropped before training.
The most common failures are 2 Hz jumps inherited from donors and S4 above its observed range
when a high-baseline donor meets a strong gas.

## First experiment: unseen condition combinations (`experiments/run_experiment.py`)

Random-forest gas classifier on 43 run-level features (baseline level, response median/max,
normalised fingerprint, recovery, T/RH, heater V). The generator is refit on the training runs of
each fold only. 2 synthetic runs per real run. Macro-F1 (%):

| arm                                           |   leave-L1-out |   leave-L2-out |   leave-L3-out |   leave-L4-out |   leave-L5-out |   leave-L6-out |   LOLO mean |   time-block |
|:----------------------------------------------|---------------:|---------------:|---------------:|---------------:|---------------:|---------------:|------------:|-------------:|
| real only [baseline features]                 |           44.9 |           95.6 |           94.3 |           87.6 |           67.7 |           70.2 |        76.7 |         70.7 |
| real only [response features]                 |           76.6 |           96.2 |           99.9 |           97.9 |           99.2 |           94   |        94   |         95.7 |
| real only                                     |           75.6 |           98.3 |          100   |           99.5 |           98.9 |           90.7 |        93.9 |         97.3 |
| real + conventional aug                       |           77   |           97.7 |          100   |           99.7 |           99.2 |           86.4 |        93.3 |         95.5 |
| real + C3A counterfactual (drift+ventilation) |           78.7 |           99.1 |           99.9 |           98.8 |           99.3 |           94.4 |        95   |         92.3 |
| real + C3A counterfactual (drift only)        |           79.3 |           99.3 |          100   |           98.8 |           99.2 |           93.9 |        95.1 |         93.8 |
| real + C3A counterfactual (ventilation only)  |           75.7 |           97.6 |          100   |           99.7 |           98.3 |           72.6 |        90.6 |         88.5 |

- **leave-Lk-out**: train on 5 distances, test on the 6th (new distance, new recording sessions).
- **time-block**: test on everything recorded 30 May to 13 Jun 2011 (CO, Ammonia, Toluene); train on the rest.

What this says, honestly:

- Over the six leave-one-distance-out folds, drift-swapped counterfactuals give the best mean
  (95.1 vs 93.9 real-only, 93.3 conventional augmentation, 94.0 response-only features). The gain
  comes from the two hardest folds, the nearest and farthest distances (L1 +3.7, L6 +3.2); elsewhere
  results are within about 1 point, and L4 is 0.7 lower.
- Swapping ventilation/distance alone hurts (L6 drops to 72.6). Mixing the plume envelope of one
  distance with the fingerprint scale of another is not yet realistic enough.
- On the time-block split, counterfactuals score **lower** than real-only (93.8 vs 97.3). The
  extra errors are Toluene and CO predicted as Benzene. Real-only can use the recording period to
  rule Benzene out (Benzene was recorded in April and May); counterfactual training removes that
  shortcut and exposes that the aromatics are hard to tell apart from the response alone. So this
  split rewards the confound rather than testing robustness to it.
- One seed and one classifier: differences of 1 point are within noise.

## Next steps

1. Build a test where the date shortcut misleads instead of helps (Dennler's drift-clean subset, or
   sessions re-paired so the test gas was recorded next to a different gas in training). That is the
   test the novelty claim needs.
2. Repeat with several seeds and report confidence intervals.
3. Improve the ventilation swap (scale the envelope with the dilution factor learned per sensor).
4. Add clean-air runs as a class (false-alarm rate) and uncertainty-guided selection (C3A adaptive).
5. Swap the random forest for the small 1D CNN planned for the ESP32.

## Files

- `c3a/` generator (`data.py`, `model.py`, `generate.py`, `checks.py`, `features.py`, `conventional.py`)
- `adapters/extract_windtunnel.py` streaming extractor for the UCI 251 zip
- `experiments/run_experiment.py`, `experiments/make_figures.py`
- `results/` result tables, per-fold plausibility, figures, 200 sample generated runs with tags
  (`sample_generated_runs.csv.gz`: raw counts per sensor, T, RH, fan, gas flow; `sample_generated_tags.csv`:
  every condition, donor/plume source run, and check outcome)
- `home_activity_v0/` the first version on UCI 362 (home activity: wine/banana/background with T/RH),
  superseded by the wind tunnel version

## Reproduce

```
pip install numpy pandas scikit-learn matplotlib
python adapters/extract_windtunnel.py wt.zip data/wt5_board5.npz --board 5 \
    --voltage 400 450 500 550 600 --gases CO_4000 Ammonia_10000 Methane_1000 Benzene_200 Toluene_200
python experiments/make_figures.py data/wt5_board5.npz results/figures
python experiments/run_experiment.py data/wt5_board5.npz results      # about 13 min on 4 cores
```

```python
from c3a import load, fit, Condition, generate, check_run
runs = load("data/wt5_board5.npz"); m = fit(runs)
x, env, tags = generate(m, Condition(gas="Toluene_200", fan=60, loc="L2", v=500,
                                     drift_session="Methane/L3"), seed=1)
check_run(m, x, env, 500, "Toluene_200")
```
