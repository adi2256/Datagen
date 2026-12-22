# Does the generator work on outside data? (UCI 487, 22 Dec 2026)

**Short answer: not as built.** With the same equations as the wind-tunnel generator, it gave no measurable gain over
simple methods. A version with one changed assumption, written into the plan before any score was seen, did
gain on the main test (+2.8 points). By the plan's rule the verdict is **"partly"**: the idea carries over, the exact model does not.

## What was tested

The dataset has 13 days of carbon monoxide (CO) at 10 levels in humid air, read by 14 sensors. It has one gas, so this is not a test of
telling gases apart. The task is to name the CO class: clean, low (up to 8.9 ppm) or high (11 ppm and more). The generator was
refitted here, because the sensors differ. Its heater-voltage step, which gave the largest wind-tunnel gain (+23.1), **could not be
tested**: every run here already contains the whole heater cycle.

The README of the dataset says the mixtures are random, but the same 100 mixtures were run in the same order every day.
All tests therefore keep whole mixtures out of training. Otherwise a model could score well by recognising them.

## Results (macro-F1, 0 to 100, higher is better; mean of 5 seeds)

| training data | unseen CO x humidity pairs (main test) | day gives a false hint | new days | unseen humidity |
|---|---|---|---|---|
| real only | 93.5 | 62.1 | 89.9 | 94.5 |
| real only, clean air subtracted | 93.5 | **88.6** | 90.2 | 94.3 |
| conventional, clean air subtracted (bar to beat) | 93.6 | 87.3 | **92.2** | 95.6 |
| **generator, same equations** | 93.8 | 86.3 | 90.3 | 95.1 |
| **generator, additive version** | **96.4** | 88.2 | 90.6 | 95.6 |

Generator rows use full features, as in the wind-tunnel headline. Response-feature rows are in `results/summary.csv`.

- **Same equations against the bar:** +0.1 on the main test (95 % interval -1.6 to +1.6). The other three differences are -1.0, -1.8 and
  -0.6. None is significant.
- **Additive version against the bar:** +2.8 on the main test (interval +1.0 to +5.4, corrected p = 0.04, better in 20 of 20
  split-seed pairs). No significant difference elsewhere. It also beats the same-equations version directly (about +2.6, interval +0.8 to +5.3; this
  comparison was added after seeing the scores).
- **False day hint:** the shortcut problem shows up here too. Real data falls to 62.1. The generator repairs it (+24), but
  simply subtracting each day's clean-air reading does as well (88.6), so the generator adds nothing beyond that.

## Why the original version failed

In the wind tunnel, moving a run to another place multiplies the gas response. Here the "place" is humidity, which moves the
sensors even when there is no gas. A multiplier cannot describe that; an added shift can. The check without a classifier agrees:
when predicting the sensor response of a missing CO x humidity pair, the average error is 0.156 if runs are left unmoved, **0.186 with
the original equations (worse)** and **0.113 with the additive version (better)**.

The plausibility filter is not the cause. It dropped about half of the original version's runs, but with the filter off
the scores are nearly the same (93.8 and 97.0; also added after seeing the scores).

## What can be claimed

- Supported: building unseen condition pairs from shared effects also helps on a second dataset, **if the way the condition acts on
  the sensor is modelled correctly**.
- Not supported: "the generator works unchanged on other sensors", or any outside confirmation of gas naming or heater-voltage transfer.
- Limits: 100 distinct mixtures, only 10 of them clean; one gas; 17 days; simple methods already score above 93, so there is little room to gain.
  The additive version was later run on the wind-tunnel data: see `../c3a_additive_test/RESULTS.md`.

## Files

`PLAN.md` (fixed before scoring), `code/` (`extract.py`, `run_eval.py`, `summarize.py`, `posthoc.py`), `results/` (all scores, tests and splits).
Rerun: `extract.py CSV_DIR runs.npz`, `run_eval.py runs.npz results` (about 5 minutes on 4 cores), `summarize.py results`.
Data: Burgués, Jiménez-Soto and Marco (2018), Analytica Chimica Acta 1013, 13-25; https://archive.ics.uci.edu/dataset/487
