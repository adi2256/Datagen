# What the shared evaluation shows (plain-language summary)

Status: complete. 19 methods x 19 splits x 5 seeds (1,805 trained classifiers, 148 new GAN trainings).
Full tables: `results/results_table.md`. Method details: `README.md`.

## The question

C3A claims that counterfactual synthetic runs make a gas classifier robust to two things: the
**recording-date shortcut** (each gas was recorded in its own weeks, so the sensor's drift state gives
the gas away) and **condition combinations never seen in training**. To support the claim, C3A has to
beat the strongest simple method on tests where the shortcut cannot help. The strongest simple method
is conventional augmentation on offset-subtracted ("response") features: 92.7 F1 on the date-misleading
tests.

## Finding 1: no Dennler-style "drift-clean" subset exists for our gases

Dennler et al. (2022) kept gases recorded close together in time and checked that, after offset
subtraction, the clean-air signal could not name the gas. We ran the same check on our gases. Even in
the one period where CO, Ammonia and Toluene were recorded in alternation, the clean-air window names
the gas **95 %** of the time (chance is 33 %), at every distance. Matching runs on their clean-air
level did not help. The shortcut is not only slow drift. The sensors still carry traces of the gas from
the previous run. That makes the shortcut harder to remove, which strengthens the motivation for C3A.

So the "drift-clean" subset here is the **shortcut-conflicting** runs: test runs that a model trained
only on clean air gets wrong. On these runs the date points to the wrong gas, so only the real gas
response can give the right answer.

## Finding 2: the new gas-response generator (resp_v) is best on four of five test types

It is not best everywhere: on unseen gas x fan-speed pairs, plain real data (93.8) beats it (88.2).
(An earlier version of this heading said it "beats every baseline", which overstated it.)

Macro-F1 (%), mean of 5 seeds:

| method | date-misleading | unseen gas x heater voltage | unseen gas x fan | time block | unseen distance |
|---|---|---|---|---|---|
| real data only | 86.5 | 79.3 | 93.8 | 96.3 | 94.5 |
| real only, offset-subtracted | 91.7 | 75.1 | 82.0 | 95.5 | 93.9 |
| conventional aug, offset-subtracted (bar to beat) | 92.7 | 69.3 | 84.3 | 95.2 | 94.6 |
| static C3A (drift swap, old generator) | 89.8 | 60.9 | 82.8 | 94.8 | 95.1 |
| adaptive C3A (detector-guided) | 89.6-89.9 | 58.9-60.1 | 80.4-82.2 | 94.2-94.3 | 94.7-94.9 |
| cGAN plain | 89.6 | 70.1 | 92.8 | 92.6 | 92.3 |
| cGAN routed (drift and gas response kept apart) | 91.7 | 74.3 | 90.0 | 96.5 | 93.8 |
| **C3A gas-response generator with heater-voltage transfer (resp_v)** | **94.4** | **92.4** | **88.2** | **98.1** | **95.7** |

Paired against the bar to beat (same test runs, same seeds): resp_v gains **+1.7** on date-misleading
tests (better in 19 of 20 split-seed pairs), **+23.1** on unseen gas x voltage pairs (25 of 25), +2.9 on
the time block and +1.2 on unseen distances. All of these hold after the correction for comparing
many methods (Holm, p < 0.02). The +3.9 on unseen gas x fan pairs is in the right direction but not
significant after correction (p = 0.32).

On the shortcut-conflicting runs, resp_v reaches 84.6 (misleading), 87.8 (unseen gas x voltage) and
86.4 (unseen distance) balanced accuracy. The same model trained on real data only scores 55.9, 72.1 and
75.5. Against the bar to beat it gains +29.3 on unseen gas x voltage (p = 0.009) and +2.4 on unseen
distances (p = 0.04). On misleading the +2.4 is not significant after correction (p = 0.09).

## Finding 3: the old C3A arms fail on unseen combinations

Static and adaptive C3A only swap the drift state. On unseen gas x voltage pairs they lose 14 to 20
points against real data, because they reinforce "this gas never appears at this voltage". Adaptive
allocation never beat static C3A, which confirms the earlier result. What helped was modelling the gas
response itself (sensitivity, distance, voltage), not choosing where to generate.

## What this means for the novelty claim

- The defensible claim is now: **condition-aware counterfactual generation of the gas response
  (resp_v) beats raw and offset-subtracted real data, and conventional augmentation, on tests where the
  date shortcut misleads, on unseen gas x heater-voltage pairs, on the time block and on unseen
  distances.** The largest effect is on unseen heater voltages. It does **not** beat plain real data on
  unseen gas x fan-speed pairs (88.2 vs 93.8).
- Limits to state honestly: one sensor board, one dataset, a random-forest classifier on run-level
  features. Confidence intervals cover test-run sampling (correlated within a session) and seeds, not
  the choice of splits. Benzene and Toluene remain the hardest pair.
- Follow-up tests (22 Dec 2026): on outside data (UCI 487) the generator helped only in an additive form
  (`../c3a_external_uci487/RESULTS.md`), and that additive form did slightly worse than resp_v on the wind
  tunnel data (`../c3a_additive_test/RESULTS.md`). No single generator is best on both datasets.

## Finding 4: the GAN comparison arms do not reach the new generator

Against the same bar (conventional aug, offset-subtracted), the routed cGAN is level on date-misleading
tests (-1.0, p = 0.09), +5.0 on unseen gas x voltage (p = 0.009) and +5.7 on unseen gas x fan
(p = 0.07), and slightly worse on unseen distances. It beats the new generator on only one family,
unseen gas x fan (90.0 vs 88.2, full features). The plain cGAN is worse than the bar on date-misleading
tests (-3.1) and distances (-2.3), and on the shortcut-conflicting runs it scores 72.8 on
date-misleading tests: it copies the date shortcut instead of breaking it. Keeping drift and gas
response apart (routing) is what makes a GAN useful here, and the explicit gas-response model does
better still.
