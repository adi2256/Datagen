# C3A response arm: modelling how each gas moves each sensor

Built 21 Dec 2026. New code only; nothing in `../c3a/`, `../gan_arm/` or `../adaptive/` was changed.

## The problem it fixes

Earlier results showed that the old generator only taught the classifier one thing: "ignore the
clean-air level". Subtracting the clean-air level from every run (the **response features**) did
that better, and adding conventional augmentation on top was the best method so far (92.7 macro-F1
on the date-misleading splits). Every C3A arm, the GAN included, was below it. The old generator
copied each gas's response from a real run of that gas at the same place, so it could not show the
classifier anything new about the response itself.

## Words used here

- **Run**: one 260-second recording of the 8-sensor board while one gas is released.
- **Baseline / clean-air part**: what the sensors read before the gas arrives. It drifts from day to
  day, so it gives away the recording date. That date is the "shortcut" we want the classifier to ignore.
- **Response**: how much, and how fast, each sensor moves once the gas arrives (measured from the
  level just before release).
- **Session**: the 1.5 days in which one gas was recorded at one distance. Each session is one gas
  only, which is why the date gives the gas away.
- **Macro-F1**: the classification score, from 0 to 100. It is the F1 score (a balance of "how many
  alarms were right" and "how many gases were caught") averaged over gases, so a rare gas counts as
  much as a common one.
- **Seed**: the number that fixes the random choices. Running 5 seeds shows how much a result moves by chance.
- **95 % CI**: the range the true average very likely lies in, given the 5 seeds.
- **Ablation**: the same method with one part switched off, to see what that part contributes.

## How the generator works (`c3a_resp/`)

The size of each sensor's response is modelled as three factors multiplied together (added on a log scale):

| Factor | What it means | Shared by |
| --- | --- | --- |
| gas strength `m[gas, V]` | how strongly this gas moves each sensor at heater voltage V | one per gas |
| plume level `c[fan, loc, V]` | how much gas reaches the board at that fan speed and distance | **all gases** |
| sensor state `h[session, V]` | how sensitive each sensor was on that day (drift) | one per session |

Because the plume level is shared by all gases, the model can place a gas at a distance or fan
speed where that gas was never recorded, using what the other gases show about that place.

Each synthetic run starts from a real training run and applies four changes:

1. **drift**: clean-air part from a session of a different gas (the old C3A drift swap).
2. **where**: with probability 0.5, move the run to another fan speed and distance. Response size is
   rescaled by the plume-level ratio. The plume's time course comes from a real run at the new place.
3. **state**: change the sensor sensitivity to that of the donor day.
4. **conv**: the conventional tricks (overall size x0.8 to x1.2, time shift up to 5 s, small noise).

Then the 12-bit ADC ceiling is applied, and every run must pass the existing C3A plausibility checks
(80 to 89 % pass, real runs pass about 94 %).

```python
import sys; sys.path.insert(0, ".../c3a_generator/response_arm")
from c3a_resp import ARMS, fit_generator, augment
gen = fit_generator(runs_train, seed=0)          # about 20 s, training runs only
X, E, tags = augment(gen, k=2, seed=0)           # same format as c3a.counterfactual_batch
```

`ARMS` holds the main arm `resp` and the ablations `resp_where` (no sensor-state change),
`resp_state` (no change of place) and `resp_driftconv` (no response model at all). The project's
evaluation harness (`c3a_eval/` at the top of this repository) imports it from there.

## Results (11 shared splits x 5 seeds, `results/`)

The setup is the same as `results/eval_v2`: random forest with 300 trees, same features, and 2 synthetic
runs per real run. The `real` and `conv` rows reproduce eval_v2 exactly. Each number is the mean macro-F1
over 5 seeds. The gain is paired against "real + conventional, response features", with its 95 % CI over seeds.

| Training data | Date misleads (4 splits) | Unseen 2 weeks | Unseen distance (6 splits) |
| --- | --- | --- | --- |
| real only, response features | 91.7 | 95.5 | 93.9 |
| real + conventional, response features (**old best**) | 92.7 | 95.2 | 94.6 |
| old C3A drift swap (eval_v2) | 89.8 | 94.8 | 95.1 |
| routed GAN (gan_arm, 3 seeds) | 91.8 | 96.7 | 93.7 (1 seed) |
| **new generator, response features** | **94.2** (+1.6, CI +1.4 to +1.7) | **98.1** (+2.9, +2.5 to +3.3) | **95.6** (+1.0, +0.6 to +1.4) |
| **new generator, all features** | **94.5** (+1.8, +1.5 to +2.1) | **98.5** (+3.3, +2.9 to +3.7) | **95.7** (+1.1, +0.8 to +1.5) |

![results](results/fig_response_arm.png)

Ablations (response features): `resp_where` 94.7 / 98.7 / 95.4; `resp_state` 92.6 / 96.1 / 95.4;
`resp_driftconv` 92.6 / 96.5 / 95.1. Per split: `results/per_split.csv`.

What this shows:

1. **The new generator is the first C3A arm that beats the old best on all three split groups.** It
   also beats the old drift swap and the routed GAN. It is the first arm where adding synthetic runs to
   response features helps instead of hurting.
2. **Moving runs to other places ("where") gives almost all of the gain.** In the date-misleading
   splits, each held-out session is a gas at a distance never seen for that gas. The generator fills
   in that combination using the other gases. The biggest single gain is misleading-3: 85.5 to 89.7
   (91.3 with "where" alone).
3. **The sensor-state (day sensitivity) swap adds nothing on its own** (92.6 vs 92.7). It helps a
   little on unseen distances. With only about 30 sessions, sensitivity drift cannot be cleanly separated
   from gas-by-distance chemistry, so it is shrunk to half strength.

## Realism check: predicting a gas at a distance it was never recorded at

`experiments/realism_unseen_place.py` (`results/realism_unseen_place.csv`): for every held-out
session in the misleading splits, the generator moves the same gas's training runs to the held-out
distance. We compare the average response size with the real held-out runs. The naive guess is
the same runs, unmoved. The model is closer in 65 % of (fan, voltage) cells, with average error 0.070
against 0.077 log-counts. It is much better at far distances (L5, L6: error roughly halved), and worse
at L1 next to the source (e.g. Ammonia/L1), where the plume is patchy and sensors saturate.

## Update: heater-voltage transfer (arm `resp_v`, 21 Dec, later)

The evaluation thread's new **combo-gv** splits hold out gas x heater-voltage pairs. For example,
Ammonia might be seen at 500 to 600 V in training but tested at 400 and 450 V. Every earlier
generator lost there, because none of them could make a voltage it had not seen for that gas.
`resp_v` adds a fifth change:

5. **volt**: with probability 0.5, move the run to another heater voltage. The heater sets the
   sensor's temperature, which changes how each sensor reacts. The change in response size is the
   gas's own change if it was recorded at both voltages. Otherwise it is the average change seen in the
   other gases. The clean-air part and the plume time course come from real runs at the new voltage.

`extend_check_model(gen, m)` lets the C3A plausibility checks judge the new gas x voltage pairs. It
predicts the expected sensor pattern from the nearest recorded voltage. Without it, the checks drop those
runs. Pass rate: 80 % overall, 69 % for runs at never-recorded pairs.

Results, mean macro-F1 over 5 seeds on combo-gv-1..5 (`results/parts_v/`):

| Training data | Response features | All features |
| --- | --- | --- |
| real only | 75.1 | 79.3 |
| real + conventional | 69.3 | 77.4 |
| real + new generator `resp` (no voltage change) | 62.4 | 61.4 |
| **real + `resp_v`** | **92.0** | **92.3** |

`resp_v` is +12.7 to +13.0 points over the best baseline (real only), and the gain shows on all 5
splits: 96.5, 91.0, 97.2, 82.4, 93.0. On the old splits it matches `resp`, within noise: misleading
94.3, timeblock 97.8 (response features). lolo was not rerun for `resp_v`.
Why `resp` is worse than real data here: it makes more runs of every gas at the voltages that gas
already has. That strengthens the false rule "gas X never occurs at voltage V".

## Caveats

- The variants were picked after a one-seed look at these same splits. Only a few variants were
  tried, and none was tuned. The independent check is the evaluation thread's new held-out-combination
  splits and the drift-clean subset.
- Only `resp_v` changes heater voltage. The voltage effect is assumed to be shared by all gases
  (the average of the others). It worked well here, but it is checked on only 5 gases.
- Near-source (L1) responses are the least realistic part.
