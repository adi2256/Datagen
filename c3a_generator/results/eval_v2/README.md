# Static C3A evaluation v2: date-misleading splits, 5 seeds

Run on 13 Dec 2026 with `experiments/run_eval_v2.py` and `experiments/summarise_eval_v2.py`.
Splits come from `c3a/splits.py`. There are 495 rows: 11 splits × 9 arms × 5 seeds (0–4).
The classifier is a random forest (300 trees, min_samples_leaf=2) on `c3a/features.py`. Each real run gets 2 synthetic runs. The generator is refit on each split's training runs only.

## Splits and how much the date shortcut helps

`shortcut_diagnostics.csv`: "date oracle" = predict a test run's gas from the training session recorded closest in time.

| Split group | Date-oracle accuracy | What it tests |
| --- | --- | --- |
| lolo (6 splits, one distance held out) | 60–80 % | Unseen distance. The shortcut still helps here |
| timeblock (30 May–13 Jun 2011) | 44 % | Unseen dates. The shortcut partly helps |
| misleading (4 splits) | 6–21 % | Each held-out session's nearest training session is a different gas. The shortcut misleads |

Dennler et al.'s own drift-clean subset uses methanol, ethylene and butanol (board 3, L4), so it does not cover our five gases. The misleading splits stand in for it.

## Results (macro-F1 %, mean over 5 seeds, 95 % CI over seeds; `summary.csv`)

| Training setup | lolo | timeblock | misleading |
| --- | --- | --- | --- |
| real only, baseline features (shortcut only) | 77.1 | 71.5 | 66.7 |
| real only, all features | 94.5 | 96.3 | 86.5 |
| real + conventional aug | 93.8 | 96.0 | 85.7 |
| real + C3A drift swap | **95.1** (95.0–95.2) | 94.8 | 89.8 (89.5–90.0) |
| real + C3A drift + ventilation swap | 94.9 | 92.2 | 88.4 |
| real + C3A ventilation swap | 90.6 | 88.5 | 82.9 |
| real only, response features (offset-subtracted) | 93.9 | 95.5 | 91.7 (91.5–91.9) |
| real + conventional aug, response features | 94.6 | 95.2 | **92.7** (92.5–92.8) |
| real + C3A drift swap, response features | 94.9 | 93.7 | 89.6 |

Paired gains (same seeds) on the misleading splits:
- C3A drift swap vs real only: **+3.3** (CI +2.7 to +3.8). It is +11.6 on misleading-1, +2.0 on misleading-3, level on misleading-2 and −0.7 on misleading-4.
- Response features vs real only: **+5.2** (CI +4.6 to +5.7).
- C3A drift swap on response features vs response features alone: **−2.1** (CI −2.3 to −2.0).

The CIs only cover seed-to-seed randomness (forest and generator). They do not cover the choice of split. Per-split means are in `per_split.csv`. The largest per-split seed SD is 1.5 points.

## What it means

1. The shortcut is real and misleads. Given only the clean-air baseline, a classifier scores 67 % on the misleading splits, against 33 % chance for 3 test gases. With all features, a classifier drops from about 95 % on lolo to 86.5 % on the misleading splits.
2. C3A drift-swap counterfactuals do reduce shortcut learning. On the misleading splits they gain 3.3 points over training on the same features without augmentation.
3. But simply removing the baseline helps more. Subtracting each run's pre-release level (response-only features, Dennler's recommendation) gains 5.2 points. Adding the current C3A runs on top of that hurts by 2.1 points. For this feature-based classifier, today's static generator mostly teaches "ignore the baseline", which offset subtraction does directly. Its synthetic gas responses add some distortion.
4. Ventilation and distance swapping hurts everywhere (−3.6 to −7.8). That part of the generator is not yet realistic.

## Implications for the build

- Every C3A arm (adaptive, GAN, CNN) should be compared against **response-feature / offset-subtracted real data**, not only raw real data. That is the bar to beat.
- For C3A to add value beyond offset subtraction, the counterfactuals must change the response itself, not only the baseline. Candidates: sensitivity drift (response gain and speed changing with sensor age), concentration and distance, and humidity. These are exactly what the current generator models weakly.
- A raw-sequence 1D CNN cannot "drop the baseline features" unless its input is offset-subtracted. So the CNN thread should test raw vs offset-subtracted input, with and without C3A.

## Combined with the GAN arm (13 Dec, later)

`results_long_all_arms.csv` / `summary_all_arms.csv` add the GAN thread's rows (gan_arm/results/). These cover seeds 0–2 on timeblock and misleading and seed 0 on lolo, so their CIs are wider. On the misleading splits, the routed cGAN with date adversary scores 91.8 on full features and 91.6 on response features. Plain cGAN scores 89.4 on full features and 91.5 on response features. That matches the response-features baseline (91.7) but does not beat conventional aug on response features (92.7).
