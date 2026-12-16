# Conditional GAN arm: results (13 Dec 2026)

Same splits (`c3a/splits.py`), features (`c3a/features.py`) and RF (300 trees, min_samples_leaf=2,
random_state=seed) as `results/eval_v2`. K=2 synthetic runs per real run. Failures of the C3A
plausibility checks are dropped. One GAN is trained per split and seed, on that split's training runs only,
for 2000 steps.

**Seeds:** 0–2 on timeblock and misleading-1..4, and seed 0 only on lolo-L1..L6. That is 42 GANs on 4 CPU cores.
The static arms below are the eval_v2 rows **restricted to the same seeds**, so the comparison is paired.
"±" is the SD over seeds of the per-seed group mean. It is 0 for lolo because there is only one seed.

Rows in eval_v2 format: `results_long_gan_full.csv`, `results_long_gan_response.csv`.
They are not appended to `results/eval_v2/results_long.csv`; concatenate them yourself.

## Macro-F1 (%)

| Training setup | lolo (1 seed) | timeblock | misleading |
|---|---|---|---|
| real only | 93.9 | 96.4 ± 0.8 | 86.5 ± 0.5 |
| real + C3A drift swap (static) | **95.1** | 94.8 ± 0.5 | 89.7 ± 0.2 |
| real + cGAN plain | 92.9 | 93.6 ± 3.9 | 89.4 ± 1.4 |
| real + cGAN routed + date-confound adversary | 93.7 | **96.7 ± 0.3** | 91.8 ± 0.5 |
| real only, response features | 94.0 | 95.6 ± 0.2 | 91.6 ± 0.1 |
| real + conventional aug, response features | 94.6 | 95.2 ± 0.3 | **92.6 ± 0.1** |
| real + cGAN plain, response features | 93.2 | 92.6 ± 6.0 | 91.5 ± 0.2 |
| real + cGAN routed, response features | 92.8 | 95.6 ± 1.7 | 91.6 ± 1.0 |

Per-split misleading results (routed, full features, seeds 0–2): m1 88.0, m2 92.0, m3 87.4, m4 99.7.

## Synthetic data quality (mean over splits and seeds)

| Generator | Plausibility pass rate | Gas named from clean-air baseline only (F1; chance 20) |
|---|---|---|
| real training runs | 94 (calibration) | 97.8 |
| C3A drift swap (static) | 81 | 25.9 |
| cGAN plain | 61–70 | 98.0 |
| cGAN routed + adversary | 77–79 | 28 |

## What it shows

1. **The plain conditional GAN does not break the date shortcut.** It ignores the recording-day condition and
   reproduces each gas's own session baseline (leak 98 %, same as real data). It is also the least stable arm:
   its timeblock SD is 3.9 points (6.0 on response features), against 0.3 to 0.8 for the other arms.
2. **Routing the conditions does break it.** In the routed GAN, the gas label cannot reach the clean-air part
   of the run. On full features it gives the best timeblock score, and on misleading it is +5.3 over real-only
   and +2.1 over static C3A. An adversary alone, without routing, still left 88 % leak in a test fold.
3. **But it does not beat simply dropping the shortcut features.** On misleading, routed GAN 91.8 ≈ response
   features alone 91.6 < conventional aug on response features 92.6. With response features, the GAN adds
   nothing (91.6). So most of its gain is the same thing as removing the baseline cue. The GAN does not add
   new, useful response diversity.
4. **lolo (unseen distance):** routed GAN 93.7 is below static C3A 95.1, from one seed only. The GAN cannot
   generate an unseen location, the same limit as the static generator.
5. **Realism caveats.** The routed GAN's baselines follow the requested day only weakly (R² ≈ 0.05 on S2–S8 in a
   test fold), so its drift realism is lower than C3A's, which uses real donor runs. With 3000 steps a test fold passed 99.7 % of checks,
   above the 94 % of real runs, which suggests the runs vary too little. In the full evaluation, at 2000 steps, 77–79 % passed.
   About 8,700 runs and a CPU budget limit how far this could be tuned.

**For the proposal:** the GAN is a fair neural comparison arm, and it supports the main claim that the gain
comes from breaking the gas–date link, not from more data. The plain cGAN fails, and the routed one helps on date-misleading splits.
It should not be presented as better than the simpler baselines: response features with conventional augmentation are still the bar.
