# C3A adaptive: detector-guided counterfactual augmentation

The "A" in C3A. The detector's own errors or uncertainty decide which condition combinations the
static generator (`../c3a`) makes next, then the detector is retrained. Shared code in `../c3a`
is used as-is and not modified.

## How the loop works (`c3a_adaptive/loop.py`)

A condition cell is (gas, fan, distance, heater V, drift donor gas). The donor gas stands for the
recording period whose baseline/drift state the synthetic run inherits (each gas was recorded in
its own sessions). Donors are always from a session of a different gas, as in static C3A.

1. Round 0 spends 25 % of the budget uniformly over cells.
2. Each later round (3 more): retrain the detector on real + accepted synthetic runs, score cells,
   allocate the round's budget `w_c = 0.2/|C| + 0.8 * s_c / sum(s)`, generate, drop runs that fail
   the plausibility checks.
3. Cell scores `s_c` (acquisition):
   - `error`: fresh probe counterfactuals per cell, `1 - p(intended gas)`, shrunk to the (gas, donor gas) mean
   - `entropy`: same probes, predictive entropy (label-free uncertainty)
   - `confusion`: errors on REAL training runs under inner leave-sessions-out folds:
     per-condition error rate + share of runs of gas g predicted as the donor gas. This sends
     budget to "gas g on the baseline of the gas it is mistaken for" (e.g. Toluene on a Benzene-period baseline).
   - `random`: same loop, uniform cells (control)
4. The budget equals static C3A (2 generated runs per real training run), so arms differ only in
   *where* the runs go. Everything happens inside the training fold.

## Evaluation

Shared splits `c3a.splits.get_splits` (6 leave-one-distance-out, time block, 4 "date shortcut
misleads" splits that hold out whole sessions so each test session's nearest-in-time training
session is a different gas). Seeds 0-4 feed RF `random_state`, `counterfactual_batch` and
`conventional_batch`, as in `results/eval_v2`. Random forest, 300 trees, 43 features
(`full`) or the offset-subtracted `response` set. Our real-only and static C3A numbers match eval_v2
(misleading: 86.5 and 89.9 here vs 86.5 and 89.8 there).

## Results (macro-F1 %, mean over 5 seeds, 95 % CI over seeds; `results/summary.csv`)

| arm | leave-distance-out (6) | time block | date-misleading (4) |
|---|---|---|---|
| real only | 94.5 ± 0.5 | 96.3 ± 0.7 | 86.5 ± 0.4 |
| + conventional aug | 93.7 ± 0.6 | 95.8 ± 0.4 | 85.7 ± 0.2 |
| + static C3A (drift) | **95.2 ± 0.2** | 94.4 ± 0.4 | 89.9 ± 0.2 |
| + adaptive C3A, random cells (control) | 94.9 ± 0.2 | 95.0 ± 0.3 | 89.6 ± 0.4 |
| + adaptive C3A, error | 94.8 ± 0.4 | 94.3 ± 0.5 | 89.6 ± 0.4 |
| + adaptive C3A, entropy | 95.0 ± 0.3 | 94.8 ± 0.6 | 89.5 ± 0.3 |
| + adaptive C3A, confusion | 94.7 ± 0.3 | 94.2 ± 0.5 | 89.9 ± 0.6 |
| real only [response features] | | | 91.7 ± 0.2 |
| + conventional aug [response features] | | | **92.6 ± 0.1** |
| + static C3A [response features] | | | 89.8 ± 0.3 |
| + adaptive C3A, error [response features] | | | 89.6 ± 0.3 |
| + adaptive C3A, confusion [response features] | | | 90.0 ± 0.7 |

Per split, the confusion-guided loop gives the best C3A result on the hardest split
(misleading-1: 87.9 vs static 85.1, real 73.1) but loses on misleading-2/3, so the 4-split mean
is a tie with static C3A (+0.1, CI ±0.8).

What this says:

- **Adaptivity does not beat static C3A** at a matched budget. All guided variants are within about
  0.5 of static on every split group, never above it beyond noise; error-guided is slightly worse on the misleading splits
  (-0.3, p = 0.05). The random-cells control behaves the same, so the allocation policy is not what
  limits performance.
- **Why**: the detector already classifies the counterfactuals well (probe error 4-6 %), while the
  test errors are on real runs from unseen sessions (Benzene/Toluene confusion). Probe-based
  uncertainty points at the wrong thing. The confusion signal does find the real failure
  (`fig_adaptive_allocation.png`: Toluene-on-Benzene-baseline gets 2.9x the uniform share, Ammonia and
  Methane about 0.5x), but more such runs do not fix Toluene/Benzene (per-class F1 Toluene 80.8 vs
  static 79.8; Benzene 77.9 vs 79.4).
- **The bar is response features, and C3A does not reach it.** Removing the baseline offset
  (91.7) or adding conventional jitter on response features (92.6) beats every C3A arm on the
  misleading splits. On response features C3A runs *hurt* (89.8 vs 91.7 real-only), so the problem
  is the generated gas responses themselves (re-sampled fingerprint, donor residuals), not where
  they are placed. That is the next thing to fix before adaptivity can matter.
- Static C3A keeps its gain over real-only with full features (+3.3 misleading, +0.7 distance)
  but is -1.9 on the time block, as before.

## Files

- `c3a_adaptive/loop.py` adaptive loop, `splits.py` (uses shared `c3a.splits`), `safe.py`
  plausibility-check wrapper (guards the now-fixed all-saturated crash)
- `experiments/run_adaptive.py` runner (resumable; `--features response`, `--arms`, `--splits`)
- `experiments/summarize.py` tables and figures
- `results/summary.csv`, `results_table.md` (per split, with sd), `results_all.csv` (every split x seed x arm),
  `per_class_misleading.csv`, `adaptive_allocation_all.csv`, `allocation_ratio_misleading.csv`,
  `fig_adaptive_comparison.png`, `fig_adaptive_allocation.png`, `parts/*/adaptive_history.jsonl` (per-round logs)

## Reproduce

About 5.5 min per split x seed for the 6 main arms on one core; each process needs ~3.5 GB RAM.
```
python adaptive/experiments/run_adaptive.py data/wt5_board5.npz adaptive/results/parts/main --seeds 0 1 2 3 4
python adaptive/experiments/run_adaptive.py data/wt5_board5.npz adaptive/results/parts/conf \
    --seeds 0 1 2 3 4 --arms "real + adaptive C3A (confusion)"
python adaptive/experiments/run_adaptive.py data/wt5_board5.npz adaptive/results/parts/resp --features response \
    --seeds 0 1 2 3 4 --splits misleading-1 misleading-2 misleading-3 misleading-4 \
    --arms "real only" "real + conventional aug" "real + static C3A (drift)" "real + adaptive C3A (error)" "real + adaptive C3A (confusion)"
python adaptive/experiments/summarize.py adaptive/results
```
