# Does one generator work on both datasets? (22 Dec 2026)

**Short answer: no, not by the rule set before scoring.** The additive generator, which helped on UCI 487, is slightly but clearly
worse than the original (`resp_v`) on two of the five wind tunnel test groups. It also does not repair the fan-speed weakness.
It does still beat the simple methods on the main tests of both datasets.

## What was compared

The original multiplies a sensor's response when conditions change. The additive version adds a shift instead. Nothing
else differs: with the change switched off, the code gives exactly the runs of `resp_v`. Same harness, 19 splits, 5 seeds.
This machine reproduced a stored set of `resp_v` predictions exactly, so the stored scores of the other methods could be reused.

## Results (macro-F1, 0 to 100, higher is better; mean of 5 seeds)

| training data | date misleads | unseen gas x voltage | unseen gas x fan speed | unseen 2 weeks | unseen distance |
|---|---|---|---|---|---|
| real only | 86.5 | 79.3 | **93.8** | 96.3 | 94.5 |
| conventional, clean air subtracted (the bar) | 92.7 | 69.3 | 84.3 | 95.2 | 94.6 |
| original generator (`resp_v`) | **94.4** | **92.4** | 88.2 | **98.1** | **95.7** |
| **additive generator** | 93.5 | 91.9 | 90.5 | 95.7 | 94.7 |

Additive minus the others, in points [95 % interval], p corrected over the five groups:

| against | date misleads | gas x voltage | gas x fan speed | 2 weeks | distance |
|---|---|---|---|---|---|
| original | **-0.8** [-1.5, -0.2] p=.014 | -0.5 [-1.7, +0.6] p=.40 | **+2.3** [+0.6, +3.6] p=.028 | -2.4 [-5.4, -0.1] p=.071 | **-1.0** [-1.4, -0.7] p=.002 |
| the bar | **+0.9** [+0.2, +1.6] p=.014 | **+22.6** [+20.6, +24.5] p=.002 | **+6.2** [+2.0, +9.3] p=.006 | +0.5 [-2.9, +3.9] p=.81 | +0.2 [-0.2, +0.5] p=.81 |
| real only | **+7.0** p=.005 | **+12.6** p=.002 | **-3.4** [-5.7, -1.4] p=.002 | -0.6 p=.71 | +0.3 p=.68 |

## The two questions

1. **As good as the original here? No.** It is significantly worse on misleading dates and on unseen distances (about 1 point
   each). The voltage gain, the largest one, survives.
2. **Does it fix unseen gas and fan-speed pairs? No.** The average rises from 88.2 to 90.5, but plain real data still wins with
   93.8. The rise comes from one of the three splits (82.5 to 94.1); the other two get worse (89.3 to 85.9 and 92.8 to 91.4). On the
   runs where the recording date points to the wrong gas, it is worse than the original (78.4 against 82.6).

## A check without a classifier (added while the scores were being computed; not part of the rule)

Predicting the average sensor response of held-out condition pairs, error in log counts (lower is better):

| | gas x fan speed | gas x voltage | misleading |
|---|---|---|---|
| runs left unmoved | 0.099 | 0.100 | 0.103 |
| original | 0.075 | **0.092** | 0.084 |
| additive | **0.065** | 0.100 | **0.062** |

The additive version predicts average responses better in two of three groups, yet classifies worse on the misleading dates.
So a better average prediction does not by itself give a better classifier. Why is not established.

## What can be claimed

- Supported: the general method (build unseen condition pairs from shared effects) beats the simple bar on the main test of both
  datasets, with the form of the effect chosen for the sensor: multiplying in the wind tunnel, adding for humidity in UCI 487.
- Also true, but read off after the scores: the additive version alone beats the bar on the main tests of both datasets
  (+2.8 on UCI 487; +0.9 and +22.6 here), at a cost of about 1 point against the original in the wind tunnel.
- Not supported: "one generator is best on both", or any claim that generated data helps for a gas at an unseen fan speed. There,
  plain real data is better than either generator.
- Limits: the 19 splits were already used while developing the original, which favours it. Only one additive version was tried.
  "Unseen 2 weeks" is a single split.

## Files

`PLAN.md` (before scoring), `code/` (`c3a_add` generator, `verify.py`, `compare.py`, `realism.py`), `results/` (tables, rows, predictions).
Nothing in `c3a_generator/` or `c3a_eval/` was changed, and their tables do not include this arm.
Run: `run_eval.py wt5_board5.npz OUT --part P --splits S --arms plugin:additive --plugin DIR/code:c3a_add`, then `compare.py OUT results`
(needs `C3A_EVAL` set to the `c3a_eval` folder and the stored rows, splits and predictions copied into OUT).
