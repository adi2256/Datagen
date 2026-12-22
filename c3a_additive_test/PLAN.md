# Does one generator work on both datasets? Plan, fixed before any score (22 Dec 2026)

**Question.** On UCI 487 the additive generator helped and the original did not. Is the additive version also as good
as the original (`resp_v`) on the wind tunnel data (UCI 251)?

**What changes.** One thing only: gas strength + plume level + sensor state (and the heater-voltage change) are fitted on the
response `a` itself and **added** to it, instead of being fitted on log(|a|) and multiplying it. Everything else in `resp_v` is
kept: the five steps, their probabilities, x0.5 shrinkage, random draws, 2 synthetic runs per real run, plausibility checks. The same
code with the change switched off must give exactly the runs of `resp_v`. No other version will be tried.

**Test.** Shared harness `c3a_eval`: 19 splits, 5 seeds, random forest, macro-F1; also the shortcut-conflicting runs.
Stored predictions of the other methods are reused, after checking that this machine reproduces them.

**Comparisons**, additive with full features against: `resp_v` full (main), real only full, conventional aug [response] (the bar).
Same two-stage bootstrap as `c3a_eval` (B = 2000). Holm correction over the five split families, per reference. Response-feature scores are also reported.

**Decision rule.**
- "One generator works on both" = additive is not significantly worse than `resp_v` on any family, and it still beats the bar
  significantly on `misleading` and `combo-gv` (the two headline gains).
- "Fixes the fan-speed weakness" = on `combo-gf`, significantly better than `resp_v` and not significantly worse than real only.
- Not significant does not mean equal, so the lower end of each interval against `resp_v` is reported too; "as good" needs it above -2 points.

**Caution.** These 19 splits were already used while `resp_v` was developed. That favours `resp_v`, not the additive version.
