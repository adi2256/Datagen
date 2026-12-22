# Outside-data test on UCI 487: plan, fixed before any score was computed (22 Dec 2026)

**Question.** Does the gas-response generator (`resp_v`), built on the UCI 251 wind tunnel, also help on
a dataset it was not designed on?

**Data.** UCI 487: 13 recording days (30 Sep to 17 Oct 2016), about 100 mixtures of 15 minutes a day, 10 carbon
monoxide (CO) levels from 0 to 20 ppm, random humidity 15 to 75 %, 14 sensors whose heater is cycled
between hot and cold. Only one gas, so naming gases cannot be tested. The trained model cannot be
reused either (different sensors); the same **method** is refitted.

**Task.** Name the CO class of each mixture: clean (0 ppm), low (2.2 to 8.9 ppm), high (11.1 to 20 ppm).
The cut falls at the 9 ppm eight-hour limit of the US air-quality standard. Score: macro-F1.

**One run** = one 15-minute mixture. Features: mean log resistance over the last 5 minutes (gas has
settled) for 14 sensors x 8 time bins since the heater switched on = 112 numbers. Clean-air
baseline = the same numbers from the 15-minute cleaning period that opens each day (never used as a run).
"Response" features = run minus that baseline. "Full" features = baseline and response together.

**How the generator's parts map**

| wind tunnel | here |
|---|---|
| gas, strength `m` | CO level (10 levels) |
| fan speed and distance, `c` (shared by all gases) | humidity, six 10-point bins (shared by all CO levels) |
| recording session, `h` (shrunk x0.5) | recording day |
| heater voltage as a separate condition | none: every run contains the whole heater cycle, so the "volt" step **cannot be tested** |
| drift / where / state / conv steps | baseline from another day / move to another humidity / other day's sensitivity / size x0.8-1.2 and noise |

Two versions, both reported:
- `resp (same equations)`: log size of the response = m + c + h, exactly as in `c3a_resp`. **This is the test.**
- `resp (additive)`: m + c + h fitted on the response itself (already a log resistance ratio), so clean-air runs can react to humidity.
  Reason: here the "place" (humidity) moves the sensors even with no gas, which the original equations do not allow.

**What the data turned out to look like (seen before any score).** The README says humidity is random and the order is
random. In fact the **same 100 mixtures were run in the same order on all 13 days**. So a new day alone is not a new
condition: every mixture would already be in training. There are 100 distinct conditions, not 1300, and only
10 clean ones (1 of them dry). Therefore every family below also keeps whole mixtures out of training, humidity bands
are set per mixture (its median over days), and the bootstrap resamples both days and mixtures.
Day 11 of 13 (13 Oct) ran about 5 to 14 points more humid than the others; it is kept.

**Test families** (13 splits, 5 seeds each). Humidity bands: dry below 35 %, middle 35 to 55 %, humid above 55 %.
1. `combo` (6 possible patterns minus those holding out clean x dry, which is a single mixture = 4), **primary**: each CO
   class is missing one humidity band in training (a different band per class); tested on the missing pairs.
2. `daytied` (3): in training every day holds only one CO class, so the day gives the answer away. Tested on the other
   classes of the same days, where the day misleads, using mixtures not seen in training (half the mixtures of each
   class train, half test). Mirrors the wind-tunnel date shortcut.
3. `newdays` (3): train on 3 days in a row with half the mixtures; test on all other days with the other half.
4. `newrh` (3): train on two humidity bands, test on the third. The generator cannot make unseen humidity, so little gain is expected.

**Methods.** Real only; real + conventional (size x0.8-1.2, noise; a time shift means nothing on settled
data); the two versions above; ablation `where only` for each. All with full and response features. 2 synthetic runs per
real run, plausibility checks (range, sensor pattern) fitted on training runs, random forest of 300 trees, leaf size 2, as in `c3a_eval`.

**Decision rule.** `resp (same equations)`, full features, against real + conventional, response features (the
same comparison as the headline result). "Holds up" = significantly better on `combo` (paired bootstrap over days, mixtures
and seeds; Holm-corrected) and not significantly worse on any other family. "Partly" = better on
some, worse on others or only the additive version works. Otherwise "does not hold up". Also shown against real only,
because the bar must not be a weak one.

**Second check, no classifier.** On `combo`, predict the average sensor response in the missing pairs and compare the error
with leaving the runs unmoved.
