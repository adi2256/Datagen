# C3A: synthetic gas-sensor data for hazardous gas detection on small IoT devices

This is a student research project. It asks one question: **can made-up (synthetic) sensor data help a small,
cheap gas detector work better in conditions it never saw during training?**

The detector has to tell apart clean air and five hazardous gases (carbon monoxide, ammonia, methane, benzene,
toluene) using one board of 8 low-cost metal-oxide gas sensors. The end target is an ESP32 microcontroller.

![Scores of each method on each kind of test](report/figures/fig_r2_results.png)

## The problem in plain words

- **Real sensor data is expensive.** Every recording needs a gas, a lab and hours of time, so datasets are small.
- **Sensors drift.** Their readings slowly change over weeks, even in clean air.
- **The public dataset has a hidden shortcut.** In the dataset used here, each gas was recorded in its own few days.
  A model can learn *when* a recording was made (from the drift) instead of *which gas* it smells. It then looks
  very accurate in testing but would fail in the real world. This was first shown by Dennler et al. (2022,
  [arXiv 2108.08793](https://arxiv.org/abs/2108.08793)), and this project reproduces it: a model that sees only the
  clean air *before* any gas is released still "names the gas" 97 % of the time.

## The idea: C3A

C3A stands for **condition-aware, counterfactual, adaptive augmentation**.

- **Condition-aware:** each synthetic recording is built for a chosen gas, fan speed, distance from the source,
  heater voltage and sensor drift state.
- **Counterfactual:** "what would this gas look like on another day, at another distance or another heater voltage?"
  The current generator (`resp_v`) models the size of each sensor's response as three factors multiplied together:
  how strongly the gas moves that sensor, how much gas reaches the board at that fan speed and distance (shared by all
  gases), and how sensitive the sensor was that day. Because the factors are shared, it can build a gas at a
  condition never recorded for that gas.
- **Adaptive:** the detector's own mistakes decide which conditions to generate more of. (Tested; it did not help.)

Every synthetic run passes plausibility checks (value ranges, jump sizes, sensor agreement) before it is used.

## What is in this repository

| Folder | What it is |
|---|---|
| [`c3a_generator/c3a`](c3a_generator/c3a) | The first generator (swaps the drift state), plausibility checks, features and the original splits. |
| [`c3a_generator/response_arm`](c3a_generator/response_arm) | **The current generator (`resp_v`)**, which models the gas response itself. |
| [`c3a_eval`](c3a_eval) | One shared test bench: 19 methods x 19 test splits x 5 seeds, with confidence intervals. Plain summary: [`RESULTS.md`](c3a_eval/RESULTS.md). |
| [`c3a_external_uci487`](c3a_external_uci487) | Check on a second, outside dataset (UCI 487, carbon monoxide in humid air). |
| [`c3a_additive_test`](c3a_additive_test) | Check whether the version that worked on outside data also works on the wind tunnel data. |
| [`c3a_generator/gan_arm`](c3a_generator/gan_arm) | Comparison: a conditional GAN (a neural-network generator). |
| [`c3a_generator/adaptive`](c3a_generator/adaptive) | The adaptive loop, where the detector's errors guide what gets generated. |
| [`c3a_generator/home_activity_v0`](c3a_generator/home_activity_v0) | An early first try on a different UCI gas dataset (home activity). |
| [`c3a_esp32`](c3a_esp32) | A tiny int8 neural network (1,686 parameters) for the ESP32, exported to C, with an Arduino sketch and a host-side test. |
| [`report`](report) | Review 2 report (PDF) and slides, plus the earlier progress report. |

Each folder has its own README or RESULTS file with full details.

## Main results (honest version)

Scores are macro-F1 (0 to 100, higher is better), mean of 5 seeds, on the wind tunnel data. Each column is a kind
of test where something was kept out of training:

| Training data | Date points to the wrong gas | Unseen gas x heater voltage | Unseen gas x fan speed | Unseen 2 weeks | Unseen distance |
|---|---|---|---|---|---|
| Real data only | 86.5 | 79.3 | **93.8** | 96.3 | 94.5 |
| Best simple method (clean air subtracted + ordinary augmentation) | 92.7 | 69.3 | 84.3 | 95.2 | 94.6 |
| First C3A generator (drift swap only) | 89.8 | 60.9 | 82.8 | 94.8 | 95.1 |
| Conditional GAN, drift and gas kept apart | 91.7 | 74.3 | 90.0 | 96.5 | 93.8 |
| **Current C3A generator (`resp_v`)** | **94.4** | **92.4** | 88.2 | **98.1** | **95.7** |

What this means:

- The current generator is best on **four of the five** kinds of test. Against the best simple method it gains +1.7
  where the date misleads, +23.1 on unseen gas x heater-voltage pairs, +2.9 on the unseen weeks and +1.2 on unseen
  distances (all significant after correcting for many comparisons).
- It is **not** best everywhere: on gas x fan-speed pairs never seen in training, plain real data (93.8) beats it (88.2).
- Letting the detector steer generation (adaptive C3A) never beat the plain generator.
- **Outside data (UCI 487):** with the same equations the generator gave no gain. A version where humidity *adds* a
  shift instead of multiplying the response gained +2.8 on the main test. On the wind tunnel data that additive
  version was about 1 point worse than `resp_v` on two test types, so **no single generator is best on both datasets**.
  The supported claim is narrower: the method carries over when the way each condition acts on the sensor is modelled
  to suit that sensor.
- The ESP32 detector (built before `resp_v`) uses clean-air-subtracted inputs plus synthetic clean air, and cuts false
  alarms before gas release from 5.4 % to 0.5 % of runs. No board was available: model size comes from a real ESP32
  build, but speed is an estimate.

## Data

The code uses the UCI dataset
[Gas sensor arrays in open sampling settings](https://archive.ics.uci.edu/dataset/251/gas+sensor+arrays+in+open+sampling+settings)
(Vergara et al., CC BY 4.0). It is **not included** here because it is 8.4 GB zipped. To rebuild the compact file the code expects:

```bash
pip install -r requirements.txt
# download the zip from the UCI page above, then:
python c3a_generator/adapters/extract_windtunnel.py WTD_upload.zip c3a_generator/data/wt5_board5.npz \
    --board 5 --voltage 400 450 500 550 600 \
    --gases CO_4000 Ammonia_10000 Methane_1000 Benzene_200 Toluene_200
```

Trained GAN checkpoints are left out (the GAN scripts retrain them). The outside-data check uses
[UCI 487](https://archive.ics.uci.edu/dataset/487) (Burgués et al. 2018, CC BY 4.0); its compact extracted file is included in
`c3a_external_uci487/results/uci487_runs.npz`.

## Reproducing the results

Checked on 22 Dec 2026 from a fresh clone of this repository (Python 3.13, scikit-learn 1.10, 4 CPU cores):

- **Outside data (UCI 487):** `python c3a_external_uci487/code/run_eval.py c3a_external_uci487/results/uci487_runs.npz OUT`
  (about 10 minutes), then `summarize.py OUT`. All 780 scores matched the saved ones exactly.
- **Wind tunnel, main tests:** real data only, the best simple method and `resp_v`, on the 4 "date points to the wrong
  gas" splits and the 5 "unseen gas x heater voltage" splits, 5 seeds each (315 scores, about 45 minutes):

  ```bash
  python c3a_eval/experiments/run_eval.py c3a_generator/data/wt5_board5.npz OUT --part check \
      --splits misleading-1 misleading-2 misleading-3 misleading-4 \
      --arms real conventional plugin:resp_v --threads 1
  ```

  All 315 scores matched the saved ones exactly (for example 94.4 / 92.7 / 86.5 on the date-misleading tests, and
  92.4 / 69.3 / 79.3 on unseen gas x voltage). Each worker needs about 3.5 GB of memory.

The other test types (fan speed, time block, distance) and the GAN arms were not rerun.

## Status

Research project for a university review (December 2026). Main results come from one sensor board of one dataset,
with a random-forest classifier on run-level features, and the 19 test splits were also used while developing the
generator. Treat them as early evidence, not a final claim.

## License

Code: MIT (see [LICENSE](LICENSE)). Datasets: CC BY 4.0, owned by their authors; cite Vergara et al. (UCI 251) and Burgués et al. (UCI 487) if you use them.
