# C3A: synthetic gas-sensor data for hazardous gas detection on small IoT devices

This is a student research project. It asks one question: **can made-up (synthetic) sensor data help a small,
cheap gas detector work better in conditions it never saw during training?**

The detector has to tell apart clean air and five hazardous gases (carbon monoxide, ammonia, methane, benzene,
toluene) using one board of 8 low-cost metal-oxide gas sensors. The end target is an ESP32 microcontroller.

![Real vs synthetic sensor runs](report/figures/fig_counterfactual.png)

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
- **Counterfactual:** "what would this exact gas recording look like if it had been made on a different day?"
  The generator takes the gas response from one real recording and the drift/background from another recording of a
  *different* gas. That breaks the link between gas and date, so the model can no longer cheat.
- **Adaptive:** the detector's own mistakes decide which conditions to generate more of.

Every synthetic run passes plausibility checks (value ranges, jump sizes, sensor agreement) before it is used.

## What is in this repository

| Folder | What it is |
|---|---|
| [`c3a_generator/c3a`](c3a_generator/c3a) | The generator: splits real runs into baseline, gas response and noise, then recombines them. Plus plausibility checks, features and test splits. |
| [`c3a_generator/experiments`](c3a_generator/experiments) | Experiments comparing real-only, ordinary augmentation and C3A. |
| [`c3a_generator/gan_arm`](c3a_generator/gan_arm) | A comparison: a conditional GAN (a neural-network generator) instead of the C3A generator. |
| [`c3a_generator/adaptive`](c3a_generator/adaptive) | The adaptive loop, where the detector's errors guide what gets generated. |
| [`c3a_generator/home_activity_v0`](c3a_generator/home_activity_v0) | An early first try on a different UCI gas dataset (home activity). |
| [`c3a_esp32`](c3a_esp32) | A tiny int8 neural network (1,686 parameters) for the ESP32, exported to C, with an Arduino sketch and a host-side test. |
| [`report`](report) | Progress report (PDF) and slides. |

Each folder has its own README with full details and result tables.

## Main results so far (honest version)

Scores are macro-F1 in %, averaged over several random seeds. "Date-misleading" tests are built so the
recording-date shortcut points to the *wrong* gas, which is the test that matters most.

| Training data | New distance (leave one out) | Date-misleading test |
|---|---|---|
| Real data only | 94.5 | 86.5 |
| Real + ordinary augmentation (noise, scaling) | 93.7 | 85.7 |
| **Real + C3A counterfactuals** | **95.2** | **89.9** |
| Real + adaptive C3A | 94.7 – 95.0 | 89.5 – 89.9 |
| Real + conditional GAN (with a date-confound penalty) | 93.7 | 91.8 |

What this means:

- C3A counterfactuals help when the date shortcut would mislead the model (+3.4 points) and on unseen distances.
- Letting the detector steer generation (adaptive) did **not** beat plain C3A at the same data budget.
- Simply removing the absolute baseline from the inputs ("response features") is a strong, simple fix too
  (about 92 % on the misleading test). The ESP32 detector uses that, plus synthetic clean air, and cuts false
  alarms before gas release from 5.4 % to 0.5 % of runs.
- No ESP32 board was available: model size comes from a real ESP32 build, but speed is an estimate.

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

Trained GAN checkpoints are also left out; the GAN
scripts retrain them.

## Status

Work in progress for a university research review (December 2026). Results come from one sensor board of one
dataset and a random-forest or small MLP classifier, so treat them as early evidence, not a final claim.

## License

Code: MIT (see [LICENSE](LICENSE)). Dataset: CC BY 4.0, owned by its authors; cite Vergara et al. if you use it.
