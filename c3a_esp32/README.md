# C3A gas detector for the ESP32

A tiny int8 detector for clean air, CO, ammonia, methane, benzene and toluene from one 8-sensor MOX board
(UCI 251 wind tunnel, board 5). It is trained on real data and on real data augmented by conventional and C3A methods,
then exported as firmware-ready C (a TFLite Micro flatbuffer as a C array, plus an Arduino sketch).
No ESP32 hardware was available. Sizes come from a real ESP32 build, but **latency is an estimate**.

## What runs on the device

- The device samples 8 sensors at 2 Hz, takes log(ADC), and keeps a 10 s window. A clean-air reference is held on
  the device: the median at boot, then a slow update while the air is clean.
- From each window it computes 32 features, every one relative to that reference: mean, last value, slope and
  normalised fingerprint, per sensor (`esp32det/windows.py`, mirrored exactly in
  `firmware/c3a_detector/c3a_features.h`).
- **The model never sees the absolute baseline, the date or T/RH.** The absolute baseline encodes the recording
  session, which is the drift confound. So offset subtraction is built in.
- The model is an MLP, 32 → 32 → 16 → 6: 1,686 parameters and 1,632 MACs per inference. A 1D CNN on the raw window
  is also implemented (`esp32det/train.py`) but was not evaluated (see Limits).
- It runs once a second. The alarm fires when the same gas wins with p ≥ 0.6 three times in a row, and clears after
  5 clean results.

## Results (MLP, 3 seeds, shared splits from `c3a_generator/c3a/splits.py`)

Full tables: `results/results_table.md`. Raw per-seed rows: `results/results_raw.csv`. All values are %, except latency.

Leave one distance out (6 splits):

| training data | macro-F1 (6 classes) | clean windows called gas | runs with a false alarm before release | first alarm names the wrong gas | detection latency, median |
|---|---|---|---|---|---|
| real only | 92.9 ± 0.2 | 1.9 | 5.4 | 21.6 | 14.3 s |
| real + conventional aug | **93.8 ± 0.4** | 2.3 | 2.1 | 20.0 | 13.3 s |
| real + C3A drift counterfactuals | 91.9 ± 0.5 | 3.1 | 9.2 | 22.8 | 17.5 s |
| real + C3A counterfactuals + C3A clean air | 89.5 ± 0.3 | 4.1 | 1.2 | **13.6** | 17.8 s |
| **real + conventional aug + C3A clean air (deployed)** | 92.8 ± 0.2 | **2.0** | **0.5** | 17.7 | 14.4 s |

Date-misleading splits (4 splits; the nearest-in-time training session is always a different gas):

| training data | macro-F1 | clean windows called gas | runs with a false alarm before release | first alarm names the wrong gas | latency |
|---|---|---|---|---|---|
| real only | 93.9 ± 0.2 | 3.5 | 5.2 | 31.7 | 13.3 s |
| real + conventional aug | **94.8 ± 0.0** | 3.3 | 2.3 | 27.4 | 11.8 s |
| real + C3A drift counterfactuals | 91.4 ± 0.1 | 8.5 | 11.2 | 32.9 | 17.2 s |
| real + C3A counterfactuals + C3A clean air | 89.9 ± 0.3 | 9.8 | 3.1 | **21.4** | 16.8 s |
| **real + conventional aug + C3A clean air (deployed)** | 93.9 ± 0.1 | **2.5** | **0.8** | 22.3 | 13.6 s |

What this says:

- **The C3A drift counterfactuals do not help this detector; they cost 1 to 3 F1 points.** The detector already
  removes the baseline, and the baseline is the only thing the drift swap changes. So the swap adds no new
  information, only generator artefacts (2 Hz jumps, S4 range). That fits the other thread's finding that offset
  subtraction is the bigger lever. The drift-swap result for the random forest on absolute features does not carry
  over to an offset-relative edge model.
- **C3A clean-air traces are the useful C3A part for the device.** These are real drift donors with their gas
  response removed, giving 260 s clean traces. Adding them cuts false alarms before release by 4 to 6× (5.4 → 0.5 %
  of runs on leave-one-distance-out, 5.2 → 0.8 % on misleading). They also cut first alarms that name the wrong gas.
  They cost about 1 F1 point and about 1 s of latency.
- Conventional augmentation gives the best F1. The deployed model combines conventional augmentation with C3A clean
  air, because for a hazard alarm the false-alarm rate matters more than the last F1 point.
- The weakest point is the first alarm, which names the wrong gas in 18 to 22 % of runs: early in the plume, the
  fingerprint is not yet settled (mostly confusion among the aromatics). The final reading is right far more often
  (F1 above 92). More consecutive hits or a short "gas detected, identifying…" state before naming the gas would
  address this. The firmware alarm rule is one constant to change.

## Int8 and firmware checks

- **Int8 vs float**, deployed recipe, trained on the misleading-1 training set and tested on its test set: float
  macro-F1 93.8 vs int8 93.6. Clean windows called gas: 4.2 vs 3.6 %. Before-release false alarms: 1.5 vs 1.5 %.
  Without clipping the standardised inputs to ±4 before calibration, int8 lost 2.4 points; with clipping the loss is
  0.2.
- The pure-C reference int8 forward (`firmware/host_test/mlp_ref.c`) matches TFLite **bit-exactly** on 48 of 48
  test vectors. The TFLite Micro Python runtime matches TFLite on 48 of 48.
- The C feature code matches the Python features on 48 vectors, with max error 1.3e-7.
- The sketch compiles for `esp32:esp32:esp32` (arduino-cli, core 3.0.7, bundled esp-tflite-micro and ESP-NN) with
  the real model.

| | flash | RAM |
|---|---|---|
| model flatbuffer | 5,824 B | 0 (kept in flash) |
| whole sketch, SIMULATE=1 (measured build) | 344,169 B (26 % of 1.25 MB app) | 34,720 B (10 %) |
| whole sketch, SIMULATE=0 (measured build) | 350,149 B | 34,832 B |
| added over an empty sketch (TFLM, kernels, model, our code) | about 66 KB | about 14.5 KB |
| tensor arena needed | | TFLM runs it with 3 KB (host, 64-bit); the sketch reserves 12 KB and prints real use at boot |

**Inference latency (estimate, not measured):** 1,632 MACs → about 20 to 40 µs of multiply work with ESP-NN, or 55 to
100 µs with the reference kernels, at 240 MHz. With interpreter overhead the total is roughly 0.1 to 0.3 ms per
inference, against a 1 s budget. Feature computation is about 700 float operations, also well under 0.1 ms. The
basis is the ESP-NN benchmarks, extrapolated to the plain ESP32; see `firmware/README.md`. The sketch prints the
measured `Invoke()` time, so the first board run replaces this estimate.

The end-to-end **detection latency** (gas release to a correct alarm) is the number that matters for safety: a
median of 13 to 14 s, which includes the plume travelling to the sensors and the 10 s window.

## Files

- `esp32det/windows.py`: windows and on-device features. `esp32det/train.py`: MLP / CNN, training, alarm logic,
  metrics.
- `experiments/run_eval.py`: all arms × shared splits × seeds (resumable; `--splits`, `--arms`, `--kinds`).
  `experiments/summarize.py` writes `results/results_table.md`.
- `experiments/export_model.py`: trains the deployed model on all runs, quantises to int8, checks int8 vs float, and
  writes the firmware headers.
- `export/`:
  - `c3a_mlp_int8.tflite` and `c3a_mlp_float.keras`.
  - `export_report.json` (int8 check, size).
  - `feature_test_vectors.csv` and `test_vectors_tflite_proba.csv` (golden vectors for firmware tests).
- `firmware/c3a_detector/`: Arduino sketch, `c3a_features.h`, generated `c3a_model_data.{h,cc}` and `c3a_norm.h`, and
  the replay trace for `SIMULATE 1`.
- `firmware/host_test/`: gcc tests (`make`), the pure-C int8 reference, and generated `c3a_weights.h`.
- `firmware/README.md`: wiring, build steps, memory table, and the basis for the latency estimate.

## Reproduce

```
pip install numpy pandas scikit-learn tensorflow-cpu tabulate
python experiments/run_eval.py ../c3a_generator/data/wt5_board5.npz results --seeds 0 1 2 --kinds mlp   # ~45 min, 4 cores
python experiments/summarize.py results
python experiments/export_model.py ../c3a_generator/data/wt5_board5.npz --clip 4                       # ~5 min
cd firmware/host_test && make
```

## Limits

- There is no hardware. Accuracy is measured on the wind-tunnel recordings replayed window by window, not on a live
  board. The training board's load resistors and heater settings must match the deployed board, or the model needs
  recalibrating.
- **Clean-air data is thin.** The only real clean air is the 10 s just before release in each run. Longer clean-air
  tests use C3A clean traces, which are synthetic, so the clean-air false-alarm rates above apply to short clean
  periods only.
- The model is trained on all 5 heater voltages. A real board runs at one voltage, so retraining on that voltage
  alone would likely help.
- The 1D CNN is built but was not evaluated. The machine restarted twice, and the MLP already fits easily (5.8 KB). It
  is the next comparison to run: `--kinds cnn`.
