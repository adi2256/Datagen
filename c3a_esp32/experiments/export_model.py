"""Train the deployable detector, quantise to int8 TFLite, check int8 vs float, write firmware files.

usage: python experiments/export_model.py ../c3a_generator/data/wt5_board5.npz [--arm c3a_clean] [--check misleading-1]
Writes export/{c3a_mlp_int8.tflite, export_report.json} and firmware/c3a_detector/{c3a_model_data.h,
c3a_model_data.cc, c3a_norm.h}, firmware/host_test/c3a_weights.h.
"""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "..", "c3a_generator")]
import numpy as np
import tensorflow as tf
from c3a import load, fit, counterfactual_batch, check_report
from c3a.splits import get_splits
from c3a.model import SAT
from c3a.conventional import conventional_batch
from esp32det.windows import LABEL, gas_windows, clean_windows_real
from esp32det.train import Detector, training_set, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--arm", default="conv_clean", choices=["real", "c3a", "c3a_clean", "conv_clean"])
ap.add_argument("--check", default="misleading-1")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-check", action="store_true")
ap.add_argument("--check-only", action="store_true")
ap.add_argument("--clip", type=float, nargs="+", default=[4.0], help="clip standardised features to +-c for int8 calibration (device saturates the same way)")
a = ap.parse_args()
os.chdir(ROOT)
runs = load(a.npz)
lab = np.array([LABEL[g] for g in runs.meta.gas])


def train_set(idx):
    r = runs.subset(idx); y = lab[idx]
    if a.arm == "real":
        return training_set(r.x, y, "mlp")
    m = fit(r)
    if a.arm == "conv_clean":   # deployed: conventional aug for gas runs + C3A clean-air traces
        Xc, _ = conventional_batch(r.x, r.env, 2, seed=1)
        R = m.R.copy(); R[m.x >= SAT] = 0
        return training_set(np.r_[r.x, Xc], np.r_[y, np.repeat(y, 2)], "mlp",
                            clean_traces=np.minimum(m.B[:, None, :] + R, SAT))
    Xs, Es, T = counterfactual_batch(m, np.arange(len(r)), 2, seed=2, swap=("drift",))
    keep = check_report(m, Xs, Es, T).ok.values
    X = np.r_[r.x, Xs[keep]]; Y = np.r_[y, np.array([LABEL[t["gas"]] for t in T])[keep]]
    clean = None
    if a.arm == "c3a_clean":
        R = m.R.copy(); R[m.x >= SAT] = 0
        clean = np.minimum(m.B[:, None, :] + R, SAT)
    return training_set(X, Y, "mlp", clean_traces=clean)


def to_tflite(det, Xrep, clip=None):
    km = tf.keras.Sequential([det.m, tf.keras.layers.Softmax()])
    Z = ((Xrep - det.mu) / det.sd).astype(np.float32)
    if clip:
        Z = np.clip(Z, -clip, clip)
    conv = tf.lite.TFLiteConverter.from_keras_model(km)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([Z[i:i + 1]] for i in np.random.default_rng(0).choice(len(Z), 1000, replace=False))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


class Int8Det:
    """Runs the int8 flatbuffer exactly as the device does (standardise, quantise, invoke)."""
    def __init__(self, flat, mu, sd):
        self.it = tf.lite.Interpreter(model_content=flat)
        self.mu, self.sd = mu, sd
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]

    def proba(self, X):
        sh = X.shape
        Z = ((X.reshape(-1, sh[-1]) - self.mu) / self.sd)
        s, z = self.inp["quantization"]
        q = np.clip(np.round(Z / s + z), -128, 127).astype(np.int8)
        self.it.resize_tensor_input(self.inp["index"], q.shape); self.it.allocate_tensors()
        self.it.set_tensor(self.inp["index"], q); self.it.invoke()
        o = self.it.get_tensor(self.out["index"]).astype(np.float32)
        so, zo = self.out["quantization"]
        return ((o - zo) * so).reshape(*sh[:-1], 6)


old = os.path.join(ROOT, "export", "export_report.json")
report = json.load(open(old)) if a.no_check and os.path.exists(old) else {}
report.update(arm=a.arm, seed=a.seed)
# 1) int8 vs float check on a held-out split
for name, tr, te in get_splits(runs.meta):
    if a.no_check or name != a.check:
        continue
    Xtr, Ytr = train_set(np.flatnonzero(tr))
    det = Detector("mlp", a.seed).fit(Xtr, Ytr)
    ite = np.flatnonzero(te)
    report["check_split"] = name
    report["float"] = evaluate(det, runs.x[ite], lab[ite], "mlp")
    for c in a.clip:
        flat = to_tflite(det, Xtr, c if c > 0 else None)
        report[f"int8_clip{c:g}"] = evaluate(Int8Det(flat, det.mu, det.sd), runs.x[ite], lab[ite], "mlp")
    print(json.dumps(report, indent=1), flush=True)
if a.check_only:
    sys.exit(0)

# 2) deployable model trained on all runs
Xtr, Ytr = train_set(np.arange(len(runs)))
det = Detector("mlp", a.seed).fit(Xtr, Ytr)
flat = to_tflite(det, Xtr, a.clip[0] if a.clip[0] > 0 else None)
report["clip"] = a.clip[0]
exp = os.path.join(ROOT, "export"); fw = os.path.join(ROOT, "firmware", "c3a_detector")
ht = os.path.join(ROOT, "firmware", "host_test")
open(os.path.join(exp, "c3a_mlp_int8.tflite"), "wb").write(flat)
det.m.save(os.path.join(exp, "c3a_mlp_float.keras"))
report["tflite_bytes"] = len(flat)
report["params"] = int(det.m.count_params())
report["macs"] = 32 * 32 + 32 * 16 + 16 * 6


def carr(vals, per=16):
    vals = list(vals)
    return ",\n".join("  " + ",".join(str(v) for v in vals[i:i + per]) for i in range(0, len(vals), per))


with open(os.path.join(fw, "c3a_model_data.h"), "w") as f:
    f.write("// Generated by experiments/export_model.py: int8 TFLite C3A gas detector (MLP 32-32-16-6)\n#pragma once\n"
            "extern const unsigned char c3a_model_tflite[];\nextern const unsigned int c3a_model_tflite_len;\n")
with open(os.path.join(fw, "c3a_model_data.cc"), "w") as f:
    f.write(f'// Generated by experiments/export_model.py (arm={a.arm}). {len(flat)} bytes.\n#include "c3a_model_data.h"\n'
            f"alignas(16) const unsigned char c3a_model_tflite[] = {{\n{carr(flat)}\n}};\n"
            f"const unsigned int c3a_model_tflite_len = {len(flat)};\n")
fl = lambda v: ", ".join(f"{x:.8g}f" for x in v)
with open(os.path.join(fw, "c3a_norm.h"), "w") as f:
    f.write("// Generated by experiments/export_model.py: per-feature standardisation (z = (f - mean) / std)\n#pragma once\n"
            f"static const float c3a_feat_mean[32] = {{{fl(det.mu)}}};\nstatic const float c3a_feat_std[32] = {{{fl(det.sd)}}};\n")

# 3) weights header for the pure-C reference (host_test/mlp_ref.c)
it = tf.lite.Interpreter(model_content=flat, experimental_preserve_all_tensors=True); it.allocate_tensors()
td = it.get_tensor_details()
fcs = [op for op in it._get_ops_details() if op["op_name"] == "FULLY_CONNECTED"]
report["ops"] = sorted({op["op_name"] for op in it._get_ops_details()})
L = {k: [] for k in ["in_scale", "in_zp", "w_scale", "out_scale", "out_zp"]}
body = []
for l, op in enumerate(fcs):
    ti, tw, tb = op["inputs"][:3]; to = op["outputs"][0]
    qi, qw, qo = (td[ti]["quantization_parameters"], td[tw]["quantization_parameters"], td[to]["quantization_parameters"])
    W8, B32 = it.get_tensor(tw), it.get_tensor(tb)
    assert int(qw["zero_points"].max(initial=0)) == 0
    L["in_scale"].append(float(qi["scales"][0])); L["in_zp"].append(int(qi["zero_points"][0]))
    L["w_scale"].append([float(v) for v in np.broadcast_to(qw["scales"], (W8.shape[0],))]); L["out_scale"].append(float(qo["scales"][0])); L["out_zp"].append(int(qo["zero_points"][0]))
    rows = ",\n".join("  {" + ",".join(str(int(v)) for v in r) + "}" for r in W8)
    body.append(f"static const int8_t w{l}[{W8.shape[0]}][{W8.shape[1]}] = {{\n{rows}}};\n"
                f"static const int32_t b{l}[{len(B32)}] = {{{','.join(str(int(v)) for v in B32)}}};\n")
with open(os.path.join(ht, "c3a_weights.h"), "w") as f:
    f.write("/* Generated by experiments/export_model.py from c3a_mlp_int8.tflite (same weights). */\n#pragma once\n#include <stdint.h>\n"
            "#define C3A_D0 32\n#define C3A_D1 32\n#define C3A_D2 16\n#define C3A_D3 6\n" + "".join(body) +
            "".join(f"static const float ws{l}[{len(v)}] = {{{', '.join(f'{x:.10g}f' for x in v)}}};\n" for l, v in enumerate(L["w_scale"])) +
            "static const float *const w_scale[3] = {ws0, ws1, ws2};\n" +
            "".join(f"static const {'int' if k.endswith('zp') else 'float'} {k}[3] = {{{', '.join((str(v) if k.endswith('zp') else f'{v:.10g}f') for v in L[k])}}};\n" for k in L if k != "w_scale"))
# reference outputs for the test vectors (to compare with mlp_ref.c)
tv = np.loadtxt(open(os.path.join(exp, "feature_test_vectors.csv")), delimiter=",")
d8 = Int8Det(flat, det.mu, det.sd)
Z = (tv[:, -32:].astype(np.float32) - det.mu) / det.sd
s8, z8 = d8.inp["quantization"]
q = np.clip(np.round(Z / s8 + z8), -128, 127).astype(np.int8)
d8.it.resize_tensor_input(d8.inp["index"], q.shape); d8.it.allocate_tensors()
d8.it.set_tensor(d8.inp["index"], q); d8.it.invoke()
out = d8.it.get_tensor(d8.out["index"])
with open(os.path.join(exp, "test_vectors_tflite_proba.csv"), "w") as f:
    f.write("# int8 TFLite outputs per feature_test_vectors.csv row: argmax, int8 q[6] (clean_air,ammonia,benzene,co,methane,toluene)\n")
    for r_ in out:
        f.write(f"{int(r_.argmax())}," + ",".join(str(int(v)) for v in r_) + "\n")
with open(os.path.join(exp, "export_report.json"), "w") as f:
    json.dump(report, f, indent=1)
print(json.dumps({k: report[k] for k in ["tflite_bytes", "params", "macs", "ops"]}))
