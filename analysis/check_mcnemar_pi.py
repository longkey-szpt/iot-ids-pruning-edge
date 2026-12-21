"""Recompute Study II paired McNemar statistics from the *device-side* predictions.

Background: the earlier ``summary.json:pi.mcnemar`` block was computed from
``results/pi_f0_preds.json`` (training-side CV fold-0 predictions).  For XGBoost
those differ from the exported device artefact in ``results/pi_preds/xgb.npz``
(0.976399 vs 0.975087 fold-0 accuracy), which produced an apparent -0.13 pp
difference against the pruned CNN that would contradict the device-side
comparison table (Table 9). This script uses only the device-side predictions that
generated Table 9, and also reports the training-side CV numbers so that the
distinction between the two prediction sources is documented and reproducible.

Outputs results/pi_mcnemar_device.json.
"""
import json
import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
BUNDLE = os.path.join(ROOT, "pi_bundle")

NAMES = {
    "LogReg": "logreg",
    "RandomForest": "rf",
    "XGBoost": "xgb",
    "MLP": "mlp",
    "CNN_full": "cnn_full",
    "CNN_full_FT": "cnn_full_ft",
    "CNN_small_scratch": "cnn_small",
    "CNN_pruned_r30": "cnn_pruned_r30",
    "CNN_pruned_r50": "cnn_pruned_r50",
    "CNN_pruned_r70": "cnn_pruned_r70",
}
PRIMARY = "CNN_pruned_r50"


def mcnemar(a, b, y):
    ca, cb = (a == y), (b == y)
    n = len(y)
    b_only = int(np.sum(ca & ~cb))   # first correct, second wrong
    c_only = int(np.sum(~ca & cb))   # first wrong, second correct
    delta = (b_only - c_only) / n
    se = math.sqrt(((b_only + c_only) - (b_only - c_only) ** 2 / n)) / n
    ci = [delta - 1.96 * se, delta + 1.96 * se]
    # Truncated continuity correction: max(0, |b-c|-1)^2/(b+c).  Without the
    # truncation, b=c yields a positive statistic (1/(b+c)) and thus p<1,
    # which contradicts the two-sided exact McNemar test (p=1 for b=c).
    chi2 = max(0, abs(b_only - c_only) - 1) ** 2 / (b_only + c_only) if b_only + c_only else 0.0
    p_chi2 = math.erfc(math.sqrt(chi2 / 2.0))
    m = b_only + c_only
    if m:
        tail = sum(math.comb(m, k) for k in range(0, min(b_only, c_only) + 1)) / (2.0 ** m)
        p_exact = min(1.0, 2.0 * tail)
    else:
        p_exact = 1.0
    return {
        "n": n, "b": b_only, "c": c_only,
        "delta_acc": delta, "se": se, "ci95": ci,
        "chi2_cc": chi2, "p_chi2": p_chi2, "p_exact": p_exact,
        "acc_first": float(ca.mean()), "acc_second": float(cb.mean()),
    }


def main():
    y = np.load(os.path.join(BUNDLE, "y_test.npy"))
    dev = {k: np.load(os.path.join(RES, "pi_preds", f"{v}.npz"))["pred"] for k, v in NAMES.items()}
    cv = json.load(open(os.path.join(RES, "pi_f0_preds.json"), encoding="utf-8"))
    cv = {k: np.array(v) for k, v in cv.items()}

    bench = json.load(open(os.path.join(RES, "pi_bench.json"), encoding="utf-8"))
    print("identity check (device preds vs pi_bench.json):")
    for k, slug in NAMES.items():
        acc = float((dev[k] == y).mean())
        assert abs(acc - bench[slug]["accuracy"]) < 1e-5, (k, acc, bench[slug]["accuracy"])
    print("  all 10 exact")

    print("\nCV-side vs device-side predictions:")
    for k in NAMES:
        if k in cv and not np.array_equal(cv[k], dev[k]):
            print(f"  DIFFER {k}: cv_acc={(cv[k] == y).mean():.6f} dev_acc={(dev[k] == y).mean():.6f} "
                  f"n_diff={int(np.sum(cv[k] != dev[k]))} (device copy is authoritative for Table 9)")

    out = {}
    for other in NAMES:
        if other == PRIMARY:
            continue
        key = f"{PRIMARY}_vs_{other}"
        out[key] = mcnemar(dev[PRIMARY], dev[other], y)
    json.dump(out, open(os.path.join(RES, "pi_mcnemar_device.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    print("\nrecomputed device-side paired comparisons (pp = percentage points):")
    for key, v in out.items():
        print(f"  {key:42s} d={100*v['delta_acc']:+6.2f} pp  "
              f"CI [{100*v['ci95'][0]:+6.2f},{100*v['ci95'][1]:+6.2f}]  "
              f"p_cc={v['p_chi2']:.4f} p_exact={v['p_exact']:.4f}  b/c={v['b']}/{v['c']}")

    old = json.load(open(os.path.join(RES, "summary.json"), encoding="utf-8"))["pi"]["mcnemar"]
    print("\nchanged relative to old summary.json:pi.mcnemar:")
    for key, v in out.items():
        if key in old:
            o = old[key]
            if abs(o["delta_acc"] - v["delta_acc"]) > 1e-9 or o["b"] != v["b"] or o["c"] != v["c"]:
                print(f"  {key}: old {100*o['delta_acc']:+.2f} pp (b/c {o['b']}/{o['c']}, p {o['p_chi2']:.3f})"
                      f" -> new {100*v['delta_acc']:+.2f} pp (b/c {v['b']}/{v['c']}, p {v['p_chi2']:.3f})")


if __name__ == "__main__":
    main()
