#!/usr/bin/env python3
"""Pre-registered post-processing selection on fold-0 VAL only (v4).

Candidates (fixed in V4_PLAN.md):
  (a) raw per-window argmax (smooth_k=1, bias=0)
  (b) causal rolling mean of last 3 window logits (smooth_k=3, bias=0)
  (c) (b) + additive 5-vector class bias fitted on fold-0 val smoothed logits
Selection: highest fold-0 val accuracy (tie -> simpler candidate). Test is evaluated
once for reporting only and never used to choose. Writes data/features/deploy_postproc.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C  # noqa: E402

ROOT = C.ROOT
FEAT = os.path.join(ROOT, "data", "features")
CKPT = os.path.join(ROOT, "checkpoints", "m2_pruned.pt")


def logits_for(split):
    data = np.load(os.path.join(FEAT, "testbed_b.npz"), allow_pickle=True)
    X = data[f"X_{split}_f0"].astype(np.float32)
    y = data[f"y_{split}_f0"].astype(np.int64)
    g = data[f"groups_{split}_f0"]
    sys.path.insert(0, os.path.join(ROOT, "..", "code"))
    from model import load_ckpt
    m = load_ckpt(CKPT, map_location="cpu").eval()
    with torch.no_grad():
        L = m(torch.from_numpy(X).reshape(-1, 1, 32)).numpy().astype(np.float64)
    return L, y, g


def smooth_logits(L, g, k):
    """Causal rolling mean of last k logits, reset per session (rows are chronological)."""
    S = np.zeros_like(L)
    if k <= 1:
        return L.copy()
    for s in np.unique(g):
        idx = np.where(g == s)[0]
        for j, i in enumerate(idx):
            S[i] = L[idx[max(0, j - k + 1):j + 1]].mean(0)
    return S


def acc_macro(pred, y):
    acc = float((pred == y).mean())
    fs = []
    for c in range(5):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        fs.append(2 * tp / max(1, 2 * tp + fp + fn))
    return acc, float(np.mean(fs))


def fit_bias(S, y):
    b = np.zeros(5)
    grid = [-1.5, -1.0, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.0, 1.5]
    best_acc, _ = acc_macro((S + b).argmax(1), y)
    for _ in range(4):
        improved = False
        for c in range(5):
            for d in grid:
                bb = b.copy(); bb[c] += d
                a, _ = acc_macro((S + bb).argmax(1), y)
                if a > best_acc + 1e-12:
                    best_acc, b, improved = a, bb, True
        if not improved:
            break
    b = b - b.mean()
    return b, best_acc


def per_class(pred, y, classes):
    out = {}
    for i, c in enumerate(classes):
        sup = int((y == i).sum())
        cor = int(((pred == i) & (y == i)).sum())
        out[c] = {"support": sup, "recall": round(cor / sup, 4) if sup else 0.0}
    return out


def main():
    schema = json.load(open(os.path.join(ROOT, "feature_schema.json"), encoding="utf-8"))
    classes = schema["label_encoding"]["classes"]
    Lv, yv, gv = logits_for("val")
    Lt, yt, gt = logits_for("test")

    cands = {}
    p_raw = Lv.argmax(1)
    cands["raw"] = {"smooth_k": 1, "bias": [0.0] * 5, "val_acc": acc_macro(p_raw, yv)[0],
                    "val_macro_f1": acc_macro(p_raw, yv)[1]}
    Sv3 = smooth_logits(Lv, gv, 3)
    cands["causal3"] = {"smooth_k": 3, "bias": [0.0] * 5, "val_acc": acc_macro(Sv3.argmax(1), yv)[0],
                        "val_macro_f1": acc_macro(Sv3.argmax(1), yv)[1]}
    b, bacc = fit_bias(Sv3, yv)
    cands["causal3+bias_valfit"] = {"smooth_k": 3, "bias": [float(x) for x in b], "val_acc": bacc,
                                    "val_macro_f1": acc_macro((Sv3 + b).argmax(1), yv)[1]}

    # selection strictly on val accuracy; tie -> simpler (raw < causal3 < causal3+bias)
    order = ["raw", "causal3", "causal3+bias_valfit"]
    best_name = max(order, key=lambda n: (round(cands[n]["val_acc"], 10), -order.index(n)))
    best = cands[best_name]

    # report test once for the frozen choice (and raw reference), never used for selection
    St = smooth_logits(Lt, gt, best["smooth_k"])
    pred_t = (St + np.array(best["bias"])).argmax(1)
    pred_tr = Lt.argmax(1)
    test_acc, test_f1 = acc_macro(pred_t, yt)
    raw_acc, raw_f1 = acc_macro(pred_tr, yt)

    pred_val = ((Sv3 if best["smooth_k"] == 3 else Lv) + np.array(best["bias"])).argmax(1)
    out = {
        "stage": "select_postproc_v6", "timestamp": C.now(),
        "selected": best_name, "smooth_k": best["smooth_k"], "bias": best["bias"],
        "selection_rule": "max fold-0 val accuracy; tie -> simpler (raw < causal3 < causal3+bias); test/online never used",
        "candidates_val": cands,
        "fold0_val": {"n": int(len(yv)), "selected_acc": round(best["val_acc"], 4),
                      "selected_macro_f1": round(best["val_macro_f1"], 4),
                      "per_class_recall": per_class(pred_val, yv, classes)},
        "fold0_test_reported_once": {
            "n": int(len(yt)), "selected_acc": round(test_acc, 4),
            "selected_macro_f1": round(test_f1, 4),
            "raw_acc": round(raw_acc, 4), "raw_macro_f1": round(raw_f1, 4),
            "per_class_recall_selected": per_class(pred_t, yt, classes),
            "per_class_recall_raw": per_class(pred_tr, yt, classes),
        },
    }
    C.save_json(os.path.join(FEAT, "deploy_postproc.json"), out)
    C.save_json(os.path.join(C.RESULTS, "postproc_selection.json"), out)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


if __name__ == "__main__":
    main()
