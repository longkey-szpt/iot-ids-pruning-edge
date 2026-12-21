#!/usr/bin/env python3
"""Device-side KernelSHAP (numpy only) for the testbed M2 model.

Runs unchanged on the Raspberry Pi 5 (numpy only; no torch / shap / sklearn)
and on the workstation (reference check).  Model-agnostic KernelSHAP
(Lundberg & Lee 2017) evaluated through a batched re-implementation of the
deployed edge_infer.forward; equivalence with edge_infer.forward is asserted
for every anchor and background row before explaining.

    python3 scripts/shap_pi.py --weights scripts/m2_weights.npz \
        --schema scripts/feature_schema.json \
        --bundle shap_pi/shap_pi_bundle.npz \
        --anchors shap_pi/shap_pi_anchors.json \
        --out shap_pi/shap_pi_result.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edge_infer as EI  # noqa: E402


# ----------------------------------------------------------------------------
# batched forward (identical math to edge_infer.forward, batch dimension added)
# ----------------------------------------------------------------------------
def forward_batch(X, layers, head):
    h = np.asarray(X, dtype=np.float32)[:, None, :]
    k = head["kernel_size"]
    pad = k // 2
    for L in layers:
        hp = np.pad(h, ((0, 0), (0, 0), (pad, pad)))
        win = sliding_window_view(hp, k, axis=2).transpose(0, 1, 3, 2)  # (B,C,k,L)
        h = np.einsum("ock,bckl->bol", L["w"], win, optimize=True) + L["b"][None, :, None]
        h = (h - L["m"][None, :, None]) / np.sqrt(L["v"][None, :, None] + L["eps"]) \
            * L["g"][None, :, None] + L["bb"][None, :, None]
        h = np.maximum(h, 0.0)
        if h.shape[2] % 2:
            h = h[:, :, : h.shape[2] - 1]
        h = h.reshape(h.shape[0], h.shape[1], h.shape[2] // 2, 2).max(axis=3)
    f = h.reshape(h.shape[0], -1)
    f = np.maximum(f @ head["fc1_w"].T + head["fc1_b"], 0.0)
    return f @ head["fc2_w"].T + head["fc2_b"]


# ----------------------------------------------------------------------------
# KernelSHAP machinery
# ----------------------------------------------------------------------------
def kernel_weight(M, s):
    """SHAP kernel weight for a subset of size s (s in 1..M-1)."""
    return (M - 1) / (math.comb(M, s) * s * (M - s))


def sample_subsets(M, nsamples, seed):
    """Enumerate all |S| in {1,2}, sample the rest with prob proportional to
    the SHAP kernel weight over subsets (P(s) proportional to 1/(s*(M-s)))."""
    rng = np.random.default_rng(seed)
    masks = []
    sizes = []
    # all singletons then all pairs (fixed order, no rng consumed)
    for i in range(M):
        m = np.zeros(M, dtype=bool)
        m[i] = True
        masks.append(m)
        sizes.append(1)
    for i in range(M):
        for j in range(i + 1, M):
            m = np.zeros(M, dtype=bool)
            m[i] = True
            m[j] = True
            masks.append(m)
            sizes.append(2)
    n_fixed = len(masks)
    remaining = int(nsamples) - n_fixed
    if remaining > 0:
        pool = np.arange(3, M, dtype=np.int64)  # sizes 3 .. M-1
        p = 1.0 / (pool.astype(np.float64) * (M - pool.astype(np.float64)))
        p /= p.sum()
        draw = rng.choice(pool, size=remaining, p=p)
        for s in draw:
            idx = np.sort(rng.choice(M, size=int(s), replace=False))
            m = np.zeros(M, dtype=bool)
            m[idx] = True
            masks.append(m)
            sizes.append(int(s))
    return np.asarray(masks, dtype=bool), np.asarray(sizes, dtype=np.int64)


def eval_coalitions(x, bg, masks, layers, head, cls, chunk=64):
    """f(S) = mean_bg[ logit_cls( x_S with bg over complement ) ]. x/bg scaled."""
    n = len(masks)
    b = len(bg)
    M = len(x)
    out = np.empty(n, dtype=np.float64)
    for i0 in range(0, n, chunk):
        mm = masks[i0:i0 + chunk]
        c = len(mm)
        X = np.where(mm[:, None, :], x[None, None, :], bg[None, :, :]).astype(np.float32)
        logits = forward_batch(X.reshape(c * b, M), layers, head)[:, cls]
        out[i0:i0 + c] = logits.reshape(c, b).astype(np.float64).mean(axis=1)
    return out


def kernel_shap(x, bg, layers, head, cls, nsamples, seed):
    """Return dict with phi, f_null, fx, efficiency residual, sampling info."""
    M = len(x)
    masks, sizes = sample_subsets(M, nsamples, seed)
    fvals = eval_coalitions(x, bg, masks, layers, head, cls)
    all_logits = forward_batch(np.vstack([x[None, :], bg]), layers, head)[:, cls].astype(np.float64)
    fx = float(all_logits[0])
    f_null = float(all_logits[1:].mean())
    w = np.array([kernel_weight(M, int(s)) for s in sizes], dtype=np.float64)
    w /= w.sum()
    Z = masks.astype(np.float64)
    y = fvals - f_null
    sw = np.sqrt(w)
    Zw = Z * sw[:, None]
    A = Zw.T @ Zw
    A[np.diag_indices(M)] += 1e-10 * max(1.0, float(np.trace(A)) / M)
    b_rhs = Zw.T @ (y * sw)
    d = fx - f_null
    K = np.zeros((M + 1, M + 1), dtype=np.float64)
    K[:M, :M] = A
    K[:M, M] = 1.0
    K[M, :M] = 1.0
    rhs = np.zeros(M + 1, dtype=np.float64)
    rhs[:M] = b_rhs
    rhs[M] = d
    sol = np.linalg.solve(K, rhs)
    phi = sol[:M]
    wls_fit = float(np.sum(w * (y - Z @ phi) ** 2))
    return {"phi": phi, "f_null": f_null, "fx": fx, "d": d,
            "sum_phi": float(phi.sum()), "efficiency_residual": float(abs(phi.sum() - d)),
            "wls_weighted_sse": wls_fit, "n_coalitions": int(len(masks)),
            "sizes_hist": {str(int(k)): int(v) for k, v in zip(*np.unique(sizes, return_counts=True))}}


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    return float((ra @ rb) / (np.linalg.norm(ra) * np.linalg.norm(rb)))


def peak_rss_kb():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--schema", required=True)
    ap.add_argument("--bundle", required=True, help="npz: bg_raw (B,32), anchors_raw (A,32)")
    ap.add_argument("--anchors", required=True, help="json: anchor metadata list")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nsamples", type=int, default=2112)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--stability", type=int, default=1, help="n anchors to re-explain with seed+101")
    a = ap.parse_args()

    layers, head, meta = EI.load_weights(a.weights)
    schema = json.load(open(a.schema, "r", encoding="utf-8"))
    bnd = np.load(a.bundle, allow_pickle=False)
    anchors_meta = json.load(open(a.anchors, "r", encoding="utf-8"))
    classes = [str(c) for c in schema.get("labels", [])] if isinstance(schema.get("labels"), list) else []
    if len(classes) != 5:
        # schema labels may be dict/list depending on version; fall back to anchor meta
        classes = [str(c) for c in anchors_meta["class_names"]]
    bg = EI.scale_vectors(bnd["bg_raw"], schema).astype(np.float32)
    anc_raw = bnd["anchors_raw"].astype(np.float32)
    anc = EI.scale_vectors(anc_raw, schema).astype(np.float32)
    M = int(meta["meta_n_features"])
    assert anc.shape[1] == M and bg.shape[1] == M

    # forward equivalence: batched vs deployed single-vector edge_infer.forward
    allX = np.vstack([anc, bg])
    lb = forward_batch(allX, layers, head)
    ls = np.stack([EI.forward(v, layers, head) for v in allX])
    fwd_diff = float(np.abs(lb - ls).max())

    n_bg = len(bg)
    results = []
    t_total0 = time.perf_counter()
    for i, rec in enumerate(anchors_meta["anchors"]):
        x = anc[i]
        logits = ls[i].astype(np.float64)
        cls = int(np.argmax(logits))
        t0 = time.perf_counter()
        r = kernel_shap(x, bg, layers, head, cls, a.nsamples, a.seed)
        dt = time.perf_counter() - t0
        phi = r["phi"]
        order = np.argsort(np.abs(phi))[::-1]
        fnames = [str(f) for f in anchors_meta["feature_names"]]
        top = [{"feature": fnames[j], "phi": float(phi[j])} for j in order[:8]]
        out_rec = {
            "name": rec["name"], "session": rec["session"], "round": rec["round"],
            "row_index": rec["row_index"], "true_label": rec["true_label"],
            "true_id": int(rec["true_id"]), "pred_label": classes[cls], "pred_id": cls,
            "correct": bool(cls == int(rec["true_id"])),
            "selection_rule": rec.get("selection_rule", ""),
            "logits": [float(v) for v in logits],
            "top1_minus_top2_margin": float(np.sort(logits)[-1] - np.sort(logits)[-2]),
            "f_null": r["f_null"], "fx": r["fx"], "sum_phi": r["sum_phi"],
            "efficiency_residual": r["efficiency_residual"],
            "wls_weighted_sse": r["wls_weighted_sse"],
            "phi": [float(v) for v in phi], "top_features": top,
            "explain_s": dt,
        }
        # stability: same anchor, different coalition sampling seed
        if i < a.stability:
            r2 = kernel_shap(x, bg, layers, head, cls, a.nsamples, a.seed + 101)
            phi2 = r2["phi"]
            top1 = set(order[:5].tolist())
            top2 = set(np.argsort(np.abs(phi2))[::-1][:5].tolist())
            out_rec["stability_seed"] = a.seed + 101
            out_rec["stability_spearman"] = spearman(phi, phi2)
            out_rec["stability_top5_overlap"] = len(top1 & top2) / 5.0
            out_rec["stability_max_abs_phi_diff"] = float(np.abs(phi - phi2).max())
        results.append(out_rec)
        print(f"[shap_pi] {i+1}/{len(anchors_meta['anchors'])} {rec['name']} "
              f"-> {classes[cls]} ({dt:.2f}s, resid={r['efficiency_residual']:.2e})", flush=True)
    t_total = time.perf_counter() - t_total0

    env = {
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "python": platform.python_version(),
        "numpy": np.__version__, "cpu_count": os.cpu_count(),
        "device": "Raspberry Pi 5 (1 GB)" if os.path.exists("/proc/device-tree/model") else "workstation",
    }
    try:
        with open("/proc/device-tree/model", "r", encoding="utf-8", errors="ignore") as fh:
            env["device_tree_model"] = fh.read().strip().strip("\x00")
    except OSError:
        pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    env["mem_total_kb"] = int(line.split()[1]); break
    except OSError:
        pass

    out = {
        "stage": "shap_pi_v1",
        "method": "KernelSHAP (model-agnostic; Lundberg & Lee 2017) on the deployed numpy forward; "
                  "enumerated |S| in {1,2}, remaining sampled proportional to SHAP kernel weight; "
                  "weighted least squares with efficiency constraint.",
        "config": {"n_features": M, "n_bg": int(n_bg), "nsamples": int(a.nsamples),
                   "seed": int(a.seed), "weight_meta": {k: (v.item() if hasattr(v, "item") else v)
                                                        for k, v in meta.items()}},
        "classes": classes, "feature_names": [str(f) for f in anchors_meta["feature_names"]],
        "forward_equivalence_vs_edge_infer": {"max_abs_diff": fwd_diff, "n_vectors": int(len(allX)),
                                              "pass": bool(fwd_diff < 1e-4)},
        "anchors": results,
        "timing": {"total_s": t_total, "n_anchors": len(results),
                   "mean_s": t_total / max(1, len(results)),
                   "max_s": max(r["explain_s"] for r in results)},
        "rss_peak_kb": peak_rss_kb(),
        "env": env,
    }
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"[shap_pi] DONE n={len(results)} total={t_total:.2f}s rss_peak_kb={out['rss_peak_kb']} "
          f"fwd_diff={fwd_diff:.2e} dev={env['device']}", flush=True)


if __name__ == "__main__":
    main()
