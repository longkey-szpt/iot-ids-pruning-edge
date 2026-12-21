#!/usr/bin/env python3
"""Workstation-side orchestrator for the supplementary Pi on-device SHAP check.

1. Selects 10 anchors from the fold-0 test split (held-out rounds r53..r80) and a
   25-window stratified background from the fold-0 train split (pre-registered in
   SHAP_PI_PLAN.md: rule-based, deterministic).
2. Uploads scripts/shap_pi.py + bundle + M2 weights + schema to the Pi, runs the
   numpy-only KernelSHAP there, pulls the JSON result.
3. Runs the identical script on the workstation as a numerical reference, compares
   attributions, and writes results/shap_pi_report.json.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tb_common as C  # noqa: E402
import edge_infer as EI  # noqa: E402
import shap_pi as SP  # noqa: E402

UP = "/home/lk/testbed_b"
ROOT = C.ROOT
FEAT = os.path.join(ROOT, "data", "features")
RESULTS = os.path.join(ROOT, "results")

NSAMPLES = 2112
SEED = 20261219
N_BG_PER_CLASS = 5


def main():
    cfg = C.load_config()
    z = np.load(os.path.join(FEAT, "testbed_b.npz"), allow_pickle=True)
    schema = json.load(open(os.path.join(ROOT, "feature_schema.json"), encoding="utf-8"))
    fnames = [str(f) for f in z["feature_names"]]
    assert [str(f["name"]) for f in schema["features"]] == fnames
    class_names = [str(c) for c in z["class_names"]]
    X_raw = z["X_all_raw"]
    y_all = z["y_all"]
    sess = np.array([str(s) for s in z["session_all"]], dtype=object)
    rounds = z["round_all"]
    starts = z["window_start_all"]

    g_tr = set(str(s) for s in z["groups_train_f0"])
    g_te = set(str(s) for s in z["groups_test_f0"])
    idx_tr = np.array([i for i, s in enumerate(sess) if s in g_tr])
    idx_te = np.array([i for i, s in enumerate(sess) if s in g_te])
    assert len(idx_tr) == len(z["X_train_f0"]) and len(idx_te) == len(z["X_test_f0"])

    layers, head, meta = EI.load_weights(os.path.join(FEAT, "m2_weights.npz"))
    # verify mapping: scaled X_all_raw[idx] == stored fold-0 matrices
    Xtr_s = EI.scale_vectors(X_raw[idx_tr], schema)
    Xte_s = EI.scale_vectors(X_raw[idx_te], schema)
    assert np.allclose(Xtr_s, z["X_train_f0"], atol=1e-5)
    assert np.allclose(Xte_s, z["X_test_f0"], atol=1e-5)

    # ---- anchors from fold-0 test (rule fixed in SHAP_PI_PLAN.md) ----
    logits_te = SP.forward_batch(Xte_s, layers, head).astype(np.float64)
    pred_te = logits_te.argmax(axis=1)
    anchors = []
    for c in range(len(class_names)):
        pos = np.where(y_all[idx_te] == c)[0]  # positions into idx_te / X_test_f0
        corr = pos[pred_te[pos] == c]
        pool = corr if len(corr) >= 2 else pos
        lc = logits_te[pool, c]
        margin = np.sort(logits_te[pool], axis=1)[:, -1] - np.sort(logits_te[pool], axis=1)[:, -2]
        order_med = np.lexsort((idx_te[pool], lc))
        med_local = order_med[(len(pool) - 1) // 2]
        order_hard = np.lexsort((idx_te[pool], margin))
        hard_local = order_hard[0]
        for tag, li in (("median", med_local), ("hard", hard_local)):
            p = pool[li]
            gi = int(idx_te[p])
            anchors.append({
                "name": f"{class_names[c]}_{tag}",
                "selection_rule": ("median predicted-class logit among correctly classified windows"
                                   if tag == "median" else
                                   "smallest top1-top2 logit margin among correctly classified windows")
                                  + ("" if len(corr) >= 2 else " (fallback: class had <2 correct windows)"),
                "session": sess[gi], "round": int(rounds[gi]),
                "window_start": float(starts[gi]),
                "row_index": gi,
                "true_label": class_names[c], "true_id": int(c),
                "raw": [float(v) for v in X_raw[gi]],
                "test_logit": float(logits_te[p, c]),
            })
    assert len(anchors) == 10, len(anchors)

    # ---- stratified background from fold-0 train ----
    rng = np.random.default_rng(SEED)
    bg_rows = []
    for c in range(len(class_names)):
        cand = idx_tr[y_all[idx_tr] == c]
        pick = np.sort(rng.choice(len(cand), size=N_BG_PER_CLASS, replace=False))
        bg_rows.extend(cand[pick].tolist())
    bg_raw = X_raw[np.array(bg_rows)].astype(np.float32)
    anc_raw = np.array([a["raw"] for a in anchors], dtype=np.float32)

    bundle_path = os.path.join(FEAT, "shap_pi_bundle.npz")
    np.savez_compressed(bundle_path, bg_raw=bg_raw, anchors_raw=anc_raw,
                        bg_row_index=np.array(bg_rows, dtype=np.int64))
    meta_path = os.path.join(FEAT, "shap_pi_anchors.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump({"class_names": class_names, "feature_names": fnames,
                   "anchors": [{k: a[k] for k in ("name", "session", "round", "row_index",
                                                  "true_label", "true_id", "selection_rule")}
                               for a in anchors],
                   "background": {"n": len(bg_rows), "per_class": N_BG_PER_CLASS, "seed": SEED,
                                  "split": "fold-0 train"}}, fh, ensure_ascii=False, indent=1)
    print(f"[bench] anchors=10 bg={len(bg_rows)} bundle={bundle_path}")

    # ---- run on Pi ----
    C.pi(cfg, f"mkdir -p {UP}/shap_pi")
    ups = [
        (os.path.join(ROOT, "scripts", "shap_pi.py"), f"{UP}/scripts/shap_pi.py"),
        (os.path.join(ROOT, "scripts", "edge_infer.py"), f"{UP}/scripts/edge_infer.py"),
        (os.path.join(FEAT, "m2_weights.npz"), f"{UP}/scripts/m2_weights.npz"),
        (os.path.join(ROOT, "feature_schema.json"), f"{UP}/scripts/feature_schema.json"),
        (bundle_path, f"{UP}/shap_pi/shap_pi_bundle.npz"),
        (meta_path, f"{UP}/shap_pi/shap_pi_anchors.json"),
    ]
    for local, remote in ups:
        C.pi_file(cfg, remote, local, "put")
    pi_cmd = (f"cd {UP} && python3 scripts/shap_pi.py --weights scripts/m2_weights.npz "
              f"--schema scripts/feature_schema.json --bundle shap_pi/shap_pi_bundle.npz "
              f"--anchors shap_pi/shap_pi_anchors.json --out shap_pi/shap_pi_result.json "
              f"--nsamples {NSAMPLES} --seed {SEED} --stability 2 2>&1 | tail -16")
    out = C.pi(cfg, pi_cmd, timeout=900)
    print("[bench] Pi run output:\n" + out)
    remote_res = f"{UP}/shap_pi/shap_pi_result.json"
    pi_res_path = os.path.join(RESULTS, "shap_pi_result_pi.json")
    C.pi_file(cfg, remote_res, pi_res_path, "get")

    # ---- local reference (same code, same bundle, same seeds) ----
    ws_res_path = os.path.join(RESULTS, "shap_pi_result_ws.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "shap_pi.py"),
                    "--weights", os.path.join(FEAT, "m2_weights.npz"),
                    "--schema", os.path.join(ROOT, "feature_schema.json"),
                    "--bundle", bundle_path, "--anchors", meta_path,
                    "--out", ws_res_path, "--nsamples", str(NSAMPLES),
                    "--seed", str(SEED), "--stability", "2"],
                   check=True, capture_output=True, text=True)

    pi_res = json.load(open(pi_res_path, encoding="utf-8"))
    ws_res = json.load(open(ws_res_path, encoding="utf-8"))
    n = len(pi_res["anchors"])
    phi_diffs = [float(np.abs(np.array(pi_res["anchors"][i]["phi"]) -
                              np.array(ws_res["anchors"][i]["phi"])).max()) for i in range(n)]
    same_pred = all(pi_res["anchors"][i]["pred_label"] == ws_res["anchors"][i]["pred_label"]
                    for i in range(n))

    # class-level summary from the Pi result (predicted-class attributions)
    per_class = {}
    for c, cname in enumerate(class_names):
        recs = [r for r in pi_res["anchors"] if r["true_label"] == cname]
        phi = np.array([r["phi"] for r in recs], dtype=np.float64)
        order = np.argsort(np.abs(phi).mean(axis=0))[::-1]
        per_class[cname] = {
            "anchors": [r["name"] for r in recs],
            "pred_label": [r["pred_label"] for r in recs],
            "top5": [{"feature": fnames[j], "mean_abs_phi": float(np.abs(phi[:, j]).mean()),
                      "mean_signed_phi": float(phi[:, j].mean()),
                      "phi_each": [float(v) for v in phi[:, j]]} for j in order[:5]],
        }

    report = {
        "stage": "shap_pi_report_v1",
        "plan": "SHAP_PI_PLAN.md",
        "question": "Can SHAP attributions of the deployed testbed model M2 be computed on the "
                    "Raspberry Pi 5 (1 GB) using only the deployed numpy forward? Cost and agreement.",
        "device_env": pi_res["env"],
        "config": {"nsamples": NSAMPLES, "seed": SEED, "n_bg": len(bg_rows),
                   "bg_per_class": N_BG_PER_CLASS, "n_anchors": n,
                   "n_features": len(fnames), "classes": class_names,
                   "weights": pi_res["config"]["weight_meta"],
                   "method": pi_res["method"]},
        "forward_equivalence_pi": pi_res["forward_equivalence_vs_edge_infer"],
        "pi": {"timing": {**pi_res["timing"],
                           "explain_only_total_s": float(sum(x["explain_s"] for x in pi_res["anchors"])),
                           "explain_only_mean_s": float(sum(x["explain_s"] for x in pi_res["anchors"]) / n),
                           "note": "total_s and mean_s include the stability re-runs; explain_only_* cover the n anchors x 1 explanation each"},
               "rss_peak_kb": pi_res["rss_peak_kb"], "anchors": pi_res["anchors"]},
        "workstation_reference": {"timing": ws_res["timing"],
                                  "rss_peak_kb": ws_res["rss_peak_kb"]},
        "pi_vs_workstation": {"max_abs_phi_diff": max(phi_diffs),
                              "mean_abs_phi_diff": float(np.mean(phi_diffs)),
                              "same_predictions": bool(same_pred),
                              "max_efficiency_residual_pi": max(r["efficiency_residual"]
                                                                for r in pi_res["anchors"])},
        "per_class_top5_pi": per_class,
        "anchors_meta": [{k: a[k] for k in ("name", "session", "round", "window_start",
                                            "true_label", "selection_rule")} for a in anchors],
    }
    rep_path = os.path.join(RESULTS, "shap_pi_report.json")
    with open(rep_path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)

    # ---- console summary ----
    print(f"[bench] Pi device: {pi_res['env'].get('device')} / {pi_res['env'].get('device_tree_model','')}"
          f" / mem {pi_res['env'].get('mem_total_kb')} kB / py {pi_res['env']['python']}"
          f" / numpy {pi_res['env']['numpy']}")
    print(f"[bench] forward equiv vs edge_infer: {pi_res['forward_equivalence_vs_edge_infer']}")
    print(f"[bench] Pi timing: total {pi_res['timing']['total_s']:.2f}s "
          f"mean {pi_res['timing']['mean_s']:.2f}s max {pi_res['timing']['max_s']:.2f}s; "
          f"rss_peak {pi_res['rss_peak_kb']} kB")
    print(f"[bench] WS timing: total {ws_res['timing']['total_s']:.2f}s; "
          f"rss_peak {ws_res['rss_peak_kb']} kB")
    print(f"[bench] Pi vs WS: max|dphi|={report['pi_vs_workstation']['max_abs_phi_diff']:.3e} "
          f"mean={report['pi_vs_workstation']['mean_abs_phi_diff']:.3e} same_pred={same_pred} "
          f"max_resid={report['pi_vs_workstation']['max_efficiency_residual_pi']:.2e}")
    for r in pi_res["anchors"]:
        tops = ", ".join(f"{t['feature']}({t['phi']:+.3f})" for t in r["top_features"][:4])
        print(f"[bench]   {r['name']:24s} pred={r['pred_label']:20s} acc={r['correct']} "
              f"resid={r['efficiency_residual']:.1e} t={r['explain_s']:.2f}s :: {tops}")
    print("[bench] per-class top-5 (mean |phi|, 2 anchors):")
    for cname in class_names:
        s = " ".join(f"{t['feature']}({t['mean_abs_phi']:.3f})" for t in per_class[cname]["top5"])
        print(f"[bench]   {cname:20s} {s}")
    print(f"[bench] wrote {rep_path}")


if __name__ == "__main__":
    main()
