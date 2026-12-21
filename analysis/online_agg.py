#!/usr/bin/env python3
"""Aggregate prospective online traces: the two original v7 traces + the eight v8 traces, plus the
long normal-only run. Writes results/online_summary.json."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TR = os.path.join(HERE, "online_traces")
CLASSES = ["DDoS", "Information_Gathering", "Injection", "MITM", "Normal"]


def wilson(k, n):
    if n == 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def macro_f1_from_cm(cm):
    f1s = []
    for c in range(len(cm)):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(len(cm))) - tp
        fn = sum(cm[c]) - tp
        f1s.append(0.0 if (2 * tp + fp + fn) == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s))


def main():
    out = {"traces": [], "normal": None}
    old = os.path.join(ROOT, "testbed_b", "results", "online_multi_trace_report.json")
    if os.path.isfile(old):
        o = json.load(open(old))
        for t in o["traces"]:
            out["traces"].append({
                "tag": t["trace"], "source": "v7 original (same deployed weights, same harness)",
                "windows": t["n_windows"], "labeled": t["n"], "correct": t["correct"], "accuracy": t["accuracy"],
                "acc_wilson95": t["accuracy_wilson95"], "attack_windows": t["attack_windows"],
                "attack_detected": t["attack_detected"], "attack_recall": t["attack_recall"],
                "normal_windows": t["normal_windows"], "normal_correct": t["normal_correct"],
                "normal_fpr": t["normal_fpr"], "boundary_excluded": t["boundary_windows_excluded"],
                "p50_ms": t["latency_p50_ms"], "p95_ms": t["latency_p95_ms"],
                "rss_peak_kb": t["rss_peak_kb"], "cpu_process_s": t["cpu_process_s"],
                "per_class": t["per_class"], "confusion_matrix": t["confusion_matrix"],
                "fa_per_hour": (t["normal_windows"] - t["normal_correct"]) / (t["normal_windows"] / 3600.0)})
    for p in sorted(glob.glob(os.path.join(TR, "*", "report.json"))):
        r = json.load(open(p, encoding="utf-8"))
        tag = r["tag"]
        if tag.startswith("normal"):
            m = r["metrics"]["final"]
            ds = r["device_stats"]
            dur_s = float(ds.get("wall_s", m.get("n_labeled_windows", 0)))
            out["normal"] = {"tag": tag, "windows": r["n_alerts"], "labeled": m["n_labeled_windows"],
                             "correct": m["correct"], "accuracy": m["accuracy"],
                             "acc_wilson95": m["accuracy_wilson95"],
                             "normal_windows": m.get("normal_windows"),
                             "false_alarms": m.get("normal_windows", 0) - m.get("normal_correct", 0),
                             "normal_fpr": m.get("normal_false_alarm_rate"),
                             "fpr_wilson95": m.get("normal_fpr_wilson95"),
                             "boundary_excluded": m.get("boundary_windows_excluded"),
                             "wall_s": dur_s,
                             "predicted_counts": ds.get("predicted_counts"),
                             "p50_ms": r["alert_latency_ms"]["p50"], "p95_ms": r["alert_latency_ms"]["p95"],
                             "p99_ms": r["alert_latency_ms"]["p99"], "rss_peak_kb": ds.get("rss_peak_kb"),
                             "cpu_process_s": ds.get("cpu_process_s"), "per_class": m.get("per_class"),
                             "confusion_matrix": m.get("confusion_matrix"), "traffic": r.get("traffic")}
            continue
        m = r["metrics"]["final"]
        ds = r["device_stats"]
        lat = r["alert_latency_ms"]
        out["traces"].append({
            "tag": tag, "source": "v8 prospective", "windows": r["n_alerts"], "labeled": m["n_labeled_windows"],
            "correct": m["correct"], "accuracy": m["accuracy"], "acc_wilson95": m["accuracy_wilson95"],
            "outside_recorded": m.get("outside_recorded"), "boundary_excluded": m.get("boundary_windows_excluded"),
            "attack_windows": m["attack_windows"], "attack_detected": m["attack_detected_as_non_normal"],
            "attack_recall": m["attack_detection_recall"], "normal_windows": m["normal_windows"],
            "normal_correct": m["normal_correct"], "normal_fpr": m["normal_false_alarm_rate"],
            "fpr_wilson95": m.get("normal_fpr_wilson95"), "macro_f1": m.get("macro_f1"),
            "p50_ms": lat["p50"], "p95_ms": lat["p95"], "p99_ms": lat["p99"], "mean_ms": lat.get("mean"),
            "rss_peak_kb": ds.get("rss_peak_kb"), "cpu_process_s": ds.get("cpu_process_s"),
            "cpu_fraction_of_wall": ds.get("cpu_fraction_of_wall"),
            "per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"],
            "fa_per_hour": (m["normal_windows"] - m["normal_correct"]) / (m["normal_windows"] / 3600.0),
            "legacy": r["metrics"].get("legacy_phasecentre", {}).get("accuracy")})

    tr = out["traces"]
    pool = {"n_traces": len(tr)}
    if tr:
        pool["windows"] = int(sum(t["windows"] for t in tr))
        pool["labeled"] = int(sum(t["labeled"] for t in tr))
        pool["correct"] = int(sum(t["correct"] for t in tr))
        pool["accuracy"] = pool["correct"] / pool["labeled"]
        pool["acc_wilson95"] = wilson(pool["correct"], pool["labeled"])
        pool["attack_windows"] = int(sum(t["attack_windows"] for t in tr))
        pool["attack_detected"] = int(sum(t["attack_detected"] for t in tr))
        pool["attack_recall"] = pool["attack_detected"] / pool["attack_windows"]
        pool["normal_windows"] = int(sum(t["normal_windows"] for t in tr))
        pool["normal_correct"] = int(sum(t["normal_correct"] for t in tr))
        pool["normal_fpr"] = 1 - pool["normal_correct"] / pool["normal_windows"]
        pool["normal_fpr_wilson95"] = wilson(pool["normal_windows"] - pool["normal_correct"], pool["normal_windows"])
        # pooled confusion over 5 classes (v8 traces have dict cm by class names; v7 same format)
        cm = np.zeros((5, 5), dtype=np.int64)
        ok_cm = True
        for t in tr:
            c = t.get("confusion_matrix")
            if not isinstance(c, dict) or not all(k in c for k in CLASSES) or not all(k in c[CLASSES[0]] for k in CLASSES):
                ok_cm = False; break
            for i, a in enumerate(CLASSES):
                for j, b in enumerate(CLASSES):
                    cm[i, j] += int(c[a][b])
        if ok_cm:
            pool["confusion_matrix"] = cm.tolist()
            pool["macro_f1"] = macro_f1_from_cm(cm)
            per = {}
            for i, a in enumerate(CLASSES):
                tp = cm[i, i]; fp = cm[:, i].sum() - tp; fn = cm[i].sum() - tp
                P = tp / (tp + fp) if (tp + fp) else 0.0
                R = tp / (tp + fn) if (tp + fn) else 0.0
                F = 2 * P * R / (P + R) if (P + R) else 0.0
                per[a] = {"support": int(cm[i].sum()), "P": float(P), "R": float(R), "F1": float(F)}
            pool["per_class"] = per
        pool["exposure_s"] = int(sum(t["normal_windows"] + t["attack_windows"] for t in tr))
        pool["fa_per_hour"] = (pool["normal_windows"] - pool["normal_correct"]) / (pool["normal_windows"] / 3600.0)
        pool["fa_per_hour_wilson95"] = [x * 3600 for x in pool["normal_fpr_wilson95"]]
        accs = [t["accuracy"] for t in tr]
        pool["per_trace_acc_mean"] = float(np.mean(accs)); pool["per_trace_acc_sd"] = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        pool["per_trace_acc_min"] = float(np.min(accs)); pool["per_trace_acc_max"] = float(np.max(accs))
        mf = [t["macro_f1"] for t in tr if t.get("macro_f1") is not None]
        if mf:
            pool["per_trace_macro_f1_mean"] = float(np.mean(mf)); pool["per_trace_macro_f1_sd"] = float(np.std(mf, ddof=1)) if len(mf) > 1 else 0.0
    out["pooled"] = pool
    json.dump(out, open(os.path.join(HERE, "results", "online_summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("traces:", len(tr), "pooled acc %.4f (%d/%d) macroF1 %s fa/h %.2f" % (
        pool.get("accuracy", 0), pool.get("correct", 0), pool.get("labeled", 0), pool.get("macro_f1"), pool.get("fa_per_hour", 0)))
    for t in tr:
        print(" ", t["tag"], t["labeled"], t["correct"], "acc %.4f" % t["accuracy"], "F1", t.get("macro_f1"), "atkRec", t["attack_recall"], "FPR", t["normal_fpr"], "fa/h %.1f" % t["fa_per_hour"], "p50", t["p50_ms"], "p95", t["p95_ms"], t.get("p99_ms"))
    if out["normal"]:
        n = out["normal"]
        print("normal-only:", n["labeled"], n["correct"], "acc", n["accuracy"], "FA", n["false_alarms"], "of", n["normal_windows"], "FPR", n["normal_fpr"], n["fpr_wilson95"], "preds", n["predicted_counts"])


if __name__ == "__main__":
    main()
