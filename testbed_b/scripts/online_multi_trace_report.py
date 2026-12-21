#!/usr/bin/env python3
"""Aggregate independent online traces (results/online_runs/trace*/online_report.json).

Reports per-trace metrics, pooled metrics (Wilson 95% CI) and per-trace mean +/- SD,
plus a per-phase breakdown (event-grounded truth) for trace 2. Read-only on reports.
Writes results/online_multi_trace_report.json.
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
CLASSES = ["DDoS", "Information_Gathering", "Injection", "MITM", "Normal"]


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    ph = k / n
    den = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, cen - hw), 4), round(min(1.0, cen + hw), 4)]


def wilson_noclip(k, n):
    """Unrounded Wilson CI (used for pooled multi-trace reporting)."""
    if n == 0:
        return [0.0, 0.0]
    z = 1.96
    ph = k / n
    den = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [max(0.0, cen - hw), min(1.0, cen + hw)]


def iou_truth_factory(labels, inj_windows, W=1.0):
    labs = sorted(labels, key=lambda r: float(r["t_start"]))
    t_lo, t_hi = float(labs[0]["t_start"]), float(labs[-1]["t_end"])
    atk = [(float(r["t_start"]), float(r["t_end"]), r["label"]) for r in labs if r["label"] != "Normal"]

    def truth(t):
        if t < t_lo or t >= t_hi:
            return "outside"
        we = t + W
        ov, lab, best = 0.0, None, 0.0
        for s, e, l in atk:
            o = max(0.0, min(we, e) - max(t, s))
            ov += o
            if o > best:
                best, lab = o, l
        frac = min(1.0, ov / W)
        if frac >= 0.9:
            tr = lab
        elif frac <= 0.1:
            tr = "Normal"
        else:
            return None
        if int(t) in inj_windows:
            tr = "Injection"
        elif tr == "Injection":
            tr = "Normal"
        return tr

    return truth, labs


def per_phase(trace_dir):
    rep = json.load(open(os.path.join(trace_dir, "online_report.json"), encoding="utf-8"))
    alerts = [json.loads(l) for l in open(os.path.join(trace_dir, "online_alerts.jsonl"), encoding="utf-8") if l.strip()]
    labels = [json.loads(l) for l in open(os.path.join(trace_dir, "online_labels.jsonl"), encoding="utf-8") if l.strip()]
    inj_windows = set()
    for p in glob.glob(os.path.join(trace_dir, "logs", "online_inj_events_*.log")):
        for line in open(p, encoding="utf-8"):
            t = line.split()
            if len(t) == 3 and t[0] == "INJ_REQ":
                inj_windows.add(int(math.floor((float(t[1]) + float(t[2])) / 2.0)))
    truth, labs = iou_truth_factory(labels, inj_windows)
    rows = []
    for r in sorted(labs, key=lambda r: float(r["t_start"])):
        if r["label"] == "Normal":
            continue
        s, e, lab = float(r["t_start"]), float(r["t_end"]), r["label"]
        m = re.search(r"round=(\d+)", r.get("tool", ""))
        rnd = int(m.group(1)) if m else None
        ok = tot = atk_ok = 0
        for a in alerts:
            ws = a["window_start"]
            if not (s <= ws + 0.5 < e):
                continue
            tr = truth(ws)
            if tr is None or tr == "outside":
                continue
            tot += 1
            ok += int(a["predicted"] == tr)
            if tr != "Normal":
                atk_ok += int(a["predicted"] != "Normal")
        rows.append({"label": lab, "round": rnd, "t_start": s, "t_end": e,
                     "windows_center_in_phase": tot, "correct": ok,
                     "accuracy": round(ok / tot, 4) if tot else None})
    return rows


def main():
    paths = sorted(glob.glob(os.path.join(RESULTS, "online_runs", "trace*", "online_report.json")))
    if not paths:
        raise SystemExit("no trace reports found under results/online_runs/")
    traces, cm_pool = [], {c: {d: 0 for d in CLASSES} for c in CLASSES}
    for p in paths:
        d = os.path.dirname(p)
        name = os.path.basename(d)
        rep = json.load(open(p, encoding="utf-8"))
        m = rep["metrics"]["final"]
        ml = rep["metrics"]["legacy_phasecentre_final"]
        st = rep.get("device_stats", {})
        traces.append({
            "trace": name,
            "correct": m["correct"], "n": m["n_labeled_windows"],
            "accuracy": m["accuracy"], "accuracy_wilson95": m["accuracy_wilson95"],
            "boundary_windows_excluded": m["boundary_windows_excluded"],
            "attack_detected": m["attack_detected_as_non_normal"], "attack_windows": m["attack_windows"],
            "attack_recall": m["attack_detection_recall"],
            "normal_correct": m["normal_correct"], "normal_windows": m["normal_windows"],
            "normal_fpr": m["normal_false_alarm_rate"],
            "legacy_phasecentre_accuracy": ml["accuracy"],
            "legacy_phasecentre_correct": ml["correct"], "legacy_phasecentre_n": ml["n_labeled_windows"],
            "latency_p50_ms": st.get("latency_ms", {}).get("p50"),
            "latency_p95_ms": st.get("latency_ms", {}).get("p95"),
            "rss_peak_kb": st.get("rss_peak_kb"), "cpu_process_s": st.get("cpu_process_s"),
            "n_windows": st.get("n_windows"), "total_packets": st.get("total_packets"),
            "guard_post_ok": rep.get("guard", {}).get("post_ok"),
            "per_class": m["per_class"], "confusion_matrix": m["confusion_matrix"],
        })
        for c in CLASSES:
            for d2 in CLASSES:
                cm_pool[c][d2] += m["confusion_matrix"][c][d2]

    ok = sum(t["correct"] for t in traces)
    n = sum(t["n"] for t in traces)
    atk_ok = sum(t["attack_detected"] for t in traces)
    atk_n = sum(t["attack_windows"] for t in traces)
    nrm_ok = sum(t["normal_correct"] for t in traces)
    nrm_n = sum(t["normal_windows"] for t in traces)
    per_pool = {}
    for c in CLASSES:
        tp = cm_pool[c][c]
        fp = sum(cm_pool[d][c] for d in CLASSES) - tp
        fn = sum(cm_pool[c][d] for d in CLASSES) - tp
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        per_pool[c] = {"support": tp + fn, "recall": round(rc, 4), "precision": round(pr, 4), "f1": round(f1, 4)}
    accs = [t["accuracy"] for t in traces]
    acc_n = [t["correct"] / t["n"] for t in traces]
    mean = sum(acc_n) / len(acc_n)
    sd = (sum((a - mean) ** 2 for a in acc_n) / (len(acc_n) - 1)) ** 0.5 if len(acc_n) > 1 else 0.0
    w_pool = wilson_noclip(ok, n)
    pooled = {
        "n_traces": len(traces), "correct": ok, "n_labeled_windows": n,
        "accuracy": round(ok / n, 4), "accuracy_wilson95": [round(w_pool[0], 4), round(w_pool[1], 4)],
        "attack_detected": atk_ok, "attack_windows": atk_n,
        "attack_recall": round(atk_ok / atk_n, 4),
        "normal_correct": nrm_ok, "normal_windows": nrm_n,
        "normal_fpr": round((nrm_n - nrm_ok) / nrm_n, 4),
        "per_class": per_pool, "confusion_matrix": cm_pool,
    }
    multi = {
        "stage": "online_multi_trace_report_v1",
        "plan": "ONLINE_TRACE2_PLAN.md",
        "protocol": "frozen v6 bundle (M2 fold-0 seed 42 weights, raw postproc, 32-feature schema, 1 s windows, "
                    "event-grounded primary labels; legacy phase-centre reported alongside)",
        "per_trace_mean_sd": {"accuracy_mean": round(mean, 4), "accuracy_sd": round(sd, 4),
                              "n_traces": len(traces),
                              "legacy_accuracy_mean": round(sum(t["legacy_phasecentre_accuracy"] for t in traces) / len(traces), 4)},
        "pooled": pooled,
        "traces": traces,
        "trace2_per_phase": per_phase(os.path.join(RESULTS, "online_runs", "trace2_seed409"))
        if os.path.isdir(os.path.join(RESULTS, "online_runs", "trace2_seed409")) else [],
    }
    out = os.path.join(RESULTS, "online_multi_trace_report.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(multi, fh, ensure_ascii=False, indent=1)
    print(f"[multi] traces={len(traces)} pooled {ok}/{n} = {ok/n:.4f} CI {pooled['accuracy_wilson95']} "
          f"attack {atk_ok}/{atk_n} = {atk_ok/atk_n:.4f} normal_fpr {(nrm_n-nrm_ok)}/{nrm_n}")
    for t in traces:
        print(f"[multi]   {t['trace']}: {t['correct']}/{t['n']} = {t['accuracy']:.4f} CI {t['accuracy_wilson95']} "
              f"legacy={t['legacy_phasecentre_accuracy']:.4f} ({t['legacy_phasecentre_correct']}/{t['legacy_phasecentre_n']}) "
              f"p50={t['latency_p50_ms']} rss={t['rss_peak_kb']}kB")
    print(f"[multi] per-trace mean={mean:.4f} sd={sd:.4f}; pooled per-class: "
          + ", ".join(f"{c} R={per_pool[c]['recall']:.3f}" for c in CLASSES))
    if multi["trace2_per_phase"]:
        print("[multi] trace2 per-phase:", [(r["label"], r["round"], r["correct"], r["windows_center_in_phase"]) for r in multi["trace2_per_phase"]])
    print(f"[multi] wrote {out}")


if __name__ == "__main__":
    main()
