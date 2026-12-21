#!/usr/bin/env python3
"""Read-only detailed audit of results/online_report.json + online_alerts/labels (v4)."""
from __future__ import annotations

import json
import os
from collections import Counter, defaultdict

TB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(TB)

rep = json.load(open("results/online_report.json", encoding="utf-8"))
al = [json.loads(x) for x in open("results/online_alerts.jsonl", encoding="utf-8") if x.strip()]
labs = sorted([json.loads(x) for x in open("results/online_labels.jsonl", encoding="utf-8") if x.strip()],
              key=lambda r: r["t_start"])
print("stage:", rep["stage"], "postproc:", rep.get("postproc"))
stats = rep["device_stats"]
print("windows:", stats["n_windows"], "packets:", stats["total_packets"],
      "partial:", stats.get("n_partial_windows"))
print("latency ms:", stats["latency_ms"])
print("rss_peak_kb:", stats["rss_peak_kb"], "cpu_s:", stats["cpu_process_s"],
      "cpu_frac:", stats["cpu_fraction_of_wall"])
print("postproc:", stats.get("postproc"))
print("guard:", rep["guard"])


def attr(t):
    for l in labs:
        if l["t_start"] <= t + 0.5 < l["t_end"]:
            return l["label"]
    return "outside"


bounds = [l["t_start"] for l in labs] + [labs[-1]["t_end"]]
print("\nlabels / phases:")
for l in labs:
    print(f"  {l['label']:22s} {l['t_start']:.2f}..{l['t_end']:.2f} "
          f"({l['t_end'] - l['t_start']:.1f}s) {l.get('tool', '')[:70]}")

for key in ("predicted", "raw_predicted"):
    ok = tot = 0
    conf = defaultdict(Counter)
    errs = []
    for a in al:
        y = attr(a["window_start"])
        if y == "outside":
            continue
        p = a[key]
        tot += 1
        ok += int(p == y)
        conf[y][p] += 1
        if p != y:
            ws, we = a["window_start"], a["window_start"] + 1.0
            dist = min(min(abs(ws - b), abs(we - b)) for b in bounds)
            errs.append((y, p, round(a["window_start"], 2), round(dist, 2), a["packet_count"]))
    print(f"\n{key}: acc {ok}/{tot} = {ok/tot:.4f}")
    for y in ("DDoS", "Information_Gathering", "Injection", "MITM", "Normal"):
        if y in conf:
            print(f"  truth {y:22s} n={sum(conf[y].values()):3d} -> {dict(conf[y])}")
    print("  errors:", len(errs))
    for e in errs:
        print("   ", e)

m = rep["metrics"]["final"]
print("\nfinal metrics: acc", m["accuracy"], "CI", m["accuracy_wilson95"],
      "attack recall", m["attack_detection_recall"], "normal FPR", m["normal_false_alarm_rate"],
      "boundary errors", m["errors_within_1s_of_boundary"])
print("per class:", {k: (v["support"], v["recall"], v["precision"], v["f1"]) for k, v in m["per_class"].items()})
print("raw metrics: acc", rep["metrics"]["raw"]["accuracy"],
      "attack recall", rep["metrics"]["raw"]["attack_detection_recall"],
      "normal FPR", rep["metrics"]["raw"]["normal_false_alarm_rate"])
print("\nper-phase final predictions:")
for p, v in rep["alert_timeline_by_recorded_phase"].items():
    print(" ", p, v["windows"], "final", v["predicted_counts"], "raw", v.get("raw_predicted_counts"))
