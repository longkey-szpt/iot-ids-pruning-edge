#!/usr/bin/env python3
"""v6 read-only online audit: event-grounded primary metrics + legacy phase-centre metrics."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C  # noqa: E402

RES = os.path.join(C.ROOT, "results")


def main():
    rep = json.load(open(os.path.join(RES, "online_report.json"), encoding="utf-8"))
    alerts = [json.loads(l) for l in open(os.path.join(RES, "online_alerts.jsonl"), encoding="utf-8") if l.strip()]
    labels = json.load(open(os.path.join(RES, "online_report.json"), encoding="utf-8"))["label_windows"]
    stats = json.load(open(os.path.join(RES, "online_stats.json"), encoding="utf-8"))
    W = 1.0
    ev = rep.get("event_labels", {})
    inj_w = set(ev.get("inj_event_windows", []))
    phases = [(float(r["t_start"]), float(r["t_end"]), r["label"]) for r in labels]
    atk = [(s, e, l) for s, e, l in phases if l != "Normal"]

    def phase_center(t):
        for s, e, l in phases:
            if s <= t + 0.5 < e:
                return l
        return None

    def truth_event(t):
        ov, lab, best = 0.0, None, 0.0
        for s, e, l in atk:
            o = max(0.0, min(t + W, e) - max(t, s))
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
        if int(t) in inj_w:
            tr = "Injection"
        elif tr == "Injection":
            tr = "Normal"
        return tr

    print("stage:", rep.get("stage"), "| weights:", rep.get("weights"))
    print("traffic:", rep.get("traffic"))
    print("label_rule:", rep.get("label_rule"))
    print("postproc:", {k: rep["postproc"]["rule"].get(k) for k in ("selected", "smooth_k", "bias", "selection_rule")})
    print("windows:", stats.get("n_windows"), "packets:", stats.get("total_packets"),
          "partial:", stats.get("partial_windows"), "latency_ms:", stats.get("latency_ms"),
          "rss_peak_kb:", stats.get("rss_peak_kb"), "cpu_process_s:", stats.get("cpu_process_s"))
    print("guard:", rep.get("guard"))
    print("inj events logged:", ev.get("inj_requests_logged"), "event windows:", sorted(inj_w))
    for key in ("final", "raw", "legacy_phasecentre_final", "legacy_phasecentre_raw"):
        m = rep["metrics"][key]
        print("\n[%s] acc=%.4f (%d/%d) CI=%s | attack_recall=%.4f (%d/%d) | normal_FPR=%.4f (%d/%d) | excluded_boundary=%d | err<=1s=%d"
              % (key, m["accuracy"], m["correct"], m["n_labeled_windows"], m["accuracy_wilson95"],
                 m["attack_detection_recall"], m["attack_detected_as_non_normal"], m["attack_windows"],
                 m["normal_false_alarm_rate"], m["normal_windows"] - m["normal_correct"], m["normal_windows"],
                 m.get("boundary_windows_excluded", 0), m["errors_within_1s_of_boundary"]))
        print("   per-class:", {c: (v["support"], v["recall"], v["precision"], v["f1"]) for c, v in m["per_class"].items()})
        cm = m["confusion_matrix"]
        print("   confusion (truth->pred):", {c: {d: v for d, v in cm[c].items() if v} for c in cm if sum(cm[c].values())})

    # event-grounded error list with context
    print("\nEvent-grounded errors (final predicted):")
    errs = []
    for a in alerts:
        tr = truth_event(a["window_start"])
        if tr is None or tr == "outside_recorded_windows":
            continue
        if a["predicted"] != tr:
            errs.append({"window_start": a["window_start"], "truth": tr, "pred": a["predicted"],
                         "raw_pred": a["raw_predicted"], "packet_count": a["packet_count"],
                         "inj_req_window": int(a["window_start"]) in inj_w,
                         "logits": a.get("logits")})
            print("  ", a["window_start"], tr, "->", a["predicted"], "(raw", a["raw_predicted"] + ")",
                  "pkts", a["packet_count"], "inj_ev_win", int(a["window_start"]) in inj_w)
    # per-phase breakdown (event truth)
    by_phase = defaultdict(lambda: defaultdict(int))
    n_phase = defaultdict(lambda: defaultdict(int))
    for a in alerts:
        ph = phase_center(a["window_start"]) or "outside"
        tr = truth_event(a["window_start"])
        if tr is None:
            by_phase[ph]["excluded"] += 1
            continue
        n_phase[ph][tr] += 1
        by_phase[ph]["ok" if a["predicted"] == tr else "err"] += 1
    print("\nPer recorded phase (event truth):")
    for ph in n_phase:
        print("  ", ph, "truth:", dict(n_phase[ph]), "ok/err/excl:", dict(by_phase[ph]))

    out = {"stage": "review_online_v6", "timestamp": C.now(), "n_alerts": len(alerts),
           "errors_event_grounded": errs}
    C.save_json(os.path.join(RES, "review_online_v6.json"), out)


if __name__ == "__main__":
    main()
