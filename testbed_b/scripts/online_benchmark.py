#!/usr/bin/env python3
"""Workstation-side orchestrator for the Pi ONLINE inference measurement.

Starts the device-side live chain (tcpdump -> pcap_features -> scaler ->
edge_infer) and, in parallel, generates normal background + one bounded DDoS
burst inside the ISOLATED netns+veth topology. Records labels from real tool
start/stop instants, then pulls back alerts/stats and writes a report.

    python scripts/online_benchmark.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C  # noqa: E402

UP = "/home/lk/testbed_b"
ROOT = C.ROOT
FEAT = os.path.join(ROOT, "data", "features")


def main():
    cfg = C.load_config()
    iso, cap = cfg["isolated"], cfg["capture"]
    assert os.path.isfile(os.path.join(FEAT, "m2_weights.npz")), "run train_m2.py first"
    pp_path = os.path.join(FEAT, "deploy_postproc.json")
    if not os.path.isfile(pp_path):
        raise RuntimeError("missing data/features/deploy_postproc.json; run select_postproc first")
    pp = json.load(open(pp_path, encoding="utf-8"))
    smooth_k = int(pp.get("smooth_k", 1))
    guard_log = os.path.join(C.RESULTS, "guard_log.jsonl")
    baseline = C.measure_baseline(cfg)
    if not C.baseline_ok(baseline):
        raise RuntimeError(".102 baseline unhealthy, abort online benchmark")
    ok0, _ = C.guard_check(cfg, baseline, guard_log, phase="online_pre")
    assert ok0

    uploads = [
        (os.path.join(FEAT, "m2_weights.npz"), f"{UP}/scripts/m2_weights.npz"),
        (os.path.join(FEAT, "deploy_postproc.json"), f"{UP}/scripts/deploy_postproc.json"),
        (os.path.join(ROOT, "feature_schema.json"), f"{UP}/scripts/feature_schema.json"),
        (os.path.join(ROOT, "scripts", "online_infer.py"), f"{UP}/scripts/online_infer.py"),
        (os.path.join(ROOT, "scripts", "online_traffic.sh"), f"{UP}/scripts/online_traffic.sh"),
        (os.path.join(ROOT, "scripts", "background.sh"), f"{UP}/scripts/background.sh"),
        (os.path.join(ROOT, "scripts", "attacks.sh"), f"{UP}/scripts/attacks.sh"),
        (os.path.join(ROOT, "scripts", "mitm_arp.py"), f"{UP}/scripts/mitm_arp.py"),
        (os.path.join(ROOT, "scripts", "udp_probe.py"), f"{UP}/scripts/udp_probe.py"),
        (os.path.join(ROOT, "scripts", "pcap_features.py"), f"{UP}/scripts/pcap_features.py"),
        (os.path.join(ROOT, "scripts", "edge_infer.py"), f"{UP}/scripts/edge_infer.py"),
    ]
    for local, remote in uploads:
        C.pi_file(cfg, remote, local, "put")

    pi_out = C.pi(cfg, f"""
set -e
cd {UP}
mkdir -p results logs
rm -f {UP}/STOP
SUDO() {{ echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }}
SUDO python3 scripts/online_infer.py --iface {iso['capture_iface']} \\
    --weights scripts/m2_weights.npz --schema scripts/feature_schema.json \\
    --duration 300 --bpf '{cap['bpf']}' --snaplen {cap['snaplen']} \\
    --smooth-k {smooth_k} --bias-json scripts/deploy_postproc.json \\
    --out results/online_alerts.jsonl --stats results/online_stats.json \\
    > logs/online_infer.log 2>&1 &
INFER_PID=$!
sleep 2
bash scripts/online_traffic.sh 280 {UP} {iso['victim_ip']} {iso['peer_ip']} \\
    {iso['http_port']} results/online_labels.jsonl \\
    > logs/online_traffic.log 2>&1
wait "$INFER_PID" || true
echo ONLINE_BENCH_DONE
""", timeout=520)
    with open(os.path.join(C.LOGS, "online_pi.log"), "w", encoding="utf-8") as fh:
        fh.write(pi_out)

    pulls = [
        (f"{UP}/results/online_alerts.jsonl", "results/online_alerts.jsonl"),
        (f"{UP}/results/online_stats.json", "results/online_stats.json"),
        (f"{UP}/results/online_labels.jsonl", "results/online_labels.jsonl"),
        (f"{UP}/logs/online_infer.log", "logs/online_infer.log"),
        (f"{UP}/logs/online_traffic.log", "logs/online_traffic.log"),
        (f"{UP}/logs/online_attack_DDoS.log", "logs/online_attack_DDoS.log"),
        (f"{UP}/logs/online_attack_Injection.log", "logs/online_attack_Injection.log"),
        (f"{UP}/logs/online_attack_MITM.log", "logs/online_attack_MITM.log"),
        (f"{UP}/logs/online_attack_Information_Gathering.log", "logs/online_attack_Information_Gathering.log"),
        (f"{UP}/logs/online_background.log", "logs/online_background.log"),
    ]
    for remote, local in pulls:
        try:
            C.pi_file(cfg, remote, os.path.join(ROOT, local), "get")
        except Exception as e:                                   # noqa: BLE001
            print(f"[online] pull failed {local}: {e}", file=sys.stderr)

    # pull every injected-request event log written by attacks.sh (phase indices vary per trace)
    for fn in glob.glob(os.path.join(C.LOGS, "online_inj_events_*.log")):
        os.remove(fn)
    try:
        listing = C.pi(cfg, f"ls {UP}/logs/online_inj_events_*.log 2>/dev/null || true")
        for line in listing.split():
            line = line.strip()
            if line.endswith(".log"):
                C.pi_file(cfg, line, os.path.join(C.LOGS, os.path.basename(line)), "get")
    except Exception as e:                                       # noqa: BLE001
        print(f"[online] pull failed inj events: {e}", file=sys.stderr)

    ok1, _ = C.guard_check(cfg, baseline, guard_log, phase="online_post")
    with open(os.path.join(C.RESULTS, "online_stats.json"), "r", encoding="utf-8") as fh:
        stats = json.load(fh)
    alerts = [json.loads(l) for l in open(os.path.join(C.RESULTS, "online_alerts.jsonl"),
                                          encoding="utf-8") if l.strip()]
    labels = [json.loads(l) for l in open(os.path.join(C.RESULTS, "online_labels.jsonl"),
                                          encoding="utf-8") if l.strip()]
    W = float(cap["window_s"])
    classes = cfg["classes_alphabetical"]
    lab_sorted = sorted(labels, key=lambda r: float(r["t_start"]))
    bounds = [float(r["t_start"]) for r in lab_sorted] + [float(lab_sorted[-1]["t_end"])]
    t_lo, t_hi = float(lab_sorted[0]["t_start"]), float(lab_sorted[-1]["t_end"])
    attack_phases = [(float(r["t_start"]), float(r["t_end"]), r["label"]) for r in lab_sorted
                     if r["label"] != "Normal"]

    # ---- injection request send intervals logged on the Pi by attacks.sh (v6) ----
    inj_events = []
    for p in sorted(glob.glob(os.path.join(C.LOGS, "online_inj_events_*.log"))):
        for line in open(p, encoding="utf-8"):
            t = line.split()
            if len(t) == 3 and t[0] == "INJ_REQ":
                inj_events.append((float(t[1]), float(t[2])))
    # one window per request = the 1-s epoch window containing the request-send midpoint
    inj_event_windows = sorted({int(math.floor((a + b) / 2.0)) for a, b in inj_events})

    def phase_of(t):
        for r in labels:
            if float(r["t_start"]) <= t + W / 2 < float(r["t_end"]):
                return r["label"]
        return "outside_recorded_windows"

    def truth_legacy(t):
        """v2-v5 rule (reported for transparency): window attributed by its centre."""
        return phase_of(t)

    def truth_event(t):
        """v6 primary (V6_PLAN.md): offline-aligned overlap rule + event override."""
        if t < t_lo or t >= t_hi:
            return "outside_recorded_windows"
        ws, we = t, t + W
        ov, lab, best = 0.0, None, 0.0
        for s, e, l in attack_phases:
            o = max(0.0, min(we, e) - max(ws, s))
            ov += o
            if o > best:
                best, lab = o, l
        frac = min(1.0, ov / W)
        if frac >= 0.9:
            truth = lab
        elif frac <= 0.1:
            truth = "Normal"
        else:
            return None  # boundary window excluded (same rule as offline dataset labels)
        if int(t) in inj_event_windows:
            truth = "Injection"
        elif truth == "Injection":
            truth = "Normal"
        return truth

    def metrics_for(pred_key, truth_fn):
        cm = {c: {d: 0 for d in classes} for c in classes}
        support = {c: 0 for c in classes}
        ok = tot = excluded = 0
        atk_ok = atk_n = 0
        nrm_ok = nrm_n = 0
        err_b1 = 0
        for a in alerts:
            truth = truth_fn(a["window_start"])
            if truth is None:
                excluded += 1
                continue
            if truth == "outside_recorded_windows":
                continue
            pred = a[pred_key]
            tot += 1
            cm[truth][pred] += 1
            support[truth] += 1
            ok += int(pred == truth)
            if truth == "Normal":
                nrm_n += 1
                nrm_ok += int(pred == "Normal")
            else:
                atk_n += 1
                atk_ok += int(pred != "Normal")
            if pred != truth:
                ws, we = a["window_start"], a["window_start"] + W
                if min(min(abs(ws - b), abs(we - b)) for b in bounds) <= 1.0:
                    err_b1 += 1

        def wilson(k, n):
            if n == 0:
                return [0.0, 0.0]
            z = 1.96; ph = k / n
            den = 1 + z * z / n
            cen = (ph + z * z / (2 * n)) / den
            hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
            return [round(max(0.0, cen - hw), 4), round(min(1.0, cen + hw), 4)]

        per = {}
        for c in classes:
            tp = cm[c][c]
            fp = sum(cm[d][c] for d in classes) - tp
            fn = sum(cm[c][d] for d in classes) - tp
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
            per[c] = {"support": support[c], "recall": round(rc, 4), "precision": round(pr, 4),
                      "f1": round(f1, 4)}
        return {
            "n_labeled_windows": tot, "correct": ok,
            "boundary_windows_excluded": excluded,
            "accuracy": round(ok / tot, 4) if tot else 0.0,
            "accuracy_wilson95": wilson(ok, tot),
            "attack_windows": atk_n, "attack_detected_as_non_normal": atk_ok,
            "attack_detection_recall": round(atk_ok / atk_n, 4) if atk_n else 0.0,
            "attack_recall_wilson95": wilson(atk_ok, atk_n),
            "normal_windows": nrm_n, "normal_correct": nrm_ok,
            "normal_false_alarm_rate": round((nrm_n - nrm_ok) / nrm_n, 4) if nrm_n else 0.0,
            "errors_within_1s_of_boundary": err_b1,
            "per_class": per, "confusion_matrix": cm,
        }

    metrics = {
        "final": metrics_for("predicted", truth_event),
        "raw": metrics_for("raw_predicted", truth_event),
        "legacy_phasecentre_final": metrics_for("predicted", truth_legacy),
        "legacy_phasecentre_raw": metrics_for("raw_predicted", truth_legacy),
    }

    timeline = {}
    for a in alerts:
        p = phase_of(a["window_start"])
        timeline.setdefault(p, {"windows": 0, "predicted_counts": {}, "raw_predicted_counts": {}})
        timeline[p]["windows"] += 1
        d = timeline[p]["predicted_counts"]
        d[a["predicted"]] = d.get(a["predicted"], 0) + 1
        dr = timeline[p]["raw_predicted_counts"]
        dr[a["raw_predicted"]] = dr.get(a["raw_predicted"], 0) + 1

    desc_path = os.path.join(ROOT, "scripts", "online_traffic_desc.txt")
    traffic_desc = (open(desc_path, encoding="utf-8").read().strip() if os.path.isfile(desc_path) else
                    "v6 prospective trace: background.sh seed 307 for 280 s + nine 16 s attack phases "
                    "from deploy fold-0 v6 HELD-OUT test group G0")
    report = {
        "stage": "online_benchmark_v6", "timestamp": C.now(),
        "topology": "isolated-netns-veth (fallback)",
        "device": "Raspberry Pi 5 (1 GB), Python 3.13.5, numpy 2.2.4; no torch/onnxruntime/shap",
        "chain": "tcpdump -U -w - -> pcap_features.py (streaming 1 s epoch windows) "
                 "-> schema scaler -> edge_infer.forward -> pre-registered causal post-processing -> alert",
        "weights": "data/features/m2_weights.npz (M2-v6 fold-0 pruned + class-balanced val-selected fine-tune, trained on event-grounded labels)",
        "postproc": {"file": "data/features/deploy_postproc.json", "rule": pp},
        "iface": iso["capture_iface"], "bpf": cap["bpf"], "snaplen": cap["snaplen"],
        "traffic": traffic_desc,
        "label_rule": "PRIMARY (v6, event-grounded): same overlap rule as the offline dataset "
                      "(attack overlap >= 0.9 -> phase label; <= 0.1 -> Normal; between -> boundary window excluded) "
                      "+ Injection override: window containing an injected request (send-interval midpoint) -> "
                      "Injection; Injection phase window with no request -> Normal. LEGACY (v2-v5, reported for "
                      "transparency): window attributed by its centre (start+0.5 s) to recorded phase.",
        "event_labels": {"inj_requests_logged": len(inj_events),
                         "inj_event_windows": inj_event_windows},
        "metrics": metrics,
        "label_windows": labels,
        "device_stats": stats,
        "alert_timeline_by_recorded_phase": timeline,
        "guard": {"pre_ok": ok0, "post_ok": ok1,
                  "log": "results/guard_log.jsonl (phases online_pre / online_post)"},
        "outputs": ["results/online_alerts.jsonl", "results/online_stats.json",
                    "results/online_labels.jsonl", "results/online_report.json"],
        "scope_statement": "Edge-side ONLINE PROTOTYPE prospective measurement on the self-built isolated "
                           "testbed (single 280 s trace, 9 phases from deploy fold-0 held-out rounds). "
                           "It reports live-chain accuracy/latency/memory for this prototype; it is NOT "
                           "validation on a real IoT network and NOT comparable with M1.",
    }
    C.save_json(os.path.join(C.RESULTS, "online_report.json"), report)
    print(f"[online] windows={stats['n_windows']} packets={stats['total_packets']} "
          f"p50={stats['latency_ms']['p50']:.2f}ms p95={stats['latency_ms']['p95']:.2f}ms "
          f"rss={stats['rss_peak_kb']}kB cpu_s={stats['cpu_process_s']} guard_post_ok={ok1}")
    m = metrics["final"]
    print(f"[online] FINAL (event-grounded v6) acc={m['accuracy']:.4f} ({m['correct']}/{m['n_labeled_windows']}) "
          f"CI={m['accuracy_wilson95']} attack_recall={m['attack_detection_recall']:.4f} "
          f"normal_FPR={m['normal_false_alarm_rate']:.4f} excluded_boundary={m['boundary_windows_excluded']}")
    mr = metrics["raw"]
    print(f"[online] RAW   (event-grounded v6) acc={mr['accuracy']:.4f} ({mr['correct']}/{mr['n_labeled_windows']}) "
          f"attack_recall={mr['attack_detection_recall']:.4f}")
    ml = metrics["legacy_phasecentre_final"]
    print(f"[online] LEGACY (phase-centre v5 rule) acc={ml['accuracy']:.4f} "
          f"({ml['correct']}/{ml['n_labeled_windows']}) attack_recall={ml['attack_detection_recall']:.4f} "
          f"normal_FPR={ml['normal_false_alarm_rate']:.4f}")
    print(f"[online] injection events logged={len(inj_events)} event_windows={len(inj_event_windows)}")
    print("[online] phases:", {k: v["windows"] for k, v in timeline.items()})
    return report


if __name__ == "__main__":
    main()
