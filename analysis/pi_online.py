#!/usr/bin/env python3
"""v8 Pi prospective trace / long normal-background orchestrator (workstation side).

Frozen bundle = v6 M2 fold-0 deployment (weights m2_weights.npz, schema 6.0,
raw post-processing). No model/rule change across traces.

    python pi_online.py trace  --tag trace3_s503 --bgseed 503 \
        --phases "Info:53,Inj:80,DDoS:58,MITM:70,DDoS:62,Inj:66,Info:72,MITM:60,DDoS:76"
    python pi_online.py normal --tag normal_s601 --bgseed 601 --seconds 1800
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TB = os.path.join(ROOT, "testbed_b")
sys.path.insert(0, os.path.join(TB, "scripts"))
import tb_common as C  # noqa: E402

UP = "/home/lk/testbed_b"
FEAT = os.path.join(TB, "data", "features")
OUTROOT = os.path.join(HERE, "online_traces")
LBLMAP = {"Info": "Information_Gathering", "Inj": "Injection", "DDoS": "DDoS", "MITM": "MITM"}
STATIC = [
    (os.path.join(FEAT, "m2_weights.npz"), f"{UP}/scripts/m2_weights.npz"),
    (os.path.join(FEAT, "deploy_postproc.json"), f"{UP}/scripts/deploy_postproc.json"),
    (os.path.join(TB, "feature_schema.json"), f"{UP}/scripts/feature_schema.json"),
    (os.path.join(TB, "scripts", "online_infer.py"), f"{UP}/scripts/online_infer.py"),
    (os.path.join(TB, "scripts", "background.sh"), f"{UP}/scripts/background.sh"),
    (os.path.join(TB, "scripts", "attacks.sh"), f"{UP}/scripts/attacks.sh"),
    (os.path.join(TB, "scripts", "mitm_arp.py"), f"{UP}/scripts/mitm_arp.py"),
    (os.path.join(TB, "scripts", "udp_probe.py"), f"{UP}/scripts/udp_probe.py"),
    (os.path.join(TB, "scripts", "pcap_features.py"), f"{UP}/scripts/pcap_features.py"),
    (os.path.join(TB, "scripts", "edge_infer.py"), f"{UP}/scripts/edge_infer.py"),
    (os.path.join(TB, "scripts", "online_traffic_gen.sh"), f"{UP}/scripts/online_traffic_gen.sh"),
]


def wilson(k, n):
    if n == 0:
        return [0.0, 0.0]
    z = 1.96; ph = k / n; den = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / den
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, cen - hw), 4), round(min(1.0, cen + hw), 4)]


def analyze(outdir, labels, alerts, inj_events, classes, W=1.0):
    lab_sorted = sorted(labels, key=lambda r: float(r["t_start"]))
    bounds = [float(r["t_start"]) for r in lab_sorted] + [float(lab_sorted[-1]["t_end"])]
    t_lo, t_hi = float(lab_sorted[0]["t_start"]), float(lab_sorted[-1]["t_end"])
    attack_phases = [(float(r["t_start"]), float(r["t_end"]), r["label"]) for r in lab_sorted
                     if r["label"] != "Normal"]
    inj_windows = sorted({int(math.floor((a + b) / 2.0)) for a, b in inj_events})

    def truth_event(t):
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
            return None
        if int(t) in inj_windows:
            truth = "Injection"
        elif truth == "Injection":
            truth = "Normal"
        return truth

    def phase_of(t):
        for r in lab_sorted:
            if float(r["t_start"]) <= t + W / 2 < float(r["t_end"]):
                return r["label"]
        return "outside_recorded_windows"

    def metrics_for(pred_key, fn):
        cm = {c: {d: 0 for d in classes} for c in classes}
        support = {c: 0 for c in classes}
        ok = tot = excluded = outside = 0
        atk_ok = atk_n = nrm_ok = nrm_n = 0
        for a in alerts:
            truth = fn(a["window_start"])
            if truth is None:
                excluded += 1
                continue
            if truth == "outside_recorded_windows":
                outside += 1
                continue
            pred = a[pred_key]
            tot += 1; cm[truth][pred] += 1; support[truth] += 1; ok += int(pred == truth)
            if truth == "Normal":
                nrm_n += 1; nrm_ok += int(pred == "Normal")
            else:
                atk_n += 1; atk_ok += int(pred != "Normal")
        per = {}
        for c in classes:
            tp = cm[c][c]; fp = sum(cm[d][c] for d in classes) - tp; fnn = sum(cm[c][d] for d in classes) - tp
            pr = tp / (tp + fp) if (tp + fp) else 0.0; rc = tp / (tp + fnn) if (tp + fnn) else 0.0
            per[c] = {"support": support[c], "recall": round(rc, 4), "precision": round(pr, 4),
                      "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}
        return {"n_labeled_windows": tot, "correct": ok, "outside_recorded": outside,
                "boundary_windows_excluded": excluded,
                "accuracy": round(ok / tot, 4) if tot else 0.0,
                "accuracy_wilson95": wilson(ok, tot),
                "macro_f1": round(float(sum(v["f1"] for v in per.values()) / len(per)), 4),
                "attack_windows": atk_n, "attack_detected_as_non_normal": atk_ok,
                "attack_detection_recall": round(atk_ok / atk_n, 4) if atk_n else 0.0,
                "attack_recall_wilson95": wilson(atk_ok, atk_n),
                "normal_windows": nrm_n, "normal_correct": nrm_ok,
                "normal_false_alarm_rate": round((nrm_n - nrm_ok) / nrm_n, 4) if nrm_n else 0.0,
                "normal_fpr_wilson95": wilson(nrm_n - nrm_ok, nrm_n),
                "per_class": per, "confusion_matrix": cm}

    final_m = metrics_for("predicted", truth_event)
    legacy_m = metrics_for("predicted", phase_of)
    return {"final": final_m, "legacy_phasecentre": legacy_m,
            "events": {"inj_requests_logged": len(inj_events), "inj_event_windows": len(inj_windows)}}


def pull(cfg, outdir, tag):
    files = ["results/online_alerts.jsonl", "results/online_stats.json", "results/online_labels.jsonl",
             "logs/online_infer.log", "logs/online_traffic.log"]
    for f in files:
        try:
            C.pi_file(cfg, f"{UP}/{f}", os.path.join(outdir, os.path.basename(f)), "get")
        except Exception as e:  # noqa: BLE001
            print("[warn] pull failed", f, e, file=sys.stderr)
    # inj event logs
    try:
        listing = C.pi(cfg, f"ls {UP}/logs/online_inj_events_*.log 2>/dev/null || true")
        for line in listing.split():
            line = line.strip()
            if line.endswith(".log"):
                C.pi_file(cfg, line, os.path.join(outdir, os.path.basename(line)), "get")
    except Exception as e:  # noqa: BLE001
        print("[warn] pull inj events", e, file=sys.stderr)


def do_trace(cfg, tag, bgseed, phases, gap=12, dur=16, total=280, infer_s=300):
    outdir = os.path.join(OUTROOT, tag)
    os.makedirs(outdir, exist_ok=True)
    for local, remote in STATIC:
        C.pi_file(cfg, remote, local, "put")
    lines = []
    for item in phases.split(","):
        lab, r = item.split(":")
        lines.append(f"{LBLMAP.get(lab, lab)} {gap} {dur} {int(r)}")
    pf_local = os.path.join(outdir, "phases.txt")
    with open(pf_local, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    C.pi_file(cfg, f"{UP}/scripts/v8_phases_{tag}.txt", pf_local, "put")
    desc = ("v8 prospective trace " + tag + f": background.sh seed {bgseed} for {total} s + "
            + str(len(lines)) + " attack phases (16 s each, 12 s Normal gap) from deploy fold-0 G0: "
            + phases)
    open(os.path.join(outdir, "traffic_desc.txt"), "w", encoding="utf-8").write(desc + "\n")
    C.pi_file(cfg, f"{UP}/scripts/online_traffic_desc.txt", os.path.join(outdir, "traffic_desc.txt"), "put")

    base = C.measure_baseline(cfg)
    if not C.baseline_ok(base):
        raise RuntimeError("workstation .102 baseline unhealthy")
    ok0, _ = C.guard_check(cfg, base, os.path.join(TB, "results", "guard_log.jsonl"), phase="v8_pre_" + tag)
    assert ok0
    pi_out = C.pi(cfg, f"""
set -e
cd {UP}
mkdir -p results logs
rm -f {UP}/STOP
SUDO() {{ echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }}
SUDO python3 scripts/online_infer.py --iface br-tb \\
    --weights scripts/m2_weights.npz --schema scripts/feature_schema.json \\
    --duration {infer_s} --bpf '(ip or arp) and not (host 192.168.1.102) and not (tcp port 22)' --snaplen 96 \\
    --smooth-k 1 --bias-json scripts/deploy_postproc.json \\
    --out results/online_alerts.jsonl --stats results/online_stats.json \\
    > logs/online_infer.log 2>&1 &
INFER_PID=$!
sleep 2
bash scripts/online_traffic_gen.sh {total} {UP} 10.200.0.2 10.200.0.3 8080 results/online_labels.jsonl {bgseed} scripts/v8_phases_{tag}.txt \\
    > logs/online_traffic.log 2>&1
wait "$INFER_PID" || true
echo ONLINE_BENCH_DONE
""", timeout=infer_s + 180)
    open(os.path.join(outdir, "pi_run.log"), "w", encoding="utf-8").write(pi_out)
    ok1, _ = C.guard_check(cfg, base, os.path.join(TB, "results", "guard_log.jsonl"), phase="v8_post_" + tag)
    pull(cfg, outdir, tag)
    return finalize(cfg, outdir, tag, ok0 and ok1, desc, extra={"bgseed": bgseed, "phases": phases})


def do_normal(cfg, tag, bgseed, seconds=1800):
    outdir = os.path.join(OUTROOT, tag)
    os.makedirs(outdir, exist_ok=True)
    for local, remote in STATIC:
        C.pi_file(cfg, remote, local, "put")
    desc = f"v8 long normal-only background run {tag}: background.sh seed {bgseed} for {seconds} s"
    open(os.path.join(outdir, "traffic_desc.txt"), "w", encoding="utf-8").write(desc + "\n")
    base = C.measure_baseline(cfg)
    if not C.baseline_ok(base):
        raise RuntimeError("workstation .102 baseline unhealthy")
    ok0, _ = C.guard_check(cfg, base, os.path.join(TB, "results", "guard_log.jsonl"), phase="v8_pre_" + tag)
    assert ok0
    pi_out = C.pi(cfg, f"""
set -e
cd {UP}
mkdir -p results logs
rm -f {UP}/STOP
SUDO() {{ echo "$TB_PI_PASSWORD" | sudo -S -p '' "$@"; }}
SUDO python3 scripts/online_infer.py --iface br-tb \\
    --weights scripts/m2_weights.npz --schema scripts/feature_schema.json \\
    --duration {seconds+20} --bpf '(ip or arp) and not (host 192.168.1.102) and not (tcp port 22)' --snaplen 96 \\
    --smooth-k 1 --bias-json scripts/deploy_postproc.json \\
    --out results/online_alerts.jsonl --stats results/online_stats.json \\
    > logs/online_infer.log 2>&1 &
INFER_PID=$!
sleep 2
T0=$(date +%s.%N)
bash scripts/background.sh {seconds} 10.200.0.2 8080 {bgseed} > logs/online_background.log 2>&1
T1=$(date +%s.%N)
python3 - "$T0" "$T1" results/online_labels.jsonl {bgseed} <<'PY'
import json, sys
t0, t1, path, seed = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
with open(path, "w", encoding="utf-8") as fh:
    fh.write(json.dumps({{"t_start": t0, "t_end": t1, "label": "Normal",
                          "tool": "v2 background.sh only seed" + seed, "target": "10.200.0.2"}}) + "\\n")
PY
wait "$INFER_PID" || true
echo ONLINE_BENCH_DONE
""", timeout=seconds + 200)
    open(os.path.join(outdir, "pi_run.log"), "w", encoding="utf-8").write(pi_out)
    ok1, _ = C.guard_check(cfg, base, os.path.join(TB, "results", "guard_log.jsonl"), phase="v8_post_" + tag)
    pull(cfg, outdir, tag)
    return finalize(cfg, outdir, tag, ok0 and ok1, desc, extra={"bgseed": bgseed, "seconds": seconds})


def finalize(cfg, outdir, tag, guard_ok, desc, extra=None):
    stats = json.load(open(os.path.join(outdir, "online_stats.json"), encoding="utf-8"))
    alerts = [json.loads(l) for l in open(os.path.join(outdir, "online_alerts.jsonl"), encoding="utf-8") if l.strip()]
    labels = [json.loads(l) for l in open(os.path.join(outdir, "online_labels.jsonl"), encoding="utf-8") if l.strip()]
    inj_events = []
    for p in sorted(glob.glob(os.path.join(outdir, "online_inj_events_*.log"))):
        for line in open(p, encoding="utf-8"):
            t = line.split()
            if len(t) == 3 and t[0] == "INJ_REQ":
                inj_events.append((float(t[1]), float(t[2])))
    classes = [str(c) for c in cfg["classes_alphabetical"]]
    an = analyze(outdir, labels, alerts, inj_events, classes)
    tot_ms = [a.get("total_ms", 0.0) for a in alerts]
    tot_ms_sorted = sorted(tot_ms)
    lat = {"p50": round(alerts and float(__import__("numpy").percentile(tot_ms, 50)), 3),
           "p95": round(float(__import__("numpy").percentile(tot_ms, 95)), 3),
           "p99": round(float(__import__("numpy").percentile(tot_ms, 99)), 3),
           "mean": round(float(__import__("numpy").mean(tot_ms)), 3),
           "infer_mean": round(float(__import__("numpy").mean([a.get("infer_ms", 0.0) for a in alerts])), 3),
           "feature_mean": round(float(__import__("numpy").mean([a.get("feature_ms", 0.0) for a in alerts])), 3)}
    rep = {"tag": tag, "timestamp": C.now(), "traffic": desc, "guard_ok": bool(guard_ok),
           "extra": extra or {}, "device": "Raspberry Pi 5 (1 GB)", "bundle": "v6 frozen M2 fold-0 (m2_weights.npz)",
           "device_stats": stats, "alert_latency_ms": lat,
           "n_alerts": len(alerts), "n_partial": int(sum(1 for a in alerts if a.get("partial_window"))),
           "metrics": an, "n_inj_events": len(inj_events)}
    C.save_json(os.path.join(outdir, "report.json"), rep)
    f = an["final"]
    print(f"[{tag}] windows={len(alerts)} labeled={f['n_labeled_windows']} correct={f['correct']} "
          f"acc={f['accuracy']} macroF1={f['macro_f1']} atkRec={f['attack_detection_recall']} "
          f"normalFPR={f['normal_false_alarm_rate']}({f['normal_windows']-f['normal_correct']}/{f['normal_windows']}) "
          f"excl={f['boundary_windows_excluded']} outside={f['outside_recorded']} "
          f"p50={lat['p50']} p95={lat['p95']} p99={lat['p99']} rss={stats.get('rss_peak_kb')} cpu={stats.get('cpu_process_s')}",
          flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--tag", required=True); t.add_argument("--bgseed", type=int, required=True)
    t.add_argument("--phases", required=True)
    t.add_argument("--total", type=int, default=280); t.add_argument("--infer_s", type=int, default=300)
    n = sub.add_parser("normal")
    n.add_argument("--tag", required=True); n.add_argument("--bgseed", type=int, required=True)
    n.add_argument("--seconds", type=int, default=1800)
    a = ap.parse_args()
    cfg = C.load_config()
    if a.cmd == "trace":
        do_trace(cfg, a.tag, a.bgseed, a.phases, total=a.total, infer_s=a.infer_s)
    else:
        do_normal(cfg, a.tag, a.bgseed, a.seconds)


if __name__ == "__main__":
    main()
