#!/usr/bin/env python3
"""Workstation-side orchestrator for bootstrap + capture stages."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C  # noqa: E402

SCRIPTS = ["pi_bootstrap.sh", "mitm_arp.py", "attacks.sh", "background.sh",
           "capture_session.sh", "pcap_features.py", "edge_infer.py",
           "udp_echo.py", "udp_probe.py"]
UPLOAD_ROOT = "/home/lk/testbed_b"


def upload_scripts(cfg):
    C.pi(cfg, f"mkdir -p {UPLOAD_ROOT}/{{scripts,pcap,labels,logs,results}}", timeout=60)
    for name in SCRIPTS:
        C.pi_file(cfg, f"{UPLOAD_ROOT}/scripts/{name}",
                  os.path.join(C.ROOT, "scripts", name), "put")
    for name in ["config.json", "feature_schema.json"]:
        C.pi_file(cfg, f"{UPLOAD_ROOT}/scripts/{name}",
                  os.path.join(C.ROOT, name), "put")
    return len(SCRIPTS) + 2


def _bootstrap_output(cfg, mode):
    with open(os.path.join(C.ROOT, "scripts", "pi_bootstrap.sh"), "r", encoding="utf-8") as fh:
        body = fh.read()
    return C.pi(cfg, f"TB_MODE={mode}\n" + body, timeout=600)


def stage_bootstrap(cfg):
    iso = cfg["isolated"]
    out = {"stage": "bootstrap", "timestamp": C.now(), "uploaded_files": upload_scripts(cfg)}
    baseline = C.measure_baseline(cfg)
    if not C.baseline_ok(baseline):
        raise RuntimeError(f"192.168.1.102 baseline unhealthy, abort: {baseline}")
    C.save_json(os.path.join(C.RESULTS, "env_baseline.json"),
                {"baseline": baseline, **C.confirm_target_ownership(cfg)})
    own = C.confirm_target_ownership(cfg)
    C.save_json(os.path.join(C.RESULTS, "target_ownership.json"), own)
    out["target_ownership"] = own
    out["baseline"] = baseline

    text = _bootstrap_output(cfg, "setup")
    with open(os.path.join(C.LOGS, "bootstrap.log"), "w", encoding="utf-8") as fh:
        fh.write(text)
    m = re.search(r"MAC_JSON (\{.*\})", text)
    if not m:
        raise RuntimeError("bootstrap did not report MAC_JSON; see logs/bootstrap.log")
    macs = json.loads(m.group(1))
    out["isolated_macs"] = macs
    assert "GUARD_OK" in text, "host network state guard failed"
    assert "BOOTSTRAP_DONE" in text

    # Directed ARP-spoof config: only two exact targets, both self-owned netns.
    mitm_cfg = {
        "iface": macs["iface"], "attacker_mac": macs["attacker_mac"],
        "topology": own["topology"], "max_targets": 2,
        "forbidden_ips": [cfg["protected"]["gateway_ip"], cfg["protected"]["workstation_ip"]],
        "forbidden_macs": [cfg["protected"]["gateway_mac"], cfg["protected"]["workstation_mac"]],
        "targets": [
            {"ip": macs["victim_ip"], "mac": macs["victim_mac"],
             "claimed_ip": macs["peer_ip"], "claimed_real_mac": macs["peer_mac"]},
            {"ip": macs["peer_ip"], "mac": macs["peer_mac"],
             "claimed_ip": macs["victim_ip"], "claimed_real_mac": macs["victim_mac"]},
        ],
    }
    tmp = os.path.join(C.ROOT, "results", "mitm_config.json")
    C.save_json(tmp, mitm_cfg)
    C.pi_file(cfg, f"{UPLOAD_ROOT}/mitm_config.json", tmp, "put")
    out["mitm_config"] = mitm_cfg
    out["apt_tools"] = [l for l in text.splitlines() if re.match(r"^(tcpdump|hping3|nmap):", l)]
    out["guard_ok"] = True
    C.save_json(os.path.join(C.RESULTS, "bootstrap_report.json"), out)
    print(f"[bootstrap] topology={own['topology']} bridge_mac={macs['attacker_mac']} "
          f"victim={macs['victim_mac']} peer={macs['peer_mac']} guard=OK")
    return out


def _session_list(cfg):
    """Sessions to capture. TB_ROUNDS=3,4,5 allows incremental rounds without
    re-capturing (and therefore without overwriting) existing r1/r2 material."""
    dur = cfg["capture"]["session_seconds"]
    labels = ["Normal", "DDoS", "Information_Gathering", "Injection", "MITM"]
    only = os.environ.get("TB_ONLY_LABEL")
    if only:
        labels = [x for x in labels if x.lower() == only.lower()]
        if not labels:
            raise RuntimeError(f"TB_ONLY_LABEL={only} matches no class")
    env = os.environ.get("TB_ROUNDS")
    rounds = ([int(x) for x in env.split(",") if x.strip()] if env
              else cfg["capture"].get("rounds", list(range(1, 11))))
    lo, hi = cfg["capture"].get("attack_seconds_range", [16, 22])
    d0, d1 = cfg["capture"].get("attack_delay_s", [3, 5])
    out = []
    for r in rounds:
        atk_delay = d0 + (r * 7) % (d1 - d0 + 1)
        atk_dur = lo + (r * 5) % (hi - lo + 1)
        for lab in labels:
            out.append({"id": f"tb_{lab.lower().replace('_', '')}_r{r}", "label": lab,
                        "duration": dur, "round": r,
                        "atk_delay": atk_delay, "atk_dur": atk_dur})
    return out


def stage_capture(cfg):
    iso, cap, prot = cfg["isolated"], cfg["capture"], cfg["protected"]
    guard_log = os.path.join(C.RESULTS, "guard_log.jsonl")
    baseline = C.measure_baseline(cfg)
    if not C.baseline_ok(baseline):
        raise RuntimeError(".102 baseline unhealthy, abort")
    ok, _ = C.guard_check(cfg, baseline, guard_log, phase="pre_capture")
    assert ok

    sessions = _session_list(cfg)
    manifest = {"stage": "capture", "timestamp": C.now(),
                "topology": C.confirm_target_ownership(cfg)["topology"],
                "bpf": cap["bpf"], "snaplen": cap["snaplen"],
                "iface": iso["capture_iface"], "window_s": cap["window_s"],
                "rate_caps": {k: v.get("rate_cap") for k, v in cfg["attacks"].items()},
                "guard_interval_s": prot["baseline_check_interval_s"],
                "sessions": []}
    stop_evt = threading.Event()
    guard_alerts = []
    baseline_shared = baseline

    def guard_loop():
        while not stop_evt.wait(prot["baseline_check_interval_s"]):
            try:
                ok, detail = C.guard_check(cfg, baseline_shared, guard_log, phase="capture")
                if not ok:
                    guard_alerts.append({"ts": C.now(), "detail": detail})
                    C.append_jsonl(guard_log, {"ts": C.now(), "phase": "alert",
                                               "action": "create STOP file; spoof stops and restores"})
                    C.pi(cfg, f"touch {UPLOAD_ROOT}/STOP", timeout=30)
            except Exception as e:                              # noqa: BLE001
                guard_alerts.append({"ts": C.now(), "error": str(e)[:200]})

    th = threading.Thread(target=guard_loop, daemon=True)
    th.start()
    try:
        for i, s in enumerate(sessions, 1):
            cmd = (f"bash {UPLOAD_ROOT}/scripts/capture_session.sh "
                   f"{s['id']} {s['label']} {s['duration']} {UPLOAD_ROOT} "
                   f"{iso['capture_iface']} '{cap['bpf']}' {cap['snaplen']} "
                   f"{iso['victim_ip']} {iso['peer_ip']} {iso['http_port']} "
                   f"{s['atk_delay']} {s['atk_dur']} {s['round']}")
            t0 = time.time()
            text = C.pi(cfg, cmd, timeout=240)
            with open(os.path.join(C.LOGS, f"{s['id']}.log"), "w", encoding="utf-8") as fh:
                fh.write(text)
            lp = os.path.join(C.ROOT, cap["pcap_dir"], s["id"] + ".pcap")
            lb = os.path.join(C.ROOT, cap["labels_dir"], s["id"] + ".jsonl")
            # preserve original material before any overwrite
            b1, b2 = C.backup_if_exists(lp), C.backup_if_exists(lb)
            if b1 or b2:
                C.append_jsonl(os.path.join(C.LOGS, "backups.jsonl"),
                               {"ts": C.now(), "session": s["id"],
                                "pcap_backup": b1, "labels_backup": b2})
            C.pi_file(cfg, f"{UPLOAD_ROOT}/pcap/{s['id']}.pcap", lp, "get")
            C.pi_file(cfg, f"{UPLOAD_ROOT}/labels/{s['id']}.jsonl", lb, "get")
            with open(lb, "r", encoding="utf-8") as fh:
                lbl = [json.loads(x) for x in fh if x.strip()]
            rec = {"id": s["id"], "label": s["label"], "duration_s": s["duration"],
                   "round": s["round"], "atk_delay_s": s["atk_delay"],
                   "atk_dur_s": s["atk_dur"],
                   "elapsed_s": round(time.time() - t0, 1),
                   "pcap": os.path.relpath(lp, C.ROOT).replace("\\", "/"),
                   "labels": os.path.relpath(lb, C.ROOT).replace("\\", "/"),
                   "pcap_bytes": os.path.getsize(lp), "label_intervals": lbl,
                   "session_done": "SESSION_DONE" in text}
            manifest["sessions"].append(rec)
            print(f"[capture {i}/{len(sessions)}] {s['id']:24s} {rec['pcap_bytes']:9d} B "
                  f"{rec['elapsed_s']:5.1f}s")
            if guard_alerts:
                print("[capture] guard alert -> stopping further sessions")
                break
    finally:
        stop_evt.set()
        th.join(timeout=10)
        ok2, _ = C.guard_check(cfg, baseline, guard_log, phase="post_capture")
        # fetch MITM guard log + attack logs; ensure spoof restoration evidence
        for rp, lp in [(f"{UPLOAD_ROOT}/results/mitm_guard.jsonl",
                        os.path.join(C.RESULTS, "mitm_guard.jsonl")),
                       (f"{UPLOAD_ROOT}/logs/attack_MITM.log",
                        os.path.join(C.LOGS, "attack_MITM.log"))]:
            try:
                C.pi_file(cfg, rp, lp, "get")
            except Exception:                                    # noqa: BLE001
                pass
    # merge with any previous manifest so partial re-captures keep other classes
    mpath = os.path.join(C.RESULTS, "capture_manifest.json")
    if os.path.isfile(mpath):
        with open(mpath, "r", encoding="utf-8") as fh:
            old = json.load(fh)
        merged = {s["id"]: s for s in old.get("sessions", [])}
        for s in manifest["sessions"]:
            merged[s["id"]] = s
        manifest["sessions"] = [merged[k] for k in sorted(merged)]
        manifest["partial_recapture"] = os.environ.get("TB_ONLY_LABEL", "")
    manifest.update({"guard_alerts": guard_alerts, "guard_post_ok": ok2,
                     "total_pcap_bytes": sum(x["pcap_bytes"] for x in manifest["sessions"]),
                     "n_sessions": len(manifest["sessions"])})
    C.save_json(os.path.join(C.RESULTS, "capture_manifest.json"), manifest)
    print(f"[capture] {manifest['n_sessions']} sessions, "
          f"{manifest['total_pcap_bytes']/1e6:.2f} MB pcap, guard_alerts={len(guard_alerts)}, "
          f"post_ok={ok2}")
    return manifest
