#!/usr/bin/env python3
"""Shared helpers for testbed-B orchestration (workstation side).

No credentials are stored on disk: the Pi password is read from env
TB_PI_PASSWORD (or, optionally, from a local file named by TB_PI_PW_FILE).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CFG_PATH = os.path.join(ROOT, "config.json")
RESULTS = os.path.join(ROOT, "results")
LOGS = os.path.join(ROOT, "logs")
BACKUPS = os.path.join(ROOT, "backups")


def load_config(path=CFG_PATH):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def pw():
    p = os.environ.get("TB_PI_PASSWORD")
    if not p:
        f = os.environ.get("TB_PI_PW_FILE")
        if f and os.path.isfile(f):
            with open(f, "r", encoding="utf-8") as fh:
                p = fh.read().strip()
    if not p:
        raise RuntimeError("set TB_PI_PASSWORD (or TB_PI_PW_FILE) before running the runner")
    return p


def plink_base(cfg):
    return [cfg["pi"]["plink"], "-batch", "-ssh", "-hostkey", cfg["pi"]["hostkey"],
            "-pw", pw(), f"{cfg['pi']['user']}@{cfg['pi']['host']}"]


def pi(cfg, script, timeout=300):
    """Run a bash script on the Pi via plink, feeding it on stdin.

    The sudo password is injected as an in-memory shell variable over the
    encrypted SSH stdin; it is never written to a file on either side.
    """
    import shlex
    cmd = plink_base(cfg) + ["bash -s"]
    body = script if isinstance(script, str) else script.decode()
    body = (f"export TB_PI_PASSWORD={shlex.quote(pw())}\n" + body).replace("\r\n", "\n")
    # binary stdin: text=True on Windows would translate LF -> CRLF and break bash
    r = subprocess.run(cmd, input=body.encode("utf-8"), capture_output=True, timeout=timeout)
    out = r.stdout.decode("utf-8", errors="replace")
    err = r.stderr.decode("utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(f"Pi command failed (rc={r.returncode}):\n{out[-3000:]}\n{err[-2000:]}")
    return out


def pi_file(cfg, remote_path, local_path, direction="get", timeout=300):
    """Copy a single file with pscp (same hostkey / credentials)."""
    pscp = cfg["pi"].get("pscp") or os.path.join(os.path.dirname(cfg["pi"]["plink"]), "pscp.exe")
    base = [pscp, "-batch", "-hostkey", cfg["pi"]["hostkey"], "-pw", pw()]
    if direction == "get":
        cmd = base + [f"{cfg['pi']['user']}@{cfg['pi']['host']}:{remote_path}", local_path]
    else:
        cmd = base + [local_path, f"{cfg['pi']['user']}@{cfg['pi']['host']}:{remote_path}"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"pscp failed: {r.stdout[-1500:]} {r.stderr[-1500:]}")
    return r.stdout


def sudo_prefix():
    """echo password into sudo -S -p '' for calls that need root."""
    return "echo \"$TB_PI_PASSWORD\" | sudo -S -p '' "


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def backup_if_exists(path):
    """Back up before overwriting; returns backup path or None."""
    if not os.path.isfile(path):
        return None
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = os.path.join(BACKUPS, os.path.basename(path) + "." + ts + ".bak")
    shutil.copy2(path, dst)
    return dst


def save_json(path, obj):
    backup_if_exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# 192.168.1.102 connectivity baseline / periodic guard
# ----------------------------------------------------------------------------
def _win_out(raw):
    """Windows Chinese console output is GBK/CP936; decode tolerantly."""
    if isinstance(raw, bytes):
        try:
            return raw.decode("gbk")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="replace")
    return raw or ""


def _ping(host, count=3):
    r = subprocess.run(["ping", "-n", str(count), host], capture_output=True, timeout=20)
    out = _win_out(r.stdout)
    loss = None
    for line in out.splitlines():
        if "丢失" in line or "loss" in line.lower():
            import re
            m = re.search(r"(\d+)%", line)
            if m:
                loss = int(m.group(1))
    return {"ok": r.returncode == 0 and (loss in (None, 0)), "loss_pct": loss,
            "raw_tail": out.strip().splitlines()[-1] if out.strip() else ""}


def _gateway_arp_mac(cfg):
    r = subprocess.run(["arp", "-a"], capture_output=True, timeout=15)
    expected = cfg["protected"]["gateway_mac"].replace(":", "-").lower()
    for line in _win_out(r.stdout).splitlines():
        if line.strip().startswith(cfg["protected"]["gateway_ip"]):
            return {"ok": expected in line.lower(), "line": line.strip()}
    return {"ok": False, "line": "gateway ARP entry not found"}


def _ssh_alive(cfg):
    try:
        out = pi(cfg, "echo SSH_SESSION_ALIVE", timeout=20)
        return {"ok": "SSH_SESSION_ALIVE" in out}
    except Exception as e:                                   # noqa: BLE001
        return {"ok": False, "error": str(e)[:200]}


def measure_baseline(cfg):
    return {"timestamp": now(),
            "ping_gateway_from_102": _ping(cfg["protected"]["gateway_ip"]),
            "gateway_arp_on_102": _gateway_arp_mac(cfg),
            "existing_ssh_session": _ssh_alive(cfg)}


def baseline_ok(b):
    return (b["ping_gateway_from_102"]["ok"] and b["gateway_arp_on_102"]["ok"]
            and b["existing_ssh_session"]["ok"])


def guard_check(cfg, baseline, log_path, phase="capture"):
    b = measure_baseline(cfg)
    ok = baseline_ok(b)
    append_jsonl(log_path, {"ts": now(), "phase": phase, "ok": ok, **b})
    return ok, b


def confirm_target_ownership(cfg):
    """MAC match AND a management/response-control channel are both required.

    We deliberately treat 'MAC==expected' as insufficient: without credentials
    the host cannot be confirmed as self-owned, so the runner falls back to the
    isolated netns+veth topology (still fully automatic).
    """
    import re
    r = subprocess.run(["arp", "-a"], capture_output=True, timeout=15)
    expected = cfg["physical_targeted"]["victim_mac_expected"].replace(":", "-").lower()
    mac_match = False
    observed = None
    for line in _win_out(r.stdout).splitlines():
        if line.strip().startswith(cfg["physical_targeted"]["victim_ip"]):
            m = re.search(r"([0-9a-f]{2}-){5}[0-9a-f]{2}", line.lower())
            observed = m.group(0) if m else None
            mac_match = observed == expected
    ping = _ping(cfg["physical_targeted"]["victim_ip"], count=2)
    has_credential = bool(os.environ.get("TB_TARGET_101_CREDENTIAL"))
    controllable = has_credential and mac_match and ping["ok"]
    return {"victim_ip": cfg["physical_targeted"]["victim_ip"],
            "mac_expected": expected, "mac_observed": observed,
            "mac_match": mac_match, "ping_ok": ping["ok"],
            "management_credential_available": has_credential,
            "response_controllable": controllable,
            "topology": "physical-targeted" if controllable else "isolated-netns-veth (fallback)",
            "decision": ("MAC matched and management control confirmed"
                         if controllable else
                         "MAC match alone is not ownership confirmation; auto-fallback to isolated topology")}


def dry_run_manifest():
    cfg = load_config()
    files = [
        "DESIGN.md", "config.json", "feature_schema.json", "RESULTS.md",
        "scripts/tb_common.py", "scripts/pcap_features.py", "scripts/edge_infer.py",
        "scripts/build_dataset.py", "scripts/l0_equivalence.py", "scripts/capture.py",
        "scripts/run_all.py", "scripts/pi_bootstrap.sh", "scripts/mitm_arp.py",
        "scripts/attacks.sh", "scripts/background.sh", "scripts/capture_session.sh",
        "scripts/train_m2.py", "scripts/l0_m2.py", "scripts/online_infer.py",
        "scripts/online_traffic.sh", "scripts/online_benchmark.py",
    ]
    products = [
        "results/env_baseline.json", "results/target_ownership.json",
        "results/capture_manifest.json", "results/guard_log.jsonl",
        "results/dataset_report.json", "results/l0_equivalence.json",
        "results/m2_training.json", "results/l0_m2_equivalence.json",
        "results/online_alerts.jsonl", "results/online_stats.json",
        "results/online_labels.jsonl", "results/online_report.json",
        "data/pcap/*.pcap", "data/labels/*.jsonl",
        "data/features/testbed_b.npz", "data/features/testbed_b_windows.csv",
        "data/features/l0_fixture.npz", "data/features/m2_weights.npz",
        "checkpoints/m2_parent.pt", "checkpoints/m2_pruned.pt",
        "logs/*.log", "backups/*.bak",
    ]
    return {"existing_files_that_will_be_backed_up_before_overwrite": [
        "feature_schema.json (scaler params are updated by build_dataset)",
        "results/*.json (stage outputs)"],
        "scripts": files, "products": products,
        "no_changes_to": ["iot-ids-channel-pruning/**", "main.tex / 中文版_论文.md / draft/**",
                          "Edge-IIoTset / TON-IoT results"],
        "topology_decision": confirm_target_ownership(cfg),
        "commands": [
            "python scripts/run_all.py --stage bootstrap",
            "TB_ROUNDS=3,4,5 python scripts/run_all.py --stage capture  # incremental expansion",
            "python scripts/run_all.py --stage features",
            "python scripts/run_all.py --stage l0",
            "python scripts/run_all.py --stage train",
            "python scripts/run_all.py --stage l0_m2",
            "python scripts/run_all.py --stage online"]}
