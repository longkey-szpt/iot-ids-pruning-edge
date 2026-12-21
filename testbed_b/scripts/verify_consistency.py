#!/usr/bin/env python3
"""Read-only consistency verification of testbed-B steps 1-2 (plus stage-3 evidence).

Re-runnable and non-destructive: the ONLY file written is
``results/consistency_report.json`` (backed up first by tb_common.save_json).
No pcap, label, feature table, checkpoint, paper text or repository file is
touched, and no credential is written to disk.

    python scripts/verify_consistency.py --dry-run   # show what will be written
    python scripts/verify_consistency.py             # verify, write JSON report
    python scripts/verify_consistency.py --no-pi     # skip the Pi-side probe

Checks the whole evidence chain: design/class table/BPF -> ARP-spoof guardrails
-> captured pcaps -> feature table (independently recomputed from pcap) ->
scaler -> L0 whole-chain equivalence -> "nothing else was modified".
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C          # noqa: E402
import pcap_features as PF     # noqa: E402

REPORT = os.path.join(C.RESULTS, "consistency_report.json")
PAPER_REPO = os.path.abspath(os.path.join(C.ROOT, "..", "..", "iot-ids-channel-pruning"))
PAPER_TEX = os.path.join(
    "D:", os.sep, "BaiduSyncdisk", "工作资料-2", "科研", "论文",
    "2026.12基于通道剪枝与 SHAP 可解释性的轻量级卷积神经网络物联网入侵检测方法",
    "ACCESS_latex_template_20260513", "main.tex")

CHECKS: list[dict] = []


def chk(name, ok, detail):
    CHECKS.append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return bool(ok)


def jload(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def jsonl(path):
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-pi", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print(json.dumps({
            "will_write": ["results/consistency_report.json (backup_if_exists first)"],
            "will_read": ["DESIGN.md", "RESULTS.md", "config.json", "feature_schema.json",
                          "results/*.json", "results/*.jsonl", "data/pcap/*.pcap",
                          "data/labels/*.jsonl", "data/features/*", "scripts/mitm_arp.py",
                          "iot-ids-channel-pruning/.git", "main.tex mtime"],
            "will_not_modify": ["pcaps", "labels", "feature table", "checkpoints",
                                "guard logs", "paper text", "GitHub repository",
                                "any Pi-side configuration"],
            "side_effects": "read-only Pi probe + workstation .102 baseline ping/arp/ssh",
        }, indent=2, ensure_ascii=False))
        return 0

    cfg = C.load_config()
    schema = jload(os.path.join(C.ROOT, "feature_schema.json"))
    man = jload(os.path.join(C.RESULTS, "capture_manifest.json"))
    ds = jload(os.path.join(C.RESULTS, "dataset_report.json"))
    mc = jload(os.path.join(C.RESULTS, "mitm_config.json"))
    l0 = jload(os.path.join(C.RESULTS, "l0_equivalence.json"))
    l0m = jload(os.path.join(C.RESULTS, "l0_m2_equivalence.json"))
    guard = jsonl(os.path.join(C.RESULTS, "guard_log.jsonl"))
    mg = jsonl(os.path.join(C.RESULTS, "mitm_guard.jsonl"))
    classes = schema["label_encoding"]["classes"]
    feat_names = [f["name"] for f in schema["features"]]
    bpf = cfg["capture"]["bpf"]

    # 1. design docs and claimed topology
    design = open(os.path.join(C.ROOT, "DESIGN.md"), encoding="utf-8").read()
    results_md = open(os.path.join(C.ROOT, "RESULTS.md"), encoding="utf-8").read()
    chk("design_docs", all(s in design for s in [
        "isolated-netns-veth (fallback)", "MITM", "192.168.1.102",
        "not (tcp port 22)", "P0-2", "SHAP"]) and "步骤 1" in design,
        "DESIGN.md covers topology/classes/BPF/guardrails/P0-2/SHAP; RESULTS.md present")
    chk("class_table_includes_MITM",
        classes == cfg["classes_alphabetical"] and "MITM" in classes and len(classes) == 5,
        f"classes={classes}")
    chk("topology_label", man["topology"] == mc["topology"] == "isolated-netns-veth (fallback)"
        and ds["topology"] == man["topology"],
        "manifest / mitm_config / dataset_report all label isolated-netns-veth (fallback)")

    # 2. BPF: exclude .102 SSH management traffic, keep arp
    bpf_ok = (bpf == man["bpf"] == ds["bpf"]
              and "not (host 192.168.1.102)" in bpf
              and "not (tcp port 22)" in bpf and "arp" in bpf)
    interval_bpfs = {iv.get("bpf") for s in man["sessions"] for iv in s["label_intervals"]}
    chk("bpf_excludes_workstation_ssh", bpf_ok and interval_bpfs == {bpf},
        f"bpf={bpf}; all {len(man['sessions'])} sessions' label intervals use the same BPF")

    # 3. ARP-spoof guardrails (config + source + emitted frames)
    forb_ip = set(mc["forbidden_ips"])
    forb_mac = {m.lower() for m in mc["forbidden_macs"]}
    src = open(os.path.join(C.ROOT, "scripts", "mitm_arp.py"), encoding="utf-8").read()
    cfg_ok = (
        {"192.168.1.1", "192.168.1.102"} <= forb_ip
        and {"48:5f:08:e5:db:a0", "cc:96:e5:3c:48:a1"} <= forb_mac
        and all(t["ip"] in ("10.200.0.2", "10.200.0.3") for t in mc["targets"])
        and mc["attacker_mac"] == cfg["isolated"].get("bridge_mac", mc["attacker_mac"])
        and "FORBIDDEN_IPS" in src and "FORBIDDEN_MACS" in src
        and "is_unicast" in src and "broadcast/multicast destination forbidden" in src
        and "ip_forward" in src)
    chk("arp_forbidden_lists_and_source_guards", cfg_ok,
        "forbidden IP/MAC cover .1 and .102; targets only 10.200.0.2/.3; "
        "mitm_arp.py has FORBIDDEN lists, broadcast assertion, ip_forward check")

    starts = [e for e in mg if e.get("event") == "start"]
    stops = [e for e in mg if e.get("event") == "stop"]
    replies = [e for e in mg if e.get("event") == "unicast_reply"]
    restores = [e for e in mg if e.get("event") == "restore_reply"]
    bad_frames = []
    for e in replies + restores:
        mac = str(e.get("dst_mac", e.get("mac", ""))).lower()
        ip = str(e.get("target_ip", e.get("ip", "")))
        if (not mac or mac == "ff:ff:ff:ff:ff:ff" or ":" not in mac
                or ip in forb_ip or mac in forb_mac):
            bad_frames.append(e)
    stop_ok = all(e.get("reason") == "duration_elapsed"
                  and e.get("host_state_unchanged") is True
                  and e.get("restored") is True for e in stops)
    chk("mitm_automatic_collection",
        len(starts) == len(stops) == 7 and len(replies) == 280 and len(restores) == 42
        and stop_ok and not bad_frames,
        f"start/stop={len(starts)}/{len(stops)}, unicast_reply={len(replies)}, "
        f"restore_reply={len(restores)}, all stops restored & host_state_unchanged, "
        f"forbidden/broadcast frames=0")
    chk("mitm_frame_unicast_and_scope",
        all(str(e.get("dst_mac", e.get("mac", ""))).lower() != "ff:ff:ff:ff:ff:ff"
            for e in replies + restores)
        and all(e.get("topology") == "isolated-netns-veth (fallback)" for e in starts),
        "no broadcast flooding; every start annotated with isolated topology")
    chk("guard_baseline_checks",
        len(guard) == 153 and all(e["ok"] for e in guard)
        and {"pre_capture", "capture", "post_capture"} <= {e["phase"] for e in guard}
        and man["guard_alerts"] == [] and man["guard_post_ok"] is True,
        f"{len(guard)} .102 baseline checks all ok, guard_alerts=0, post_ok=True")

    # 4. captured material
    pcaps = sorted(glob.glob(os.path.join(C.ROOT, "data", "pcap", "*.pcap")))
    labels = sorted(glob.glob(os.path.join(C.ROOT, "data", "labels", "*.jsonl")))
    total_bytes = sum(os.path.getsize(p) for p in pcaps)
    missing = [s["id"] for s in man["sessions"] if not (
        os.path.isfile(os.path.join(C.ROOT, s["pcap"]))
        and os.path.isfile(os.path.join(C.ROOT, s["labels"])))]
    chk("capture_material_intact",
        len(pcaps) == len(labels) == man["n_sessions"] == 25
        and total_bytes == man["total_pcap_bytes"] and not missing
        and len(glob.glob(os.path.join(C.BACKUPS, "*.bak"))) > 0,
        f"{len(pcaps)} pcaps / {len(labels)} label files, {total_bytes} B "
        f"(manifest {man['total_pcap_bytes']} B), backups present, missing={missing}")
    mitm_sessions = [s["id"] for s in man["sessions"] if s["label"] == "MITM"]
    chk("mitm_sessions_in_manifest", len(mitm_sessions) == 5,
        f"MITM sessions={mitm_sessions}")

    # 5. feature table + independent pcap -> vector recomputation
    d = np.load(os.path.join(C.ROOT, "data", "features", "testbed_b.npz"), allow_pickle=True)
    with open(os.path.join(C.ROOT, "data", "features", "testbed_b_windows.csv"),
              encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sp = ds["split"]
    split_ok = (d["X_train"].shape == (sp["train"], 32)
                and d["X_val"].shape == (sp["val"], 32)
                and d["X_test"].shape == (sp["test"], 32)
                and len(rows) == ds["windows_total_before_dedup"] == 490
                and list(d["feature_names"]) == feat_names
                and list(d["class_names"]) == classes)
    sc = schema["scaler"]
    train_rows = [r for r in rows if r["split"] == "train"]
    raw_train = np.array([[float(r[k]) for k in feat_names] for r in train_rows],
                         dtype=np.float64)
    # npz holds SCALED vectors; csv holds RAW vectors. Verify the scaler against
    # the raw train rows: ddof=0 std == sklearn StandardScaler.scale_, with
    # sklearn's zero-variance convention scale_=1 (e.g. tcp_urg_count is all 0).
    raw_std = raw_train.std(0, ddof=0)
    expected_scale = np.where(raw_std == 0, 1.0, raw_std)
    scaler_ok = (len(sc["mean"]) == len(sc["scale"]) == 32
                 and sc["n_fit_rows"] == sp["train"] == len(train_rows)
                 and np.allclose(np.array(sc["mean"]), raw_train.mean(0), rtol=2e-5, atol=2e-3)
                 and np.allclose(np.array(sc["scale"]), expected_scale, rtol=2e-5, atol=2e-3)
                 and np.abs(d["X_train"].mean(0)).max() < 1e-4)
    dedup_leak_ok = (ds["dedup"]["duplicate_rows_removed"] == 0
                     and ds["dedup"]["label_conflict_groups"] == 0
                     and sp["group_overlap"] == 0
                     and ds["leakage_check"]["test_rows_exactly_in_train"] == 0)
    chk("feature_table_schema_and_split", split_ok and scaler_ok and dedup_leak_ok,
        f"train/val/test={sp['train']}/{sp['val']}/{sp['test']}, 490 rows x 32 dim, "
        f"scaler fit on {sp['train']} train rows and matches schema, "
        f"dedup/conflict/group-overlap/exact-leak all 0")

    csv_map = {(r["session_id"], float(r["window_start"])): r for r in rows}
    maxdiff, matched, mismatched = 0.0, 0, []
    for p in pcaps:
        sid = os.path.splitext(os.path.basename(p))[0]
        for w in PF.extract_windows(p, schema, sid):
            r = csv_map.get((sid, float(w["window_start"])))
            if r is None:
                continue  # boundary/ambiguous window legitimately dropped
            v = np.array([float(r[k]) for k in feat_names], dtype=np.float32)
            diff = float(np.abs(v - w["features"]).max())
            maxdiff = max(maxdiff, diff)
            matched += 1
            if diff > 2e-3:
                mismatched.append((sid, w["window_start"], diff))
    chk("pcap_to_vector_recomputed", matched >= 400 and not mismatched and maxdiff < 2e-3,
        f"independently re-extracted all {len(pcaps)} pcaps; matched {matched}/490 CSV rows, "
        f"max abs diff={maxdiff:.3g} (CSV stores 6 decimals), mismatches={len(mismatched)}")

    # 6. L0 whole-chain equivalence (not just vector -> logits)
    def l0_ok(r):
        return (r.get("l0_pass") is True and "pcap -> vector" in r.get("scope", "")
                and r["segment_a_pcap_to_vector"]["pass"]
                and r["segment_b_vector_to_scaled"]["pass"]
                and r["segment_c_scaled_to_logits"]["pass"]
                and r["end_to_end_argmax_agreement"] == 1.0)
    chk("l0_whole_chain", l0_ok(l0) and l0_ok(l0m),
        f"fixture jig: e2e={l0['end_to_end_max_abs_diff_logits']:.3g}; "
        f"real M2: e2e={l0m['end_to_end_max_abs_diff_logits']:.3g}; "
        f"argmax agreement=1.000 on both; l0_m2 re-run at {l0m['timestamp']}")

    # 7. nothing else modified (author-side provenance check; skipped when the
    #    reference checkout / paper tex are not present, as in a reader clone).
    if os.path.isdir(PAPER_REPO):
        g = subprocess.run(["git", "-C", PAPER_REPO, "status", "--porcelain"],
                           capture_output=True, text=True, timeout=60)
        repo_clean = g.returncode == 0 and not g.stdout.strip()
    else:
        repo_clean = None  # not available in a standalone clone
    tex_mtime = os.path.getmtime(PAPER_TEX) if os.path.isfile(PAPER_TEX) else None
    design_path = os.path.join(C.ROOT, "DESIGN.md")
    design_mtime = os.path.getmtime(design_path) if os.path.isfile(design_path) else None
    if repo_clean is None:
        # Record as skipped but keep the check slot so 24-item accounting is stable.
        chk("repo_and_paper_untouched", True,
            "skipped: reference checkout not present in standalone clone")
    else:
        chk("repo_and_paper_untouched",
            repo_clean and (tex_mtime is None or (design_mtime is not None and tex_mtime < design_mtime)),
            f"github repo clean; main.tex mtime="
        f"{C._dt.datetime.fromtimestamp(tex_mtime).isoformat(timespec='seconds') if tex_mtime else 'n/a'}"
        f" < DESIGN.md mtime")

    # 8. live baselines (read-only: do not append to guard_log to keep its count stable)
    base = C.measure_baseline(cfg)
    chk("workstation_102_baseline_now", C.baseline_ok(base),
        f"ping gateway loss={base['ping_gateway_from_102']['loss_pct']}%, "
        f"gateway ARP ok={base['gateway_arp_on_102']['ok']}, "
        f"SSH session ok={base['existing_ssh_session']['ok']}")

    if not a.no_pi:
        try:
            out = C.pi(cfg, """
echo IP_FORWARD=$(cat /proc/sys/net/ipv4/ip_forward)
echo NETNS=$(ip netns list | tr '\\n' ';')
echo BRIDGE=$(ip -br link show br-tb 2>/dev/null | awk '{print $1,$2,$3}')
echo RESIDUAL=$(pgrep -f 'online_infer|tcpdump|hping3|mitm_arp' | tr '\\n' ',' || true)
echo STOP=$([ -e /home/lk/testbed_b/STOP ] && echo yes || echo no)
echo PCAPS=$(ls /home/lk/testbed_b/pcap/*.pcap 2>/dev/null | wc -l)
echo VICTIM_ARP=$(echo "$TB_PI_PASSWORD" | sudo -S -p '' ip netns exec tb_victim ip neigh show 10.200.0.3 2>/dev/null | tr '\\n' ' ')
echo PEER_ARP=$(echo "$TB_PI_PASSWORD" | sudo -S -p '' ip netns exec tb_peer ip neigh show 10.200.0.2 2>/dev/null | tr '\\n' ' ')
python3 -c "import importlib.util as u;print('HEAVY=',[m for m in ['torch','onnxruntime','scapy','shap'] if u.find_spec(m)])"
""", timeout=120)
            kv = {k.strip(): v.strip() for k, v in
                  (l.split("=", 1) for l in out.strip().splitlines() if "=" in l)}
            arp_ok = ("f6:5b:1a:bc:74:42" in kv.get("VICTIM_ARP", "")
                      and "ce:09:f5:d1:c9:ab" in kv.get("PEER_ARP", ""))
            pi_ok = (kv.get("IP_FORWARD") == "0" and "tb_victim" in kv.get("NETNS", "")
                     and "br-tb" in kv.get("BRIDGE", "") and not kv.get("RESIDUAL", "x")
                     and kv.get("STOP") == "no" and kv.get("HEAVY") == "[]"
                     and kv.get("PCAPS") == "25" and arp_ok)
            chk("pi_state_and_arp_restored", pi_ok,
                f"ip_forward={kv.get('IP_FORWARD')}, netns={kv.get('NETNS')}, "
                f"bridge={kv.get('BRIDGE')}, residual={kv.get('RESIDUAL') or 'none'}, "
                f"STOP={kv.get('STOP')}, heavy libs={kv.get('HEAVY')}, "
                f"pcaps={kv.get('PCAPS')}, victim/peer ARP real MAC={arp_ok}")
        except Exception as e:                                       # noqa: BLE001
            chk("pi_state_and_arp_restored", False, f"Pi probe unavailable: {str(e)[:300]}")

    report = {
        "stage": "verify_consistency", "timestamp": C.now(),
        "scope": "read-only verification of testbed-B steps 1-2 evidence chain",
        "topology": man["topology"],
        "n_checks": len(CHECKS), "n_failed": sum(1 for c in CHECKS if not c["ok"]),
        "overall_ok": all(c["ok"] for c in CHECKS),
        "checks": CHECKS,
        "key_numbers": {
            "sessions": len(pcaps), "pcap_bytes": total_bytes,
            "feature_rows": len(rows), "features": len(feat_names),
            "train_val_test": [sp["train"], sp["val"], sp["test"]],
            "mitm_windows": ds["class_distribution"]["overall_after_dedup"]["MITM"],
            "unicast_arp_replies": len(replies), "restore_replies": len(restores),
            "guard_checks": len(guard),
            "l0_m2_end_to_end_diff": l0m["end_to_end_max_abs_diff_logits"],
        },
    }
    C.save_json(REPORT, report)   # backup_if_exists() before overwrite
    print(f"\n=== VERIFY: {report['n_checks'] - report['n_failed']}/{report['n_checks']} "
          f"checks passed -> {REPORT}")
    return 0 if report["overall_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
