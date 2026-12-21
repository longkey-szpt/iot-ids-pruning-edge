#!/usr/bin/env python3
"""Read-only v4 audit (capture + dataset + fold coverage). Run after build_dataset.

    python scripts/review_v4.py
"""
from __future__ import annotations

import csv
import json
import os
from collections import Counter

TB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(TB)

schema = json.load(open("feature_schema.json", encoding="utf-8"))
cfg = json.load(open("config.json", encoding="utf-8"))
man = json.load(open("results/capture_manifest.json", encoding="utf-8"))
rep = json.load(open("results/dataset_report.json", encoding="utf-8"))
classes = schema["label_encoding"]["classes"]

print("==== 1D. CAPTURE MANIFEST ====")
sess = man["sessions"]
NR = len(cfg["capture"]["rounds"])
print("manifest sessions:", len(sess), "expected", NR * len(classes), "; total pcap bytes:", round(man["total_pcap_bytes"] / 1e6, 2), "MB")
ids = [s["id"] for s in sess]
expected = {f"tb_{lab.lower().replace('_', '')}_r{r}" for lab in classes for r in cfg["capture"]["rounds"]}
print("ids match", NR, "rounds x 5 classes:", set(ids) == expected,
      "missing:", len(expected - set(ids)), "extra:", len(set(ids) - expected))
print("all session_done:", all(s.get("session_done") for s in sess))
print("guard_alerts:", man.get("guard_alerts"), "guard_post_ok:", man.get("guard_post_ok"))
by_lab = {}
for s in sess:
    atk = [iv for iv in s["label_intervals"] if iv["label"] != "Normal"]
    d = (atk[0]["t_end"] - atk[0]["t_start"]) if atk else 0.0
    by_lab.setdefault(s["label"], []).append(round(d, 1))
for lab, ds in sorted(by_lab.items()):
    if lab != "Normal":
        print(f"  {lab:24s} actual attack duration s: n={len(ds)} min={min(ds)} mean={sum(ds)/len(ds):.1f} max={max(ds)}")
print("Normal sessions have no attack interval:",
      all(not [iv for iv in s["label_intervals"] if iv["label"] != "Normal"] for s in sess if s["label"] == "Normal"))

gl = [json.loads(x) for x in open("results/guard_log.jsonl", encoding="utf-8") if x.strip()]
print("guard_log entries:", len(gl), "not ok:", sum(1 for x in gl if not x.get("ok", True)),
      "capture-phase checks:", sum(1 for x in gl if str(x.get("phase", "")).startswith("capture")))

print("\n==== 2D. DATASET / FOLDS ====")
print("rows:", rep["windows_total"], "sessions:", rep["n_sessions"], "ambiguous dropped:", rep["ambiguous_boundary_windows_dropped"],
      "dedup removed:", rep["dedup"]["duplicate_rows_removed"], "zero-var:", rep["audits"]["zero_variance_features"])
print("class distribution:", rep["class_distribution"]["all"])
print("session overlap any fold:", rep["session_overlap_any_fold"])
fr = rep["fold_rounds"]
print("fold_rounds:", fr)
for f in range(5):
    sf = rep["folds"][str(f)] if str(f) in rep["folds"] else rep["folds"][f]
    cov = rep["parameter_coverage"][str(f)] if str(f) in rep["parameter_coverage"] else rep["parameter_coverage"][f]
    print(f"  fold {f}: train/val/test sessions {sf['n_sessions']['train']}/{sf['n_sessions']['val']}/{sf['n_sessions']['test']} "
          f"rows {sf['n_train']}/{sf['n_val']}/{sf['n_test']} overlap={sf['session_overlap']}")
    print(f"     train_covers={cov['train_covers']}")
    print(f"     train rates={cov['train']['ddos_rates_pps']} ports={cov['train']['ddos_ports']}")

# per-fold, per-class counts and low-rate DDoS presence
rows = list(csv.DictReader(open("data/features/testbed_b_windows.csv", encoding="utf-8")))
print("\nper-class windows:", dict(Counter(r["label"] for r in rows)))
print("fold-0 test class counts:", dict(Counter(r["label"] for r in rows if int(r["fold_test"]) == 0)))
lo = [r for r in rows if r["label"] == "DDoS" and ((int(r["round"]) - 1) % 6) in (4, 5)]
print("low-rate DDoS (30/50 pps) windows total:", len(lo), "folds:", dict(Counter(int(r["fold_test"]) for r in lo)))
print("1-NN pooled:", rep["audits"]["knn1_loso_baseline"]["pooled"]["acc"],
      rep["audits"]["knn1_loso_baseline"]["pooled"]["macro_f1"])
print("single-feature AUC top1 per class:")
for c, lst in rep["audits"]["single_feature_auc_top5_all_folds"].items():
    print("  ", c, lst[0])

# count-signature duplicates (test rows whose count signature appears in train)
cs = rep["audits"]["count_signature_duplicates"]
print("count-signature duplicates: unique", cs.get("unique_signatures"), "max_repeat", cs.get("max_repeat"),
      "test_rows_with_sig_in_train", cs.get("test_rows_with_signature_in_train"))
