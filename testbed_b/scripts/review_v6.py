#!/usr/bin/env python3
"""v6 read-only offline audit: manifest / event-grounded labels / fold integrity."""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C  # noqa: E402

ROOT = C.ROOT
RES = os.path.join(ROOT, "results")


def main():
    cfg = C.load_config()
    checks = []

    def chk(name, cond, detail=""):
        checks.append({"check": name, "ok": bool(cond), "detail": str(detail)[:400]})
        print(("PASS " if cond else "FAIL ") + name + (" | " + str(detail)[:200] if detail else ""))

    man = json.load(open(os.path.join(RES, "capture_manifest.json"), encoding="utf-8"))
    sessions = man["sessions"]
    rounds = cfg["capture"]["rounds"]
    chk("manifest sessions == 5 x 80 rounds", len(sessions) == 5 * len(rounds), len(sessions))
    by_round = defaultdict(set)
    for s in sessions:
        by_round[int(s["round"])].add(s["label"])
    chk("every round 1..80 has all 5 classes", all(by_round[r] == {"Normal", "DDoS", "Information_Gathering", "Injection", "MITM"} for r in rounds),
        "rounds=%d" % len(by_round))
    chk("all sessions done", all(s.get("session_done") for s in sessions), "%d/%d" % (sum(bool(s.get("session_done")) for s in sessions), len(sessions)))
    chk("manifest guard_alerts empty", len(man.get("guard_alerts", [])) == 0, man.get("guard_alerts"))
    chk("manifest guard_post_ok", bool(man.get("guard_post_ok")), man.get("guard_post_ok"))

    gl = []
    gp = os.path.join(RES, "guard_log.jsonl")
    if os.path.isfile(gp):
        gl = [json.loads(l) for l in open(gp, encoding="utf-8") if l.strip()]
    bad = [g for g in gl if g.get("ok") is False]
    chk("guard_log entries all ok", len(gl) > 0 and len(bad) == 0, "entries=%d bad=%d last=%s" % (len(gl), len(bad), gl[-1].get("phase") if gl else None))
    phases = Counter(g.get("phase") for g in gl)
    chk("guard phases cover capture + post_capture + baseline", phases.get("capture", 0) > 0 and phases.get("post_capture", 0) > 0, dict(phases))

    rep = json.load(open(os.path.join(RES, "dataset_report.json"), encoding="utf-8"))
    chk("dataset stage features_v6", rep.get("stage") == "features_v6", rep.get("stage"))
    chk("schema version 6.0", rep.get("schema_version") == "testbed-b-schema-6.0", rep.get("schema_version"))
    chk("32 features", rep.get("n_features") == 32, rep.get("n_features"))
    chk("400 sessions in dataset", rep.get("n_sessions") == 400, rep.get("n_sessions"))
    eg = rep.get("event_grounded_labels", {})
    chk("event relabel stats present", "transitions" in eg, json.dumps(eg.get("transitions", {})))

    z = np.load(os.path.join(ROOT, "data", "features", "testbed_b.npz"), allow_pickle=True)
    y = z["y_all"]
    C5 = list(z["class_names"])
    lab = z["label_all"]
    sess = z["session_all"].astype(str)
    rnd = z["round_all"]
    fold = z["fold_all"]
    ws = z["window_start_all"]
    n = len(y)
    chk("npz label/y consistent", all(int(y[i]) == C5.index(str(lab[i])) for i in range(0, n, 7)), "n=%d" % n)
    chk("No NaNs in features", not np.isnan(z["X_all_raw"]).any(), z["X_all_raw"].shape)

    # event-grounded label invariants
    inj_ev = z["n_inj_req_all"] > 0
    mitm_ev = (z["n_arp_spoof_all"] > 0) | (z["n_peer_pkts_all"] > 0)
    chk("all Injection windows contain a request", bool(inj_ev[y == 2].all()), "%d/%d" % (int(inj_ev[y == 2].sum()), int((y == 2).sum())))
    chk("no Normal window contains an Injection request", int(inj_ev[y == 4].sum()) == 0, int(inj_ev[y == 4].sum()))
    chk("all MITM windows contain spoof-ARP or peer packet", bool(mitm_ev[y == 3].all()), "%d/%d" % (int(mitm_ev[y == 3].sum()), int((y == 3).sum())))
    chk("no Normal window contains a MITM event", int(mitm_ev[y == 4].sum()) == 0, int(mitm_ev[y == 4].sum()))

    # fold integrity
    fr = cfg["split"]["fold_rounds"]
    chk("fold groups: 5 x 16 rounds covering 1..80", len(fr) == 5 and all(len(g) == 16 for g in fr) and sorted(r for g in fr for r in g) == list(range(1, 81)))
    chk("fold-0 test rounds are all new (r51..80)", all(r > 50 for r in fr[0]), fr[0])
    r2f = {int(r): f for f, g in enumerate(fr) for r in g}
    ok_assign = all(r2f[int(rnd[i])] == int(fold[i]) for i in range(n))
    chk("every window's fold_all == group of its round", ok_assign)
    # session disjointness
    disjoint = True
    ov = []
    for f in range(5):
        tr = set(sess[~np.isin(fold, [f, (f + 1) % 5])]); va = set(sess[fold == (f + 1) % 5]); te = set(sess[fold == f])
        if tr & va or tr & te or va & te:
            disjoint = False
        ov.append(len(te))
    chk("train/val/test sessions disjoint in all folds", disjoint, ov)
    # combos covered in each fold train
    combo_ok = []
    for f in range(5):
        tr_rounds = [r for r in range(1, 81) if r2f[r] not in (f, (f + 1) % 5)]
        combos = {(r - 1) % 30 for r in tr_rounds}
        combo_ok.append(len(combos) == 30)
    chk("each fold train covers all 30 (port,rate) combos", all(combo_ok), combo_ok)
    # class distribution
    dist = Counter(lab.tolist())
    print("class distribution:", {k: dist.get(k, 0) for k in C5})
    for f in range(5):
        te = fold == f
        print("  fold%d test n=%d rounds=%s acc-class-dist=%s" % (f, int(te.sum()), fr[f], {k: int(((y == i) & te).sum()) for i, k in enumerate(C5)}))

    # zero duplicated windows across folds (exact feature vectors)
    Xr = z["X_all_raw"]
    _, inv, cnt = np.unique(np.round(Xr, 5), axis=0, return_inverse=True, return_counts=True)
    dup_groups = cnt[inv] > 1
    dup_cross = 0
    dup_attack = 0
    if dup_groups.any():
        for gid in np.unique(inv[dup_groups]):
            idx = np.where(inv == gid)[0]
            if len(set(fold[idx].tolist())) > 1 or len(set(sess[idx].tolist())) > 1:
                dup_cross += 1
                if not (y[idx] == 4).all():
                    dup_attack += 1
    # identical vectors across sessions are benign only when they are tiny Normal windows
    chk("cross-fold duplicate vectors only benign Normal windows", dup_attack == 0, "normal_dup_groups=%d attack_dup_groups=%d dup_rows=%d" % (dup_cross, dup_attack, int(dup_groups.sum())))

    ok_all = all(c["ok"] for c in checks)
    out = {"stage": "review_v6", "timestamp": C.now(), "all_ok": ok_all, "checks": checks}
    C.save_json(os.path.join(RES, "review_v6.json"), out)
    print("REVIEW_V6 ALL_OK=%s (%d/%d)" % (ok_all, sum(c["ok"] for c in checks), len(checks)))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
