#!/usr/bin/env python3
"""pcap -> feature table with v2 hygiene: session-level 5-fold leave-one-round-per-class-out.

    python scripts/build_dataset.py

Changes vs v1 (see REVIEW.md):
  * split unit is session_id (v1 used session|10s block; 25/25 sessions crossed splits);
  * 5 folds: fold f -> test = rounds where (r-1)%5 == f; val = (r-1)%5 == (f+1)%5;
    train = remaining 3 fold groups (each session is test exactly once, val exactly once);
  * scaler is fitted per fold on TRAIN sessions only; schema.scaler holds fold 0
    (pre-registered deploy fold);
  * report includes session-level overlap assertions, per-fold class counts,
    LOSO 1-NN baseline, single-feature AUC, zero-variance and count-signature audits.

Writes data/features/testbed_b.npz, testbed_b_windows.csv, folds.json,
results/dataset_report.json, and fills fold-0 scaler params into feature_schema.json.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter

import numpy as np
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C       # noqa: E402
import pcap_features as PF  # noqa: E402


def struct_view(X):
    return np.ascontiguousarray(X).view(np.dtype([("", X.dtype)] * X.shape[1])).ravel()


def exact_dedup(X, y):
    xv = struct_view(X)
    _, first, inv, counts = np.unique(xv, return_index=True, return_inverse=True,
                                      return_counts=True)
    n_cls = int(y.max()) + 1
    tally = np.zeros((len(first), n_cls), dtype=np.int64)
    np.add.at(tally, (inv, y), 1)
    conflict = (tally > 0).sum(axis=1) > 1
    keep = np.sort(first[~conflict])
    return keep, {"rows_before": int(X.shape[0]), "unique_feature_rows": int(len(first)),
                  "rows_after": int(len(keep)),
                  "duplicate_rows_removed": int(X.shape[0] - len(keep)),
                  "duplicate_ratio": float((X.shape[0] - len(keep)) / max(1, X.shape[0])),
                  "max_repeat_count": int(counts.max()),
                  "label_conflict_groups": int(conflict.sum()),
                  "label_conflict_rows": int(counts[conflict].sum()) if conflict.any() else 0}


def auc_scores(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + 1 + j + 1) / 2.0
        i = j + 1
    r = np.empty_like(ranks)
    r[order] = ranks
    n1 = int(labels.sum()); n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[labels == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def metrics_from_pred(y, pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1
    per = {}
    for c in range(n_classes):
        tp = int(cm[c, c]); fp = int(cm[:, c].sum() - tp); fnn = int(cm[c, :].sum() - tp)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fnn) if tp + fnn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        per[c] = {"support": tp + fnn, "precision": float(pr), "recall": float(rc),
                  "f1": float(f1)}
    macro = float(np.mean([per[c]["f1"] for c in range(n_classes)]))
    acc = float((pred == y).mean()) if len(y) else 0.0
    return {"acc": acc, "macro_f1": macro, "per_class": per, "confusion": cm.tolist()}


def main():
    cfg = C.load_config()
    sp = cfg["split"]
    folds = int(sp["folds"])
    schema_path = os.path.join(C.ROOT, "feature_schema.json")
    schema = PF.load_schema(schema_path)
    with open(os.path.join(C.RESULTS, "capture_manifest.json"), "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    classes = schema["label_encoding"]["classes"]
    cmap = schema["label_encoding"]["map"]
    n_classes = len(classes)

    rows, dropped, per_session = [], [], {}
    ev_transition = Counter()
    for s in manifest["sessions"]:
        pcap = os.path.join(C.ROOT, s["pcap"])
        with open(os.path.join(C.ROOT, s["labels"]), "r", encoding="utf-8") as fh:
            intervals = [json.loads(x) for x in fh if x.strip()]
        ws = PF.extract_windows(pcap, schema, s["id"])
        kept, amb = PF.label_windows(ws, intervals, schema)
        dropped.extend(amb)
        rnd = int(s.get("round") or s["id"].rsplit("_r", 1)[-1])
        # v6 event-grounded labels (pre-registered in V6_PLAN.md): an attack label requires an
        # actual attack event inside the window; empty attack-phase windows are Normal.
        relabeled = 0
        for w in kept:
            lab0 = w["label"]
            ev_inj = w.get("n_inj_req", 0) > 0
            ev_mitm = (w.get("n_arp_spoof", 0) > 0) or (w.get("n_peer_pkts", 0) > 0)
            lab = lab0
            if lab0 == "Injection" and not ev_inj:
                lab = "Normal"
            elif lab0 == "MITM" and not ev_mitm:
                lab = "Normal"
            elif lab0 == "Normal" and ev_inj:
                lab = "Injection"
            elif lab0 == "Normal" and ev_mitm:
                lab = "MITM"
            if lab != lab0:
                relabeled += 1
                ev_transition[lab0 + "->" + lab] += 1
            w["label"] = lab
        for w in kept:
            rows.append({"session_id": w["session_id"], "round": rnd,
                         "window_start": w["window_start"], "packet_count": w["packet_count"],
                         "label": w["label"], "y": cmap[w["label"]],
                         "overlap": w["overlap"], "features": w["features"],
                         "n_inj_req": int(w.get("n_inj_req", 0)),
                         "n_arp_spoof": int(w.get("n_arp_spoof", 0)),
                         "n_peer_pkts": int(w.get("n_peer_pkts", 0))})
        per_session[s["id"]] = {"round": rnd, "label": s["label"],
                                "windows": len(ws), "kept": len(kept),
                                "ambiguous_dropped": len(amb),
                                "event_relabeled": relabeled,
                                "packets": int(sum(w["packet_count"] for w in ws)),
                                "label_counts": dict(Counter(w["label"] for w in kept))}
    if not rows:
        raise RuntimeError("no windows produced; check capture stage")

    X_raw = np.stack([r["features"] for r in rows]).astype(np.float32)
    y = np.array([r["y"] for r in rows], dtype=np.int64)
    sess = np.array([r["session_id"] for r in rows], dtype=object)
    rnds = np.array([r["round"] for r in rows], dtype=np.int64)
    meta = rows

    keep, dedup_stat = exact_dedup(X_raw, y)
    X_raw, y, sess, rnds, meta = X_raw[keep], y[keep], sess[keep], rnds[keep], [meta[i] for i in keep]
    fold_rounds = sp.get("fold_rounds") or schema.get("fold_protocol", {}).get("fold_rounds")
    if fold_rounds:
        r2f = {int(r): f for f, rs in enumerate(fold_rounds) for r in rs}
        missing_r = sorted(set(int(r) for r in rnds) - set(r2f))
        assert not missing_r, f"rounds missing from fold_rounds: {missing_r}"
        fold_of_round = np.array([r2f[int(r)] for r in rnds], dtype=np.int64)
        rule = ("fold f: test = fold_rounds[f]; val = fold_rounds[(f+1)%5]; "
                "train = remaining 3 fold groups; every session is test exactly once")
    else:
        fold_of_round = ((rnds - 1) % folds).astype(np.int64)
        rule = "fold f: test = rounds where (r-1)%5==f; val = rounds where (r-1)%5==(f+1)%5; train = rest"

    # ---- build per-fold splits; assert zero session overlap ----
    fold_arrays, fold_scalers, split_info = {}, {}, {}
    for f in range(folds):
        te = np.where(fold_of_round == f)[0]
        va = np.where(fold_of_round == (f + 1) % folds)[0]
        tr = np.where(~np.isin(fold_of_round, [f, (f + 1) % folds]))[0]
        str_, sva, ste = set(sess[tr]), set(sess[va]), set(sess[te])
        assert not (str_ & ste) and not (str_ & sva) and not (sva & ste), \
            f"session overlap in fold {f}"
        sc = StandardScaler().fit(X_raw[tr])
        fold_arrays[f] = {
            "X_train": sc.transform(X_raw[tr]).astype(np.float32), "y_train": y[tr],
            "X_val": sc.transform(X_raw[va]).astype(np.float32), "y_val": y[va],
            "X_test": sc.transform(X_raw[te]).astype(np.float32), "y_test": y[te],
            "groups_train": sess[tr], "groups_val": sess[va], "groups_test": sess[te],
        }
        fold_scalers[f] = {"mean": [float(v) for v in sc.mean_],
                           "scale": [float(v) for v in sc.scale_]}
        split_info[f] = {"n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
                         "test_rounds": sorted(int(r) for r in set(rnds[te])),
                         "val_rounds": sorted(int(r) for r in set(rnds[va])),
                         "train_rounds": sorted(int(r) for r in set(rnds[tr])),
                         "n_sessions": {"train": len(str_), "val": len(sva), "test": len(ste)},
                         "session_overlap": {"train_test": len(str_ & ste),
                                             "train_val": len(str_ & sva),
                                             "val_test": len(sva & ste)}}

    # ---- v3 audit: per-fold attack-parameter coverage of TRAIN rounds ----
    # Mirrors attacks.sh: DDoS port=(r-1)%5, rate=(r-1)%6; Info range=(r-1)%4,
    # maxrate=(r-1)%3; Injection interval=(r-1)%4; MITM rate=(r-1)%4.
    def param_values(rs):
        rs = [int(r) for r in rs]
        return {
            "rounds": sorted(rs),
            "ddos_ports": sorted({["443", "8080", "80", "8000", "9000"][(r - 1) % 5] for r in rs}),
            "ddos_rates_pps": sorted({[500, 250, 167, 100, 50, 30][(r - 1) % 6] for r in rs}),
            "injection_intervals_s": sorted({[0.7, 1.0, 0.5, 1.4][(r - 1) % 4] for r in rs}),
            "info_ranges": sorted({["1-1024", "1-2048", "20-1500", "500-2000"][(r - 1) % 4] for r in rs}),
            "info_maxrate": sorted({[40, 70, 100][(r - 1) % 3] for r in rs}),
            "mitm_rates": sorted({[0.4, 0.8, 0.6, 1.0][(r - 1) % 4] for r in rs}),
        }

    param_cov = {}
    for f in range(folds):
        tr_rounds = set(split_info[f]["train_rounds"])
        va_rounds = set(split_info[f]["val_rounds"])
        te_rounds = set(split_info[f]["test_rounds"])
        cov = {"train": param_values(tr_rounds), "val": sorted(va_rounds), "test": sorted(te_rounds)}
        cov["train_covers"] = {
            "all_5_ddos_ports": len(cov["train"]["ddos_ports"]) == 5,
            "all_6_ddos_rates": len(cov["train"]["ddos_rates_pps"]) == 6,
            "all_4_injection_intervals": len(cov["train"]["injection_intervals_s"]) == 4,
            "all_4_info_ranges": len(cov["train"]["info_ranges"]) == 4,
            "all_3_info_maxrate": len(cov["train"]["info_maxrate"]) == 3,
            "all_4_mitm_rates": len(cov["train"]["mitm_rates"]) == 4,
        }
        param_cov[f] = cov

    # ---- audits ----
    counts = [float(v) for v in X_raw.std(0)]
    zero_var = [schema["features"][i]["name"] for i, c in enumerate(counts) if c == 0.0]

    # count-signature duplicates (integer feature columns; packet_count is metadata, not a feature)
    intcols = ["tcp_syn_count", "tcp_ack_count", "tcp_fin_count",
               "tcp_rst_count", "tcp_psh_count", "tcp_synack_count", "tcp_pkt_count",
               "udp_pkt_count", "icmp_pkt_count", "arp_pkt_count",
               "unique_dst_port_count", "fwd_pkt_count", "bwd_pkt_count"]
    name_to_idx = {f["name"]: i for i, f in enumerate(schema["features"])}
    keys = [tuple(int(float(X_raw[ri, name_to_idx[k]])) for k in intcols)
            for ri in range(len(meta))]
    kc = Counter(keys)
    test_sig_hit = {}
    for f in range(folds):
        tr_keys = {keys[i] for i in np.where(~np.isin(fold_of_round, [f, (f + 1) % folds]))[0]}
        te_idx = np.where(fold_of_round == f)[0]
        test_sig_hit[f] = int(sum(1 for i in te_idx if keys[i] in tr_keys))
    sig_stat = {"unique_signatures": len(kc), "n_rows": len(keys),
                "max_repeat": int(kc.most_common(1)[0][1]),
                "top_repeats": [(int(c), dict(Counter(classes[y[i]] for i in range(len(y)) if keys[i] == k)))
                                for k, c in kc.most_common(5)],
                "test_rows_with_signature_in_train": test_sig_hit}

    # LOSO 1-NN baseline (per-fold scaler) + pooled metrics
    nn_true, nn_pred = [], []
    fold_knn = {}
    for f in range(folds):
        fa = fold_arrays[f]
        Xtr, ytr = fa["X_train"], fa["y_train"]
        Xte, yte = fa["X_test"], fa["y_test"]
        d2 = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
        nn = d2.argmin(1)
        p = ytr[nn]
        nn_true.extend(yte.tolist()); nn_pred.extend(p.tolist())
        d = np.sqrt(d2[np.arange(len(Xte)), nn])
        mm = metrics_from_pred(yte, p, n_classes)
        fold_knn[f] = {"acc": mm["acc"], "macro_f1": mm["macro_f1"],
                       "nn_dist_p50": float(np.median(d)), "nn_dist_lt_0.01": int((d < 0.01).sum()),
                       "n_test": int(len(yte))}
    mm_pool = metrics_from_pred(np.array(nn_true), np.array(nn_pred), n_classes)
    knn_loso = {"per_fold": fold_knn, "pooled": {"acc": mm_pool["acc"], "macro_f1": mm_pool["macro_f1"],
                                                 "per_class": {classes[c]: mm_pool["per_class"][c]
                                                               for c in range(n_classes)},
                                                 "n": len(nn_true)}}

    # single-feature AUC pooled over all fold-test predictions (each row used once)
    only_test = np.concatenate([np.where(fold_of_round == f)[0] for f in range(folds)])
    aucs = {}
    for ci, cname in enumerate(classes):
        yb = (y[only_test] == ci).astype(np.int64)
        res = []
        for fi, fdef in enumerate(schema["features"]):
            a = auc_scores(X_raw[only_test, fi], yb)
            if a == a:
                res.append((max(a, 1 - a), fdef["name"], a))
        res.sort(reverse=True)
        aucs[cname] = [{"feature": n, "auc_signed": round(a, 4),
                        "auc_best_dir": round(b, 4)} for b, n, a in res[:5]]

    # ---- write schema scaler = fold 0 (deploy fold) ----
    C.backup_if_exists(schema_path)
    sc0 = StandardScaler().fit(X_raw[np.where(~np.isin(fold_of_round, [0, 1]))[0]])
    schema["scaler"].update({"mean": [float(v) for v in sc0.mean_],
                             "scale": [float(v) for v in sc0.scale_],
                             "status": "fitted_on_fold0_train_sessions_only (deploy fold)",
                             "n_fit_rows": int(split_info[0]["n_train"])})
    with open(schema_path, "w", encoding="utf-8") as fh:
        json.dump(schema, fh, indent=2, ensure_ascii=False)

    # ---- write npz ----
    outdir = os.path.join(C.ROOT, "data", "features")
    os.makedirs(outdir, exist_ok=True)
    npz = {"feature_names": np.array([f["name"] for f in schema["features"]], dtype=object),
           "class_names": np.array(classes, dtype=object),
           "X_all_raw": X_raw, "y_all": y, "session_all": sess, "round_all": rnds,
           "fold_all": fold_of_round,
           "window_start_all": np.array([float(r["window_start"]) for r in meta]),
           "overlap_all": np.array([float(r["overlap"]) for r in meta]),
           "label_all": np.array([r["label"] for r in meta], dtype=object),
           "n_inj_req_all": np.array([r["n_inj_req"] for r in meta], dtype=np.int32),
           "n_arp_spoof_all": np.array([r["n_arp_spoof"] for r in meta], dtype=np.int32),
           "n_peer_pkts_all": np.array([r["n_peer_pkts"] for r in meta], dtype=np.int32)}
    for f in range(folds):
        for k, v in fold_arrays[f].items():
            npz[f"{k}_f{f}"] = v
        npz[f"scaler_mean_f{f}"] = np.array(fold_scalers[f]["mean"])
        npz[f"scaler_scale_f{f}"] = np.array(fold_scalers[f]["scale"])
    np.savez_compressed(os.path.join(outdir, "testbed_b.npz"), **npz)

    # ---- csv ----
    feat_names = [f["name"] for f in schema["features"]]
    fold_of_row = fold_of_round
    with open(os.path.join(outdir, "testbed_b_windows.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["session_id", "round", "fold_test", "window_start", "packet_count",
                    "label", "y", "overlap"] + feat_names)
        for k, r in enumerate(meta):
            w.writerow([r["session_id"], r["round"], int(fold_of_row[k]),
                        r["window_start"], r["packet_count"], r["label"], r["y"],
                        round(r["overlap"], 3)] + [f"{v:.6f}" for v in X_raw[k]])
    with open(os.path.join(outdir, "folds.json"), "w", encoding="utf-8") as fh:
        json.dump({"folds": folds, "deploy_fold": 0,
                   "fold_rounds": fold_rounds,
                   "rule": rule,
                   "per_fold": split_info, "parameter_coverage": param_cov}, fh, indent=2, ensure_ascii=False)

    def dist(yy):
        c = Counter(classes[i] for i in yy)
        return {k: int(c.get(k, 0)) for k in classes}

    report = {
        "stage": "features_v6", "timestamp": C.now(), "schema_version": schema["version"],
        "topology": manifest["topology"], "bpf": manifest["bpf"],
        "n_features": int(X_raw.shape[1]), "window_s": cfg["capture"]["window_s"],
        "n_sessions": len(per_session),
        "windows_total": int(len(meta)), "rows_before_dedup": int(dedup_stat["rows_before"]),
        "dedup": dedup_stat, "ambiguous_boundary_windows_dropped": len(dropped),
        "event_grounded_labels": {
            "rule": "attack label requires an attack event inside the window: Injection = >=1 injected HTTP request (GET /search?); MITM = >=1 attacker ARP spoof reply or peer packet; DDoS/Info continuous (overlap>=0.9). Empty attack windows -> Normal; Normal with event -> attack.",
            "relabeled_windows": int(sum(ev_transition.values())),
            "transitions": dict(ev_transition)},
        "per_session": per_session,
        "split_protocol": sp["protocol"],
        "fold_rounds": fold_rounds,
        "fold_rule": rule,
        "folds": split_info,
        "parameter_coverage": param_cov,
        "session_overlap_any_fold": int(sum(v["session_overlap"]["train_test"] for v in split_info.values())),
        "class_distribution": {"all": dist(y),
                               "fold0": {"train": dist(fold_arrays[0]["y_train"]),
                                         "val": dist(fold_arrays[0]["y_val"]),
                                         "test": dist(fold_arrays[0]["y_test"])}},
        "audits": {
            "zero_variance_features": zero_var,
            "count_signature_duplicates": sig_stat,
            "single_feature_auc_top5_all_folds": aucs,
            "knn1_loso_baseline": knn_loso,
        },
        "scaler": {"fitted": "per fold on train sessions only; schema.scaler = fold 0 deploy",
                   "schema_scaler_n_fit_rows": split_info[0]["n_train"]},
        "outputs": ["data/features/testbed_b.npz", "data/features/testbed_b_windows.csv",
                    "data/features/folds.json", "feature_schema.json (fold-0 scaler filled)"],
        "pending": "No detection-performance claim; M2 5-fold training is the next stage.",
    }
    C.save_json(os.path.join(C.RESULTS, "dataset_report.json"), report)
    print(f"[features_v2] rows={len(meta)} (dedup -{dedup_stat['duplicate_rows_removed']}), "
          f"ambiguous_dropped={len(dropped)}, sessions={len(per_session)}")
    print(f"[features_v2] fold0 train/val/test={split_info[0]['n_train']}/{split_info[0]['n_val']}/{split_info[0]['n_test']}")
    print(f"[features_v2] zero_var={zero_var}")
    print(f"[features_v2] 1-NN LOSO pooled acc={mm_pool['acc']:.4f} macro_f1={mm_pool['macro_f1']:.4f}")
    print("[features_v2] class dist all:", report["class_distribution"]["all"])
    return report


if __name__ == "__main__":
    main()
