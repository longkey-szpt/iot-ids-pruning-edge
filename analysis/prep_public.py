#!/usr/bin/env python3
"""v8 normalized preprocessing for the two public benchmarks (review P0-3 / P0-4).

Canonical protocol (main results):
  1. Canonicalise raw feature values (strip strings, map missing tokens to '?',
     numeric -> float64 with non-finite -> 0) and de-duplicate identical rows
     across the FULL dataset (keep first occurrence).
     Edge-IIoTset: no address fields are released, so only row-level de-dup is possible.
     TON-IoT: in addition rows are grouped by endpoint tuple
     (src_ip, dst_ip, proto, dst_port); a whole group goes to exactly one split.
  2. Split 68% fit / 12% val / 20% test.
     Edge = stratified rows (seed 42).
     TON = size-aware greedy assignment of groups within each majority class so
     that row fractions match 68/12/20 per class (seed-free, deterministic).
  3. Every data-dependent transform (categorical vocabulary, standardiser) is
     fitted on the FIT split only; val/test use those objects. Unseen
     categories map to -1 (kept numeric, never fitted on val/test).

Outputs (v8/data/): edge_v8.npz, ton_v8.npz, prep_report.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(OUT, exist_ok=True)

EDGE_ARFF = os.path.join(DATA, "cleaned-Edge-IIoTset.arff")
TON_CSV = os.path.join(DATA, "train_test_network.csv")

EDGE_LABELS = ["Attack_label", "Attack_type", "attack_macro_cat"]
TON_MAP = {
    "normal": "Normal", "ddos": "DDoS", "dos": "DDoS",
    "injection": "Injection", "password": "Injection", "xss": "Injection",
    "backdoor": "Malware", "ransomware": "Malware",
    "scanning": "Information_Gathering", "mitm": "MITM",
}


def split_indices(y, seed=42):
    idx = np.arange(len(y))
    trval, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    fit, val = train_test_split(trval, test_size=0.15, stratify=y[trval], random_state=seed)
    return fit, val, te


def canonical_matrix(df, feat_cols, cat_cols):
    """Canonical raw representation: numeric -> float64 (NaN/inf -> 0);
    categorical -> integer code over the FULL dataset (sorted string order)."""
    n, n_f = len(df), len(feat_cols)
    R = np.zeros((n, n_f), dtype=np.float64)
    is_cat = np.zeros(n_f, dtype=bool)
    meta_cols = []
    for j, c in enumerate(feat_cols):
        s = df[c]
        if c in cat_cols:
            sv = s.astype(str).str.strip()
            sv = sv.replace({"nan": "?", "None": "?", "": "?", "<NA>": "?"})
            code, uniq = pd.factorize(sv, sort=True)
            if (code < 0).any():
                raise RuntimeError(f"unexpected NaN category in {c}")
            R[:, j] = code
            is_cat[j] = True
            meta_cols.append({"name": c, "kind": "categorical", "n_global_categories": int(len(uniq))})
        else:
            v = np.array(pd.to_numeric(s, errors="coerce"), dtype=np.float64, copy=True)
            v[~np.isfinite(v)] = 0.0
            R[:, j] = v
            meta_cols.append({"name": c, "kind": "numeric"})
    return R, is_cat, meta_cols


def _row_keys(R):
    Rc = np.ascontiguousarray(R, dtype=np.float64)
    return Rc.view(np.dtype((np.void, Rc.shape[1] * 8))).ravel()


def dedup_mask(R):
    """Boolean mask keeping the first occurrence of every distinct canonical row."""
    v = _row_keys(R)
    _, first_idx = np.unique(v, return_index=True)
    keep = np.zeros(len(R), dtype=bool)
    keep[first_idx] = True
    return keep


def fit_transform_canonical(R, is_cat, meta_cols, fit_idx, val_idx, test_idx):
    """Fit categorical vocab and (later) scaler on FIT only; unseen category -> -1."""
    n, n_f = R.shape
    out = np.zeros((n, n_f), dtype=np.float32)
    unseen, detail = {}, []
    for j in range(n_f):
        col = R[:, j]
        if is_cat[j]:
            uc = np.unique(col[fit_idx])
            pos = np.searchsorted(uc, col).astype(np.int64)
            pos_c = np.minimum(pos, len(uc) - 1)
            valid = uc[pos_c] == col
            ids = np.where(valid, pos, -1).astype(np.float32)
            u_val = int((~valid[val_idx]).sum())
            u_te = int((~valid[test_idx]).sum())
            out[:, j] = ids
            unseen[meta_cols[j]["name"]] = {"fit_vocab": int(len(uc)), "val_unseen": u_val, "test_unseen": u_te}
            detail.append({"name": meta_cols[j]["name"], "kind": "categorical", "n_fit_categories": int(len(uc)),
                           "val_unseen": u_val, "test_unseen": u_te})
        else:
            out[:, j] = col.astype(np.float32)
            detail.append({"name": meta_cols[j]["name"], "kind": "numeric"})
    return out, unseen, detail


def apply_scaler(X, fit_idx):
    sc = StandardScaler(copy=False)
    sc.fit(X[fit_idx])
    scale = np.where(sc.scale_ == 0, 1.0, sc.scale_)
    Xs = ((X - sc.mean_) / scale).astype(np.float32)
    return Xs, sc.mean_.astype(np.float64), scale.astype(np.float64)


def _overlap(R, parts):
    """Rows of one split whose canonical vector also occurs in another split."""
    items = list(parts.items())
    ks = {name: _row_keys(R[idx]) for name, idx in items}
    out = {}
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][0], items[j][0]
            out[f"{a}_in_{b}"] = int(np.isin(ks[a], np.unique(ks[b])).sum())
    return out


def _greedy_group_split(gid, glab, gsz, n_cls, fracs=(0.68, 0.12, 0.20)):
    """Assign whole groups to 3 splits so that per-majority-class row counts approach fracs."""
    ng = int(gid.max()) + 1
    assign = -np.ones(ng, dtype=np.int64)
    for c in range(n_cls):
        gs = np.where(glab == c)[0]
        gs = gs[np.argsort(-gsz[gs])]
        target = np.array(fracs) * gsz[gs].sum()
        got = np.zeros(3)
        for gg in gs:
            s = int(np.argmax(target - got))
            assign[gg] = s
            got[s] += gsz[gg]
    return assign


def load_edge():
    t0 = time.time()
    print("[edge] reading ARFF header ...", flush=True)
    attrs, kind, nhead = [], {}, 0
    with open(EDGE_ARFF, "r", encoding="utf-8", errors="replace") as fh:
        for ln, line in enumerate(fh):
            s = line.strip()
            if s.upper().startswith("@ATTRIBUTE"):
                parts = s.split(None, 2)
                name = parts[1].strip().strip("'\"")
                typ = parts[2].strip()
                attrs.append(name)
                kind[name] = "categorical" if typ.startswith("{") else typ.lower()
            if s.upper().startswith("@DATA"):
                nhead = ln + 1
                break
    df = pd.read_csv(EDGE_ARFF, skiprows=nhead, header=None, names=attrs,
                     quotechar="'", sep=",", low_memory=False, na_values=["?"],
                     encoding="utf-8", encoding_errors="replace")
    print(f"[edge] parsed {df.shape} in {time.time()-t0:.1f}s", flush=True)
    feat_cols = [c for c in attrs if c not in EDGE_LABELS]
    cat_cols = [c for c in feat_cols if kind[c] == "categorical"]
    macro_names = sorted(df["attack_macro_cat"].astype(str).str.strip().unique())
    y_macro = df["attack_macro_cat"].astype(str).str.strip().map({k: i for i, k in enumerate(macro_names)}).to_numpy(np.int64)
    type_names = sorted(df["Attack_type"].astype(str).str.strip().unique())
    y_type = df["Attack_type"].astype(str).str.strip().map({k: i for i, k in enumerate(type_names)}).to_numpy(np.int64)
    n_raw = len(df)

    R, is_cat, meta_cols = canonical_matrix(df, feat_cols, cat_cols)
    del df
    keep = dedup_mask(R)
    n_dup = int((~keep).sum())
    dup_by_class = {macro_names[c]: int(((~keep) & (y_macro == c)).sum()) for c in range(len(macro_names))}
    dup_by_type = {type_names[c]: int(((~keep) & (y_type == c)).sum()) for c in range(len(type_names))}
    R, y_macro, y_type = R[keep], y_macro[keep], y_type[keep]
    print(f"[edge] dedup removed {n_dup} rows; kept {len(R)}", flush=True)

    fit, val, te = split_indices(y_macro)
    X, unseen, detail = fit_transform_canonical(R, is_cat, meta_cols, fit, val, te)
    Xs, mean, scale = apply_scaler(X, fit)
    overlap = _overlap(R, {"fit": fit, "val": val, "test": te})
    meta = {"dataset": "Edge-IIoTset", "n_raw": int(n_raw), "n_total": int(len(R)),
            "dup_removed": n_dup, "dup_removed_by_class": dup_by_class,
            "dup_removed_by_type": dup_by_type, "n_features": len(feat_cols),
            "cat_cols": cat_cols, "split": {"fit": len(fit), "val": len(val), "test": len(te)},
            "split_rule": "canonical row-level dedup, then stratified 68/12/20 by macro class (seed 42); no address/port fields released, grouping not possible",
            "cross_split_identical_after_split": overlap,
            "macro_names": macro_names, "type_names": type_names, "unseen": unseen,
            "columns": detail, "seed": 42,
            "fit_class_counts": {macro_names[c]: int((y_macro[fit] == c).sum()) for c in range(len(macro_names))},
            "test_class_counts": {macro_names[c]: int((y_macro[te] == c).sum()) for c in range(len(macro_names))},
            "test_type_counts": {type_names[c]: int((y_type[te] == c).sum()) for c in range(len(type_names))},
            "fit_type_counts": {type_names[c]: int((y_type[fit] == c).sum()) for c in range(len(type_names))}}
    np.savez(os.path.join(OUT, "edge_v8.npz"),
             X_fit=Xs[fit], y_fit=y_macro[fit], X_val=Xs[val], y_val=y_macro[val],
             X_test=Xs[te], y_test=y_macro[te],
             row_fit=fit.astype(np.int64), row_val=val.astype(np.int64), row_test=te.astype(np.int64),
             y_type_fit=y_type[fit], y_type_val=y_type[val], y_type_test=y_type[te],
             feature_names=np.array(feat_cols, dtype=object),
             macro_names=np.array(macro_names, dtype=object),
             type_names=np.array(type_names, dtype=object),
             scaler_mean=mean, scaler_scale=scale, meta=json.dumps(meta, ensure_ascii=False))
    print(f"[edge] done {time.time()-t0:.1f}s  fit/val/test={len(fit)}/{len(val)}/{len(te)}", flush=True)
    return meta


def load_ton():
    t0 = time.time()
    df = pd.read_csv(TON_CSV, low_memory=False, encoding="utf-8-sig")
    print(f"[ton] raw {df.shape}", flush=True)
    ms = df["type"].astype(str).str.strip().str.lower().map(TON_MAP)
    df = df[ms.notna()].reset_index(drop=True)
    n_raw = len(df)
    macro_names = sorted(set(ms[ms.notna()].astype(str)))
    y_macro = ms[ms.notna()].astype(str).map({k: i for i, k in enumerate(macro_names)}).to_numpy(np.int64)
    drop = {"src_ip", "dst_ip", "label", "type"}
    feat_cols = [c for c in df.columns if c not in drop]
    cat_cols = [c for c in feat_cols if not pd.api.types.is_numeric_dtype(df[c])]

    R, is_cat, meta_cols = canonical_matrix(df, feat_cols, cat_cols)
    keep = dedup_mask(R)
    n_dup = int((~keep).sum())
    dup_by_class = {macro_names[c]: int(((~keep) & (y_macro == c)).sum()) for c in range(len(macro_names))}
    gsrc = (df["src_ip"].astype(str) + "|" + df["dst_ip"].astype(str) + "|"
            + df["proto"].astype(str) + "|" + df["dst_port"].astype(str))
    del df
    R, y_macro, gsrc = R[keep], y_macro[keep], gsrc[keep].reset_index(drop=True)
    print(f"[ton] dedup removed {n_dup} rows; kept {len(R)}", flush=True)

    # endpoint-tuple groups
    gcode, guniq = pd.factorize(gsrc, sort=True)
    ng = len(guniq)
    nc = len(macro_names)
    cnt = np.zeros((ng, nc), dtype=np.int64)
    np.add.at(cnt, (gcode, y_macro), 1)
    glab = cnt.argmax(1)
    pure = cnt.max(1) == cnt.sum(1)
    gsz = cnt.sum(1)
    assign = _greedy_group_split(gcode, glab, gsz, nc)
    row_split = assign[gcode]
    fit = np.where(row_split == 0)[0]
    val = np.where(row_split == 1)[0]
    te = np.where(row_split == 2)[0]
    assert len(fit) + len(val) + len(te) == len(R)
    straddle = int(sum(len(set(gcode[p]) & set(gcode[q])) for p, q in ((fit, val), (fit, te), (val, te))))

    X, unseen, detail = fit_transform_canonical(R, is_cat, meta_cols, fit, val, te)
    Xs, mean, scale = apply_scaler(X, fit)
    overlap = _overlap(R, {"fit": fit, "val": val, "test": te})
    cls = lambda idx: {macro_names[c]: int((y_macro[idx] == c).sum()) for c in range(nc)}
    meta = {"dataset": "TON-IoT", "n_raw": int(n_raw), "n_total": int(len(R)),
            "dup_removed": n_dup, "dup_removed_by_class": dup_by_class,
            "n_features": len(feat_cols), "cat_cols": cat_cols,
            "split": {"fit": len(fit), "val": len(val), "test": len(te)},
            "split_rule": "canonical row-level dedup; group = (src_ip, dst_ip, proto, dst_port); whole groups assigned to fit/val/test by size-aware greedy assignment within each group majority class targeting 68/12/20 per class",
            "groups": {"n_groups": int(ng), "n_pure_groups": int(pure.sum()), "n_mixed_groups": int((~pure).sum()),
                       "rows_in_mixed_groups": int(gsz[~pure].sum()), "median_rows_per_group": float(np.median(gsz)),
                       "max_rows_per_group": int(gsz.max()), "n_groups_fit": int(len(set(gcode[fit]))),
                       "n_groups_val": int(len(set(gcode[val]))), "n_groups_test": int(len(set(gcode[te])))},
            "cross_split_identical_after_split": overlap, "group_straddle": straddle,
            "fit_class_counts": cls(fit), "val_class_counts": cls(val), "test_class_counts": cls(te),
            "macro_names": macro_names, "unseen": unseen, "columns": detail, "seed": 42}
    np.savez(os.path.join(OUT, "ton_v8.npz"),
             X_fit=Xs[fit], y_fit=y_macro[fit], X_val=Xs[val], y_val=y_macro[val],
             X_test=Xs[te], y_test=y_macro[te],
             row_fit=fit.astype(np.int64), row_val=val.astype(np.int64), row_test=te.astype(np.int64),
             feature_names=np.array(feat_cols, dtype=object),
             macro_names=np.array(macro_names, dtype=object),
             scaler_mean=mean, scaler_scale=scale, meta=json.dumps(meta, ensure_ascii=False))

    # sensitivity variant: same deduplicated rows, row-level stratified random split (68/12/20, seed 42)
    fit2, val2, te2 = split_indices(y_macro)
    X2, unseen2, detail2 = fit_transform_canonical(R, is_cat, meta_cols, fit2, val2, te2)
    Xs2, mean2, scale2 = apply_scaler(X2, fit2)
    meta2 = dict(meta)
    meta2.update({"split": {"fit": len(fit2), "val": len(val2), "test": len(te2)},
                  "split_rule": "canonical row-level dedup, then row-level stratified 68/12/20 by macro class (seed 42); sensitivity variant without endpoint grouping",
                  "cross_split_identical_after_split": _overlap(R, {"fit": fit2, "val": val2, "test": te2}),
                  "fit_class_counts": cls(fit2), "val_class_counts": cls(val2), "test_class_counts": cls(te2)})
    meta2.pop("groups", None)
    np.savez(os.path.join(OUT, "ton_rs_v8.npz"),
             X_fit=Xs2[fit2], y_fit=y_macro[fit2], X_val=Xs2[val2], y_val=y_macro[val2],
             X_test=Xs2[te2], y_test=y_macro[te2],
             row_fit=fit2.astype(np.int64), row_val=val2.astype(np.int64), row_test=te2.astype(np.int64),
             feature_names=np.array(feat_cols, dtype=object),
             macro_names=np.array(macro_names, dtype=object),
             scaler_mean=mean2, scaler_scale=scale2, meta=json.dumps(meta2, ensure_ascii=False))
    print(f"[ton] done {time.time()-t0:.1f}s  fit/val/test={len(fit)}/{len(val)}/{len(te)} "
          f"groups={ng} mixed={int((~pure).sum())}", flush=True)
    return meta


if __name__ == "__main__":
    which = sys.argv[1:] or ["edge", "ton"]
    rep = {}
    p = os.path.join(OUT, "prep_report.json")
    if os.path.isfile(p):
        rep = json.load(open(p, encoding="utf-8"))
    if "edge" in which:
        rep["edge"] = load_edge()
    if "ton" in which:
        rep["ton"] = load_ton()
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    for k, v in rep.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk in (
            "n_raw", "n_total", "dup_removed_by_class", "split", "groups", "fit_class_counts",
            "test_class_counts", "cross_split_identical_after_split", "group_straddle")}, ensure_ascii=False))
