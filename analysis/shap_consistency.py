#!/usr/bin/env python3
"""SHAP attribution consistency before/after pruning (review P0-5).

- Edge-IIoTset canonical split; stratified explanation sample from test
  (100 per majority class + all 72 MITM = 572) and two independent stratified
  backgrounds from the fit split (20 per class = 120 each).
- Expected Gradients (GradientSHAP; shap.GradientExplainer, nsamples=50) for the
  eight seed-42 Study I checkpoints A, F, B1, B2, C1, C2, R1, E_plain.
- Strictly matched pruning contrasts (B1 vs C1, B2 vs C2) share the parent A, the
  fine-tuning recipe and the learning rate; only channel pruning differs.
- Primary attribution: phi of the model's predicted class; also output-unit and
  true-class views.
- Metrics: Spearman rank correlation, top-5/top-10 overlap, class-wise agreement,
  sample-level cosine/sign agreement, cross-background stability, and
  comprehensiveness/sufficiency deletion curves vs random feature order.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import shap
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from model import LightCNN1D  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = os.path.join(HERE, "results")
SHAPDIR = os.path.join(HERE, "shap")
os.makedirs(SHAPDIR, exist_ok=True)
GROUPS = {
    "A": ("full, balanced CE (parent)", (32, 64, 128)),
    "F": ("full, plain CE", (32, 64, 128)),
    "C1": ("L1-pruned r0.5 of A + FT plain CE", (16, 32, 64)),
    "C2": ("L1-pruned r0.5 of A + FT balanced CE", (16, 32, 64)),
    "B1": ("full (A) + FT plain CE (unpruned FT control)", (32, 64, 128)),
    "B2": ("full (A) + FT balanced CE (unpruned FT control)", (32, 64, 128)),
    "R1": ("random channel r0.5 of A + FT plain CE", (16, 32, 64)),
    "E_plain": ("same-capacity (16,32,64) scratch, plain CE", (16, 32, 64)),
}


def load_model(group, n_f, n_c):
    m = LightCNN1D(n_f, n_c, channels=GROUPS[group][1]).to(DEV)
    m.load_state_dict(torch.load(os.path.join(HERE, "models", f"edge_{group}_s42.pt"), map_location=DEV))
    m.eval()
    return m


@torch.no_grad()
def probs_of(model, X):
    out = []
    for i in range(0, len(X), 4096):
        out.append(torch.softmax(model(torch.from_numpy(X[i:i + 4096]).unsqueeze(1).to(DEV)), 1))
    return torch.cat(out).cpu().numpy()


def top_overlap(a, b, k):
    return int(len(set(np.argsort(a)[::-1][:k]) & set(np.argsort(b)[::-1][:k])))


def analyze_phi(phi, y, pred, n_f, n_c):
    """phi: (N,F,C). Returns importance views."""
    idx = np.arange(len(y))
    phi_pred = phi[idx, :, pred]                        # (N,F) attribution of predicted class
    imp_pred = np.abs(phi_pred).mean(0)                 # primary global importance
    signed_pred = phi_pred.mean(0)
    imp_out = np.array([np.abs(phi[:, :, c]).mean() for c in range(n_c)])  # (C,F) output-unit
    true_groups = {}
    for c in range(n_c):
        m = y == c
        if m.sum() == 0:
            continue
        true_groups[str(c)] = {"n": int(m.sum()),
                               "imp": np.abs(phi[m, :, pred[m]]).mean(0),
                               "signed": phi[m, :, pred[m]].mean(0),
                               "acc": float((pred[m] == c).mean())}
    return {"imp_pred": imp_pred, "signed_pred": signed_pred, "imp_out": imp_out,
            "true_groups": true_groups, "phi_pred": phi_pred, "pred": pred}


def pair_metrics(ra, rb, n_f, n_c, names):
    a, b = ra["imp_pred"], rb["imp_pred"]
    out = {"global_spearman": round(float(spearmanr(a, b).statistic), 4),
           "global_top5_overlap": top_overlap(a, b, 5), "global_top10_overlap": top_overlap(a, b, 10)}
    # output-unit class-wise
    cw = {}
    for c in range(n_c):
        aa, bb = ra["imp_out"][c], rb["imp_out"][c]
        cw[names[c]] = {"spearman": round(float(spearmanr(aa, bb).statistic), 4),
                        "top5_overlap": top_overlap(aa, bb, 5),
                        "top5_a": [names_f[int(j)] for j in np.argsort(aa)[::-1][:5]],
                        "top5_b": [names_f[int(j)] for j in np.argsort(bb)[::-1][:5]]}
    out["output_unit_classes"] = cw
    # true-class groups
    tg = {}
    for k in ra["true_groups"]:
        if k not in rb["true_groups"]:
            continue
        aa, bb = ra["true_groups"][k]["imp"], rb["true_groups"][k]["imp"]
        sa, sb = ra["true_groups"][k]["signed"], rb["true_groups"][k]["signed"]
        cos = float(sa @ sb / (np.linalg.norm(sa) * np.linalg.norm(sb) + 1e-12))
        tg[names[int(k)]] = {"n": ra["true_groups"][k]["n"],
                             "spearman": round(float(spearmanr(aa, bb).statistic), 4),
                             "top5_overlap": top_overlap(aa, bb, 5),
                             "signed_cosine": round(cos, 4),
                             "top5_a": [names_f[int(j)] for j in np.argsort(aa)[::-1][:5]],
                             "top5_b": [names_f[int(j)] for j in np.argsort(bb)[::-1][:5]]}
    out["true_class_groups"] = tg
    # per-sample cosine between phi_pred vectors
    pa, pb = ra["phi_pred"], rb["phi_pred"]
    num = (pa * pb).sum(1); den = np.linalg.norm(pa, axis=1) * np.linalg.norm(pb, axis=1) + 1e-12
    cos = num / den
    out["sample_cosine_mean"] = round(float(np.mean(cos)), 4)
    out["sample_cosine_median"] = round(float(np.median(cos)), 4)
    out["sample_sign_agreement"] = round(float(np.mean(np.sign(pa) == np.sign(pb))), 4)
    out["prediction_agreement"] = round(float(np.mean(ra["pred"] == rb["pred"])), 4)
    return out


def fidelity(model, X, y, pred, phi_pred, ks, seed=7):
    torch.manual_seed(0)
    Xt = torch.from_numpy(X).to(DEV)
    with torch.no_grad():
        base_logits = model(Xt.unsqueeze(1))
        base_p = torch.softmax(base_logits, 1)
        baseline = torch.zeros(len(X), X.shape[1], device=DEV)
        yhat = torch.from_numpy(pred).to(DEV)
        base_py = base_p[torch.arange(len(X)), yhat]
        res = {}
        rng = np.random.RandomState(seed)
        rand_order = np.array([rng.permutation(X.shape[1]) for _ in range(len(X))])
        for k in ks:
            # importance order per sample (descending |phi|)
            order = np.argsort(-np.abs(phi_pred), axis=1)
            rows = np.arange(len(X))[:, None]
            rem = torch.from_numpy(X).clone().to(DEV)
            rem[torch.arange(len(X))[:, None], torch.from_numpy(order[:, :k]).to(DEV)] = 0.0
            kept = torch.zeros_like(Xt)
            kept[torch.arange(len(X))[:, None], torch.from_numpy(order[:, :k]).to(DEV)] = Xt[torch.arange(len(X))[:, None], torch.from_numpy(order[:, :k]).to(DEV)]
            rem_r = Xt.clone()
            rem_r[torch.arange(len(X))[:, None], torch.from_numpy(rand_order[:, :k]).to(DEV)] = 0.0
            kept_r = torch.zeros_like(Xt)
            kept_r[torch.arange(len(X))[:, None], torch.from_numpy(rand_order[:, :k]).to(DEV)] = Xt[torch.arange(len(X))[:, None], torch.from_numpy(rand_order[:, :k]).to(DEV)]
            with torch.no_grad():
                def py_of(Z):
                    p = torch.softmax(model(Z.unsqueeze(1)), 1)
                    return p[torch.arange(len(X)), yhat]
                comp = (base_py - py_of(rem)).mean().item()
                suff = (base_py - py_of(kept)).mean().item()
                comp_r = (base_py - py_of(rem_r)).mean().item()
                suff_r = (base_py - py_of(kept_r)).mean().item()
            res[str(k)] = {"comprehensiveness": round(float(comp), 4), "sufficiency_drop": round(float(suff), 4),
                           "random_comprehensiveness": round(float(comp_r), 4),
                           "random_sufficiency_drop": round(float(suff_r), 4)}
        # AUC over the deletion curve up to max k
        return res


def main():
    global names_f
    t0 = time.time()
    d = np.load(os.path.join(HERE, "data", "edge_v8.npz"), allow_pickle=True)
    X_fit, y_fit = d["X_fit"], d["y_fit"]
    X_te, y_te = d["X_test"], d["y_test"]
    names = [str(c) for c in d["macro_names"]]
    names_f = [str(x) for x in d["feature_names"]]
    n_f, n_c = X_te.shape[1], len(names)
    rng = np.random.RandomState(20261219)
    sel = []
    for c in range(n_c):
        ii = np.where(y_te == c)[0]
        k = len(ii) if c == 3 else min(100, len(ii))     # all 72 MITM + 100 each other class
        sel.append(rng.choice(ii, k, replace=False))
    sel = np.concatenate(sel)
    bg_sel = []
    for seed in (20261219, 20261220):
        r = np.random.RandomState(seed); parts = []
        for c in range(n_c):
            ii = np.where(y_fit == c)[0]
            parts.append(r.choice(ii, min(20, len(ii)), replace=False))
        bg_sel.append(np.concatenate(parts))
    X_ev, y_ev = X_te[sel], y_te[sel]
    print("eval sample", X_ev.shape, "class counts", np.bincount(y_ev, minlength=n_c), flush=True)

    res = {"sample": {"n": int(len(sel)), "per_class": {names[c]: int((y_ev == c).sum()) for c in range(n_c)},
                      "selection": "100 per majority class + all 72 MITM, stratified from test (seed 20261219)"},
           "background": {"n": int(len(bg_sel[0])), "draws": 2, "source": "fit split stratified 20/class"},
           "explainer": "shap.GradientExplainer (Expected Gradients / GradientSHAP), nsamples=50", "models": {}}

    # ---------- explain all models with two backgrounds ----------
    all_phi = {}
    for g in GROUPS:
        model = load_model(g, n_f, n_c)
        pr = probs_of(model, X_ev)
        pred = pr.argmax(1)
        res["models"][g] = {"desc": GROUPS[g][0], "eval_acc": round(float((pred == y_ev).mean()), 4),
                            "eval_macro_f1": round(float(f1_score(y_ev, pred, average="macro")), 4)}
        for bi, bg in enumerate(bg_sel):
            key = f"{g}_bg{bi}"
            fpath = os.path.join(SHAPDIR, f"phi_{key}.npz")
            if os.path.isfile(fpath):
                phi = np.load(fpath)["phi"]
            else:
                t1 = time.time()
                bg_t = torch.from_numpy(X_fit[bg]).unsqueeze(1).to(DEV)
                ex = shap.GradientExplainer(model, bg_t)
                sv = ex.shap_values(torch.from_numpy(X_ev).unsqueeze(1).to(DEV), nsamples=50)
                if isinstance(sv, list):
                    sv = np.stack(sv, axis=-1)
                if sv.ndim == 4:
                    sv = sv[:, 0, :, :]
                phi = np.asarray(sv, dtype=np.float32)
                np.savez_compressed(fpath, phi=phi, pred=pred, y=y_ev, idx=sel)
                print(f"[{key}] shap {phi.shape} in {time.time()-t1:.1f}s", flush=True)
            all_phi[key] = analyze_phi(phi, y_ev, pred, n_f, n_c)
        del model
        torch.cuda.empty_cache()

    # ---------- stability within model across two background draws ----------
    for g in GROUPS:
        ra, rb = all_phi[f"{g}_bg0"], all_phi[f"{g}_bg1"]
        ba = np.load(os.path.join(SHAPDIR, f"phi_{g}_bg0.npz"))["phi"]
        bb = np.load(os.path.join(SHAPDIR, f"phi_{g}_bg1.npz"))["phi"]
        pred = ra["pred"]
        pa = ba[np.arange(len(pred)), :, pred]; pb = bb[np.arange(len(pred)), :, pred]
        cos = (pa * pb).sum(1) / (np.linalg.norm(pa, axis=1) * np.linalg.norm(pb, axis=1) + 1e-12)
        res["models"][g]["stability_across_backgrounds"] = {
            "global_spearman": round(float(spearmanr(ra["imp_pred"], rb["imp_pred"]).statistic), 4),
            "top5_overlap": top_overlap(ra["imp_pred"], rb["imp_pred"], 5),
            "sample_cosine_mean": round(float(np.mean(cos)), 4)}

    # ---------- pair consistency ----------
    pairs = [("F", "C1"), ("A", "C1"), ("A", "F"),
             ("B1", "C1"), ("B2", "C2"), ("C1", "R1"), ("C1", "E_plain")]
    res["pairs"] = {}
    res["pair_descriptions"] = {"F_vs_C1": "main pre/post pruning pair (full plain CE vs L1-pruned + FT plain CE)",
                                "A_vs_C1": "parent (balanced CE) vs pruned + FT plain CE",
                                                                "A_vs_F": "loss change only (balanced vs plain CE, both full from scratch)",
                                "B1_vs_C1": "strictly matched pruning contrast: same parent A, same plain-CE fine-tuning and lr; only channel pruning differs",
                                "B2_vs_C2": "strictly matched pruning contrast under balanced-CE fine-tuning",
                                "C1_vs_R1": "channel-selection rule (L1 vs random) under the same fine-tuning",
                                "C1_vs_E_plain": "same capacity and loss, different training history (pruned+FT vs scratch)"}
    for a, b in pairs:
        pm = pair_metrics(all_phi[f"{a}_bg0"], all_phi[f"{b}_bg0"], n_f, n_c, names)
        # cross-background pairs: A_bg0 vs C1_bg1 etc. (conservative stability-inclusive estimate)
        pm_x = pair_metrics(all_phi[f"{a}_bg0"], all_phi[f"{b}_bg1"], n_f, n_c, names)
        res["pairs"][f"{a}_vs_{b}"] = {"same_background": pm, "cross_background": pm_x}
        print(f"[pair {a}-{b}] rho={pm['global_spearman']} top5={pm['global_top5_overlap']} "
              f"top10={pm['global_top10_overlap']} cosine={pm['sample_cosine_mean']} pred_agree={pm['prediction_agreement']}", flush=True)

    # ---------- global top-10 tables + per-class top-5 ----------
    for g in GROUPS:
        r = all_phi[f"{g}_bg0"]
        order = np.argsort(r["imp_pred"])[::-1][:10]
        res["models"][g]["global_top10"] = [
            {"rank": int(i + 1), "feature": names_f[int(j)], "mean_abs_phi": round(float(r["imp_pred"][j]), 3)}
            for i, j in enumerate(order)]
        res["models"][g]["per_true_class_top5"] = {
            names[int(c)]: [names_f[int(j)] for j in np.argsort(v["imp"])[::-1][:5]]
            for c, v in r["true_groups"].items()}
        res["models"][g]["per_output_unit_top5"] = {
            names[c]: [names_f[int(j)] for j in np.argsort(r["imp_out"][c])[::-1][:5]] for c in range(n_c)}

    # ---------- fidelity (pred-class probability drop) ----------
    ks = [1, 2, 5, 10, 15, 20]
    for g in GROUPS:
        model = load_model(g, n_f, n_c)
        phi_pred = all_phi[f"{g}_bg0"]["phi_pred"]
        res["models"][g]["fidelity"] = fidelity(model, X_ev, y_ev, all_phi[f"{g}_bg0"]["pred"], phi_pred, ks)
        print(f"[fidelity {g}] k=5 {res['models'][g]['fidelity']['5']}", flush=True)
        del model
        torch.cuda.empty_cache()

    # top-8 global features (mean |phi| of the predicted class) for F and C1, ranked by their average
    iF = np.asarray(all_phi["F_bg0"]["imp_pred"]); iC = np.asarray(all_phi["C1_bg0"]["imp_pred"])
    top = np.argsort(-(iF + iC) / 2.0)[:8]
    json.dump({"rank_names": [names_f[int(j)] for j in top],
               "F": [round(float(iF[j]), 4) for j in top],
               "C1": [round(float(iC[j]), 4) for j in top]},
              open(os.path.join(OUT, "shap_top_features.json"), "w", encoding="utf-8"), indent=1)
    json.dump(res, open(os.path.join(OUT, "shap_consistency.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("saved shap_consistency.json", time.time() - t0, "s", flush=True)


if __name__ == "__main__":
    main()
