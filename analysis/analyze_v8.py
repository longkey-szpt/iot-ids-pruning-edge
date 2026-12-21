#!/usr/bin/env python3
"""Summarise the v8 controlled experiments (public benchmarks + on-device Pi harness).

Reads results/public_{ton,ton_rs,edge}.json, results/preds/*.npz, results/pi_models.json,
results/pi_bench.json and writes results/summary.json plus a console digest.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PRED = os.path.join(RES, "preds")
GROUPS = ["A", "F", "B1", "B2", "C1", "C2", "R1", "E_bal", "E_plain"]
TCRIT = {4: 2.7764451051977987, 9: 2.2621571627409915}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def tcrit(df):
    return TCRIT.get(df, float(stats.t.ppf(0.975, df)))


def mcnemar_stats(c1_ok, c2_ok):
    """c1_ok, c2_ok: boolean arrays of correctness of two models on the same test rows."""
    n = len(c1_ok)
    b = int(np.sum(c1_ok & ~c2_ok)); c = int(np.sum(~c1_ok & c2_ok))
    d = (b - c) / n
    var = ((b + c) - (b - c) ** 2 / n) / (n ** 2)
    se = float(np.sqrt(var))
    chi2 = (abs(b - c) - 1.0) ** 2 / (b + c) if (b + c) > 0 else 0.0
    p = float(stats.chi2.sf(chi2, 1))
    p_exact = float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))) if (b + c) > 0 else 1.0
    return {"n": n, "b": b, "c": c, "delta_acc": d, "se": se,
            "ci95": [d - 1.959963984540054 * se, d + 1.959963984540054 * se],
            "chi2_cc": chi2, "p_chi2": p, "p_exact": p_exact}


def summary_table(d, seeds):
    out = {"groups": {}, "paired": {}, "baselines": {}, "order": {}}
    G = d["groups"]
    for g in GROUPS:
        if g not in G:
            continue
        f = [G[g][str(s)]["metrics"]["f1"] for s in seeds if str(s) in G[g]]
        a = [G[g][str(s)]["metrics"]["acc"] for s in seeds if str(s) in G[g]]
        ep = [G[g][str(s)]["extra"]["train"].get("epochs_run", G[g][str(s)]["extra"]["train"].get("epoch"))
              for s in seeds if str(s) in G[g]]
        rec = G[g][str(seeds[0])]
        out["groups"][g] = {"n_seeds": len(f), "f1_mean": float(np.mean(f)), "f1_sd": float(np.std(f, ddof=1)) if len(f) > 1 else 0.0,
                            "f1": [round(x, 5) for x in f],
                            "acc_mean": float(np.mean(a)), "acc_sd": float(np.std(a, ddof=1)) if len(a) > 1 else 0.0,
                            "acc": [round(x, 5) for x in a],
                            "params": rec["params"], "flops": rec.get("flops"),
                            "desc": rec["extra"].get("desc"), "epochs_mean": float(np.mean([e for e in ep if e is not None])) if ep else None,
                            "per_class_mean": None}
        # per-class mean F1 across seeds
        pcs = {}
        for c, v in rec["metrics"]["per_class"].items():
            pcs[c] = float(np.mean([G[g][str(s)]["metrics"]["per_class"][c]["F1"] for s in seeds if str(s) in G[g]]))
        out["groups"][g]["per_class_mean"] = pcs
    pairs = [("F", "A"), ("B1", "A"), ("B1", "F"), ("B2", "A"), ("C1", "A"), ("C1", "F"), ("C2", "A"),
             ("C1", "E_plain"), ("C1", "R1"), ("C1", "B1"), ("C1", "C2"), ("C1", "E_bal"), ("C2", "B2"),
             ("C2", "E_bal"), ("F", "E_plain"), ("B1", "E_plain"), ("R1", "E_plain"), ("E_plain", "E_bal"),
             ("B1", "B2")]
    def _per_seed(g):
        return {int(s): G[g][s]["metrics"]["f1"] for s in G.get(g, {})}
    for g1, g2 in pairs:
        if g1 not in G or g2 not in G:
            continue
        m1, m2 = _per_seed(g1), _per_seed(g2)
        common = sorted(set(m1) & set(m2))
        if len(common) < 2:
            continue
        x1 = np.array([m1[s] for s in common]); x2 = np.array([m2[s] for s in common])
        dd = x1 - x2; k = len(dd); m = float(dd.mean()); s = float(dd.std(ddof=1)); se = s / np.sqrt(k)
        tc = tcrit(k - 1)
        out["paired"][f"{g1}-{g2}"] = {"mean": m, "sd": s, "ci95": [m - tc * se, m + tc * se],
                                       "t": m / se if se > 0 else float("inf"), "df": k - 1,
                                       "n": k, "seeds": common,
                                       "f1": [round(x, 5) for x in dd]}
    for k, v in d.get("baselines", {}).items():
        out["baselines"][k] = {"f1": v["metrics"]["f1"], "acc": v["metrics"]["acc"],
                               "fit_seconds": v.get("fit_seconds"), "params": v.get("params"),
                               "per_class": {c: v["metrics"]["per_class"][c]["F1"] for c in v["metrics"]["per_class"]}}
    for k, v in d.get("order_control", {}).items():
        out["order"][k] = {"f1": v["metrics"]["f1"], "acc": v["metrics"]["acc"]}
    return out


def main():
    summary = {"public": {}, "mcnemar": {}, "pi": {}}
    for ds in ("ton", "ton_rs", "edge"):
        d = load(f"public_{ds}.json")
        if not d or not d.get("groups"):
            print("missing", ds); continue
        seeds = sorted({int(s) for g in d["groups"] for s in d["groups"][g]})
        st = summary_table(d, seeds)
        st["split"] = d["split"]; st["classes"] = d["class_names"]; st["seeds"] = seeds
        summary["public"][ds] = st
        print(f"\n===== {ds}  split={d['split']['fit']}/{d['split']['val']}/{d['split']['test']}")
        for g in GROUPS:
            if g in st["groups"]:
                r = st["groups"][g]
                print(f"  {g:8s} F1 {r['f1_mean']:.4f}±{r['f1_sd']:.4f}  acc {r['acc_mean']:.4f}±{r['acc_sd']:.4f}  n={r['n_seeds']} params {r['params']}")
        for k, v in st["baselines"].items():
            print(f"  base {k:8s} F1 {v['f1']:.4f} acc {v['acc']:.4f} fit {v['fit_seconds']}s")
        for k, v in st["paired"].items():
            print(f"  {k:12s} {v['mean']*100:+.2f} pp  CI95 [{v['ci95'][0]*100:+.2f},{v['ci95'][1]*100:+.2f}]  t={v['t']:.2f}")
        for k, v in st["order"].items():
            print(f"  order {k:9s} F1 {v['f1']:.4f} acc {v['acc']:.4f}")
        # McNemar from stored s42 predictions
        mc = {}
        def getp(name):
            p = os.path.join(PRED, f"{ds}_{name}_s42.npz")
            return np.load(p) if os.path.isfile(p) else None
        models = {}
        for g in GROUPS:
            z = getp(g)
            if z is not None:
                models[g] = (z["pred"] == z["y_test"])
        for b in ("LogReg", "RandomForest", "XGBoost", "MLP", "MLP"):
            z = getp(b)
            if z is not None:
                models[b] = (z["pred"] == z["y_test"])
        if "C1" in models:
            for other in models:
                if other == "C1":
                    continue
                r = mcnemar_stats(models["C1"], models[other])
                mc[f"C1_vs_{other}"] = r
                print(f"  McNemar C1 vs {other:10s} dAcc {r['delta_acc']*100:+.4f} pp  CI [{r['ci95'][0]*100:+.4f},{r['ci95'][1]*100:+.4f}]  b={r['b']} c={r['c']} chi2={r['chi2_cc']:.1f} p={r['p_chi2']:.2e}")
        if "F" in models:
            for other in ("A", "E_plain", "XGBoost", "RandomForest", "LogReg"):
                if other in models:
                    r = mcnemar_stats(models["F"], models[other])
                    mc[f"F_vs_{other}"] = r
                    print(f"  McNemar F vs {other:10s} dAcc {r['delta_acc']*100:+.4f} pp  CI [{r['ci95'][0]*100:+.4f},{r['ci95'][1]*100:+.4f}]  b={r['b']} c={r['c']} chi2={r['chi2_cc']:.1f} p={r['p_chi2']:.2e}")
        summary["mcnemar"][ds] = mc
    # Pi
    pm = load("pi_models.json"); pb = load("pi_bench.json")
    if pm:
        bench_key = {"LogReg": "logreg", "RandomForest": "rf", "XGBoost": "xgb", "MLP": "mlp", "CNN_full": "cnn_full",
                     "CNN_full_FT": "cnn_full_ft", "CNN_small_scratch": "cnn_small", "CNN_pruned_r30": "cnn_pruned_r30",
                     "CNN_pruned_r50": "cnn_pruned_r50", "CNN_pruned_r70": "cnn_pruned_r70"}
        pi = {}
        for name, v in pm["models"].items():
            b = (pb or {}).get(bench_key.get(name, ""), {})
            pi[name] = {"pooled_f1": v["pooled"]["f1"], "pooled_acc": v["pooled"]["acc"],
                        "cv_fold0_f1": v["fold0"]["f1"], "cv_fold0_acc": v["fold0"]["acc"],
                        "fold0_f1": b.get("macro_f1", v["fold0"]["f1"]), "fold0_acc": b.get("accuracy", v["fold0"]["acc"]),
                        "pooled_per_class": {c: x["F1"] for c, x in v["pooled_per_class"].items()},
                        "dev_f1": b.get("macro_f1"), "dev_acc": b.get("accuracy"),
                        "p50_ms": b.get("latency_ms", {}).get("p50"), "p95_ms": b.get("latency_ms", {}).get("p95"),
                        "p99_ms": b.get("latency_ms", {}).get("p99"), "mean_ms": b.get("latency_ms", {}).get("mean"),
                        "rss_kb": b.get("peak_rss_kb"), "size_bytes": b.get("model_size_bytes"),
                        "cpu_s": b.get("cpu_process_s")}
        summary["pi"]["models"] = pi
        # McNemar on fold-0 test predictions (2,288 windows) if available
        fp_p = os.path.join(RES, "pi_f0_preds.json"); yt_p = os.path.join(HERE, "pi_bundle", "y_test.npy")
        if os.path.isfile(fp_p) and os.path.isfile(yt_p):
            fp = json.load(open(fp_p, encoding="utf-8")); yt = np.load(yt_p)
            ref = "CNN_pruned_r50"
            if ref in fp:
                pmc = {}
                for k, v in fp.items():
                    if k == ref:
                        continue
                    pmc[f"{ref}_vs_{k}"] = mcnemar_stats(np.array(fp[ref]) == yt, np.array(v) == yt)
                    r = pmc[f"{ref}_vs_{k}"]
                    print(f"  McNemar(Pi f0) {ref} vs {k:16s} dAcc {r['delta_acc']*100:+.3f} pp "
                          f"CI [{r['ci95'][0]*100:+.3f},{r['ci95'][1]*100:+.3f}] b={r['b']} c={r['c']} p={r['p_chi2']:.2e}")
                summary["pi"]["mcnemar"] = pmc
        print("\n===== Pi (5-fold pooled / fold-0 device timing)")
        for k, v in pi.items():
            print(f"  {k:18s} pooledF1 {v['pooled_f1']:.4f} acc {v['pooled_acc']:.4f} | fold0 {v['fold0_f1']:.4f} | "
                  f"p50 {v['p50_ms']} p95 {v['p95_ms']} p99 {v['p99_ms']} rss {v['rss_kb']} size {v['size_bytes']}")
    errs = []
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\nsaved summary.json")


if __name__ == "__main__":
    main()
