#!/usr/bin/env python3
"""Generate supplementary tables S1 (15 attack types) and S2 (online window accounting)."""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.abspath(os.path.join(HERE, "..", "paper_v8", "supplementary"))
os.makedirs(OUT, exist_ok=True)


def fmt(x, d=3):
    return "---" if x is None else f"{x:.{d}f}"


def main():
    # ---- S1: 15 attack-type breakdown (Edge-IIoTset, canonical split, seed 42)
    p = os.path.join(RES, "edge_type15.json")
    if os.path.isfile(p):
        d = json.load(open(p, encoding="utf-8"))
        names = d["classes"]
        A = d["models"]["A_full_balanced"]; C = d["models"]["C1_l1pruned_ft_plain"]
        rows = []
        for n in names:
            a = A["per_type"][n]; c = C["per_type"][n]
            rows.append(f"{n.replace('_', ' ')} & {a['support']} & {fmt(a['P'])} & {fmt(a['R'])} & {fmt(a['F1'])} & "
                        f"{fmt(c['P'])} & {fmt(c['R'])} & {fmt(c['F1'])} \\\\")
        en = ["\\begin{table}[!ht]", "\\caption{Supplementary Table S1: Edge-IIoTset 15-type breakdown on the canonical split "
              f"(test windows $n={d['n_test']:,}$, seed 42). A: full CNN, balanced CE, 60 epochs; C1: $\\ell_1$-pruned $r=0.5$ "
              "from A and fine-tuned with plain CE, $10^{-4}$, 60 epochs. Columns: support, and precision / recall / F1 per type "
              "for A and C1.}", "\\label{tab:supp_s1}", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
              "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
              "Type & Support & \\multicolumn{3}{c}{A (full, balanced)} & \\multicolumn{3}{c}{C1 (pruned, plain FT)} \\\\",
              " & & P & R & F1 & P & R & F1 \\\\", "\\midrule"]
        en += rows
        en += ["\\midrule",
               f"Macro avg & {d['n_test']:,} & & & {fmt(A['macro_f1'])} & & & {fmt(C['macro_f1'])} \\\\",
               f"Accuracy & & & & {fmt(A['acc'])} & & & {fmt(C['acc'])} \\\\",
               "\\bottomrule", "\\end{tabular}", "\\end{table}"]
        open(os.path.join(OUT, "tab_s1.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(en) + "\n")
        zh = [r.replace("Supplementary Table S1: Edge-IIoTset 15-type breakdown on the canonical split ",
                        "补充表 S1：规范划分下 Edge-IIoTset 的 15 类攻击类型细分结果")
              for r in en]
        open(os.path.join(OUT, "tab_s1_zh.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(zh) + "\n")
        print("S1 ok", len(rows))

    # ---- S2: online window accounting
    p = os.path.join(RES, "online_summary.json")
    if os.path.isfile(p):
        o = json.load(open(p, encoding="utf-8"))
        rows = []
        for t in o["traces"]:
            out = t.get("outside_recorded")
            if out is None:
                out = t["windows"] - t["labeled"] - (t.get("boundary_excluded") or 0)
            rows.append(f"{t['tag'].split('_')[0]} & {t['windows']} & {t.get('boundary_excluded', '---')} & {out} & "
                        f"{t['labeled']} & {t['attack_windows']} & {t['normal_windows']} & {t['correct']} \\\\")
        nm = o.get("normal")
        if nm:
            nout = nm.get("boundary_excluded")
            rows.append(f"normal (30 min) & {nm['windows']} & {nout if nout is not None else '---'} & --- & {nm['labeled']} & --- & {nm['normal_windows']} & {nm['correct']} \\\\")
        en = ["\\begin{table}[!ht]", "\\caption{Supplementary Table S2: window accounting of the prospective online runs. "
              "Processed $=$ labelled $+$ boundary-excluded $+$ outside-recorded; every processed window is accounted for.}",
              "\\label{tab:supp_s2}", "\\centering\\scriptsize", "\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
              "Run & Processed & Boundary excl. & Outside rec. & Labelled & Attack win. & Normal win. & Correct \\\\", "\\midrule"]
        en += rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        open(os.path.join(OUT, "tab_s2.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(en) + "\n")
        print("S2 ok", len(rows))

    gen_extra()

def gen_extra():
    """S3 per-seed results, S4 experiment registry, S5 full SHAP contrast, S6 repeated timing."""
    import hashlib
    import numpy as np

    def wr(name, lines):
        open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")

    def md5(path):
        if not os.path.isfile(path):
            return "---"
        return hashlib.md5(open(path, "rb").read()).hexdigest()[:12]

    # ---- S3: per-seed macro-F1 (registry of numeric results)
    pub = {}
    for ds in ("edge", "ton", "ton_rs"):
        p = os.path.join(RES, f"public_{ds}.json")
        if os.path.isfile(p):
            pub[ds] = json.load(open(p, encoding="utf-8"))
    if pub:
        titles = {"edge": "Edge-IIoTset (row split)",
                  "ton": "TON-IoT (endpoint-group split)",
                  "ton_rs": "TON-IoT (row-stratified sensitivity split)"}
        groups = ["A", "F", "B1", "B2", "C1", "C2", "R1", "E_bal", "E_plain"]
        o = ["\\begin{table}[!ht]",
             "\\caption{Supplementary Table S3: per-seed macro-F1 of the nine Study~I "
             "configurations on all three split variants (five seeds: 42, 123, 777, 2024, 2025). "
             "The last column is the mean $\\pm$ SD used in the main tables.}",
             "\\label{tab:supp_s3}", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             "Config. & s42 & s123 & s777 & s2024 & s2025 & mean $\\pm$ SD \\\\", "\\midrule"]
        for ds in ("edge", "ton", "ton_rs"):
            if ds not in pub:
                continue
            d = pub[ds]; seeds = d["seeds"]
            o.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{{titles[ds]}}}}} \\\\")
            for g in groups:
                v = [d["groups"][g][str(sd)]["metrics"]["f1"] for sd in seeds]
                o.append(f"{g.replace('_', '\\_')} & " + " & ".join(f"{x:.4f}" for x in v) +
                         f" & ${np.mean(v):.4f}\\pm{np.std(v, ddof=1):.4f}$ \\\\")
            o.append("\\midrule")
        o[-1] = "\\bottomrule"
        o += ["\\end{tabular}", "\\end{table}"]
        wr("tab_s3.tex", o)
        print("S3 ok")

    # ---- S4: experiment registry (answers the batch/checkpoint identity question)
    rows = [
        ("E1", "Edge/TON/TON-rs canonical splits", "42,123,777,2024,2025", "A,F,B1,B2,C1,C2,R1,E_bal,E_plain",
         "analysis/models/{ds}_{g}_s{seed}.pt", "Tables 5--6, Figs. 2--3"),
        ("E2", "same splits, seed 42 predictions", "42", "all nine configs",
         "analysis/results/preds/{ds}_*.npz + mcnemar in summary.json", "Suppl. Table S7"),
        ("E3", "Edge/TON/TON-rs canonical splits", "42,123,777,2024,2025", "LogReg, RF, XGBoost, MLP",
         "analysis/results/public_{ds}.json (baselines)", "Table 4"),
        ("E4", "Edge/TON, seed 42, independent training batch", "42", "A recipe under 5 column permutations",
         "analysis/results/public_{ds}.json (order_control)", "Suppl. Table S10; not E1 checkpoints"),
        ("E5", "Edge canonical split, seed 42", "42", "A,F,B1,B2,C1,C2,R1,E_plain",
         "analysis/models/edge_{g}_s42.pt; analysis/shap/phi_{g}_bg{0,1}.npz", "Table 7, Fig. 5"),
        ("E6", "Edge canonical split", "1042", "A, C1 on 15-type target",
         "analysis/results/edge_type15.json", "Suppl. Table S1"),
        ("E7", "testbed B, five session-grouped folds", "42", "10 CV candidate models",
         "analysis/pi_bundle/*.npz, *.joblib, *.json; analysis/results/pi_models.json", "Table 9 rows 1--10, Fig. 7"),
        ("E8", "testbed B, fold-0 test (2,288 windows)", "---", "frozen M2 deployment CNN",
         "analysis/pi_bundle/cnn_deployed.npz (87fb713fa02d)", "Table 9 last row, all online traces, KernelSHAP"),
        ("E9", "testbed B, fold-0 test", "---", "all 10 CV models + frozen artefact",
         "analysis/results/pi_bench.json, pi_frozen_bench.json, pi_preds/", "Table 9, Sec. V-C, Suppl. Table S9"),
        ("E10", "testbed B, 10 prospective 280 s traces", "307,409,503,507,509,511,513,515,517,519",
         "frozen M2 deployment CNN", "analysis/online_traces/*/report.json", "Table 10, Fig. 8, Suppl. Table S8"),
        ("E11", "testbed B, 30 min normal-only", "601", "frozen M2 deployment CNN",
         "analysis/online_traces/normal_s601/report.json", "Table 10, Sec. V-D"),
        ("E12", "testbed B, fold-0 fit split", "---", "KernelSHAP on frozen CNN",
         "testbed_b/results/shap_pi_result_*.json", "Sec. V-E"),
    ]
    o = ["\\begin{table}[!ht]",
         "\\caption{Supplementary Table S4: experiment registry. Each batch has a distinct ID, "
         "dataset/split, seed set, checkpoint artefact and destination in the paper. In particular "
         "E4 (feature-order control), E7 (cross-validation models) and E8 (frozen deployment model) "
         "are different training batches / weight files even when the seed is 42. "
         "Artefact paths are relative to the root of the public repository.}",
         "\\label{tab:supp_s4}", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{@{}lp{2.0cm}p{2.3cm}p{3.0cm}p{4.3cm}p{2.6cm}@{}}", "\\toprule",
         "ID & Dataset / split & Seed(s) & Model / checkpoint & Artefact & Used in \\\\", "\\midrule"]
    for r in rows:
        cells = [x.replace("_", "\\_").replace("#", "\\#") for x in r]
        cells[4] = cells[4].replace("\\_", "\\_\\allowbreak ").replace("/", "/\\allowbreak ")
        # Narrow p-columns cannot justify long comma-separated token lists.
        for ci in (1, 2, 3, 5):
            cells[ci] = cells[ci].replace(",", ",\\allowbreak ").replace("/", "/\\allowbreak ")
        o.append(" & ".join(cells) + " \\\\")
    o += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    wr("tab_s4.tex", o)
    print("S4 ok", len(rows))

    # ---- S5: complete SHAP contrast (same / cross background) + top-10 rankings
    p = os.path.join(RES, "shap_consistency.json")
    if os.path.isfile(p):
        sc = json.load(open(p, encoding="utf-8"))
        o = ["\\begin{table}[!ht]",
             "\\caption{Supplementary Table S5: complete Expected-Gradients (GradientSHAP) attribution "
             "contrasts on 572 stratified Edge-IIoTset test records. Same BG = first background draw for both "
             "models; cross BG = first draw for the first model and second draw for the second. "
             "Matched pairs B1--C1 and B2--C2 differ only in channel pruning.}",
             "\\label{tab:supp_s5}", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
             "Pair & BG & $\\rho$ & Top-5 & Top-10 & Cosine & Sign & Pred. agr. \\\\", "\\midrule"]
        for pk, v in sc.get("pairs", {}).items():
            for mode in ("same_background", "cross_background"):
                d = v.get(mode, {})
                if not d:
                    continue
                o.append(" & ".join([pk.replace("_vs_", " vs ").replace("_", "\\_"),
                                     "same" if mode == "same_background" else "cross",
                                     f"{d['global_spearman']:.4f}", f"{d['global_top5_overlap']}/5",
                                     f"{d['global_top10_overlap']}/10", f"{d['sample_cosine_mean']:.4f}",
                                     f"{d['sample_sign_agreement']:.4f}", f"{d['prediction_agreement']:.4f}"]) + " \\\\")
        o += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        wr("tab_s5.tex", o)
        # separate top-10 rankings table
        o = ["\\begin{table*}[!ht]",
             "\\caption{Supplementary Table S5b: global top-10 features by mean $|\\phi|$ of the "
             "predicted class for the eight audited checkpoints (first background draw), shown in "
             "two side-by-side panels of four checkpoints each.}",
             "\\label{tab:supp_s5b}", "\\centering\\scriptsize", "\\setlength{\\tabcolsep}{5pt}"]
        items = list(sc.get("models", {}).items())
        half = (len(items) + 1) // 2
        for ci, chunk in enumerate((items[:half], items[half:])):
            o += ["\\begin{tabular}[t]{@{}rlr@{}}", "\\toprule",
                  "Checkpoint & Feature & mean $|\\phi|$ \\\\", "\\midrule"]
            for gi, (g, m) in enumerate(chunk):
                for j, it in enumerate(m.get("global_top10", [])):
                    o.append(f"{g.replace('_', '\\_') if j == 0 else ''} & "
                             f"{it['feature'].replace('_', '\\_')} & {it['mean_abs_phi']:.3f} \\\\")
                if gi < len(chunk) - 1:
                    o.append("\\midrule")
            o += ["\\bottomrule", "\\end{tabular}"]
            if ci == 0:
                o.append("\\hfill")
        o += ["\\end{table*}"]
        wr("tab_s5b.tex", o)
        print("S5 ok")

    # ---- S6: repeated device timing + artefact identity
    p = os.path.join(RES, "pi_frozen_bench.json")
    if os.path.isfile(p):
        fb = json.load(open(p, encoding="utf-8"))
        o = ["\\begin{table}[!ht]",
             "\\caption{Supplementary Table S6: three repeated on-device benchmarks of the frozen "
             "deployment artefact (cnn\\_deployed.npz) and of the MLP, on the 2,288 fold-0 windows. "
             "Latency includes standardisation and the forward pass; RSS is VmHWM. The frozen CNN "
             "checkpoint has MD5 prefix 87fb713fa02d and 174,836 bytes; the retrained CV $r=0.5$ "
             "checkpoint (cnn\\_pruned\\_r50.npz) has 8c1ed51c0938 and 174,780 bytes.}",
             "\\label{tab:supp_s6}", "\\centering\\scriptsize", "\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
             "Model & Run & Acc & Macro-F1 & P50 (ms) & P95 (ms) & P99 (ms) & RSS (MB) \\\\", "\\midrule"]
        for m in ("cnn_deployed", "mlp"):
            for i, r in enumerate(fb.get(m, []), 1):
                o.append(" & ".join([m.replace("_", "\\_"), str(i), f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}",
                                     f"{r['latency_ms']['p50']:.4f}", f"{r['latency_ms']['p95']:.4f}",
                                     f"{r['latency_ms']['p99']:.4f}", f"{r['peak_rss_kb']/1024:.1f}"]) + " \\\\")
            o.append("\\midrule")
        o[-1] = "\\bottomrule"
        o += ["\\end{tabular}", "\\end{table}"]
        wr("tab_s6.tex", o)
        print("S6 ok")




if __name__ == "__main__":
    main()
