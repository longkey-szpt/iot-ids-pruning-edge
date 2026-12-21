#!/usr/bin/env python3
"""Generate all numeric LaTeX tables (EN + ZH) for paper_v8 from result JSONs."""
from __future__ import annotations

import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT_EN = os.path.abspath(os.path.join(HERE, "..", "paper_v8", "tables_en"))
OUT_ZH = os.path.abspath(os.path.join(HERE, "..", "paper_v8", "tables_zh"))
OUT_SUPP = os.path.abspath(os.path.join(HERE, "..", "paper_v8", "supplementary"))
for d in (OUT_EN, OUT_ZH, OUT_SUPP):
    os.makedirs(d, exist_ok=True)

GROUPS = ["A", "F", "B1", "B2", "C1", "C2", "R1", "E_bal", "E_plain"]
GROUP_TEX = {"E_bal": "E$_{\\text{bal}}$", "E_plain": "E$_{\\text{plain}}$"}
PAIRS = [("F", "A"), ("B2", "A"), ("B1", "F"), ("B1", "A"), ("C1", "F"), ("C1", "B1"), ("C1", "R1"),
         ("C1", "E_plain"), ("C1", "E_bal"), ("C2", "E_bal"), ("C2", "B2"), ("E_plain", "E_bal"),
         ("B1", "B2")]


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def save(name, text):
    for d in (OUT_EN, OUT_ZH):
        with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)


def gname(g):
    return GROUP_TEX.get(g, g)


def pm(mean, sd, d=4, sd_d=4):
    return f"{mean:.{d}f}$\\pm${sd:.{sd_d}f}"


def pp(x, d=2):
    return f"{x*100:+.{d}f}"


def ci(c, d=2):
    return f"[{c[0]*100:+.{d}f},\\,{c[1]*100:+.{d}f}]"


# --------------------------------------------------------------------------------------
def gen_protocol(lang):
    p = os.path.join(HERE, "data", "prep_report.json")
    rep = json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None
    if not rep:
        return None
    e, t = rep["edge"], rep["ton"]
    ec, tc = e["split"], t["split"]
    te_cls = e["test_class_counts"]; tc_cls = t["test_class_counts"]; tf_cls = t["fit_class_counts"]
    if lang == "en":
        cap = ("Benchmark datasets and canonical leakage-controlled splits (duplicate-controlled and endpoint-grouped). Duplicate rows were removed before splitting; "
               "TON-IoT endpoint groups $(\\text{src\\_ip},\\text{dst\\_ip},\\text{proto},\\text{dst\\_port})$ never straddle splits; "
               "all encoders and the standardiser are fitted on the fit split only.")
        col = ["Dataset", "Raw rows", "Dup.\\ removed", "Rows kept", "Groups", "Fit / Val / Test", "Test class counts"]
        rows = [
            ("Edge-IIoTset \\cite{b2}", f"{e['n_raw']:,}", f"{e['dup_removed']:,}", f"{e['n_total']:,}", "--- (no addresses)",
             f"{ec['fit']:,} / {ec['val']:,} / {ec['test']:,}",
             ", ".join(f"{k.replace('_', '\\_')} {v:,}" for k, v in te_cls.items() if k != "Normal") + f", Normal {te_cls['Normal']:,}"),
            ("TON-IoT \\cite{b3}", f"{t['n_raw']:,}", f"{t['dup_removed']:,}", f"{t['n_total']:,}", f"{t['groups']['n_groups']:,}",
             f"{tc['fit']:,} / {tc['val']:,} / {tc['test']:,}",
             ", ".join(f"{k.replace('_', '\\_')} {v:,}" for k, v in tc_cls.items() if k != "Normal") + f", Normal {tc_cls['Normal']:,}"),
        ]
        note = ("TON-IoT: 61 mixed-label groups contain 50{,}146 rows; the greedy group assignment allocates whole groups to "
                "training ($5{,}017$), validation ($4{,}116$) and test ($4{,}344$) splits, which is why class proportions are not exactly 68/12/20. "
                "Cross-split identical rows after splitting: 0 for both datasets.")
    else:
        cap = ("基准数据集与规范化泄漏受控划分（去重受控、端点分组）。先全局去除重复行；TON-IoT 端点元组 $(\\text{src\\_ip},\\text{dst\\_ip},\\text{proto},\\text{dst\\_port})$ "
               "不跨划分；类别编码与标准化器仅在训练划分上拟合。")
        col = ["数据集", "原始行数", "去重行数", "保留行数", "端点数", "训练/验证/测试", "测试集类别分布"]
        rows = [
            ("Edge-IIoTset \\cite{b2}", f"{e['n_raw']:,}", f"{e['dup_removed']:,}", f"{e['n_total']:,}", "---（无地址字段）",
             f"{ec['fit']:,} / {ec['val']:,} / {ec['test']:,}",
             ", ".join(f"{k.replace('_', '\\_')} {v:,}" for k, v in te_cls.items() if k != "Normal") + f", Normal {te_cls['Normal']:,}"),
            ("TON-IoT \\cite{b3}", f"{t['n_raw']:,}", f"{t['dup_removed']:,}", f"{t['n_total']:,}", f"{t['groups']['n_groups']:,}",
             f"{tc['fit']:,} / {tc['val']:,} / {tc['test']:,}",
             ", ".join(f"{k.replace('_', '\\_')} {v:,}" for k, v in tc_cls.items() if k != "Normal") + f", Normal {tc_cls['Normal']:,}"),
        ]
        note = ("TON-IoT：61 个混合标签端点组包含 50{,}146 行；按多数类贪心分配整组到训练（$5{,}017$）、验证（$4{,}116$）与测试（$4{,}344$）集，"
                "因此类别比例并非严格 68/12/20。划分后跨集合完全相同行数为 0。")
    out = []
    out.append("\\begin{table*}[!t]")
    out.append(f"\\caption{{{cap}}}")
    out.append("\\label{tab:protocol}")
    out.append("\\centering\\scriptsize")
    out.append("\\setlength{\\tabcolsep}{3pt}")
    out.append("\\begin{tabular}{@{}llrrrlp{0.32\\textwidth}@{}}")
    out.append("\\toprule")
    out.append(" & ".join(col) + " \\\\")
    out.append("\\midrule")
    for r in rows:
        out.append(" & ".join(r) + " \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    out.append(f"\\\\[2pt]\\parbox{{0.96\\textwidth}}{{\\scriptsize {note}}}")
    out.append("\\end{table*}")
    return "\n".join(out) + "\n"


def gen_study1(lang, summary):
    P = summary["public"]
    srcs = [("edge", "edge"), ("ton", "ton"), ("ton_rs", "ton_rs")]
    if any(s[0] not in P for s in srcs):
        return None
    if lang == "en":
        cap = ("Study~I: controlled configurations on the canonical splits (mean$\\pm$SD over five seeds; Macro-F1 and accuracy). "
               "Edge: row-level de-duplicated stratified split. TON (group): de-duplicated endpoint-group split. "
               "TON (row): same de-duplicated rows with a row-level stratified split (sensitivity).")
        head = ["ID", "Edge-IIoTset F1 (Acc)", "TON-IoT group F1 (Acc)", "TON-IoT row F1 (Acc)"]
    else:
        cap = ("研究 I：规范划分下各受控配置（5 个种子的均值$\\pm$标准差；Macro-F1 与准确率）。"
               "Edge：去除重复行后的分层划分。TON（分组）：去重后按端点元组分组划分。TON（随机）：同一去重数据按行分层划分（敏感性分析）。")
        head = ["编号", "Edge F1 (Acc)", "TON 分组 F1 (Acc)", "TON 随机 F1 (Acc)"]
    out = ["\\begin{table}[!t]", f"\\caption{{{cap}}}", "\\label{tab:study1}", "\\centering\\scriptsize",
           "\\setlength{\\tabcolsep}{2.5pt}", "\\begin{tabular}{@{}llll@{}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for g in GROUPS:
        cells = [gname(g)]
        for k, _ in srcs:
            r = P[k]["groups"][g]
            cells.append(f"{pm(r['f1_mean'], r['f1_sd'])} ({r['acc_mean']:.4f})")
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out) + "\n"


def gen_paired(lang, summary):
    P = summary["public"]
    srcs = ["edge", "ton", "ton_rs"]
    if any(k not in P for k in srcs):
        return None
    if lang == "en":
        cap = ("Paired seed differences in Macro-F1 (percentage points, mean and 95\\% $t$ interval over five seeds) for "
               "pre-specified contrasts. NI verdict: lower bound of the paired interval above $-1$ pp (margin $\\delta=1$ pp).")
        head = ["Contrast", "Edge $\\Delta$ [95\\% CI]", "TON group $\\Delta$ [95\\% CI]", "TON row $\\Delta$ [95\\% CI]", "NI@1pp"]
    else:
        cap = ("预设对比的 Macro-F1 配对种子差值（百分点，5 个种子均值及 95\\% $t$ 区间）。"
               "非劣界判定（NI@1pp）：配对区间下界高于 $-1$ 个百分点（界值 $\\delta=1$）。")
        head = ["对比", "Edge $\\Delta$ [95\\% 区间]", "TON 分组 $\\Delta$ [95\\% 区间]", "TON 随机 $\\Delta$ [95\\% 区间]", "NI@1pp"]
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:paired}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}llllc@{}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for g1, g2 in PAIRS:
        key = f"{g1}-{g2}"
        if any(key not in P[k]["paired"] for k in srcs):
            continue
        cells = [f"{gname(g1)}$-${gname(g2)}"]
        verdict = []
        for k in srcs:
            v = P[k]["paired"][key]
            cells.append(f"${pp(v['mean'])}~{ci(v['ci95'])}$")
            verdict.append("yes" if v["ci95"][0] > -0.01 else "no")
        ni = "/".join(verdict) if "C1-E_plain" in key or "C2-E_bal" in key else "---"
        cells.append(ni)
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\\\[2pt]\\parbox{0.96\\textwidth}{\\scriptsize " +
            ("NI column only for the pruning-vs-scratch contrasts C1$-$E$_{\\text{plain}}$ and C2$-$E$_{\\text{bal}}$; other rows are descriptive. Intervals reflect variation over five training seeds on a fixed split, not generalisation uncertainty across network environments or alternative splits."
             if lang == "en" else "NI 列仅用于剪枝对从头训练的同容量对比（C1$-$E$_{\\text{plain}}$、C2$-$E$_{\\text{bal}}$）；其余为描述性对比。区间反映固定划分上 5 个训练种子的变化，而非不同网络环境或不同划分下的泛化不确定性。") +
            "}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def gen_baselines(lang, summary):
    P = summary["public"]
    srcs = ["edge", "ton", "ton_rs"]
    if any(k not in P for k in srcs):
        return None
    if lang == "en":
        cap = ("Classical baselines on the same canonical splits and features (seed 42; fit time on the workstation). "
               "CNN rows are the seed-42 members of configurations F and C1 from Table~\\ref{tab:study1}.")
        head = ["Model", "Edge F1 / Acc", "TON group F1 / Acc", "TON row F1 / Acc", "Fit time Edge / TON (s)"]
    else:
        cap = ("相同规范划分与特征上的经典基线（种子 42；训练时间为工作站耗时）。CNN 行为表~\\ref{tab:study1} 中配置 F 与 C1 的种子 42 结果。")
        head = ["模型", "Edge F1 / Acc", "TON 分组 F1 / Acc", "TON 随机 F1 / Acc", "训练时间 Edge / TON（秒）"]
    rows = ["LogReg", "RandomForest", "XGBoost", "MLP"]
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:baselines}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}llllr@{}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for m in rows:
        cells = [m]
        for k in srcs:
            b = P[k]["baselines"][m]
            cells.append(f"{b['f1']:.4f} / {b['acc']:.4f}")
        cells.append(f"{P['edge']['baselines'][m]['fit_seconds']:.1f} / {P['ton']['baselines'][m]['fit_seconds']:.1f}")
        out.append(" & ".join(cells) + " \\\\")
    for g in ("F", "C1"):
        cells = [f"CNN ({g})"]
        for k in srcs:
            gg = P[k]["groups"][g]
            s42 = gg["f1"][P[k]["seeds"].index(42)] if 42 in P[k]["seeds"] else gg["f1"][0]
            a42 = gg["acc"][P[k]["seeds"].index(42)] if 42 in P[k]["seeds"] else gg["acc"][0]
            cells.append(f"{s42:.4f} / {a42:.4f}")
        cells.append("---")
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def gen_mcnemar(lang, summary):
    mc = summary.get("mcnemar", {})
    if "edge" not in mc or "ton" not in mc:
        return None
    rows = []
    for pair in ["C1_vs_F", "C1_vs_B1", "C1_vs_A", "C1_vs_R1", "C1_vs_E_plain", "F_vs_A", "C1_vs_XGBoost", "F_vs_XGBoost", "F_vs_RandomForest"]:
        if pair in mc["edge"] and pair in mc["ton"]:
            rows.append(pair)
    if not rows:
        return None
    if lang == "en":
        cap = ("Supplementary Table S7: McNemar tests on identical test rows (seed 42; raw paired correctness): "
               "accuracy difference in percentage points with Wald 95\\% CI computed from the same discordant counts "
               "$b,c$, truncated continuity-corrected $\\chi^2=\\max(0,|b-c|-1)^2/(b+c)$, and $p$. "
               "The Wald interval is descriptive; significance is judged by the truncated corrected test, so a "
               "borderline interval that excludes zero need not give $p<0.05$.")
        head = ["Pair", "Edge $\\Delta$Acc [CI] (pp)", "$\\chi^2$", "$p$", "TON $\\Delta$Acc [CI] (pp)", "$\\chi^2$", "$p$"]
    else:
        cap = ("相同测试行上的 McNemar 检验（种子 42；原始配对正误）：准确率差（百分点）及由不一致计数 $b,c$ 计算的 Wald 95\\% 区间、截断的连续性校正统计量 $\\chi^2=\\max(0,|b-c|-1)^2/(b+c)$ 与 $p$ 值。Wald 区间是描述性的，显著性以截断校正检验判定。")
        head = ["对比", "Edge $\\Delta$Acc [区间]（pp）", "$\\chi^2$", "$p$", "TON $\\Delta$Acc [区间]（pp）", "$\\chi^2$", "$p$"]
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:supp_s7}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}llrrlrr@{}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for pair in rows:
        a, b = pair.split("_vs_")
        cells = [f"{gname(a)} vs\\ {gname(b)}"]
        for k in ("edge", "ton"):
            r = mc[k][pair]
            cells.append(f"${pp(r['delta_acc'], 3)}~{ci(r['ci95'], 3)}$")
            cells.append(f"{r['chi2_cc']:.1f}")
            cells.append(f"{r['p_chi2']:.1e}" if r["p_chi2"] < 1e-3 else f"{r['p_chi2']:.3f}")
        out.append(" & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    ee = mc["edge"][rows[0]]; tt = mc["ton"][rows[0]]
    note = (f"Example raw counts ({rows[0].replace('_vs_', ' vs ')}): Edge $n={ee['n']:,}$, $b={ee['b']:,}$, $c={ee['c']:,}$; TON $n={tt['n']:,}$, $b={tt['b']:,}$, $c={tt['c']:,}$."
            if lang == "en" else
            f"示例原始计数（{rows[0].replace('_vs_', ' 对 ')}）：Edge $n={ee['n']:,}$，$b={ee['b']:,}$，$c={ee['c']:,}$；TON $n={tt['n']:,}$，$b={tt['b']:,}$，$c={tt['c']:,}$。")
    out += [f"\\\\[2pt]\\parbox{{0.96\\textwidth}}{{\\scriptsize {note}}}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def gen_order(lang, summary):
    P = summary["public"]
    if "edge" not in P or "ton" not in P or not P["edge"]["order"]:
        return None
    keys = ["semantic", "reversed", "random_1", "random_2", "random_3"]
    if any(k not in P["edge"]["order"] for k in keys):
        return None
    if lang == "en":
        cap = ("Supplementary Table S10: feature-order control (configuration A recipe, seed 42, 60 epochs, "
               "an independent training batch): Macro-F1 / accuracy under the semantic column order, the reversed "
               "order and three random permutations of the 46 (Edge) / 40 (TON) columns.")
        head = ["Feature order", "Edge F1 / Acc", "TON group F1 / Acc"]
    else:
        cap = ("特征顺序对照（配置 A 配方，种子 42，60 轮）：按语义列序、逆序及 3 种随机列置换时的 Macro-F1 / 准确率。")
        head = ["特征顺序", "Edge F1 / Acc", "TON 分组 F1 / Acc"]
    out = ["\\begin{table}[!t]", f"\\caption{{{cap}}}", "\\label{tab:supp_s10}", "\\centering\\footnotesize",
           "\\begin{tabular}{@{}lll@{}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    for k in keys:
        a = P["edge"]["order"][k]; b = P["ton"]["order"].get(k)
        out.append(f"{k.replace('_', '\\_')} & {a['f1']:.4f} / {a['acc']:.4f} & " + (f"{b['f1']:.4f} / {b['acc']:.4f}" if b else "---") + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------
def gen_pi(lang, summary):
    pi = summary.get("pi", {}).get("models")
    if not pi:
        return None
    bench = load("pi_bench.json") or {}
    frozen = load("pi_frozen_bench.json") or {}
    order = [("LogReg", "LogReg"), ("RandomForest", "RandomForest"), ("XGBoost", "XGBoost"), ("MLP", "MLP"),
             ("CNN_full", "CNN full"), ("CNN_full_FT", "CNN full + FT"), ("CNN_small_scratch", "CNN small (scratch)"),
             ("CNN_pruned_r30", "CNN pruned $r{=}0.3$"), ("CNN_pruned_r50", "CNN pruned $r{=}0.5$"),
             ("CNN_pruned_r70", "CNN pruned $r{=}0.7$")]
    if lang == "en":
        cap = ("Study~II device-side model comparison. Rows 1--10 are cross-validation (CV) models retrained under one "
               "five-fold session-grouped protocol (pooled Macro-F1 over 11{,}443 windows); the last row is the frozen "
               "deployment artefact used by every online trace and does not enter the CV summary. Cost is measured on the "
               "Raspberry Pi~5 on the 2{,}288 fold-0 test windows, one model per process. Latency includes scaling and "
               "forward pass; RSS is peak resident memory; size is the serialised model file.")
        head = ["Model", "Pooled F1", "Pooled Acc", "Fold-0 F1", "Fold-0 Acc", "P50 (ms)", "P95 (ms)", "P99 (ms)", "RSS (MB)", "Size (KB)", "CPU (s)"]
        frow = "Frozen deployment (online, not in CV)"
        note = ("CV models and the frozen artefact are different weight files. The frozen row reports the median of three "
                "repeated device benchmarks of the same weights used in Section~V-E, the online traces and the "
                "post-alert explanation; its fold-0 scores are therefore not the CV $r{=}0.5$ scores. "
                "Fold-0 accuracy is reported for every model so the two identities can be checked directly.")
    else:
        cap = ("研究 II 设备端模型对比。前 10 行为在同一 5 折会话分组协议下重新训练的交叉验证（CV）模型"
               "（11{,}443 个窗口的合并 Macro-F1）；最后一行为全部在线轨迹使用的冻结部署产物，不参与 CV 汇总。"
               "开销在树莓派 5 上对第 0 折 2{,}288 个测试窗口测量，每模型独立进程。延迟含标准化与前向；RSS 为峰值常驻内存；大小为序列化模型文件。")
        head = ["模型", "合并 F1", "合并 Acc", "第 0 折 F1", "第 0 折 Acc", "P50（ms）", "P95（ms）", "P99（ms）", "RSS（MB）", "大小（KB）", "CPU（s）"]
        frow = "冻结部署模型（在线，不属 CV）"
        note = ("CV 模型与冻结产物是不同的权重文件。冻结行给出同一份在线权重三次重复设备基准的中位数；"
                "该权重用于第 V-E 节、在线轨迹与告警后解释，故其第 0 折分数不等于 CV 的 $r{=}0.5$ 分数。"
                "列出所有模型的第 0 折准确率以便直接核对两种身份。")
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:pi}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{2.6pt}", "\\begin{tabular}{@{}lrrrrrrrrrr@{}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    keymap = {"LogReg": "logreg", "RandomForest": "rf", "XGBoost": "xgb", "MLP": "mlp", "CNN_full": "cnn_full",
              "CNN_full_FT": "cnn_full_ft", "CNN_small_scratch": "cnn_small", "CNN_pruned_r30": "cnn_pruned_r30",
              "CNN_pruned_r50": "cnn_pruned_r50", "CNN_pruned_r70": "cnn_pruned_r70"}
    def f(x, d=4):
        return "---" if x is None else f"{x:.{d}f}"
    for key, label in order:
        v = pi.get(key)
        if not v:
            continue
        b = bench.get(keymap.get(key, ""), {})
        out.append(" & ".join([label, f(v["pooled_f1"]), f(v["pooled_acc"]), f(v["dev_f1"]), f(b.get("accuracy")),
                               f(v["p50_ms"], 3), f(v["p95_ms"], 3), f(v["p99_ms"], 3),
                               f((v["rss_kb"] or 0) / 1024, 1), f((v["size_bytes"] or 0) / 1024, 0), f(v["cpu_s"], 2)]) + " \\\\")
    runs = frozen.get("cnn_deployed", [])
    if runs:
        med = lambda k: float(np.median([r[k] for r in runs]))
        lat = lambda q: float(np.median([r["latency_ms"][q] for r in runs]))
        out.append("\\midrule")
        out.append(" & ".join([frow, "---", "---", f(med("macro_f1")), f(med("accuracy")),
                               f(lat("p50"), 3), f(lat("p95"), 3), f(lat("p99"), 3),
                               f(med("peak_rss_kb") / 1024, 1), f(med("model_size_bytes") / 1024, 0),
                               f(med("cpu_process_s"), 2)]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            f"\\\\[2pt]\\parbox{{0.96\\textwidth}}{{\\scriptsize {note}}}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def gen_online(lang):
    """Main-text summary table: complete metrics for the primary 8-trace cohort."""
    o = load("online_summary.json")
    c8 = load("online_cohort8.json")
    if not o or not c8:
        return None
    pl, nm = o["pooled"], o["normal"]
    fah_n = (nm.get("false_alarms") or 0) / (nm["normal_windows"] / 3600.0)
    if lang == "en":
        cap = ("Prospective online evaluation on the Raspberry Pi~5 (frozen pruned CNN, event-grounded labels). "
               "The primary cohort is the eight prospective traces of this protocol; the ten-trace row is a combined "
               "analysis that also includes two earlier traces recorded with the same frozen weights and harness. "
               "Accuracy brackets are Wilson 95\\% intervals; FA/h is false-alarm windows per hour of Normal windows.")
        head = ["Cohort", "Windows", "Accuracy [95\\% CI]", "Macro-F1", "Attack recall", "Normal FPR", "FA/h"]
        rows = ["Primary prospective (8)", "All traces (10)", "Normal-only (30 min)"]
    else:
        cap = ("树莓派 5 上的前瞻性在线评估（冻结剪枝 CNN，事件对齐标签）。主队列为本协议的 8 条前瞻轨迹；10 条行为"
               "含同一冻结权重与采集链下两条更早轨迹的合并分析。准确率括号内为 Wilson 95\\% 区间；FA/h 为每小时正常窗口误报数。")
        head = ["队列", "窗口数", "准确率 [95\\% 区间]", "Macro-F1", "攻击召回", "正常 FPR", "FA/h"]
        rows = ["前瞻主队列（8 条）", "全部轨迹（10 条）", "纯正常（30 分钟）"]
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:online}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
           " & ".join(head) + " \\\\", "\\midrule"]
    for name, d in zip(rows, [c8, pl, nm]):
        acc = d["accuracy"]
        lo, hi = d["acc_wilson95"]
        mf = f"{d['macro_f1']:.4f}" if d.get("macro_f1") is not None else "---"
        rec = f"{d['attack_recall']*100:.2f}\\%" if d.get("attack_recall") else "---"
        fpr = d.get("normal_fpr", 0.0)
        fah = (fah_n if d is nm else
               (d["fa_per_hour"] if d.get("fa_per_hour") is not None else fpr * 3600))
        out.append(" & ".join([name, f"{d['labeled']:,}",
                               f"{acc*100:.2f}\\% [{lo*100:.2f}--{hi*100:.2f}]", mf, rec,
                               f"{fpr*100:.2f}\\%", f"{fah:.1f}"]) + " \\\\")
    note = (f"Macro-F1 of the primary cohort is pooled over its $2{{,}}119$ labelled windows "
            f"({c8['macro_f1']:.5f}); the mean of the eight per-trace macro-F1 values is "
            f"{c8['per_trace_macro_f1_mean']:.5f}$\\pm${c8['per_trace_macro_f1_sd']:.4f} and is a different statistic. "
            f"The primary cohort covers {c8['attack_detected']}/{c8['attack_windows']} attack windows and "
            f"{c8['normal_windows']-c8['normal_correct']}/{c8['normal_windows']} Normal false alarms. "
            f"Per-trace latency, RSS and further detail are in Supplementary Table S8. "
            f"Attack recall is computed after collapsing all attack categories into a single positive class, "
            f"whereas accuracy and macro-F1 are computed over the five original classes. FA/h uses the number of "
            f"scored Normal windows as its time base (one 1~s window per second)."
            if lang == "en" else
            f"主队列 Macro-F1 为 $2{{,}}119$ 个有标签窗口的合并值（{c8['macro_f1']:.5f}），"
            f"8 条逐轨迹 Macro-F1 的均值为 {c8['per_trace_macro_f1_mean']:.5f}$\\pm${c8['per_trace_macro_f1_sd']:.4f}，二者为不同统计量。"
            f"主队列覆盖 {c8['attack_detected']}/{c8['attack_windows']} 个攻击窗口与 "
            f"{c8['normal_windows']-c8['normal_correct']}/{c8['normal_windows']} 个正常误报窗口。逐轨迹延迟、RSS 与明细见补充材料表 S8。"
            f"攻击召回把全部攻击类别合并为单一正类计算，准确率与 Macro-F1 则在原始五类上计算；"
            f"FA/h 以计分的正常窗口数为时间基准（每个 1~s 窗口计 1 秒）。")
    out += ["\\bottomrule", "\\end{tabular}",
            f"\\\\[2pt]\\parbox{{0.96\\textwidth}}{{\\scriptsize {note}}}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def gen_online_detail():
    """Supplementary Table S8: per-trace detail moved out of the main text."""
    o = load("online_summary.json")
    if not o:
        return None
    tr, pl, nm = o["traces"], o["pooled"], o["normal"]
    cap = ("Supplementary Table S8: per-trace prospective online results on the Raspberry Pi~5. "
           "The first two traces predate the written protocol but use the same frozen weights and harness; "
           "FA/h = false-alarm windows per hour of Normal windows; latency in ms; RSS in MB.")
    head = ["Trace", "Labelled", "Correct", "Acc", "Macro-F1", "Atk rec.", "Norm.\\ FPR", "FA/h", "P50", "P95", "RSS (MB)"]
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:supp_s8}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}lrrrrrrrrrr@{}}", "\\toprule",
           " & ".join(head) + " \\\\", "\\midrule"]
    for t in tr:
        mf = f"{t['macro_f1']:.4f}" if t.get("macro_f1") is not None else "---"
        out.append(" & ".join([t["tag"].replace("_", "\\_"), f"{t['labeled']}", f"{t['correct']}",
                               f"{t['accuracy']:.4f}", mf, f"{t['attack_recall']:.4f}", f"{t['normal_fpr']:.4f}",
                               f"{t['fa_per_hour']:.1f}", f"{t['p50_ms']:.2f}", f"{t['p95_ms']:.2f}",
                               f"{t['rss_peak_kb']/1024:.1f}"]) + " \\\\")
    out.append("\\midrule")
    out.append(" & ".join(["Pooled (10)", f"{pl['labeled']}", f"{pl['correct']}", f"{pl['accuracy']:.4f}",
                           f"{pl['macro_f1']:.4f}", f"{pl['attack_recall']:.4f}", f"{pl['normal_fpr']:.4f}",
                           f"{pl['fa_per_hour']:.1f}", "---", "---", "---"]) + " \\\\")
    out.append(" & ".join(["Normal-only (30 min)", f"{nm['labeled']}", f"{nm['correct']}", f"{nm['accuracy']:.4f}",
                           "---", "---", f"{nm['normal_fpr']:.4f}",
                           f"{(nm.get('false_alarms') or 0)/(nm['normal_windows']/3600.0):.1f}",
                           f"{nm['p50_ms']:.2f}", f"{nm['p95_ms']:.2f}", f"{nm['rss_peak_kb']/1024:.1f}"]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def gen_pi_mcnemar():
    """Supplementary Table S9: device-side paired McNemar tests (recomputed)."""
    d = load("pi_mcnemar_device.json")
    if not d:
        return None
    cap = ("Supplementary Table S9: McNemar tests on the 2{,}288 fold-0 device windows, computed from the "
           "same exported device-side predictions that produced the device-side model comparison table in the main paper. "
           "$\\Delta$Acc is in percentage points; the Wald 95\\% interval is descriptive, while significance is "
           "judged by the truncated continuity-corrected $\\chi^2=\\max(0,|b-c|-1)^2/(b+c)$ test (exact binomial "
           "$p$ shown as a check); truncation makes $\\chi^2=0$ for $b=c$, consistent with the exact test. "
           "In a borderline case the Wald interval and the corrected test can disagree, e.g. CNN full: "
           "CI $[+0.01,+1.13]$ but $p=0.067$.")
    head = ["Pair (CNN pruned $r{=}0.5$ vs)", "$\\Delta$Acc [CI] (pp)", "$b$", "$c$", "$\\chi^2_{cc}$", "$p_{cc}$", "$p_{exact}$"]
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:supp_s9}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
           " & ".join(head) + " \\\\", "\\midrule"]
    label = {"LogReg": "LogReg", "RandomForest": "RandomForest", "XGBoost": "XGBoost", "MLP": "MLP",
             "CNN_full": "CNN full", "CNN_full_FT": "CNN full + FT", "CNN_small_scratch": "CNN small (scratch)",
             "CNN_pruned_r30": "CNN pruned $r{=}0.3$", "CNN_pruned_r70": "CNN pruned $r{=}0.7$"}
    for key, v in d.items():
        other = key.split("_vs_", 1)[1]
        pv = f"{v['p_chi2']:.1e}" if v["p_chi2"] < 1e-3 else f"{v['p_chi2']:.3f}"
        pe = f"{v['p_exact']:.1e}" if v["p_exact"] < 1e-3 else f"{v['p_exact']:.3f}"
        out.append(" & ".join([label.get(other, other), f"${pp(v['delta_acc'])}~{ci(v['ci95'])}$",
                               f"{v['b']}", f"{v['c']}", f"{v['chi2_cc']:.2f}", pv, pe]) + " \\\\")
    note = ("All pairs use the exported device-side predictions under \\texttt{results/pi\\_preds/}, the same copies that "
            "produced the device-side model comparison table; training-side CV predictions are not used. "
            "For $b=c$ the truncated continuity correction gives $\\chi^2=0$, matching the two-sided exact test.")
    out += ["\\bottomrule", "\\end{tabular}",
            f"\\\\[2pt]\\parbox{{0.96\\textwidth}}{{\\scriptsize {note}}}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def gen_shap(lang):
    s = load("shap_consistency.json")
    if not s:
        return None
    if lang == "en":
        cap = ("Study~I attribution audit (Expected Gradients / GradientSHAP via shap.GradientExplainer, "
               "572 test windows, two background draws). Global Spearman, top-5/top-10 overlap, per-class "
               "Spearman (mean / min over true classes), sample-level cosine, sign agreement, prediction "
               "agreement; BG: stability of the same model across the two background draws. "
               "B1 vs C1 and B2 vs C2 are strictly matched pruning contrasts (same parent, fine-tuning "
               "recipe and learning rate); F vs C1 also changes the training history.")
        head = ["Model / pair", "Global $\\rho$", "Top-5", "Top-10", "Class $\\rho$ mean (min)", "Cosine", "Sign", "Pred.\\ agr."]
    else:
        cap = ("研究 I 归因审计（Expected Gradients / GradientSHAP，shap.GradientExplainer；572 个测试窗口，两组背景抽样）。"
               "全局 Spearman、Top-5/Top-10 重合、逐类 Spearman（均值/最小）、样本级余弦、符号一致率、预测一致率；"
               "BG：同一模型在两组背景下的稳定性。B1 对 C1、B2 对 C2 为严格匹配的剪枝对照（父模型、微调方案与学习率相同）；"
               "F 对 C1 还改变了训练历史。")
        head = ["模型/对比", "$\\rho$", "Top-5", "Top-10", "类内 $\\rho$ 均值（最小）", "余弦", "符号", "预测一致"]
    out = ["\\begin{table*}[!t]", f"\\caption{{{cap}}}", "\\label{tab:shap}", "\\centering\\footnotesize",
           "\\setlength{\\tabcolsep}{4pt}", "\\begin{tabular}{@{}lcrrrrrr@{}}", "\\toprule", " & ".join(head) + " \\\\", "\\midrule"]
    models = s["models"]
    st = [m["stability_across_backgrounds"] for m in models.values()]
    lo_r, hi_r = min(x["global_spearman"] for x in st), max(x["global_spearman"] for x in st)
    lo_c, hi_c = min(x["sample_cosine_mean"] for x in st), max(x["sample_cosine_mean"] for x in st)
    bg_label = "BG (8 models, range)" if lang == "en" else "BG（8 模型，范围）"
    out.append(f"{bg_label} & {lo_r:.3f}--{hi_r:.3f} & 5/5 & --- & --- & {lo_c:.3f}--{hi_c:.3f} & --- & --- \\\\")
    out.append("\\midrule")
    desc = {"F_vs_C1": "F vs C1", "A_vs_C1": "A vs C1", "A_vs_F": "A vs F",
            "B1_vs_C1": "B1 vs C1 (matched)", "B2_vs_C2": "B2 vs C2 (matched)",
            "C1_vs_R1": "C1 vs R1", "C1_vs_E_plain": "C1 vs E$_{\\text{plain}}$"}
    for pk in ["B1_vs_C1", "B2_vs_C2", "F_vs_C1", "A_vs_C1", "A_vs_F", "C1_vs_R1", "C1_vs_E_plain"]:
        if pk not in s.get("pairs", {}):
            continue
        pm_ = s["pairs"][pk]["same_background"]
        cr = [v["spearman"] for v in pm_["true_class_groups"].values()]
        out.append(" & ".join([desc[pk], f"{pm_['global_spearman']:.3f}", f"{pm_['global_top5_overlap']}/5", f"{pm_['global_top10_overlap']}/10",
                              f"{np.mean(cr):.3f} ({np.min(cr):.3f})", f"{pm_['sample_cosine_mean']:.3f}", f"{pm_['sample_sign_agreement']:.3f}",
                              f"{pm_['prediction_agreement']:.3f}"]) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    s = load("summary.json") or {"public": {}, "pi": {}, "mcnemar": {}}
    made = []
    for lang, outdir in (("en", OUT_EN), ("zh", OUT_ZH)):
        for name, fn in [("tab_protocol.tex", lambda l: gen_protocol(l)), ("tab_study1.tex", lambda l: gen_study1(l, s) if s.get("public") else None),
                         ("tab_paired.tex", lambda l: gen_paired(l, s) if s.get("public") else None),
                         ("tab_baselines.tex", lambda l: gen_baselines(l, s) if s.get("public") else None),
                         ("tab_pi.tex", lambda l: gen_pi(l, s) if s.get("pi") else None),
                         ("tab_online.tex", lambda l: gen_online(l)), ("tab_shap.tex", lambda l: gen_shap(l))]:
            txt = fn(lang)
            if txt:
                with open(os.path.join(outdir, name), "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(txt)
                made.append(name)
    # Tables moved to the supplement (English captions; shared by the Chinese supplement)
    for name, txt in [("tab_s7.tex", gen_mcnemar("en", s) if s.get("public") else None),
                      ("tab_s8.tex", gen_online_detail()),
                      ("tab_s9.tex", gen_pi_mcnemar()),
                      ("tab_s10.tex", gen_order("en", s) if s.get("public") else None)]:
        if txt:
            with open(os.path.join(OUT_SUPP, name), "w", encoding="utf-8", newline="\n") as fh:
                fh.write(txt)
            made.append(name)
    print("generated:", made, "count", len(made))
