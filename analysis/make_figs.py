#!/usr/bin/env python3
"""Generate v8 paper figures into paper_v8/figs (and copy to paper_v8/zh/figs)."""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.abspath(os.path.join(HERE, "..", "paper_v8", "figs"))
FIGZH = os.path.abspath(os.path.join(HERE, "..", "paper_v8", "zh", "figs"))
os.makedirs(FIG, exist_ok=True)
os.makedirs(FIGZH, exist_ok=True)

plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans", "axes.titlesize": 9, "legend.fontsize": 7.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8})
C_FULL, C_PRUNE, C_RAND, C_SCR, C_OTHER = "#4C72B0", "#DD8452", "#8C8C8C", "#55A868", "#8172B3"
GROUPS = ["A", "F", "B1", "B2", "C1", "C2", "R1", "E_bal", "E_plain"]
GLAB = {"A": "A full bal", "F": "F full plain", "B1": "B1 full+FT plain", "B2": "B2 full+FT bal",
        "C1": "C1 L1+FT plain", "C2": "C2 L1+FT bal", "R1": "R1 rand+FT plain",
        "E_bal": "E_bal scratch bal", "E_plain": "E_plain scratch plain"}


def load(n):
    p = os.path.join(RES, n)
    return json.load(open(p, encoding="utf-8")) if os.path.isfile(p) else None


def savefig(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIGZH, name), dpi=300, bbox_inches="tight")
    plt.close(fig)


def gcolor(g):
    if g in ("A", "F", "B1", "B2"):
        return C_FULL
    if g in ("C1", "C2"):
        return C_PRUNE
    if g == "R1":
        return C_RAND
    return C_SCR


# ---------------------------------------------------------------- fig1 framework
def box(ax, x, y, w, h, text, fc="#EAF0F8", ec="#4C72B0", fs=6.0, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.01",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, color="#444444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=8, lw=0.9,
                                 color=color, shrinkA=0, shrinkB=0))


def fig_framework():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    # Leave a small margin so the leftmost rounded box (pad extends past x=0) is not clipped.
    ax.set_xlim(-0.015, 1.005)
    ax.set_ylim(0, 1)
    ax.axis("off")
    w, gap = 0.178, 0.021
    xs = [0.003 + i * (w + gap) for i in range(5)]
    h = 0.27
    # ---- Study I row
    ax.text(0.003, 0.945, "(a) Study I: controlled evaluation on public benchmarks",
            fontsize=8.2, fontweight="bold", va="center")
    ya = 0.625
    ta = ["Edge-IIoTset / TON-IoT\nflow features\n1.91M / 211k rows",
          "Canonical split\nrow de-dup; endpoint\ngroups (TON); fit-only",
          "9 configs x 5 seeds\nfull / L1-pruned /\nrandom / scratch;\nplain vs bal. CE",
          "Paired statistics\n95% t-CI, NI margin,\nMcNemar; order control",
          "Attribution audit\nExpected Gradients /\nGradientSHAP,\n2 BG draws"]
    for x, t in zip(xs, ta):
        box(ax, x, ya, w, h, t)
    for x in xs[:-1]:
        arrow(ax, x + w, ya + h / 2, x + w + gap, ya + h / 2)
    ax.text(0.5, ya - 0.045,
            "same canonical splits: LogReg, RandomForest, XGBoost and MLP baselines; feature-order control",
            ha="center", fontsize=6.4, style="italic")
    # ---- Study II row
    ax.text(0.003, 0.475,
            "(b) Study II: hardware-validated edge deployment (Raspberry Pi 5, 1 GB, isolated testbed)",
            fontsize=8.2, fontweight="bold", va="center")
    yb = 0.155
    tb = ["32-feature 1 s\nwindows; 11,443\nwindows; 5 session\nfolds",
          "10 models on device\nlatency, RSS, size,\nCPU; 5-fold +\nnormal-only run",
          "Frozen pruned CNN\nraw-logit rule,\nweights frozen",
          "Online chain\ntcpdump -> features\n-> NumPy -> alert",
          "Post-alert\nexplanation\nKernelSHAP, 6.45 s,\n51 MB (optional)"]
    for x, t in zip(xs, tb):
        box(ax, x, yb, w, h, t, fc="#FDF3E7", ec="#C47E3A")
    for x in xs[:-1]:
        arrow(ax, x + w, yb + h / 2, x + w + gap, yb + h / 2)
    ax.text(0.5, yb - 0.06,
            "Scope: self-built isolated prototype; testbed numbers are not pooled with public-benchmark numbers.",
            ha="center", fontsize=6.4, style="italic")
    savefig(fig, "fig1_framework.png")


# ------------------------------------------------ fig2 pruned architecture (detail)
def fig_pruned_arch():
    """Channel-pruned LightCNN1D (C1) full architecture, revised per review advice.
    Content follows code/model.py: Conv1D k=3/s=1/pad=1, MaxPool1d(2),
    channels (16,32,64), flatten 320, FC 320->128 (ReLU+Dropout 0.3) ->6 logits.
    """
    fig, ax = plt.subplots(figsize=(15.5, 6.8))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    BLUE, BLUE_PALE, GREY_P = "#5B8FD9", "#A8C6EA", "#C8D2DE"
    ORANGE, YELLOW, DARK = "#E8A87C", "#F2D680", "#2F3E50"

    def arr(x1, y1, x2, y2, rad=0.0, lw=1.6, ms=13, head=True):
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>" if head else "-",
            mutation_scale=ms, linewidth=lw, color=DARK,
            connectionstyle=f"arc3,rad={rad}", zorder=5))

    def fmap(cx, y_top, n_rows, n_cols, r=0.075, dy=0.155):
        kept = n_rows // 2
        for i in range(n_rows):
            color = BLUE if i < kept else GREY_P
            for j in range(n_cols):
                x = cx + (j - (n_cols - 1) / 2) * 0.29
                y = y_top - i * dy
                ax.add_patch(Circle((x, y), r, facecolor=color,
                                    edgecolor="white", lw=0.7, zorder=4))

    def ncol(cx, n, y0, dy, r, color):
        ys = [y0 + dy * i for i in range(n)]
        for y in ys:
            ax.add_patch(Circle((cx, y), r, facecolor=color,
                                edgecolor="white", lw=0.7, zorder=4))
        return ys

    # input: tabular feature vector (not a waveform)
    rng = np.random.default_rng(2)
    x0, step = 0.45, 0.0335
    for k in range(46):
        h = 0.20 + 0.62 * rng.random()
        ax.add_patch(FancyBboxPatch(
            (x0 + k * step, 4.72), 0.024, h,
            boxstyle="round,pad=0,rounding_size=0.004",
            facecolor=BLUE_PALE if k % 3 else BLUE,
            edgecolor="none", zorder=3))
    ax.text(1.10, 4.45, "Input feature vector", ha="center", va="center",
            fontsize=8.5, color=DARK, fontweight="bold")
    ax.text(1.10, 4.24, "Edge-IIoTset: F = 46", ha="center", va="center",
            fontsize=8.0, color=DARK)
    arr(2.35, 5.10, 2.82, 5.10)

    # feature extraction container
    ax.add_patch(FancyBboxPatch(
        (2.30, 3.32), 12.50, 3.18,
        boxstyle="round,pad=0.06,rounding_size=0.36",
        facecolor="#EEF4FB", edgecolor="#8FA9C4", lw=1.3, zorder=1))
    ax.text(8.55, 6.26, "Feature extraction", ha="center", va="center",
            fontsize=11.5, color=DARK, fontweight="bold", zorder=6)

    blocks = [
        (4.30, 4, 8, "Conv Block 1", "Conv1D (1→16) · BN · ReLU",
         "MaxPool1D (k=2, s=2)", "Channels: 32 → 16  |  Output: 16 × 23"),
        (7.55, 6, 5, "Conv Block 2", "Conv1D (16→32) · BN · ReLU",
         "MaxPool1D (k=2, s=2)", "Channels: 64 → 32  |  Output: 32 × 11"),
        (10.80, 8, 3, "Conv Block 3", "Conv1D (32→64) · BN · ReLU",
         "MaxPool1D (k=2, s=2)", "Channels: 128 → 64  |  Output: 64 × 5"),
    ]
    for cx, nr, nc, title, op1, op2, dim in blocks:
        ax.add_patch(FancyBboxPatch(
            (cx - 1.48, 3.56), 2.96, 2.58,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor="white", edgecolor="#B9C9DC", lw=0.9, zorder=2))
        ax.text(cx, 5.93, title, ha="center", va="center",
                fontsize=9.5, color=DARK, fontweight="bold", zorder=6)
        fmap(cx, 5.62, nr, nc)
        ax.text(cx, 4.38, op1, ha="center", va="center",
                fontsize=7.6, color=DARK, zorder=6)
        ax.text(cx, 4.20, op2, ha="center", va="center",
                fontsize=7.6, color=DARK, zorder=6)
        ax.text(cx, 3.88, dim, ha="center", va="center",
                fontsize=7.2, color="#45586B", zorder=6)

    arr(5.82, 5.18, 6.02, 5.18, ms=9)
    arr(9.07, 5.18, 9.27, 5.18, ms=9)

    # kept / pruned legend
    ax.add_patch(Circle((2.85, 6.26), 0.075, facecolor=BLUE,
                        edgecolor="white", lw=0.5, zorder=6))
    ax.text(2.98, 6.26, "kept", ha="left", va="center",
            fontsize=7.5, color=DARK, zorder=6)
    ax.add_patch(Circle((3.65, 6.26), 0.075, facecolor=GREY_P,
                        edgecolor="white", lw=0.5, zorder=6))
    ax.text(3.78, 6.26, "pruned", ha="left", va="center",
            fontsize=7.5, color=DARK, zorder=6)

    # flatten -> classification: square right-angle polyline
    arr(12.32, 5.15, 13.30, 5.15, ms=9, head=False)
    arr(13.30, 5.15, 13.30, 1.62, ms=9, head=False)
    arr(13.30, 1.62, 10.72, 1.62, ms=13)
    ax.text(11.55, 3.42, "Flatten: 64 × 5 → 320", ha="center", va="center",
            fontsize=9.0, color=DARK, fontweight="bold", zorder=6)

    # classification
    ax.add_patch(Ellipse((7.60, 1.62), 6.20, 2.60,
                         facecolor="#EEF4FB", edgecolor="#8FA9C4",
                         lw=1.3, zorder=1))
    ax.text(7.60, 3.10, "Classification", ha="center", va="center",
            fontsize=11.5, color=DARK, fontweight="bold", zorder=6)
    y1 = ncol(9.70, 8, 0.78, 0.25, 0.10, ORANGE)
    y2 = ncol(7.60, 6, 0.82, 0.32, 0.10, BLUE)
    y3 = ncol(5.50, 6, 0.82, 0.32, 0.10, YELLOW)
    for xs, ys1, ys2 in [(9.70, y1, y2), (7.60, y2, y3)]:
        xt = 7.60 if xs == 9.70 else 5.50
        for a in ys1:
            for b in ys2:
                ax.plot([xs, xt], [a, b], color="#C8D2DE", lw=0.42,
                        alpha=0.75, zorder=2)
    ax.text(9.70, 0.56, "320", ha="center", va="center",
            fontsize=8.5, color=DARK, fontweight="bold", zorder=6)
    ax.text(7.60, 0.56, "FC1: 128", ha="center", va="center",
            fontsize=8.5, color=DARK, fontweight="bold", zorder=6)
    ax.text(7.60, 0.40, "ReLU + Dropout (0.3)", ha="center", va="center",
            fontsize=7.4, color=DARK, zorder=6)
    ax.text(5.50, 0.56, "FC2: 6", ha="center", va="center",
            fontsize=8.5, color=DARK, fontweight="bold", zorder=6)
    ax.text(5.50, 0.40, "logits", ha="center", va="center",
            fontsize=7.4, color=DARK, zorder=6)

    # output
    arr(4.42, 1.62, 4.05, 1.62)
    ax.add_patch(FancyBboxPatch(
        (1.55, 1.22), 2.48, 0.82,
        boxstyle="round,pad=0.05,rounding_size=0.10",
        facecolor="white", edgecolor=DARK, lw=1.1, zorder=3))
    ax.text(2.79, 1.63, "6-class output\nNormal + 5 attack categories",
            ha="center", va="center", fontsize=9.2, color=DARK, zorder=6)

    savefig(fig, "fig2_pruned_arch.png")


# ---------------------------------------------------------------- fig3 architecture (pruning contrast)
def fig_arch():
    """LightCNN1D architecture: parent A vs 50% L1-pruned C1 (matches Section III-B)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "Input: F-dimensional feature vector (1 channel)",
            ha="center", va="center", fontsize=8.2, fontweight="bold")
    ax.text(0.17, 0.885, "Parent A", ha="center", va="center", fontsize=9,
            fontweight="bold", color="#4C72B0")
    ax.text(0.83, 0.885, "Pruned C1", ha="center", va="center", fontsize=9,
            fontweight="bold", color="#C47E3A")

    wl, xl, xr, h = 0.30, 0.02, 0.68, 0.135
    ys = [0.655, 0.445, 0.235]
    parent = ["Block 1\n32 channels", "Block 2\n64 channels", "Block 3\n128 channels"]
    pruned = ["Block 1\n16 channels", "Block 2\n32 channels", "Block 3\n64 channels"]
    for y, tp, tq in zip(ys, parent, pruned):
        box(ax, xl, y, wl, h, tp, fc="#EAF0F8", ec="#4C72B0", fs=7.0)
        box(ax, xr, y, wl, h, tq, fc="#FDF3E7", ec="#C47E3A", fs=7.0)
    for y1, y2 in zip(ys[:-1], ys[1:]):
        arrow(ax, xl + wl / 2, y1 - 0.008, xl + wl / 2, y2 + h + 0.008)
        arrow(ax, xr + wl / 2, y1 - 0.008, xr + wl / 2, y2 + h + 0.008)
    for y in ys:
        yc = y + h / 2
        arrow(ax, xl + wl + 0.015, yc, xr - 0.015, yc, color="#555555")
        ax.text(0.5, yc + 0.030, r"$\ell_1$ prune 50%", ha="center", va="center",
                fontsize=6.4, color="#555555")

    ax.text(0.5, 0.105,
            "Each block: Conv1D (k=3, same pad) + batch normalisation + ReLU + 2x max-pooling",
            ha="center", va="center", fontsize=6.9)
    ax.text(0.5, 0.055,
            "Flatten -> fully connected (128 units, ReLU, dropout 0.3) -> C logits",
            ha="center", va="center", fontsize=6.9)
    savefig(fig, "fig3_arch.png")


# ---------------------------------------------------------------- fig3 ablation
def fig_ablation():
    """Forest plot of paired contrasts (replaces the absolute-F1 bars that duplicated Table 5)."""
    s = load("summary.json")
    if not s or not s.get("public"):
        return
    P = s["public"]
    keys = [k for k in ("edge", "ton", "ton_rs") if k in P and P[k].get("paired")]
    titles = {"edge": "(a) Edge-IIoTset, row split", "ton": "(b) TON-IoT, endpoint-group split",
              "ton_rs": "(c) TON-IoT, row split (sensitivity)"}
    contrasts = [("F-A", "F$-$A (loss)"), ("B1-B2", "B1$-$B2 (FT loss)"),
                 ("C1-B1", "C1$-$B1 (pruning)"), ("C2-B2", "C2$-$B2 (pruning)"),
                 ("C1-R1", "C1$-$R1 (selection)"), ("C1-E_plain", "C1$-$E$_{\\rm plain}$ (scratch)")]
    all_lo, all_hi = [], []
    for k in keys:
        for key, _ in contrasts:
            v = P[k]["paired"].get(key)
            if v:
                all_lo.append(v["ci95"][0] * 100); all_hi.append(v["ci95"][1] * 100)
    if not all_lo:
        return
    xlo, xhi = min(all_lo) - 0.6, max(all_hi) + 0.6
    fig, axes = plt.subplots(1, len(keys), figsize=(7.2, 2.9), sharey=True)
    if len(keys) == 1:
        axes = [axes]
    for ax, k in zip(axes, keys):
        for i, (key, lab) in enumerate(contrasts):
            v = P[k]["paired"].get(key)
            if not v:
                continue
            y = len(contrasts) - 1 - i
            m, lo, hi = v["mean"] * 100, v["ci95"][0] * 100, v["ci95"][1] * 100
            col = C_PRUNE if key in ("C1-B1", "C2-B2") else C_FULL
            ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.6, color=col,
                        ecolor=col, elinewidth=1.0, capsize=2.2, zorder=3)
        ax.axvline(0, color="#444444", lw=0.9)
        ax.axvline(-1, color="#999999", lw=0.9, ls="--")
        ax.set_title(titles[k], fontsize=8.0)
        ax.set_xlim(xlo, xhi)
        ax.tick_params(axis="x", labelsize=7.0)
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.6)
    axes[0].set_yticks(range(len(contrasts)))
    axes[0].set_yticklabels([lab for _, lab in contrasts[::-1]], fontsize=7.0)
    fig.supxlabel("Paired Macro-F1 difference (pp, 95\\% CI); dashed line: $-1$ pp margin", fontsize=7.4)
    fig.tight_layout(w_pad=0.5)
    fig.subplots_adjust(bottom=0.18)
    savefig(fig, "fig4_ablation.png")


# ---------------------------------------------------------------- fig3 pareto
def fig_pareto():
    s = load("summary.json")
    if not s or not s.get("pi", {}).get("models"):
        return
    pi = s["pi"]["models"]
    # key: (number, legend label, colour, marker, label offset in points)
    fam = {
        "LogReg": (1, "LogReg", C_OTHER, "s", (5, 3)),
        "MLP": (2, "MLP", C_SCR, "^", (5, 2)),
        "XGBoost": (3, "XGBoost", "#8C6D31", "D", (0, 9)),
        "CNN_pruned_r70": (4, "CNN r0.70", C_PRUNE, "o", (-7, -6)),
        "CNN_full": (5, "CNN full", C_FULL, "o", (-9, -2)),
        "CNN_full_FT": (6, "CNN full+FT", C_FULL, "o", (0, 9)),
        "CNN_pruned_r30": (7, "CNN r0.30", C_PRUNE, "o", (6, 4)),
        "CNN_small_scratch": (8, "CNN small (scratch)", C_SCR, "D", (0, -11)),
        "CNN_pruned_r50": (9, "CNN r0.50", C_PRUNE, "o", (1, 10)),
        "RandomForest": (10, "RandomForest", "#5A5A5A", "s", (0, 9)),
    }
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    leg = {}
    for key, (num, lab, col, mk, off) in fam.items():
        v = pi.get(key)
        if not v or v.get("p50_ms") is None:
            continue
        size_kb = (v["size_bytes"] or 0) / 1024.0
        rss_mb = (v["rss_kb"] or 0) / 1024.0
        s_pt = 24.0 + 95.0 * np.sqrt(size_kb / 1024.0)
        ax.scatter(v["p50_ms"], v["pooled_f1"], s=s_pt, color=col, marker=mk, alpha=0.85,
                   edgecolor="black", linewidth=0.5, zorder=3)
        ax.annotate(str(num), xy=(v["p50_ms"], v["pooled_f1"]), xytext=off, textcoords="offset points",
                    ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=5)
        leg[num] = f"{num:>2d}  {lab}   {size_kb:.0f} KB | {rss_mb:.0f} MB"
    ax.set_xscale("log")
    ax.set_xlim(0.012, 45)
    ax.set_ylim(0.905, 0.990)
    ax.set_xlabel("Per-window latency on the Raspberry Pi 5, P50 (ms; log scale; scaling + forward pass)",
                  fontsize=7.3)
    ax.set_ylabel("Pooled Macro-F1 (5-fold, 11,443 windows)", fontsize=7.3)
    ax.tick_params(labelsize=7.0)
    ax.grid(ls=":", lw=0.5, alpha=0.6)
    # two-column legend of numbered labels in the empty lower-right region
    for i, num in enumerate(sorted(leg)):
        col_i = 0 if i < 5 else 1
        row_i = i if i < 5 else i - 5
        ax.text(0.355 + 0.315 * col_i, 0.245 - 0.052 * row_i, leg[num], transform=ax.transAxes,
                fontsize=6.3, ha="left", va="top", family="DejaVu Sans")
    ax.set_title("On-device pooled Macro-F1 vs latency (bubble area grows with serialised model size)", fontsize=8.0)
    fig.tight_layout()
    savefig(fig, "fig7_pareto.png")


# ---------------------------------------------------------------- fig4 SHAP
def fig_shap():
    s = load("shap_consistency.json")
    if not s:
        return
    M = s["models"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    # (a) strictly matched pair B1 vs C1: global top-8 attribution
    ax = axes[0]
    if "B1" in M and "C1" in M:
        b1 = {it["feature"]: it["mean_abs_phi"] for it in M["B1"]["global_top10"]}
        c1 = {it["feature"]: it["mean_abs_phi"] for it in M["C1"]["global_top10"]}
        sel = sorted(set(b1) | set(c1), key=lambda f: -(b1.get(f, 0) + c1.get(f, 0)))[:8]
        names = [f.replace("_", "\\_") for f in sel[::-1]]
        vb = np.array([b1.get(f, 0.0) for f in sel[::-1]])
        vc = np.array([c1.get(f, 0.0) for f in sel[::-1]])
        yy = np.arange(len(names))
        ax.barh(yy + 0.19, vb, height=0.36, color=C_FULL, label="B1 unpruned FT")
        ax.barh(yy - 0.19, vc, height=0.36, color=C_PRUNE, label="C1 pruned + FT")
        ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=6.6)
        ax.set_xlabel("mean $|\\phi|$ (predicted class)")
        ax.set_title("(a) Matched pair: global top-8")
        ax.legend(loc="lower right", frameon=False)
    # (b) matched fidelity comparison B1 vs C1
    ax = axes[1]
    ks = ["1", "2", "5", "10", "15", "20"]
    for g, col, lab in [("B1", C_FULL, "B1 unpruned"), ("C1", C_PRUNE, "C1 pruned")]:
        if g in M and "fidelity" in M[g]:
            y = [M[g]["fidelity"][k]["comprehensiveness"] for k in ks]
            ax.plot(range(len(ks)), y, marker="o", ms=3, color=col, label=f"{lab} (top-k)")
    if "C1" in M and "fidelity" in M["C1"]:
        y = [M["C1"]["fidelity"][k]["random_comprehensiveness"] for k in ks]
        ax.plot(range(len(ks)), y, marker="^", ms=3, ls="--", color="gray", label="random order")
    ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks)
    ax.set_xlabel("k (features replaced by baseline)")
    ax.set_ylabel("comprehensiveness (prob. drop)")
    ax.set_title("(b) Matched fidelity")
    ax.legend(frameon=False)
    ax.grid(ls=":", lw=0.5, alpha=0.6)
    # (c) per-class Spearman: mixed recipe contrast vs strictly matched pruning contrast
    ax = axes[2]
    if "pairs" in s and "F_vs_C1" in s["pairs"]:
        tc = s["pairs"]["F_vs_C1"]["same_background"]["true_class_groups"]
        cl = list(tc.keys())
        vals = [tc[c]["spearman"] for c in cl]
        x = np.arange(len(cl))
        ax.bar(x - 0.19, vals, width=0.36, color=C_FULL, alpha=0.9, label="F vs C1 (mixed)")
        if "B1_vs_C1" in s["pairs"]:
            tm = s["pairs"]["B1_vs_C1"]["same_background"]["true_class_groups"]
            ax.bar(x + 0.19, [tm[c]["spearman"] for c in cl], width=0.36,
                   color=C_PRUNE, alpha=0.9, label="B1 vs C1 (matched)")
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("Information_Gathering", "Info") for c in cl], rotation=25, ha="right", fontsize=7)
        ax.set_ylim(0, 1.20)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_ylabel("Spearman $\\rho$ of class importance")
        ax.set_title("(c) Per-class attribution agreement")
        ax.legend(loc="upper right", frameon=False, fontsize=6.5)
        ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
    fig.tight_layout()
    savefig(fig, "fig5_shap.png")


# ---------------------------------------------------------------- fig5 online
def fig_online():
    o = load("online_summary.json")
    if not o or len(o.get("traces", [])) < 10:
        return
    tr = o["traces"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax = axes[0]
    xs = np.arange(len(tr))
    acc = np.array([t["accuracy"] for t in tr]); lo = np.array([t["acc_wilson95"][0] for t in tr]); hi = np.array([t["acc_wilson95"][1] for t in tr])
    ax.errorbar(xs, acc, yerr=[acc - lo, hi - acc], fmt="o", ms=3.5, color=C_FULL, ecolor=C_FULL, elinewidth=0.9, capsize=2)
    ax.axhline(o["pooled"]["accuracy"], ls="--", lw=0.9, color=C_PRUNE)
    ax.text(len(tr) - 0.4, o["pooled"]["accuracy"] + 0.004, f"pooled {o['pooled']['accuracy']*100:.2f}%", ha="right", fontsize=7, color=C_PRUNE)
    ax.set_xticks(xs); ax.set_xticklabels([t["tag"].split("_")[0] for t in tr], rotation=45, ha="right", fontsize=6.8)
    ax.set_ylabel("Window accuracy (Wilson 95% CI)")
    ax.set_ylim(min(lo) - 0.02, 1.01)
    ax.set_title("(a) Prospective online traces")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
    ax = axes[1]
    fah = [t["fa_per_hour"] for t in tr]
    ax.bar(xs, fah, color=C_RAND, alpha=0.8)
    nm = o.get("normal")
    if nm:
        nf = nm["false_alarms"] / (nm["normal_windows"] / 3600.0)
        ax.axhline(nf, ls="--", color=C_PRUNE, lw=1.0)
        ax.text(len(tr) - 0.4, nf, f" normal-only: {nf:.1f}/h ({nm['false_alarms']}/{nm['normal_windows']})", ha="right", va="bottom", fontsize=6.8, color=C_PRUNE)
    ax.set_xticks(xs); ax.set_xticklabels([t["tag"].split("_")[0] for t in tr], rotation=45, ha="right", fontsize=6.8)
    ax.set_ylabel("False-alarm windows per hour")
    ax.set_title("(b) Normal-window false alarms")
    ax.grid(axis="y", ls=":", lw=0.5, alpha=0.6)
    fig.tight_layout()
    savefig(fig, "fig8_online.png")


# ---------------------------------------------------------------- cost (unused)
def fig_cost():
    o = load("online_summary.json")
    if not o or not o["traces"]:
        return
    p50 = [t["p50_ms"] for t in o["traces"] if t.get("p50_ms")]
    if not p50:
        return
    feats = [("feature + scale + forward\n(online chain, p50)", np.mean(p50), C_PRUNE)]
    fig, ax = plt.subplots(figsize=(5.6, 1.9))
    labels = ["online per-window\nchain (p50)", "device scaling + forward\n(fold-0 bench, p50, frozen)", "KernelSHAP explanation\nper alert (on device)"]
    sm = load("summary.json") or {}
    fb = load("pi_frozen_bench.json") or {}
    fr = fb.get("cnn_deployed", [])
    fwd = float(np.median([r["latency_ms"]["p50"] for r in fr])) if fr else \
        (sm.get("pi", {}).get("models", {}).get("CNN_pruned_r50", {}) or {}).get("p50_ms") or 0.5469
    vals = [np.mean(p50), fwd, 6450.0]
    cols = [C_PRUNE, C_FULL, C_RAND]
    ax.barh(range(3)[::-1], vals, color=cols, height=0.55)
    ax.set_xscale("log")
    for i, v in enumerate(vals):
        ax.text(v * 1.25, 2 - i, (f"{v:.2f} ms" if v < 1000 else f"{v/1000:.2f} s"), va="center", fontsize=7.5)
    ax.set_yticks(range(3)[::-1]); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0.2, 60000)
    ax.set_xlabel("Latency (ms, log scale)")
    ax.set_title("Cost of detection vs cost of a post-alert explanation (Raspberry Pi 5)")
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.6)
    fig.tight_layout()
    savefig(fig, "fig_cost_unused.png")


if __name__ == "__main__":
    fig_framework()
    fig_pruned_arch()
    fig_arch()
    fig_ablation()
    fig_pareto()
    fig_shap()
    fig_online()
    # The cost figure (three numbers: 0.548 ms, 2.02 ms, 6.45 s) was removed per review;
    # the same information is stated in one sentence in Section V-E.
    print("figures done:", sorted(os.listdir(FIG)))
