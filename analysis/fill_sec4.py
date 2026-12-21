#!/usr/bin/env python3
"""Expand <<T:...>> numeric tokens in a tex file using results/summary.json.

Token grammar (T is the first field):
  G:ds:g        group macro-F1 mean              -> 0.8720
  GA:ds:g       group accuracy mean              -> 0.9620
  GS:ds:g       group macro-F1 SD                -> 0.0021
  GAC:ds:g      group acc mean "0.8720 / 0.9620" (f1 / acc)
  P:ds:pair     paired F1 diff pp: "$+2.29$ [$+1.70$, $+2.88$]"
  PM:ds:pair    paired F1 diff mean only: "$+2.29$"
  C:ds:pair     paired 95% CI only: "[$+1.70$, $+2.88$]"
  NI:ds:pair    non-inferior verdict "yes"/"no" (ci95[0] > -0.01)
  M:ds:pair     McNemar dAcc pp + CI: "$-5.59$ [$-5.86$, $-5.31$]"
  MD:ds:pair    McNemar dAcc mean pp only
  MP:ds:pair    McNemar p value (LaTeX)
  MX:ds:pair    McNemar chi2_cc ("%.1f")
  BL:ds:model   baseline "f1 / acc" -> 0.8701 / 0.9601
  BT:ds:model   baseline fit seconds "%.1f"
  O:ds:key      order control "f1 / acc"
  OF:ds:key     order control f1 only
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(HERE, "results", "summary.json"), encoding="utf-8"))
P = S["public"]
MC = S["mcnemar"]


def pp(x):
    return f"{x * 100:+.2f}"


def sci(p):
    if p < 1e-4:
        m, e = f"{p:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"${p:.3f}$"


def expand(tok):
    f = tok.split(":")
    t = f[0]
    if t == "G":
        return f"{P[f[1]]['groups'][f[2]]['f1_mean']:.4f}"
    if t == "GA":
        return f"{P[f[1]]['groups'][f[2]]['acc_mean']:.4f}"
    if t == "GS":
        return f"{P[f[1]]['groups'][f[2]]['f1_sd']:.4f}"
    if t == "GAC":
        g = P[f[1]]["groups"][f[2]]
        return f"{g['f1_mean']:.4f} / {g['acc_mean']:.4f}"
    if t == "P":
        v = P[f[1]]["paired"][f[2]]
        return f"${pp(v['mean'])}$ [${pp(v['ci95'][0])}$, ${pp(v['ci95'][1])}$]"
    if t == "PM":
        return f"${pp(P[f[1]]['paired'][f[2]]['mean'])}$"
    if t == "C":
        v = P[f[1]]["paired"][f[2]]
        return f"[${pp(v['ci95'][0])}$, ${pp(v['ci95'][1])}$]"
    if t == "NI":
        return "yes" if P[f[1]]["paired"][f[2]]["ci95"][0] > -0.01 else "no"
    if t == "M":
        v = MC[f[1]][f[2]]
        return f"${pp(v['delta_acc'])}$ [${pp(v['ci95'][0])}$, ${pp(v['ci95'][1])}$]"
    if t == "MD":
        return f"${pp(MC[f[1]][f[2]]['delta_acc'])}$"
    if t == "MP":
        return sci(MC[f[1]][f[2]]["p_chi2"])
    if t == "MX":
        return f"{MC[f[1]][f[2]]['chi2_cc']:.1f}"
    if t == "BL":
        v = P[f[1]]["baselines"][f[2]]
        return f"{v['f1']:.4f} / {v['acc']:.4f}"
    if t == "GAP":
        a = P[f[1]]["groups"][f[2]]["f1_mean"]
        b = P[f[1]]["baselines"][f[3]]["f1"]
        return f"${(a - b) * 100:+.2f}$"
    if t == "GAP2":
        a = P[f[1]]["groups"][f[2]]["f1_mean"]
        b = P[f[1]]["groups"][f[3]]["f1_mean"]
        return f"${(a - b) * 100:+.2f}$"
    if t == "BT":
        return f"{P[f[1]]['baselines'][f[2]]['fit_seconds']:.1f}"
    if t == "O":
        v = P[f[1]]["order"][f[2]]
        return f"{v['f1']:.4f} / {v['acc']:.4f}"
    if t == "OF":
        return f"{P[f[1]]['order'][f[2]]['f1']:.4f}"
    raise ValueError("unknown token " + tok)


def main(paths):
    for p in paths:
        s = open(p, encoding="utf-8").read()
        n = len(re.findall(r"<<[^<>]+>>", s))
        s2 = re.sub(r"<<([^<>]+)>>", lambda m: expand(m.group(1)), s)
        open(p, "w", encoding="utf-8", newline="\n").write(s2)
        print("expanded", n, "tokens in", p)


if __name__ == "__main__":
    main(sys.argv[1:])
