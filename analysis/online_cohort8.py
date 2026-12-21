"""Aggregate the eight prospective v8 online traces from the original records.

The review asks for a complete summary of the primary prospective cohort (8 traces)
instead of an accuracy-only row, and warns that the mean of per-trace macro-F1 is
not the pooled macro-F1.  Everything here is computed from
``results/online_summary.json``, which was itself derived from the per-trace
report.json files; no new experiment is run.

Outputs results/online_cohort8.json with the 8-trace pooled metrics and the
per-trace detail used by Supplementary Table S8.
"""
import json
import math
import os

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
CLASSES = ["DDoS", "Information_Gathering", "Injection", "MITM", "Normal"]
ATTACK = CLASSES[:-1]


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def main():
    s = json.load(open(os.path.join(RES, "online_summary.json"), encoding="utf-8"))
    traces = s["traces"]
    new = [t for t in traces if t["source"] == "v8 prospective"]
    old = [t for t in traces if t["source"] != "v8 prospective"]
    assert len(new) == 8 and len(old) == 2, (len(new), len(old))

    cm = {a: {b: 0 for b in CLASSES} for a in CLASSES}
    for t in new:
        for a, row in t["confusion_matrix"].items():
            for b, v in row.items():
                cm[a][b] += v

    support = {c: sum(cm[c].values()) for c in CLASSES}
    per_class = {}
    for c in CLASSES:
        tp = cm[c][c]
        fp = sum(cm[a][c] for a in CLASSES if a != c)
        fn = sum(cm[c][b] for b in CLASSES if b != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per_class[c] = {"support": support[c], "P": p, "R": r,
                        "F1": 2 * p * r / (p + r) if p + r else 0.0}
    macro_f1 = sum(v["F1"] for v in per_class.values()) / len(CLASSES)

    windows = sum(t["windows"] for t in new)
    labeled = sum(t["labeled"] for t in new)
    correct = sum(t["correct"] for t in new)
    attack_windows = sum(t["attack_windows"] for t in new)
    attack_detected = sum(t["attack_detected"] for t in new)
    normal_windows = sum(t["normal_windows"] for t in new)
    normal_correct = sum(t["normal_correct"] for t in new)
    fpr = 1 - normal_correct / normal_windows

    def mean_sd(vals):
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))
        return m, sd

    acc_m, acc_sd = mean_sd([t["accuracy"] for t in new])
    f1_m, f1_sd = mean_sd([sum(v["f1"] for v in t["per_class"].values()) / len(CLASSES) for t in new])
    fpr_ci = wilson(normal_windows - normal_correct, normal_windows)

    out = {
        "n_traces": len(new),
        "tags": [t["tag"] for t in new],
        "windows": windows, "labeled": labeled, "correct": correct,
        "accuracy": correct / labeled, "acc_wilson95": wilson(correct, labeled),
        "attack_windows": attack_windows, "attack_detected": attack_detected,
        "attack_recall": attack_detected / attack_windows,
        "normal_windows": normal_windows, "normal_correct": normal_correct,
        "normal_fpr": fpr, "normal_fpr_wilson95": fpr_ci,
        "macro_f1": macro_f1,
        "fa_per_hour": fpr * 3600, "fa_per_hour_wilson95": [x * 3600 for x in fpr_ci],
        "per_class": per_class,
        "confusion_matrix": [[cm[a][b] for b in CLASSES] for a in CLASSES],
        "per_trace_acc_mean": acc_m, "per_trace_acc_sd": acc_sd,
        "per_trace_macro_f1_mean": f1_m, "per_trace_macro_f1_sd": f1_sd,
        "per_trace": [
            {"tag": t["tag"], "windows": t["windows"], "labeled": t["labeled"],
             "correct": t["correct"], "accuracy": t["accuracy"],
             "acc_wilson95": t["acc_wilson95"], "attack_recall": t["attack_recall"],
             "normal_fpr": t["normal_fpr"], "boundary_excluded": t["boundary_excluded"],
             "p50_ms": t["p50_ms"], "p95_ms": t["p95_ms"],
             "rss_peak_kb": t["rss_peak_kb"], "cpu_process_s": t["cpu_process_s"],
             "fa_per_hour": t["fa_per_hour"],
             "macro_f1": sum(v["f1"] for v in t["per_class"].values()) / len(CLASSES)}
            for t in new
        ],
    }
    json.dump(out, open(os.path.join(RES, "online_cohort8.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    print("8-trace prospective cohort")
    print(f"  windows {windows}, labeled {labeled}, correct {correct}, acc {out['accuracy']:.6f} "
          f"Wilson {out['acc_wilson95']}")
    print(f"  attack recall {out['attack_recall']:.6f} ({attack_detected}/{attack_windows})")
    print(f"  normal FPR {fpr:.6f} ({normal_windows-normal_correct}/{normal_windows}), "
          f"FA/hour {out['fa_per_hour']:.2f}")
    print(f"  pooled macro-F1 {macro_f1:.6f}; mean of per-trace macro-F1 {f1_m:.6f} +/- {f1_sd:.6f}")
    print(f"  per-trace acc mean {acc_m:.6f} +/- {acc_sd:.6f}")
    print("\nfor comparison, 10-trace pooled from online_summary.json:")
    p = s["pooled"]
    print(f"  acc {p['accuracy']:.6f}, macro-F1 {p['macro_f1']:.6f}, "
          f"attack recall {p['attack_recall']:.6f}, FPR {p['normal_fpr']:.6f}, "
          f"FA/hour {p['fa_per_hour']:.2f}, per-trace F1 mean {p['per_trace_macro_f1_mean']:.6f}")


if __name__ == "__main__":
    main()
