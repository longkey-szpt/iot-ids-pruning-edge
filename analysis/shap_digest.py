# -*- coding: utf-8 -*-
"""Print a compact digest of results/shap_consistency.json for paper writing."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
s = json.load(open(os.path.join(HERE, "results", "shap_consistency.json"), encoding="utf-8"))
print("sample", s["sample"]["n"], s["sample"]["per_class"], "| bg", s["background"])
for g in ("A", "F", "C1", "C2"):
    m = s["models"][g]
    st = m["stability_across_backgrounds"]
    print(f"\n== {g}: {m['desc']} eval_acc {m['eval_acc']} macroF1 {m['eval_macro_f1']}")
    print("  BG stability: rho %.4f top5 %s cos %.4f" % (st["global_spearman"], st["top5_overlap"], st["sample_cosine_mean"]))
    print("  top10:", [(x["feature"], x["mean_abs_phi"]) for x in m["global_top10"]])
    fid = m["fidelity"]
    print("  comp:", {k: (v["comprehensiveness"], v["random_comprehensiveness"]) for k, v in fid.items()})
    print("  suff:", {k: (v["sufficiency_drop"], v["random_sufficiency_drop"]) for k, v in fid.items()})
    print("  per-class top5:", m["per_true_class_top5"])
print("\nPAIRS")
for pk, pv in s["pairs"].items():
    for view in ("same_background", "cross_background"):
        pm = pv[view]
        cr = {k: (round(v["spearman"], 3), v["top5_overlap"], round(v["signed_cosine"], 3)) for k, v in pm["true_class_groups"].items()}
        print(f" {pk:9s} {view:16s} rho {pm['global_spearman']:.3f} top5 {pm['global_top5_overlap']} top10 {pm['global_top10_overlap']} "
              f"cos {pm['sample_cosine_mean']:.3f} med {pm['sample_cosine_median']:.3f} sign {pm['sample_sign_agreement']:.3f} "
              f"pred {pm['prediction_agreement']:.3f}")
        print("    class (rho, top5ov, signedcos):", cr)
        print("    output unit rho:", {k: round(v["spearman"], 3) for k, v in pm["output_unit_classes"].items()})
