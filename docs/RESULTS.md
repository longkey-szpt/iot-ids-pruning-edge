# Result map: every paper number to its source file

[中文版](RESULTS_zh.md)

All files live under `analysis/results/` unless noted. Values are macro-F1 unless
stated. `make_tables.py` and `make_figs.py` read these files directly, so the tables
and figures are regenerated from data rather than hard-coded.

## Study I — public benchmarks

| Paper table | Content | Source |
|---|---|---|
| Table 3 (protocol) | split counts, dedup, group assignment | `data/prep_report.json` |
| Table 4 (baselines) | LogReg / RF / XGBoost / MLP on Edge, TON, TON-row | `public_edge.json`, `public_ton.json`, `public_ton_rs.json` |
| Table 5 (paired seed diffs) | config-vs-config paired differences | `summary.json` (`public.paired`) |
| Table 6 (nine configs x 5 seeds) | A/F/B1/B2/C1/C2/R1/E_bal/E_plain | `summary.json` (`public.*`), `edge_type15.json` for S1 |
| Table 7 (attribution audit) | Spearman, top-k, cosine, fidelity | `shap_consistency.json` |
| Supplementary S1 | 15-type breakdown | `edge_type15.json` |
| Supplementary S3 | per-seed macro-F1 | `summary.json`, seed shards merged by `merge_edge.py` |
| Supplementary S7 | public-benchmark McNemar | `summary.json` (`mcnemar`), `results/preds/` |
| Supplementary S10 | feature-order control | `public_edge.json` (`order_control`) |

Headline baselines (seed 42): Edge-IIoTset XGBoost 0.9661, RandomForest 0.9566,
MLP 0.8548; TON-IoT RandomForest 0.9342, XGBoost 0.9258, MLP 0.7339.

## Study II — self-built testbed

| Paper table | Content | Source |
|---|---|---|
| Table 8 (protocol) | windows, labels, audit, folds | `data/prep_report.json`, `../testbed_b/config.json` |
| Table 9 (device comparison) | ten models: F1, latency, RSS, size | `pi_models.json`, `pi_bench.json`, `pi_frozen_bench.json` |
| Table 10 (online results) | per-trace + pooled + normal-only | `online_summary.json`, `online_cohort8.json` |
| Supplementary S6 | three repeated device timing runs | `pi_frozen_bench.json` |
| Supplementary S8 | per-trace prospective results | `online_summary.json`, `online_cohort8.json`, `../online_traces/*/report.json` |
| Supplementary S9 | device paired McNemar | `pi_mcnemar_device.json`, `pi_preds/` |

Key device figures: frozen CNN deployed artefact `pi_bundle/cnn_deployed.npz`
(41,605 parameters, 217,344 FLOPs, 174,836 bytes, MD5 prefix 87fb713fa02d);
the retrained five-fold `r=0.5` model `pi_bundle/cnn_pruned_r50.npz` (174,780 bytes,
MD5 prefix 8c1ed51c0938). These are distinct files and appear on separate rows of
Table 9.

## Attribution

- Study I (Expected Gradients / GradientSHAP, eight checkpoints, two backgrounds):
  `shap_consistency.json`, `shap_top_features.json`, and per-checkpoint arrays in
  `../shap/phi_{group}_bg{0,1}.npz`.
- Study II (device-side KernelSHAP, 2,112 coalitions, ten anchors):
  `../testbed_b/results/shap_pi_report.json`, `shap_pi_result_pi.json`,
  `shap_pi_result_ws.json`, plus the `../testbed_b/data/features/shap_pi_*` bundle
  (`shap_pi_bundle.npz`, `shap_pi_anchors.json`) and the protocol in
  `../testbed_b/scripts/shap_pi.py`. These support Section V-E and Supplementary S3/S8.

## Figures

`make_figs.py` generates figs 1–5, 7, 8 from the result files. Fig. 6 (testbed
photo/pipeline figure) is a static image included at `../paper_v8/figs/fig6_testbed.png`.
