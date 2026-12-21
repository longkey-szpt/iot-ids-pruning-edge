# Channel Pruning for Lightweight IoT Intrusion Detection: A Controlled Evaluation with SHAP Attribution and On-Device Validation

[中文版](README_zh.md)

This repository contains the code, results and deployment artefacts needed to reproduce **every experiment and every reported number** in the paper above. It covers three blocks:

1. **Study I — public benchmarks** (Edge-IIoTset, TON-IoT): leakage-controlled splits, nine training configurations across five seeds, tree-ensemble baselines, paired seed tests and McNemar tests, an attribution-stability audit, and a feature-order control.
2. **Study II — self-built testbed**: a 32-feature, 1 s-window pipeline on a Raspberry Pi 5, a fair ten-model device comparison, a frozen pruned-CNN deployment artefact, ten prospective online traces, and a device-side KernelSHAP attribution study.
3. **Figures and tables**: every table and figure in the paper is regenerated from the committed result files by `analysis/make_tables.py` and `analysis/make_figs.py`.

The paper manuscript itself is **not** included in this repository.

## Relation to the earlier method paper

This is the controlled-evaluation and on-device-validation study. An earlier companion study — *"A Channel-Pruned Lightweight CNN with SHAP Attribution Auditing for IoT Network Intrusion Detection"* — used a different protocol (batch 256, 10 fine-tuning epochs, three seeds, six macro classes, workstation-CPU latency proxies, no board deployment). The numbers in this repository belong to the present paper only (batch 4096, 60 fine-tuning epochs, five seeds, 38-class type decomposition, McNemar tests, Raspberry Pi 5 measurements, KernelSHAP). Do not mix numbers across the two studies.

## Repository layout

```
.
├── analysis/                  # reproduction scripts (run from inside this directory)
│   ├── prep_public.py         # raw CSV/ARFF -> edge_v8.npz / ton_v8.npz / ton_rs_v8.npz
│   ├── train_public.py        # Study I: nine configurations x five seeds
│   ├── train_edge15.py        # 15-attack-type breakdown (Supplementary Table S1)
│   ├── merge_edge.py          # merge seed/variant result shards
│   ├── analyze_v8.py          # aggregate -> summary.json
│   ├── shap_consistency.py    # Expected Gradients attribution audit (uses ../code)
│   ├── shap_digest.py         # compact digest of shap_consistency.json
│   ├── pi_models_train.py     # Study II: ten device-side models -> pi_bundle/
│   ├── pi_bench_run.py        # per-window device benchmark
│   ├── pi_frozen_bench.py     # frozen-artefact repeated timing
│   ├── check_mcnemar_pi.py    # device-side paired McNemar tests
│   ├── extra_traces.py        # prospective online trace generation
│   ├── online_agg.py          # aggregate online traces -> online_summary.json
│   ├── online_cohort8.py      # eight-trace cohort aggregation
│   ├── make_tables.py         # all paper tables (en/zh + supplementary) from results/
│   ├── make_figs.py           # all paper figures from results/
│   ├── make_supp.py           # supplementary narrative tables
│   ├── results/               # all result JSON/NPZ (the evidence for every number)
│   ├── pi_bundle/             # exported device inference bundle (weights + scaler)
│   ├── online_traces/         # 10 traces + normal-only run (raw logs + reports)
│   ├── shap/                  # per-checkpoint, per-background attribution values
│   ├── models/                # Study I seed-42 checkpoints (attribution inputs)
│   └── data/                  # prep_report.json; prebuilt npz downloaded here
├── code/                      # shared model definition and pruning routine
│   ├── model.py               # LightCNN1D
│   └── prune.py               # L1 channel pruning
├── testbed_b/                 # testbed feature schema, configs and collection scripts
│   ├── data/pcap/             # 400 raw captures (5 classes x 80 rounds), ~98 MB
│   ├── data/labels/           # 400 per-session event label files (~0.2 MB)
│   ├── data/features/         # testbed_b.npz, folds, frozen weights, SHAP bundle
│   ├── results/
│   │   └── capture_manifest.json  # 400-session index for build_dataset.py
│   ├── scripts/               # capture, feature extraction, online inference, SHAP
│   ├── feature_schema.json    # the 32-feature schema
│   └── config.json
├── paper_v8/                  # output directories for regenerated tables/figures
│   ├── figs/                  # fig6_testbed.png (static photo figure) is included
│   ├── tables_en/  tables_zh/  supplementary/
├── static/                    # hand-written static table not produced by a script
│   └── tab_s11.tex            # Supplementary Table S11 (related-work matrix)
├── docs/                      # (see below) results map and reproduction notes
├── ZENODO.md                  # data provenance, LFS files and SHA-256 checksums
└── LICENSE, CITATION.cff, requirements.txt, .gitattributes, .gitignore
```

## Data: what is committed and what is not

**All data needed to reproduce the paper is in this repository.** The large public-benchmark files are stored with **Git LFS** (they exceed GitHub's 100 MB per-file limit, so a plain `git clone` fetches LFS pointers; run `git lfs pull` afterwards, or use `git clone` with git-lfs installed, which fetches them automatically):

| File | Size | Role | Source |
|---|---|---|---|
| `data/cleaned-Edge-IIoTset.arff` | ~388 MB | original benchmark (raw) | Edge-IIoTset, Ferrag et al.; LFS |
| `data/train_test_network.csv` | ~28 MB | original TON-IoT (raw) | TON-IoT, Moustafa; LFS |
| `analysis/data/edge_v8.npz` | ~379 MB | preprocessed Edge-IIoTset | `prep_public.py` output; LFS |
| `analysis/data/ton_v8.npz` | ~32 MB | preprocessed TON-IoT | `prep_public.py` output; LFS |
| `analysis/data/ton_rs_v8.npz` | ~32 MB | row-stratified sensitivity split | `prep_public.py` output; LFS |

Both the raw and the preprocessed forms are included, so Study I can be reproduced either by rebuilding the splits from raw data (`prep_public.py`) or by training directly from the committed `.npz`. `ZENODO.md` records the file checksums and the original dataset citations.

All **result files** (`analysis/results/*.json`, `*.npz`), the device bundle, online traces and attribution values are committed as regular Git objects. From these, every number in the paper can be regenerated without re-running training (see "Regenerating tables and figures" below).

The self-built testbed data is committed **in full**: the 400 raw captures (`testbed_b/data/pcap/`), their event labels (`testbed_b/data/labels/`), the 400-session index (`testbed_b/results/capture_manifest.json`) and the extracted feature table (`testbed_b/data/features/testbed_b.npz`). Running `build_dataset.py` from these originals regenerates the feature table exactly (verified byte-for-byte). No external download is needed to reproduce Study II from raw traffic.

## Requirements

- Python 3.10–3.13
- PyTorch 2.4+ (CUDA optional but strongly recommended for training), NumPy, scikit-learn, pandas, scipy, matplotlib, shap, joblib, xgboost
- `pip install -r requirements.txt`

## Reproduction

All commands are run **from inside `analysis/`** so the relative paths resolve as in the original experiments.

### Level 1 — regenerate every table and figure from committed results (fast, CPU only)

```bash
cd analysis
python make_tables.py     # -> ../paper_v8/{tables_en,tables_zh,supplementary}/*.tex  (Tables 3-10, S7-S10)
python make_supp.py       # -> ../paper_v8/supplementary/*.tex  (S1-S6)
python make_figs.py       # -> ../paper_v8/figs/*.png  (Figs. 1-5, 7-8)
```

This rebuilds every data-driven table (main Tables 3-10, Supplementary S1-S10) and all generated figures directly from `analysis/results/*.json`. `fig6_testbed.png` (static photo) and `tab_s11.tex` (static related-work matrix) are included as-is and need no generation. Together these reproduce every number reported in the paper.

### Level 2 — verify the statistical tests

```bash
cd analysis
python check_mcnemar_pi.py    # device-side paired McNemar, from exported predictions
python online_cohort8.py      # eight-trace pooled vs per-trace mean
python shap_digest.py         # attribution audit summary
```

### Level 3 — rebuild results from raw data (full training; GPU recommended)

All required data is already in the repository: raw files in `../data/` and preprocessed `.npz` in `analysis/data/` (both via Git LFS — make sure `git lfs pull` has been run). The `prep_public.py` step is optional if you use the committed `.npz` directly.

```bash
cd analysis
python prep_public.py                       # raw -> data/{edge,ton,ton_rs}_v8.npz
python train_public.py --dataset edge       # and: ton, ton_rs
python train_edge15.py                      # 15-type breakdown
python merge_edge.py                        # merge seed shards
python analyze_v8.py                        # -> results/summary.json
python shap_consistency.py                  # -> results/shap_consistency.json
python pi_models_train.py                   # -> pi_bundle/ and pi_models.json
python pi_bench_run.py && python pi_frozen_bench.py
python check_mcnemar_pi.py
python online_agg.py && python online_cohort8.py
python make_tables.py && python make_figs.py
```

To rebuild the Study II feature table from raw captures (offline, no board needed):

```bash
cd ../testbed_b
python scripts/build_dataset.py    # data/pcap/ + data/labels/ + results/capture_manifest.json -> data/features/testbed_b.npz
```

The original online capture scripts under `../testbed_b/scripts/` target the Raspberry Pi host (`/home/lk/testbed_b`) and are provided as reference for the data-collection procedure; the resulting traces are already committed under `analysis/online_traces/`.

## Results map (paper number → file)

| Paper item | Source file |
|---|---|
| Table 3–4 (baselines, Study I) | `analysis/results/public_edge.json`, `public_ton.json`, `public_ton_rs.json` |
| Table 5–6 (configs, seeds, paired tests) | `analysis/results/summary.json`, `edge_type15.json` |
| Table 7 (attribution audit) | `analysis/results/shap_consistency.json` |
| Table 9 (device model comparison) | `analysis/results/pi_models.json`, `pi_bench.json`, `pi_frozen_bench.json` |
| Table 10 (online results) | `analysis/results/online_summary.json`, `online_cohort8.json` |
| Supplementary S3/S7/S9 (McNemar) | `analysis/results/pi_mcnemar_device.json`, `summary.json`, `results/pi_preds/` |
| Supplementary S5 (attribution contrasts) | `analysis/results/shap_consistency.json`, `shap_top_features.json` |
| Figures 1–8 | `analysis/make_figs.py` + the result files above |

## Known limits

- The device comparison measures peak RSS of the full software stack, not the model tensor alone; this is stated in the paper.
- `trained` checkpoints in `analysis/models/` are the seed-42 Study I models used as attribution inputs; the frozen deployment artefact is `analysis/pi_bundle/cnn_deployed.npz`.
- Results are not pooled across the public benchmarks and the self-built testbed, as stated in the paper.

## License and citation

Code: MIT (see `LICENSE`). Data: see `ZENODO.md` for the source datasets' terms. If you use this code, cite the paper via `CITATION.cff`.
