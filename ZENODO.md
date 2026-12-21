# Large data files: sources and placement

[中文版](ZENODO_zh.md)

Four files exceed GitHub's 100 MB per-file limit and are not committed. This page
records where they come from and where to put them to reproduce the full training
pipeline (Level 3 in the README). **You do not need them to regenerate the paper's
tables and figures** (Level 1), because all result files are committed.

## 1. Original datasets (from the publishers)

| File | Approx. size | Source |
|---|---|---|
| `data/cleaned-Edge-IIoTset.arff` | 388 MB | Edge-IIoTset dataset (Ferrag et al., IEEE Access 2022). Obtain from the original distributors; the cleaned ARFF is the de-duplicated canonical form used in this study. |
| `data/train_test_network.csv` | 28 MB | TON-IoT dataset (Moustafa, Sustainable Cities and Society 2021). Obtain from the original distributors. |

Respect the publishers' terms and cite both papers. Raw archives are not redistributed here.

## 2. Preprocessed splits (rebuild or download)

| File | Approx. size | Rebuild command |
|---|---|---|
| `analysis/data/edge_v8.npz` | 379 MB | `cd analysis && python prep_public.py` (needs the two raw files above) |
| `analysis/data/ton_v8.npz` | 32 MB | same |
| `analysis/data/ton_rs_v8.npz` | 32 MB | same |

Each `.npz` contains `X_fit/y_fit`, `X_val/y_val`, `X_test/y_test`, the 15-type labels,
`row_*` indices, `feature_names`, `macro_names`, `type_names`, and the fitted
`scaler_mean/scaler_scale`. Encoders and the standardiser are fitted on the fit split
only; see `prep_report.json` (committed) for exact split counts.

Once you upload a Zenodo archive, replace this section with the DOI and record the
checksums (`sha256sum`) of the four files so readers can verify downloads.

## 3. Per-sample prediction shards (Level 3 only)

`analysis/results/preds/` holds 192 per-seed, per-config prediction files
(`{dataset}_{config}_s{seed}.npz`, ~1.5 GB in total). They are produced by
`train_public.py` / `merge_edge.py` and consumed by the public-benchmark McNemar
computation. They are **not** committed: the McNemar b/c counts are already embedded
in `analysis/results/summary.json`, so no paper number depends on shipping the raw
shards. If you re-run Level 3 training, the shards are regenerated locally into this
directory; the Git-tracked directory keeps a `.gitkeep` only.

## 4. Everything else is committed

All of the following are already in the repository and require no download:

- `analysis/results/*.json` and `*.npz` — every reported number
- `analysis/pi_bundle/` — exported device inference bundle (weights, scaler, test vectors)
- `analysis/online_traces/` — ten prospective traces + the normal-only run
- `analysis/shap/` — per-checkpoint, per-background attribution arrays
- `analysis/models/` — Study I seed-42 checkpoints (attribution inputs)
- `testbed_b/data/features/` — testbed features, folds, frozen weights and SHAP bundle
- `testbed_b/data/pcap/` — 400 raw captures (5 classes x 80 rounds, ~98 MB) from the self-built testbed
- `testbed_b/data/labels/` — 400 per-session event-label files
- `testbed_b/results/capture_manifest.json` — the 400-session index consumed by `build_dataset.py`

The Study II (self-built testbed) raw traffic is therefore committed in full; `scripts/build_dataset.py` rebuilds the feature table from these originals with no external download. Only the two public-benchmark datasets above require publisher access or Zenodo.
