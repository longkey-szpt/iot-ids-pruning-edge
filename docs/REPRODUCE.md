# Reproduction notes

[中文版](REPRODUCE_zh.md)

## Which level do you need?

- **Verify the paper's numbers and figures** (no training, CPU only, minutes): Level 1
  in the README. All evidence is committed; `make_tables.py`, `make_supp.py` and
  `make_figs.py` regenerate the paper's tables and figures byte-for-byte from the result files.
- **Re-run the statistical tests** (CPU only): Level 2. `check_mcnemar_pi.py`,
  `online_cohort8.py`, `shap_digest.py`.
- **Re-train from raw data** (GPU strongly recommended, hours): Level 3. Requires the
  large data files in `ZENODO.md`.

## Fixed protocol ingredients (do not change if you want the published numbers)

| Item | Value |
|---|---|
| Seeds | 42, 123, 777, 2024, 2025 |
| Training | Adam, mini-batch 4096, 60 epochs per stage |
| Stage budgets | A/F/E from scratch (60 epochs); B1/B2/C1/C2/R1 fine-tune parent A for 60 more (120 cumulative) |
| Pruning | L1 channel pruning at r=0.5, min channels 8 (`code/prune.py`) |
| Device comparison | same five folds, one process per model, latency includes standardisation + forward pass, RSS = VmHWM |
| Online | ten 280 s traces (seeds 307/409 early, 503–519 eight new), plus 1,800 s normal-only (seed 601) |
| Statistics | paired seed differences with t(df=4); McNemar with truncated continuity correction; Wilson intervals |

## Order of dependencies

```
prep_public.py -> {edge,ton,ton_rs}_v8.npz
  -> train_public.py / train_edge15.py -> seed shards
  -> merge_edge.py -> analyze_v8.py -> summary.json
  -> shap_consistency.py (uses ../code/model.py, ../models/) -> shap_consistency.json
testbed_b/scripts/build_dataset.py (uses testbed_b/data/pcap/*.pcap + data/labels/*.jsonl
  + results/capture_manifest.json) -> testbed_b/data/features/testbed_b.npz
pi_models_train.py (uses ../testbed_b/data/features/testbed_b.npz) -> pi_bundle/
  -> pi_bench_run.py / pi_frozen_bench.py -> pi_bench.json, pi_frozen_bench.json
  -> check_mcnemar_pi.py -> pi_mcnemar_device.json
extra_traces.py -> online_traces/ -> online_agg.py -> online_summary.json -> online_cohort8.py
{summary, shap_consistency, pi_*, online_*}.json -> make_tables.py (Tables 3-10, S7-S10),
                                                   make_supp.py (S1-S6), make_figs.py (Figs. 1-5,7-8)
tab_s11.tex (static related-work matrix) and fig6_testbed.png (static photo) are included as-is.
```

`make_tables.py`, `make_supp.py` and `make_figs.py` are safe to re-run at any time; they only read
results and write into the `paper_v8/` output directories.

## Host-dependent scripts

`pi_online.py`, `pi_bench_run.py` and `pi_frozen_bench.py` contain a host path
(`/home/lk/testbed_b/...`) for the original Raspberry Pi. These are the capture and
on-board benchmark drivers; their outputs (traces, benchmark JSON) are already
committed, so you do not need to run them to reproduce the paper. If you do re-run
them on a board, edit the `UP` constant at the top of those files to your own path.

## Verification

After cloning, a quick sanity check that the committed evidence is complete:

```bash
cd analysis
python make_tables.py && python make_supp.py && python make_figs.py
# should print the list of generated tables/figures with no errors
python shap_digest.py
```

See `docs/RESULTS.md` for the full number-to-file map.
