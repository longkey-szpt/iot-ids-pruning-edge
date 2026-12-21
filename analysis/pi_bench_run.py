#!/usr/bin/env python3
"""Upload the v8 fair-comparison bundle to the Pi and run per-model benchmarks."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TB = os.path.join(ROOT, "testbed_b")
sys.path.insert(0, os.path.join(TB, "scripts"))
import tb_common as C  # noqa: E402

UP = "/home/lk/testbed_b/v8_bundle"
BUNDLE = os.path.join(HERE, "pi_bundle")
BENCH = os.path.join(HERE, "pi_bench", "bench_models.py")
OUT = os.path.join(HERE, "results")
MODELS = sys.argv[1:] or ["logreg", "rf", "xgb", "mlp", "cnn_full", "cnn_full_ft",
                          "cnn_small", "cnn_pruned_r30", "cnn_pruned_r50", "cnn_pruned_r70"]


def main():
    cfg = C.load_config()
    C.pi(cfg, f"mkdir -p {UP}")
    C.pi_file(cfg, f"{UP}/bench_models.py", BENCH, "put")
    for fn in sorted(os.listdir(BUNDLE)):
        C.pi_file(cfg, f"{UP}/{fn}", os.path.join(BUNDLE, fn), "put")
    res = {}
    p = os.path.join(OUT, "pi_bench.json")
    if os.path.isfile(p):
        res = json.load(open(p, encoding="utf-8"))
    preds_local = os.path.join(OUT, "pi_preds")
    os.makedirs(preds_local, exist_ok=True)
    for m in MODELS:
        lp = os.path.join(preds_local, m + ".npz")
        if m in res and res[m].get("ok") and os.path.isfile(lp):
            continue
        env = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
        out = C.pi(cfg, f"cd {UP} && mkdir -p preds && {env} python3 bench_models.py --bundle . --model {m} --dump preds", timeout=900)
        line = [l for l in out.splitlines() if l.startswith("BENCH_JSON ")]
        if not line:
            print("FAILED", m, out[-1000:], flush=True)
            res[m] = {"ok": False, "raw": out[-1000:]}
        else:
            d = json.loads(line[-1][len("BENCH_JSON "):])
            d["ok"] = True
            res[m] = d
            C.pi_file(cfg, f"{UP}/preds/{m}.npz", lp, "get")
            print(m, "acc", d["accuracy"], "F1", d["macro_f1"], "p50", d["latency_ms"]["p50"],
                  "p95", d["latency_ms"]["p95"], "rss_kb", d["peak_rss_kb"], "size", d["model_size_bytes"], flush=True)
        json.dump(res, open(p, "w"), indent=1)
    print("saved", p)


if __name__ == "__main__":
    main()
