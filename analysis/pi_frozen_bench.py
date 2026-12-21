"""Device-side repeat benchmark for the frozen deployment artefact (review P0-2, P1 timing).

Runs the already uploaded v8 bundle's bench_models.py on the Raspberry Pi with the
frozen deployment weights (cnn_deployed.npz, the same file used by all online traces),
and repeats the MLP timing to check the sub-0.03 ms measurement. Credentials come from
TB_PI_PASSWORD only; nothing is written to disk.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "testbed_b", "scripts"))
import tb_common as C  # noqa: E402

UP = "/home/lk/testbed_b/v8_bundle"
OUT = os.path.join(HERE, "results")
ENV = "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"


def main():
    cfg = C.load_config()
    print(C.pi(cfg, f"ls -la {UP}/cnn_deployed.npz {UP}/bench_models.py {UP}/X_test_raw.npy"), flush=True)
    res = {}
    for model, reps in [("cnn_deployed", 3), ("mlp", 3)]:
        runs = []
        for r in range(reps):
            dump = " --dump preds" if r == 0 else ""
            out = C.pi(cfg, f"cd {UP} && mkdir -p preds && {ENV} python3 bench_models.py "
                            f"--bundle . --model {model}{dump}", timeout=900)
            line = [l for l in out.splitlines() if l.startswith("BENCH_JSON ")]
            if not line:
                raise RuntimeError(f"no BENCH_JSON for {model} rep {r}: {out[-1000:]}")
            d = json.loads(line[-1][len("BENCH_JSON "):])
            runs.append(d)
            print(model, r, "acc", d["accuracy"], "F1", d["macro_f1"],
                  "p50", d["latency_ms"]["p50"], "p95", d["latency_ms"]["p95"],
                  "p99", d["latency_ms"]["p99"], "rss", d["peak_rss_kb"],
                  "size", d["model_size_bytes"], flush=True)
        if model == "cnn_deployed":
            C.pi_file(cfg, f"{UP}/preds/cnn_deployed.npz",
                      os.path.join(OUT, "pi_preds_frozen.npz"), "get")
        res[model] = runs
    json.dump(res, open(os.path.join(OUT, "pi_frozen_bench.json"), "w", encoding="utf-8"), indent=1)
    print("saved pi_frozen_bench.json", flush=True)


if __name__ == "__main__":
    main()
