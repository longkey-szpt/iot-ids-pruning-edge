#!/usr/bin/env python3
"""Re-runnable entry point for testbed-B stages.

    python scripts/run_all.py --dry-run
    python scripts/run_all.py --stage all
    python scripts/run_all.py --stage bootstrap|capture|features|l0
    python scripts/run_all.py --cleanup      # tear down Pi-side isolated topology

Requires TB_PI_PASSWORD in the environment (never stored on disk).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C  # noqa: E402

STAGES = ["bootstrap", "capture", "features", "l0", "train", "l0_m2", "online"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=STAGES + ["all"], default="all")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cleanup", action="store_true")
    a = ap.parse_args()

    if a.dry_run:
        print(json.dumps(C.dry_run_manifest(), indent=2, ensure_ascii=False))
        return 0
    cfg = C.load_config()
    if a.cleanup:
        import capture
        with open(os.path.join(C.ROOT, "scripts", "pi_bootstrap.sh"), "r", encoding="utf-8") as fh:
            print(C.pi(cfg, "TB_MODE=cleanup\n" + fh.read(), timeout=180))
        return 0

    stages = STAGES if a.stage == "all" else [a.stage]
    summary = {"run_started": C.now(), "stages": {}, "topology": None}
    for st in stages:
        print(f"\n=== STAGE {st} ===", flush=True)
        t0 = time.time()
        try:
            if st == "bootstrap":
                import capture
                r = capture.stage_bootstrap(cfg)
                summary["topology"] = r["target_ownership"]["topology"]
            elif st == "capture":
                import capture
                r = capture.stage_capture(cfg)
                summary["topology"] = r["topology"]
            elif st == "features":
                import build_dataset
                r = build_dataset.main()
            elif st == "l0":
                import l0_equivalence
                r = l0_equivalence.main()
            elif st == "train":
                import train_m2
                r = train_m2.main()
            elif st == "l0_m2":
                import l0_m2
                r = l0_m2.main()
            else:
                import online_benchmark
                r = online_benchmark.main()
            summary["stages"][st] = {"ok": True, "seconds": round(time.time() - t0, 1)}
        except Exception as e:                                   # noqa: BLE001
            summary["stages"][st] = {"ok": False, "error": str(e)[:500],
                                     "traceback": traceback.format_exc()[-2000:],
                                     "seconds": round(time.time() - t0, 1)}
            C.save_json(os.path.join(C.RESULTS, "run_summary.json"), summary)
            print(f"STAGE {st} FAILED: {e}", file=sys.stderr)
            return 1
    summary["run_finished"] = C.now()
    C.save_json(os.path.join(C.RESULTS, "run_summary.json"), summary)
    print("\n=== RUN SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
