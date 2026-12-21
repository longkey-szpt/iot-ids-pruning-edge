#!/usr/bin/env python3
"""L0 equivalence re-check with the REAL M2 weights (replaces the random jig).

Whole chain: pcap -> vector -> scaler -> logits.
  training side: pcap_features.py + sklearn StandardScaler + torch M2 (pruned, eval)
  device side  : SAME pcap_features.py + numpy scaler + edge_infer.py on the Pi

    python scripts/l0_m2.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C       # noqa: E402
import pcap_features as PF  # noqa: E402
import edge_infer as EI     # noqa: E402
import l0_equivalence as L0  # noqa: E402  (reuses pick_vectors / pi plumbing)

UP = "/home/lk/testbed_b"
FEAT = os.path.join(C.ROOT, "data", "features")
WEIGHTS = os.path.join(FEAT, "m2_weights.npz")
CKPT = os.path.join(C.ROOT, "checkpoints", "m2_pruned.pt")


def main():
    cfg = C.load_config()
    schema = PF.load_schema(os.path.join(C.ROOT, "feature_schema.json"))
    assert os.path.isfile(WEIGHTS) and os.path.isfile(CKPT), "run train_m2.py first"
    X, src = L0.pick_vectors(cfg, schema, n=24)
    vp = os.path.join(FEAT, "l0_m2_vectors.json")
    with open(vp, "w", encoding="utf-8") as fh:
        json.dump({"vectors": X.tolist(), "source": src}, fh)

    # training side references (torch M2 checkpoint, CPU for a tight comparison)
    layers, head, meta = EI.load_weights(WEIGHTS)
    local_scaled = EI.scale_vectors(X, schema)
    local_np_logits = np.stack([EI.forward(v, layers, head) for v in local_scaled])
    sys.path.insert(0, os.path.join(C.ROOT, "..", "code"))
    from model import load_ckpt
    tm = load_ckpt(CKPT, map_location="cpu").eval()
    with torch.no_grad():
        torch_logits = tm(torch.from_numpy(local_scaled).reshape(-1, 1, 32)).numpy()

    # device side: upload M2 weights / vectors / same extractor + inferrer
    for local, remote in [
        (WEIGHTS, f"{UP}/scripts/m2_weights.npz"),
        (vp, f"{UP}/scripts/l0_m2_vectors.json"),
        (os.path.join(C.ROOT, "scripts", "pcap_features.py"), f"{UP}/scripts/pcap_features.py"),
        (os.path.join(C.ROOT, "scripts", "edge_infer.py"), f"{UP}/scripts/edge_infer.py"),
        (os.path.join(C.ROOT, "feature_schema.json"), f"{UP}/scripts/feature_schema.json"),
    ]:
        C.pi_file(cfg, remote, local, "put")

    with open(os.path.join(C.RESULTS, "capture_manifest.json"), "r", encoding="utf-8") as fh:
        man = json.load(fh)
    seg_a = man["sessions"][0]["id"]
    pi_out = C.pi(cfg, f"""
set -e
cd {UP}
python3 scripts/pcap_features.py --pcap pcap/{seg_a}.pcap \\
    --schema scripts/feature_schema.json --out results/pi_m2_pcap_windows.json
python3 scripts/edge_infer.py --weights scripts/m2_weights.npz \\
    --vectors scripts/l0_m2_vectors.json --schema scripts/feature_schema.json \\
    --out results/pi_m2_logits.json
echo PI_L0_M2_DONE
""", timeout=300)
    with open(os.path.join(C.LOGS, "l0_m2_pi.log"), "w", encoding="utf-8") as fh:
        fh.write(pi_out)
    for rp, lp in [(f"{UP}/results/pi_m2_pcap_windows.json",
                    os.path.join(C.RESULTS, "pi_m2_pcap_windows.json")),
                   (f"{UP}/results/pi_m2_logits.json",
                    os.path.join(C.RESULTS, "pi_m2_logits.json"))]:
        C.pi_file(cfg, rp, lp, "get")

    with open(os.path.join(C.RESULTS, "pi_m2_pcap_windows.json"), "r", encoding="utf-8") as fh:
        pi_ws = json.load(fh)["windows"]
    with open(os.path.join(C.RESULTS, "pi_m2_logits.json"), "r", encoding="utf-8") as fh:
        pi = json.load(fh)
    pi_logits = np.array(pi["logits"], dtype=np.float32)
    pi_scaled = np.array(pi["scaled_vectors"], dtype=np.float32)

    local_ws = PF.extract_windows(os.path.join(C.ROOT, "data", "pcap", seg_a + ".pcap"),
                                  schema, seg_a)
    assert len(local_ws) == len(pi_ws), "pcap window count differs between sides"
    va = np.array([w["features"] for w in local_ws], dtype=np.float32)
    vp_ = np.array([w["features"] for w in pi_ws], dtype=np.float32)
    diff_a = float(np.abs(va - vp_).max()) if len(va) else 0.0
    diff_b = float(np.abs(local_scaled - pi_scaled).max())
    diff_c = float(np.abs(torch_logits - pi_logits).max())
    diff_c_np = float(np.abs(local_np_logits - pi_logits).max())
    agree = float((torch_logits.argmax(1) == pi_logits.argmax(1)).mean())

    tol = cfg["l0"]
    ok = (diff_a <= tol["tolerance_vector"] and diff_b <= tol["tolerance_scaled"]
          and diff_c <= tol["tolerance_logits"] and agree == 1.0)
    report = {
        "stage": "l0_m2", "timestamp": C.now(),
        "scope": "pcap -> vector -> scaler -> logits, REAL M2 weights (not the random jig)",
        "weights": "data/features/m2_weights.npz",
        "torch_reference": "checkpoints/m2_pruned.pt on CPU (training used CUDA)",
        "device_side": "edge_infer.py on Pi, numpy 2.2.4, no torch/onnxruntime",
        "meta": {k: (v.item() if hasattr(v, "item") else v) for k, v in meta.items()},
        "vectors": {"n": int(len(X)), "source": "real captured pcaps",
                    "pcap_for_segment_a": seg_a + ".pcap",
                    "windows_in_segment_a": len(va)},
        "segment_a_pcap_to_vector": {"max_abs_diff": diff_a, "pass": diff_a <= tol["tolerance_vector"]},
        "segment_b_vector_to_scaled": {"max_abs_diff_ws_vs_pi": diff_b,
                                       "pass": diff_b <= tol["tolerance_scaled"]},
        "segment_c_scaled_to_logits": {"max_abs_diff_torch_vs_pi": diff_c,
                                       "max_abs_diff_numpy_local_vs_pi": diff_c_np,
                                       "argmax_agreement": agree,
                                       "pass": diff_c <= tol["tolerance_logits"] and agree == 1.0},
        "end_to_end_max_abs_diff_logits": diff_c, "end_to_end_argmax_agreement": agree,
        "l0_pass": ok,
        "pi_stdout_tail": pi_out.strip().splitlines()[-3:],
        "pending": "Online (live-capture) inference benchmark is a separate stage.",
    }
    C.save_json(os.path.join(C.RESULTS, "l0_m2_equivalence.json"), report)
    print(f"[l0_m2] a={diff_a:.3g} b={diff_b:.3g} c={diff_c:.3g} "
          f"argmax_agree={agree:.3f} PASS={ok}")
    return report


if __name__ == "__main__":
    main()
