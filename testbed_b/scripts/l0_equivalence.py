#!/usr/bin/env python3
"""L0 equivalence over the WHOLE chain pcap -> vector -> logits.

Training side: pcap_features.py + sklearn StandardScaler + torch LightCNN1D.
Device side  : the SAME pcap_features.py + numpy scaler + edge_infer.py,
               executed on the Raspberry Pi (numpy 2.2.4, no torch).

The fixture is a fixed-seed randomly initialised LightCNN1D(32, 5); it is an
equivalence jig, NOT M2, and produces no detection-performance conclusion.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(C_ROOT := os.path.join(
    os.path.dirname(__file__), "..", ".."), "code")))
import tb_common as C       # noqa: E402
import pcap_features as PF  # noqa: E402
import edge_infer as EI     # noqa: E402
from model import LightCNN1D  # noqa: E402  (iot-ids-paper/code/model.py)

UP = "/home/lk/testbed_b"
FEAT_DIR = os.path.join(C.ROOT, "data", "features")


def export_fixture(cfg, path):
    torch.manual_seed(cfg["l0"]["fixture_seed"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = LightCNN1D(32, cfg["l0"]["fixture_classes"]).to(dev).eval()
    conv_idx, bn_idx = (0, 4, 8), (1, 5, 9)
    d = {}
    for i, (ci, bi) in enumerate(zip(conv_idx, bn_idx)):
        conv, bn = m.conv[ci], m.conv[bi]
        d[f"c{i}_w"] = conv.weight.detach().cpu().numpy().astype(np.float32)
        d[f"c{i}_b"] = conv.bias.detach().cpu().numpy().astype(np.float32)
        for key, val in (("g", bn.weight), ("b", bn.bias),
                         ("m", bn.running_mean), ("v", bn.running_var)):
            d[f"bn{i}_{key}"] = val.detach().cpu().numpy().astype(np.float32)
        d[f"bn{i}_eps"] = np.array(float(bn.eps), dtype=np.float32)
    d["fc1_w"] = m.fc[1].weight.detach().cpu().numpy().astype(np.float32)
    d["fc1_b"] = m.fc[1].bias.detach().cpu().numpy().astype(np.float32)
    d["fc2_w"] = m.fc[-1].weight.detach().cpu().numpy().astype(np.float32)
    d["fc2_b"] = m.fc[-1].bias.detach().cpu().numpy().astype(np.float32)
    d["meta_n_conv"] = np.array(3)
    d["meta_kernel_size"] = np.array(3)
    d["meta_n_features"] = np.array(32)
    d["meta_n_classes"] = np.array(cfg["l0"]["fixture_classes"])
    d["meta_torch_device_for_init"] = np.array(dev)
    d["meta_seed"] = np.array(cfg["l0"]["fixture_seed"])
    np.savez(path, **d)
    return m, d


def torch_from_fixture(d):
    m = LightCNN1D(32, int(d["meta_n_classes"])).eval()
    with torch.no_grad():
        for i, (ci, bi) in enumerate(zip((0, 4, 8), (1, 5, 9))):
            m.conv[ci].weight.copy_(torch.from_numpy(d[f"c{i}_w"]))
            m.conv[ci].bias.copy_(torch.from_numpy(d[f"c{i}_b"]))
            bn = m.conv[bi]
            bn.weight.copy_(torch.from_numpy(d[f"bn{i}_g"]))
            bn.bias.copy_(torch.from_numpy(d[f"bn{i}_b"]))
            bn.running_mean.copy_(torch.from_numpy(d[f"bn{i}_m"]))
            bn.running_var.copy_(torch.from_numpy(d[f"bn{i}_v"]))
            bn.eps = float(d[f"bn{i}_eps"])
        m.fc[1].weight.copy_(torch.from_numpy(d["fc1_w"]))
        m.fc[1].bias.copy_(torch.from_numpy(d["fc1_b"]))
        m.fc[-1].weight.copy_(torch.from_numpy(d["fc2_w"]))
        m.fc[-1].bias.copy_(torch.from_numpy(d["fc2_b"]))
    return m


def pick_vectors(cfg, schema, n=24):
    """Raw (unscaled) 32-dim vectors from real captured pcaps, spread over classes."""
    with open(os.path.join(C.RESULTS, "capture_manifest.json"), "r", encoding="utf-8") as fh:
        man = json.load(fh)
    # v2 fix: v1 took 2 windows from the first 12 sessions (only 2/5 classes ended up
    # covered). Now stride across all 50 sessions (manifest is sorted by label, so a
    # uniform stride covers all 5 classes) and take the middle window of each session.
    sess = man["sessions"]
    n_use = min(n, len(sess))
    picked, seen = [], set()
    for k in range(n_use):
        si = (k * len(sess)) // n_use
        if si not in seen:
            seen.add(si)
            picked.append(sess[si])
    vecs, src = [], []
    for s in picked:
        ws = PF.extract_windows(os.path.join(C.ROOT, s["pcap"]), schema, s["id"])
        if not ws:
            continue
        w = ws[len(ws) // 2]
        vecs.append([float(x) for x in w["features"]])
        src.append({"session": s["id"], "window_start": w["window_start"]})
    return np.array(vecs, dtype=np.float32), src


def main():
    cfg = C.load_config()
    schema = PF.load_schema(os.path.join(C.ROOT, "feature_schema.json"))
    fx = os.path.join(FEAT_DIR, "l0_fixture.npz")
    _, d = export_fixture(cfg, fx)
    X, src = pick_vectors(cfg, schema)
    vp = os.path.join(FEAT_DIR, "l0_vectors.json")
    with open(vp, "w", encoding="utf-8") as fh:
        json.dump({"vectors": X.tolist(), "source": src}, fh)

    # training-side references
    local_scaled = EI.scale_vectors(X, schema)
    layers, head, meta = EI.load_weights(fx)
    local_np_logits = np.stack([EI.forward(v, layers, head) for v in local_scaled])
    tm = torch_from_fixture(d)
    with torch.no_grad():
        torch_logits = tm(torch.from_numpy(local_scaled).reshape(-1, 1, 32)).numpy()

    # device side: upload fixture / vectors / extractor / inferrer, run same code
    for local, remote in [
        (fx, f"{UP}/scripts/l0_fixture.npz"),
        (vp, f"{UP}/scripts/l0_vectors.json"),
        (os.path.join(C.ROOT, "scripts", "pcap_features.py"), f"{UP}/scripts/pcap_features.py"),
        (os.path.join(C.ROOT, "scripts", "edge_infer.py"), f"{UP}/scripts/edge_infer.py"),
        (os.path.join(C.ROOT, "feature_schema.json"), f"{UP}/scripts/feature_schema.json"),
    ]:
        C.pi_file(cfg, remote, local, "put")

    with open(os.path.join(C.RESULTS, "capture_manifest.json"), "r", encoding="utf-8") as fh:
        man = json.load(fh)
    seg_a_session = man["sessions"][0]["id"]
    pi_out = C.pi(cfg, f"""
set -e
cd {UP}
python3 scripts/pcap_features.py --pcap pcap/{seg_a_session}.pcap \\
    --schema scripts/feature_schema.json --out results/pi_pcap_windows.json
python3 scripts/edge_infer.py --weights scripts/l0_fixture.npz \\
    --vectors scripts/l0_vectors.json --schema scripts/feature_schema.json \\
    --out results/pi_logits.json
echo PI_L0_DONE
""", timeout=300)
    with open(os.path.join(C.LOGS, "l0_pi.log"), "w", encoding="utf-8") as fh:
        fh.write(pi_out)
    for rp, lp in [(f"{UP}/results/pi_pcap_windows.json", os.path.join(C.RESULTS, "pi_pcap_windows.json")),
                   (f"{UP}/results/pi_logits.json", os.path.join(C.RESULTS, "pi_logits.json"))]:
        C.pi_file(cfg, rp, lp, "get")

    with open(os.path.join(C.RESULTS, "pi_pcap_windows.json"), "r", encoding="utf-8") as fh:
        pi_ws = json.load(fh)["windows"]
    with open(os.path.join(C.RESULTS, "pi_logits.json"), "r", encoding="utf-8") as fh:
        pi = json.load(fh)
    pi_logits = np.array(pi["logits"], dtype=np.float32)
    pi_scaled = np.array(pi["scaled_vectors"], dtype=np.float32)

    # segment (a): pcap -> vector, same pcap read on workstation and on Pi
    local_ws = PF.extract_windows(os.path.join(C.ROOT, "data", "pcap", seg_a_session + ".pcap"),
                                  schema, seg_a_session)
    assert len(local_ws) == len(pi_ws), "pcap window count differs between sides"
    va = np.array([w["features"] for w in local_ws], dtype=np.float32)
    vp_ = np.array([w["features"] for w in pi_ws], dtype=np.float32)
    diff_a = float(np.abs(va - vp_).max()) if len(va) else 0.0

    # segment (b): vector -> scaled vector; also verify against sklearn's transform
    from sklearn.preprocessing import StandardScaler
    # replicate scaler exactly from schema params
    sc = StandardScaler()
    sc.mean_ = np.array(schema["scaler"]["mean"], dtype=np.float64)
    sc.scale_ = np.array(schema["scaler"]["scale"], dtype=np.float64)
    sc.var_ = sc.scale_ ** 2
    sc.n_features_in_ = 32
    sk_scaled = sc.transform(X.astype(np.float64)).astype(np.float32)
    diff_b = float(np.abs(local_scaled - pi_scaled).max())
    diff_b_skl = float(np.abs(sk_scaled - local_scaled).max())

    # segment (c): scaled vector -> logits
    diff_c = float(np.abs(torch_logits - pi_logits).max())
    diff_c_np = float(np.abs(local_np_logits - pi_logits).max())
    agree = float((torch_logits.argmax(1) == pi_logits.argmax(1)).mean())

    tol = cfg["l0"]
    report = {
        "stage": "l0", "timestamp": C.now(),
        "scope": "pcap -> vector -> scaler -> logits (whole chain, not just vector -> logits)",
        "fixture": {"path": "data/features/l0_fixture.npz", "seed": tol["fixture_seed"],
                    "n_features": 32, "n_classes": tol["fixture_classes"],
                    "note": "fixed-seed random LightCNN1D used only as an equivalence jig; NOT M2"},
        "vectors": {"n": int(len(X)), "source": "real captured pcaps",
                    "pcap_for_segment_a": seg_a_session + ".pcap",
                    "windows_in_segment_a": len(va)},
        "training_side": "pcap_features.py + sklearn StandardScaler + torch LightCNN1D.eval()",
        "device_side": "same pcap_features.py + numpy scaler + edge_infer.py on Pi (numpy 2.2.4, no torch)",
        "segment_a_pcap_to_vector": {"max_abs_diff": diff_a,
                                     "tolerance": tol["tolerance_vector"],
                                     "pass": diff_a <= tol["tolerance_vector"]},
        "segment_b_vector_to_scaled": {"max_abs_diff_ws_vs_pi": diff_b,
                                       "max_abs_diff_ws_vs_sklearn": diff_b_skl,
                                       "tolerance": tol["tolerance_scaled"],
                                       "pass": max(diff_b, diff_b_skl) <= tol["tolerance_scaled"]},
        "segment_c_scaled_to_logits": {"max_abs_diff_torch_vs_pi": diff_c,
                                       "max_abs_diff_numpy_local_vs_pi": diff_c_np,
                                       "argmax_agreement": agree,
                                       "tolerance": tol["tolerance_logits"],
                                       "pass": diff_c <= tol["tolerance_logits"] and agree == 1.0},
        "end_to_end_max_abs_diff_logits": diff_c,
        "end_to_end_argmax_agreement": agree,
        "l0_pass": (diff_a <= tol["tolerance_vector"]
                    and max(diff_b, diff_b_skl) <= tol["tolerance_scaled"]
                    and diff_c <= tol["tolerance_logits"] and agree == 1.0),
        "pi_stdout_tail": pi_out.strip().splitlines()[-3:],
        "pending": "M2 training and Pi online inference benchmark are out of this stage's scope.",
    }
    C.save_json(os.path.join(C.RESULTS, "l0_equivalence.json"), report)
    print(f"[l0] a={diff_a:.3g} b={diff_b:.3g} c={diff_c:.3g} "
          f"argmax_agree={agree:.3f} PASS={report['l0_pass']}")
    return report


if __name__ == "__main__":
    main()
