#!/usr/bin/env python3
"""Device-side numpy reference forward pass (no torch / onnxruntime / shap).

Structurally identical to LightCNN1D in eval mode:
  Conv1d(k=3,pad=1) -> BatchNorm1d -> ReLU -> MaxPool1d(2)   x3
  -> Flatten -> Linear(->128) -> ReLU -> [Dropout: identity in eval] -> Linear(->C)

Weights come from a plain .npz fixture exported by l0_equivalence.py.

    python edge_infer.py --weights l0_fixture.npz --vectors vectors.json \
        --schema feature_schema.json --out logits.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def load_weights(path):
    d = np.load(path, allow_pickle=False)
    meta = {k: (d[k].item() if d[k].ndim == 0 else d[k].tolist()) for k in d.files
            if k.startswith("meta_")}
    layers = []
    n = int(meta["meta_n_conv"])
    for i in range(n):
        layers.append({
            "w": d[f"c{i}_w"].astype(np.float32), "b": d[f"c{i}_b"].astype(np.float32),
            "g": d[f"bn{i}_g"].astype(np.float32), "bb": d[f"bn{i}_b"].astype(np.float32),
            "m": d[f"bn{i}_m"].astype(np.float32), "v": d[f"bn{i}_v"].astype(np.float32),
            "eps": float(d[f"bn{i}_eps"]),
        })
    head = {"fc1_w": d["fc1_w"].astype(np.float32), "fc1_b": d["fc1_b"].astype(np.float32),
            "fc2_w": d["fc2_w"].astype(np.float32), "fc2_b": d["fc2_b"].astype(np.float32),
            "kernel_size": int(meta["meta_kernel_size"])}
    return layers, head, meta


def scale_vectors(X, schema):
    p = schema["scaler"]
    if p["mean"] is None or p["scale"] is None:
        raise RuntimeError("schema scaler params not fitted; run build_dataset first")
    return ((X - np.array(p["mean"], dtype=np.float32)) /
            np.array(p["scale"], dtype=np.float32)).astype(np.float32)


def forward(x, layers, head):
    """x: (n_features,) float32 -> logits (n_classes,) float32."""
    h = np.asarray(x, dtype=np.float32).reshape(1, -1)
    k = head["kernel_size"]
    pad = k // 2
    for L in layers:
        hp = np.pad(h, ((0, 0), (pad, pad)))
        win = sliding_window_view(hp, k, axis=1).transpose(0, 2, 1)  # (C_in, k, L_out)
        h = np.einsum("ock,ckl->ol", L["w"], win, optimize=True) + L["b"][:, None]
        h = (h - L["m"][:, None]) / np.sqrt(L["v"][:, None] + L["eps"]) \
            * L["g"][:, None] + L["bb"][:, None]
        h = np.maximum(h, 0.0)
        if h.shape[1] % 2:
            h = h[:, :h.shape[1] - 1]
        h = h.reshape(h.shape[0], h.shape[1] // 2, 2).max(axis=2)
    f = h.reshape(-1)
    f = np.maximum(head["fc1_w"] @ f + head["fc1_b"], 0.0)
    return head["fc2_w"] @ f + head["fc2_b"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--vectors", required=True, help='JSON: {"vectors": [[32 floats], ...]}')
    ap.add_argument("--schema", default="")
    ap.add_argument("--already-scaled", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.vectors, "r", encoding="utf-8") as fh:
        X = np.array(json.load(fh)["vectors"], dtype=np.float32)
    layers, head, meta = load_weights(a.weights)
    assert X.shape[1] == int(meta["meta_n_features"]), "vector dim != fixture input dim"
    scaled = X
    if not a.already_scaled:
        if not a.schema:
            ap.error("--schema required unless --already-scaled")
        with open(a.schema, "r", encoding="utf-8") as fh:
            scaled = scale_vectors(X, json.load(fh))
    logits = np.stack([forward(v, layers, head) for v in scaled])
    out = {"weights": os.path.basename(a.weights), "n": int(len(logits)),
           "scaled_vectors": scaled.tolist(), "logits": logits.tolist(),
           "argmax": logits.argmax(axis=1).tolist(),
           "meta": {k: (v.item() if hasattr(v, "item") else v) for k, v in meta.items()}}
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print(f"EDGE_INFER_DONE n={len(logits)} dim={X.shape[1]} classes={logits.shape[1]}")


if __name__ == "__main__":
    main()
