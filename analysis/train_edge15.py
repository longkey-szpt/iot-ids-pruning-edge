#!/usr/bin/env python3
"""15-attack-type Edge-IIoTset breakdown (replaces the v7 14-class supplementary Table S1).

Uses the canonical v8 Edge split (dedup + train-only preprocessing) with the 15 fine-grained
attack-type labels stored alongside the macro labels (y_type_*). Trains, on seed 42:
  - full CNN, balanced CE, lr 1e-3, 60 epochs (protocol A)
  - L1-pruned r=0.5 of A + plain-CE FT, lr 1e-4, 60 epochs (protocol C1)
and reports per-type precision / recall / F1 / support plus 15-class macro-F1 and accuracy.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))
from model import LightCNN1D  # noqa: E402
from prune import prune_model  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def fit(model, X, y, loss, lr, epochs=60, bs=4096, seed=42, wbal=None):
    torch.manual_seed(seed)
    crit = nn.CrossEntropyLoss(weight=wbal if loss == "balanced" else None)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=gen, device=DEV)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            crit(model(X[idx].unsqueeze(1)), y[idx]).backward()
            opt.step()
    model.eval()
    return model


def predict(model, X, n_c):
    if not torch.is_tensor(X):
        X = torch.from_numpy(np.asarray(X)).to(DEV)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            out.append(model(X[i:i + 4096].unsqueeze(1)))
    p = torch.cat(out).cpu().numpy()
    return p.argmax(1), p


def report(name, y, pred, names):
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(len(names))), zero_division=0)
    return {"model": name, "acc": float(accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, pred, average="weighted")),
            "per_type": {names[i]: {"support": int(s[i]), "P": float(p[i]), "R": float(r[i]), "F1": float(f[i])}
                         for i in range(len(names))}}


def main():
    t0 = time.time()
    d = np.load(os.path.join(HERE, "data", "edge_v8.npz"), allow_pickle=True)
    names = [str(x) for x in d["type_names"]]
    n_c = len(names)
    Xtr = torch.from_numpy(d["X_fit"]).to(DEV); ytr = torch.from_numpy(d["y_type_fit"]).to(DEV)
    Xva = torch.from_numpy(d["X_val"]).to(DEV); yva = torch.from_numpy(d["y_type_val"]).to(DEV)
    Xte = d["X_test"]; yte = d["y_type_test"]
    n_f = Xtr.shape[1]
    cnt = np.bincount(d["y_type_fit"], minlength=n_c).astype(np.float64)
    w = np.where(cnt > 0, len(ytr) / (n_c * np.maximum(cnt, 1)), 0.0)
    wbal = torch.tensor(w, dtype=torch.float32, device=DEV)

    full = LightCNN1D(n_f, n_c, channels=(32, 64, 128)).to(DEV)
    fit(full, Xtr, ytr, "balanced", 1e-3, seed=42, wbal=wbal)
    predA, _ = predict(full, Xte, n_c)
    out = {"n_test": int(len(yte)), "classes": names, "models": {}}
    out["models"]["A_full_balanced"] = report("A", yte, predA, names)
    print("A 15-class acc %.4f macroF1 %.4f" % (out["models"]["A_full_balanced"]["acc"], out["models"]["A_full_balanced"]["macro_f1"]), flush=True)

    pr = prune_model(full, ratio=0.5, min_channels=8).to(DEV)
    fit(pr, Xtr, ytr, "plain", 1e-4, seed=42 + 1000)
    predC, _ = predict(pr, Xte, n_c)
    out["models"]["C1_l1pruned_ft_plain"] = report("C1", yte, predC, names)
    print("C1 15-class acc %.4f macroF1 %.4f" % (out["models"]["C1_l1pruned_ft_plain"]["acc"], out["models"]["C1_l1pruned_ft_plain"]["macro_f1"]), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(HERE, "results", "edge_type15.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
