#!/usr/bin/env python3
"""v8 controlled public-benchmark experiments on the canonical (normalized) protocol.

All preprocessing objects were fitted on the fit split only (v8/prep_public.py).
Splits: fit/val/test = 68/12/20 (Edge: stratified rows; TON: endpoint-tuple groups);
val is used only for checkpoint selection / early stopping on unweighted validation
cross-entropy; test is evaluated once per configuration.

Groups (5 seeds: 42, 123, 777, 2024, 2025). Every trained group runs <=60 epochs with
early stopping (patience 10 on validation CE), best state = lowest validation CE:
  A   full CNN (32,64,128), balanced CE, lr 1e-3 (parent)
  B1  A + fine-tune, plain CE, lr 1e-4
  B2  A + fine-tune, balanced CE, lr 1e-4
  C1  L1 channel pruning r=0.5 of A (kept 16,32,64) + fine-tune, plain CE, lr 1e-4
  C2  L1 pruning r=0.5 of A + fine-tune, balanced CE, lr 1e-4
  R1  random channel pruning r=0.5 of A (same kept counts) + fine-tune, plain CE, lr 1e-4
  E_bal  same-capacity CNN (16,32,64) from scratch, balanced CE, lr 1e-3
  E_plain same-capacity CNN from scratch, plain CE, lr 1e-3
Baselines (seed 42): LogisticRegression, RandomForest, XGBoost, MLP.
Feature-order control (seed 42): reversed + 3 random permutations of columns.

Usage: python train_public.py --dataset edge --stages baselines,ablation,order
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from model import LightCNN1D  # noqa: E402
from prune import prune_model  # noqa: E402

OUT = os.path.join(HERE, "results")
PRED = os.path.join(OUT, "preds")
MODELS = os.path.join(HERE, "models")
os.makedirs(PRED, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = [42, 123, 777, 2024, 2025]
FIXED = os.environ.get("V8_FIXED", "1") == "1"
TAG = os.environ.get("V8_TAG", "")  # optional run tag appended to result / model / pred file names  # protocol: fixed 60-epoch budget, final state (no early stopping / selection)


def get_data(ds):
    d = np.load(os.path.join(HERE, "data", f"{ds}_v8.npz"), allow_pickle=True)
    return d


def metrics_from_pred(y, pred, proba=None, n_classes=6):
    m = {"acc": float(accuracy_score(y, pred)),
         "f1": float(f1_score(y, pred, average="macro")),
         "prec": float(precision_score(y, pred, average="macro", zero_division=0)),
         "rec": float(recall_score(y, pred, average="macro", zero_division=0)), "n": int(len(y))}
    if proba is not None:
        yb = label_binarize(y, classes=list(range(n_classes)))
        m["auc"] = float(roc_auc_score(yb, proba, average="macro", multi_class="ovr"))
    # per-class
    pc = {}
    for c in range(n_classes):
        tp = int(((pred == c) & (y == c)).sum()); fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        pc[c] = {"support": int((y == c).sum()), "P": round(pr, 4), "R": round(rc, 4),
                 "F1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}
    m["per_class"] = pc
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    m["confusion"] = cm.tolist()
    return m


class Trainer:
    def __init__(self, ds, seed):
        d = get_data(ds)
        self.ds = ds
        self.names = [str(c) for c in d["macro_names"]]
        self.n_f = d["X_fit"].shape[1]
        self.n_c = len(self.names)
        self.seed = seed
        self.X_fit = torch.from_numpy(d["X_fit"]).to(DEV)
        self.y_fit = torch.from_numpy(d["y_fit"]).to(DEV)
        self.X_val = torch.from_numpy(d["X_val"]).to(DEV)
        self.y_val = d["y_val"]
        self.X_test = torch.from_numpy(d["X_test"]).to(DEV)
        self.y_test = d["y_test"]
        self.w_bal = torch.tensor(compute_class_weight("balanced", classes=np.unique(d["y_fit"]), y=d["y_fit"]),
                                  dtype=torch.float32, device=DEV)
        self.X_val_np = d["X_val"]

    @torch.no_grad()
    def predict_logits(self, model, X, bs=4096):
        model.eval()
        out = []
        for i in range(0, len(X), bs):
            out.append(model(X[i:i + bs].unsqueeze(1)))
        return torch.cat(out).cpu().numpy()

    def fit(self, channels=(32, 64, 128), loss="balanced", lr=1e-3, epochs=60, bs=4096,
            patience=10, seed=42, init_state=None, select_val=True, fixed_epochs=False,
            label="run"):
        torch.manual_seed(seed)
        model = LightCNN1D(self.n_f, self.n_c, channels=channels).to(DEV)
        if init_state is not None:
            model.load_state_dict(init_state)
        crit = nn.CrossEntropyLoss(weight=self.w_bal if loss == "balanced" else None)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        gen = torch.Generator(device=DEV).manual_seed(seed)
        y_val_t = torch.as_tensor(self.y_val, dtype=torch.long, device=DEV)
        best = {"f1": -1.0, "vl": float("inf"), "state": None, "epoch": 0, "patience": 0,
                "hist": [], "hist_vl": []}
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(self.X_fit), generator=gen, device=DEV)
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                out = model(self.X_fit[idx].unsqueeze(1))
                lossv = crit(out, self.y_fit[idx])
                lossv.backward()
                opt.step()
            if select_val or ep == epochs - 1:
                # selection / early-stopping criterion: unweighted validation cross-entropy
                # (a smooth proper scoring rule); val macro-F1 is recorded for diagnostics only.
                with torch.no_grad():
                    model.eval()
                    vlog = torch.cat([model(self.X_val[i:i + 4096].unsqueeze(1)) for i in range(0, len(self.X_val), 4096)])
                    vl = float(nn.functional.cross_entropy(vlog, y_val_t).item())
                    f1v = float(f1_score(self.y_val, vlog.argmax(1).cpu().numpy(), average="macro", zero_division=0))
                best["hist"].append(round(f1v, 4))
                best["hist_vl"].append(round(vl, 5))
                if vl < best["vl"] - 1e-4 or best["state"] is None:
                    best.update({"f1": f1v, "vl": vl, "epoch": ep + 1, "patience": 0,
                                 "state": {k: v.detach().clone() for k, v in model.state_dict().items()}})
                else:
                    best["patience"] += 1
                    if (not fixed_epochs) and best["patience"] >= patience:
                        break
        # fine-tune groups: keep the state after the last epoch (fixed budget, no selection)
        if select_val and not fixed_epochs and best["state"] is not None:
            model.load_state_dict(best["state"])
        elif fixed_epochs:
            best["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best["epoch"] = ep + 1
        model.eval()
        best["seconds"] = round(time.time() - t0, 1)
        best["epochs_run"] = ep + 1
        best["model"] = model
        return model, {k: v for k, v in best.items() if k not in ("model", "state")}

    def evaluate(self, model, tag, group, seed, save_model=True, extra=None):
        t0 = time.time()
        logits = self.predict_logits(model, self.X_test)
        proba = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        pred = logits.argmax(1)
        sec = time.time() - t0
        m = metrics_from_pred(self.y_test, pred, proba, self.n_c)
        rec = {"group": group, "seed": seed, "tag": tag, "metrics": m,
               "params": int(model.count_parameters()) if isinstance(model, LightCNN1D) else None,
               "flops": int(model.count_flops()) if isinstance(model, LightCNN1D) else None,
               "eval_seconds": round(sec, 1), "extra": extra or {}}
        np.savez(os.path.join(PRED, f"{self.ds}_{group}_s{seed}{TAG}.npz"),
                 y_test=self.y_test, pred=pred.astype(np.int64), logits=logits.astype(np.float32))
        if save_model and isinstance(model, LightCNN1D):
            torch.save(model.state_dict(), os.path.join(MODELS, f"{self.ds}_{group}_s{seed}{TAG}.pt"))
        return rec

    def run_group(self, group, parent_state=None):
        s = self.seed
        if group == "A":
            m, info = self.fit(seed=s, loss="balanced", lr=1e-3, epochs=60, patience=10, fixed_epochs=FIXED)
            return self.evaluate(m, "full_balanced", group, s,
                                 extra={"train": info, "desc": "full, balanced CE, lr 1e-3, 60ep fixed budget, final state"})
        if group == "F":
            m, info = self.fit(seed=s, loss="plain", lr=1e-3, epochs=60, patience=10, fixed_epochs=FIXED)
            return self.evaluate(m, "full_plain", group, s,
                                 extra={"train": info, "desc": "full, plain CE, lr 1e-3, 60ep from scratch"})
        if group == "B1":
            m, info = self.fit(seed=s + 1000, loss="plain", lr=1e-4, epochs=60, patience=10,
                               init_state=parent_state, select_val=True, fixed_epochs=FIXED)
            return self.evaluate(m, "full_ft_plain", group, s,
                                 extra={"train": info, "desc": "full (A) + FT plain CE, lr 1e-4, 60ep fixed budget, final state"})
        if group == "B2":
            m, info = self.fit(seed=s + 1000, loss="balanced", lr=1e-4, epochs=60, patience=10,
                               init_state=parent_state, select_val=True, fixed_epochs=FIXED)
            return self.evaluate(m, "full_ft_balanced", group, s,
                                 extra={"train": info, "desc": "full (A) + FT balanced CE, lr 1e-4, 60ep fixed budget, final state"})
        if group in ("C1", "C2"):
            full = LightCNN1D(self.n_f, self.n_c, channels=(32, 64, 128)).to(DEV)
            full.load_state_dict(parent_state)
            pr = prune_model(full, ratio=0.5, min_channels=8).to(DEV)
            loss = "plain" if group == "C1" else "balanced"
            m, info = self.fit(seed=s + 1000, loss=loss, lr=1e-4, epochs=60, patience=10,
                               init_state=pr.state_dict(), select_val=True,
                               channels=(16, 32, 64), fixed_epochs=FIXED)
            m0 = prune_model(full, ratio=0.5, min_channels=8)
            return self.evaluate(m, f"l1pruned_ft_{loss}", group, s,
                                 extra={"train": info, "desc": f"L1 r=0.5 of A + FT {loss} CE, lr 1e-4, 60ep fixed budget, final state",
                                        "channels": [16, 32, 64]})
        if group == "R1":
            torch.manual_seed(s + 7)
            full = LightCNN1D(self.n_f, self.n_c, channels=(32, 64, 128)).to(DEV)
            full.load_state_dict(parent_state)
            pr = random_prune(full, ratio=0.5, min_channels=8, seed=s + 7).to(DEV)
            m, info = self.fit(seed=s + 1000, loss="plain", lr=1e-4, epochs=60, patience=10,
                               init_state=pr.state_dict(), select_val=True, channels=(16, 32, 64), fixed_epochs=FIXED)
            return self.evaluate(m, "randpruned_ft_plain", group, s,
                                 extra={"train": info, "desc": "random channel r=0.5 of A + FT plain CE, lr 1e-4, 60ep fixed budget, final state",
                                        "channels": [16, 32, 64]})
        if group in ("E_bal", "E_plain"):
            loss = "balanced" if group == "E_bal" else "plain"
            m, info = self.fit(seed=s, loss=loss, lr=1e-3, epochs=60, patience=10, channels=(16, 32, 64), fixed_epochs=FIXED)
            return self.evaluate(m, f"small_scratch_{loss}", group, s,
                                 extra={"train": info, "desc": f"same-capacity (16,32,64) scratch, {loss} CE, lr 1e-3, 60ep fixed budget",
                                        "channels": [16, 32, 64]})
        raise ValueError(group)


def random_prune(model, ratio=0.5, min_channels=8, seed=0):
    """Random channel pruning with the same kept counts as L1 pruning."""
    import copy
    g = torch.Generator().manual_seed(seed)
    pruned = copy.deepcopy(model)
    conv_idxs = [i for i, m in enumerate(pruned.conv) if isinstance(m, nn.Conv1d)]
    bn_idxs = [i for i, m in enumerate(pruned.conv) if isinstance(m, nn.BatchNorm1d)]
    keep_idx_per_layer = []
    for ci in range(len(conv_idxs)):
        conv = pruned.conv[conv_idxs[ci]]; bn = pruned.conv[bn_idxs[ci]]
        keep = max(int(conv.out_channels * (1 - ratio)), min_channels)
        idx = torch.randperm(conv.out_channels, generator=g)[:keep].sort().values
        keep_idx_per_layer.append(idx)
        new_conv = nn.Conv1d(conv.in_channels, keep, conv.kernel_size[0], stride=conv.stride[0],
                             padding=conv.padding[0], dilation=conv.dilation[0], bias=conv.bias is not None)
        new_conv.weight.data = conv.weight.data[idx].clone()
        if conv.bias is not None:
            new_conv.bias.data = conv.bias.data[idx].clone()
        pruned.conv[conv_idxs[ci]] = new_conv
        new_bn = nn.BatchNorm1d(keep)
        new_bn.weight.data = bn.weight.data[idx].clone(); new_bn.bias.data = bn.bias.data[idx].clone()
        new_bn.running_mean.data = bn.running_mean.data[idx].clone()
        new_bn.running_var.data = bn.running_var.data[idx].clone()
        pruned.conv[bn_idxs[ci]] = new_bn
        if ci + 1 < len(conv_idxs):
            nxt = pruned.conv[conv_idxs[ci + 1]]
            nxt.weight.data = nxt.weight.data[:, idx, :].clone(); nxt.in_channels = keep
    idx_last = keep_idx_per_layer[-1]
    old_last_ch = model.conv[conv_idxs[-1]].out_channels
    seq_len = model._flattened // old_last_ch
    fc0 = pruned.fc[1]
    w = fc0.weight.data.view(fc0.out_features, old_last_ch, seq_len)
    new_flat = int(idx_last.numel()) * seq_len
    new_fc0 = nn.Linear(new_flat, fc0.out_features)
    new_fc0.weight.data = w[:, idx_last, :].reshape(fc0.out_features, new_flat).clone()
    new_fc0.bias.data = fc0.bias.data.clone()
    pruned.fc[1] = new_fc0
    pruned._flattened = new_flat
    return pruned


def load_json(p):
    if os.path.isfile(p):
        return json.load(open(p, encoding="utf-8"))
    return {}


def save_json(p, obj):
    tmp = p + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["edge", "ton", "ton_rs"])
    ap.add_argument("--stages", default="baselines,ablation,order")
    ap.add_argument("--groups", default="A,F,B1,B2,C1,C2,R1,E_bal,E_plain")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--order_seed", type=int, default=42)
    a = ap.parse_args()
    ds = a.dataset
    stages = a.stages.split(",")
    groups = a.groups.split(",")
    seeds = [int(x) for x in a.seeds.split(",")]
    res_path = os.path.join(OUT, f"public_{ds}{TAG}.json")
    res = load_json(res_path)
    res.setdefault("dataset", ds)
    res.setdefault("seeds", seeds)
    res.setdefault("groups", {})
    res.setdefault("baselines", {})
    res.setdefault("order_control", {})
    d = get_data(ds)
    names = [str(c) for c in d["macro_names"]]
    res["class_names"] = names
    res["split"] = {"fit": int(len(d["y_fit"])), "val": int(len(d["y_val"])), "test": int(len(d["y_test"])),
                    "fit_per_class": np.bincount(d["y_fit"]).tolist(),
                    "val_per_class": np.bincount(d["y_val"]).tolist(),
                    "test_per_class": np.bincount(d["y_test"]).tolist()}

    if "ablation" in stages:
        for seed in seeds:
            tr = Trainer(ds, seed)
            pstate = None
            for g in groups:
                key = f"{g}"
                res["groups"].setdefault(g, {})
                if str(seed) in res["groups"][g]:
                    if g == "A":
                        pstate = torch.load(os.path.join(MODELS, f"{ds}_A_s{seed}{TAG}.pt"), map_location=DEV)
                    continue
                if g in ("B1", "B2", "C1", "C2", "R1") and pstate is None:
                    pstate = torch.load(os.path.join(MODELS, f"{ds}_A_s{seed}{TAG}.pt"), map_location=DEV)
                rec = tr.run_group(g, parent_state=pstate)
                if g == "A":
                    pstate = tr.fit(seed=seed, loss="balanced", lr=1e-3, epochs=60, patience=10)[0].state_dict() \
                        if False else torch.load(os.path.join(MODELS, f"{ds}_A_s{seed}{TAG}.pt"), map_location=DEV)
                res["groups"][g][str(seed)] = rec
                save_json(res_path, res)
                print(f"[{ds} {g} s{seed}] F1={rec['metrics']['f1']:.4f} acc={rec['metrics']['acc']:.4f} "
                      f"params={rec['params']} time={rec['extra']['train']['seconds']}s", flush=True)
                # free GPU
                torch.cuda.empty_cache()

    if "baselines" in stages:
        d_x = np.load(os.path.join(HERE, "data", f"{ds}_v8.npz"), allow_pickle=True)
        Xtr, ytr = d_x["X_fit"], d_x["y_fit"]
        Xte, yte = d_x["X_test"], d_x["y_test"]
        Xva, yva = d_x["X_val"], d_x["y_val"]
        n_c = len(names)
        # LR
        if "LogReg" not in res["baselines"]:
            t0 = time.time()
            lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
            proba = lr.predict_proba(Xte)
            m = metrics_from_pred(yte, proba.argmax(1), proba, n_c)
            res["baselines"]["LogReg"] = {"metrics": m, "fit_seconds": round(time.time() - t0, 1),
                                          "params": int(lr.coef_.size + lr.intercept_.size)}
            np.savez(os.path.join(PRED, f"{ds}_LogReg_s42.npz"), y_test=yte, pred=proba.argmax(1).astype(np.int64),
                     logits=proba.astype(np.float32))
            save_json(res_path, res); print(f"[{ds} LR] F1={m['f1']:.4f}", flush=True)
            del lr, proba
        # RF
        if "RandomForest" not in res["baselines"]:
            t0 = time.time()
            rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=18).fit(Xtr, ytr)
            proba = rf.predict_proba(Xte)
            m = metrics_from_pred(yte, proba.argmax(1), proba, n_c)
            res["baselines"]["RandomForest"] = {"metrics": m, "fit_seconds": round(time.time() - t0, 1),
                                                "n_estimators": 200, "max_depth": None}
            np.savez(os.path.join(PRED, f"{ds}_RandomForest_s42.npz"), y_test=yte, pred=proba.argmax(1).astype(np.int64),
                     logits=proba.astype(np.float32))
            save_json(res_path, res); print(f"[{ds} RF] F1={m['f1']:.4f}", flush=True)
            del rf, proba
        # XGB
        if "XGBoost" not in res["baselines"]:
            t0 = time.time()
            xg = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                               colsample_bytree=0.8, random_state=42, n_jobs=18,
                               eval_metric="mlogloss").fit(Xtr, ytr)
            proba = xg.predict_proba(Xte)
            m = metrics_from_pred(yte, proba.argmax(1), proba, n_c)
            res["baselines"]["XGBoost"] = {"metrics": m, "fit_seconds": round(time.time() - t0, 1)}
            np.savez(os.path.join(PRED, f"{ds}_XGBoost_s42.npz"), y_test=yte, pred=proba.argmax(1).astype(np.int64),
                     logits=proba.astype(np.float32))
            save_json(res_path, res); print(f"[{ds} XGB] F1={m['f1']:.4f}", flush=True)
            del xg, proba
        # MLP (torch)
        if "MLP" not in res["baselines"]:
            t0 = time.time()
            torch.manual_seed(42)
            mlp = nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                nn.Linear(64, n_c)).to(DEV)
            wbal = torch.tensor(compute_class_weight("balanced", classes=np.unique(ytr), y=ytr),
                                dtype=torch.float32, device=DEV)
            crit = nn.CrossEntropyLoss(weight=wbal); opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
            Xtr_t = torch.from_numpy(Xtr).to(DEV); ytr_t = torch.from_numpy(ytr).to(DEV)
            Xva_t = torch.from_numpy(Xva).to(DEV)
            gen = torch.Generator(device=DEV).manual_seed(42)
            best = {"f1": -1.0, "state": None, "epoch": 0, "patience": 0}
            for ep in range(60):
                mlp.train()
                perm = torch.randperm(len(Xtr_t), generator=gen, device=DEV)
                for i in range(0, len(perm), 4096):
                    idx = perm[i:i + 4096]
                    opt.zero_grad(); loss = crit(mlp(Xtr_t[idx]), ytr_t[idx]); loss.backward(); opt.step()
                mlp.eval()
                with torch.no_grad():
                    pv = mlp(Xva_t).argmax(1).cpu().numpy()
                f1v = float(f1_score(yva, pv, average="macro", zero_division=0))
                if f1v > best["f1"] + 1e-4:
                    best.update({"f1": f1v, "epoch": ep + 1, "patience": 0,
                                 "state": {k: v.detach().clone() for k, v in mlp.state_dict().items()}})
                else:
                    best["patience"] += 1
                    if best["patience"] >= 10:
                        break
            mlp.load_state_dict(best["state"]); mlp.eval()
            with torch.no_grad():
                logits = mlp(torch.from_numpy(Xte).to(DEV)).cpu().numpy()
            proba = torch.softmax(torch.from_numpy(logits), 1).numpy()
            m = metrics_from_pred(yte, proba.argmax(1), proba, n_c)
            res["baselines"]["MLP"] = {"metrics": m, "fit_seconds": round(time.time() - t0, 1),
                                       "best_epoch": best["epoch"], "val_f1": round(best["f1"], 4),
                                       "params": int(sum(p.numel() for p in mlp.parameters())),
                                       "arch": "46/40->128->64->6 ReLU"}
            np.savez(os.path.join(PRED, f"{ds}_MLP_s42.npz"), y_test=yte, pred=proba.argmax(1).astype(np.int64),
                     logits=logits.astype(np.float32))
            save_json(res_path, res); print(f"[{ds} MLP] F1={m['f1']:.4f}", flush=True)

    if "order" in stages:
        d_x = np.load(os.path.join(HERE, "data", f"{ds}_v8.npz"), allow_pickle=True)
        X_fit = torch.from_numpy(d_x["X_fit"]).to(DEV); y_fit = torch.from_numpy(d_x["y_fit"]).to(DEV)
        X_val_np, y_val = d_x["X_val"], d_x["y_val"]; X_test = torch.from_numpy(d_x["X_test"]).to(DEV)
        y_test = d_x["y_test"]; n_c = len(names); n_f = X_fit.shape[1]
        wbal = torch.tensor(compute_class_weight("balanced", classes=np.unique(d_x["y_fit"]), y=d_x["y_fit"]),
                            dtype=torch.float32, device=DEV)
        perms = {"semantic": np.arange(n_f), "reversed": np.arange(n_f)[::-1]}
        for i in range(3):
            rng = np.random.RandomState(100 + i)
            perms[f"random_{i+1}"] = rng.permutation(n_f)
        for pname, p in perms.items():
            if pname in res["order_control"]:
                continue
            t0 = time.time()
            torch.manual_seed(a.order_seed)
            model = LightCNN1D(n_f, n_c).to(DEV)
            crit = nn.CrossEntropyLoss(weight=wbal); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
            gen = torch.Generator(device=DEV).manual_seed(a.order_seed)
            p_idx = torch.from_numpy(np.array(p, dtype=np.int64)).to(DEV)
            Xtr_p = X_fit.index_select(1, p_idx).contiguous()
            Xva_p = torch.from_numpy(X_val_np).to(DEV).index_select(1, p_idx).contiguous()
            Xte_p = X_test.index_select(1, p_idx).contiguous()
            for ep in range(60):
                model.train()
                perm = torch.randperm(len(Xtr_p), generator=gen, device=DEV)
                for i in range(0, len(perm), 4096):
                    idx = perm[i:i + 4096]
                    opt.zero_grad(); loss = crit(model(Xtr_p[idx].unsqueeze(1)), y_fit[idx]); loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pred = []
                for i in range(0, len(Xte_p), 4096):
                    pred.append(model(Xte_p[i:i + 4096].unsqueeze(1)).argmax(1))
                pred = torch.cat(pred).cpu().numpy()
            m = metrics_from_pred(y_test, pred, None, n_c)
            res["order_control"][pname] = {"permutation": [int(x) for x in p], "metrics": m,
                                           "epochs": 60, "seconds": round(time.time() - t0, 1)}
            save_json(res_path, res)
            print(f"[{ds} order {pname}] F1={m['f1']:.4f} acc={m['acc']:.4f}", flush=True)
    print("done", ds, stages)


if __name__ == "__main__":
    main()
