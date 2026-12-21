#!/usr/bin/env python3
"""v8 on-device fair model comparison + pruning-ratio sweep (Pi dataset).

All models use the SAME 32 features, the SAME fold splits of testbed_b and the
same hop-on-device measurement protocol. Metrics come from 5-fold CV (pooled)
and from the deploy fold-0 held-out test set (2,288 windows, the set the Pi
benchmark uses). Fold-0 models are exported for device-side latency/RSS runs.

Steps:
  1. baselines: LogisticRegression, RandomForest, XGBoost, MLP
  2. CNN full (parent), CNN full+FT (plain 10 ep), Small CNN from scratch (16,32,64)
  3. L1 channel-pruned r in {0.3, 0.5, 0.7} + v6-style fine-tune (balanced CE,
     max 60 ep, val-selected best state, patience 15)
Outputs:
  v8/results/pi_models.json
  v8/pi_bundle/  (model files + scaler + test data for the Pi runner)
"""
from __future__ import annotations

import json
import os
import sys
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "code"))
from model import LightCNN1D  # noqa: E402
from prune import prune_model  # noqa: E402

TB = os.path.join(ROOT, "testbed_b")
FEAT = os.path.join(TB, "data", "features", "testbed_b.npz")
OUT = os.path.join(HERE, "results")
BUNDLE = os.path.join(HERE, "pi_bundle")
os.makedirs(OUT, exist_ok=True)
os.makedirs(BUNDLE, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def m_all(y, p):
    return {"acc": float(accuracy_score(y, p)), "f1": float(f1_score(y, p, average="macro")),
            "prec": float(precision_score(y, p, average="macro", zero_division=0)),
            "rec": float(recall_score(y, p, average="macro", zero_division=0)),
            "n": int(len(y))}


def per_class(y, p, names):
    out = {}
    for c, n in enumerate(names):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[n] = {"support": int((y == c).sum()), "P": round(pr, 4), "R": round(rc, 4),
                  "F1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}
    return out


def train_cnn(Xtr, ytr, Xva, yva, seed=42, channels=(32, 64, 128), loss="balanced",
              epochs=60, lr=1e-3, bs=64, patience=10, init_state=None, select_val=True,
              fixed_epochs=False):
    torch.manual_seed(seed)
    n_f, n_c = Xtr.shape[1], int(max(ytr.max(), yva.max())) + 1
    model = LightCNN1D(n_f, n_c, channels=channels).to(DEV)
    if init_state is not None:
        model.load_state_dict(init_state)
    if loss == "balanced":
        w = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEV))
    else:
        crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xtr_t = torch.from_numpy(Xtr).unsqueeze(1).to(DEV); ytr_t = torch.from_numpy(ytr).to(DEV)
    Xva_t = torch.from_numpy(Xva).unsqueeze(1).to(DEV); yva_t = torch.from_numpy(yva).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    best = {"f1": -1.0, "state": None, "epoch": 0, "patience": 0, "hist": []}
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen, device=DEV)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            lossv = crit(model(Xtr_t[idx]), ytr_t[idx])
            lossv.backward()
            opt.step()
        if select_val or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                pv = model(Xva_t).argmax(1).cpu().numpy()
            f1v = float(f1_score(yva, pv, average="macro", zero_division=0))
            best["hist"].append(round(f1v, 4))
            if f1v > best["f1"] + 1e-4 or best["state"] is None:
                best.update({"f1": f1v, "epoch": ep + 1, "patience": 0,
                             "state": {k: v.detach().clone() for k, v in model.state_dict().items()}})
            else:
                best["patience"] += 1
                if not fixed_epochs and best["patience"] >= patience:
                    break
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return model, best


@torch.no_grad()
def predict_torch(model, X):
    m = model.to(DEV).eval()
    p = []
    for i in range(0, len(X), 4096):
        xb = torch.from_numpy(X[i:i + 4096]).unsqueeze(1).to(DEV)
        p.append(m(xb).argmax(1).cpu().numpy())
    return np.concatenate(p)


def export_cnn(model, path, n_f, n_c, tag):
    conv_idx = [i for i, m in enumerate(model.conv) if isinstance(m, nn.Conv1d)]
    bn_idx = [i for i, m in enumerate(model.conv) if isinstance(m, nn.BatchNorm1d)]
    d = {}
    for i, (ci, bi) in enumerate(zip(conv_idx, bn_idx)):
        conv, bn = model.conv[ci], model.conv[bi]
        d[f"c{i}_w"] = conv.weight.detach().cpu().numpy().astype(np.float32)
        d[f"c{i}_b"] = conv.bias.detach().cpu().numpy().astype(np.float32)
        for key, val in (("g", bn.weight), ("b", bn.bias), ("m", bn.running_mean), ("v", bn.running_var)):
            d[f"bn{i}_{key}"] = val.detach().cpu().numpy().astype(np.float32)
        d[f"bn{i}_eps"] = np.array(float(bn.eps), dtype=np.float32)
    d["fc1_w"] = model.fc[1].weight.detach().cpu().numpy().astype(np.float32)
    d["fc1_b"] = model.fc[1].bias.detach().cpu().numpy().astype(np.float32)
    d["fc2_w"] = model.fc[-1].weight.detach().cpu().numpy().astype(np.float32)
    d["fc2_b"] = model.fc[-1].bias.detach().cpu().numpy().astype(np.float32)
    d["meta_n_conv"] = np.array(len(conv_idx)); d["meta_kernel_size"] = np.array(int(model.conv[conv_idx[0]].kernel_size[0]))
    d["meta_n_features"] = np.array(n_f); d["meta_n_classes"] = np.array(n_c); d["meta_model"] = np.array(tag)
    np.savez(path, **d)
    return int(model.count_parameters()), int(model.count_flops()), [int(x) for x in model.conv[conv_idx[0]].weight.shape[:1]] and \
        [int(m.out_channels) for m in model.conv if isinstance(m, nn.Conv1d)]


class MLP(nn.Module):
    def __init__(self, n_f=32, n_c=5):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_f, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_c))
    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, ytr, Xva, yva, seed=42):
    torch.manual_seed(seed)
    model = MLP(Xtr.shape[1], int(ytr.max()) + 1).to(DEV)
    w = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEV))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xtr_t = torch.from_numpy(Xtr).to(DEV); ytr_t = torch.from_numpy(ytr).to(DEV)
    Xva_t = torch.from_numpy(Xva).to(DEV); yva_t = torch.from_numpy(yva).to(DEV)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    best = {"f1": -1.0, "state": None, "epoch": 0, "patience": 0}
    for ep in range(60):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=gen, device=DEV)
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            opt.zero_grad(); loss = crit(model(Xtr_t[idx]), ytr_t[idx]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva_t).argmax(1).cpu().numpy()
        f1v = float(f1_score(yva, pv, average="macro", zero_division=0))
        if f1v > best["f1"] + 1e-4:
            best.update({"f1": f1v, "epoch": ep + 1, "patience": 0,
                         "state": {k: v.detach().clone() for k, v in model.state_dict().items()}})
        else:
            best["patience"] += 1
            if best["patience"] >= 10:
                break
    model.load_state_dict(best["state"]); model.eval()
    return model, best


@torch.no_grad()
def predict_mlp(model, X):
    p = []
    for i in range(0, len(X), 4096):
        p.append(model.to(DEV)(torch.from_numpy(X[i:i + 4096]).to(DEV)).argmax(1).cpu().numpy())
    return np.concatenate(p)


def main():
    t0 = time.time()
    d = np.load(FEAT, allow_pickle=True)
    names = [str(c) for c in d["class_names"]]
    n_f, n_c = 32, 5
    seeds = [42]
    out = {"protocol": {"dataset": "testbed_b (11,443 windows, 32 features, 5 classes)",
                        "folds": 5, "split_unit": "session_id (v6 fold_rounds)", "seed": 42,
                        "note": "all models use identical fold splits; mask fold-0 test = 2,288 windows"},
           "models": {}, "folds": {}}
    fold_preds = {}
    ratios = [0.3, 0.5, 0.7]

    FOLDS = [0] if os.environ.get("PI_FOLD0_ONLY") == "1" else list(range(5))
    for f in FOLDS:
        Xtr, ytr = d[f"X_train_f{f}"], d[f"y_train_f{f}"]
        Xva, yva = d[f"X_val_f{f}"], d[f"y_val_f{f}"]
        Xte, yte = d[f"X_test_f{f}"], d[f"y_test_f{f}"]
        fp = {}

        # ---------------- classical baselines ----------------
        lr = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
        fp["LogReg"] = lr.predict(Xte)
        rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(Xtr, ytr)
        fp["RandomForest"] = rf.predict(Xte)
        xg = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                           colsample_bytree=0.8, random_state=42, n_jobs=-1,
                           eval_metric="mlogloss").fit(Xtr, ytr)
        fp["XGBoost"] = xg.predict(Xte)

        mlp, mlp_best = train_mlp(Xtr, ytr, Xva, yva, seed=42)
        fp["MLP"] = predict_mlp(mlp, Xte)

        # ---------------- CNN family ----------------
        parent, par_best = train_cnn(Xtr, ytr, Xva, yva, seed=42, channels=(32, 64, 128),
                                     loss="balanced", epochs=60, lr=1e-3, bs=64, patience=10)
        fp["CNN_full"] = predict_torch(parent, Xte)
        full_ft, full_ft_best = train_cnn(Xtr, ytr, Xva, yva, seed=42, channels=(32, 64, 128),
                                          loss="plain", epochs=10, lr=1e-4, bs=64, init_state=par_best["state"],
                                          fixed_epochs=True, select_val=True)
        fp["CNN_full_FT"] = predict_torch(full_ft, Xte)
        small, small_best = train_cnn(Xtr, ytr, Xva, yva, seed=42, channels=(16, 32, 64),
                                      loss="balanced", epochs=60, lr=1e-3, bs=64, patience=10)
        fp["CNN_small_scratch"] = predict_torch(small, Xte)

        pruned_models = {}
        for r in ratios:
            pm = prune_model(parent, ratio=r, min_channels=8).to(DEV)
            # v6-style fine-tune: balanced CE, lr 1e-4, max 60, val-selected, patience 15
            pm_ft, pm_best = train_cnn(Xtr, ytr, Xva, yva, seed=42, channels=tuple(
                m.out_channels for m in pm.conv if isinstance(m, nn.Conv1d)),
                loss="balanced", epochs=60, lr=1e-4, bs=64, patience=15, init_state=pm.state_dict())
            key = f"CNN_pruned_r{int(round(r*100))}"
            fp[key] = predict_torch(pm_ft, Xte)
            pruned_models[r] = (pm_ft, pm_best)

        fold_preds[f] = {"y": yte, "preds": fp}
        out["folds"][f] = {"n_test": int(len(yte)), "seed_runs": {
            "parent": {"val_f1": round(par_best["f1"], 4), "best_epoch": par_best["epoch"]},
            "full_ft": {"val_f1": round(full_ft_best["f1"], 4)},
            "small": {"val_f1": round(small_best["f1"], 4), "best_epoch": small_best["epoch"]},
            "mlp": {"val_f1": round(mlp_best["f1"], 4), "best_epoch": mlp_best["epoch"]},
            **{f"pruned_r{int(round(r*100))}": {"val_f1": round(v[1]["f1"], 4), "best_epoch": v[1]["epoch"],
                                               "epochs_run": len(v[1]["hist"])} for r, v in pruned_models.items()}}}
        print(f"[fold {f}] done {time.time()-t0:.1f}s  " + " ".join(f"{k}={f1_score(yte,v,average='macro'):.4f}" for k, v in fp.items()), flush=True)

        # ---------------- export fold-0 bundle for the Pi ----------------
        if f == 0:
            p = os.path.join(BUNDLE, "cnn_full.npz"); export_cnn(parent, p, n_f, n_c, "cnn_full")
            p = os.path.join(BUNDLE, "cnn_full_ft.npz"); export_cnn(full_ft, p, n_f, n_c, "cnn_full_ft")
            p = os.path.join(BUNDLE, "cnn_small.npz"); export_cnn(small, p, n_f, n_c, "cnn_small_scratch")
            for r, (pm_ft, _) in pruned_models.items():
                export_cnn(pm_ft, os.path.join(BUNDLE, f"cnn_pruned_r{int(round(r*100))}.npz"), n_f, n_c,
                           f"cnn_pruned_r{int(round(r*100))}")
            joblib.dump(lr, os.path.join(BUNDLE, "logreg.joblib"))
            joblib.dump(rf, os.path.join(BUNDLE, "rf.joblib"))
            xg.get_booster().save_model(os.path.join(BUNDLE, "xgb.json"))
            # MLP weights to numpy
            sd = mlp.state_dict()
            np.savez(os.path.join(BUNDLE, "mlp.npz"),
                     w1=sd["net.0.weight"].cpu().numpy().T.astype(np.float32),
                     b1=sd["net.0.bias"].cpu().numpy().astype(np.float32),
                     w2=sd["net.2.weight"].cpu().numpy().T.astype(np.float32),
                     b2=sd["net.2.bias"].cpu().numpy().astype(np.float32),
                     w3=sd["net.4.weight"].cpu().numpy().T.astype(np.float32),
                     b3=sd["net.4.bias"].cpu().numpy().astype(np.float32))
            mean = d["scaler_mean_f0"].astype(np.float64); scale = d["scaler_scale_f0"].astype(np.float64)
            Xte_raw = (Xte.astype(np.float64) * scale + mean).astype(np.float32)
            np.save(os.path.join(BUNDLE, "X_test_raw.npy"), Xte_raw)
            np.save(os.path.join(BUNDLE, "y_test.npy"), yte)
            json.dump({"mean": mean.tolist(), "scale": np.where(scale == 0, 1.0, scale).tolist(),
                       "classes": names}, open(os.path.join(BUNDLE, "scaler.json"), "w"))
            # also fold-0 per-model predictions for consistency checks
            json.dump({k: v.tolist() for k, v in fp.items()}, open(os.path.join(OUT, "pi_f0_preds.json"), "w"))

    if os.environ.get("PI_FOLD0_ONLY") == "1":
        print("[fold0-only] bundle re-exported; skip 5-fold aggregation", flush=True)
        return
    # ---------------- aggregate 5-fold pooled metrics ----------------
    for key in fold_preds[0]["preds"]:
        y = np.concatenate([fold_preds[f]["y"] for f in range(5)])
        p = np.concatenate([fold_preds[f]["preds"][key] for f in range(5)])
        f0y = fold_preds[0]["y"]; f0p = fold_preds[0]["preds"][key]
        out["models"][key] = {"pooled": m_all(y, p), "pooled_per_class": per_class(y, p, names),
                              "fold0": m_all(f0y, f0p), "fold0_per_class": per_class(f0y, f0p, names)}
    json.dump(out, open(os.path.join(OUT, "pi_models.json"), "w"), indent=1, ensure_ascii=False)
    print("[done]", time.time() - t0, "s")
    for k, v in out["models"].items():
        print(f"{k:20s} pooled F1={v['pooled']['f1']:.4f} acc={v['pooled']['acc']:.4f} | fold0 F1={v['fold0']['f1']:.4f} acc={v['fold0']['acc']:.4f}")


if __name__ == "__main__":
    main()
