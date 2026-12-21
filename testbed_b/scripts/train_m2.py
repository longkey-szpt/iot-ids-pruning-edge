#!/usr/bin/env python3
"""Train M2 (v2) on the self-built testbed-B feature table with a SESSION-LEVEL
5-fold leave-one-round-per-class-out protocol + baselines.

Protocol (configs/default.json in iot-ids-channel-pruning), with documented deviations:
  parent  : LightCNN1D, balanced CE, Adam 1e-3, 60 epochs, patience 10
  pruning : structured L1 channel pruning, ratio 0.5, min_channels 8
  fine-tune: 10 epochs, Adam 1e-4, plain CE, shuffle seed 42
  evaluate: per fold, test is evaluated EXACTLY ONCE after every decision is frozen
  baselines: 1-NN and LogisticRegression on the same fold features (scaled on train only)

Deviations (recorded in the report):
  * GPU-resident shuffled mini-batches instead of DataLoader(drop_last=True);
  * batch_size 256 -> 64 (small dataset: 256 gives ~3 steps/epoch and underfits);
  * single-sample trailing batch skipped (BatchNorm1d needs >1 sample in train mode).

    python scripts/train_m2.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, \
    precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(__file__))
import tb_common as C  # noqa: E402

ROOT = C.ROOT
PAPER = os.path.abspath(os.path.join(ROOT, ".."))
sys.path.insert(0, os.path.join(PAPER, "code"))
sys.path.insert(0, os.path.abspath(os.path.join(PAPER, "..",
                                                "iot-ids-channel-pruning", "src")))
from model import LightCNN1D                 # noqa: E402  (iot-ids-paper/code/model.py)
from iot_ids.prune import prune_model       # noqa: E402  (paper's pruning routine)

FEAT = os.path.join(ROOT, "data", "features")
CKPT = os.path.join(ROOT, "checkpoints")
PROTOCOL = os.path.abspath(os.path.join(PAPER, "..", "iot-ids-channel-pruning",
                                       "configs", "default.json"))
EFFECTIVE_BS = 64


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def train_parent(Xtr, ytr, Xva, yva, cfg, seed, device):
    """Same semantics as iot_ids.train.train_one_fold: shuffle, balanced CE,
    Adam, best-val-macro-F1 checkpoint, patience early stop."""
    torch.manual_seed(seed)
    model = LightCNN1D(Xtr.shape[2], int(ytr.max()) + 1).to(device)
    classes = np.unique(ytr.cpu().numpy())
    w = torch.tensor(compute_class_weight("balanced", classes=classes, y=ytr.cpu().numpy()),
                     dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["parent_lr"])
    bs = max(2, min(int(cfg["batch_size"]), EFFECTIVE_BS, int(len(Xtr))))
    best = {"f1": -1.0, "state": None, "epoch": 0, "patience": 0}
    hist = []
    for ep in range(int(cfg["parent_epochs"])):
        model.train()
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue                      # BatchNorm1d cannot train on a single sample
            opt.zero_grad()
            loss = crit(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xva).argmax(1).cpu().numpy()
        f1 = f1_score(yva.cpu().numpy(), pred, average="macro", zero_division=0)
        hist.append(round(float(f1), 4))
        if f1 > best["f1"]:
            best = {"f1": float(f1), "state": {k: v.detach().clone()
                                               for k, v in model.state_dict().items()},
                    "epoch": ep + 1, "patience": 0}
        else:
            best["patience"] += 1
            if best["patience"] >= int(cfg["early_stop_patience"]):
                break
    model.load_state_dict(best["state"])
    model.eval()
    return model, best, hist


def fine_tune(model, Xtr, ytr, Xva, yva, cfg, device, max_epochs=60, patience=15):
    """v3 fine-tune (deviates from paper's 10-epoch plain CE; recorded in report):
    class-balanced CE (v2's plain CE after pruning biased the deploy model toward
    majority Normal), Adam lr=cfg fine_tune_lr, shuffled batches seed 42, up to
    max_epochs, keeping the best-val-macro-F1 state (patience 15). Selection uses
    validation only; the fold test split is never touched here.
    """
    classes = np.unique(ytr.cpu().numpy())
    w = torch.tensor(compute_class_weight("balanced", classes=classes, y=ytr.cpu().numpy()),
                     dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["fine_tune_lr"])
    bs = max(2, min(int(cfg["batch_size"]), EFFECTIVE_BS, int(len(Xtr))))
    gen = torch.Generator(device=device).manual_seed(42)
    best = {"f1": -1.0, "state": None, "epoch": 0, "patience": 0}
    hist = []
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen, device=device)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = crit(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(Xva).argmax(1).cpu().numpy()
        f1 = float(f1_score(yva.cpu().numpy(), pred, average="macro", zero_division=0))
        hist.append(round(f1, 4))
        if f1 > best["f1"] + 1e-4:
            best = {"f1": f1, "state": {k: v.detach().clone()
                                        for k, v in model.state_dict().items()},
                    "epoch": ep + 1, "patience": 0}
        else:
            best["patience"] += 1
            if best["patience"] >= patience:
                break
    model.load_state_dict(best["state"])
    model.eval()
    return best, hist


def export_weights(model, path, n_features, n_classes, tag):
    """Export to the SAME npz layout consumed by edge_infer.load_weights()."""
    conv_idx = [i for i, m in enumerate(model.conv) if isinstance(m, nn.Conv1d)]
    bn_idx = [i for i, m in enumerate(model.conv) if isinstance(m, nn.BatchNorm1d)]
    d = {}
    for i, (ci, bi) in enumerate(zip(conv_idx, bn_idx)):
        conv, bn = model.conv[ci], model.conv[bi]
        d[f"c{i}_w"] = conv.weight.detach().cpu().numpy().astype(np.float32)
        d[f"c{i}_b"] = conv.bias.detach().cpu().numpy().astype(np.float32)
        for key, val in (("g", bn.weight), ("b", bn.bias),
                         ("m", bn.running_mean), ("v", bn.running_var)):
            d[f"bn{i}_{key}"] = val.detach().cpu().numpy().astype(np.float32)
        d[f"bn{i}_eps"] = np.array(float(bn.eps), dtype=np.float32)
    d["fc1_w"] = model.fc[1].weight.detach().cpu().numpy().astype(np.float32)
    d["fc1_b"] = model.fc[1].bias.detach().cpu().numpy().astype(np.float32)
    d["fc2_w"] = model.fc[-1].weight.detach().cpu().numpy().astype(np.float32)
    d["fc2_b"] = model.fc[-1].bias.detach().cpu().numpy().astype(np.float32)
    d["meta_n_conv"] = np.array(len(conv_idx))
    d["meta_kernel_size"] = np.array(int(model.conv[conv_idx[0]].kernel_size[0]))
    d["meta_n_features"] = np.array(n_features)
    d["meta_n_classes"] = np.array(n_classes)
    d["meta_model"] = np.array(tag)
    np.savez(path, **d)
    return [int(model.conv[ci].out_channels) for ci in conv_idx]


def fold_metrics(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "n_test": int(len(y_true)),
        "acc_wilson95": wilson(int((y_pred == y_true).sum()), int(len(y_true))),
        "per_class": {},
    }


def add_per_class(m, y_true, y_pred, classes):
    perm = np.zeros((len(classes), len(classes)), dtype=np.int64)
    for t, p in zip(y_pred, y_true):
        perm[int(t), int(p)] += 1          # rows = predicted, cols = true
    for i, c in enumerate(classes):
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fnn = int(((y_pred != i) & (y_true == i)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fnn) if tp + fnn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        m["per_class"][c] = {"support": tp + fnn, "correct": tp,
                             "precision": float(pr), "recall": float(rc), "f1": float(f1),
                             "recall_wilson95": wilson(tp, tp + fnn)}
    return m


def main():
    with open(PROTOCOL, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    data = np.load(os.path.join(FEAT, "testbed_b.npz"), allow_pickle=True)
    schema = json.load(open(os.path.join(ROOT, "feature_schema.json"), encoding="utf-8"))
    classes = schema["label_encoding"]["classes"]
    n_classes = len(classes)
    folds = int(schema["fold_protocol"]["folds"])
    deploy_fold = int(schema["fold_protocol"]["deploy_fold"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def T(a, dtype=torch.float32):
        return torch.from_numpy(np.asarray(a, dtype=np.float32 if dtype == torch.float32
                                          else np.int64)).to(device)

    os.makedirs(CKPT, exist_ok=True)
    seeds = cfg["seeds"]
    fold_results = []
    pooled = {"m2_true": [], "m2_pred": [], "knn1_true": [], "knn1_pred": [],
              "logreg_true": [], "logreg_pred": []}

    for f in range(folds):
        Xtr = data[f"X_train_f{f}"]; ytr_np = data[f"y_train_f{f}"]
        Xva = data[f"X_val_f{f}"]; yva_np = data[f"y_val_f{f}"]
        Xte = data[f"X_test_f{f}"]; yte_np = data[f"y_test_f{f}"]
        n_features = Xtr.shape[1]
        assert n_features == 32

        # ---- baselines on identical fold data ----
        d2 = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(-1)
        knn_pred = ytr_np[d2.argmin(1)]
        knn_m = add_per_class(fold_metrics(yte_np, knn_pred, classes), yte_np, knn_pred, classes)
        lr = LogisticRegression(max_iter=3000, class_weight="balanced")
        lr.fit(Xtr, ytr_np)
        lr_pred = lr.predict(Xte)
        lr_m = add_per_class(fold_metrics(yte_np, lr_pred, classes), yte_np, lr_pred, classes)

        # ---- M2 protocol on this fold ----
        Xtr_t, ytr_t = T(Xtr).unsqueeze(1), T(ytr_np, torch.int64)
        Xva_t, yva_t = T(Xva).unsqueeze(1), T(yva_np, torch.int64)
        Xte_t, yte_t = T(Xte).unsqueeze(1), T(yte_np, torch.int64)

        runs = []
        for seed in seeds:
            m, best, hist = train_parent(Xtr_t, ytr_t, Xva_t, yva_t, cfg, seed, device)
            runs.append({"seed": seed, "val_macro_f1": best["f1"],
                         "best_epoch": best["epoch"], "epochs_run": len(hist),
                         "val_f1_history_tail": hist[-5:], "model": m, "state": best["state"]})
            print(f"[M2 f{f}] seed={seed} val_macro_f1={best['f1']:.4f} "
                  f"best_epoch={best['epoch']} epochs_run={len(hist)}", flush=True)
        chosen = max(runs, key=lambda r: (r["val_macro_f1"], -r["seed"]))
        parent = chosen["model"]
        torch.save(chosen["state"], os.path.join(CKPT, f"m2_f{f}_parent.pt"))
        p0, f0 = parent.count_parameters(), parent.count_flops()
        pruned = prune_model(parent, ratio=float(cfg["prune_ratio"]),
                             min_channels=int(cfg["min_channels"])).to(device)
        p1, f1 = pruned.count_parameters(), pruned.count_flops()
        ft_best, ft_hist = fine_tune(pruned, Xtr_t, ytr_t, Xva_t, yva_t, cfg, device)
        torch.save(pruned, os.path.join(CKPT, f"m2_f{f}_pruned.pt"))
        channels = export_weights(pruned, os.path.join(FEAT, f"m2_f{f}_weights.npz"),
                                  n_features, n_classes, f"m2-v6-fold{f}-pruned-finetuned")
        if f == deploy_fold:
            torch.save(chosen["state"], os.path.join(CKPT, "m2_parent.pt"))
            torch.save(pruned, os.path.join(CKPT, "m2_pruned.pt"))
            export_weights(pruned, os.path.join(FEAT, "m2_weights.npz"),
                           n_features, n_classes, "m2-v6-fold0-pruned-finetuned")
            deploy_meta = {"fold": f, "selected_seed": chosen["seed"],
                           "channels_after_pruning": channels}

        # ---- test: evaluated EXACTLY ONCE per fold after all decisions are frozen ----
        pruned.eval()
        with torch.no_grad():
            pred = pruned(Xte_t).argmax(1).cpu().numpy()
        m2_m = add_per_class(fold_metrics(yte_np, pred, classes), yte_np, pred, classes)
        conn = ((pred == yte_np).sum(), len(yte_np))

        fold_results.append({
            "fold": f,
            "data": {"n_train": int(len(ytr_np)), "n_val": int(len(yva_np)), "n_test": int(len(yte_np)),
                     "train_sessions": sorted(set(data[f"groups_train_f{f}"].tolist())),
                     "val_sessions": sorted(set(data[f"groups_val_f{f}"].tolist())),
                     "test_sessions": sorted(set(data[f"groups_test_f{f}"].tolist()))},
            "seed_runs": [{k: v for k, v in r.items() if k not in ("model", "state")} for r in runs],
            "selected_seed": chosen["seed"],
            "selection_rule": "max val macro-F1 (tie -> smaller seed); test never used for selection",
            "pruning": {"parent_params": p0, "pruned_params": p1,
                        "param_reduction_pct": round((1 - p1 / p0) * 100, 2),
                        "parent_flops_est": f0, "pruned_flops_est": f1,
                        "flop_reduction_pct": round((1 - f1 / f0) * 100, 2),
                        "channels_after_pruning": channels},
            "fine_tune": {"best_val_macro_f1": round(float(ft_best["f1"]), 4),
                          "best_epoch": int(ft_best["epoch"]),
                          "epochs_run": int(len(ft_hist)),
                          "val_f1_history_tail": ft_hist[-5:]},
            "test_metrics_once": m2_m,
            "test_metrics": m2_m,
            "baselines": {"knn1": knn_m, "logreg": lr_m},
        })
        pooled["m2_true"].extend(yte_np.tolist()); pooled["m2_pred"].extend(pred.tolist())
        pooled["knn1_true"].extend(yte_np.tolist()); pooled["knn1_pred"].extend(knn_pred.tolist())
        pooled["logreg_true"].extend(yte_np.tolist()); pooled["logreg_pred"].extend(lr_pred.tolist())
        print(f"[M2 f{f}] CHOSEN seed={chosen['seed']} | TEST acc={m2_m['acc']:.4f} "
              f"macro_f1={m2_m['macro_f1']:.4f} n={len(yte_np)} | "
              f"1-NN acc={knn_m['acc']:.4f} f1={knn_m['macro_f1']:.4f} | "
              f"LR acc={lr_m['acc']:.4f} f1={lr_m['macro_f1']:.4f}", flush=True)

    # ---- pooled + mean/std across folds ----
    def pooled_block(key):
        yt = np.array(pooled[f"{key}_true"]); yp = np.array(pooled[f"{key}_pred"])
        m = add_per_class(fold_metrics(yt, yp, classes), yt, yp, classes)
        return m

    pooled_m = {k: pooled_block(k) for k in ("m2", "knn1", "logreg")}
    fold_mean = {}
    for name in ("m2", "knn1", "logreg"):
        key = "m2" if name == "m2" else name
        accs = [fr["test_metrics_once"]["acc"] if name == "m2" else fr["baselines"][key]["acc"]
                for fr in fold_results]
        f1s = [fr["test_metrics_once"]["macro_f1"] if name == "m2" else fr["baselines"][key]["macro_f1"]
               for fr in fold_results]
        per = {}
        for ci, c in enumerate(classes):
            vals = [(fr["test_metrics_once"] if name == "m2" else fr["baselines"][key])["per_class"][c]["recall"]
                    for fr in fold_results]
            per[c] = {"recall_mean": float(np.mean(vals)), "recall_std": float(np.std(vals, ddof=1))}
        fold_mean[name] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs, ddof=1)),
                           "macro_f1_mean": float(np.mean(f1s)),
                           "macro_f1_std": float(np.std(f1s, ddof=1)),
                           "per_class_recall": per}

    report = {
        "stage": "m2_training_v6", "timestamp": C.now(),
        "protocol_source": os.path.relpath(PROTOCOL, ROOT).replace("\\", "/"),
        "protocol": {k: cfg[k] for k in ("seeds", "parent_epochs", "parent_lr",
                                         "fine_tune_epochs", "fine_tune_lr",
                                         "batch_size", "early_stop_patience",
                                         "prune_ratio", "min_channels")},
        "protocol_effective": {"batch_size": EFFECTIVE_BS,
                               "reason": "small dataset: 256 gives ~3 steps/epoch and underfits; 64 gives ~13",
                               "fine_tune": "v3: class-balanced CE, max 60 epochs, Adam lr=1e-4, keep best-val macro-F1 state (patience 15)",
                               "fold_rounds": schema.get("fold_protocol", {}).get("fold_rounds"),
                               "fold_rule": schema.get("fold_protocol", {}).get("rule")},
        "protocol_deviation_note": "v5 differs from the paper defaults in split and fine-tune (see protocol_deviations); v2/v3/v4 numbers are archived in archive_v2/, archive_v3/, archive_v4/",
        "device": device, "torch_version": torch.__version__,
        "data": {"file": "data/features/testbed_b.npz", "n_features": 32, "n_classes": n_classes,
                 "rows_total": int(len(data["y_all"])),
                 "split_unit": "session_id", "folds": folds,
                 "rows_per_fold": [{"fold": fr["fold"], "train": fr["data"]["n_train"],
                                    "val": fr["data"]["n_val"], "test": fr["data"]["n_test"]}
                                   for fr in fold_results],
                 "topology": "isolated-netns-veth (fallback)"},
        "folds": fold_results,
        "pooled": {k: {"acc": v["acc"], "macro_f1": v["macro_f1"],
                       "macro_precision": v["macro_precision"], "macro_recall": v["macro_recall"],
                       "n": v["n_test"], "acc_wilson95": v["acc_wilson95"],
                       "per_class": v["per_class"] if k != "m2" else v["per_class"],
                       "confusion_matrix": v["confusion_matrix"]}
                   for k, v in pooled_m.items()},
        "fold_mean_std": fold_mean,
        "deploy": deploy_meta if deploy_fold >= 0 else None,
        "protocol_deviations": [
            "GPU-resident shuffled mini-batches instead of DataLoader(drop_last=True).",
            "batch_size 256 -> 64 effective: with ~850 train windows per fold, 256 yields ~3 steps/epoch (and 180 total over 60 epochs); 64 yields ~13 steps/epoch. All other optimiser/loss/epoch/patience settings unchanged.",
            "A trailing batch with a single sample is skipped (BatchNorm1d needs >1 sample in train mode).",
            "5-fold session-level split: every session is test exactly once and val exactly once; seed is chosen by val macro-F1 inside each fold.",
            "v3 split: explicit attack-parameter-stratified fold_rounds=[[1,2],[3,4],[5,6],[7,8],[9,10]] (val = next fold group, train = remaining 3). Replaces v2 (r-1)%5, which aligned fold f with DDoS port (r-1)%5 and held out each port from one fold's train (fold-0 train lacked open port 8080). Every v3 fold train covers all 5 DDoS ports, 4 Injection intervals, 4 Info ranges/rates, 4 MITM rates.",
            "v3 fine-tune: class-balanced CE (v2 used paper-default plain CE, which biased the pruned model toward majority Normal), max 60 epochs at Adam lr 1e-4, keep best-val-macro-F1 state with patience 15 (v2 used fixed 10 epochs without val selection). Test is never used for selection; parent seeds and pruning protocol (ratio 0.5, min_channels 8) unchanged.",
            "v4 data: 30 rounds x 5 classes = 150 sessions; v4 pooled 0.9534/0.9529, deploy test 0.9675/0.9645, but Pi online 94.29% (<95%); v4 archived in archive_v4/.",
            "v5 data: 50 rounds x 5 classes = 250 sessions (adds r31..50); 5 balanced 10-round groups fold_rounds=[[32,35,37,38,40,42,45,46,48,49],[2,17,21,24,25,27,28,30,31,50],[1,3,5,7,26,34,36,39,44,47],[9,10,12,16,18,20,23,29,41,43],[4,6,8,11,13,14,15,19,22,33]]; fold-0 test = all-new rounds r31..50; fold-0 train = 30 rounds/150 sessions covering all 6 DDoS rates incl. 30/50 pps and all 5 ports, all Injection/Info/MITM values. Feature schema 5.0 keeps the same 32 features.",
        ],
        "scope_statement": "M2 is a NEW model on a NEW self-built feature space (v6 schema, 5 classes). Its F1 is NOT comparable with M1 (Edge-IIoTset / TON-IoT) and must not be described as a method improvement. Conclusions are limited to an edge-side prototype measurement + self-built testbed verification.",
        "outputs": [f"checkpoints/m2_f{f}_parent.pt, m2_f{f}_pruned.pt for f=0..{folds - 1}",
                    "checkpoints/m2_parent.pt, m2_pruned.pt (= deploy fold 0)",
                    "data/features/m2_weights.npz (= deploy fold 0)",
                    "data/features/m2_f{f}_weights.npz", "results/m2_training.json"],
    }
    C.save_json(os.path.join(C.RESULTS, "m2_training.json"), report)
    print("\n==== POOLED over 5 folds ====")
    for k in ("m2", "knn1", "logreg"):
        v = pooled_m[k]
        print(f"  {k:7s} acc={v['acc']:.4f} macro_f1={v['macro_f1']:.4f} n={v['n_test']}")
    print("==== M2 fold mean±std ====")
    print("  acc=%.4f±%.4f macro_f1=%.4f±%.4f" % (
        fold_mean["m2"]["acc_mean"], fold_mean["m2"]["acc_std"],
        fold_mean["m2"]["macro_f1_mean"], fold_mean["m2"]["macro_f1_std"]))
    for c in classes:
        pc = pooled_m["m2"]["per_class"][c]
        fm = fold_mean["m2"]["per_class_recall"][c]
        print(f"  {c:24s} pooled recall={pc['recall']:.3f} prec={pc['precision']:.3f} "
              f"f1={pc['f1']:.3f} | fold recall={fm['recall_mean']:.3f}±{fm['recall_std']:.3f}")
    print("[M2] exported deploy weights data/features/m2_weights.npz (fold %d)" % deploy_fold)
    return report


if __name__ == "__main__":
    main()
