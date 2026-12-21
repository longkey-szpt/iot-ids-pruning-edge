"""
通道剪枝：对 Conv1d 层按 L1 范数对每个输出通道排序，剪掉比例 p 的低重要通道。
剪枝后微调数个 epoch，报告剪枝前后参数量 / FLOPs / 精度对比。

用法:
    python prune.py --data processed/edge.npz --ckpt checkpoints/cnn.pt --ratio 0.5 --ft_epochs 10
"""
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset

from model import LightCNN1D


def prune_model(model, ratio=0.5, min_channels=8):
    """按 L1 范数剪掉每个 Conv1d 层 ratio 比例的输出通道。
    同步裁剪：本层 BN、下一层 Conv 的 in_channels、最后一层对应 FC 权重。"""
    pruned = copy.deepcopy(model)
    conv_idxs = [i for i, m in enumerate(pruned.conv) if isinstance(m, nn.Conv1d)]
    bn_idxs = [i for i, m in enumerate(pruned.conv) if isinstance(m, nn.BatchNorm1d)]
    keep_idx_per_layer = []

    for ci in range(len(conv_idxs)):
        conv = pruned.conv[conv_idxs[ci]]
        bn = pruned.conv[bn_idxs[ci]]
        l1 = conv.weight.data.abs().sum(dim=(1, 2))  # 每个输出通道的 L1 范数
        keep = max(int(conv.out_channels * (1 - ratio)), min_channels)
        idx = torch.argsort(l1, descending=True)[:keep]
        keep_idx_per_layer.append(idx)

        # 替换本层卷积
        new_conv = nn.Conv1d(conv.in_channels, keep, conv.kernel_size[0],
                             stride=conv.stride[0], padding=conv.padding[0],
                             dilation=conv.dilation[0], bias=conv.bias is not None)
        new_conv.weight.data = conv.weight.data[idx].clone()
        if conv.bias is not None:
            new_conv.bias.data = conv.bias.data[idx].clone()
        pruned.conv[conv_idxs[ci]] = new_conv

        # 替换本层 BN
        new_bn = nn.BatchNorm1d(keep)
        new_bn.weight.data = bn.weight.data[idx].clone()
        new_bn.bias.data = bn.bias.data[idx].clone()
        new_bn.running_mean.data = bn.running_mean.data[idx].clone()
        new_bn.running_var.data = bn.running_var.data[idx].clone()
        pruned.conv[bn_idxs[ci]] = new_bn

        # 裁剪下一层卷积的 in_channels
        if ci + 1 < len(conv_idxs):
            nxt = pruned.conv[conv_idxs[ci + 1]]
            nxt.weight.data = nxt.weight.data[:, idx, :].clone()
            nxt.in_channels = keep

    # 重建 FC 第一层（对应最后一层卷积输出通道）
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


def fine_tune(model, X_tr, y_tr, epochs, batch_size, lr, device):
    """剪枝后微调。"""
    ds = TensorDataset(torch.from_numpy(X_tr).unsqueeze(1), torch.from_numpy(y_tr))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()


def evaluate(model, X, y, device):
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X).unsqueeze(1).to(device)).argmax(1).cpu().numpy()
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True, help="未剪枝模型权重 .pt")
    p.add_argument("--ratio", type=float, default=0.5, help="剪枝比例")
    p.add_argument("--ft_epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--save", default="checkpoints/pruned.pt")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(args.data, allow_pickle=True)
    X_tr, y_tr, X_te, y_te = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    n_classes = len(np.unique(y_tr))
    n_features = X_tr.shape[1]

    model = LightCNN1D(n_features, n_classes).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device))
    acc0, f10 = evaluate(model, X_te, y_te, device)
    print(f"[剪枝前] 参数量={model.count_parameters()}, FLOPs≈{model.count_flops()}, "
          f"test acc={acc0:.4f}, f1={f10:.4f}")

    pruned = prune_model(model, args.ratio).to(device)
    acc1, f11 = evaluate(pruned, X_te, y_te, device)
    print(f"[剪枝后·未微调] 参数量={pruned.count_parameters()}, FLOPs≈{pruned.count_flops()}, "
          f"test acc={acc1:.4f}, f1={f11:.4f}")

    fine_tune(pruned, X_tr, y_tr, args.ft_epochs, args.batch_size, args.lr, device)
    acc2, f12 = evaluate(pruned, X_te, y_te, device)
    print(f"[剪枝后·微调] 参数量={pruned.count_parameters()}, FLOPs≈{pruned.count_flops()}, "
          f"test acc={acc2:.4f}, f1={f12:.4f}")
    print(f"\n参数下降: {(1 - pruned.count_parameters() / model.count_parameters()) * 100:.1f}%")
    print(f"FLOPs 下降: {(1 - pruned.count_flops() / model.count_flops()) * 100:.1f}%")
    print(f"精度变化: acc {acc0:.4f} -> {acc2:.4f} (Δ={acc2 - acc0:+.4f})")

    torch.save(pruned, args.save)
    print(f"剪枝模型已保存: {args.save}")


if __name__ == "__main__":
    main()
