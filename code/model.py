"""
轻量 1D-CNN 模型（面向表格型流量特征）
输入: (batch, 1, n_features) —— 特征向量视作长度 n_features 的 1D 序列
"""
import torch
import torch.nn as nn


class LightCNN1D(nn.Module):
    """轻量 1D-CNN：Conv1d + BN + ReLU + MaxPool 堆叠，后接全连接分类头。"""

    def __init__(self, n_features, n_classes, channels=(32, 64, 128),
                 kernel_size=3, dropout=0.3):
        super().__init__()
        layers = []
        in_c = 1
        for out_c in channels:
            layers += [
                nn.Conv1d(in_c, out_c, kernel_size=kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(out_c),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(2),
            ]
            in_c = out_c
        self.conv = nn.Sequential(*layers)
        self._input_len = n_features
        self._flattened = channels[-1] * (n_features // (2 ** len(channels)))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self._flattened, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.fc(self.conv(x))

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def count_flops(self):
        """粗略 FLOPs 估计（MAC 计为 2 FLOPs）。仅用于对比剪枝前后。"""
        flops = 0
        cur_len = self._input_len
        for module in self.conv:
            if isinstance(module, nn.Conv1d):
                flops += 2 * module.out_channels * module.kernel_size[0] \
                    * module.in_channels * cur_len
            elif isinstance(module, nn.MaxPool1d):
                cur_len = cur_len // 2
        flops += 2 * self._flattened * 128          # fc1
        flops += 2 * 128 * self.fc[-1].out_features  # fc2
        return int(flops)


def load_ckpt(path, n_features=None, n_classes=None, map_location="cpu"):
    """加载模型权重：兼容「整个模型」与「state_dict」两种保存方式。
    剪枝后的模型结构变化，必须整体保存/加载；普通 CNN 权重可传 n_features/n_classes。"""
    obj = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(obj, dict):
        assert n_features is not None and n_classes is not None, \
            "state_dict 加载需要提供 n_features 与 n_classes"
        model = LightCNN1D(n_features, n_classes)
        model.load_state_dict(obj)
        return model
    return obj


if __name__ == "__main__":
    # 快速自检：以 61 维特征、10 类为例
    model = LightCNN1D(n_features=64, n_classes=10)
    x = torch.randn(4, 1, 64)
    y = model(x)
    print("输出形状:", y.shape)
    print("参数量:", model.count_parameters())
    print("估算 FLOPs:", model.count_flops())
