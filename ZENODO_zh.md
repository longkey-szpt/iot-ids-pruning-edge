# 大型数据文件：来源与存放位置

[English version](ZENODO.md)

有四个文件超过 GitHub 单文件 100 MB 的限制，因此未纳入版本库。本页记录它们的来源，以及为复现完整训练流程（README 中的层级 3）应放置的位置。**重新生成论文中的表格与图并不需要这些文件**（层级 1），因为所有结果文件均已提交。

## 1. 原始数据集（来自发布方）

| 文件 | 约大小 | 来源 |
|---|---|---|
| `data/cleaned-Edge-IIoTset.arff` | 388 MB | Edge-IIoTset 数据集（Ferrag 等，IEEE Access 2022）。请从原始分发方获取；cleaned ARFF 是本研究使用的去重规范形式。 |
| `data/train_test_network.csv` | 28 MB | TON-IoT 数据集（Moustafa，Sustainable Cities and Society 2021）。请从原始分发方获取。 |

请遵守发布方条款并引用这两篇论文。原始归档不在此处再分发。

## 2. 预处理划分（可重建或下载）

| 文件 | 约大小 | 重建命令 |
|---|---|---|
| `analysis/data/edge_v8.npz` | 379 MB | `cd analysis && python prep_public.py`（需要上述两个原始文件） |
| `analysis/data/ton_v8.npz` | 32 MB | 同上 |
| `analysis/data/ton_rs_v8.npz` | 32 MB | 同上 |

每个 `.npz` 包含 `X_fit/y_fit`、`X_val/y_val`、`X_test/y_test`、15 类标签、`row_*` 索引、`feature_names`、`macro_names`、`type_names`，以及拟合得到的 `scaler_mean/scaler_scale`。编码器与标准化器仅在 fit 划分上拟合；确切的划分数量见 `prep_report.json`（已提交）。

上传 Zenodo 归档后，请将本节替换为 DOI，并记录这四个文件的校验和（`sha256sum`），以便读者验证下载。

## 3. 逐样本预测分片（仅层级 3）

`analysis/results/preds/` 存放 192 个按种子、按配置的预测文件（`{dataset}_{config}_s{seed}.npz`，合计约 1.5 GB）。它们由 `train_public.py` / `merge_edge.py` 生成，供公开基准的 McNemar 计算使用。这些文件**未**提交：McNemar 的 b/c 计数已嵌入 `analysis/results/summary.json`，因此论文中的任何数字都不依赖原始分片的分发。如果重新运行层级 3 训练，分片会在本地重新生成到该目录；Git 跟踪的目录中仅保留一个 `.gitkeep`。

## 4. 其余内容均已提交

以下内容均已在仓库中，无需下载：

- `analysis/results/*.json` 与 `*.npz` —— 所有报告数字
- `analysis/pi_bundle/` —— 导出的设备端推理包（权重、标准化器、测试向量）
- `analysis/online_traces/` —— 十条前瞻性轨迹 + 仅正常流量运行
- `analysis/shap/` —— 按检查点、按背景的归因数组
- `analysis/models/` —— Study I 种子 42 检查点（归因输入）
- `testbed_b/data/features/` —— 测试床特征、划分、冻结权重与 SHAP 包
- `testbed_b/data/pcap/` —— 自建测试床的 400 个原始抓包（5 类 x 80 轮，约 98 MB）
- `testbed_b/data/labels/` —— 400 个逐会话事件标签文件
- `testbed_b/results/capture_manifest.json` —— 供 `build_dataset.py` 使用的 400 会话索引

因此研究 II（自建测试床）的原始流量已完整提交；`scripts/build_dataset.py` 可由这些原始数据重建特征表，无需任何外部下载。只有上面两个公开基准数据集需要发布方授权或 Zenodo。
