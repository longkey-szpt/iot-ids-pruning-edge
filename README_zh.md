# 面向轻量级物联网入侵检测的通道剪枝：结合 SHAP 归因与设备端验证的受控评估

[English version](README.md)

本仓库包含复现上述论文中**全部实验与每一个报告数字**所需的代码、结果与部署产物。涵盖三个部分：

1. **研究 I —— 公开基准**（Edge-IIoTset、TON-IoT）：防泄漏划分、五个种子下的九种训练配置、树集成基线、配对种子检验与 McNemar 检验、归因稳定性审计，以及特征顺序对照。
2. **研究 II —— 自建测试床**：在 Raspberry Pi 5 上运行的 32 特征、1 秒窗口流程，公平的十模型设备端比较，冻结的剪枝 CNN 部署产物，十条前瞻性在线轨迹，以及设备端 KernelSHAP 归因研究。
3. **图与表**：论文中的每一张表和每一幅图均由 `analysis/make_tables.py` 和 `analysis/make_figs.py` 从已提交的结果文件重新生成。

论文稿件本身**不包含**在本仓库中。

## 与先前方法论文的关系

本项是受控评估与设备端验证研究。早前的配套研究 —— *《A Channel-Pruned Lightweight CNN with SHAP Attribution Auditing for IoT Network Intrusion Detection》* —— 采用了不同的协议（批大小 256、10 个微调轮次、三个种子、六个宏观类别、工作站 CPU 延迟代理、无板卡部署）。本仓库中的数字仅属于当前论文（批大小 4096、60 个微调轮次、五个种子、38 类类型分解、McNemar 检验、Raspberry Pi 5 实测、KernelSHAP）。请勿混用两项研究中的数字。

## 仓库结构

```
.
├── analysis/                  # 复现脚本（需在该目录内运行）
│   ├── prep_public.py         # 原始 CSV/ARFF -> edge_v8.npz / ton_v8.npz / ton_rs_v8.npz
│   ├── train_public.py        # 研究 I：九种配置 x 五个种子
│   ├── train_edge15.py        # 15 类攻击类型分解（补充表 S1）
│   ├── merge_edge.py          # 合并种子/变体结果分片
│   ├── analyze_v8.py          # 聚合 -> summary.json
│   ├── shap_consistency.py    # Expected Gradients 归因审计（使用 ../code）
│   ├── shap_digest.py         # shap_consistency.json 的紧凑摘要
│   ├── pi_models_train.py     # 研究 II：十种设备端模型 -> pi_bundle/
│   ├── pi_bench_run.py        # 逐窗口设备基准
│   ├── pi_frozen_bench.py     # 冻结产物的重复计时
│   ├── check_mcnemar_pi.py    # 设备端配对 McNemar 检验
│   ├── extra_traces.py        # 前瞻性在线轨迹生成
│   ├── online_agg.py          # 聚合在线轨迹 -> online_summary.json
│   ├── online_cohort8.py      # 八条轨迹的队列聚合
│   ├── make_tables.py         # 所有论文表格（中英 + 补充）来自 results/
│   ├── make_figs.py           # 所有论文图来自 results/
│   ├── make_supp.py           # 补充材料叙述性表格
│   ├── results/               # 所有结果 JSON/NPZ（每个数字的证据）
│   ├── pi_bundle/             # 导出的设备端推理包（权重 + 标准化器）
│   ├── online_traces/         # 10 条轨迹 + 仅正常流量运行（原始日志 + 报告）
│   ├── shap/                  # 按检查点、按背景的归因值
│   ├── models/                # 研究 I 种子 42 检查点（归因输入）
│   └── data/                  # prep_report.json；下载的预构建 npz 放此处
├── code/                      # 共享模型定义与剪枝例程
│   ├── model.py               # LightCNN1D
│   └── prune.py               # L1 通道剪枝
├── testbed_b/                 # 测试床特征模式、配置与采集脚本
│   ├── data/pcap/             # 400 个原始抓包（5 类 x 80 轮），约 98 MB
│   ├── data/labels/           # 400 个逐会话事件标签文件（约 0.2 MB）
│   ├── data/features/         # testbed_b.npz、划分、冻结权重、SHAP 包
│   ├── results/
│   │   └── capture_manifest.json  # 供 build_dataset.py 使用的 400 会话索引
│   ├── scripts/               # 采集、特征提取、在线推理、SHAP
│   ├── feature_schema.json    # 32 特征模式
│   └── config.json
├── paper_v8/                  # 用于重新生成表格/图的输出目录
│   ├── figs/                  # 包含 fig6_testbed.png（静态照片图）
│   ├── tables_en/  tables_zh/  supplementary/
├── static/                    # 非脚本生成的静态表格
│   └── tab_s11.tex            # 补充表 S11（文献对比矩阵）
├── docs/                      # （见下文）结果映射与复现说明
├── ZENODO.md                  # 数据来源、LFS 文件与 SHA-256 校验和
└── LICENSE, CITATION.cff, requirements.txt, .gitattributes, .gitignore
```

## 数据：提交与未提交的内容

**复现论文所需的全部数据都已在本仓库中。** 大型公开基准文件超过 GitHub 单文件 100 MB 限制，通过 **Git LFS** 存储（普通 `git clone` 只会拉到 LFS 指针；装好 git-lfs 后运行 `git lfs pull`，或安装 git-lfs 后直接 clone 即自动拉取真实文件）：

| 文件 | 大小 | 用途 | 来源 |
|---|---|---|---|
| `data/cleaned-Edge-IIoTset.arff` | ~388 MB | 原始基准（原始数据） | Edge-IIoTset，Ferrag 等；LFS |
| `data/train_test_network.csv` | ~28 MB | 原始 TON-IoT（原始数据） | TON-IoT，Moustafa；LFS |
| `analysis/data/edge_v8.npz` | ~379 MB | 预处理后的 Edge-IIoTset | `prep_public.py` 输出；LFS |
| `analysis/data/ton_v8.npz` | ~32 MB | 预处理后的 TON-IoT | `prep_public.py` 输出；LFS |
| `analysis/data/ton_rs_v8.npz` | ~32 MB | 按行分层的敏感性划分 | `prep_public.py` 输出；LFS |

原始与预处理两种形式都提供，因此研究 I 既可从原始数据重建划分（`prep_public.py`），也可直接用已提交的 `.npz` 训练。`ZENODO.md` 记录了校验和与原始数据集引用。

所有**结果文件**（`analysis/results/*.json`、`*.npz`）、设备端推理包、在线轨迹与归因值均作为普通 Git 对象提交。利用这些文件，无需重新训练即可重新生成论文中的每一个数字（见下文“重新生成表格与图”）。

自建测试床的数据则**完整提交**：400 个原始抓包（`testbed_b/data/pcap/`）、对应的事件标签（`testbed_b/data/labels/`）、400 会话索引（`testbed_b/results/capture_manifest.json`）以及提取好的特征表（`testbed_b/data/features/testbed_b.npz`）。由这些原始数据运行 `build_dataset.py` 即可精确重建特征表（已验证逐字节一致）。从头复现研究 II 不需要任何外部下载。

## 环境要求

- Python 3.10–3.13
- PyTorch 2.4+（CUDA 可选，但强烈推荐用于训练）、NumPy、scikit-learn、pandas、scipy、matplotlib、shap、joblib、xgboost
- `pip install -r requirements.txt`

## 复现

所有命令均**在 `analysis/` 目录内**运行，以便相对路径与原实验一致。

### 层级 1 —— 从已提交结果重新生成所有表格与图（快速，仅 CPU）

```bash
cd analysis
python make_tables.py     # -> ../paper_v8/{tables_en,tables_zh,supplementary}/*.tex（表 3-10、S7-S10）
python make_supp.py       # -> ../paper_v8/supplementary/*.tex（S1-S6）
python make_figs.py       # -> ../paper_v8/figs/*.png（图 1-5、7-8）
```

这将直接从 `analysis/results/*.json` 重建全部数据驱动表格（正文表 3-10、补充表 S1-S10）和所有生成图，并复现论文中报告的每一个数字。`fig6_testbed.png`（静态照片）和 `static/tab_s11.tex`（静态文献矩阵表）按原样收录，无需生成。

### 层级 2 —— 验证统计检验

```bash
cd analysis
python check_mcnemar_pi.py    # 设备端配对 McNemar，基于导出的预测
python online_cohort8.py      # 八条轨迹的合并 vs 逐轨迹均值
python shap_digest.py         # 归因审计摘要
```

### 层级 3 —— 从原始数据重建结果（完整训练；推荐 GPU）

所需数据均已在仓库中：`../data/`（原始）和 `analysis/data/`（预处理 `.npz`），均通过 Git LFS 存储（请先确保已运行 `git lfs pull`）。若直接使用已提交的 `.npz`，可跳过 `prep_public.py` 这一步。

```bash
cd analysis
python prep_public.py                       # 原始 -> data/{edge,ton,ton_rs}_v8.npz
python train_public.py --dataset edge       # 以及：ton, ton_rs
python train_edge15.py                      # 15 类分解
python merge_edge.py                        # 合并种子分片
python analyze_v8.py                        # -> results/summary.json
python shap_consistency.py                  # -> results/shap_consistency.json
python pi_models_train.py                   # -> pi_bundle/ 和 pi_models.json
python pi_bench_run.py && python pi_frozen_bench.py
python check_mcnemar_pi.py
python online_agg.py && python online_cohort8.py
python make_tables.py && python make_figs.py
```

若要从原始抓包重建研究 II 的特征表（离线，无需板卡）：

```bash
cd ../testbed_b
python scripts/build_dataset.py    # data/pcap/ + data/labels/ + results/capture_manifest.json -> data/features/testbed_b.npz
```

`../testbed_b/scripts/` 下的原始在线采集脚本指向 Raspberry Pi 主机（`/home/lk/testbed_b`），仅作为数据采集流程的参考提供；所得轨迹已提交在 `analysis/online_traces/` 下。

## 结果映射（论文编号 → 文件）

| 论文条目 | 源文件 |
|---|---|
| 表 3–4（基线，研究 I） | `analysis/results/public_edge.json`, `public_ton.json`, `public_ton_rs.json` |
| 表 5–6（配置、种子、配对检验） | `analysis/results/summary.json`, `edge_type15.json` |
| 表 7（归因审计） | `analysis/results/shap_consistency.json` |
| 表 9（设备模型比较） | `analysis/results/pi_models.json`, `pi_bench.json`, `pi_frozen_bench.json` |
| 表 10（在线结果） | `analysis/results/online_summary.json`, `online_cohort8.json` |
| 补充 S3/S7/S9（McNemar） | `analysis/results/pi_mcnemar_device.json`, `summary.json`, `results/pi_preds/` |
| 补充 S5（归因对比） | `analysis/results/shap_consistency.json`, `shap_top_features.json` |
| 图 1–8 | `analysis/make_figs.py` + 上述结果文件 |

## 已知限制

- 设备比较测量的是完整软件堆栈的峰值 RSS，而非仅模型张量；论文中已说明。
- `analysis/models/` 中的 `trained` 检查点是研究 I 种子 42 的模型，用作归因输入；冻结的部署产物是 `analysis/pi_bundle/cnn_deployed.npz`。
- 公开基准与自建测试床的结果未做合并，论文中已说明。

## 许可与引用

代码：MIT（见 `LICENSE`）。数据：源数据集条款见 `ZENODO.md`。如使用本代码，请通过 `CITATION.cff` 引用论文。
