# 结果映射：每个论文数字对应的源文件

[English version](RESULTS.md)

除特别说明外，所有文件位于 `analysis/results/` 下。数值除非另行说明均为 macro-F1。`make_tables.py` 与 `make_figs.py` 直接读取这些文件，因此表格与图是从数据重新生成的，而非硬编码。

## 研究 I —— 公开基准

| 论文表格 | 内容 | 来源 |
|---|---|---|
| 表 3（协议） | 划分数量、去重、分组分配 | `data/prep_report.json` |
| 表 4（基线） | Edge、TON、TON-row 上的 LogReg / RF / XGBoost / MLP | `public_edge.json`, `public_ton.json`, `public_ton_rs.json` |
| 表 5（配对种子差异） | 配置间的配对差异 | `summary.json`（`public.paired`） |
| 表 6（九种配置 x 5 种子） | A/F/B1/B2/C1/C2/R1/E_bal/E_plain | `summary.json`（`public.*`），S1 见 `edge_type15.json` |
| 表 7（归因审计） | Spearman、top-k、余弦、保真度 | `shap_consistency.json` |
| 补充 S1 | 15 类分解 | `edge_type15.json` |
| 补充 S3 | 逐种子 macro-F1 | `summary.json`，由 `merge_edge.py` 合并的种子分片 |
| 补充 S7 | 公开基准 McNemar | `summary.json`（`mcnemar`），`results/preds/` |
| 补充 S10 | 特征顺序对照 | `public_edge.json`（`order_control`） |

主要基线（种子 42）：Edge-IIoTset 上 XGBoost 0.9661、RandomForest 0.9566、MLP 0.8548；TON-IoT 上 RandomForest 0.9342、XGBoost 0.9258、MLP 0.7339。

## 研究 II —— 自建测试床

| 论文表格 | 内容 | 来源 |
|---|---|---|
| 表 8（协议） | 窗口、标签、审计、划分 | `data/prep_report.json`, `../testbed_b/config.json` |
| 表 9（设备比较） | 十种模型：F1、延迟、RSS、大小 | `pi_models.json`, `pi_bench.json`, `pi_frozen_bench.json` |
| 表 10（在线结果） | 逐轨迹 + 合并 + 仅正常流量 | `online_summary.json`, `online_cohort8.json` |
| 补充 S6 | 三次重复设备计时 | `pi_frozen_bench.json` |
| 补充 S8 | 逐轨迹前瞻性结果 | `online_summary.json`, `online_cohort8.json`, `../online_traces/*/report.json` |
| 补充 S9 | 设备端配对 McNemar | `pi_mcnemar_device.json`, `pi_preds/` |

关键设备数据：冻结的 CNN 部署产物 `pi_bundle/cnn_deployed.npz`（41,605 参数、217,344 FLOPs、174,836 字节、MD5 前缀 87fb713fa02d）；重新训练的五折 `r=0.5` 模型 `pi_bundle/cnn_pruned_r50.npz`（174,780 字节、MD5 前缀 8c1ed51c0938）。这是两个不同的文件，在表 9 中分别列于不同行。

## 归因

- 研究 I（Expected Gradients / GradientSHAP，八个检查点，两种背景）：`shap_consistency.json`、`shap_top_features.json`，以及 `../shap/phi_{group}_bg{0,1}.npz` 中的逐检查点数组。
- 研究 II（设备端 KernelSHAP，2,112 个 coalition，十个锚点）：`../testbed_b/results/shap_pi_report.json`、`shap_pi_result_pi.json`、`shap_pi_result_ws.json`，以及 `../testbed_b/data/features/shap_pi_*` 包（`shap_pi_bundle.npz`、`shap_pi_anchors.json`）和 `../testbed_b/scripts/shap_pi.py` 中的协议。这些支撑第 V-E 节与补充 S3/S8。

## 图

`make_figs.py` 从结果文件生成图 1–5、7、8。图 6（测试床照片/流程图的静态图）以 `../paper_v8/figs/fig6_testbed.png` 收录。
