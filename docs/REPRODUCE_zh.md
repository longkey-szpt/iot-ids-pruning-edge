# 复现说明

[English version](REPRODUCE.md)

## 你需要哪个层级？

- **验证论文中的数字与图**（无需训练，仅 CPU，数分钟）：README 中的层级 1。所有证据均已提交；`make_tables.py`、`make_supp.py` 与 `make_figs.py` 可从结果文件逐字节一致地重新生成论文的表格与图。
- **重新运行统计检验**（仅 CPU）：层级 2。`check_mcnemar_pi.py`、`online_cohort8.py`、`shap_digest.py`。
- **从原始数据重新训练**（强烈推荐 GPU，数小时）：层级 3。需要 `ZENODO.md` 中的大型数据文件。

## 固定协议要素（若想得到已发表的数字，请勿更改）

| 项目 | 取值 |
|---|---|
| 种子 | 42, 123, 777, 2024, 2025 |
| 训练 | Adam，小批大小 4096，每阶段 60 轮次 |
| 阶段预算 | A/F/E 从头训练（60 轮次）；B1/B2/C1/C2/R1 在父模型 A 上再微调 60 轮次（累计 120） |
| 剪枝 | L1 通道剪枝，r=0.5，最小通道数 8（`code/prune.py`） |
| 设备比较 | 相同五个划分，每模型一个进程，延迟包含标准化 + 前向传播，RSS = VmHWM |
| 在线 | 十条 280 秒轨迹（种子 307/409 为早期，503–519 为八条新轨迹），外加 1,800 秒仅正常流量运行（种子 601） |
| 统计 | 配对种子差异使用 t(df=4)；McNemar 使用截断连续性校正；Wilson 区间 |

## 依赖顺序

```
prep_public.py -> {edge,ton,ton_rs}_v8.npz
  -> train_public.py / train_edge15.py -> 种子分片
  -> merge_edge.py -> analyze_v8.py -> summary.json
  -> shap_consistency.py（使用 ../code/model.py, ../models/）-> shap_consistency.json
testbed_b/scripts/build_dataset.py（使用 testbed_b/data/pcap/*.pcap + data/labels/*.jsonl
  + results/capture_manifest.json）-> testbed_b/data/features/testbed_b.npz
pi_models_train.py（使用 ../testbed_b/data/features/testbed_b.npz）-> pi_bundle/
  -> pi_bench_run.py / pi_frozen_bench.py -> pi_bench.json, pi_frozen_bench.json
  -> check_mcnemar_pi.py -> pi_mcnemar_device.json
extra_traces.py -> online_traces/ -> online_agg.py -> online_summary.json -> online_cohort8.py
{summary, shap_consistency, pi_*, online_*}.json -> make_tables.py（表 3-10、S7-S10）、
                                                   make_supp.py（S1-S6）、make_figs.py（图 1-5、7-8）
tab_s11.tex（静态文献矩阵表）与 fig6_testbed.png（静态照片）按原样收录，无需生成。
```

`make_tables.py`、`make_supp.py` 与 `make_figs.py` 可随时安全重跑；它们只读取结果并写入 `paper_v8/` 输出目录。

## 依赖主机的脚本

`pi_online.py`、`pi_bench_run.py` 与 `pi_frozen_bench.py` 包含原始 Raspberry Pi 的主机路径（`/home/lk/testbed_b/...`）。这些是采集与板载基准的驱动；其输出（轨迹、基准 JSON）已提交，因此无需运行它们即可复现论文。如果确实要在板卡上重跑，请将这些文件顶部的 `UP` 常量改为你自己的路径。

## 验证

克隆后，快速检查已提交的证据是否完整：

```bash
cd analysis
python make_tables.py && python make_supp.py && python make_figs.py
# 应打印生成的表格/图列表且无错误
python shap_digest.py
```

完整的数字到文件映射见 `docs/RESULTS.md`。
