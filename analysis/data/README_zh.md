# 预处理基准数据（Git LFS）

[English version](README.md)

`edge_v8.npz`（约 379 MB）、`ton_v8.npz`（约 32 MB）与 `ton_rs_v8.npz`（约 32 MB）超过 GitHub 单文件 100 MB 限制，通过 Git LFS 存储（运行 `git lfs pull` 获取）。也可用 `analysis/prep_public.py` 从原始数据集重建。`prep_report.json`（供 `make_tables.py` 使用的划分统计）作为普通文件提交。校验和见 `../../ZENODO.md`。
