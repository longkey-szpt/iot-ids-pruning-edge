# 原始基准数据（Git LFS）

[English version](README.md)

用于通过 `analysis/prep_public.py` 重建预处理划分的原始数据集已通过 Git LFS 收录于此：

- `cleaned-Edge-IIoTset.arff`（约 388 MB）
- `train_test_network.csv`（约 28 MB）

两者超过 GitHub 单文件限制，普通 clone 只会拉到 LFS 指针，需运行 `git lfs pull` 获取真实文件。来源、条款与 SHA-256 校验和见 `../ZENODO.md`。`features/` 子目录存放作为普通文件提交的测试床特征表（较小，用于研究 II）。
