# Raw benchmark data (Git LFS)

[中文版](README_zh.md)

The original datasets used to rebuild the preprocessed splits with
`analysis/prep_public.py` are included here via Git LFS:

- `cleaned-Edge-IIoTset.arff` (~388 MB)
- `train_test_network.csv` (~28 MB)

They exceed GitHub's per-file limit, so a plain clone fetches LFS pointers only;
run `git lfs pull` to fetch the real files. See `../ZENODO.md` for sources, terms and
SHA-256 checksums. The `features/` subdirectory holds the testbed feature tables
(committed as regular files, used by Study II).
