#!/usr/bin/env python3
"""Merge the tagged Edge run (_b: seeds 2024, 2025) into the main public_edge.json and
rename the tagged prediction / model files to the untagged convention."""
from __future__ import annotations

import glob
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PRED = os.path.join(RES, "preds")
MOD = os.path.join(HERE, "models")
TAG = sys.argv[1] if len(sys.argv) > 1 else "_b"
DS = sys.argv[2] if len(sys.argv) > 2 else "edge"


def main():
    main_p = os.path.join(RES, f"public_{DS}.json")
    tag_p = os.path.join(RES, f"public_{DS}{TAG}.json")
    if not os.path.isfile(tag_p):
        print("missing", tag_p); return
    a = json.load(open(main_p, encoding="utf-8")) if os.path.isfile(main_p) else {"dataset": DS, "groups": {}, "baselines": {}, "order_control": {}, "seeds": []}
    b = json.load(open(tag_p, encoding="utf-8"))
    added = 0
    for g, d in b.get("groups", {}).items():
        a["groups"].setdefault(g, {})
        for s, rec in d.items():
            if s not in a["groups"][g]:
                a["groups"][g][s] = rec
                added += 1
    for k in ("class_names", "split"):
        if k in b and a.get(k) != b.get(k):
            print("WARN mismatch in", k, a.get(k), b.get(k))
    a["seeds"] = sorted({int(s) for g in a["groups"] for s in a["groups"][g]})
    # tagged -> untagged files
    np_, nm = 0, 0
    for f in glob.glob(os.path.join(PRED, f"{DS}_*{TAG}.npz")):
        dst = f[:-len(TAG + ".npz")] + ".npz"
        shutil.copy(f, dst); np_ += 1
    for f in glob.glob(os.path.join(MOD, f"{DS}_*{TAG}.pt")):
        dst = f[:-len(TAG + ".pt")] + ".pt"
        shutil.copy(f, dst); nm += 1
    tmp = main_p + ".tmp"
    json.dump(a, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    os.replace(tmp, main_p)
    print(f"merged {added} group-seed records; seeds now {a['seeds']}; copied {np_} pred files, {nm} model files")


if __name__ == "__main__":
    main()
