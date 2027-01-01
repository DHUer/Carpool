"""Paired article bootstrap. Questions sharing a context stay together."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

POLICIES = ("dense","random","common","cap8","cap12","individual")


def read(root):
    digest = hashlib.sha256(Path(__file__).with_name("qa.py").read_bytes()).hexdigest()
    articles = []
    seen = set()
    for i in range(48):
        data = json.loads((root/f"article-{i:02d}.json").read_text())
        assert data["article"] == i and data["code"] == digest
        assert len(data["ids"]) == len(data["evidence"]) == 8
        seen.update(data["ids"])
        policies = data["policies"]
        size = policies["dense"]["union"]
        for name in POLICIES:
            p = policies[name]
            union = set()
            for j,blocks in enumerate(p["blocks"]):
                assert len(blocks) == len(set(blocks)) == (size if name=="dense" else 4)
                assert min(blocks)>=0 and max(blocks)<size
                union.update(blocks)
                assert p["covered"][j] == int(set(data["evidence"][j]) <= set(blocks))
            assert len(union) == p["union"] <= {"cap8":8,"cap12":12,"common":4}.get(name,size)
            for key in ("blocks","covered","em","f1"):
                assert len(p[key]) == 8
            assert all(0<=v<=1 for v in p["f1"])
        articles.append(policies)
    assert len(seen)==384
    return articles


def main(root):
    articles = read(root)
    sample = np.random.default_rng(42).integers(0,len(articles),size=(10000,len(articles)))
    def values(name, metric):
        return np.array([np.mean(a[name][metric]) for a in articles])
    rows = []
    for name in POLICIES:
        row = dict(policy=name)
        for key in ("union","covered","em","f1"):
            row[key] = float(values(name,key).mean())
        for reference in ("individual","dense"):
            d = values(name,"f1") - values(reference,"f1")
            low, high = np.quantile(d[sample].mean(1),[.025,.975])
            row.update({reference+"_delta":d.mean(), reference+"_lo":low, reference+"_hi":high})
        print(name, *[round(float(x),4) for x in list(row.values())[1:]])
        rows.append(row)
    with (root/"summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("Dense block counts", min(values("dense","union")), max(values("dense","union")))
    for name in ("common","cap8","cap12","individual"):
        a = np.array([r[name]["covered"] for r in articles],dtype=bool)
        b = np.array([r[name]["f1"] for r in articles])
        print(name, "F1 covered and uncovered", b[a].mean(), b[~a].mean())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
