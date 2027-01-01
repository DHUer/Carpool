"""Separate header displacement from displacement between context and question."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from gap_control import CONDITIONS
from positions import HOLDOUT, SHORT


def main(root,source):
    topics=[]
    for i in HOLDOUT:
        r=json.loads((root/f"gap-{i:02d}.json").read_text())
        ref=json.loads((source/f"topic-{i:02d}.json").read_text())
        assert r["topic"]==i and r["choices"]==ref["choices"][str(SHORT)]
        assert r["modes"]["base"]==ref["modes"]["short"]
        assert r["modes"]["after"]==ref["modes"]["shift"]
        for f,digest in r["code"].items():
            assert hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()==digest
        for name in CONDITIONS:
            assert len(r["modes"][name]["f1"])==8
            assert all(0<=x<=1 for x in r["modes"][name]["f1"])
            assert 0<=r["changes"][name]<=8
        topics.append(r)
    sample=np.random.default_rng(936).integers(0,24,size=(10000,24))
    rows=[]
    def f1(mode):
        return np.array([np.mean(r["modes"][mode]["f1"]) for r in topics])
    for mode in CONDITIONS:
        diff=f1(mode)-f1("base")
        lo,hi=np.quantile(diff[sample].mean(1),[.025,.975])
        row=dict(condition=mode,mean=f1(mode).mean(),delta=diff.mean(),low=lo,high=hi,
                 em=np.mean([r["modes"][mode]["em"] for r in topics]),
                 changes=sum(r["changes"][mode] for r in topics))
        print(mode,*[round(float(x),5) for x in list(row.values())[1:]])
        rows.append(row)
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
