"""Predeclared paired article analysis. Regenerate from per-question metrics."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from positions import HOLDOUT,LONG,MODES,SHORT


def read(root):
    records=[]
    questions=set()
    sources=set()
    for topic in HOLDOUT:
        data=json.loads((root/f"topic-{topic:02d}.json").read_text())
        assert data["topic"]==topic and len(data["questions"])==8
        questions.update(data["questions"])
        assert not sources.intersection(data["source"])
        sources.update(data["source"])
        for file,digest in data["code"].items():
            assert hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()==digest
        for size in (SHORT,LONG):
            rows=data["choices"][str(size)]
            assert len(rows)==8 and len(np.unique(rows))<=12
            assert all(len(b)==len(set(b))==4 and sorted(b)==b and 0<=min(b)<=max(b)<size//64 for b in rows)
        for mode in MODES:
            metrics=data["modes"][mode]
            assert len(metrics["f1"])==len(metrics["em"])==8
            assert all(0<=v<=1 for v in metrics["f1"]) and set(metrics["em"])<={0,1}
        records.append(data)
    assert len(records)==24 and len(questions)==192
    return records


def main(root):
    records=read(root)
    f={m:np.array([np.mean(r["modes"][m]["f1"]) for r in records]) for m in MODES}
    for m in MODES:
        print(m,"EM",np.mean([r["modes"][m]["em"] for r in records]),"F1",f[m].mean())
    samples=np.random.default_rng(973).integers(0,24,size=(10000,24))
    rows=[]
    for a,b in (("rotate","original"),("shift","short"),("trim","original"),
                ("rotate","trim"),("rotate","fresh"),("rotate","dense"),
                ("original","short"),("original","shift")):
        d=f[a]-f[b]
        lo,hi=np.quantile(d[samples].mean(1),[.025,.975])
        rows.append(dict(left=a,right=b,left_f1=f[a].mean(),right_f1=f[b].mean(),
                         delta=d.mean(),low=lo,high=hi,wins=sum(d>0),ties=sum(d==0)))
        print(a,b,"difference",d.mean(),lo,hi,"wins",sum(d>0))
    with (root/"summary.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
