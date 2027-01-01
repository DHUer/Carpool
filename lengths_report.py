"""Paired topic-level analysis of the length sweep."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from lengths import LENGTHS,PATHS,TOPICS
from storage import plan


def validate(data,topic):
    assert data["topic"]==topic and len(data["runs"])==len(PATHS)*len(LENGTHS)
    for name,digest in data["code"].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest
    assert data["shape"]==[256,24,2,2,64,64] and data["original"]<=min(LENGTHS)
    assert len(data["question_ids"])==len(data["gold"])==8
    cells={(r["size"],r["method"]):r for r in data["runs"]}
    for size in LENGTHS:
        ref=cells[size,"union"]
        for method in PATHS:
            r=cells[size,method]
            blocks=r["blocks"]
            assert len(blocks)==8
            assert all(len(b)==len(set(b))==4 and sorted(b)==b and 0<=min(b)<=max(b)<size//64 for b in blocks)
            spans,ix=plan(blocks,size//64,"union" if method=="unrestricted" else method)
            assert len(ix)==32 and r["reads"]==len(spans)
            assert r["bytes"]==sum(z-a for a,z in spans)*786432
            assert 0<r["planning"]<r["first"]<r["ms"]
            assert len(r["f1"])==len(r["em"])==8 and all(0<=x<=1 for x in r["f1"])
            if method!="unrestricted":
                assert len(np.unique(blocks))<=12
                assert all(r[key]==ref[key] for key in ("blocks","em","f1"))
            r["covered"]=np.mean([set(g)<=set(b) for g,b in zip(data["gold"],blocks)])
    return cells


def main(root):
    topics=[]
    papers=set()
    ids=set()
    for i in TOPICS:
        data=json.loads((root/f"topic-{i:02d}.json").read_text())
        assert not papers.intersection(data["source_papers"])
        papers.update(data["source_papers"])
        ids.update(data["question_ids"])
        topics.append(validate(data,i))
    assert len(ids)==192
    sample=np.random.default_rng(427).integers(0,len(topics),size=(10000,len(topics)))
    result=[]
    def values(size,method,key):
        return np.array([np.mean(t[size,method][key]) for t in topics])
    for size in LENGTHS:
        for method in PATHS:
            row=dict(tokens=size,path=method)
            for key in ("bytes","reads","planning","first","ms","covered","em","f1"):
                row[key]=values(size,method,key).mean()
            for key in ("first","ms"):
                num=values(size,"union",key)
                den=values(size,method,key)
                lo,hi=np.quantile(num[sample].sum(1)/den[sample].sum(1),[.025,.975])
                row.update({key+"_ratio":num.sum()/den.sum(),key+"_lo":lo,key+"_hi":hi})
            diff=values(size,"union","f1")-values(size,method,"f1")
            lo,hi=np.quantile(diff[sample].mean(1),[.025,.975])
            row.update(delta=diff.mean(),delta_lo=lo,delta_hi=hi)
            result.append(row)
            print(size,method,*[round(float(x),4) for x in list(row.values())[2:]])
    for method in PATHS:
        diff=values(max(LENGTHS),method,"f1")-values(min(LENGTHS),method,"f1")
        print("F1 length difference",method,diff.mean(),np.quantile(diff[sample].mean(1),[.025,.975]))
    with (root/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=result[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__=="__main__":
    main(Path(sys.argv[1]))
