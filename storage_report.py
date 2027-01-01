"""Verify read plans and aggregate across articles, taking medians within article."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from storage import plan

root, traces = map(Path,sys.argv[1:])
digest = hashlib.sha256(Path(__file__).with_name("storage.py").read_bytes()).hexdigest()
policies = ("individual","cap12","cap8")
access = ("private","union","bridge","dense")
cells = {(p,a):[] for p in policies for a in access}
for i in range(48):
    run = json.loads((root/f"storage-{i:02d}.json").read_text())
    trace = traces/f"article-{i:02d}.json"
    assert run["provenance"]["code"] == digest
    assert run["provenance"]["trace"] == hashlib.sha256(trace.read_bytes()).hexdigest()
    ref = json.loads(trace.read_text())["policies"]
    assert len(run["runs"])==36
    count,*shape = run["shape"]
    assert count==ref["dense"]["union"]
    for (p,a),data in cells.items():
        rows = [sorted(r) for r in ref[p]["blocks"]]
        spans,index = plan(rows,count,a)
        order = [b for start,end in spans for b in range(start,end)]
        assert [order[j] for j in index]==sum(rows,[])
        size = int(np.prod(shape))*2*len(order)
        r = [v for v in run["runs"] if (v["policy"],v["access"])==(p,a)]
        assert sorted(v["rep"] for v in r)==[0,1,2]
        assert all(v["reads"]==len(spans) and v["bytes"]==size and v["ms"]>0 for v in r)
        data.append([size/2**20,len(spans),np.median([v["ms"] for v in r])])
sample = np.random.default_rng(42).integers(0,48,size=(10000,48))
report = []
for (p,a),data in cells.items():
    mb,n,t = np.array(data).T
    ref = np.array(cells[p,"dense"])[:,2]
    ratio = t[sample].sum(1)/ref[sample].sum(1)
    lo,hi = np.quantile(ratio,[.025,.975])
    result = dict(policy=p,access=a,MiB=mb.mean(),reads=n.mean(),ms=t.mean(),
                  relative=t.sum()/ref.sum(),lo=lo,hi=hi,wins=int((t<ref).sum()))
    print(p,a,*[round(float(v),3) for v in list(result.values())[2:]])
    report.append(result)
with (root/"summary.csv").open("w",newline="") as f:
    w = csv.DictWriter(f,fieldnames=report[0],lineterminator="\n")
    w.writeheader()
    w.writerows(report)
