"""Compare service time on identical groups of eight requests."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root,ref=map(Path,sys.argv[1:])
methods=["union","private","dense","compact"]
data={m:[] for m in methods}
for i in range(48):
    record=json.loads((root/f"serve-{i:02d}.json").read_text())
    for name,digest in record["code"].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()==digest
    assert sorted(m["method"] for m in record["runs"])==sorted(methods)
    primary=json.loads((ref/f"article-{i:02d}.json").read_text())["policies"]["cap12"]
    alt=json.loads((ref/f"context-{i:02d}.json").read_text())["records"]["cap12"]["compact"]
    for r in record["runs"]:
        expected=alt if r["method"]=="compact" else primary
        assert all(r[k]==expected[k] for k in ("em","f1"))
        assert r["blocks"]==primary["blocks"]
        assert 0<r["plan_ms"]<r["ttft_ms"]<r["elapsed_ms"]
        data[r["method"]].append(r)
sample=np.random.default_rng(42).integers(0,48,size=(10000,48))
result=[]
for key in ("ttft_ms","elapsed_ms"):
    base=np.array([r[key] for r in data["union"]])
    for name in methods:
        values=np.array([r[key] for r in data[name]])
        ratios=base[sample].sum(1)/values[sample].sum(1)
        lo,hi=np.quantile(ratios,[.025,.975])
        row=dict(metric=key,method=name,mean_ms=values.mean(),median_ms=np.median(values),
                 union_relative=base.sum()/values.sum(),lo=lo,hi=hi,wins=int(sum(base<values)))
        result.append(row)
        print(key,name,*[round(float(x),4) for x in list(row.values())[2:]])
with (root/"summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=result[0],lineterminator="\n")
    w.writeheader()
    w.writerows(result)
