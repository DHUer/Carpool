import csv
import sys
import numpy as np

with open(sys.argv[1]) as f:
    data=list(csv.DictReader(f))
papers=sorted({r["paper"] for r in data})
assert len(data)==len(papers)*8
lengths=[int(r["tokens"]) for r in data[::8]]
print("articles",len(papers),"tokens min median max",min(lengths),np.median(lengths),max(lengths))
sample=np.random.default_rng(42).integers(0,len(papers),size=(10000,len(papers)))
for cap in (8,12):
    def get(name):
        d={r["paper"]:r for r in data if r["policy"]==name and int(r["cap"])==cap}
        return np.array([[float(d[p][k]) for k in ("union","recall","any_hit","complete")] for p in papers])
    for name in ("greedy","pooled","round_robin","individual"):
        x=get(name)
        diff=get("greedy")[:,1]-x[:,1]
        print(cap,name,x.mean(0).round(5),"greedy recall delta",round(float(diff.mean()),5),
              np.quantile(diff[sample].mean(1),[.025,.975]).round(5))
