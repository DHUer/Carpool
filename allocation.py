"""Validate selections against lexical scores and bound each article's optimum."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from transformers import AutoTokenizer
from qa import SHA, BLOCK, K, workload, scores, select
from runtime import MODEL, REV


def audit(s, cap):
    ranking = np.argsort(-s,axis=1,kind="stable")
    total = np.take_along_axis(s,ranking[:,:K],axis=1).sum(1,keepdims=True)
    u = s/np.maximum(total,1e-12)
    def value(ids):
        return np.take_along_axis(u,ids,axis=1).sum()/len(u)
    ids = select(s,cap)
    pooled = np.argsort(-u.sum(0),kind="stable")[:cap]
    pooled_ids = np.array([[b for b in row if b in pooled][:K] for row in ranking])
    # At any partial set, adding the best cap marginal gains upper-bounds OPT.
    upper = value(ranking[:,:K])
    partial = []
    for _ in range(min(cap+1,s.shape[1])):
        def objective(idx):
            return np.sort(u[:,idx],axis=1)[:,-K:].sum()/len(u)
        current = objective(partial)
        gains = np.array([objective(partial+[j])-current if j not in partial else 0
                          for j in range(s.shape[1])])
        upper = min(upper,current+np.sort(gains)[-cap:].sum())
        if len(partial)==cap or gains.max()<1e-12:
            break
        partial.append(int(np.argmax(gains)))
    assert upper+1e-9 >= max(value(ids),value(pooled_ids))
    return ids, pooled_ids, dict(greedy=value(ids), pooled=value(pooled_ids), upper=upper)


def main():
    path = Path(os.environ["SQUAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    tok = AutoTokenizer.from_pretrained(sys.argv[2] if len(sys.argv)>2 else MODEL, revision=REV)
    root = Path(sys.argv[1])
    rows = []
    for i,article in enumerate(json.loads(path.read_text())["data"]):
        tokens, questions, evidence = workload(article,tok)
        blocks = [tok.decode(tokens[j:j+BLOCK]) for j in range(0,len(tokens),BLOCK)]
        s = scores(blocks,[q["question"] for q in questions])
        trace = json.loads((root/f"article-{i:02d}.json").read_text())
        assert trace["evidence"]==evidence and trace["ids"]==[q["id"] for q in questions]
        for cap,policy in ((4,"common"),(8,"cap8"),(12,"cap12")):
            ids, pooled, metrics = audit(s,cap)
            assert trace["policies"][policy]["blocks"]==ids.tolist()
            rows.append(dict(article=i, cap=cap, **metrics,
                             greedy_coverage=np.mean(trace["policies"][policy]["covered"]),
                             pooled_coverage=np.mean([set(e)<=set(b) for e,b in zip(evidence,pooled)])))
    for cap in (4,8,12):
        print(cap, *[round(float(np.mean([r[k] for r in rows if r["cap"]==cap])),4)
                     for k in ("greedy","pooled","upper","greedy_coverage","pooled_coverage")])
    with (root/"allocation.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
