"""Out-of-domain evidence retrieval test over full research paper text."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np
from transformers import AutoTokenizer

from qa import BLOCK,K,scores,select
from runtime import MODEL, REV

SHA="a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a"


def workload(paper,tok):
    # Preserve paragraph order. Limit annotation ambiguity by requiring unique matches.
    paragraphs=[p for section in paper["full_text"] for p in section["paragraphs"] if p.strip()]
    if len(paper["qas"])<4:
        return
    ids=[]
    mapping={}
    for p in paragraphs:
        start=len(ids)
        ids.extend(tok.encode(p,add_special_tokens=False))
        mapping[p]=range(start,len(ids)) if p not in mapping else None
        ids.extend(tok.encode("\n\n"))
    if len(ids)<12*BLOCK:
        return
    questions=[]
    for q in paper["qas"]:
        for annotation in q["answers"]:
            a=annotation["answer"]
            evidence=a["evidence"]
            if not a["unanswerable"] and evidence and all(mapping.get(p) for p in evidence):
                token_ids=sorted({t for p in evidence for t in mapping[p]})
                questions.append((q["question"],np.array(token_ids)//BLOCK))
                break
        if len(questions)==4:
            return ids,questions


def policies(s,cap):
    rank=np.argsort(-s,axis=1,kind="stable")
    yield "individual",rank[:,:K]
    yield "greedy",select(s,cap)
    u=s/np.maximum(np.take_along_axis(s,rank[:,:K],axis=1).sum(1,keepdims=True),1e-12)
    pooled=np.argsort(-u.sum(0),kind="stable")[:cap]
    # One candidate per question per round, in dataset order, skipping duplicates.
    rr=list(dict.fromkeys(rank.T.ravel().tolist()))[:cap]
    for name,allowed in (("pooled",pooled),("round_robin",rr)):
        yield name,np.array([[b for b in row if b in allowed][:K] for row in rank])


def main():
    archive=Path(os.environ["QASPER"])
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==SHA
    with tarfile.open(archive) as tar:
        papers=json.load(tar.extractfile("qasper-dev-v0.3.json"))
    tok=AutoTokenizer.from_pretrained(sys.argv[2] if len(sys.argv)>2 else MODEL,revision=REV)
    rows=[]
    for article,paper in papers.items():
        task=workload(paper,tok)
        if task is None:
            continue
        ids,questions=task
        blocks=[tok.decode(ids[i:i+BLOCK]) for i in range(0,len(ids),BLOCK)]
        s=scores(blocks,[q for q,_ in questions])
        for cap in (8,12):
            for name,choice in policies(s,cap):
                hits=[np.isin(gold,c) for (_,gold),c in zip(questions,choice)]
                union=len(np.unique(choice))
                assert name=="individual" or union<=cap
                rows.append(dict(paper=article,tokens=len(ids),cap=cap,policy=name,union=union,
                                 recall=np.mean([h.mean() for h in hits]),
                                 any_hit=np.mean([h.any() for h in hits]),
                                 complete=np.mean([h.all() for h in hits])))
    with Path(sys.argv[1]).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
