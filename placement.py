"""Relocate the entire evidence article without changing which source blocks are selected."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import torch
import qa
from positions import HEADER,LONG,mode_input,prefill,tasks
from runtime import start,save
from serve import decode
from storage import fetch

CASES=(("original","union"),("trim","union"),("rotate","union"),
       ("rotate","private"),("rotate","dense"),("fresh","text"))


def relocate(tokens,rows,article_blocks):
    # The padded article occupies an integral number of blocks.
    cut=qa.BLOCK*article_blocks
    rotated=tokens[cut:]+tokens[:cut]
    count=len(tokens)//qa.BLOCK
    new_rows=[sorted((b-article_blocks)%count for b in row) for row in rows]
    for old,new in zip(rows,new_rows,strict=True):
        def content(ids,idx):
            return sorted(tuple(ids[qa.BLOCK*b:qa.BLOCK*(b+1)]) for b in idx)
        assert content(tokens,old)==content(rotated,new)
    return rotated,new_rows


def run(model,tok,sync,head,full,qs,rows,fd,shape,mode,access):
    if sys.platform!="darwin":
        os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
    sync()
    start_ns=time.perf_counter_ns()
    kv=None
    reads=amount=0
    if access!="text":
        kv,reads,amount=fetch(fd,shape,rows,access,model.device)
    past,offset=mode_input(mode,model,head,None,full,rows,kv)
    first,end,pred=decode(model,tok,past,qs,offset,sync)
    quality=[qa.evaluate(p,[a["text"] for a in q["answers"]]) for p,q in zip(pred,qs)]
    return dict(mode=mode,access=access,first=(first-start_ns)/1e6,ms=(end-start_ns)/1e6,
                reads=reads,bytes=amount,em=[q[0] for q in quality],f1=[q[1] for q in quality]),pred


@torch.inference_mode()
def main():
    model,tok,out=start()
    source=Path(os.environ["POSITIONS"])
    assert json.loads((source/"environment.json").read_text())==json.loads((out/"environment.json").read_text())
    sync=getattr(torch,model.device.type).synchronize
    header=tok.encode(HEADER)
    articles=json.loads(Path(os.environ["SQUAD"]).read_text())["data"]
    code={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
          for name in ("placement.py","positions.py","qa.py","serve.py","lengths.py","storage.py")}
    warm=True
    for i,tokens,qs,gold,papers in tasks(tok):
        ref=json.loads((source/f"topic-{i:02d}.json").read_text())
        assert ref["questions"]==[q["id"] for q in qs] and ref["source"]==papers
        original,_,_=qa.workload(articles[i],tok)
        assert tokens[:len(original)]==original
        n=len(original)//qa.BLOCK
        rows=ref["choices"][str(LONG)]
        tail,tail_rows=relocate(tokens,rows,n)
        layouts=[("front",tokens,rows),("back",tail,tail_rows)]
        rng=random.Random(434+i)
        rng.shuffle(layouts)
        for layout,ids,selected in layouts:
            target=out/f"{layout}-{i:02d}.json"
            if target.exists():
                assert json.loads(target.read_text())["code"]==code
                continue
            full=header+ids
            head,packed=prefill(model,full,len(header))
            shape=tuple(packed.shape)
            records=[]
            with tempfile.TemporaryFile(dir=out) as file:
                fd=file.fileno()
                if sys.platform=="darwin":
                    fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
                file.write(memoryview(packed.numpy()).cast("B"))
                file.flush()
                os.fsync(fd)
                del packed
                order=rng.sample(CASES,len(CASES))
                answers={}
                for mode,access in (order+order if warm else order):
                    r,pred=run(model,tok,sync,head,full,qs,selected,fd,shape,mode,access)
                    assert answers.setdefault(mode,pred)==pred
                    if layout=="front":
                        assert all(ref["modes"][mode][key]==r[key] for key in ("em","f1"))
                    records.append(r)
                warm=False
            save(target,dict(code=code,layout=layout,topic=i,article_blocks=n,rows=selected,
                             runs=records[-len(CASES):]))
            print(i,layout,flush=True)


if __name__=="__main__":
    main()
