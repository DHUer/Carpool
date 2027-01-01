"""Nested shared contexts with real KV files and equal-output access paths."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import tarfile
import tempfile
import time

import numpy as np
import torch
from transformers import DynamicCache

import qa
import qasper
from runtime import start,save
from serve import decode
from storage import fetch

LENGTHS=(2048,8192,16384)
TOPICS=random.Random(426).sample(range(48),24)
PATHS=("dense","private","union","unrestricted")
HEADER="<|im_start|>system\nAnswer with only the shortest exact span from the text. Do not explain.<|im_end|>\n<|im_start|>user\n"


def prepare(tok):
    source=Path(os.environ["SQUAD"])
    archive=Path(os.environ["QASPER"])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==qa.SHA
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==qasper.SHA
    articles=json.loads(source.read_text())["data"]
    with tarfile.open(archive) as tar:
        papers=json.load(tar.extractfile("qasper-dev-v0.3.json"))
    # Nonoverlapping paper sets across topics. No question text is included.
    keys=sorted(papers)
    random.Random(427).shuffle(keys)
    for j,i in enumerate(TOPICS):
        tokens,questions,evidence=qa.workload(articles[i],tok)
        assert len(tokens)<=min(LENGTHS)
        original=len(tokens)
        sources=[]
        for k in keys[j::len(TOPICS)]:
            sources.append(k)
            for sec in papers[k]["full_text"]:
                tokens.extend(tok.encode("\n\n".join(sec["paragraphs"])+"\n\n"))
                if len(tokens)>=max(LENGTHS):
                    break
            if len(tokens)>=max(LENGTHS):
                break
        assert len(tokens)>=max(LENGTHS)
        yield i,tokens[:max(LENGTHS)],questions,evidence,original,sources


def prefill(model,full,h):
    cache=DynamicCache()
    for j in range(0,len(full),512):
        ids=torch.tensor([full[j:j+512]],device=model.device)
        cache=model(ids,past_key_values=cache,use_cache=True,logits_to_keep=1).past_key_values
    kv=torch.stack([torch.stack(pair) for pair in cache.to_legacy_cache()])
    assert kv.size(4)==len(full) and torch.isfinite(kv).all() and kv.dtype==torch.float16
    head=kv[:,:,:,:,:h,:].clone()
    data=kv[:,:,0,:,h:,:].unflatten(3,(-1,qa.BLOCK)).permute(3,0,1,2,4,5)
    return head,data.contiguous().cpu()


def measure(method,model,tok,head,blocks,qs,fd,shape,sync):
    sync()
    begin=time.perf_counter_ns()
    weights=qa.scores(blocks,[q["question"] for q in qs])
    if method=="unrestricted":
        picks=np.argsort(-weights,axis=1,kind="stable")[:,:qa.K]
        access="union"
    else:
        picks=qa.select(weights,12)
        access=method
    rows=[sorted(row.tolist()) for row in picks]
    planned=time.perf_counter_ns()
    data,n,amount=fetch(fd,shape,rows,access,model.device)
    joined=torch.cat((head.expand(-1,-1,len(rows),-1,-1,-1),data),dim=4)
    past=DynamicCache.from_legacy_cache(tuple((t[0],t[1]) for t in joined))
    first,end,answers=decode(model,tok,past,qs,head.size(4)+len(blocks)*qa.BLOCK,sync)
    quality=[qa.evaluate(p,[a["text"] for a in q["answers"]]) for p,q in zip(answers,qs)]
    return dict(method=method,ms=(end-begin)/1e6,first=(first-begin)/1e6,
                planning=(planned-begin)/1e6,reads=n,bytes=amount,blocks=rows,
                em=[v[0] for v in quality],f1=[v[1] for v in quality]),answers


@torch.inference_mode()
def main():
    model,tok,out=start()
    sync=getattr(torch,model.device.type).synchronize
    header=tok.encode(HEADER)
    code={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
          for f in ("lengths.py","qa.py","qasper.py","serve.py","storage.py")}
    warm=True
    for i,tokens,qs,gold,original,sources in prepare(tok):
        target=out/f"topic-{i:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        blocks=[tok.decode(tokens[j:j+qa.BLOCK]) for j in range(0,len(tokens),qa.BLOCK)]
        sync()
        tic=time.perf_counter()
        head,packed=prefill(model,header+tokens,len(header))
        sync()
        build=time.perf_counter()-tic
        print(i,"prefill",round(build,3),flush=True)
        # A causal prefix of the file is exactly the visible context for a shorter run.
        runs=[]
        with tempfile.TemporaryFile(dir=out) as file:
            fd=file.fileno()
            if sys.platform=="darwin":
                fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
            shape=tuple(packed.shape)
            file.write(memoryview(packed.numpy()).cast("B"))
            file.flush()
            os.fsync(fd)
            del packed
            rng=random.Random(428+i)
            jobs=[(size,m) for size in LENGTHS for m in PATHS]
            rng.shuffle(jobs)
            answers={}
            for size,method in ([(2048,"union")] if warm else [])+jobs:
                if sys.platform!="darwin":
                    os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
                limit=size//qa.BLOCK
                r,pred=measure(method,model,tok,head,blocks[:limit],qs,fd,(limit,*shape[1:]),sync)
                if method!="unrestricted":
                    assert pred==answers.setdefault(size,pred)
                if warm:
                    warm=False
                    continue
                runs.append(dict(size=size,**r))
        save(target,dict(code=code,topic=i,original=original,source_papers=sources,
                         question_ids=[q["id"] for q in qs],gold=gold,build_seconds=build,
                         shape=shape,runs=runs))
        print(i,"complete",flush=True)


if __name__=="__main__":
    main()
