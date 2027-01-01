"""Complementary SQuAD topics. Separate lexical choice from RoPE coordinates."""
import hashlib
import json
import os
from pathlib import Path
import tarfile

import numpy as np
import torch
from transformers import DynamicCache

import qa
import qasper
from lengths import HEADER, TOPICS, prefill
from runtime import start, save
from serve import decode

HOLDOUT=sorted(set(range(48))-set(TOPICS))
MODES=("short","shift","original","trim","rotate","fresh","dense")
LONG=16384
SHORT=2048


def tasks(tok):
    path=Path(os.environ["SQUAD"])
    archive=Path(os.environ["QASPER"])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==qa.SHA
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==qasper.SHA
    articles=json.loads(path.read_text())["data"]
    with tarfile.open(archive) as f:
        papers=json.load(f.extractfile("qasper-train-v0.3.json"))
    for j,i in enumerate(HOLDOUT):
        context,qs,gold=qa.workload(articles[i],tok)
        assert len(context)<=SHORT
        source=[]
        for key in sorted(papers)[j::len(HOLDOUT)]:
            source.append(key)
            for section in papers[key]["full_text"]:
                context.extend(tok.encode("\n\n".join(section["paragraphs"])+"\n\n"))
                if len(context)>=LONG:
                    break
            if len(context)>=LONG:
                break
        assert len(context)>=LONG
        yield i,context[:LONG],qs,gold,source


def rephase(keys,offsets,inv_freq):
    # keys: [layers, streams, heads, tokens, dims]. Qwen2 rotates the two halves.
    assert keys.shape[-1]==2*inv_freq.numel()
    assert offsets.shape==(keys.size(1),keys.size(3))
    theta=offsets.float().unsqueeze(-1)*inv_freq.float()
    c=theta.cos()[None,:,None]
    s=theta.sin()[None,:,None]
    x,y=keys.float().chunk(2,dim=-1)
    return torch.cat((x*c-y*s,x*s+y*c),dim=-1).to(keys.dtype)


def gather(packed,rows,device):
    shape=packed.shape
    selected=packed.index_select(0,torch.tensor(rows).flatten()).to(device)
    data=selected.view(len(rows),qa.K,*shape[1:])
    return data.permute(2,3,0,4,1,5,6).contiguous().flatten(4,5)


def cache(data):
    return DynamicCache.from_legacy_cache(tuple((a[0],a[1]) for a in data))


def mode_input(mode,model,head,packed,full,rows,kv):
    h=head.size(-2)
    prefix=head.expand(-1,-1,len(rows),-1,-1,-1)
    if mode=="dense":
        whole=packed.to(model.device).permute(1,2,3,0,4,5).flatten(3,4)
        article=torch.cat((head,whole.unsqueeze(2)),dim=4)
        return cache(article.expand(-1,-1,len(rows),-1,-1,-1)),h+LONG
    indices=torch.tensor([[qa.BLOCK*b+j+h for b in row for j in range(qa.BLOCK)]
                          for row in rows],device=model.device)
    compact=h+indices.size(1)
    if mode=="fresh":
        selected=torch.tensor(full,device=model.device)[indices]
        ids=torch.cat((selected.new_tensor(full[:h]).expand(len(rows),-1),selected),dim=1)
        return model(ids,use_cache=True,logits_to_keep=1).past_key_values,compact
    if mode=="rotate":
        rotary=model.model.rotary_emb
        assert rotary.rope_type=="default" and rotary.attention_scaling==1.
        target=torch.arange(h,compact,device=model.device)
        keys=rephase(kv[:,0],target-indices,rotary.inv_freq)
        kv=torch.stack((keys,kv[:,1]),dim=1)
        offset=compact
    elif mode=="trim":
        offset=indices[:,-1:]+1
    else:
        assert mode in ("short","shift","original")
        offset=h+(SHORT if mode=="short" else LONG)
    return cache(torch.cat((prefix,kv),dim=4)),offset


@torch.inference_mode()
def main():
    model,tok,out=start()
    header=tok.encode(HEADER)
    sync=getattr(torch,model.device.type).synchronize
    code={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
          for f in ("positions.py","POSITION_PROTOCOL.md","lengths.py","serve.py","qa.py")}
    for i,tokens,questions,gold,source in tasks(tok):
        target=out/f"topic-{i:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        full=header+tokens
        head,packed=prefill(model,full,len(header))
        blocks=[tok.decode(tokens[t:t+qa.BLOCK]) for t in range(0,len(tokens),qa.BLOCK)]
        choices={}
        states={}
        for size in (SHORT,LONG):
            scores=qa.scores(blocks[:size//qa.BLOCK],[q["question"] for q in questions])
            rows=[sorted(r.tolist()) for r in qa.select(scores,12)]
            choices[str(size)]=rows
            states[size]=gather(packed,rows,model.device)
        output={}
        for mode in MODES:
            size=SHORT if mode in ("short","shift") else LONG
            past,offset=mode_input(mode,model,head,packed,full,choices[str(size)],states[size])
            _,_,pred=decode(model,tok,past,questions,offset,sync)
            del past
            scores=[qa.evaluate(p,[a["text"] for a in q["answers"]]) for p,q in zip(pred,questions)]
            output[mode]=dict(f1=[x[1] for x in scores],em=[x[0] for x in scores])
        save(target,dict(code=code,topic=i,questions=[q["id"] for q in questions],source=source,
                         choices=choices,gold=gold,modes=output))
        print(i,*[round(float(np.mean(output[m]["f1"])),3) for m in MODES],flush=True)


if __name__=="__main__":
    main()
