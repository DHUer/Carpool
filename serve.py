"""End-to-end question serving after file creation on a shared, known context."""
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
from transformers import DynamicCache
from qa import BLOCK, SHA, evaluate, scores, select, workload
from runtime import start, save
from storage import fetch


def decode(model,tok,past,questions,length,sync):
    device=model.device
    tails=[tok.encode("\nQuestion: "+q["question"]+"<|im_end|>\n<|im_start|>assistant\n") for q in questions]
    width=max(map(len,tails))
    ids=torch.tensor([[tok.pad_token_id]*(width-len(t))+t for t in tails],device=device)
    valid=torch.tensor([[0]*(width-len(t))+[1]*len(t) for t in tails],device=device)
    pos=length+valid.cumsum(-1)-1
    mask=torch.cat((valid.new_ones((len(tails),past.get_seq_length())),valid),dim=1)
    tokens=[]
    checks=[]
    for i in range(16):
        result=model(ids,past_key_values=past,position_ids=pos,attention_mask=mask,
                     use_cache=True,logits_to_keep=1)
        past=result.past_key_values
        ids=result.logits[:,-1].argmax(-1,keepdim=True)
        if i==0:
            sync()
            first=time.perf_counter_ns()
        tokens.append(ids)
        checks.append(torch.isfinite(result.logits[:,-1]).all())
        mask=torch.cat((mask,torch.ones_like(ids)),dim=1)
        pos=pos[:,-1:]+1
    sync()
    end=time.perf_counter_ns()
    assert torch.stack(checks).all()
    predictions=[]
    for row in torch.cat(tokens,dim=1).tolist():
        if tok.eos_token_id in row:
            row=row[:row.index(tok.eos_token_id)]
        predictions.append(tok.decode(row,skip_special_tokens=True).strip())
    return first,end,predictions


def serve(model,tok,header,blocks,questions,fd,shape,header_kv,full,method,sync):
    sync()
    begin=time.perf_counter_ns()
    weights=scores(blocks,[q["question"] for q in questions])
    choice=select(weights,12)
    rows=[sorted(row.tolist()) for row in choice]
    planned=time.perf_counter_ns()
    if method=="compact":
        indices=[list(range(len(header)))+[len(header)+b*BLOCK+j for b in row for j in range(BLOCK)]
                 for row in rows]
        ids=torch.tensor([[full[j] for j in row] for row in indices],device=model.device)
        past=model(ids,use_cache=True,logits_to_keep=1).past_key_values
        length=ids.size(1)
        n=amount=0
    else:
        data,n,amount=fetch(fd,shape,rows,method,model.device)
        head=header_kv.expand(-1,-1,len(rows),-1,-1,-1)
        joined=torch.cat((head,data),dim=4)
        past=DynamicCache.from_legacy_cache(tuple((layer[0],layer[1]) for layer in joined))
        length=len(full)
    first,end,answers=decode(model,tok,past,questions,length,sync)
    measures=[evaluate(p,[a["text"] for a in q["answers"]]) for p,q in zip(answers,questions)]
    return dict(method=method,plan_ms=(planned-begin)/1e6,ttft_ms=(first-begin)/1e6,
                elapsed_ms=(end-begin)/1e6,reads=n,bytes=amount,blocks=choice.tolist(),
                f1=[v[1] for v in measures],em=[v[0] for v in measures])


@torch.inference_mode()
def main():
    path=Path(os.environ["SQUAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    model,tok,out=start()
    sync=getattr(torch,model.device.type).synchronize
    root=Path(os.environ["TRACE"])
    for field in ("device","model","revision","dtype","hardware"):
        assert json.loads((root/"environment.json").read_text())[field]==json.loads(
            (out/"environment.json").read_text())[field]
    code={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
          for name in ("qa.py","storage.py","serve.py")}
    header=tok.encode("<|im_start|>system\nAnswer with only the shortest exact span from the text. Do not explain.<|im_end|>\n<|im_start|>user\n")
    warm=True
    for i,article in enumerate(json.loads(path.read_text())["data"]):
        target=out/f"serve-{i:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        ref=json.loads((root/f"article-{i:02d}.json").read_text())["policies"]["cap12"]
        compact=json.loads((root/f"context-{i:02d}.json").read_text())["records"]["cap12"]["compact"]
        tokens,qs,_=workload(article,tok)
        blocks=[tok.decode(tokens[j:j+BLOCK]) for j in range(0,len(tokens),BLOCK)]
        full=header+tokens
        prefix=model(torch.tensor([full],device=model.device),use_cache=True,
                     logits_to_keep=1).past_key_values.to_legacy_cache()
        kv=torch.stack([torch.stack(pair) for pair in prefix])
        head=kv[:,:,:,:,:len(header),:].clone()
        packed=kv[:,:,0,:,len(header):,:].unflatten(3,(-1,BLOCK)).permute(3,0,1,2,4,5).contiguous().cpu()
        shape=tuple(packed.shape)
        del kv,prefix
        with tempfile.TemporaryFile(dir=out) as file:
            fd=file.fileno()
            if sys.platform=="darwin":
                fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
            file.write(memoryview(packed.numpy()).cast("B"))
            file.flush()
            os.fsync(fd)
            del packed
            methods=["union","private","dense","compact"]
            random.Random(940+i).shuffle(methods)
            results=[]
            for method in (methods*2 if warm else methods):
                if sys.platform!="darwin":
                    os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
                record=serve(model,tok,header,blocks,qs,fd,shape,head,full,method,sync)
                expected=compact if method=="compact" else ref
                assert record["blocks"]==ref["blocks"]
                assert record["em"]==expected["em"] and record["f1"]==expected["f1"]
                results.append(record)
            warm=False
        save(target,dict(code=code,runs=results[-4:]))
        print(i,flush=True)


if __name__=="__main__":
    main()
