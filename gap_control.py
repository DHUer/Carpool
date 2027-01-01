"""Move a 14,336-position gap across the same frozen short-context tensors."""
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

import qa
import runtime
from positions import HEADER, SHORT, LONG, prefill, gather, tasks, cache, rephase
from runtime import save
from serve import decode

CONDITIONS=("base","after","before","common")


def translated(kv,start,delta,inv):
    # Key positions at and after start change together, including all layers.
    if delta==0 or start==kv.size(-2):
        return kv
    out=kv.clone()
    offsets=torch.full((kv.size(2),kv.size(-2)-start),delta,device=kv.device,dtype=torch.long)
    out[:,0,:,:,start:]=rephase(kv[:,0,:,:,start:],offsets,inv)
    return out


@torch.inference_mode()
def main():
    source=Path(os.environ["POSITIONS"])
    model,tok,out=runtime.start()
    assert json.loads((source/"environment.json").read_text())==json.loads((out/"environment.json").read_text())
    sync=getattr(torch,model.device.type).synchronize
    rotary=model.model.rotary_emb
    assert rotary.rope_type=="default" and rotary.attention_scaling==1.
    header=tok.encode(HEADER)
    h=len(header)
    code={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
          for name in ("gap_control.py","positions.py","serve.py","qa.py","lengths.py")}
    for i,tokens,qs,gold,source_papers in tasks(tok):
        target=out/f"gap-{i:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"]==code
            continue
        ref=json.loads((source/f"topic-{i:02d}.json").read_text())
        assert ref["questions"]==[q["id"] for q in qs] and ref["source"]==source_papers
        rows=ref["choices"][str(SHORT)]
        head,packed=prefill(model,header+tokens[:SHORT],h)
        data=gather(packed,rows,model.device)
        joined=torch.cat((head.expand(-1,-1,len(qs),-1,-1,-1),data),dim=4)
        output={}
        predictions={}
        for name in CONDITIONS:
            # Short: (H, E, Q). After: (H, E, Q+D). Before: (H, E+D, Q+D).
            # Common: (H+D, E+D, Q+D) is a RoPE symmetry control.
            start={"base":joined.size(-2),"after":joined.size(-2),"before":h,"common":0}[name]
            offset=h+(SHORT if name=="base" else LONG)
            moved=translated(joined,start,LONG-SHORT,rotary.inv_freq)
            assert torch.equal(moved[:,1],joined[:,1])
            _,_,pred=decode(model,tok,cache(moved),qs,offset,sync)
            quality=[qa.evaluate(p,[a["text"] for a in q["answers"]]) for p,q in zip(pred,qs)]
            output[name]=dict(f1=[x[1] for x in quality],em=[x[0] for x in quality])
            predictions[name]=pred
        for mode,old in (("base","short"),("after","shift")):
            assert output[mode]==ref["modes"][old],(i,mode,output[mode],ref["modes"][old])
        changes={mode:sum(x!=y for x,y in zip(predictions["base"],predictions[mode])) for mode in CONDITIONS}
        save(target,dict(code=code,topic=i,modes=output,changes=changes,choices=rows))
        print(i,changes,flush=True)


if __name__=="__main__":
    if "--large" in sys.argv:
        import scale
        sys.argv.remove("--large")
        runtime.MODEL,runtime.REV=scale.MODEL,scale.REV
        if "--local" in sys.argv:
            for name,digest in scale.SHARDS.items():
                with (Path(sys.argv[sys.argv.index("--local")+1])/name).open("rb") as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest()==digest
    main()
