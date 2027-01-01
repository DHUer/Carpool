"""File-backed retrieval of real article KVs. Times end at a decoder-ready tensor."""
import sys
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from qa import BLOCK, SHA, workload
from runtime import save, start


IO_MODE = {"darwin": "F_NOCACHE", "linux": "advisory_DONTNEED"}.get(
    sys.platform, "buffered")


def configure_file(fd):
    if sys.platform == "darwin":
        import fcntl
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)


def before_read(fd):
    if sys.platform == "linux":
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def read_at(fd, size, offset):
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    # Windows. Each benchmark owns one descriptor and reads it serially.
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)


def runs(requests, gap):
    spans = []
    for i in sorted(set(requests)):
        if spans and i <= spans[-1][1]+gap:
            spans[-1][1] = i+1
        else:
            spans.append([i,i+1])
    return spans


def plan(rows, count, policy):
    flat = sum(rows, [])
    if policy=="private":
        spans = [s for row in rows for s in runs(row,0)]
        return spans, list(range(len(flat)))
    if policy=="dense":
        return [[0,count]], flat
    spans = runs(flat, {"union":0,"bridge":1}[policy])
    mapping = {b:k for k,b in enumerate(b for a,z in spans for b in range(a,z))}
    return spans, [mapping[b] for b in flat]


def fetch(fd, shape, rows, policy, device):
    spans, index = plan(rows, shape[0], policy)
    stride = 2*int(np.prod(shape[1:]))
    buf = bytearray(sum(z-a for a,z in spans)*stride)
    offset = 0
    for a,z in spans:
        size = stride*(z-a)
        chunk = read_at(fd, size, a*stride)
        if len(chunk) != size:
            raise IOError("Short read")
        buf[offset:offset+size] = chunk
        offset += size
    data = torch.frombuffer(buf,dtype=torch.float16).view(-1,*shape[1:]).to(device)
    if policy!="private":
        data = data.index_select(0,torch.tensor(index,device=device))
    # [stream, block, layer, KV, head, token, dim] -> [layer, KV, stream, head, token, dim]
    result = data.view(len(rows),len(rows[0]),*shape[1:]).permute(2,3,0,4,1,5,6).contiguous().flatten(4,5)
    return result,len(spans),offset


@torch.inference_mode()
def main():
    path = Path(os.environ["SQUAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA
    model,tok,out=start()
    device = model.device
    sync = getattr(torch,device.type).synchronize
    refroot = Path(os.environ["TRACE"])
    env = json.loads((refroot/"environment.json").read_text())
    here = json.loads((out/"environment.json").read_text())
    assert all(env[k]==here[k] for k in ("model","revision","dtype"))
    header = tok.encode("<|im_start|>system\nAnswer with only the shortest exact span from the text. Do not explain.<|im_end|>\n<|im_start|>user\n")
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    mode = IO_MODE
    for i,article in enumerate(json.loads(path.read_text())["data"]):
        target = out/f"storage-{i:02d}.json"
        ref = refroot/f"article-{i:02d}.json"
        provenance = dict(code=digest, trace=hashlib.sha256(ref.read_text(encoding="utf-8").encode("utf-8")).hexdigest(), mode=mode)
        if target.exists():
            assert json.loads(target.read_text())["provenance"]==provenance
            continue
        records = json.loads(ref.read_text())
        tokens,qs,_ = workload(article,tok)
        assert records["ids"]==[q["id"] for q in qs]
        full = torch.tensor([header+tokens],device=device)
        prefix = model(full,use_cache=True,logits_to_keep=1).past_key_values.to_legacy_cache()
        kv = torch.stack([torch.stack(pair) for pair in prefix])[:,:,0,:,len(header):,:]
        assert kv.dtype==torch.float16 and torch.isfinite(kv).all()
        packed = kv.unflatten(3,(-1,BLOCK)).permute(3,0,1,2,4,5).contiguous().cpu()
        shape = tuple(packed.shape)
        rng = random.Random(42+i)
        timings = []
        with tempfile.TemporaryFile(dir=out) as file:
            fd = file.fileno()
            configure_file(fd)
            file.write(memoryview(packed.numpy()).cast("B"))
            file.flush()
            os.fsync(fd)
            expected = {}
            jobs = []
            for policy in ("individual","cap12","cap8"):
                rows = [sorted(r) for r in records["policies"][policy]["blocks"]]
                ids = torch.tensor([[b*BLOCK+j for b in row for j in range(BLOCK)] for row in rows],
                                   device=device)
                expected[policy] = torch.stack([kv.index_select(3,row) for row in ids],dim=2)
                jobs += [(policy,rows,access) for access in ("private","union","bridge","dense")]
            for rep in range(-1,3):
                rng.shuffle(jobs)
                for policy,rows,access in jobs:
                    before_read(fd)
                    sync()
                    start_ns = time.perf_counter_ns()
                    result,n,amount = fetch(fd,shape,rows,access,device)
                    sync()
                    elapsed = (time.perf_counter_ns()-start_ns)/1e6
                    assert torch.equal(result,expected[policy])
                    del result
                    if rep>=0:
                        timings.append(dict(rep=rep,policy=policy,access=access,
                                            reads=n,bytes=amount,ms=elapsed))
        save(target,dict(provenance=provenance,shape=shape,runs=timings))
        print(i,flush=True)


if __name__=="__main__":
    main()
