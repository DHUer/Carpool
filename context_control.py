"""Separate causal context from positional gaps on exactly matched text blocks."""
import hashlib
import json
import os
from pathlib import Path

import torch

from qa import BLOCK, SHA, evaluate, generate, workload
from runtime import start, save


@torch.inference_mode()
def main():
    path = Path(os.environ["SQUAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    model, tok, out = start()
    hashes = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ("qa.py","context_control.py")}
    header = tok.encode("<|im_start|>system\nAnswer with only the shortest exact span from the text. Do not explain.<|im_end|>\n<|im_start|>user\n")
    for number, article in enumerate(json.loads(path.read_text())["data"]):
        target = out/f"context-{number:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"] == hashes
            continue
        ref = json.loads((out/f"article-{number:02d}.json").read_text())
        tokens, qs, evidence = workload(article,tok)
        assert ref["ids"] == [q["id"] for q in qs] and ref["evidence"] == evidence
        assert ref["code"] == hashes["qa.py"]
        full = torch.tensor(header+tokens,device=model.device)
        records = {}
        for policy in ("individual","cap12","common"):
            blocks = ref["policies"][policy]["blocks"]
            indices = [list(range(len(header)))+[len(header)+b*BLOCK+j
                       for b in sorted(row) for j in range(BLOCK)] for row in blocks]
            positions = torch.tensor(indices,device=model.device)
            # Each stream's new prefix contains only its retained tokens.
            selected = full[positions]
            contiguous = [list(range(selected.size(1))) for _ in qs]
            results = {}
            for mode in ("compact","gapped"):
                pos = positions if mode=="gapped" else None
                length = len(full) if mode=="gapped" else selected.size(1)
                prefix = model(selected,position_ids=pos,use_cache=True,
                               logits_to_keep=1).past_key_values.to_legacy_cache()
                predictions = generate(model,tok,prefix,contiguous,qs,length)
                scores = [evaluate(p,[a["text"] for a in q["answers"]])
                          for p,q in zip(predictions,qs)]
                results[mode] = dict(em=[x[0] for x in scores],f1=[x[1] for x in scores])
            records[policy] = results
        save(target,dict(code=hashes,article=number,records=records))
        print(number,flush=True)


if __name__=="__main__":
    main()
