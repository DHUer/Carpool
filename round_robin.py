"""Round-robin admission control on SQuAD."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from qasper import policies
from qa import BLOCK, SHA, evaluate, generate, scores, workload
from runtime import start, save


@torch.inference_mode()
def main():
    path = Path(os.environ["SQUAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    model, tok, root = start()
    code = {f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ("qa.py","qasper.py","round_robin.py")}
    header = tok.encode("<|im_start|>system\nAnswer with only the shortest exact span from the text. Do not explain.<|im_end|>\n<|im_start|>user\n")
    for i,article in enumerate(json.loads(path.read_text())["data"]):
        target = root / f"round-{i:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"] == code
            continue
        tokens, questions, evidence = workload(article,tok)
        blocks = [tok.decode(tokens[j:j+BLOCK]) for j in range(0,len(tokens),BLOCK)]
        s = scores(blocks,[q["question"] for q in questions])
        full = header+tokens
        prefix = model(torch.tensor([full],device=model.device),use_cache=True,
                       logits_to_keep=1).past_key_values.to_legacy_cache()
        result = {}
        for cap in (8,12):
            choice = dict(policies(s,cap))["round_robin"]
            index = [list(range(len(header)))+[len(header)+int(b)*BLOCK+j
                     for b in sorted(row) for j in range(BLOCK)] for row in choice]
            pred = generate(model,tok,prefix,index,questions,len(full))
            metrics = [evaluate(p,[a["text"] for a in q["answers"]]) for p,q in zip(pred,questions)]
            result[str(cap)] = dict(blocks=choice.tolist(),union=len(np.unique(choice)),
                                    em=[r[0] for r in metrics],f1=[r[1] for r in metrics])
        save(target,dict(code=code,policies=result))
        print(i,flush=True)


if __name__=="__main__":
    main()
