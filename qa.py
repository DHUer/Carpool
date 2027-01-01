"""Article-level grouped SQuAD evaluation with position-preserving KV selection."""
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import string

import numpy as np
import torch
from transformers import DynamicCache
from runtime import start, save

SHA = "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"
BLOCK, K, N = 64, 4, 8


def words(s):
    return re.findall(r"\w+", s.lower())


def scores(blocks, questions):
    docs = [Counter(words(s)) for s in blocks]
    df = Counter(t for d in docs for t in d)
    avg = sum(map(lambda d: sum(d.values()), docs)) / len(docs)
    def score(d, q):
        norm = 1.2 * (.25 + .75 * sum(d.values()) / avg)
        return sum(math.log((len(docs)+1)/(df[t]+.5)) * 2.2*d[t]/(d[t]+norm)
                   for t in sorted(set(words(q))) if t in d)
    return np.array([[score(d,q) for d in docs] for q in questions])


def select(s, cap):
    # Greedy facility selection with a top-K utility per question.
    ranking = np.argsort(-s, axis=1, kind="stable")
    scale = np.take_along_axis(s, ranking[:, :K], axis=1).sum(1, keepdims=True)
    utility = s / np.maximum(scale, 1e-12)
    chosen = []
    while len(chosen) < cap:
        floor = np.zeros((len(s),1))
        if len(chosen) >= K:
            floor = np.sort(utility[:,chosen], axis=1)[:, -K:-K+1]
        gain = np.maximum(utility-floor, 0).sum(0)
        gain[chosen] = -1
        if gain.max() == 0:
            break
        chosen.append(int(gain.argmax()))
    allowed = set(chosen)
    # Complete all-zero lists deterministically.
    for i in range(s.shape[1]):
        if len(allowed) >= K:
            break
        allowed.add(i)
    return np.array([[i for i in row if i in allowed][:K] for row in ranking])


def normalize(s):
    s = s.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def evaluate(pred, refs):
    x = normalize(pred)
    em = f1 = 0
    for ref in refs:
        y = normalize(ref)
        em = max(em, int(x == y))
        overlap = sum((Counter(x) & Counter(y)).values())
        f1 = max(f1, 2*overlap/(len(x)+len(y)) if overlap else 0)
    return em, f1


def workload(article, tok):
    passages = article["paragraphs"][:N]
    if len(passages) < N:
        return
    ids, questions, evidence = [], [], []
    for p in passages:
        q = p["qas"][0]
        start = len(ids)
        enc = tok(p["context"]+"\n\n", add_special_tokens=False, return_offsets_mapping=True)
        ids.extend(enc["input_ids"])
        a = q["answers"][0]
        evidence.append(sorted({(start+j)//BLOCK for j,(l,r) in enumerate(enc["offset_mapping"])
                                if l < a["answer_start"]+len(a["text"]) and r > a["answer_start"]}))
        questions.append(q)
    size = (len(ids)+BLOCK-1)//BLOCK
    assert all(evidence) and size >= K
    ids += [tok.encode("\n")[0]] * (size*BLOCK-len(ids))
    return ids, questions, evidence


def generate(model, tok, prefix, index, questions, length):
    device = model.device
    index = torch.tensor(index, device=device, dtype=torch.long)
    def gather(t):
        return torch.gather(t.expand(N,-1,-1,-1), 2,
                            index[:,None,:,None].expand(-1,t.size(1),-1,t.size(3)))
    cache = DynamicCache.from_legacy_cache(tuple(tuple(gather(t) for t in pair) for pair in prefix))
    tails = [tok.encode("\nQuestion: "+q["question"]+"<|im_end|>\n<|im_start|>assistant\n") for q in questions]
    width = max(map(len, tails))
    ids = torch.tensor([[tok.pad_token_id]*(width-len(t))+t for t in tails],device=device)
    valid = torch.tensor([[0]*(width-len(t))+[1]*len(t) for t in tails],device=device)
    pos = length + valid.cumsum(-1) - 1
    mask = torch.cat((torch.ones_like(index), valid), dim=1)
    output, checks = [], []
    for _ in range(16):
        res = model(ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                    use_cache=True, logits_to_keep=1)
        cache = res.past_key_values
        ids = res.logits[:, -1].argmax(-1, keepdim=True)
        checks.append(torch.isfinite(res.logits[:, -1]).all())
        output.append(ids)
        pos = pos[:, -1:]+1
        mask = torch.cat((mask, torch.ones_like(ids)), dim=1)
    assert torch.stack(checks).all(), 'Nonfinite generation logits'
    predictions = []
    for row in torch.cat(output, dim=1).tolist():
        if tok.eos_token_id in row:
            row = row[:row.index(tok.eos_token_id)]
        predictions.append(tok.decode(row, skip_special_tokens=True).strip())
    return predictions


@torch.inference_mode()
def main():
    path = Path(os.environ["SQUAD"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    model, tok, out = start()
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    header = tok.encode("<|im_start|>system\nAnswer with only the shortest exact span from the text. Do not explain.<|im_end|>\n<|im_start|>user\n")
    for number, article in enumerate(json.loads(path.read_text())["data"]):
        target = out / f"article-{number:02d}.json"
        if target.exists():
            assert json.loads(target.read_text())["code"] == code
            continue
        task = workload(article, tok)
        if not task:
            continue
        ids, qs, evidence = task
        blocks = [tok.decode(ids[i:i+BLOCK]) for i in range(0,len(ids),BLOCK)]
        s = scores(blocks, [q["question"] for q in qs])
        full = header + ids
        prefix = model(torch.tensor([full], device=model.device), use_cache=True,
                       logits_to_keep=1).past_key_values.to_legacy_cache()
        rng = random.Random(42+number)
        choices = dict(dense=np.tile(np.arange(len(blocks)),(N,1)),
                       random=np.array([rng.sample(range(len(blocks)),K) for _ in qs]),
                       common=select(s,K), cap8=select(s,8), cap12=select(s,12),
                       individual=np.argsort(-s,axis=1,kind="stable")[:,:K])
        records = {}
        for name, choice in choices.items():
            index = [list(range(len(header))) + [len(header)+int(b)*BLOCK+j
                     for b in sorted(row) for j in range(BLOCK)] for row in choice]
            pred = generate(model,tok,prefix,index,qs,len(full))
            metrics = [evaluate(p,[a["text"] for a in q["answers"]]) for p,q in zip(pred,qs)]
            records[name] = dict(blocks=choice.tolist(), union=len(np.unique(choice)),
                                 covered=[int(set(e)<=set(c)) for e,c in zip(evidence,choice)],
                                 em=[r[0] for r in metrics], f1=[r[1] for r in metrics])
        save(target, dict(code=code, article=number, ids=[q["id"] for q in qs],
                          evidence=evidence, policies=records))
        print(number, len(blocks), {k:round(np.mean(v["f1"]),3) for k,v in records.items()}, flush=True)


if __name__ == "__main__":
    main()
