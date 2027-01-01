"""Pinned DRAM vs resident KV on real long contexts. CUDA only."""
import argparse
import json
from pathlib import Path
import random
import time

import pynvml as nv
import torch
from transformers import DynamicCache

from accelerator import load, measure
from positions import HEADER, LONG, mode_input, tasks
import qa
from runtime import save
from serve import decode
from storage import plan

PATHS = ("resident", "private", "passive", "union", "dense")
MODES = ("original", "rotate", "fresh")
REPS = 5


def layout(rows, count, policy):
    flat = sum(rows, [])
    if policy == "resident":
        return [], flat
    if policy == "passive":
        # Empty, sufficient cache. Fetch each block on first touch in request order.
        slots = {b: i for i, b in enumerate(dict.fromkeys(flat))}
        return [(b, b+1) for b in slots], [slots[b] for b in flat]
    return plan(rows, count, policy)


def prepare(host, rows, policy):
    spans, ix = layout(rows, len(host), policy)
    return spans, torch.tensor(ix, device="cuda")


def transfer(host, resident, scratch, recipe, policy):
    spans, ix = recipe
    offset = 0
    for a, b in spans:
        scratch[offset:offset+b-a].copy_(host[a:b], non_blocking=True)
        offset += b-a
    if policy == "resident":
        data = resident.index_select(0, ix)
    elif policy == "private":
        data = scratch[:offset]
    else:
        data = scratch[:offset].index_select(0, ix)
    return (data.view(-1, qa.K, *host.shape[1:]).permute(2, 3, 0, 4, 1, 5, 6)
            .contiguous().flatten(4, 5))


def profile(board, copy):
    # NVML RX is sampled throughput over short windows. This is a separate load test.
    torch.cuda.synchronize()
    samples = []
    start = last = time.perf_counter()
    calls = 0
    while time.perf_counter() - start < 1.5:
        if copy is None:
            time.sleep(.01)
        else:
            copy()
            torch.cuda.synchronize()
            calls += 1
        if time.perf_counter() - last >= .02:
            samples.append(nv.nvmlDeviceGetPcieThroughput(board, nv.NVML_PCIE_UTIL_RX_BYTES))
            last = time.perf_counter()
    return dict(calls=calls, seconds=time.perf_counter()-start, rx_kbps=samples,
                generation=nv.nvmlDeviceGetCurrPcieLinkGeneration(board),
                lanes=nv.nvmlDeviceGetCurrPcieLinkWidth(board))


def prefill(model, ids, h):
    past = DynamicCache()
    for i in range(0, len(ids), 1024):
        x = torch.tensor([ids[i:i+1024]], device=model.device)
        past = model(x, past_key_values=past, use_cache=True, logits_to_keep=1).past_key_values
    pairs = past.to_legacy_cache()
    kv = torch.stack([torch.stack(pair) for pair in pairs])
    del past, pairs
    assert kv.dtype == torch.bfloat16 and torch.isfinite(kv).all()
    head = kv[:, :, :, :, :h, :].clone()
    blocks = kv[:, :, 0, :, h:, :].unflatten(3, (-1, qa.BLOCK)).permute(3, 0, 1, 2, 4, 5)
    return head, blocks.contiguous()


def experiment(model, tok, board, i, tokens, qs, gold, sources, warm):
    ref = json.loads(Path(f"results/positions-mac/topic-{i:02d}.json").read_text())
    assert ref["questions"] == [q["id"] for q in qs]
    assert ref["source"] == sources and ref["gold"] == gold
    blocks = [tok.decode(tokens[j:j+qa.BLOCK]) for j in range(0, LONG, qa.BLOCK)]
    weights = qa.scores(blocks, [q["question"] for q in qs])
    rows = [sorted(r.tolist()) for r in qa.select(weights, 12)]
    assert rows == ref["choices"][str(LONG)]
    header = tok.encode(HEADER)
    full = header + tokens
    head, resident = prefill(model, full, len(header))
    host = torch.empty_like(resident, device="cpu", pin_memory=True)
    host.copy_(resident)
    scratch = torch.empty_like(resident)
    stride = host[0].numel()*host.element_size()
    rng = random.Random(993 + i)
    records, counters = [], {}
    for n in (1, 8):
        recipes = {p: prepare(host, rows[:n], p) for p in PATHS}

        def copy(p):
            return transfer(host, resident, scratch, recipes[p], p)

        reference = copy("resident")
        for p in PATHS:
            assert torch.equal(copy(p), reference)
        for rep in range(REPS):
            for p in rng.sample(PATHS, len(PATHS)):
                spans, _ = recipes[p]
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                result = copy(p)
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns()-start)/1e6
                assert torch.equal(result, reference)
                records.append(dict(streams=n, rep=rep, path=p, ms=ms, copies=len(spans),
                                    bytes=stride*sum(b-a for a, b in spans)))
        if warm and n == 8:
            counters["idle"] = profile(board, None)
            for p in rng.sample(PATHS, len(PATHS)):
                counters[p] = profile(board, lambda: copy(p))
        del reference, result

    def generate(mode):
        kv = None if mode == "fresh" else copy("union")
        past, offset = mode_input(mode, model, head, None, full, rows, kv)
        return decode(model, tok, past, qs, offset, torch.cuda.synchronize)[2]

    if warm:
        for m in MODES:
            generate(m)
    answers = {}
    for m in rng.sample(MODES, len(MODES)):
        pred, hw = measure(board, lambda: generate(m))
        scores = [qa.evaluate(s, [a["text"] for a in q["answers"]]) for s, q in zip(pred, qs)]
        answers[m] = dict(em=[v[0] for v in scores], f1=[v[1] for v in scores], **hw)
    return dict(topic=i, questions=ref["questions"], sources=sources, rows=rows, stride=stride,
                runs=records, modes=answers, counters=counters)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    model, tok, board = load("7b", args.snapshot, args.out, [
        "pinned.py", "positions.py", "qa.py", "storage.py", "serve.py", "lengths.py"])
    warm = True
    for task in tasks(tok):
        target = args.out / f"topic-{task[0]:02d}.json"
        if target.exists():
            continue
        record = experiment(model, tok, board, *task, warm)
        save(target, record)
        print(task[0], record["stride"], flush=True)
        warm = False


if __name__ == "__main__":
    main()
