"""Full attention trace and exact block-mass oracle."""
import numpy as np
import torch
from transformers import DynamicCache
from runtime import start, save

LAYERS = (3, 11, 21)
N, BLOCK, STREAMS, STEPS = 2048, 32, 32, 8


def workload(tok):
    rng = np.random.default_rng(42)
    context = "<|im_start|>user\nUse this inventory ledger to answer the question.\n"
    for i in range(150):
        context += f"Depot {i:03d} holds {rng.integers(100, 999)} crates of tea and {rng.integers(100, 999)} boxes of rice.\n"
    questions = []
    for i in range(STREAMS):
        depot = (i * 29) % 83
        assert f"Depot {depot:03d} holds" in tok.decode(tok.encode(context)[:N])
        item = "tea" if i % 2 else "rice"
        questions.append(tok.encode(f"\nReport the quantity of {item} in depot {depot:03d} and explain your answer.<|im_end|>\n<|im_start|>assistant\n"))
    assert len(set(map(len, questions))) == 1
    return tok.encode(context)[:N], questions


@torch.inference_mode()
def main():
    model, tok, out = start()
    context, questions = workload(tok)
    prefix = model(torch.tensor([context], device=model.device), use_cache=True,
                   logits_to_keep=1).past_key_values.to_legacy_cache()
    for mode in ("parallel", "distinct"):
        target = out / (mode + ".npz")
        if target.exists():
            continue
        generator = torch.Generator().manual_seed(42)
        past = DynamicCache.from_legacy_cache(tuple(
            tuple(t.expand(STREAMS, -1, -1, -1) for t in pair) for pair in prefix))
        ids = torch.tensor(questions if mode == "distinct" else [questions[0]] * STREAMS,
                           device=model.device)
        trace, samples = [], []
        for step in range(STEPS):
            res = model(ids, past_key_values=past, use_cache=True,
                        output_attentions=True, logits_to_keep=1)
            past = res.past_key_values
            # Copy just the last query's shared-context weights.
            weights = torch.stack([res.attentions[l][:, :, -1, :N] for l in LAYERS]).float().cpu()
            trace.append(weights.reshape(*weights.shape[:-1], N//BLOCK, BLOCK).sum(-1).numpy())
            logits, indices = res.logits[:, -1].float().cpu().topk(40)
            pick = torch.multinomial((logits / 0.8).softmax(-1), 1, generator=generator)
            token = indices.gather(1, pick)
            samples.append(token[:, 0].tolist())
            ids = token.to(model.device)
            del res
            print(mode, step, flush=True)
        save(out / (mode + ".json"), dict(layers=LAYERS, samples=samples, context=context,
                                          questions=questions if mode == "distinct" else questions[:1]))
        temp = out / "writing.npz"
        np.savez_compressed(temp, mass=np.stack(trace))
        temp.replace(target)


if __name__ == "__main__":
    main()
