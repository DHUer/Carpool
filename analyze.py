"""Replay equal persistent budgets per KV group. No hardware byte counters."""
from collections import OrderedDict
import csv
from itertools import combinations
from pathlib import Path
import sys
import numpy as np


def groups(mass):
    assert mass.shape == (8, 3, 32, 14, 64)
    assert np.isfinite(mass).all() and mass.min() >= 0
    assert mass.sum(-1).max() < 1.002 and mass.sum(-1).min() > 0
    # step, layer, KV head, stream, block
    return mass.reshape(8, 3, 32, 2, 7, 64).mean(4).transpose(0, 1, 3, 2, 4)


def jaccard(a, b):
    return len(a & b) / len(a | b)


def replay(indices, capacity):
    passive = OrderedDict()
    independent = shared = union = coordinated = 0
    for requests in indices:
        flat = requests.flatten().tolist()
        distinct = set(flat)
        independent += len(flat)
        union += len(distinct)
        # Service all resident blocks before streaming each missing block once.
        # Keep the same end-of-step LRU order as passive to isolate scheduling.
        coordinated += len(distinct.difference(passive))
        for block in flat:
            if block in passive:
                passive.move_to_end(block)
            else:
                shared += 1
                passive[block] = True
                if len(passive) > capacity:
                    passive.popitem(last=False)
    assert coordinated <= shared <= independent and coordinated <= union
    return independent, union, shared, coordinated


def summarize(mode, mass):
    for k in (1, 4, 8, 16):
        ranked = np.argsort(-mass, axis=-1, kind="stable")[..., :k]
        for n in (1, 2, 4, 8, 16, 32):
            for layer, number in enumerate((3, 11, 21)):
                for head in range(2):
                    a = mass[:, layer, head, :n]
                    ids = ranked[:, layer, head, :n]
                    selected = np.take_along_axis(a, ids, axis=-1).sum(-1)
                    sets = [[set(r) for r in step] for step in ids]
                    pairs = [jaccard(x,y) for step in sets for x,y in combinations(step, 2)]
                    temporal = [jaccard(x,y) for s,t in zip(sets, sets[1:]) for x,y in zip(s,t)]
                    across = []
                    if layer:
                        prev = ranked[:, layer-1, head, :n]
                        across = [jaccard(x,set(y)) for s,t in zip(sets,prev) for x,y in zip(s,t)]
                    for capacity in (0, 8, 32, 64):
                        counts = replay(ids, capacity)
                        yield dict(mode=mode, k=k, streams=n, layer=number, head=head,
                                   capacity=capacity, recall=(selected/a.sum(-1)).mean(),
                                   context_mass=a.sum(-1).mean(), sink=(ids == 0).any(-1).mean(),
                                   pair=np.mean(pairs) if pairs else "", step=np.mean(temporal),
                                   layer_overlap=np.mean(across) if across else "",
                                   independent=counts[0], union=counts[1], passive=counts[2],
                                   coordinated=counts[3])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rows = []
    for mode in ("parallel", "distinct"):
        rows.extend(summarize(mode, groups(np.load(out / (mode + ".npz"))["mass"])))
    with (out / "replay.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for mode in ("parallel", "distinct"):
        for k in (1, 4, 8, 16):
            for cap in (0, 8, 32, 64):
                r = [x for x in rows if x["mode"] == mode and x["streams"] == 32
                     and x["k"] == k and x["capacity"] == cap]
                print(mode, k, cap, *(round(float(np.mean([x[c] for x in r])), 3)
                      for c in ("recall", "pair", "step", "sink", "context_mass")),
                      *(sum(x[c] for x in r) for c in ("independent", "union", "passive", "coordinated")))
