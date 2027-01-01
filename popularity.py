"""Can a fixed hot set learned at step zero replace per-stream selection?"""
import csv
import sys
from pathlib import Path

import numpy as np
from analyze import groups


def measure(mode, mass):
    # Train on the first query position across streams, test on subsequent positions.
    future = mass[1:]
    static = np.broadcast_to(mass[0].mean(axis=2, keepdims=True), future.shape)
    pooled = np.broadcast_to(future.mean(axis=3, keepdims=True), future.shape)
    for policy, scores in (("static", static), ("pooled", pooled), ("individual", future)):
        order = np.argsort(-scores, kind="stable", axis=-1)
        for k in (1, 4, 8, 16):
            ids = order[..., :k]
            fraction = np.take_along_axis(future, ids, axis=-1).sum(-1) / future.sum(-1)
            for layer, number in enumerate((3, 11, 21)):
                for head in range(2):
                    values = fraction[:, layer, head]
                    yield dict(mode=mode, policy=policy, k=k, layer=number, head=head,
                               mean=float(values.mean()), minimum=float(values.min()),
                               blocks=sum(len(np.unique(step)) for step in ids[:, layer, head]))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = []
    for mode in ("parallel", "distinct"):
        rows.extend(measure(mode, groups(np.load(root / (mode + ".npz"))["mass"])))
        for policy in ("static", "pooled", "individual"):
            subset = [r for r in rows if r["mode"] == mode and r["k"] == 8 and r["policy"] == policy]
            print(mode, policy, np.mean([r["mean"] for r in subset]),
                  min(r["minimum"] for r in subset), sum(r["blocks"] for r in subset))
    with (root / "popularity.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
