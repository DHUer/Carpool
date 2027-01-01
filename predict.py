"""One-step and frozen predictors on full-attention traces, excluding step zero."""
import csv
import sys
from pathlib import Path

import numpy as np
from analyze import groups, replay


def rows(root):
    for mode in ("parallel", "distinct"):
        mass = groups(np.load(root / f"{mode}.npz")["mass"])
        ranked = np.argsort(-mass, axis=-1, kind="stable")
        for k in (4, 8, 16):
            for n in (1, 4, 16, 32):
                a = mass[1:, :, :, :n]
                ids = ranked[..., :n, :k]
                for name, choice in (("oracle", ids[1:]), ("lag", ids[:-1]),
                                     ("frozen", np.broadcast_to(ids[:1], ids[1:].shape))):
                    recall = np.take_along_axis(a, choice, axis=-1).sum(-1) / a.sum(-1)
                    for cap in (0, 8, 16, 32, 64):
                        counts = np.sum([replay(choice[:, l, h], cap)
                                         for l in range(3) for h in range(2)], axis=0)
                        if cap == 64:
                            assert counts[2] == counts[3]
                        yield dict(mode=mode, streams=n, k=k, policy=name, capacity=cap,
                                   recall=float(recall.mean()), p10=float(np.quantile(recall, .1)),
                                   independent=counts[0], union=counts[1],
                                   passive=counts[2], coordinated=counts[3])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = list(rows(root))
    with (root / "predict.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
