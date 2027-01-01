"""Replay one KV head using synthetic payloads and measured block IDs."""
import argparse
import csv
from pathlib import Path
import random
import time

import numpy as np
import torch

from analyze import groups


def fetch(store, ids, device, policy):
    flat = ids.flatten()
    if policy == "union":
        unique, inverse = torch.unique(flat, return_inverse=True)
        data = store.index_select(0, unique).to(device)
        return data.index_select(0, inverse.to(device))
    if policy == "dense":
        return store.to(device).index_select(0, flat.to(device))
    return store.index_select(0, flat).to(device)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("--device", required=True, choices=("mps", "cuda"))
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--scale", type=int, choices=(1, 8, 32), default=1)
    args = p.parse_args()
    device = args.device
    sync = getattr(torch, device).synchronize
    torch.manual_seed(42)
    store = torch.randn(64, 2, 32 * args.scale, 64).half()
    mass = groups(np.load(args.trace / "distinct.npz")["mass"])[:, 1, 0]
    order = np.argsort(-mass, axis=-1, kind="stable")
    policies = ["independent", "union", "dense"]
    rng = random.Random(42)
    rows = []
    for n in (1, 2, 4, 8, 16, 32):
        ids = torch.from_numpy(order[:, :n, :8].copy()).long()
        for step in ids:
            expected = store.index_select(0, step.flatten())
            for policy in policies:
                assert torch.equal(fetch(store, step, device, policy).cpu(), expected)
        for rep in range(11):
            rng.shuffle(policies)
            for policy in policies:
                sync()
                start = time.perf_counter_ns()
                for step in ids:
                    fetch(store, step, device, policy)
                sync()
                us = (time.perf_counter_ns()-start)/8000
                rows.append(dict(scale=args.scale, streams=n, policy=policy, rep=rep, us_per_step=us))
        print(n, {p:round(float(np.median([r["us_per_step"] for r in rows
                  if r["streams"] == n and r["policy"] == p])), 2) for p in policies})
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
