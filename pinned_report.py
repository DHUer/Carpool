"""Audit the 7B experiment from the per-topic measurements."""
from pathlib import Path
import json
import sys

import numpy as np

from accelerator import sha
from pinned import MODES, PATHS, REPS, layout
from positions import HOLDOUT, LONG


def main(root):
    meta = json.loads((root/"environment.json").read_text())
    for file, digest in meta["code"].items():
        assert sha(Path(__file__).with_name(file)) == digest
    data = []
    for i in HOLDOUT:
        d = json.loads((root/f"topic-{i:02d}.json").read_text())
        ref = json.loads(Path(f"results/positions-mac/topic-{i:02d}.json").read_text())
        assert d["topic"] == i and d["rows"] == ref["choices"][str(LONG)]
        assert d["questions"] == ref["questions"] and d["sources"] == ref["source"]
        assert d["stride"] == 28*2*4*64*128*2 and len(d["runs"]) == REPS*len(PATHS)*2
        assert set(d["modes"]) == set(MODES)
        for m in d["modes"].values():
            assert len(m["f1"]) == len(m["em"]) == 8 and all(0 <= x <= 1 for x in m["f1"])
            assert m["ms"] > 0 and m["joules"] >= 0
        data.append(d)
    draws = np.random.default_rng(887).integers(len(data), size=(10000, len(data)))
    for n in (1, 8):
        times = {}
        for p in PATHS:
            ts, mb, calls = [], [], []
            for d in data:
                spans, ix = layout(d["rows"][:n], 256, p)
                order = list(range(256)) if p == "resident" else [j for a,b in spans for j in range(a,b)]
                assert [order[j] for j in ix] == sum(d["rows"][:n], [])
                size = d["stride"]*sum(b-a for a,b in spans)
                records = [r for r in d["runs"] if r["path"] == p and r["streams"] == n]
                assert sorted(r["rep"] for r in records) == list(range(REPS))
                assert all(r["bytes"] == size and r["copies"] == len(spans) and r["ms"] > 0 for r in records)
                ts.append(np.median([r["ms"] for r in records]))
                mb.append(size/2**20)
                calls.append(len(spans))
            times[p] = np.array(ts)
            print(n, p, "MiB copies ms", np.round([np.mean(mb), np.mean(calls), np.mean(ts)], 5))
        x = times["union"]
        for p, y in times.items():
            print("union/", p, round(x.sum()/y.sum(), 5),
                  np.quantile(x[draws].sum(1)/y[draws].sum(1), [.025, .975]).round(5),
                  "wins", sum(x < y))
    for d in data:
        for p, r in d["counters"].items():
            print("RX topic", d["topic"], p, "median KB/s", np.median(r["rx_kbps"]),
                  "windows", len(r["rx_kbps"]), "calls", r["calls"], "generation", r["generation"])
    for mode in MODES:
        def values(name):
            return np.array([np.mean(d["modes"][mode][name]) for d in data])
        print(mode, "mean F1, EM, ms, board J, max allocated MiB",
              np.round([values("f1").mean(), values("em").mean(), values("ms").mean(),
                        values("joules").mean(), values("peak_bytes").max()/2**20], 5))
    for a, b in (("rotate", "original"), ("rotate", "fresh")):
        delta = np.array([np.mean(d["modes"][a]["f1"])-np.mean(d["modes"][b]["f1"]) for d in data])
        print(a, "-", b, delta.mean(), np.quantile(delta[draws].mean(1), [.025, .975]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
