"""Compare delivered copy payload rates to independently sampled PCIe RX."""
from pathlib import Path
import json
import sys

import numpy as np

from accelerator import sha
from pinned import PATHS


def main(root):
    d = json.loads((root/"link.json").read_text())
    assert d["topic"] == 0 and len(d["runs"]) == 3*(len(PATHS)+2)
    ref = json.loads((root/"topic-00.json").read_text())
    for k,v in d["code"].items():
        assert sha(Path(k)) == v
    sizes = {r["path"]:r["bytes"] for r in ref["runs"] if r["streams"] == 8}
    sizes.update(idle=0, upload=ref["stride"]*256)
    print("Path, samples, payload GiB/s, sampled RX GiB/s, RX trial range, sampled TX GiB/s")
    for name, size in sizes.items():
        parts = [r for r in d["runs"] if r["path"] == name]
        assert [r["rep"] for r in parts] == [0,1,2]
        assert all(r["payload"] == size and r["seconds"] >= 1.5 for r in parts)
        rates = [r["calls"]*size/r["seconds"]/2**30 for r in parts]
        rx, tx = [], []
        for r in parts:
            ms, x, y = np.array(r["samples"]).T
            assert len(ms) >= 25 and np.all(np.diff(ms) > 0) and ms[-1] < r["seconds"]*1000
            rx.append(np.mean(x)/2**20)
            tx.append(np.mean(y)/2**20)
        print(name, sum(len(r["samples"]) for r in parts),
              np.round([np.mean(rates), np.mean(rx), min(rx), max(rx), np.mean(tx)], 4))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
