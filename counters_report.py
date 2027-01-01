"""Validate wrapping PCIe field deltas against known-size DMA controls."""
import json
from pathlib import Path
import sys
import numpy as np
from accelerator import sha


def main(root):
    ref = json.loads((root/"topic-00.json").read_text())
    d = json.loads((root/"counts.json").read_text())
    assert d["topic"] == 0 and len(d["runs"]) == 2*9*21
    for k, v in d["code"].items():
        assert sha(Path(k)) == v
    print("Streams path payload MiB, RX p10 median p90 MiB, TX median MiB, max window us")
    for n in (1,8):
        sizes = {r["path"]:r["bytes"] for r in ref["runs"] if r["streams"] == n}
        sizes["idle"] = 0
        sizes.update({f"copy{k}":k*ref["stride"] for k in (4,32,256)})
        for name, size in sizes.items():
            parts = [r for r in d["runs"] if r["path"] == name and r["streams"] == n]
            assert [r["rep"] for r in parts] == list(range(21))
            assert all(r["payload"] == size for r in parts)
            start, end = [np.array([r[key] for r in parts], dtype=np.int64) for key in ("start","end")]
            us = end[:,:,0] - start[:,:,0]
            # A Gen5 x16 direction cannot deliver 2^32 bytes in 60 milliseconds.
            assert us.min() > 0 and us.max() < 60000
            rx, tx = ((end[:,:,1] - start[:,:,1]) % 2**32).T/2**20
            print(n, name, size/2**20, np.quantile(rx,[.1,.5,.9]).round(5),
                  round(float(np.median(tx)), 5), us.max())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
