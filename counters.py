"""Paired NVML byte-count snapshots, including known-size copy controls."""
import argparse
import json
from pathlib import Path
import random

import pynvml as nv
import torch

from accelerator import sha
from pinned import PATHS, prepare, transfer
from runtime import save


def snapshot(board):
    ids = (nv.NVML_FI_DEV_PCIE_COUNT_RX_BYTES, nv.NVML_FI_DEV_PCIE_COUNT_TX_BYTES)
    out = []
    for v in nv.nvmlDeviceGetFieldValues(board, ids):
        assert v.nvmlReturn == nv.NVML_SUCCESS and v.valueType == nv.NVML_VALUE_TYPE_UNSIGNED_INT
        out.append((v.timestamp, v.value.uiVal))
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    nv.nvmlInit()
    assert torch.cuda.device_count() == nv.nvmlDeviceGetCount() == 1
    board = nv.nvmlDeviceGetHandleByIndex(0)
    ref = json.loads((out/"topic-00.json").read_text())
    host = torch.empty(256,28,2,4,64,128, dtype=torch.bfloat16, pin_memory=True)
    host.copy_(torch.arange(256).view(-1,1,1,1,1,1))
    resident = host.cuda()
    buf = torch.empty_like(resident)
    records = []
    for n in (1,8):
        recipes = {p:prepare(host, ref["rows"][:n], p) for p in PATHS}
        paths = list(PATHS) + ["idle", "copy4", "copy32", "copy256"]
        for rep in range(-1, 21):
            for p in random.Random(576+n+rep).sample(paths,len(paths)):
                if p.startswith("copy"):
                    count = int(p[4:])
                elif p != "idle":
                    count = sum(b-a for a,b in recipes[p][0])
                else:
                    count = 0
                torch.cuda.synchronize()
                start = snapshot(board)
                if p.startswith("copy"):
                    buf[:count].copy_(host[:count], non_blocking=True)
                elif p != "idle":
                    result = transfer(host, resident, buf, recipes[p], p)
                torch.cuda.synchronize()
                end = snapshot(board)
                if rep >= 0:
                    records.append(dict(streams=n, rep=rep, path=p, payload=count*ref["stride"],
                                        start=start, end=end))
    save(out/"counts.json", dict(runs=records, topic=0, code={f:sha(Path(f)) for f in (
        "counters.py","pinned.py","storage.py")}))


if __name__ == "__main__":
    main()
