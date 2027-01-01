"""Sample NVML during load, with a continuous H2D control and idle and hot-cache controls."""
import argparse
import json
from pathlib import Path
import random
import threading
import time

import pynvml as nv
import torch

from accelerator import sha
from pinned import PATHS, prepare, transfer
from runtime import save


def trial(board, fn):
    # Independent sampling thread. NVML PCIe throughput covers a short window.
    stop = threading.Event()
    samples = []

    def poll():
        while not stop.is_set():
            samples.append([time.perf_counter_ns(),
                            nv.nvmlDeviceGetPcieThroughput(board, nv.NVML_PCIE_UTIL_RX_BYTES),
                            nv.nvmlDeviceGetPcieThroughput(board, nv.NVML_PCIE_UTIL_TX_BYTES)])
            stop.wait(.007)

    if fn:
        fn()
    torch.cuda.synchronize()
    thread = threading.Thread(target=poll)
    thread.start()
    count = 0
    try:
        begin = time.perf_counter_ns()
        while time.perf_counter_ns()-begin < 1_500_000_000 or len(samples) < 36:
            if time.perf_counter_ns()-begin > 15_000_000_000:
                raise TimeoutError(f"Only {len(samples)} NVML windows")
            if fn is None:
                time.sleep(.02)
            else:
                fn()
                torch.cuda.synchronize()
                count += 1
        end = time.perf_counter_ns()
    finally:
        stop.set()
        thread.join()
    records = [[(t-begin)/1e6, rx, tx] for t,rx,tx in samples if begin <= t < end]
    assert len(records) >= 25
    return dict(samples=records, seconds=(end-begin)/1e9, calls=count)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    nv.nvmlInit()
    assert torch.cuda.device_count() == nv.nvmlDeviceGetCount() == 1
    board = nv.nvmlDeviceGetHandleByIndex(0)
    ref = json.loads((args.out/"topic-00.json").read_text())
    assert json.loads((args.out/"environment.json").read_text())["device"] == torch.cuda.get_device_name()
    host = torch.empty(256,28,2,4,64,128, dtype=torch.bfloat16, pin_memory=True)
    host.copy_(torch.arange(256).view(-1,1,1,1,1,1))
    resident = host.cuda()
    buf = torch.empty_like(resident)
    recipes = {p: prepare(host, ref["rows"], p) for p in PATHS}

    def run(p):
        return transfer(host, resident, buf, recipes[p], p)

    checks = run("resident")
    jobs = ["idle", "upload", *PATHS]
    records = []
    for rep in range(3):
        for p in random.Random(1100+rep).sample(jobs,len(jobs)):
            if p == "idle":
                fn, size = None, 0
            elif p == "upload":
                def fn():
                    buf.copy_(host, non_blocking=True)
                size = host.nbytes
            else:
                assert torch.equal(run(p), checks)
                def fn():
                    return run(p)
                size = ref["stride"]*sum(b-a for a,b in recipes[p][0])
            r = trial(board, fn)
            records.append(dict(rep=rep, path=p, payload=size, **r))
            print(rep, p, len(r["samples"]), flush=True)
    save(args.out/"link.json", dict(topic=0, runs=records, code={f:sha(Path(f))
         for f in ("link.py", "pinned.py", "storage.py")}))


if __name__ == "__main__":
    main()
