"""Cross-device checks. Match inputs before contrasting quality or fixed-trace policy choices."""
import csv
import json
from pathlib import Path

import numpy as np


def get(path):
    return json.loads(path.read_text())


def traces(mac, gpu):
    for name in ("parallel", "distinct"):
        a, b = [get(p/(name+".json")) for p in (mac, gpu)]
        for k in ("layers", "context", "questions"):
            assert a[k] == b[k]
        for p in (mac, gpu):
            with np.load(p/(name+".npz")) as f:
                assert f["mass"].shape == (8, 3, 32, 14, 64)
                assert np.isfinite(f["mass"]).all()
        print(name, "sample IDs changed", (np.array(a["samples"]) != b["samples"]).sum())
    for p in (mac, gpu):
        for file, count in (("predict",360), ("popularity",144), ("replay",1152)):
            with (p/(file+".csv")).open() as f:
                assert len(list(csv.DictReader(f))) == count
        assert len(get(p/"controls.json")) == 8
    def choices(path):
        with (path/"dispatch.csv").open() as f:
            return {(int(r["kib"]), int(r["streams"])): r for r in csv.DictReader(f)}
    ref, run = choices(mac), choices(gpu/"fixed")
    assert len(ref) == 18 and ref.keys() == run.keys()
    print("policy changes", sum(v["choice"] != ref[k]["choice"] for k,v in run.items()))
    for policy in ("independent", "union", "dense", "chosen_us", "best_us"):
        print(policy, sum(float(r[policy]) for r in run.values()))
    print("Mac choices on GPU", sum(float(v[ref[k]["choice"]]) for k,v in run.items()))


def answers(a, b):
    draws = np.random.default_rng(502).integers(48, size=(10000, 48))
    pairs = []
    for i in range(48):
        mac, gpu = [get(root/f"article-{i:02d}.json") for root in (a, b)]
        for field in ("article", "ids", "evidence", "code"):
            assert mac[field] == gpu[field]
        for policy in mac["policies"]:
            for field in ("blocks", "union", "covered"):
                assert mac["policies"][policy][field] == gpu["policies"][policy][field]
        pairs.append([x["policies"] for x in (mac, gpu)])
    for p in ("dense", "individual", "cap12", "cap8", "common", "random"):
        values = np.array([[x[p]["f1"] for x in pair] for pair in pairs])
        delta = (values[:, 1] - values[:, 0]).mean(1)
        print(b.name, p, "Mac, CUDA F1", values.mean((0, 2)).round(5),
              "changed question F1", (values[:, 1] != values[:, 0]).sum(),
              "delta", round(delta.mean(), 5), np.quantile(delta[draws].mean(1), [.025, .975]).round(5))


def long_context(a, b):
    entries = list(a.glob("topic-*.json"))
    assert len(entries) == len(list(b.glob("topic-*.json"))) == 24
    for file in entries:
        mac, gpu = get(file), get(b/file.name)
        if "choices" in mac:
            for k in ("topic", "gold", "questions", "source", "choices"):
                assert mac[k] == gpu[k]
        else:
            for k in ("topic", "original", "source_papers", "question_ids", "gold", "shape"):
                assert mac[k] == gpu[k]
            def selections(d):
                return {(row["size"], row["method"]): row["blocks"] for row in d["runs"]}
            assert selections(mac) == selections(gpu)
    print(b.name, "24 paired inputs, identical selections")


if __name__ == "__main__":
    traces(Path("results/mac-full"), Path("results/rtx5080"))
    for tag in ("", "3b-"):
        answers(*(Path(f"results/squad-{tag}{s}") for s in ("mac", "rtx5080")))
    for tag in ("lengths-", "positions-", "positions-3b-"):
        long_context(*(Path(f"results/{tag}{s}") for s in ("mac", "rtx5080")))
