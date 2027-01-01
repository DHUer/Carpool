"""Validate complete sweeps and show median microseconds per step."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
for scale in (1, 8, 32):
    with (root / f"fetch-{scale}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 198 and all(int(r["scale"]) == scale for r in rows)
    print("KiB/block streams independent union dense")
    for n in (1, 2, 4, 8, 16, 32):
        times = []
        for policy in ("independent", "union", "dense"):
            runs = [r for r in rows if int(r["streams"]) == n and r["policy"] == policy]
            assert sorted(int(r["rep"]) for r in runs) == list(range(11))
            times.append(round(median(float(r["us_per_step"]) for r in runs), 2))
        print(8 * scale, n, *times)
