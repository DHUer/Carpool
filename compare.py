"""Compare fixed-trace timing sweeps after summary.py passes."""
import csv
from pathlib import Path
from statistics import median
import sys


def times(root):
    result = {}
    for scale in (1, 8, 32):
        with (root / f"fetch-{scale}.csv").open() as f:
            for r in csv.DictReader(f):
                assert int(r["scale"]) == scale
                key = (8*scale, int(r["streams"]), r["policy"])
                result.setdefault(key, []).append(float(r["us_per_step"]))
    assert len(result) == 54 and all(len(v) == 11 and min(v) > 0 for v in result.values())
    return result


a, b = map(lambda path: times(Path(path)), sys.argv[1:])
assert a.keys() == b.keys()
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["KiB", "streams", "policy", "base_us", "target_us", "base_over_target"])
for key in sorted(a):
    x, y = median(a[key]), median(b[key])
    writer.writerow([*key, x, y, x/y])
