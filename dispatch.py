"""Calibrate a policy table on five repetitions, evaluate on the other six."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
policies = ("independent", "union", "dense")
rows = []
for scale in (1, 8, 32):
    with (root / f"fetch-{scale}.csv").open() as f:
        data = list(csv.DictReader(f))
    for n in (1, 2, 4, 8, 16, 32):
        train, test = {}, {}
        for p in policies:
            runs = {int(r["rep"]): float(r["us_per_step"]) for r in data
                    if int(r["streams"]) == n and r["policy"] == p}
            assert set(runs) == set(range(11))
            train[p] = median(runs[i] for i in range(5))
            test[p] = median(runs[i] for i in range(5, 11))
        choice = min(train, key=train.get)
        rows.append(dict(kib=8*scale, streams=n, choice=choice, **test,
                         chosen_us=test[choice], best_us=min(test.values())))
with (root / "dispatch.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("Sum of test medians in microseconds for one step per cell")
for field in (*policies, "chosen_us", "best_us"):
    print(field, round(sum(r[field] for r in rows), 2))
print("Fastest choices", sum(r["chosen_us"] == r["best_us"] for r in rows), "/", len(rows))
