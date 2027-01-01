"""Paired decomposition of contextualization and position effects."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from qa_report import read


def main(root):
    articles = read(root)
    controls = []
    for i in range(len(articles)):
        row = json.loads((root/f"context-{i:02d}.json").read_text())
        assert row["article"]==i
        for name in ("context_control.py","qa.py"):
            assert row["code"][name]==hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        controls.append(row["records"])
    sample = np.random.default_rng(42).integers(0,48,size=(10000,48))
    rows = []
    for name in ("individual","cap12","common"):
        covered = np.array([d[name]["covered"] for d in articles],dtype=bool)
        values = {"cached":np.array([d[name]["f1"] for d in articles])}
        for key in ("gapped","compact"):
            values[key] = np.array([d[name][key]["f1"] for d in controls])
        assert all(v.shape==(48,8) and ((0<=v)&(v<=1)).all() for v in values.values())
        for label,mask in (("all",np.ones_like(covered)),("covered",covered),("miss",~covered)):
            counts = mask.sum(1)[sample].sum(1)
            for a,b in (("cached","gapped"),("gapped","compact"),("cached","compact")):
                x,y = values[a],values[b]
                totals = ((x-y)*mask).sum(1)
                valid = counts>0
                boots = totals[sample].sum(1)[valid]/counts[valid]
                lo,hi = np.quantile(boots,[.025,.975])
                rows.append(dict(policy=name, subset=label, n=mask.sum(), left=a, right=b,
                                 left_f1=x[mask].mean(),right_f1=y[mask].mean(),
                                 difference=(x-y)[mask].mean(),lo=lo,hi=hi))
                if label=="all" or (a,b)==("cached","gapped"):
                    print(name,label,a,b,mask.sum(), *(round(float(v),4) for v in list(rows[-1].values())[5:]))
    with (root/"context.csv").open("w",newline="") as f:
        w=csv.DictWriter(f, fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
