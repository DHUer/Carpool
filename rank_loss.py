"""Account for answer differences by whether a question keeps its top hit."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from qa_report import read

root=Path(sys.argv[1])
articles=read(root)
summary=[]
for cap in (8,12):
    for method in ("pooled","greedy","round"):
        rows=[]
        for i,article in enumerate(articles):
            ref=article["individual"]
            if method=="greedy":
                candidate=article[f"cap{cap}"]
            else:
                record=json.loads((root/f"{method}-{i:02d}.json").read_text())
                candidate=record["policies"][str(cap)]
            for j,base in enumerate(ref["blocks"]):
                choice=candidate["blocks"][j]
                rows.append([base[0] in choice,len(set(base)&set(choice)),candidate["f1"][j]-ref["f1"][j]])
        keep,overlap,delta=np.array(rows).T
        for flag in (0,1):
            mask=keep==flag
            if not mask.any():
                continue
            summary.append(dict(cap=cap,method=method,kept_first=flag,n=mask.sum(),
                                shared=overlap[mask].mean(),delta=delta[mask].mean(),
                                contribution=delta[mask].sum()/len(rows)))
            print(summary[-1])
with (root/"rank.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=summary[0],lineterminator="\n")
    w.writeheader()
    w.writerows(summary)
