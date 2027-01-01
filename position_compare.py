"""Across-model contrasts keep the assigned IDs, prompts and paired topics fixed."""
import json
from pathlib import Path
import sys

import numpy as np

from positions_report import read

roots=list(map(Path,sys.argv[1:]))
small,large=map(read,roots)
for a,b in zip(small,large,strict=True):
    for k in ("topic","gold","questions","source","choices"):
        assert a[k]==b[k]
for root,name in zip(roots,("0.5B","3B")):
    assert name in json.loads((root/"environment.json").read_text())["model"]
sample=np.random.default_rng(973).integers(0,24,size=(10000,24))
for a,b in (("rotate","original"),("shift","short"),("rotate","trim"),("rotate","dense")):
    values=np.array([[np.mean(r["modes"][a]["f1"])-np.mean(r["modes"][b]["f1"])
                      for r in run] for run in (small,large)])
    difference=values[1]-values[0]
    print(a,b,values.mean(1).round(4),difference.mean(),np.quantile(difference[sample].mean(1),[.025,.975]))
