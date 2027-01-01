"""Audit the cross-model match and report the interaction with selection policy."""
import json
from pathlib import Path
import sys

import numpy as np
from qa_report import read

roots=list(map(Path,sys.argv[1:]))
assert len(roots)==2
policies=[read(root) for root in roots]
for i in range(48):
    meta=[json.loads((p/f"article-{i:02d}.json").read_text()) for p in roots]
    assert all(meta[0][k]==meta[1][k] for k in ("ids","evidence","code"))
    for name in policies[0][i]:
        assert policies[0][i][name]["blocks"]==policies[1][i][name]["blocks"]
    for p,a in zip(roots,policies):
        pooled=json.loads((p/f"pooled-{i:02d}.json").read_text())["policies"]
        for cap in ("8","12"):
            a[i]["pooled"+cap]=pooled[cap]
    for cap in ("8","12"):
        assert policies[0][i]["pooled"+cap]["blocks"]==policies[1][i]["pooled"+cap]["blocks"]
sample=np.random.default_rng(42).integers(0,48,size=(10000,48))
for label in ("dense","individual","cap8","cap12","pooled8","pooled12","common"):
    f=np.array([[np.mean(a[label]["f1"]) for a in run] for run in policies])
    print(label,f.mean(1).round(5))
for a,b in (("cap8","pooled8"),("cap12","pooled12"),("cap12","individual"),("individual","dense")):
    x=np.array([[np.mean(t[a]["f1"])-np.mean(t[b]["f1"]) for t in run] for run in policies])
    diff=x[1]-x[0]
    print(a,b,"effects",x.mean(1).round(5),"change",diff.mean().round(5),
          "paired CI",np.quantile(diff[sample].mean(1),[.025,.975]).round(5))
