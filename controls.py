"""Check for sink dependence and GQA averaging effects at eight blocks."""
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

from analyze import groups, jaccard
from runtime import save

root = Path(sys.argv[1])
rows = []
for mode in ("parallel", "distinct"):
    m = np.load(root / (mode + ".npz"))["mass"]
    for unit, a in (("kv",groups(m)), ("query",m.transpose(0,1,3,2,4))):
        top = np.argsort(-a, kind="stable", axis=-1)[..., :8]
        for exclude in (False, True):
            overlaps = []
            for step in top.reshape(-1,32,8):
                sets = [set(s) - ({0} if exclude else set()) for s in step]
                overlaps.extend(jaccard(s,t) for s,t in combinations(sets,2))
            rows.append(dict(mode=mode, unit=unit, drop_zero=exclude, jaccard=float(np.mean(overlaps))))
            print(rows[-1])
save(root / "controls.json", rows)
