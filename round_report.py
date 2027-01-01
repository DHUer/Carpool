import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from qa_report import read

root = Path(sys.argv[1])
articles = read(root)
control = [json.loads((root/f"round-{i:02d}.json").read_text()) for i in range(48)]
for record in control:
    for name,digest in record["code"].items():
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == digest
sample = np.random.default_rng(42).integers(0,48,size=(10000,48))
for cap in (8,12):
    greedy = [a["cap"+str(cap)] for a in articles]
    round_robin = [r["policies"][str(cap)] for r in control]
    assert all(p["union"]==len(np.unique(p["blocks"]))<=cap for p in round_robin)
    for a,b in zip(greedy,round_robin):
        for j,(x,y) in enumerate(zip(a["blocks"],b["blocks"])):
            if sorted(x)==sorted(y):
                assert a["f1"][j]==b["f1"][j] and a["em"][j]==b["em"][j]
    for key in ("union","em","f1"):
        g,p = [np.array([np.mean(row[key]) for row in policy]) for policy in (greedy,round_robin)]
        diff = g-p
        print(cap,key,"greedy round_robin delta 95% CI",g.mean(),p.mean(),diff.mean(),
              np.quantile(diff[sample].mean(1),[.025,.975]))
