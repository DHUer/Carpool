"""Topic bootstrap with front and back layout paired within each resample."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from placement import CASES
from positions import HOLDOUT,LONG
from storage import plan


def load(root,source):
    records={}
    for i in HOLDOUT:
        ref=json.loads((source/f"topic-{i:02d}.json").read_text())
        rows=ref["choices"][str(LONG)]
        for layout in ("front","back"):
            obj=json.loads((root/f"{layout}-{i:02d}.json").read_text())
            assert (obj["topic"],obj["layout"])==(i,layout)
            for file,digest in obj["code"].items():
                assert hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()==digest
            n=obj["article_blocks"]
            translated=[sorted((b-n)%256 for b in row) for row in rows]
            assert obj["rows"]==(rows if layout=="front" else translated)
            runs={(r["mode"],r["access"]):r for r in obj["runs"]}
            assert set(runs)==set(CASES) and len(obj["runs"])==len(CASES)
            for (mode,access),r in runs.items():
                assert len(r["f1"])==len(r["em"])==8
                assert all(0<=f<=1 for f in r["f1"]) and 0<r["first"]<r["ms"]
                if access!="text":
                    spans,_=plan(obj["rows"],256,access)
                    assert len(spans)==r["reads"]
                    assert sum(b-a for a,b in spans)*786432==r["bytes"]
                else:
                    assert r["reads"]==r["bytes"]==0
                for key in ("em","f1"):
                    if layout=="front":
                        assert ref["modes"][mode][key]==r[key]
                    if mode=="rotate":
                        assert runs[mode,"union"][key]==r[key]
                    if mode=="fresh" and layout=="back":
                        for j,row in enumerate(rows):
                            if max(row)<n:
                                assert ref["modes"][mode][key][j]==r[key][j]
            records[i,layout]=(runs,np.array([max(row)<n for row in rows]))
    return records


def main(root,source):
    data=load(root,source)
    sample=np.random.default_rng(916).integers(0,24,(10000,24))
    out=[]
    def array(layout,mode,access,metric):
        return np.array([data[i,layout][0][mode,access][metric] for i in HOLDOUT])
    for layout in ("front","back"):
        for mode,access in CASES:
            record=dict(layout=layout,mode=mode,access=access)
            for metric in ("f1","em","first","ms"):
                x=array(layout,mode,access,metric)
                record[metric]=x.mean()
                if metric in ("first","ms"):
                    y=array(layout,"rotate","union",metric)
                    low,high=np.quantile(y[sample].sum(1)/x[sample].sum(1),[.025,.975])
                    record.update({metric+"_ratio":y.sum()/x.sum(),metric+"_lo":low,metric+"_hi":high})
            print(layout,mode,access,*[round(float(v),4) for v in list(record.values())[3:]])
            out.append(record)
    pure=np.array([data[i,"front"][1] for i in HOLDOUT])
    for mask in (np.ones_like(pure),pure):
        denom=mask[sample].sum((1,2))
        for layout in ("front","back"):
            delta=array(layout,"rotate","union","f1")-array(layout,"original","union","f1")
            change=(delta*mask).sum(1)[sample].sum(1)/denom
            print(int(mask.sum()),layout,"rotation delta",delta[mask].mean(),np.quantile(change,[.025,.975]))
            if layout=="front":
                first=change
            else:
                print("front minus back interaction",np.quantile(first-change,[.025,.975]))
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0],lineterminator="\n")
        w.writeheader()
        w.writerows(out)


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
