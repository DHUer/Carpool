"""Compute a paired forest plot from the per-topic position experiments."""
import csv
from pathlib import Path
import sys


def read(root):
    with (root/"summary.csv").open() as f:
        return {(r["left"],r["right"]):[100*float(r[k]) for k in ("delta","low","high")]
                for r in csv.DictReader(f)}


small,large=map(Path,sys.argv[1:])
data=[read(p) for p in (small,large)]
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 362" width="970" height="362">',
     '<title>Mean paired change in answer F1 and topic bootstrap intervals</title>',
     '<rect width="970" height="362" fill="white"/>',
     '<g font-family="Arial, sans-serif" fill="#15354b" font-size="17">']


def label(x,y,s,size=17,anchor="start",color="#15354b"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{s}</text>')


def line(x,y,u,v,color,width=1):
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')


def x(v):
    return 580+v*5.8


colors=["#00796b","#754399"]
label(5,28,"Effect of changing positions",22)
for k,name in enumerate(("0.5B","3B")):
    line(692+128*k,20,725+128*k,20,colors[k],4)
    label(733+128*k,26,name,17)
for v in (-40,-20,0,20,40):
    line(x(v),52,x(v),290,"#8190a0" if v==0 else "#d5dfe6",2 if v==0 else 1)
    label(x(v),313,str(v),16,"middle")
contrasts=[("shift","short","Move only the question","Same keys, 2K to 16K offset"),
           ("trim","original","Remove trailing gap","Question follows last block"),
           ("rotate","original","Close all gaps","Reposition keys and question"),
           ("rotate","fresh","Reuse versus recompute","Both with compact positions")]
for i,(a,b,name,desc) in enumerate(contrasts):
    y=78+i*61
    label(5,y-2,name,18)
    label(5,y+18,desc,15,color="#485a6d")
    for k,record in enumerate(data):
        delta,lo,hi=record[a,b]
        yy=y-9+19*k
        color=colors[k]
        line(x(lo),yy,x(hi),yy,color,3)
        for v in (lo,hi):
            line(x(v),yy-5,x(v),yy+5,color,1.8)
        svg.append(f'<circle cx="{x(delta)}" cy="{yy}" r="5" fill="{color}"/>')
        label(953,yy+5,f"{delta:+.1f}",16,"end",color)
label(578,344,"F1 point change  ·  95% paired article intervals",17,"middle")
svg.append("</g></svg>")
(large/"positions.svg").write_text("\n".join(svg)+"\n")
