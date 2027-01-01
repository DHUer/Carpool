"""Two views of the same 24-topic sweep."""
import csv
from pathlib import Path
import sys

root=Path(sys.argv[1])
with (root/"summary.csv").open() as f:
    data={(int(r["tokens"]),r["path"]):r for r in csv.DictReader(f)}
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 355" width="920" height="355">',
     '<title>Retrieval speed and answer quality behave differently as distractor context grows</title>',
     '<rect width="920" height="355" fill="white"/>',
     '<g font-family="Arial, sans-serif" fill="#15354b" font-size="16">']


def label(x,y,s,size=16,anchor="start",color="#15354b"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{s}</text>')


def line(x,y,u,v,color,width=1):
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')


for offset,heading,axis,traces in (
        (0,"Time to first token (ms)",100,[("Dense read","dense","first"),("Per question","private","first"),("Union","union","first")]),
        (460,"Evidence coverage and answer F1 (%)",100,[("Coverage","union","covered"),("F1","union","f1")])):
    label(offset+15,24,heading,19)
    for v in (0,25,50,75,100):
        y=288-v*2.05
        line(offset+55,y,offset+435,y,"#dbe2ea")
        label(offset+47,y+5,v,14,"end")
    for j,(name,method,key) in enumerate(traces):
        color=("#70579a","#ba4f1e","#00796b")[j]
        last=None
        x=offset+(18,164,327)[j]
        line(x,52,x+20,52,color,3)
        label(x+26,57,name,15)
        for k,size in enumerate((2048,8192,16384)):
            x=offset+85+k*156
            if j==0:
                label(x,311,f"{size:,}",15,"middle")
            value=float(data[size,method][key])*(1 if offset==0 else 100)
            y=288-value*2.05
            if last is not None:
                line(*last,x,y,color,2.5)
            last=x,y
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')
            if k==2:
                label(x+9,y+4,f"{value:.1f}",14,color=color)
    label(offset+242,341,"Context tokens",16,"middle")
svg.append("</g></svg>")
(root/"lengths.svg").write_text("\n".join(svg)+"\n")
