"""Plot logical article traffic and QA quality from the validated summary."""
import csv
from pathlib import Path
import sys

root = Path(sys.argv[1])
with (root/"summary.csv").open() as f:
    data = {r["policy"]:r for r in csv.DictReader(f)}
svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="440" viewBox="0 0 860 440">',
       '<title>Shared article blocks versus SQuAD answer F1</title>',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="Arial, sans-serif" fill="#18334a" font-size="15">']


def label(x,y,text,anchor="start",size=15):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{text}</text>')


def x(n):
    return 75+n*31


def y(f):
    return 362-f*370


label(42,34,"Answer quality under a shared block budget",size=23)
label(42,58,"Eight questions per article  ·  48 articles  ·  Mean answer F1 (%)")
for percent in range(0,81,20):
    yy = y(percent/100)
    svg.append(f'<path d="M75 {yy}H820" stroke="#d5dfe7"/>')
    label(58,yy+5,str(percent),"end")
for n in range(0,25,4):
    label(x(n),386,str(n),"middle")
label(447,420,"Distinct 64-token blocks per article (mean)","middle",17)
positions = {"common":("Common",0,-16),"cap8":("Cap 8",0,-16),
             "cap12":("Cap 12",0,-16),"individual":("Individual",0,-16),
             "random":("Random",0,26),"dense":("Dense",0,26)}
for key,(name,dx,dy) in positions.items():
    r = data[key]
    xx,yy = x(float(r["union"])),y(float(r["f1"]))
    color = "#00796b" if key in ("cap8","cap12","common") else "#703f91"
    svg.append(f'<circle cx="{xx}" cy="{yy}" r="6" fill="{color}"/>')
    label(xx+dx, yy+dy, f'{name}  {100*float(r["f1"]):.1f}',"middle",14)
svg.append("</g></svg>")
(root/"frontier.svg").write_text("\n".join(svg)+"\n")
