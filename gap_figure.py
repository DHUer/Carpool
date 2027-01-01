"""Schematic relative positions, with measured F1 read directly from each run."""
import csv
from pathlib import Path
import sys

small,large=map(Path,sys.argv[1:])
def load(root):
    with (root/"summary.csv").open() as f:
        return {r["condition"]:100*float(r["mean"]) for r in csv.DictReader(f)}
scores=[load(small),load(large)]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="316" viewBox="0 0 950 316">',
     '<title>Moving the same position gap around fixed retrieved blocks</title>',
     '<rect width="950" height="316" fill="white"/>',
     '<g font-family="Arial, sans-serif" fill="#15354b" font-size="17">']


def label(x,y,s,size=17,anchor="start",color="#15354b"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}">{s}</text>')


def rect(x,y,w,c):
    svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="28" rx="3" fill="{c}"/>')


label(4,28,"Position change",19)
label(224,28,"Same tensors, different rotary coordinates",19)
label(789,28,"0.5B F1",17,"middle")
label(895,28,"3B F1",17,"middle")
for i,(mode,name,offsets) in enumerate([("base","No added gap",(0,0,0)),("after","After evidence",(0,0,1)),
                                      ("before","Before evidence",(0,1,1)),("common","Common shift",(1,1,1))]):
    y=56+i*53
    label(4,y+20,name)
    for x,s,width,color in ((224,"Header",84,"#435f78"),(314,"Evidence",116,"#00796b"),(436,"Query",78,"#754399")):
        dx=213*offsets[("Header","Evidence","Query").index(s)]
        rect(x+dx,y,width,color)
        label(x+dx+width/2,y+20,s,16,"middle","white")
    if i:
        x=(0,430,308,218)[i]
        svg.append(f'<path d="M{x+10} {y+14}h198" stroke="#86a0b0" stroke-dasharray="5 5"/>')
    for j,d in enumerate(scores):
        label(789+106*j,y+20,f"{d[mode]:.2f}",18,"middle")
label(4,295,"Dashed intervals add 14,336 positions without adding tokens. Scores are means over 192 questions.",16)
svg.append("</g></svg>")
(large/"gap.svg").write_text("\n".join(svg)+"\n")
