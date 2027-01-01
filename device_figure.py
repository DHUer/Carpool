"""Calibration choices on the same trace. Cells show held-out latency."""
from pathlib import Path
import csv

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="810" height="358" viewBox="0 0 810 358">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="Arial, sans-serif" font-size="16" fill="#152e45" text-anchor="middle">']


def label(x, y, text, color="#152e45", bold=False, left=False):
    opts = (' font-weight="bold"' if bold else '') + (' text-anchor="start"' if left else '')
    svg.append(f'<text x="{x}" y="{y}" fill="{color}"{opts}>{text}</text>')


color = dict(independent="#d8e7ed", union="#bde8db", dense="#f7d8b8")
label(8, 20, "KiB per block", bold=True, left=True)
label(464, 20, "Concurrent streams", bold=True)
for col, n in enumerate((1,2,4,8,16,32)):
    label(183+110*col, 47, str(n))
for i, (name, root) in enumerate([("M4 Max", "mac-full"), ("RTX 5080", "rtx5080/fixed")]):
    with Path(f"results/{root}/dispatch.csv").open() as f:
        data = {(int(r["kib"]), int(r["streams"])):r for r in csv.DictReader(f)}
    for j, size in enumerate((8,64,256)):
        y = 55 + 126*i + j*37
        label(7, y+23, name if j == 1 else "", bold=True, left=True)
        label(108, y+23, str(size))
        for k, n in enumerate((1,2,4,8,16,32)):
            r = data[size,n]
            p = r["choice"]
            x = 130 + 110*k
            svg.append(f'<rect x="{x}" y="{y}" width="106" height="34" rx="3" fill="{color[p]}"/>')
            label(x+53, y+23, f'{p[0].upper()}   {float(r["chosen_us"]):.0f}')
for j, (key, value) in enumerate(color.items()):
    x = 13+189*j
    svg.append(f'<rect x="{x}" y="316" width="24" height="20" fill="{value}"/>')
    label(x+32, 332, key[0].upper()+"   "+key, left=True)
label(788, 332, "", left=True)
label(570, 332, "Test median in µs per step", left=True)
svg.append("</g></svg>")
Path("results/rtx5080/device.svg").write_text("\n".join(svg)+"\n", encoding="utf-8", newline="\n")
