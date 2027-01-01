#!/usr/bin/env bash
set -euo pipefail
device=${1:?specify mps or cuda}
out=${2:?specify a fresh or matching run directory}
shift 2
python run.py --device "$device" --out "$out" "$@"
python analyze.py "$out"
python controls.py "$out"
python predict.py "$out"
python popularity.py "$out"
for scale in 1 8 32; do
    python bench.py "$out" --device "$device" --scale "$scale" --output "$out/fetch-$scale.csv"
done
python summary.py "$out" | tee "$out/summary.txt"
python dispatch.py "$out"
