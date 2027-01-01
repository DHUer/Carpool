#!/usr/bin/env bash
# Recompute the CPU-only analyses in a temporary copy. No model or dataset download.
set -euo pipefail
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python -m unittest test_allocation test_storage
for name in squad-mac squad-3b-mac; do
    cp -R "results/$name" "$tmp/$name"
    python qa_report.py "$tmp/$name"
    python pooled_report.py "$tmp/$name"
    python round_report.py "$tmp/$name"
    python rank_loss.py "$tmp/$name"
    diff "results/$name/summary.csv" "$tmp/$name/summary.csv"
    diff "results/$name/rank.csv" "$tmp/$name/rank.csv"
done
python context_report.py "$tmp/squad-mac"
diff results/squad-mac/context.csv "$tmp/squad-mac/context.csv"
python model_report.py "$tmp/squad-mac" "$tmp/squad-3b-mac"
python qasper_report.py results/qasper.csv
for name in storage-mac storage-repeat serve-mac; do
    cp -R "results/$name" "$tmp/$name"
    python "${name%-*}_report.py" "$tmp/$name" "$tmp/squad-mac"
    diff "results/$name/summary.csv" "$tmp/$name/summary.csv"
done
python -m unittest test_positions
for name in lengths-mac positions-mac positions-3b-mac placement-mac; do
    cp -R "results/$name" "$tmp/$name"
done
python lengths_report.py "$tmp/lengths-mac"
python positions_report.py "$tmp/positions-mac"
python positions_report.py "$tmp/positions-3b-mac"
python position_compare.py "$tmp/positions-mac" "$tmp/positions-3b-mac"
python placement_report.py "$tmp/placement-mac" "$tmp/positions-mac"
for name in lengths-mac positions-mac positions-3b-mac placement-mac; do
    diff "results/$name/summary.csv" "$tmp/$name/summary.csv"
done
for suffix in mac 3b-mac; do
    cp -R "results/gap-$suffix" "$tmp/gap-$suffix"
    python gap_report.py "$tmp/gap-$suffix" "$tmp/positions-$suffix"
    diff "results/gap-$suffix/summary.csv" "$tmp/gap-$suffix/summary.csv"
done
