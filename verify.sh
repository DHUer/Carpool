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
