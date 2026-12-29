#!/usr/bin/env bash
# Reproduce the shipped handout scores from a clone of this repo.
# Usage (from repo root, with the virtualenv active):
#   bash scripts/reproduce_handout.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/starter"

python predict.py --data_dir ../eot_data/english --out /tmp/eot_pred_en.csv
python predict.py --data_dir ../eot_data/hindi   --out /tmp/eot_pred_hi.csv

echo
echo "=== English handout ==="
python score.py --data_dir ../eot_data/english --pred /tmp/eot_pred_en.csv

echo
echo "=== Hindi handout ==="
python score.py --data_dir ../eot_data/hindi --pred /tmp/eot_pred_hi.csv

echo
echo "=== English silence baseline ==="
python baseline.py --data_dir ../eot_data/english --out /tmp/eot_base_en.csv
python score.py --data_dir ../eot_data/english --pred /tmp/eot_base_en.csv

echo
echo "=== Hindi silence baseline ==="
python baseline.py --data_dir ../eot_data/hindi --out /tmp/eot_base_hi.csv
python score.py --data_dir ../eot_data/hindi --pred /tmp/eot_base_hi.csv
