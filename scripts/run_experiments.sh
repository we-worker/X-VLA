#!/usr/bin/env bash
# Bounded experiment sequence; fail immediately on errors. GPU use is sequential.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source env.sh
python -u scripts/finish_model_download.py --wait-seconds 7200
python scripts/prepare_data.py
python -u scripts/train_lora.py --experiment three --steps 100 --batch-size 8 \
  --warmup 10 --eval-interval 100 --output outputs/three_smoke
python -u scripts/train_lora.py --experiment milk --steps 500 --batch-size 8 \
  --warmup 50 --output outputs/milk_lora
python -u scripts/train_lora.py --experiment three --steps 3000 --batch-size 8 \
  --output outputs/three_lora
for run in milk_lora three_lora; do
  python scripts/plot_results.py "outputs/$run"
done
python -u scripts/evaluate_offline.py --experiment three --adapter outputs/three_lora/best \
  --output reports/three_offline.json
python -u scripts/evaluate_offline.py --experiment three --adapter outputs/three_lora/latest \
  --output reports/three_final_offline.json
python -u scripts/evaluate_sim.py --adapter outputs/three_lora/best \
  --episodes 10 --output reports/three_sim
echo 'Configured experiments and evaluation completed.'
