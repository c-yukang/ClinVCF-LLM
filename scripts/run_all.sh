#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f data/processed/stage1/train.jsonl ]]; then
  bash scripts/prepare_data.sh
fi
bash scripts/run_stage1.sh
bash scripts/run_stage2.sh
bash scripts/run_stage3.sh
bash scripts/predict.sh
bash scripts/evaluate.sh
