#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
mkdir -p outputs/predictions
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" evaluation/predict.py --checkpoint outputs/stage3/best --inputs data/raw/test/family --output outputs/predictions/test.jsonl
