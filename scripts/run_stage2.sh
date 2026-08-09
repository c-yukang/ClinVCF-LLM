#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-2}" cli/run_stage2.py --config configs/stage2.yaml --mode all
