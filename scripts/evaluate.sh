#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python evaluation/evaluate.py outputs/predictions/test.jsonl --ks 1,3,5,10 --output-json outputs/predictions/test_metrics.json
