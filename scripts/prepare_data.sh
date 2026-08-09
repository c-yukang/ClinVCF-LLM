#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python tools/prepare_stage1.py
