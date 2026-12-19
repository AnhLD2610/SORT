#!/bin/bash

set -euo pipefail

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
export TRAIN_FILE="${TRAIN_FILE:-./data/luffy/train.parquet}"
export SFT_BATCH_SIZE="${SFT_BATCH_SIZE:-16}"
export N_ROLLOUTS="${N_ROLLOUTS:-8}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_sort.sh" "$@"
