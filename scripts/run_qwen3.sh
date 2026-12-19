#!/bin/bash

set -euo pipefail

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}"
export TRAIN_FILE="${TRAIN_FILE:-./data/luffy/train.parquet}"
export SFT_BATCH_SIZE="${SFT_BATCH_SIZE:-8}"
export N_ROLLOUTS="${N_ROLLOUTS:-4}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_sort.sh" "$@"
