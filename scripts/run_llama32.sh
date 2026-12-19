#!/bin/bash

set -euo pipefail

export MODEL_PATH="${MODEL_PATH:-meta-llama/Llama-3.2-3B-Instruct}"
export TRAIN_FILE="${TRAIN_FILE:-./data/normal/train.parquet}"
export SFT_BATCH_SIZE="${SFT_BATCH_SIZE:-64}"
export N_ROLLOUTS="${N_ROLLOUTS:-8}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/run_sort.sh" "$@"
