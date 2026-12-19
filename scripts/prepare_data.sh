#!/bin/bash

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

train_dataset="${TRAIN_DATASET:-AnhLD2610/SORT-luffy-prompt}"
case "$train_dataset" in
    AnhLD2610/SORT-luffy-prompt|AnhLD2610/SORT-normal-prompt|baohao/luffy_train|baohao/sage_train)
        train_remote_file="train.parquet"
        ;;
    AnhLD2610/my_dataset_normal_prompt) train_remote_file="data/train-00000-of-00001.parquet" ;;
    *)
        printf 'Unsupported TRAIN_DATASET %s. Supply a local Parquet file through TRAIN_FILE instead.\n' "$train_dataset" >&2
        exit 1
        ;;
esac

train_parquet=$(hf download "$train_dataset" "$train_remote_file" --repo-type dataset --quiet)
val_parquet=$(hf download baohao/sage_validation test.parquet --repo-type dataset --quiet)

train_file="${TRAIN_FILE:-./data/train.parquet}"
val_file="${VAL_FILE:-./data/test.parquet}"
mkdir -p -- "$(dirname -- "$train_file")" "$(dirname -- "$val_file")"
cp -- "$train_parquet" "$train_file"
cp -- "$val_parquet" "$val_file"
