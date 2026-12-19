#!/bin/bash

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

ckpt_specs=("$@")
if [[ ${#ckpt_specs[@]} -eq 0 ]]; then
    ckpt_specs=("${OUTPUT_DIR:-qwen25}")
fi

K=16
read -r -a gpus <<< "${EVAL_GPUS:-0 1 2 3 4 5 6 7}"
read -r -a steps <<< "${EVAL_STEPS:-500}"
read -r -a datasets <<< "${EVAL_DATASETS:-aime24 aime25 amc23 math500 minerva_math olympiadbench gpqa mmlu_pro}"

for spec in "${ckpt_specs[@]}"; do
    case "$spec" in
        llama32) ckpt_dir="./outputs/sort_Llama-3.2-3B-Instruct" ;;
        qwen25) ckpt_dir="./outputs/sort_Qwen2.5-7B-Instruct" ;;
        qwen3) ckpt_dir="./outputs/sort_Qwen3-4B-Instruct-2507" ;;
        *) ckpt_dir="${spec%/}" ;;
    esac

    case "${ckpt_dir##*/}" in
        sort_Qwen2.5-7B-Instruct|sort_Qwen3-4B-Instruct-2507) default_for_luffy=True ;;
        *) default_for_luffy=False ;;
    esac
    for_luffy="${FOR_LUFFY:-$default_for_luffy}"

    score_files=()
    for step in "${steps[@]}"; do
        checkpoint="${ckpt_dir}/global_step_${step}"
        if [[ ! -d "${checkpoint}/actor" ]]; then
            printf 'Actor checkpoint not found at %s\n' "${checkpoint}/actor" >&2
            exit 1
        fi

        python3 -m verl.model_merger merge \
            --backend fsdp \
            --local_dir "${checkpoint}/actor" \
            --target_dir "${checkpoint}/merged"

        for dataset in "${datasets[@]}"; do
            output_dir="${checkpoint}/${dataset}"
            mkdir -p -- "$output_dir"
            printf 'Evaluating %s on %s with %s samples per question\n' "$checkpoint" "$dataset" "$K"

            pids=()
            for i in "${!gpus[@]}"; do
                CUDA_VISIBLE_DEVICES="${gpus[i]}" python3 eval/gen_data.py \
                    --local_index "$i" \
                    --my_world_size "${#gpus[@]}" \
                    --model_name_or_path "${checkpoint}/merged" \
                    --max_input_length "${EVAL_CONTEXT_LENGTH:-32768}" \
                    --max_new_tokens "${EVAL_MAX_NEW_TOKENS:-16384}" \
                    --temperature 0.6 \
                    --top_p 0.95 \
                    --output_dir "$output_dir" \
                    --K "$K" \
                    --for_luffy "$for_luffy" \
                    --dataset_name_or_path "baohao/${dataset}" &
                pids+=("$!")
            done

            generation_failed=0
            for pid in "${pids[@]}"; do
                if ! wait "$pid"; then
                    generation_failed=1
                fi
            done
            if (( generation_failed )); then
                printf 'Generation failed for %s on %s\n' "$checkpoint" "$dataset" >&2
                exit 1
            fi

            python3 eval/merge_data.py \
                --base_path "$output_dir" \
                --output_dir "${output_dir}/merged_data.jsonl" \
                --num_datasets "${#gpus[@]}"

            record_path="${output_dir}/record_oat.txt"
            python3 eval/compute_score.py \
                --dataset_path "${output_dir}/merged_data.jsonl" \
                --use_oat_grader \
                --record_path "$record_path"
            score_files+=("$record_path")
        done
    done

    cat -- "${score_files[@]}" > "${ckpt_dir}/summary.txt"
    printf 'Summary saved to %s\n' "${ckpt_dir}/summary.txt"
done
