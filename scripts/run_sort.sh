#!/bin/bash

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

model_name_or_path="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
model_name="${model_name_or_path##*/}"

max_skeleton_length="${MAX_SKELETON_LENGTH:-8192}"
skeleton_temperature=0.6
skeleton_top_p=0.9
max_skeleton_prompt_length="${MAX_SKELETON_PROMPT_LENGTH:-10240}"
sft_loss_coeff=1.0
sft_batch_size="${SFT_BATCH_SIZE:-16}"

project_name="SORT"
experiment_name="${EXPERIMENT_NAME:-sort_${model_name}}"

ckpts_dir="${OUTPUT_DIR:-./outputs/${experiment_name}}"
mkdir -p "${ckpts_dir}/logs"
export TENSORBOARD_DIR="${ckpts_dir}/tensorboard"

NGPUS="${NGPUS:-8}"
train_prompt_bsz=128
train_prompt_mini_bsz=64
ppo_micro_bsz_per_gpu=4
log_prob_micro_bsz_per_gpu=4

algorithm=grpo
n="${N_ROLLOUTS:-8}"
kl_coef=0.000
use_kl_in_reward=False
use_kl_loss=False
kl_loss_coef=0.0
clip_ratio_low=0.2
clip_ratio_high=0.28

max_prompt_length=2048
max_response_length=8192
rollout_context=$((max_prompt_length + max_response_length))
plan_context=$((max_skeleton_prompt_length + max_skeleton_length))
max_model_len="${MAX_MODEL_LEN:-$((rollout_context > plan_context ? rollout_context : plan_context))}"

lr=1e-6
sft_lr=1e-6

total_training_steps=500
total_epochs=1000
save_freq=50
test_freq=-1
val_before_train=False

train_path="${TRAIN_FILE:-./data/train.parquet}"
test_path="${VAL_FILE:-$train_path}"
train_files="['${train_path}']"
test_files="['${test_path}']"

python3 -c "from recipe.sort.prompt import SKELETON_USER_PROMPT_TEMPLATE; print(SKELETON_USER_PROMPT_TEMPLATE)" > "${ckpts_dir}/logs/skeleton_prompt_template.txt"

python3 -m recipe.sort.main_sort \
    algorithm.adv_estimator=${algorithm} \
    "data.train_files=${train_files}" \
    "data.val_files=${test_files}" \
    data.train_batch_size=${train_prompt_bsz} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.return_raw_chat=True \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.prompt_key="prompt" \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    "actor_rollout_ref.model.path=${model_name_or_path}" \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.actor.sft_lr=${sft_lr} \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.sft_grad_clip=1.0 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_bsz_per_gpu} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${log_prob_micro_bsz_per_gpu} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    actor_rollout_ref.rollout.n=${n} \
    actor_rollout_ref.rollout.max_model_len=${max_model_len} \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${log_prob_micro_bsz_per_gpu} \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.max_skeleton_length=${max_skeleton_length} \
    trainer.skeleton_temperature=${skeleton_temperature} \
    trainer.skeleton_top_p=${skeleton_top_p} \
    trainer.max_skeleton_prompt_length=${max_skeleton_prompt_length} \
    trainer.sft_batch_size=${sft_batch_size} \
    actor_rollout_ref.actor.sft_loss_coeff=${sft_loss_coeff} \
    trainer.critic_warmup=0 \
    trainer.logger="['console','tensorboard']" \
    trainer.project_name=${project_name} \
    "trainer.experiment_name=${experiment_name}" \
    trainer.n_gpus_per_node=${NGPUS} \
    trainer.val_before_train=${val_before_train} \
    trainer.nnodes=1 \
    trainer.save_freq=${save_freq} \
    "trainer.default_local_dir=${ckpts_dir}" \
    trainer.test_freq=${test_freq} \
    trainer.total_training_steps=${total_training_steps} \
    trainer.total_epochs=${total_epochs} \
    trainer.resume_mode="auto" \
    "$@" 2>&1 | tee "${ckpts_dir}/logs/log"
