import os
import uuid
from copy import deepcopy
from pprint import pprint
from typing import Any, Optional

import numpy as np
import ray
import torch
from torch.utils.data import Dataset, Sampler
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayWorkerGroup
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_throughout_metrics, compute_timing_metrics
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.ray_trainer import (
    RayPPOTrainer,
    ResourcePoolManager,
    apply_kl_penalty,
    compute_advantage,
    compute_response_mask,
)
from verl.trainer.ppo.utils import Role, WorkerType
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.model import compute_position_id_with_mask
from verl.utils.reward_score.math_verify import extract_boxed_answer
from verl.utils.rollout_skip import RolloutSkip

from recipe.sort.prompt import SKELETON_USER_PROMPT_TEMPLATE, TEACHER_USER_PROMPT_TEMPLATE
from recipe.sort.reward_tracker import RewardTracker


def _restore_terminal_eos_weight(
    sft_token_weights: torch.Tensor,
    responses: torch.Tensor,
    response_mask: torch.Tensor,
    eos_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give only the last supervised EOS a weight of 1."""
    valid = response_mask.bool()
    lengths = valid.sum(dim=-1, dtype=torch.long)
    last_indices = (lengths - 1).clamp(min=0)
    rows = torch.arange(responses.shape[0], device=responses.device)
    has_terminal_eos = (lengths > 0) & responses[rows, last_indices].eq(eos_token_id)

    terminal_eos_mask = torch.zeros_like(valid)
    terminal_eos_mask[rows[has_terminal_eos], last_indices[has_terminal_eos]] = True
    restored_weights = torch.where(
        terminal_eos_mask,
        torch.ones_like(sft_token_weights),
        sft_token_weights,
    )
    return restored_weights, terminal_eos_mask


class RaySortTrainer(RayPPOTrainer):
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        super().__init__(
            config,
            tokenizer,
            role_worker_mapping,
            resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            processor=processor,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
            device_name=device_name,
        )

        self.reward_tracker = RewardTracker()

        self.max_skeleton_length = self.config.trainer.get("max_skeleton_length", 512)

        self.skeleton_temperature = self.config.trainer.get("skeleton_temperature", 0.6)
        self.skeleton_top_p = self.config.trainer.get("skeleton_top_p", 0.9)
        self.sft_buffer = []
        self.sft_batch_size = self.config.trainer.get("sft_batch_size", 16)

    def _build_skeleton_messages(self, solution: str) -> list[dict[str, str]]:
        return [
            {"role": "user", "content": SKELETON_USER_PROMPT_TEMPLATE.format(solution=solution)},
        ]

    def _encode_prompt_fit(self, build_messages, field: str, max_len: int, apply_kwargs) -> list[int]:
        """Trim the reference to fit the prompt budget."""
        def encode(text: str) -> list[int]:
            prompt_text = self.tokenizer.apply_chat_template(
                build_messages(text), add_generation_prompt=True, tokenize=False, **apply_kwargs
            )
            return self.tokenizer.encode(prompt_text, add_special_tokens=False)

        ids = encode(field)
        if len(ids) > max_len:
            field_ids = self.tokenizer.encode(field, add_special_tokens=False)
            keep = max(0, len(field_ids) - (len(ids) - max_len))
            ids = encode(self.tokenizer.decode(field_ids[:keep], skip_special_tokens=True))
            ids = ids[-max_len:]
        return ids

    def _generate_skeletons_batch(
        self, requests: list[tuple[Any, str]], max_retries: int = 3
    ) -> tuple[dict[Any, str], int, int]:
        max_length = self.config.trainer.get("max_skeleton_prompt_length", self.config.data.max_prompt_length)
        apply_kwargs = self.config.data.get("apply_chat_template_kwargs", {})
        greedy = self.skeleton_temperature == 0
        max_attempts = 1 if greedy else max_retries
        rollout_worker = self.async_rollout_manager if self.async_rollout_mode else self.actor_rollout_wg
        size_divisor = (
            self.config.actor_rollout_ref.rollout.agent.num_workers
            if self.async_rollout_mode
            else self.actor_rollout_wg.world_size
        )

        prepared_list: list[tuple[Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]]] = []
        for uid, solution in requests:
            prompt_ids = self._encode_prompt_fit(
                self._build_skeleton_messages, solution, max_length, apply_kwargs
            )

            pad_len = max_length - len(prompt_ids)
            padded_ids = [self.tokenizer.pad_token_id] * pad_len + prompt_ids
            attn_mask = [0] * pad_len + [1] * len(prompt_ids)

            input_ids = torch.tensor([padded_ids], dtype=torch.long)
            attention_mask = torch.tensor([attn_mask], dtype=torch.long)
            position_ids = compute_position_id_with_mask(attention_mask)

            prepared_list.append((uid, (input_ids, attention_mask, position_ids, prompt_ids)))

        skeletons: dict[Any, str] = {}
        remaining_indices = list(range(len(prepared_list)))
        attempt = 0

        while remaining_indices and attempt < max_attempts:

            tensors = [prepared_list[i][1] for i in remaining_indices]

            input_ids = torch.cat([item[0] for item in tensors], dim=0)
            attention_mask = torch.cat([item[1] for item in tensors], dim=0)
            position_ids = torch.cat([item[2] for item in tensors], dim=0)
            raw_prompt_ids = np.array([item[3] for item in tensors], dtype=object)

            gen_batch = DataProto.from_dict(
                tensors={
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "position_ids": position_ids,
                },
                non_tensors={"raw_prompt_ids": raw_prompt_ids},
                meta_info={"global_steps": self.global_steps, "recompute_log_prob": False},
            )

            gen_batch.meta_info["do_sample"] = not greedy
            gen_batch.meta_info["sampling_params_override"] = {
                "temperature": self.skeleton_temperature,
                "top_p": 1.0 if greedy else self.skeleton_top_p,
                "top_k": -1,
                "n": 1,
                "max_tokens": self.max_skeleton_length,
            }
            gen_batch_padded, pad_size = pad_dataproto_to_divisor(gen_batch, size_divisor)
            gen_output_padded = rollout_worker.generate_sequences(gen_batch_padded)
            gen_output = unpad_dataproto(gen_output_padded, pad_size=pad_size)
            responses = gen_output.batch["responses"]

            next_remaining_indices = []
            for i, original_batch_idx in enumerate(remaining_indices):
                uid = prepared_list[original_batch_idx][0]
                response = responses[i]
                text = self.tokenizer.decode(response, skip_special_tokens=True).strip()
                if text:

                    skeleton_ids = self.tokenizer.encode(text, add_special_tokens=False)
                    if len(skeleton_ids) > self.max_skeleton_length:
                        skeleton_ids = skeleton_ids[:self.max_skeleton_length]
                        text = self.tokenizer.decode(skeleton_ids, skip_special_tokens=True).strip()
                    skeletons[uid] = text
                else:
                    next_remaining_indices.append(original_batch_idx)

            remaining_indices = next_remaining_indices
            attempt += 1

        return skeletons, len(remaining_indices), attempt

    def _extract_question_and_solution(
        self, base_batch: DataProto, idx: int
    ) -> tuple[Optional[str], Optional[str]]:
        non_tensor_batch = base_batch.non_tensor_batch

        question = None

        for key in ("raw_prompt", "prompt"):
            if key in non_tensor_batch:
                prompt_val = non_tensor_batch[key][idx]
                if isinstance(prompt_val, list):
                    for msg in prompt_val:
                        if isinstance(msg, dict) and msg.get("role") == "user":
                            content = msg.get("content", "")
                            if isinstance(content, str) and content.strip():
                                question = content.strip()
                                break
                if question:
                    break
        solution = None

        if "target" in non_tensor_batch:
            target_val = non_tensor_batch["target"][idx]
            if isinstance(target_val, list):
                for msg in target_val:
                    if isinstance(msg, dict) and msg.get("role") == "assistant":
                        content = msg.get("content", "")
                        if isinstance(content, str) and content.strip():
                            solution = content.strip()
                            break
        if solution is None:
            for key in ("solution", "answer"):
                if key in non_tensor_batch:
                    value = non_tensor_batch[key][idx]
                    if isinstance(value, str) and value.strip():
                        solution = value.strip()
                        break
        if solution is None and "reward_model" in non_tensor_batch:
            reward_info = non_tensor_batch["reward_model"][idx]
            if isinstance(reward_info, dict):
                for key in ("solution", "ground_truth", "answer"):
                    value = reward_info.get(key)
                    if isinstance(value, str) and value.strip():
                        solution = value.strip()
                        break

        if question is None:
            print(f"[WARNING] Could not extract question for idx={idx}, available keys: {list(non_tensor_batch.keys())}")

        return question, solution

    def _build_teacher_messages(
        self, prompt_messages: list[dict[str, str]], skeleton: str,
    ) -> list[dict[str, str]]:
        if not prompt_messages or prompt_messages[-1]["role"] != "user":
            raise ValueError("Plan-conditioned scoring requires a dataset prompt ending in a user message.")
        messages = deepcopy(prompt_messages)
        question = messages[-1]["content"]
        if not isinstance(question, str):
            raise ValueError("Plan-conditioned scoring requires a text user message.")
        messages[-1]["content"] = TEACHER_USER_PROMPT_TEMPLATE.format(problem=question, skeleton=skeleton)
        return messages

    def _encode_teacher_prompt(
        self, prompt_messages: list[dict[str, str]], skeleton: str, max_len: int, apply_kwargs: dict,
    ) -> list[int]:
        """Trim the plan while preserving the original chat."""
        def encode(plan: str) -> list[int]:
            text = self.tokenizer.apply_chat_template(
                self._build_teacher_messages(prompt_messages, plan),
                add_generation_prompt=True, tokenize=False, **apply_kwargs,
            )
            return self.tokenizer.encode(text, add_special_tokens=False)

        ids = encode(skeleton)
        if len(ids) <= max_len:
            return ids
        if len(encode("")) > max_len:
            raise ValueError(
                "max_skeleton_prompt_length is too small for the original dataset chat and plan instruction; "
                "increase it to preserve the system prompt and question."
            )
        plan_ids = self.tokenizer.encode(skeleton, add_special_tokens=False)
        while len(ids) > max_len:
            keep = max(0, len(plan_ids) - (len(ids) - max_len))
            plan_ids = plan_ids[:keep]
            ids = encode(self.tokenizer.decode(plan_ids, skip_special_tokens=True))
        return ids

    def _compute_token_weights(self, student_log_probs, teacher_log_probs, response_mask):
        pi_t = torch.exp(teacher_log_probs).detach()
        pi_s = torch.exp(student_log_probs).detach()
        omega = torch.sqrt(pi_t * pi_s)
        omega = torch.where(response_mask.bool(), omega, torch.zeros_like(omega))
        return omega

    def _clone_dataproto(self, data: DataProto) -> DataProto:
        tensors = data.batch.clone() if data.batch is not None else None
        non_tensors = {k: deepcopy(v) for k, v in data.non_tensor_batch.items()}
        meta_info = deepcopy(data.meta_info)
        if tensors is not None:
            return DataProto(batch=tensors, non_tensor_batch=non_tensors, meta_info=meta_info)
        return DataProto.from_dict(tensors={}, non_tensors=non_tensors, meta_info=meta_info)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_model_keys = {"data_source", "reward_model", "extra_info", "uid"}
        sort_context_keys = {"raw_prompt", "solution", "answer", "index", "target"}

        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_model_keys - sort_context_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        if self.async_rollout_mode:
            gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        self.reward_tracker.save_checkpoint(local_global_step_folder)

        sft_buffer_path = os.path.join(local_global_step_folder, "sft_buffer.pt")
        torch.save(self.sft_buffer, sft_buffer_path)

        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            self.actor_rollout_wg.load_checkpoint(None)
            return 0

        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")

        checkpoint_folder = self.config.trainer.default_local_dir
        if not os.path.isabs(checkpoint_folder):
            checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
        global_step_folder = find_latest_ckpt_path(checkpoint_folder)

        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                self.actor_rollout_wg.load_checkpoint(None)
                return 0
        elif self.config.trainer.resume_mode == "resume_path":
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                global_step_folder = os.path.join(os.getcwd(), global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

        self.reward_tracker.load_checkpoint(global_step_folder)

        sft_buffer_path = os.path.join(global_step_folder, "sft_buffer.pt")
        if os.path.exists(sft_buffer_path):
            self.sft_buffer = torch.load(sft_buffer_path, weights_only=False)
            if any("prompt_messages" not in item for item in self.sft_buffer):
                raise ValueError(
                    "Checkpoint SFT buffer lacks prompt_messages; migrate it or start a new run."
                )
            print(f"Loaded sft_buffer with {len(self.sft_buffer)} items from {sft_buffer_path}")
        else:
            print(f"No sft_buffer found at {sft_buffer_path}, starting with empty buffer")

    def _enqueue_sft_references(
        self, base_batch: DataProto, rollout_batch: DataProto, reward_tensor: torch.Tensor, metrics: dict,
    ) -> None:
        """Buffer eligible references in dataset order."""
        uid_to_indices = {}
        for index, uid in enumerate(rollout_batch.non_tensor_batch["uid"]):
            uid_to_indices.setdefault(uid, []).append(index)

        sequence_rewards = reward_tensor.sum(dim=-1)
        all_wrong_uids = {
            uid for uid, indices in uid_to_indices.items() if not torch.any(sequence_rewards[indices] > 0)
        }
        metrics["sort/num_all_wrong_questions"] = len(all_wrong_uids)
        metrics["sort/num_has_correct_questions"] = len(uid_to_indices) - len(all_wrong_uids)

        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is None:
            raise ValueError("SFT buffer filtering requires a tokenizer with an eos_token_id.")
        responses = rollout_batch.batch["responses"]
        lengths = rollout_batch.batch["response_mask"].sum(dim=-1, dtype=torch.long)
        last_indices = (lengths - 1).clamp(min=0).unsqueeze(-1)
        last_tokens = responses.gather(dim=1, index=last_indices).squeeze(-1)
        truncated = (lengths >= self.config.data.max_response_length) & last_tokens.ne(eos_token_id)
        all_truncated_uids = {
            uid for uid in all_wrong_uids if torch.all(truncated[uid_to_indices[uid]])
        }
        eligible_uids = set()
        for uid in all_wrong_uids - all_truncated_uids:
            for index in uid_to_indices[uid]:
                if truncated[index]:
                    continue
                response_text = self.tokenizer.decode(
                    responses[index, :lengths[index]], skip_special_tokens=True
                )
                if extract_boxed_answer(response_text):
                    eligible_uids.add(uid)
                    break
        metrics["sft_distill/skipped_all_truncated_or_no_box"] = len(all_wrong_uids) - len(eligible_uids)

        for base_idx, uid in enumerate(base_batch.non_tensor_batch["uid"]):
            if uid not in eligible_uids:
                continue
            question, solution = self._extract_question_and_solution(base_batch, base_idx)
            if not question or not solution:
                continue
            input_ids = base_batch.batch["input_ids"][base_idx]
            attention_mask = base_batch.batch["attention_mask"][base_idx]
            self.sft_buffer.append({
                "uid": uid,
                "question": question,
                "solution": solution,
                "prompt_input_ids": input_ids[attention_mask.bool()].cpu(),
                "prompt_messages": deepcopy(base_batch.non_tensor_batch["raw_prompt"][base_idx]),
            })

    def _build_sft_batch(self, buffer_items: list) -> "DataProto":
        max_prompt_len = self.config.data.max_prompt_length
        max_response_len = self.config.data.max_response_length
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is None:
            raise ValueError("SORT reference targets require a tokenizer with an eos_token_id.")

        input_ids_list, attn_list, responses_list, resp_mask_list = [], [], [], []

        for item in buffer_items:
            prompt_ids = item["prompt_input_ids"]

            if len(prompt_ids) > max_prompt_len:
                prompt_ids = prompt_ids[-max_prompt_len:]
            prompt_len = len(prompt_ids)
            prompt_pad = max_prompt_len - prompt_len
            padded_prompt = torch.cat([
                torch.full((prompt_pad,), self.tokenizer.pad_token_id, dtype=torch.long),
                prompt_ids.long(),
            ])
            prompt_attn = torch.cat([torch.zeros(prompt_pad, dtype=torch.long),
                                     torch.ones(prompt_len, dtype=torch.long)])

            gt_ids = self.tokenizer.encode(item["solution"], add_special_tokens=False)

            # Append EOS before truncation.
            if not gt_ids or gt_ids[-1] != eos_token_id:
                gt_ids.append(eos_token_id)
            if len(gt_ids) > max_response_len:
                gt_ids = gt_ids[:max_response_len]
            resp_len = len(gt_ids)
            resp_pad = max_response_len - resp_len
            resp_tensor = torch.tensor(
                gt_ids + [self.tokenizer.pad_token_id] * resp_pad, dtype=torch.long
            )
            resp_mask = torch.tensor([1] * resp_len + [0] * resp_pad, dtype=torch.float)

            input_ids_list.append(torch.cat([padded_prompt, resp_tensor]))
            attn_list.append(torch.cat([prompt_attn, resp_mask.long()]))
            responses_list.append(resp_tensor)
            resp_mask_list.append(resp_mask)

        input_ids = torch.stack(input_ids_list)
        attention_mask = torch.stack(attn_list)
        position_ids = compute_position_id_with_mask(attention_mask)

        return DataProto.from_dict(tensors={
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": torch.stack(responses_list),
            "response_mask": torch.stack(resp_mask_list),
        })

    def _run_sft_distill_update(self, buffer_items: list, metrics: dict) -> None:
        size_divisor = self.actor_rollout_wg.world_size

        student_batch = self._build_sft_batch(buffer_items)
        student_batch.meta_info = {
            "global_steps": self.global_steps,
            "recompute_log_prob": False,
            "multi_turn": self.config.actor_rollout_ref.rollout.multi_turn.enable,
            "temperature": 1.0,
            "global_token_num": torch.sum(student_batch.batch["attention_mask"], dim=-1).tolist(),

            "sft_batch_size": len(buffer_items),
            "sft_reference_batch_size": self.config.data.train_batch_size * self.config.actor_rollout_ref.rollout.n,
        }
        s_pad, s_pad_size = pad_dataproto_to_divisor(student_batch, size_divisor)
        s_lp = unpad_dataproto(self.actor_rollout_wg.compute_log_prob(s_pad), pad_size=s_pad_size)
        student_log_probs = s_lp.batch["old_log_probs"]
        student_batch.batch["old_log_probs"] = student_log_probs

        requests = [(item["uid"], item["solution"]) for item in buffer_items]
        skeletons, _, _ = self._generate_skeletons_batch(requests)

        max_teacher_prompt_len = self.config.trainer.get(
            "max_skeleton_prompt_length", self.config.data.max_prompt_length
        )
        apply_kwargs = self.config.data.get("apply_chat_template_kwargs", {})

        teacher_ids_list, teacher_attn_list = [], []
        teacher_resp_list, teacher_rmask_list = [], []
        teacher_item_indices = []

        for i, item in enumerate(buffer_items):
            skeleton = skeletons.get(item["uid"])
            if not skeleton:
                continue
            t_ids = self._encode_teacher_prompt(
                item["prompt_messages"], skeleton, max_teacher_prompt_len, apply_kwargs,
            )
            t_len = len(t_ids)
            t_pad = max_teacher_prompt_len - t_len
            padded_t = torch.tensor(
                [self.tokenizer.pad_token_id] * t_pad + t_ids, dtype=torch.long
            )
            t_attn = torch.tensor([0] * t_pad + [1] * t_len, dtype=torch.long)

            resp = student_batch.batch["responses"][i]
            rmask = student_batch.batch["response_mask"][i]
            teacher_ids_list.append(torch.cat([padded_t, resp]))
            teacher_attn_list.append(torch.cat([t_attn, rmask.long()]))
            teacher_resp_list.append(resp)
            teacher_rmask_list.append(rmask)
            teacher_item_indices.append(i)

        sft_token_weights = torch.exp(student_log_probs).detach().clamp(0.0, 1.0)
        sft_token_weights = torch.where(
            student_batch.batch["response_mask"].bool().to(sft_token_weights.device),
            sft_token_weights,
            torch.zeros_like(sft_token_weights),
        ).to(student_batch.batch["response_mask"].device)

        if teacher_item_indices:
            t_input_ids = torch.stack(teacher_ids_list)
            t_attn = torch.stack(teacher_attn_list)
            t_pos = compute_position_id_with_mask(t_attn)
            teacher_batch = DataProto.from_dict(tensors={
                "input_ids": t_input_ids,
                "attention_mask": t_attn,
                "position_ids": t_pos,
                "responses": torch.stack(teacher_resp_list),
            })
            teacher_batch.meta_info = {"global_steps": self.global_steps, "recompute_log_prob": False}
            t_pad, t_pad_size = pad_dataproto_to_divisor(teacher_batch, size_divisor)
            t_lp = unpad_dataproto(self.actor_rollout_wg.compute_log_prob(t_pad), pad_size=t_pad_size)
            teacher_log_probs = t_lp.batch["old_log_probs"]

            resp_mask_t = torch.stack(teacher_rmask_list).to(teacher_log_probs.device)
            student_lp_t = student_log_probs[teacher_item_indices].to(teacher_log_probs.device)
            omega = self._compute_token_weights(
                student_log_probs=student_lp_t,
                teacher_log_probs=teacher_log_probs,
                response_mask=resp_mask_t,
            )
            sft_token_weights[teacher_item_indices] = omega.to(sft_token_weights.device)

        sft_token_weights, _ = _restore_terminal_eos_weight(
            sft_token_weights=sft_token_weights,
            responses=student_batch.batch["responses"],
            response_mask=student_batch.batch["response_mask"],
            eos_token_id=self.tokenizer.eos_token_id,
        )

        num_fallback = len(buffer_items) - len(teacher_item_indices)
        metrics["sft_distill/items_dft_fallback"] = num_fallback
        if num_fallback > 0:
            teacher_indices = set(teacher_item_indices)
            fallback_uids = [
                item["uid"] for i, item in enumerate(buffer_items) if i not in teacher_indices
            ]
            print(
                f"[SORT][step {self.global_steps}] WARNING: plan extraction unavailable for "
                f"{num_fallback}/{len(buffer_items)} buffered items; these fall back to "
                f"omega = p_base (beta=0, DFT) instead of the geometric weight "
                f"sqrt(p_base * p_plan). uids={fallback_uids}"
            )

        B, T = student_batch.batch["response_mask"].shape
        student_batch.batch["advantages"] = torch.zeros(B, T)
        student_batch.batch["token_level_rewards"] = torch.zeros(B, T)
        student_batch.batch["sft_loss_mask"] = student_batch.batch["response_mask"].clone()
        student_batch.batch["sft_token_weights"] = sft_token_weights

        sft_pad, sft_pad_size = pad_dataproto_to_divisor(student_batch, size_divisor)
        # Exclude DP padding from the loss.
        if sft_pad_size:

            sft_pad.batch["sft_loss_mask"][-sft_pad_size:] = 0
        sft_out = unpad_dataproto(
            self.actor_rollout_wg.update_actor(sft_pad), pad_size=sft_pad_size
        )
        sft_metrics = reduce_metrics(sft_out.meta_info["metrics"])
        metrics.update({
            f"sft_distill/{key}": value for key, value in sft_metrics.items()
            if key in (
                "actor/sft_loss", "actor/sft_scaled_loss", "actor/grad_norm",
                "actor/sft_grad_norm_unscaled", "actor/sft_loss_scale", "actor/lr",
            )
        })
        metrics["sft_distill/batch_size"] = len(buffer_items)

    def _flush_sft_buffer(self, metrics: dict, timing_raw: dict) -> None:
        """Update full FIFO batches and keep the remainder."""
        metric_values = {}
        updates = 0
        while len(self.sft_buffer) >= self.sft_batch_size:
            distill_items = self.sft_buffer[:self.sft_batch_size]
            self.sft_buffer = self.sft_buffer[self.sft_batch_size:]
            update_metrics = {}
            with marked_timer("sft_distill", timing_raw, color="magenta"):
                self._run_sft_distill_update(distill_items, update_metrics)
            updates += 1
            for key, value in update_metrics.items():
                metric_values.setdefault(key, []).append(value)

        for key, values in metric_values.items():
            total = sum(values)
            metrics[key] = (
                total if key == "sft_distill/items_dft_fallback" else total / len(values)
            )
        metrics["sft_distill/updates"] = updates
        metrics["sft_distill/buffer_size"] = len(self.sft_buffer)

    def fit(self):
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        self._load_checkpoint()

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                base_batch = self._clone_dataproto(batch)
                gen_batch = self._get_gen_batch(batch)

                gen_batch.meta_info["global_steps"] = self.global_steps
                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    rollout_repeat = self.config.actor_rollout_ref.rollout.n

                    with marked_timer("gen", timing_raw, color="red"):
                        gen_batch_output = gen_batch.repeat(repeat_times=rollout_repeat, interleave=True)
                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch_output)
                        else:
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                        timing_raw.update(gen_batch_output.meta_info.get("timing", {}))
                        gen_batch_output.meta_info.pop("timing", None)

                    batch = batch.repeat(repeat_times=rollout_repeat, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(
                        batch.batch["attention_mask"], dim=-1
                    ).tolist()

                    with marked_timer("reward", timing_raw, color="yellow"):
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            reward_tensor_out = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor_out)
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(
                                compute_reward_async.remote(
                                    data=batch, config=self.config, tokenizer=self.tokenizer
                                )
                            )
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(
                                batch, self.reward_fn
                            )

                    self._enqueue_sft_references(
                        base_batch, batch, reward_tensor, metrics,
                    )

                    with marked_timer("old_log_prob", timing_raw, color="blue"):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_agg = agg_loss(loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode)
                        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            from verl.utils.debug.metrics import calculate_debug_metrics
                            metrics.update(calculate_debug_metrics(batch))

                    if self.use_reference_policy:
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        batch, is_metrics = self.compute_rollout_importance_weights_and_add_to_batch(batch)
                        metrics.update(is_metrics)

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                        self.reward_tracker.update(batch, self.global_steps)
                        zero_reward_stats = self.reward_tracker.get_zero_reward_stats()
                        metrics.update(zero_reward_stats)

                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    if self.config.trainer.critic_warmup <= self.global_steps:

                        with marked_timer("update_actor", timing_raw, color="red"):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    self._flush_sft_buffer(metrics, timing_raw)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )

                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                if hasattr(self.train_dataset, "on_batch_end"):
                    self.train_dataset.on_batch_end(batch=batch)
