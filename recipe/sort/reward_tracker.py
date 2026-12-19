import json
import os
from collections import defaultdict
from typing import Dict


class RewardTracker:
    """Track reward history by dataset index."""

    def __init__(self):

        self.index_to_reward_history: Dict[str, list] = defaultdict(list)

    def update(self, batch, global_step: int):
        if "index" not in batch.non_tensor_batch:
            return

        indexes = batch.non_tensor_batch["index"]

        if "token_level_rewards" in batch.batch:
            rewards = batch.batch["token_level_rewards"].sum(dim=-1)
        elif "token_level_scores" in batch.batch:
            rewards = batch.batch["token_level_scores"].sum(dim=-1)
        else:

            return

        for index, reward in zip(indexes, rewards.detach().cpu().tolist()):
            self.index_to_reward_history[str(index)].append((global_step, float(reward)))

    def get_zero_reward_stats(self) -> Dict[str, float]:
        total_indexes = len(self.index_to_reward_history)

        if total_indexes == 0:
            return {
                "reward_tracking/num_total_indexes": 0,
            }

        reward_chunks = [[] for _ in range(7)]
        intervals = [0, 0.2, 0.4, 0.6, 0.8, 1.0]

        for index, rewards in self.index_to_reward_history.items():

            avg_reward = sum(r for _, r in rewards) / len(rewards) if rewards else 0.0

            if avg_reward == 0.0:
                reward_chunks[0].append(index)
            elif avg_reward == 1.0:
                reward_chunks[-1].append(index)
            else:
                for i in range(1, len(intervals)):
                    if intervals[i - 1] < avg_reward <= intervals[i]:
                        reward_chunks[i].append(index)
                        break

        interval_labels = [
            "0",
            "(0.0,0.2]",
            "(0.2,0.4]",
            "(0.4,0.6]",
            "(0.6,0.8]",
            "(0.8,1.0)",
            "1",
        ]
        results = {
            "reward_tracking/num_total_indexes": total_indexes,
        }
        for label, chunk in zip(interval_labels, reward_chunks):
            results[f"reward_tracking/pct_indexes_in_{label}"] = len(chunk) / total_indexes

        return results

    def save_checkpoint(self, checkpoint_dir: str):
        os.makedirs(checkpoint_dir, exist_ok=True)

        checkpoint_path = os.path.join(checkpoint_dir, "reward_tracker.json")

        data = {
            "index_to_reward_history": {
                index: history for index, history in self.index_to_reward_history.items()
            },
        }

        with open(checkpoint_path, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Saved reward tracker to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_dir: str) -> bool:
        checkpoint_path = os.path.join(checkpoint_dir, "reward_tracker.json")

        if not os.path.exists(checkpoint_path):
            print(f"No reward tracker checkpoint found at {checkpoint_path}")
            return False

        with open(checkpoint_path, "r") as f:
            data = json.load(f)

        self.index_to_reward_history = defaultdict(list, data["index_to_reward_history"])

        num_zero_reward = 0
        for k, v in self.index_to_reward_history.items():
            if all(reward == 0.0 for step, reward in v):
                num_zero_reward += 1

        print(f"Loaded reward tracker from {checkpoint_path}")
        print(f"  Total indexes tracked: {len(self.index_to_reward_history)}")
        print(f"  Indexes with zero reward history: {num_zero_reward}")

        return True
