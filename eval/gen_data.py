import os
import json
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

import torch
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer, HfArgumentParser
from vllm import LLM, SamplingParams


@dataclass
class ScriptArguments:
    """
    The arguments for sampling.
    """

    model_name_or_path: Optional[str] = field(
        default="your model",
        metadata={"help": "the location of the SFT model name or path"},
    )
    dataset_name_or_path: Optional[str] = field(
        default="RLHFlow/test_generation_2k",
        metadata={"help": "the location of the dataset name or path"},
    )
    local_index: Optional[int] = field(
        default=999,
        metadata={"help": "the local index of the agent"},
    )
    output_dir: Optional[str] = field(
        default="",
        metadata={"help": "the location of the output file"},
    )
    my_world_size: Optional[int] = field(
        default=4,
        metadata={"help": "the total number of the agents"},
    )
    K: Optional[int] = field(
        default=8,
        metadata={"help": "the number of generations per prompt"},
    )
    max_input_length: Optional[int] = field(
        default=8192,
        metadata={"help": "the maximum length of the input tokens"},
    )
    max_new_tokens: Optional[int] = field(
        default=4096,
        metadata={"help": "the maximum length of the new tokens"},
    )
    seed: Optional[int] = field(
        default=42,
        metadata={"help": "the random seed (used if seeds is not set)"},
    )
    seeds: List[int] = field(
        default_factory=lambda: [],
        metadata={"help": "list of random seeds; runs K samples per seed and concatenates responses"},
    )
    temperature: Optional[float] = field(
        default=1.0,
        metadata={"help": "the temperature"},
    )
    top_p: Optional[float] = field(
        default=1.0,
        metadata={"help": "the top_p"},
    )
    use_beam_search: Optional[bool] = field(
        default=False,
        metadata={"help": "the beam search"},
    )
    dataset_key: Optional[str] = field(
        default="context_messages",
        metadata={"help": "the key of the dataset"},
    )
    eos_ids: List[int] = field(
        default_factory=lambda: [],
        metadata={"help": "the ids of the end of sentence tokens"},
    )
    for_luffy: Optional[bool] = field(
        default=False,
        metadata={"help": "Use specifi system prompt for LUFFY model"},
    )


def main():
    # Arguments
    parser = HfArgumentParser(ScriptArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    seeds = script_args.seeds if script_args.seeds else [script_args.seed]
    print("model_path", script_args.model_name_or_path)
    print("seeds", seeds)

    # set seed
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    # Load model and tokenizer
    llm = LLM(
        model=script_args.model_name_or_path,
        tokenizer=script_args.model_name_or_path,
        dtype="bfloat16",
        max_model_len=script_args.max_input_length,
        load_format="auto",
        seed=seeds[0],
    )
    tokenizer = AutoTokenizer.from_pretrained(script_args.model_name_or_path)

    # Load dataset and define prompt
    if os.path.isdir(script_args.dataset_name_or_path):
        ds = load_from_disk(script_args.dataset_name_or_path)["train"]
    else:
        ds = load_dataset(script_args.dataset_name_or_path, split="train")

    # Process dataset to make prompts
    if script_args.for_luffy:
        system_prompt = "Your task is to follow a systematic, thorough reasoning process before providing the final solution. This involves analyzing, summarizing, exploring, reassessing, and refining your thought process through multiple iterations. Structure your response into two sections: Thought and Solution. In the Thought section, present your reasoning using the format: \"<think>\n {thoughts} </think>\n\". Each thought should include detailed analysis, brainstorming, verification, and refinement of ideas. After \"</think>\n,\" in the Solution section, provide the final, logical, and accurate answer, clearly derived from the exploration in the Thought section. If applicable, include the answer in \\boxed{} for closed-form results like multiple choices or mathematical solutions."
    else:
        system_prompt = "Please reason step by step, and put your final answer within \\boxed{}."
    def make_prompt(example):
        question = example["problem"]
        prompt_messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": question}]
        return {"prompt": tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)}

    ds = ds.map(make_prompt)
    data_size = len(ds["prompt"])

    ## Split the dataset equally among GPUs
    k, m = divmod(data_size, script_args.my_world_size)
    start = script_args.local_index * k + min(script_args.local_index, m)
    end = (script_args.local_index + 1) * k + min(script_args.local_index + 1, m)
    ds = ds.select(np.arange(start, end))

    print([start, end])
    print(ds, script_args.dataset_name_or_path)
    print(ds[0])

    # Generate samples across seeds
    prompts = ds["prompt"]
    all_responses = [[] for _ in range(len(prompts))]
    for seed in seeds:
        sampling_params = SamplingParams(
            temperature=script_args.temperature,
            top_p=script_args.top_p,
            max_tokens=script_args.max_new_tokens,
            n=script_args.K,
            stop_token_ids=[tokenizer.eos_token_id] + script_args.eos_ids,
            seed=seed,
        )
        outputs = llm.generate(prompts, sampling_params=sampling_params, use_tqdm=True)
        for i, output in enumerate(outputs):
            all_responses[i].extend([out.text for out in output.outputs])

    # Save generations
    expected_num_responses = script_args.K * len(seeds)
    gathered_data = []
    for i, responses in enumerate(all_responses):
        assert len(responses) == expected_num_responses, (
            f"Expected {expected_num_responses} responses, got {len(responses)}"
        )
        gathered_data.append(
            {
                "problem": ds[i]["problem"],
                "prompt": ds[i]["prompt"],
                "gt": ds[i].get("gt", ds[i].get("answer")),
                "responses": responses,
            }
        )

    print("I collect ", len(gathered_data), "samples")

    # Save to file
    output_path = os.path.join(script_args.output_dir, f"{script_args.local_index}.json")
    with open(output_path, "w", encoding="utf8") as f:
        for i in range(len(gathered_data)):
            json.dump(gathered_data[i], f, ensure_ascii=False)
            f.write("\n")


if __name__ == "__main__":
    main()
