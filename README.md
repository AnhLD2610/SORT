# SORT: Selective Off-Policy Reference Tuning with Plan Guidance

[![arXiv](https://img.shields.io/badge/arXiv-2605.11505-b31b1b.svg)](https://arxiv.org/abs/2605.11505)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip uv
python -m uv pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m uv pip install wheel packaging psutil
python -m uv pip install flash-attn==2.8.0.post2 --no-build-isolation
python -m uv pip install -r requirements.txt "vllm==0.10.2" "transformers==4.55.4"
python -m uv pip install -e .
```

## Prepare Data

```bash
# LUFFY prompt (Qwen2.5, Qwen3)
TRAIN_FILE=./data/luffy/train.parquet bash scripts/prepare_data.sh

# Normal prompt (Llama-3.2)
TRAIN_DATASET=AnhLD2610/SORT-normal-prompt TRAIN_FILE=./data/normal/train.parquet \
  bash scripts/prepare_data.sh
```

## Train

```bash
bash scripts/run_llama32.sh
bash scripts/run_qwen25.sh
bash scripts/run_qwen3.sh
```

## Evaluate

```bash
bash scripts/eval.sh llama32 qwen25 qwen3
```

## Citation

```bibtex
@misc{le2026sort,
  title         = {Selective Off-Policy Reference Tuning with Plan Guidance},
  author        = {Le, Duc Anh and Nguyen, Tien-Phat and Nguyen, Thien Huu and Van, Linh Ngo and Le, Trung},
  year          = {2026},
  eprint        = {2605.11505},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2605.11505}
}
```

## Acknowledgements

Built on [SAGE](https://github.com/BaohaoLiao/SAGE), [verl](https://github.com/verl-project/verl), [vLLM](https://github.com/vllm-project/vllm), and [oat](https://github.com/sail-sg/oat).
