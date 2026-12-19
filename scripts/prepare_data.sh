#!/bin/bash

set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python3 - <<'EOF'
import os
import shutil
from huggingface_hub import hf_hub_download

datasets = [
    ("AnhLD2610/SORT-luffy-prompt", "train.parquet", "./data/luffy/train.parquet"),
    ("AnhLD2610/SORT-normal-prompt", "train.parquet", "./data/normal/train.parquet"),
]

for repo_id, filename, dst in datasets:
    src = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Saved {repo_id}/{filename} -> {dst}")
EOF
