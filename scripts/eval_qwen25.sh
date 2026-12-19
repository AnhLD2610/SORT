#!/bin/bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-Qwen2.5-7B-Instruct}"
export FOR_LUFFY="${FOR_LUFFY:-True}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/eval.sh" "$@"
