#!/bin/bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-Qwen3-4B-Instruct-2507}"
export FOR_LUFFY="${FOR_LUFFY:-True}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/eval.sh" "$@"
