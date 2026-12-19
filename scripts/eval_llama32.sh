#!/bin/bash

set -euo pipefail

export MODEL_NAME="${MODEL_NAME:-Llama-3.2-3B-Instruct}"
export FOR_LUFFY="${FOR_LUFFY:-False}"

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/eval.sh" "$@"
