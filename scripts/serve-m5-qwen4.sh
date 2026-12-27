#!/bin/bash
# One local server at a time. Never stop the oMLX service from here.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-mtp}
if (( $# > 0 )); then shift; fi
args=(--no-drafter-q4)
case "$mode" in
    none) args+=(--no-sam-copy) ;;
    mtp) ;;
    dflash2-tree) args+=(--draft-model models/qwen4-dflash2-bf16.sfpack) ;;
    *) echo "Usage: $0 [none|mtp|dflash2-tree] [server options...]" >&2; exit 2 ;;
esac
source_dir=${SF_PLE_ROOT:-/Users/ben/llm/models/Qwen4-35B-A3B-Uncensored}
exec bin/superfast-serve --model models/qwen4-bf16-ll12.sfpack \
    --tokenizer "$source_dir/tiktoken.model" --binary-archive build/m5-kernels.binarch \
    --model-name qwen4-35b-local --host 127.0.0.1 --port "${PORT:-18080}" \
    --max-slots 8 --max-model-len 1048576 --kv-pool-tokens "${KV_POOL_TOKENS:-524288}" \
    --max-radix-checkpoints 16 --prefill-chunk-size 4096 --max-verify-rows 32 \
    --spec-mode "$mode" --no-bf16-ckpt "${args[@]}" "$@"
