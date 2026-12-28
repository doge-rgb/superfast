#!/bin/bash
# One local server at a time. Never stop the oMLX service from here.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=
pack=models/qwen4-bf16-ll12.sfpack
draft=
tokenizer=${SF_TOKENIZER_PATH:-}
backend=${SF_BACKEND:-}
verify_rows=${SF_MAX_VERIFY_ROWS:-0}
unset archive  # An explicit empty path requests the runtime default.
args=()
if [[ ${1:-} && $1 != -* ]]; then mode=$1; shift; fi
while (( $# )); do
    case "$1" in
        --model|--pack|-m) pack=${2:?missing pack path}; shift ;;
        --draft-model|--draft|--drafter) draft=${2:?missing draft path}; shift ;;
        --tokenizer) tokenizer=${2:?missing tokenizer path}; shift ;;
        --spec-mode) mode=${2:?missing spec mode}; shift ;;
        --backend) backend=${2:?missing backend}; shift ;;
        --binary-archive) archive=${2?missing archive path}; shift ;;
        --max-verify-rows) verify_rows=${2:?missing verify row count}; shift ;;
        *) args+=("$1") ;;
    esac
    shift
done
# Without an explicit mode the engine chooses the available heads. In
# particular a target without MTP can run alone or with a separate draft.
mode=${mode:-default}
case "$mode" in
    none|off) args+=(--no-sam-copy) ;;
    default|mtp) ;;
    dflash2-tree|dflash2_tree|tree|dflash2|dflash) draft=${draft:-models/qwen4-dflash2-bf16.sfpack} ;;
    *) echo "Usage: $0 [none|mtp|dflash2-tree] [--backend auto|direct|metal] [--pack PATH] [--draft PATH] [server options...]" >&2; exit 2 ;;
esac
if [[ $draft ]]; then args+=(--draft-model "$draft"); fi

# A tokenizer next to a custom pack takes priority over the local model
# defaults. Qwen4Tokenizer accepts either a file or a source directory.
if [[ ! $tokenizer ]]; then
    source_dir=/Users/ben/llm/models/Qwen4-35B-A3B-Uncensored
    if [[ ${pack##*/} == qwen4-atomicchat-8bit.sfpack ]]; then
        source_dir+=-MLX-AD-8bit
    else
        source_dir=${SF_PLE_ROOT:-$source_dir}
    fi
    pack_dir=$(dirname "$pack")
    if [[ -d $pack ]]; then pack_dir=$pack; fi
    for dir in "$pack_dir" "$source_dir"; do
        if [[ -f $dir/tokenizer.json ]]; then tokenizer=$dir/tokenizer.json; break; fi
        if [[ -f $dir/tiktoken.model ]]; then tokenizer=$dir/tiktoken.model; break; fi
    done
fi
if [[ $tokenizer ]]; then args+=(--tokenizer "$tokenizer"); fi
# Explicit backend selection wins over the legacy scalar-order switch.
if [[ ! $backend && ${SF_SCALAR_ORDER:-0} == 1 ]]; then backend=metal; fi
backend=$(printf '%s' "${backend:-direct}" | tr '[:upper:]' '[:lower:]')
server=bin/superfast-serve
case "$backend" in
    direct) archive=${archive-build/m5-kernels.binarch} ;;
    metal)
        if [[ -x bin/metal-ref/superfast-serve ]]; then server=bin/metal-ref/superfast-serve; fi
        archive=${archive-build/m5-kernels-metal.binarch}
        args+=(--no-drafter-q4)
        ;;
    auto) ;; # Let the runtime select its archive after hardware detection.
    *) echo "Invalid backend '$backend' (expected auto, direct or metal)" >&2; exit 2 ;;
esac
if [[ ${archive:-} ]]; then args+=(--binary-archive "$archive"); fi
args+=(--backend "$backend")
exec "${BIN:-$server}" --model "$pack" \
    --model-name qwen4-35b-local --host 127.0.0.1 --port "${PORT:-18080}" \
    --max-slots 8 --max-model-len 1048576 --kv-pool-tokens "${KV_POOL_TOKENS:-524288}" \
    --max-radix-checkpoints 16 --prefill-chunk-size 4096 --max-verify-rows "$verify_rows" \
    --spec-mode "$mode" --no-bf16-ckpt "${args[@]}"
