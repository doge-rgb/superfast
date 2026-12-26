# superfast

A standalone Qwen4-35B-A3B GPU inference engine for Apple Silicon written directly on Metal 4.1 (`MTLLanguageVersion4_1`), C++20/Objective-C++, and a zero-crate Rust HTTP/SSE server — with no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp runtime dependencies.

Tuned and benchmarked on an Apple Mac Studio (**M3 Ultra**, 32 CPU cores, 80 GPU cores, 512 GiB unified memory, macOS 27.3.1). Supports both **Full BF16** (105.5 GiB `.sfpack`) and **4-bit affine** (46.6 GiB `.sfpack`) weights with embedded 5-layer **DFlash2** speculative decoding, **Copy / Skeleton-SAM** drafting, **Radix GDN+QSA prefix caching**, and up to **64 concurrent slots** over 128K context.

---

## Benchmarks vs oMLX 0.8.9

Streaming HTTP on the same M3 Ultra with one server at a time. The oMLX columns use recorded runs. Sum adds per-stream decode rates. Wall divides all completion tokens by the elapsed time including prompt processing. TTFT measures time to first token. A dash indicates no matching run.

### Full BF16 · Uncensored

[Paired results](bench/BENCHMARK_BF16_VS_OMLX.md) · [JSON](bench/results/bf16_vs_omlx.json). Both servers used the same target and draft checkpoints, temperature zero and 256 tokens per concurrent request. The 29 shared request hashes matched.

| Workload | superfast | oMLX DFlash2 |
| --- | ---: | ---: |
| Story, tok/s | 76.27 | 73.33 |
| Story TTFT, ms | 2.40 | 141.88 |
| Code rename, tok/s | 321.69 | 216.35 |
| Code rename TTFT, ms | 205.65 | 245.73 |
| C=1 sum / wall, tok/s | 100.18 / 96.85 | 86.76 / 83.09 |
| C=2 sum / wall, tok/s | 128.83 / 123.59 | 100.04 / 92.33 |
| C=4 sum / wall, tok/s | 168.23 / 166.11 | 149.24 / 130.41 |
| C=8 sum / wall, tok/s | 225.17 / 221.51 | 220.41 / 166.12 |
| C=16 sum / wall, tok/s | 401.50 / 397.34 | — |
| C=32 sum / wall, tok/s | 443.43 / 442.54 | — |
| C=64 sum / wall, tok/s | 677.55 / 674.79 | — |
| Cold 7.5k, tok/s | 2,942.71 | 2,823.31 |
| Cold 29.3k, tok/s | 2,949.01 | 2,765.18 |
| Cold TTFT at 29.3k, ms | 9,926.88 | 10,601.34 |
| Repeat TTFT at 29.3k, ms | 2.61 | 516.72 |
| Changed question 1 TTFT at 29.3k, ms | 151.12 | 682.14 |
| Changed question 2 TTFT at 29.3k, ms | 151.23 | 380.66 |
| Follow-up TTFT at 29.3k, ms | 89.70 | 447.58 |

### 4-bit · Unbound

[HTTP, direct and GPU results](bench/BENCHMARK_REPORT.md) · [JSON](bench/results/vs_omlx_superfast-4bit-dflash2-tree.json) · [Shared-prefix workload](bench/BENCHMARK_100X_REPORT.md). The original benchmark clients used 400 tokens per concurrent request unless indicated. Prompt templates and token counts differ slightly across engines.

| Workload | superfast | oMLX DFlash2 | oMLX NONE |
| --- | ---: | ---: | ---: |
| Story, tok/s | 127.30 | 143.50 | 153.00 |
| Story TTFT, ms | 1.32 | 108.00 | 113.00 |
| Code rename, tok/s | 580.40 | 394.00 | 150.60 |
| Code rename TTFT, ms | 156.64 | 219.00 | 231.00 |
| Long decode (2,000), tok/s | 130.55 | 168.94 | — |
| C=1 sum / wall, tok/s | 135.63 / 133.60 | 171.39 / 163.64 | 152.97 / 146.61 |
| C=2 sum / wall, tok/s | 198.57 / 195.82 | 180.66 / 167.29 | 222.12 / 196.60 |
| C=4 sum / wall, tok/s | 322.38 / 319.19 | 303.64 / 275.27 | 323.44 / 295.04 |
| C=8 sum / wall, tok/s | 460.03 / 442.44 | 412.28 / 382.41 | 391.32 / 348.48 |
| C=16 sum / wall, tok/s | 557.41 / 552.51 | — | — |
| C=32 sum / wall, tok/s | 632.37 / 621.88 | — | — |
| C=64 sum / wall, tok/s | 876.75 / 868.77 | — | — |
| C=64 at 256 tokens, sum / wall, tok/s | 860.77 / 796.19 | — | — |
| Cold 7.5k, tok/s | 3,004.12 | 2,869.00 | — |
| Cold 29.3k, tok/s | 2,925.97 | 2,834.10 | — |
| Cold 61.3k, tok/s | 2,766.84 | — | — |
| Changed question at 7.5k, ms | 89.74 | 1,463.00 | — |
| Changed question at 29.3k, ms | 85.53 | 820.00 | — |
| Changed question at 61.3k, ms | 90.20 | — | — |
| Cold TTFT at 29.3k, ms | 10,020.96 | 10,326.00 | — |
| Repeat TTFT at 29.3k, ms | 2.06 | 515.00 | — |
| Changed question 1 TTFT at 29.3k, ms | 89.42 | 633.00 | — |
| Changed question 2 TTFT at 29.3k, ms | 90.04 | 423.00 | — |
| Follow-up TTFT at 29.3k, ms | 86.59 | 405.00 | — |

---

## Build and verify

Run from the repository root on a Mac with Metal 4.1, Apple Clang with C++20 support, Cargo, and Python 3.10+. Weights, traces, and build outputs are excluded from Git. Place downloaded checkpoints under `models/`.

```sh
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Unbound-MLX-4bit \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-unbound-4bit-dflash2.sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-openuncensored-bf16-dflash2.sfpack
```

For GPU layer-trace tests, generate `tests/golden/layer_trace_4bit.bin` with `python3 tests/golden/dump_layer_trace.py` in an environment with oMLX 0.8.9, MLX, NumPy, and `tokenizers`. The Rust tests and mock server run without weights or traces.

```sh
make all cli
otool -L build/libsuperfast.dylib
cargo test --offline --manifest-path front/Cargo.toml
bin/superfast-serve --mock-test
make test
make test-kernels
```

`otool -L build/libsuperfast.dylib` links strictly against macOS system frameworks (`Metal`, `Foundation`, `Accelerate`, `CoreFoundation`, `libobjc`, `libc++`, `libSystem`).

---

## Run a local server

```sh
./bin/superfast-serve \
    --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-unbound-4bit-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 \
    --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 32
```

Automatic prefill uses up to 16,384 tokens per chunk at 512 GiB of physical memory or more and 4,096 on smaller systems. The larger setting uses more scratch memory. Use `--prefill-chunk-size 4096` to reduce memory use and allow more frequent scheduling between chunks.

For full BF16, pass `--model ./models/qwen4-openuncensored-bf16-dflash2.sfpack`. Supported `--spec-mode` values: `none`, `mtp`, `dflash2`, and `dflash2-tree`.

```sh
curl -N http://127.0.0.1:18080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":32,"stream":true,"stream_options":{"include_usage":true}}'
```

### Supported HTTP & SSE Endpoints

| Endpoint | Compatibility | Highlights |
| --- | --- | --- |
| `GET /health` | Health & Readiness | Active slots, engine capabilities, spec mode, max context |
| `GET /v1/models` | OpenAI / vLLM / Claude | Lists `--model-name` first, then Qwen and Claude Sonnet, Opus, and Haiku aliases |
| `GET /metrics` | Telemetry | Full `sf_metrics_t` + derived `tok/s`, `tokens/step`, DFlash2/SAM/Copy shares, Radix hit rate |
| `POST /v1/chat/completions` | OpenAI Chat Completions | Streaming SSE & JSON, `ignore_eos`, `enable_thinking` (default OFF=`0`), OpenAI `prediction` hints, `usage.prompt_tokens_details.cached_tokens` |
| `POST /v1/responses` | OpenAI Responses / Codex CLI | Streaming SSE (`response.output_text.delta` / `response.completed`), `previous_response_id` |
| `POST /v1/messages` | Anthropic / Claude Code | Streaming SSE (`message_start` / `content_block_delta` / `message_delta` / `message_stop`), `/v1/messages/count_tokens`, nested `web_search_*` |
| `POST /tokenize` & `/detokenize` | vLLM & llama.cpp | Exact Qwen4 BPE tokenization & byte-clean detokenization |
| `POST /cache/reset` | Benchmark Control | Flushes Radix GDN+QSA prefix cache for deterministic cold vs warm benchmarks |

### Coding agents, tool calling, and WebSearch

Point OpenAI-compatible clients at `http://127.0.0.1:18080/v1` and Anthropic clients at `http://127.0.0.1:18080`. All three generation endpoints support bidirectional Qwen4 `<tool_call>` parsing/formatting in JSON and SSE (`tool_use`/`tool_result` for Messages, `tool_calls`/`role: "tool"` for Chat Completions, `function_call`/`function_call_output` for Responses).

Claude Code's nested `WebSearch` request on `/v1/messages` (`web_search_20250305`) uses `ddgs`. Install `ddgs` in a Python environment and export `SF_WEBSEARCH_PYTHON` pointing to that interpreter before starting `superfast-serve` (falls back to `python3` on `PATH`). Set `OFFLINE=1` to disable outbound search.

```sh
python3 bench/tool_smoke.py --base-url http://127.0.0.1:18080 --model qwen4-35b-a3b-uncensored
python3 bench/web_search_smoke.py --base-url http://127.0.0.1:18080
```

---

## Architecture & Speculative Decoding

* **Zero-copy weights & Metal 4.1 runtime:** `.sfpack` bundles target weights, optional 5-layer DFlash2 drafter, and Qwen4 BPE tokenizer into a single `mmap`-backed `MTLBuffer`. Shaders compile at runtime via `MTLLanguageVersion4_1` and cache to an `MTLBinaryArchive`.
* **Projections and MoE** use vector GEMV for short inputs, split-K SIMD matrix tiles for verification and specialized 64×64 tiles for long prompts. The routed experts use GPU selection and grouped tiles. The shared expert can run alongside the eight routed experts.
* **DFlash2** captures the learned attention inputs at zero-based target layers 20, 24, 28, 32 and 36. The five-layer drafter uses an eight-position block. The scheduler chooses a prefix using estimated acceptance and measured verify cost. It backs off after unsuccessful probes. At two or three streams it drafts only when all can participate. Larger batches use target rows and CPU proposals.
* **Copy and Skeleton-SAM** propose repeated text and renamed identifiers first. The target always verifies proposals against its full vocabulary. Sampled requests can use coupled Philox Gumbel noise.
* **Radix GDN+QSA prefix cache:** Stores 64-token QSA pages, recurrent GDN/conv checkpoints, a pre-suffix checkpoint (`32–95` tokens before prompt end) for fast changed-question follow-ups, and a 4 KiB BF16 final mixer vector on full prompts for ~2–3 ms exact replay TTFT.

See [docs/qwen4_spec.md](docs/qwen4_spec.md), [src/sf_runtime.mm](src/sf_runtime.mm), [src/sf_engine.mm](src/sf_engine.mm), [kernels/](kernels/), and [include/sf_pack.h](include/sf_pack.h).

---

## Reproduce Benchmarks

Run one server at a time on an idle GPU. Use the same tag for the two BF16 servers. The 4-bit HTTP comparison requires the original `smoke.py`, `spec_ab.py` and `bench.py` in `SF_BENCH_DIR`.

```sh
# 1. Paired Full BF16 HTTP benchmark (superfast vs oMLX 0.8.9)
mkdir -p bench/results_raw
tag="bf16-$(date +%s)"
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-uncensored-bf16 \
    --out bench/results_raw/omlx.json
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-superfast-bf16 \
    --extended --metrics --out bench/results_raw/superfast.json

# 2. 4-bit direct C ABI + HTTP + 64-agent swarm benchmarks
bin/sf-bench --model models/qwen4-unbound-4bit-dflash2.sfpack \
    --spec-mode dflash2-tree --decode-tokens 128
SF_BENCH_DIR=/path/to/benchmark-clients python3 -B bench/run_vs_omlx.py --launch --model models/qwen4-unbound-4bit-dflash2.sfpack \
    --spec-mode dflash2-tree --concurrency 1,2,4,8,16,32,64 \
    --sizes 7500,29300,61300 --cache-size 29300 --max-tokens 400 --long-tokens 2000 --rounds 1
python3 -B bench/bench_100x_suite.py --launch
```
