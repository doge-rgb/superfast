# superfast

A standalone Qwen4-35B-A3B GPU inference engine for Apple Silicon written directly on Metal 4.1 (`MTLLanguageVersion4_1`), C++20/Objective-C++, and a zero-crate Rust HTTP/SSE server — with no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp runtime dependencies.

Tuned and benchmarked on an Apple Mac Studio (**M3 Ultra**, 32 CPU cores, 80 GPU cores, 512 GiB unified memory, macOS 27.3.1). Supports both **Full BF16** (105.5 GiB `.sfpack`) and **4-bit affine** (46.6 GiB `.sfpack`) weights with embedded 5-layer **DFlash2** speculative decoding, **Copy / Skeleton-SAM** drafting, **Radix GDN+QSA prefix caching**, and up to **64 concurrent slots** over 128K context.

---

## Benchmarks vs oMLX 0.8.9 (Apple M3 Ultra)

All measurements were collected sequentially on the same idle M3 Ultra Mac Studio (`127.0.0.1:8004`, 131,072 context, streaming HTTP/SSE).

### 1. Full BF16 (`Qwen4-35B-A3B-Uncensored` BF16 + DFlash2) — Paired HTTP

Exact paired benchmark ([paired_bf16.py](bench/paired_bf16.py), 29 matched requests with identical hashes, prompt/output token counts, identical BF16 target bytes, and identical `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft weights). Full report: [bench/BENCHMARK_BF16_VS_OMLX.md](bench/BENCHMARK_BF16_VS_OMLX.md) · Raw JSON: [bench/results/bf16_vs_omlx.json](bench/results/bf16_vs_omlx.json).

| Workload (Full BF16 HTTP) | superfast (`dflash2-tree`) | oMLX 0.8.9 (`dflash2`) | Ratio (`superfast` vs `oMLX`) |
| --- | ---: | ---: | ---: |
| Story decode (median) | 56.22 tok/s | **73.33 tok/s** | 0.77× |
| Story TTFT (median, cached repeat) | **3.06 ms** | 141.88 ms | **46.4× faster** |
| Code rename decode (median) | **239.13 tok/s** | 216.35 tok/s | **1.11× faster** |
| Code rename TTFT (median) | 253.98 ms | **245.73 ms** | 0.97× |
| Concurrent `C=1` (sum / wall) | 57.96 / 56.33 tok/s | **86.76 / 83.09 tok/s** | 0.67× / 0.68× |
| Concurrent `C=2` (sum / wall) | 93.33 / 91.13 tok/s | **100.04 / 92.33 tok/s** | 0.93× / 0.99× |
| Concurrent `C=4` (sum / wall) | 128.12 / 126.13 tok/s | **149.24 / 130.41 tok/s** | 0.86× / 0.97× |
| Concurrent `C=8` (sum / wall) | 150.19 / 147.23 tok/s | **220.41 / 166.12 tok/s** | 0.68× / 0.89× |
| Concurrent `C=8` median TTFT | **103.79 ms** | 780.87 ms | **7.52× faster** |
| Concurrent `C=16` (sum / wall) | **224.15 / 220.87 tok/s** | — (cap C=8) | — |
| Concurrent `C=32` (sum / wall) | **395.35 / 393.00 tok/s** | — (cap C=8) | — |
| Concurrent `C=64` (sum / wall) | **455.46 / 454.33 tok/s** | — (cap C=8) | — |
| Cold prefill `7.5k` (7,576 tok) | 2,068.04 tok/s (3.66 s) | **2,823.31 tok/s (2.68 s)** | 0.73× |
| Cold prefill `29.3k` (29,374 tok) | 1,977.38 tok/s (14.86 s) | **2,765.18 tok/s (10.62 s)** | 0.72× |
| 29.3k cache · Turn 1 Cold TTFT | 14,752.36 ms | **10,601.34 ms** | 0.72× |
| 29.3k cache · Turn 2 Identical TTFT | **3.29 ms** | 516.72 ms | **157.2× faster** |
| 29.3k cache · Turn 3 Changed Q1 TTFT | **185.40 ms** | 682.14 ms | **3.68× faster** |
| 29.3k cache · Turn 4 Changed Q2 TTFT | **185.19 ms** | 380.66 ms | **2.06× faster** |
| 29.3k cache · Turn 5 Follow-up TTFT | **99.63 ms** | 447.58 ms | **4.49× faster** |
| Startup to warm-up HTTP 200 | **18.94 s** | 22.14 s | **1.17× faster** |
| Reclaimable RAM after launch (of 512 GiB) | 344 GiB | 364 GiB | — |

### 2. 4-bit (`Qwen4-35B-A3B-Unbound` 4-bit + DFlash2) — HTTP

4-bit `superfast` vs archived `oMLX 0.8.9` runs ([tests/golden/omlx_baseline_results.json](tests/golden/omlx_baseline_results.json)). Detailed breakdown: [bench/BENCHMARK_REPORT.md](bench/BENCHMARK_REPORT.md) and [bench/BENCHMARK_100X_REPORT.md](bench/BENCHMARK_100X_REPORT.md).

| Workload (4-bit HTTP) | superfast (`dflash2-tree`) | oMLX 0.8.9 (`dflash2`) | oMLX 0.8.9 (`none`) | Ratio vs oMLX `dflash2` |
| --- | ---: | ---: | ---: | ---: |
| Story decode (median) | 119.5 tok/s | 143.5 tok/s | **153.0 tok/s** | 0.83× |
| Story TTFT (median, cached repeat) | **1.3 ms** | 108.0 ms | 113.0 ms | **83.1× faster** |
| Code rename decode (median) | **462.2 tok/s** | 394.0 tok/s | 150.6 tok/s | **1.17× faster** |
| Code rename TTFT (median) | **194.2 ms** | 219.0 ms | 231.0 ms | **1.13× faster** |
| 2,000-token long decode | 115.1 tok/s | **168.9 tok/s** | — | 0.68× |
| Concurrent `C=1` (sum / wall, 400 tok) | 115.7 / 114.2 tok/s | **171.4 tok/s** | 153.0 tok/s | 0.68× |
| Concurrent `C=2` (sum / wall, 400 tok) | 180.0 / 179.1 tok/s | 180.7 tok/s | **222.1 tok/s** | 1.00× |
| Concurrent `C=4` (sum / wall, 400 tok) | 276.4 / 270.1 tok/s | 303.6 tok/s | **323.4 tok/s** | 0.91× |
| Concurrent `C=8` (sum / wall, 400 tok) | 341.8 / 335.4 tok/s | **412.3 tok/s** | 391.3 tok/s | 0.83× |
| Concurrent `C=16` (sum / wall, 400 tok) | **410.5 / 405.2 tok/s** | — (cap C=8) | — | — |
| Concurrent `C=32` (sum / wall, 400 tok) | **629.8 / 623.1 tok/s** | — (cap C=8) | — | — |
| Concurrent `C=64` (sum / wall, 400 tok) | **849.4 / 833.5 tok/s** | — (cap C=8) | — | — |
| Concurrent `C=64` (sum / wall, 256 tok) | **858.7 / 792.8 tok/s** | — (cap C=8) | — | — |
| Cold prefill `7.5k` | 2,121.6 tok/s (3.57 s) | **2,869.0 tok/s** | — | 0.74× |
| Cold prefill `29.3k` | 1,996.1 tok/s (14.71 s) | **2,834.1 tok/s** | — | 0.70× |
| Cold prefill `61.3k` | **1,919.0 tok/s (31.97 s)** | — | — | — |
| `7.5k` changed-question TTFT | **88.10 ms** | 1,463.0 ms | — | **16.6× faster** |
| `29.3k` changed-question TTFT | **78.54 ms** | 820.0 ms | — | **10.4× faster** |
| `61.3k` changed-question TTFT | **84.36 ms** | — | — | — |
| 29.3k cache · Turn 1 Cold TTFT | 14,608.58 ms | **10,326 ms** | — | 0.71× |
| 29.3k cache · Turn 2 Identical TTFT | **2.19 ms** | 515 ms | — | **235.3× faster** |
| 29.3k cache · Turn 3 New Q1 TTFT | **84.65 ms** | 633 ms | — | **7.48× faster** |
| 29.3k cache · Turn 4 New Q2 TTFT | **85.69 ms** | 423 ms | — | **4.94× faster** |
| 29.3k cache · Turn 5 Follow-up TTFT | **81.33 ms** | 405 ms | — | **4.98× faster** |
| 64 parallel coding agents (shared 29.3k prefix) | **22.47 s · 911.6 gen tok/s · 85,807 eff tok/s** | — | — | — |

In direct C ABI greedy decoding (prefix cache disabled), `superfast` reaches **465.3 tok/s** (4-bit) and **246.8 tok/s** (Full BF16) on code rename, and **0.77–1.31 ms** (4-bit) / **2.38 ms** (BF16) on 29.3k full prefix replay.

**Summary:**
- **`superfast` wins on:** prefix cache replay (**157×–235×** faster identical hit, **2×–16.6×** faster changed-question/follow-up TTFT), code editing/refactoring (**1.11×–1.17×**), and high-concurrency scaling (**C=16–64**, up to **858.7 tok/s** 4-bit / **455.5 tok/s** BF16, and 64-agent parallel swarms).
- **`oMLX 0.8.9` wins on:** uncached single-stream prose decode, cold long-context prefill, and `C=1–8` uncached batch throughput.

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
* **Projections & MoE:** Dispatches single-row GEMV (`M=1`), multi-row GEMV (`M=2..8`), register-direct G15D matrix tiles (`M=9..256`), and tiled prefill (`M>256`). MoE combines parallel router + fused top-8 selection on small batches and GPU-compacted active expert tile lists with 512-column output panels on prefill.
* **Speculative decoding (DFlash2 + Copy + Skeleton-SAM):**
  * **5-layer DFlash2 GPU drafter** (`kernels/sf_dflash2_head.metal`): taps the unweighted 4-stream mean hidden states from target layers `{19, 23, 27, 31, 35}`, runs Q4-quantized DFlash2 draft layers + tree candidate selection, and verifies candidate blocks/trees in parallel on GPU with coupled Philox Gumbel noise for lossless stochastic sampling.
  * **Adaptive throughput gate (`DFlashThroughputGate`)**: dynamically compares measured speculative verify throughput against single-token decode; backs off on low-acceptance prose workloads when multi-row verify overhead outweighs accepted draft tokens, and stops GPU drafting at `C >= 4` so bandwidth goes to batching.
  * **CPU Copy & Skeleton-SAM drafters**: propose exact prompt copies and identifier-renamed continuations with near-zero drafting overhead (the primary contributor to 239 tok/s BF16 / 462 tok/s 4-bit code-edit speeds), verified losslessly on GPU.
* **Radix GDN+QSA prefix cache:** Stores 64-token QSA pages, recurrent GDN/conv checkpoints, a pre-suffix checkpoint (`32–95` tokens before prompt end) for fast changed-question follow-ups, and a 4 KiB BF16 final mixer vector on full prompts for ~2–3 ms exact replay TTFT.

See [docs/qwen4_spec.md](docs/qwen4_spec.md), [src/sf_runtime.mm](src/sf_runtime.mm), [src/sf_engine.mm](src/sf_engine.mm), [kernels/](kernels/), and [include/sf_pack.h](include/sf_pack.h).

---

## Reproduce Benchmarks

Run benchmarks sequentially on an idle GPU:

```sh
# 1. Paired Full BF16 HTTP benchmark (superfast vs oMLX 0.8.9)
mkdir -p bench/results_raw
tag="bf16-$(date +%s)"
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-uncensored-bf16 \
    --out bench/results_raw/omlx.json
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-superfast-bf16 \
    --extended --out bench/results_raw/superfast.json

# 2. 4-bit direct C ABI + HTTP + 64-agent swarm benchmarks
bin/sf-bench --model models/qwen4-unbound-4bit-dflash2.sfpack \
    --spec-mode dflash2-tree --decode-tokens 128
python3 -B bench/run_vs_omlx.py --launch --model models/qwen4-unbound-4bit-dflash2.sfpack \
    --spec-mode dflash2-tree --concurrency 1,2,4,8,16,32,64 \
    --sizes 7500,29300,61300 --cache-size 29300 --max-tokens 400 --long-tokens 2000 --rounds 1
python3 -B bench/bench_100x_suite.py --launch
```
