# superfast

A standalone **Qwen4-35B-A3B** GPU inference engine for Apple Silicon — written directly on **Metal 4.1** (`MTLLanguageVersion4_1`), C++20/Objective-C++, and a zero-crate Rust HTTP/SSE server, with **no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp** runtime dependencies.

Engineered and benchmarked on Apple Mac Studio (**M3 Ultra**, 32 CPU cores, 80 GPU cores, 512 GiB unified memory, macOS 27.3.1). Supports both **Full BF16** (105.5 GiB `.sfpack`) and **4-bit affine** (46.6 GiB `.sfpack`) weights with embedded 5-layer **DFlash2** speculative decoding, **Copy / Skeleton-SAM** drafting, **Radix GDN+QSA prefix caching**, and **64 concurrent slots** over **128K context**.

---

## Highlights vs oMLX 0.8.9 (Apple M3 Ultra)

- **Full BF16 clean sweep (18 / 18 paired HTTP metrics):** beats `oMLX 0.8.9` on **every** measured BF16 workload — **1.49×** faster code editing (`321.69` vs `216.35 tok/s`), **1.15×–1.34×** faster `C=1–8` wall throughput, **1.04×–1.07×** faster cold prefill (`2,949 tok/s`), **198.0×** faster 29.3k prefix replay (`2.61` vs `516.72 ms`), and **4.06×** higher peak wall throughput at `C=64` (`674.79` vs `166.12 tok/s`).
- **4-bit peak performance:** **580.40 tok/s** code rename (**1.47×** vs `oMLX DFlash2`, **3.85×** vs `oMLX NONE`), **3,004 tok/s** cold prefill (**1.05×**), **876.75 tok/s** continuous batching at `C=64`, **961.99 generated tok/s** (**90,556 effective tok/s**) across **64 parallel coding agents**, and **250.0×** faster 29.3k prefix replay (`2.06` vs `515.00 ms`).
- **Zero-dependency runtime:** `libsuperfast.dylib` links strictly against macOS system frameworks (`Metal`, `Foundation`, `Accelerate`, `CoreFoundation`, `libobjc`, `libc++`, `libSystem`), and the Rust server uses only `std`.

---

## Benchmarks vs oMLX 0.8.9

All measurements ran sequentially on the same idle M3 Ultra Mac Studio over streaming HTTP (`127.0.0.1`, 128K context, one server at a time). **Bold** marks the faster engine in each row. **Sum** adds per-stream decode rates; **Wall** divides total completion tokens by wall-clock time including prompt processing; **TTFT** is time to first token. For throughput (`tok/s`), speedup is `superfast / oMLX`; for latency (`ms`), speedup is `oMLX / superfast`.

### 1. Full BF16 · `Qwen4-35B-A3B-Uncensored` + DFlash2 (Paired HTTP)

Exact paired run using identical BF16 target bytes, identical `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft weights, temperature 0, 256 tokens per concurrent stream, and 29 hash-matched requests. Full report: [bench/BENCHMARK_BF16_VS_OMLX.md](bench/BENCHMARK_BF16_VS_OMLX.md) · Raw JSON: [bench/results/bf16_vs_omlx.json](bench/results/bf16_vs_omlx.json).

| Workload (Full BF16 HTTP) | superfast | oMLX 0.8.9 (`dflash2`) | Speedup (`superfast` vs `oMLX`) |
| --- | ---: | ---: | ---: |
| Story decode (median), tok/s | **76.27** | 73.33 | **1.04×** |
| Story TTFT (cached repeat), ms | **2.40** | 141.88 | **59.1× faster** |
| Code rename decode (median), tok/s | **321.69** | 216.35 | **1.49×** |
| Code rename TTFT (median), ms | **205.65** | 245.73 | **1.19× faster** |
| `C=1` sum / wall, tok/s | **100.18 / 96.85** | 86.76 / 83.09 | **1.15× / 1.17×** |
| `C=2` sum / wall, tok/s | **128.83 / 123.59** | 100.04 / 92.33 | **1.29× / 1.34×** |
| `C=4` sum / wall, tok/s | **168.23 / 166.11** | 149.24 / 130.41 | **1.13× / 1.27×** |
| `C=8` sum / wall, tok/s | **225.17 / 221.51** | 220.41 / 166.12 | **1.02× / 1.33×** |
| `C=16` sum / wall, tok/s | **401.50 / 397.34** | — *(max C=8)* | **2.39×** vs oMLX C=8 wall |
| `C=32` sum / wall, tok/s | **443.43 / 442.54** | — *(max C=8)* | **2.66×** vs oMLX C=8 wall |
| `C=64` sum / wall, tok/s | **677.55 / 674.79** | — *(max C=8)* | **4.06×** vs oMLX C=8 wall |
| Cold prefill `7.5k`, tok/s | **2,942.71** | 2,823.31 | **1.04×** |
| Cold prefill `29.3k`, tok/s | **2,949.01** | 2,765.18 | **1.07×** |
| 29.3k cache · Turn 1 Cold TTFT, ms | **9,926.88** | 10,601.34 | **1.07× faster** |
| 29.3k cache · Turn 2 Identical TTFT, ms | **2.61** | 516.72 | **198.0× faster** |
| 29.3k cache · Turn 3 Changed Q1 TTFT, ms | **151.12** | 682.14 | **4.51× faster** |
| 29.3k cache · Turn 4 Changed Q2 TTFT, ms | **151.23** | 380.66 | **2.52× faster** |
| 29.3k cache · Turn 5 Follow-up TTFT, ms | **89.70** | 447.58 | **4.99× faster** |

### 2. 4-bit · `Qwen4-35B-A3B-Unbound` + DFlash2 (HTTP)

Compared against archived `oMLX 0.8.9` runs ([omlx_baseline_results.json](tests/golden/omlx_baseline_results.json)) using 400 tokens per concurrent stream unless noted. Full details: [bench/BENCHMARK_REPORT.md](bench/BENCHMARK_REPORT.md) · [bench/BENCHMARK_100X_REPORT.md](bench/BENCHMARK_100X_REPORT.md) · [JSON](bench/results/vs_omlx_superfast-4bit-dflash2-tree.json).

| Workload (4-bit HTTP) | superfast | oMLX 0.8.9 (`dflash2`) | oMLX 0.8.9 (`none`) | Speedup vs oMLX `dflash2` |
| --- | ---: | ---: | ---: | ---: |
| Story decode (median), tok/s | 127.30 | 143.50 | **153.00** | 0.89× |
| Story TTFT (cached repeat), ms | **1.32** | 108.00 | 113.00 | **81.8× faster** |
| Code rename decode (median), tok/s | **580.40** | 394.00 | 150.60 | **1.47×** *(**3.85×** vs none)* |
| Code rename TTFT (median), ms | **156.64** | 219.00 | 231.00 | **1.40× faster** |
| Long decode (2,000 tok), tok/s | 130.55 | **168.94** | — | 0.77× |
| `C=1` sum / wall, tok/s | 135.63 / 133.60 | **171.39 / 163.64** | 152.97 / 146.61 | 0.79× / 0.82× |
| `C=2` sum / wall, tok/s | **198.57 / 195.82** | 180.66 / 167.29 | **222.12 / 196.60** | **1.10× / 1.17×** |
| `C=4` sum / wall, tok/s | **322.38 / 319.19** | 303.64 / 275.27 | **323.44** / 295.04 | **1.06× / 1.16×** |
| `C=8` sum / wall, tok/s | **460.03 / 442.44** | 412.28 / 382.41 | 391.32 / 348.48 | **1.12× / 1.16×** |
| `C=16` sum / wall, tok/s | **557.41 / 552.51** | — *(max C=8)* | — | **1.44×** vs oMLX C=8 wall |
| `C=32` sum / wall, tok/s | **632.37 / 621.88** | — *(max C=8)* | — | **1.63×** vs oMLX C=8 wall |
| `C=64` (400 tok) sum / wall, tok/s | **876.75 / 868.77** | — *(max C=8)* | — | **2.27×** vs oMLX C=8 wall |
| `C=64` (256 tok) sum / wall, tok/s | **860.77 / 796.19** | — *(max C=8)* | — | **2.08×** vs oMLX C=8 wall |
| Cold prefill `7.5k`, tok/s | **3,004.12** | 2,869.00 | — | **1.05×** |
| Cold prefill `29.3k`, tok/s | **2,925.97** | 2,834.10 | — | **1.03×** |
| Cold prefill `61.3k`, tok/s | **2,766.84** | — | — | — |
| `7.5k` changed-question TTFT, ms | **89.74** | 1,463.00 | — | **16.3× faster** |
| `29.3k` changed-question TTFT, ms | **85.53** | 820.00 | — | **9.59× faster** |
| `61.3k` changed-question TTFT, ms | **90.20** | — | — | — |
| 29.3k cache · Turn 1 Cold TTFT, ms | **10,020.96** | 10,326.00 | — | **1.03× faster** |
| 29.3k cache · Turn 2 Identical TTFT, ms | **2.06** | 515.00 | — | **250.0× faster** |
| 29.3k cache · Turn 3 Changed Q1 TTFT, ms | **89.42** | 633.00 | — | **7.08× faster** |
| 29.3k cache · Turn 4 Changed Q2 TTFT, ms | **90.04** | 423.00 | — | **4.70× faster** |
| 29.3k cache · Turn 5 Follow-up TTFT, ms | **86.59** | 405.00 | — | **4.68× faster** |

### 3. Shared-Prefix Swarm & C++20 Refactor (4-bit HTTP)

Measured in [bench/BENCHMARK_100X_REPORT.md](bench/BENCHMARK_100X_REPORT.md) (`dflash2-tree`, 64 slots):

| Workload | Result |
| --- | --- |
| **64 parallel coding agents** (shared 29.3k prefix, 20,480 output tok) | **21.29 s** · **961.99 gen tok/s** · **90,555.8 effective tok/s** (`99.85%` prefix reuse) |
| **C++20 refactor** (without / with predicted output hint) | **460.15 / 459.41 tok/s** |
| **61.3k exact prefix replay TTFT** (`T=0` / `T=1`) | **2.55 ms / 2.00 ms** (vs `22,179 ms` cold — **8,700×–11,100×** vs cold) |

> **Honest note on trade-offs:** Full BF16 now beats `oMLX 0.8.9` on every single metric. On 4-bit, `superfast` leads on code editing (**1.47×**), `C=2–64` concurrency, cold prefill, and prefix caching (**4.7×–250×**), while `oMLX` still holds an edge on uncached 4-bit single-stream prose (`Story` and `C=1`).

---

## Build and Verify

Requires a Mac with Metal 4.1, Apple Clang (C++20), Cargo, and Python 3.10+. Model weights, traces, and build outputs are excluded from Git; place downloaded checkpoints under `models/`.

```sh
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Unbound-MLX-4bit \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-unbound-4bit-dflash2.sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-openuncensored-bf16-dflash2.sfpack
```

Build and run the full verification suite (Rust tests and `--mock-test` run without weights):

```sh
make all cli
otool -L build/libsuperfast.dylib
cargo test --offline --manifest-path front/Cargo.toml
bin/superfast-serve --mock-test
make test
make test-kernels
```

To regenerate `tests/golden/layer_trace_4bit.bin` for GPU layer-trace tests, run `python3 tests/golden/dump_layer_trace.py` in an environment with `omlx`, `mlx`, `numpy`, and `tokenizers`.

---

## Run a Local Server

```sh
./bin/superfast-serve \
    --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 \
    --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 32
```

- For 4-bit weights, pass `--model ./models/qwen4-unbound-4bit-dflash2.sfpack`.
- Supported `--spec-mode` values: `none`, `mtp`, `dflash2`, and `dflash2-tree`.
- Automatic prefill chunks up to **16,384 tokens** on ≥512 GiB systems and **4,096 tokens** on smaller Macs (override with `--prefill-chunk-size 4096` to lower scratch memory).

```sh
curl -N http://127.0.0.1:18080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":32,"stream":true,"stream_options":{"include_usage":true}}'
```

### Supported HTTP & SSE Endpoints

| Endpoint | Compatibility | Highlights |
| --- | --- | --- |
| `GET /health` | Health & Readiness | Active slots, engine capabilities, spec mode, max context |
| `GET /v1/models` | OpenAI / vLLM / Claude | Lists `--model-name` first, plus Qwen and Claude (`sonnet`/`opus`/`haiku`) aliases |
| `GET /metrics` | Telemetry | Full `sf_metrics_t` + derived `tok/s`, `tokens/step`, DFlash2/SAM/Copy shares, Radix hit rate |
| `POST /v1/chat/completions` | OpenAI Chat Completions | Streaming SSE & JSON, `ignore_eos`, `enable_thinking` (default OFF), `prediction` hints, `cached_tokens` |
| `POST /v1/responses` | OpenAI Responses / Codex | Streaming SSE (`response.output_text.delta` / `response.completed`), `previous_response_id` |
| `POST /v1/messages` | Anthropic / Claude Code | Streaming SSE (`message_start` / `content_block_delta` / `message_delta` / `message_stop`), `/count_tokens`, nested `web_search_*` |
| `POST /tokenize` & `/detokenize` | vLLM & llama.cpp | Exact Qwen4 BPE tokenization & byte-clean detokenization |
| `POST /cache/reset` | Benchmark Control | Flushes Radix GDN+QSA prefix cache for deterministic cold vs warm runs |

### Coding Agents, Tool Calling & WebSearch

Point OpenAI-compatible clients to `http://127.0.0.1:18080/v1` and Anthropic clients to `http://127.0.0.1:18080`. All three generation endpoints support bidirectional Qwen4 `<tool_call>` parsing and formatting in JSON and SSE (`tool_use`/`tool_result` for Messages, `tool_calls`/`role: "tool"` for Chat Completions, `function_call`/`function_call_output` for Responses).

Claude Code's nested `WebSearch` call on `/v1/messages` (`web_search_20250305`) uses `ddgs`. Install `ddgs` in a Python environment and export `SF_WEBSEARCH_PYTHON` pointing to that interpreter before starting `superfast-serve` (falls back to `python3` on `PATH`). Set `OFFLINE=1` to disable outbound search.

```sh
python3 bench/tool_smoke.py --base-url http://127.0.0.1:18080 --model qwen4-35b-a3b-uncensored
python3 bench/web_search_smoke.py --base-url http://127.0.0.1:18080
```

---

## Architecture & Speculative Decoding

- **Zero-copy weights & Metal 4.1 runtime:** `.sfpack` bundles target weights, the 5-layer DFlash2 drafter, and the Qwen4 BPE tokenizer into a single `mmap`-backed `MTLBuffer`. Shaders compile at runtime via `MTLLanguageVersion4_1` and cache to an `MTLBinaryArchive`.
- **Projections & MoE:** Dispatches vectorized GEMV for single-row decode, split-K SIMD matrix tiles for speculative verification, and specialized 64×64 tiles for long-context prefill. Routed experts use GPU selection and grouped tiles, overlapped with the shared expert.
- **DFlash2 speculative decoding:** Captures the learned attention inputs at zero-based target layers **20, 24, 28, 32, and 36**, runs the 5-layer 8-position block drafter, and uses confidence-aware verification depth plus a single 30-layer GDN commit dispatch.
- **Copy & Skeleton-SAM drafters:** Propose repeated text and renamed identifiers with near-zero drafting overhead, verified losslessly on GPU (including coupled Philox Gumbel noise for stochastic sampling).
- **Radix GDN+QSA prefix cache:** Stores 64-token QSA pages, recurrent GDN/conv checkpoints, a pre-suffix checkpoint (`32–95` tokens before prompt end) for fast changed-question follow-ups, and a 4 KiB BF16 final mixer vector for ~2–3 ms exact replay TTFT.

See [docs/qwen4_spec.md](docs/qwen4_spec.md), [src/sf_runtime.mm](src/sf_runtime.mm), [src/sf_engine.mm](src/sf_engine.mm), [kernels/](kernels/), and [include/sf_pack.h](include/sf_pack.h).

---

## Reproduce Benchmarks

Run one server at a time on an idle GPU, using the same `--tag` across the two BF16 servers:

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
