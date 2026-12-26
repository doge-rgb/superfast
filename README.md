# superfast

A Qwen4-35B-A3B inference engine for Apple Silicon, tuned on an M3 Ultra with 80 GPU cores and 512 GiB of unified memory. The target model can use 4-bit affine weights with selected 8-bit projections, or full BF16. Both packs include a five-layer DFlash2 drafter.

The C++20 and Objective-C++ runtime exposes a C ABI in [include/sf_abi.h](include/sf_abi.h). Metal compiles the shaders at runtime with `MTLLanguageVersion4_1` and caches pipelines in an `MTLBinaryArchive`. The HTTP and SSE server uses the Rust standard library and loads the engine through that ABI.

## Paired BF16 results on M3 Ultra

Using the same BF16 target, DFlash2 source and 29 matched HTTP requests, oMLX 0.8.9 led on story generation (73.33 vs 56.22 tok/s), C=8 wall throughput (166.12 vs 147.23 tok/s) and cold prefill. Superfast led on the code rename (239.13 vs 216.35 tok/s) and exact 29.3k prefix replay (3.29 vs 516.72 ms to first token). Superfast reached 454.33 tok/s wall throughput at C=64.

See the [paired report](bench/BENCHMARK_BF16_VS_OMLX.md) and [per-request JSON](bench/results/bf16_vs_omlx.json) for all concurrency levels, changed questions, startup and memory.

## Phase 4 results on M3 Ultra

The 29.3k identical HTTP re-ask took **2.19 ms** with all 29,383 prompt tokens cached, a **235.25×** speedup over the archived 515 ms. Changing the question required processing a suffix. The HTTP code edit reached 1.17× the oMLX DFlash2 rate. Cold prefill, single-stream prose and C=1–8 batch throughput still trail that reference.

| 4-bit HTTP workload | Phase 3 | Phase 4 | oMLX DFlash2 |
| --- | ---: | ---: | ---: |
| Story, tok/s | 30.9 | 119.5 | 143.5 |
| Code rename, tok/s | 66.1 | 462.2 | 394.0 |
| C=8 sum, tok/s | 195.4 | 341.8 | 412.3 |
| C=64 sum, tok/s | 397.6 | 849.4 | — |
| 7.5k cold prefill, tok/s | 1,884.5 | 2,121.6 | 2,869.0 |
| 29.3k identical question, ms | 567.00 | 2.19 | 515.00 |
| 29.3k changed question, ms | 565.24 | 84.65 | 633.00 |

The direct greedy benchmark measured **465.3 tok/s** on the 4-bit rename and **246.8 tok/s** on BF16. The direct harness disables prefix caching for these requests. HTTP figures above use the original client defaults and a 400-token limit for batch decoding. Sum adds individual decode rates. The report also lists wall throughput with prompt processing included. In the separate 29.3k and 61.3k replay test, all 12 exact HTTP repeats at temperatures 0 and 1 took under 3 ms.

The [benchmark report](bench/BENCHMARK_REPORT.md) covers the three decode modes, BF16, cache turns, exact token counts, the 64-agent workload and reproduction commands. The 4-bit oMLX 0.8.9 numbers come from the [archived run](tests/golden/omlx_baseline_results.json).

## Build and verify

Run from the repository root on a Mac with Metal 4.1, Apple Clang with C++20 support, Cargo and Python 3.10+. Weights, generated traces and build products are excluded from Git. Place downloaded checkpoints under `models/`. The combined packs occupy about 46.6 and 105.5 GiB.

```sh
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Unbound-MLX-4bit \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-unbound-4bit-dflash2.sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-openuncensored-bf16-dflash2.sfpack
```

For GPU tests, generate `tests/golden/layer_trace_4bit.bin` with `python3 tests/golden/dump_layer_trace.py` in an environment with oMLX 0.8.9, MLX, NumPy and tokenizers. The Rust tests and mock server run without weights or traces.

```sh
make all cli
otool -L build/libsuperfast.dylib
cargo test --offline --manifest-path front/Cargo.toml
bin/superfast-serve --mock-test
make test
make test-kernels
```

`make test` runs the CPU speculation checks, GPU cache sampling tests, the seven 4-bit end-to-end suites and the BF16 smoke test. Override `Q4_PACK` or `BF16_PACK` on the make command line to change the model paths. The standalone Metal tests use the local model and trace fixtures. The end-to-end suite checks all eight prompt encodings, five exact 4-bit answers and three open-ended responses with prefix, finish-reason and content checks.

## Run a local server

```sh
./bin/superfast-serve \
    --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-unbound-4bit-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 \
    --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 32
```

For full BF16 use `models/qwen4-openuncensored-bf16-dflash2.sfpack`. The service supports `none`, `mtp`, `dflash2` and `dflash2-tree`. Omitted temperature defaults to 1.0. Reusing a prompt with a different seed or temperature samples from the saved prompt state.

```sh
curl -N http://127.0.0.1:18080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":32,"stream":true,"stream_options":{"include_usage":true}}'
```

### Supported HTTP & SSE Endpoints

| Endpoint | Compatibility | Highlights |
|---|---|---|
| `GET /health` | Health & Readiness | Active slots, engine capabilities, spec mode, max context |
| `GET /v1/models` | OpenAI / vLLM / Claude | Lists `--model-name` first, then Qwen and Claude Sonnet, Opus and Haiku aliases |
| `GET /metrics` | Telemetry | Full `sf_metrics_t` + derived `tok/s`, `tokens/step`, DFlash2/SAM/Copy shares, Radix hit rate |
| `POST /v1/chat/completions` | OpenAI Chat Completions | Streaming SSE & JSON, `ignore_eos`, `enable_thinking` (default OFF=`0`), OpenAI `prediction` hints, `usage.prompt_tokens_details.cached_tokens` |
| `POST /v1/responses` | OpenAI Responses / Codex CLI | Streaming SSE (`response.output_text.delta` / `response.completed`), `previous_response_id` |
| `POST /v1/messages` | Anthropic / Claude Code | Streaming SSE (`message_start` / `content_block_delta` / `message_delta` / `message_stop`) + `/v1/messages/count_tokens` |
| `POST /tokenize` & `/detokenize` | vLLM & llama.cpp | Exact Qwen4 BPE tokenization & byte-clean detokenization |
| `POST /cache/reset` | Benchmark Control | Flushes Radix GDN+QSA prefix cache for deterministic cold vs warm benchmarks |

### Local coding agents

Point clients at the loopback address you started above. Use `/v1` for the OpenAI base URL and the server root for Anthropic clients. All aliases route to the loaded pack. Check `GET /health` for the active model.

All three generation endpoints support function tools in JSON and SSE. Send the returned assistant turn back with the matching `tool_result` (Messages), `role: "tool"` (Chat Completions) or `function_call_output` (Responses). The client executes the tool. Responses also accepts `previous_response_id` for stored turns. The server keeps up to 256 responses in memory.

Claude Code's nested `WebSearch` request on `/v1/messages` uses DDGS. Install `ddgs` in a Python environment and set `SF_WEBSEARCH_PYTHON` to its interpreter before starting the server. The fallback is `python3` on `PATH`. Searches send the query and an optional single-domain hint to search providers. The server filters links locally. Set `OFFLINE=1` to disable the search adapter.

The tool test uses synthetic tool results. The search test sends a real query in both JSON and SSE modes.

```sh
python3 bench/tool_smoke.py --base-url http://127.0.0.1:18080 --model qwen4-35b-a3b-uncensored
python3 bench/web_search_smoke.py --base-url http://127.0.0.1:18080
```

## How execution works

* **Projections.** The runtime selects a single-row GEMV, a multi-row GEMV for 2–8 rows, register-direct matrix tiles for 9–256 rows and tiled prefill above 256 rows. Small unswizzled tensors use a row-major fallback. The layer-1 PLE value projection preserves FP32 group scaling for intermediate batches because early rounding changes later routing.
* **Experts.** A parallel router and fused top-eight selection feed the small 4-bit path. At 16 or more rows, supported expert weights use a compact GPU-built list of active 8-row or 32-row tiles. The up kernel includes SwiGLU. The down pass restores top-k order and combines the shared expert, reusing a 512-column output panel on large chunks.
* **Decode.** The runtime overlaps independent projections on a concurrent encoder and places buffer barriers at dependencies. Single-row-per-slot decode updates the GatedDeltaNet and PLE histories in place. Speculative branches use separate verification state until the target selects the accepted path.
* **Drafts.** DFlash2 uses the five stream means from layers 19, 23, 27, 31 and 35. Unfiltered stochastic proposals use the same position-indexed Philox noise as target sampling. The greedy selector uses the codebook. The scheduler measures root-only and speculative costs, adjusts depth and backs off on expensive proposals. At four active decode slots it stops GPU drafting for those streams. Eligible CPU copy and identifier-renaming proposals still undergo GPU verification.
* **Prefix reuse.** QSA uses 64-token pages. Radix entries hold recurrent and convolution state as well as references to pages. Prompts of at least 128 tokens get a checkpoint 32–95 tokens before the end. A complete prompt saves its final 2,048 BF16 values (4 KiB) so the LM head can answer immediately. The next step restores recurrent state. The HTTP frontend also retains one recent long chat encoding, keyed by full message contents, roles, thinking mode and cache salt.

See [the operator specification](docs/qwen4_spec.md), [runtime](src/sf_runtime.mm), [scheduler](src/sf_engine.mm), [Metal kernels](kernels/) and [pack layout](include/sf_pack.h) for implementation details.

## Benchmark

For the self-contained BF16 test, use [paired_bf16.py](bench/paired_bf16.py) with the [two-server instructions](bench/BENCHMARK_BF16_VS_OMLX.md#reproduce-the-http-measurements). The commands below reproduce the older 4-bit measurements.

```sh
bin/sf-bench --model models/qwen4-unbound-4bit-dflash2.sfpack \
    --spec-mode dflash2-tree --decode-tokens 128
python3 -B bench/run_vs_omlx.py --launch --model models/qwen4-unbound-4bit-dflash2.sfpack \
    --spec-mode dflash2-tree --concurrency 1,2,4,8,16,32,64 \
    --sizes 7500,29300,61300 --cache-size 29300 --max-tokens 400 --long-tokens 2000 --rounds 1
python3 -B bench/bench_100x_suite.py --launch
```

Run each benchmark separately on an idle GPU. The legacy `run_vs_omlx.py` comparison requires an external reference suite. Set `SF_BENCH_DIR` to the directory containing `smoke.py`, `spec_ab.py` and `bench.py`. Both `--launch` commands select an ephemeral localhost port, write results under [bench/results](bench/results/) and stop their own server on exit. The optional golden baseline generator uses the same reference suite, `OMLX_BIN` (default `omlx` on PATH), `SF_MODELS_DIR` (default `models/`) and an optional `SF_OFFLINE_RUN` wrapper.
