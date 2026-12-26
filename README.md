# superfast

**English** | [简体中文](README.zh-CN.md)

Superfast runs **Qwen4-35B-A3B** on Apple Silicon using Metal 4.1, Objective-C++20 and a Rust HTTP/SSE server. It supports 105.5 GiB BF16 and 46.6 GiB 4-bit packs, up to 64 concurrent requests and 128K context.

## M3 Ultra benchmarks

80 GPU cores, 512 GiB unified memory, thinking off. **Sum** adds stream decode rates. **Wall** includes queueing, prefill and the slowest response. **Speedup** compares with archived oMLX 0.8.9 DFlash2. Latency ratios favor lower time to first token (TTFT). A dash means no comparable run.

### Full BF16 · OpenUncensored

All 29 shared HTTP request hashes and token counts matched. Temperature was zero, with 256 tokens per stream in the batch sweep. [Before and after](bench/BENCHMARK_BF16_VS_OMLX.md) · [Results](bench/results/bf16_vs_omlx.json)

| Workload | superfast | oMLX DFlash2 | Speedup |
| --- | ---: | ---: | ---: |
| Story decode, tok/s | **88.29** | 73.33 | **1.20×** |
| Rename decode, tok/s | **705.89** | 216.35 | **3.26×** |
| C=1 sum / wall, tok/s | **110.37** / **106.32** | 86.76 / 83.09 | **1.27×** / **1.28×** |
| C=2 sum / wall, tok/s | **146.33** / **122.49** | 100.04 / 92.33 | **1.46×** / **1.33×** |
| C=4 sum / wall, tok/s | **173.08** / **170.45** | 149.24 / 130.41 | **1.16×** / **1.31×** |
| C=8 sum / wall, tok/s | **233.51** / **228.29** | 220.41 / 166.12 | **1.06×** / **1.37×** |
| C=16 sum / wall, tok/s | 416.75 / 415.75 | — | — |
| C=32 sum / wall, tok/s | 707.19 / 705.44 | — | — |
| C=64 sum / wall, tok/s | 683.13 / 680.75 | — | — |
| Cold 7.5k prefill, tok/s | **2,954.63** | 2,823.31 | **1.05×** |
| Cold 29.3k prefill, tok/s | **2,960.88** | 2,765.18 | **1.07×** |
| Repeat 29.3k cache TTFT, ms | **2.75** | 516.72 | **188.23×** |
| 29.3k changed question TTFT, ms | **151.67** | 682.14 | **4.50×** |
| Follow-up 29.3k cache TTFT, ms | **91.15** | 447.58 | **4.91×** |

### 4-bit · Unbound

Story and Rename used T=0. General batches used T=1 and 400 tokens per stream. The local client and archived oMLX client differ, so these ratios are indicative. [Before and after](bench/BENCHMARK_REPORT.md) · [Results](bench/results/vs_omlx_round2-4bit.json)

| Workload | superfast | oMLX DFlash2 | oMLX NONE | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Story decode, tok/s | 143.34 | 143.50 | **153.00** | 0.999× |
| Rename decode, tok/s | **987.79** | 394.00 | 150.60 | **2.51×** |
| C=1 sum / wall, tok/s | **174.08** / **170.55** | 171.39 / 163.64 | 152.97 / 146.61 | **1.02×** / **1.04×** |
| C=2 sum / wall, tok/s | **243.22** / 196.05 | 180.66 / 167.29 | 222.12 / **196.60** | **1.35×** / **1.17×** |
| C=4 sum / wall, tok/s | **338.06** / **333.73** | 303.64 / 275.27 | 323.44 / 295.04 | **1.11×** / **1.21×** |
| C=8 sum / wall, tok/s | **476.78** / **467.69** | 412.28 / 382.41 | 391.32 / 348.48 | **1.16×** / **1.22×** |
| C=16 sum / wall, tok/s | 599.26 / 591.44 | — | — | — |
| C=32 sum / wall, tok/s | 782.89 / 771.03 | — | — | — |
| C=64 sum / wall, tok/s | 847.57 / 839.04 | — | — | — |
| Cold 7.5k prefill, tok/s | **3,011.79** | 2,869.00 | — | **1.05×** |
| Cold 29.3k prefill, tok/s | **2,938.34** | 2,834.10 | — | **1.04×** |
| Cold 61.3k prefill, tok/s | 2,780.93 | — | — | — |
| Repeat 29.3k cache TTFT, ms | **2.13** | 515.00 | — | **241.79×** |
| 29.3k changed question TTFT, ms | **79.02** | 633.00 | — | **8.01×** |
| Follow-up 29.3k cache TTFT, ms | **57.01** | 405.00 | — | **7.10×** |

[64 coding agents](bench/BENCHMARK_100X_REPORT.md) sharing a primed 29.3k prefix generated **952.61 tok/s**. See [direct C=1 and C=2 results](bench/results/paired_c12.json) for Story, General, new Python, C++20 refactoring and Rename.

## Quickstart

Requires macOS with Metal 4.1, Apple Clang, Cargo and Python 3.10+.

```sh
# 1. Repack weights into single-mmap .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Unbound-MLX-4bit \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-unbound-4bit-dflash2.sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. Build & test (links only macOS system frameworks)
make all cli && bin/superfast-serve --mock-test && make test

# 3. Serve OpenAI (/v1/chat/completions, /v1/responses) & Anthropic (/v1/messages)
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 48
```

The server supports OpenAI and Anthropic streaming, tool calls, `/health`, `/metrics` and `/cache/reset`. Nested WebSearch uses ddgs via `SF_WEBSEARCH_PYTHON`. Set `OFFLINE=1` to disable it.

## How it works

- [Metal kernels](kernels/) use a serial encoder through 12 verification rows, wide split-K for 17–48 rows and tiled GDN for paired chains.
- [Speculation](src/sf_engine.mm) chooses direct decode, a chain or a probability tree by expected tokens per millisecond. DFlash2 uses 8 or 16 positions. Copy learns short edits after verification. The target always scores its full vocabulary.
- [Radix caching](include/sf_state.hpp) combines 64-token QSA pages, recurrent and convolution snapshots and a final mixer vector for exact repeats.

**Reproducibility.** Drafts never select the emitted token. Different verification widths can change target arithmetic, so the same seed can give different text. To compare with target-only decode, set `"spec_mode": "none"` and hold batch size fixed. See the 32-token prefix checks in both reports.

## Reproduce

```sh
make test-kernels && make test-verify
python3 -B bench/paired_c12.py --pack 4bit --output bench/results/c12_4bit.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
python3 -B bench/run_vs_omlx.py --launch --local-suite --max-verify-rows 48
python3 -B bench/bench_100x_suite.py --launch --max-verify-rows 48 --concurrency 1,2,4,8,16,32,64
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:18080 --tag "bf16-$(date +%s)" \
    --model qwen4-openuncensored-bf16-dflash2 --extended --metrics --out bench/results/bf16.json
```
