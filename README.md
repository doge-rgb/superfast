# superfast

**English** | [简体中文](README.zh-CN.md)

Zero-framework **Qwen4-35B-A3B** inference engine for Apple Silicon — raw **Metal 4.1**, C++20/ObjC++, and a `std`-only Rust HTTP/SSE server (no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp). Supports **Full BF16** (105.5 GiB) and **4-bit** (46.6 GiB) `.sfpack` weights, 5-layer **DFlash2** + **Copy/SAM** speculative decoding, **Radix GDN+QSA** prefix cache, and **64 concurrent slots** at **128K** context.

## Benchmarks vs oMLX 0.8.9 (M3 Ultra · 80 GPU · 512 GiB)

### 1. Full BF16 (`Qwen4-35B-A3B-Uncensored` + DFlash2)

29 hash-matched streaming HTTP requests on identical BF16 target + DFlash2 draft weights ([report](bench/BENCHMARK_BF16_VS_OMLX.md) · [JSON](bench/results/bf16_vs_omlx.json)).

| Workload | superfast | oMLX 0.8.9 | Speedup |
| --- | ---: | ---: | ---: |
| Story decode, tok/s | **76.27** | 73.33 | **1.04×** |
| Code rename decode, tok/s | **321.69** | 216.35 | **1.49×** |
| `C=1` sum / wall, tok/s | **100.18 / 96.85** | 86.76 / 83.09 | **1.15× / 1.17×** |
| `C=2` sum / wall, tok/s | **128.83 / 123.59** | 100.04 / 92.33 | **1.29× / 1.34×** |
| `C=4` sum / wall, tok/s | **168.23 / 166.11** | 149.24 / 130.41 | **1.13× / 1.27×** |
| `C=8` sum / wall, tok/s | **225.17 / 221.51** | 220.41 / 166.12 | **1.02× / 1.33×** |
| `C=16` sum / wall, tok/s | **401.50 / 397.34** | — *(max C=8)* | **2.39×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **443.43 / 442.54** | — *(max C=8)* | **2.66×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **677.55 / 674.79** | — *(max C=8)* | **4.06×** vs C=8 wall |
| Cold prefill `7.5k`, tok/s | **2,942.71** | 2,823.31 | **1.04×** |
| Cold prefill `29.3k`, tok/s | **2,949.01** | 2,765.18 | **1.07×** |
| `29.3k` Cold TTFT, ms | **9,926.88** | 10,601.34 | **1.07×** |
| `29.3k` Exact repeat TTFT, ms | **2.61** | 516.72 | **198.0×** |
| `29.3k` Changed question TTFT, ms | **151.12** | 682.14 | **4.51×** |
| `29.3k` Follow-up TTFT, ms | **89.70** | 447.58 | **4.99×** |

### 2. 4-bit (`Qwen4-35B-A3B-Unbound` + DFlash2)

Streaming HTTP vs archived `oMLX 0.8.9` ([report](bench/BENCHMARK_REPORT.md) · [swarm](bench/BENCHMARK_100X_REPORT.md) · [JSON](bench/results/vs_omlx_superfast-4bit-dflash2-tree.json)).

| Workload | superfast | oMLX (`dflash2`) | oMLX (`none`) | Speedup vs `dflash2` |
| --- | ---: | ---: | ---: | ---: |
| Story decode, tok/s | 127.30 | 143.50 | **153.00** | 0.89× |
| Code rename decode, tok/s | **580.40** | 394.00 | 150.60 | **1.47×** *(**3.85×** vs none)* |
| C++20 refactor decode, tok/s | **460.15** | — | — | — |
| `C=1` sum / wall, tok/s | 135.63 / 133.60 | **171.39 / 163.64** | 152.97 / 146.61 | 0.79× / 0.82× |
| `C=2` sum / wall, tok/s | **198.57 / 195.82** | 180.66 / 167.29 | **222.12 / 196.60** | **1.10× / 1.17×** |
| `C=4` sum / wall, tok/s | **322.38 / 319.19** | 303.64 / 275.27 | **323.44** / 295.04 | **1.06× / 1.16×** |
| `C=8` sum / wall, tok/s | **460.03 / 442.44** | 412.28 / 382.41 | 391.32 / 348.48 | **1.12× / 1.16×** |
| `C=16` sum / wall, tok/s | **557.41 / 552.51** | — *(max C=8)* | — | **1.44×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **632.37 / 621.88** | — *(max C=8)* | — | **1.63×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **876.75 / 868.77** | — *(max C=8)* | — | **2.27×** vs C=8 wall |
| Cold prefill `7.5k`, tok/s | **3,004.12** | 2,869.00 | — | **1.05×** |
| Cold prefill `29.3k`, tok/s | **2,925.97** | 2,834.10 | — | **1.03×** |
| `7.5k` Changed question TTFT, ms | **89.74** | 1,463.00 | — | **16.3×** |
| `29.3k` Exact repeat TTFT, ms | **2.06** | 515.00 | — | **250.0×** |
| `29.3k` Changed question TTFT, ms | **85.53** | 820.00 | — | **9.59×** |
| `29.3k` Follow-up TTFT, ms | **86.59** | 405.00 | — | **4.68×** |
| `61.3k` Exact repeat TTFT (`T=1`), ms | **2.00** | — | — | **11,100×** vs cold |
| **64 parallel agents** (`29.3k` shared prefix) | **961.99 gen tok/s** *(90,556 eff tok/s, 21.29 s)* | — | — | — |

## Quickstart

Requires macOS with Metal 4.1, Apple Clang (C++20), Cargo, and Python 3.10+.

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
    --host 127.0.0.1 --port 18080 --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 32
```

- **Endpoints:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (+ `/count_tokens`), `/v1/models`, `/tokenize`, `/detokenize`, `/metrics`, `/health`, `/cache/reset`.
- **Agents & Tools:** Bidirectional Qwen4 `<tool_call>` conversion across all 3 APIs; Claude Code nested `WebSearch` (`web_search_20250305`) via `ddgs` (`SF_WEBSEARCH_PYTHON`, disable with `OFFLINE=1`).

## Architecture

- **Single-`MTLBuffer` `mmap`:** `.sfpack` maps target weights, 5-layer DFlash2 drafter, and BPE tokenizer zero-copy; MSL 4.1 kernels cache to `MTLBinaryArchive`.
- **Kernels ([kernels/](kernels/)):** Vectorized GEMV (`M=1`), split-K SIMD matrix tiles (verify/small batch), 64×64 prefill tiles, GPU-compacted active MoE tiles overlapped with the shared expert, and chunk-parallel GatedDeltaNet + QSA FlashAttention.
- **Speculation ([src/sf_engine.mm](src/sf_engine.mm)):** 5-layer 8-token DFlash2 block drafter tapping learned attention inputs at layers `{20, 24, 28, 32, 36}`, combined with zero-overhead Copy & Skeleton-SAM drafters, confidence-gated verify depth, coupled Philox Gumbel sampling, and a single 30-layer GDN commit dispatch.
- **Radix Cache ([include/sf_state.hpp](include/sf_state.hpp)):** 64-token QSA pages + GDN/conv snapshots + pre-suffix checkpoints + 4 KiB final mixer vectors (~2 ms exact replay TTFT).

## Reproduce Benchmarks

```sh
# Paired Full BF16 HTTP (run sequentially against oMLX and superfast with matching --tag)
tag="bf16-$(date +%s)"
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-uncensored-bf16 --out bench/results_raw/omlx.json
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-superfast-bf16 --extended --metrics --out bench/results_raw/superfast.json

# 4-bit direct C ABI + 64-agent swarm
bin/sf-bench --model models/qwen4-unbound-4bit-dflash2.sfpack --spec-mode dflash2-tree --decode-tokens 128
python3 -B bench/bench_100x_suite.py --launch
```
