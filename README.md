# superfast

**English** | [简体中文](README.zh-CN.md)

Zero-framework **Qwen4-35B-A3B** GPU inference engine for Apple Silicon — raw **Metal 4.1**, C++20/ObjC++, and a `std`-only Rust HTTP/SSE server (no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp). Supports **Full BF16** (105.5 GiB) and **4-bit** (46.6 GiB) `.sfpack` zero-copy weights, 5-layer **DFlash2** (`L=8/16`) + **Substitution Copy/SAM** speculative decoding, **Radix GDN+QSA** prefix cache, and **64 concurrent slots** at **128K** context.

## Benchmarks vs oMLX 0.8.9 (M3 Ultra · 80 GPU · 512 GiB)

### 1. Full BF16 (`Qwen4-35B-A3B-Uncensored` + DFlash2)

29 hash-matched streaming HTTP requests on identical BF16 target + DFlash2 draft weights ([report](bench/BENCHMARK_BF16_VS_OMLX.md) · [JSON](bench/results/bf16_vs_omlx.json)).

| Workload | superfast | oMLX 0.8.9 | Speedup |
| --- | ---: | ---: | ---: |
| Story decode (`C=1`), tok/s | **88.29** | 73.33 | **1.20×** |
| Code rename decode (`C=1` / `C=2`), tok/s | **705.89** *(direct **710.8 / 731.0**)* | 216.35 | **3.26×** |
| C++20 refactor decode (`C=1` / `C=2`), tok/s | **409.54 / 623.28** | — | — |
| New Python decode (`C=1` / `C=2`), tok/s | **159.99 / 232.89** | — | — |
| `C=1` sum / wall, tok/s | **110.37 / 106.32** | 86.76 / 83.09 | **1.27× / 1.28×** |
| `C=2` sum / wall, tok/s | **146.33 / 122.49** | 100.04 / 92.33 | **1.46× / 1.33×** |
| `C=4` sum / wall, tok/s | **173.08 / 170.45** | 149.24 / 130.41 | **1.16× / 1.31×** |
| `C=8` sum / wall, tok/s | **233.51 / 228.29** | 220.41 / 166.12 | **1.06× / 1.37×** |
| `C=16` sum / wall, tok/s | **416.75 / 415.75** | — *(max C=8)* | **2.50×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **707.19 / 705.44** | — *(max C=8)* | **4.25×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **683.13 / 680.75** | — *(max C=8)* | **4.10×** vs C=8 wall |
| Cold prefill `7.5k`, tok/s | **2,954.63** | 2,823.31 | **1.05×** |
| Cold prefill `29.3k`, tok/s | **2,960.88** | 2,765.18 | **1.07×** |
| `29.3k` Cold TTFT, ms | **9,891.45** | 10,601.34 | **1.07×** |
| `29.3k` Exact repeat TTFT, ms | **2.75** | 516.72 | **188.2×** |
| `29.3k` Changed question TTFT, ms | **144.28** | 876.67 | **6.08×** |
| `29.3k` Follow-up TTFT, ms | **91.15** | 447.58 | **4.91×** |

### 2. 4-bit (`Qwen4-35B-A3B-Unbound` + DFlash2)

Streaming HTTP & direct decode vs `oMLX 0.8.9` ([report](bench/BENCHMARK_REPORT.md) · [swarm](bench/BENCHMARK_100X_REPORT.md) · [JSON](bench/results/vs_omlx_4bit.json)).

| Workload | superfast | oMLX (`dflash2`) | oMLX (`none`) | Speedup vs `dflash2` |
| --- | ---: | ---: | ---: | ---: |
| Story decode (`C=1`), tok/s | 143.34 *(direct **145.52**)* | 143.50 | **153.00** | 1.00× |
| Code rename decode (`C=1` / `C=2`), tok/s | **987.79** *(direct **996.9 / 998.9**)* | 394.00 | 150.60 | **2.51×** *(**6.56×** vs none)* |
| C++20 refactor decode (`C=1` / `C=2`), tok/s | **625.66 / 886.82** | — | — | — |
| New Python decode (`C=1` / `C=2`), tok/s | **215.53 / 320.52** | — | — | — |
| `C=1` (`T=1`) sum / wall, tok/s | **174.08 / 170.55** | 171.39 / 163.64 | 152.97 / 146.61 | **1.02× / 1.04×** |
| `C=2` (`T=1`) sum / wall, tok/s | **243.22** / 196.05 | 180.66 / 167.29 | 222.12 / **196.60** | **1.35× / 1.17×** |
| `C=4` (`T=1`) sum / wall, tok/s | **338.06 / 333.73** | 303.64 / 275.27 | 323.44 / 295.04 | **1.11× / 1.21×** |
| `C=8` (`T=1`) sum / wall, tok/s | **476.78 / 467.69** | 412.28 / 382.41 | 391.32 / 348.48 | **1.16× / 1.22×** |
| `C=16` (`T=1`) sum / wall, tok/s | **599.26 / 591.44** | — *(max C=8)* | — | **1.55×** vs C=8 wall |
| `C=32` (`T=1`) sum / wall, tok/s | **782.89 / 771.03** | — *(max C=8)* | — | **2.02×** vs C=8 wall |
| `C=64` (`T=1`) sum / wall, tok/s | **847.57 / 839.04** | — *(max C=8)* | — | **2.19×** vs C=8 wall |
| Cold prefill `7.5k`, tok/s | **3,011.79** | 2,869.00 | — | **1.05×** |
| Cold prefill `29.3k`, tok/s | **2,938.34** | 2,834.10 | — | **1.04×** |
| `7.5k` Changed question TTFT, ms | **81.74** | 1,463.00 | — | **17.9×** |
| `29.3k` Exact repeat TTFT, ms | **2.13** | 515.00 | — | **241.8×** |
| `29.3k` Changed question TTFT, ms | **74.96** | 820.00 | — | **10.9×** |
| `29.3k` Follow-up TTFT, ms | **57.01** | 405.00 | — | **7.10×** |
| **64 parallel agents** (`29.3k` shared prefix) | **952.61 gen tok/s** *(21.50 s)* | — | — | — |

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
    --host 127.0.0.1 --port 18080 --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 48
```

- **Endpoints:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (+ `/count_tokens`), `/v1/models`, `/tokenize`, `/detokenize`, `/metrics`, `/health`, `/cache/reset`.
- **Agents & Tools:** Bidirectional Qwen4 `<tool_call>` conversion across all 3 APIs; Claude Code nested `WebSearch` (`web_search_20250305`) via `ddgs` (`SF_WEBSEARCH_PYTHON`, disable with `OFFLINE=1`).

## Architecture

- **Single-`MTLBuffer` `mmap`:** `.sfpack` maps target weights, 5-layer DFlash2 drafter, and BPE tokenizer zero-copy; MSL 4.1 kernels cache to `MTLBinaryArchive`.
- **Kernels ([kernels/](kernels/)):** Serial encoder for `M ≤ 12`, Wide Split-K SIMD matrix tiles for `M = 17–48`, 64×64 prefill tiles, unique-expert / grouped MoE overlapped with the shared expert, and dual-chain tiled GatedDeltaNet + QSA FlashAttention.
- **Speculation ([src/sf_engine.mm](src/sf_engine.mm)):** Joint `C=1/C=2` `E[tok]/ms` planner selecting between direct decode, 5-layer `L=8/16` DFlash2 (tapping layers `{20, 24, 28, 32, 36}` with Q4 draft head & coupled Philox Gumbel probability trees), and learned edit-substitution Copy/SAM continuations (`up to 48 rows`).
- **Radix Cache ([include/sf_state.hpp](include/sf_state.hpp)):** 64-token QSA pages + GDN/conv snapshots + pre-suffix checkpoints + 4 KiB final mixer vectors (~2 ms exact replay TTFT).

## Reproduce Benchmarks

```sh
make test-kernels && make test-verify
python3 -B bench/paired_c12.py --pack 4bit --output bench/results/c12_4bit.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
python3 -B bench/run_vs_omlx.py --launch --local-suite --max-verify-rows 48
python3 -B bench/bench_100x_suite.py --launch --max-verify-rows 48 --concurrency 1,2,4,8,16,32,64
```
