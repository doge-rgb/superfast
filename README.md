# superfast

**English** | [简体中文](README.zh-CN.md)

Zero-framework **Qwen4-35B-A3B** GPU inference engine for Apple Silicon — written directly on **Metal 4.1**, C++20/ObjC++, and a `std`-only Rust HTTP/SSE server (no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp). Built for **Full BF16** (`105.5 GiB`, runtime bit-exact lossless 12-bit exponent packing `LL12`) at the model's native **1M (`1,048,576`-token)** context window, with fused **MTP + 5-layer DFlash2** (`L=8/16`, top-32 tree) + **Copy/SAM** speculative decoding, **64-token CoW Radix GDN+QSA** prefix caching, and **64 concurrent slots** *(4-bit `.sfpack` weights are also supported)*.

## M5 Max · 40 GPU cores · 128 GiB

The compact BF16 target uses a 52.35 GiB pack with lossless routed experts and an external, memory-mapped PLE table. With native MTP and a 524,288-token KV pool, superfast delivered **106.28 tok/s** on the Chinese C8 batch versus **60.40 tok/s** for oMLX 0.8.5 with MTP. With speculation disabled, oMLX led **141.29 to 113.89 tok/s** on the same batch. Cold prefill and cache hits differed sharply. Greedy text also varied across modes.

[Setup and verification](docs/m5-max-128g.md) · [M5 Max results, raw data and limitations](bench/BENCHMARK_M5_MAX_128G.md) (Chinese)

## Full BF16 @ 1M Context vs oMLX 0.8.9 (M3 Ultra · 80 GPU · 512 GiB)

Paired streaming HTTP benchmark at **1M (`1,048,576`)** max context on identical `Qwen4-35B-A3B-Uncensored` BF16 target bytes and `DFlash2` draft weights across 29 SHA-256-matched requests plus `146.6k`-token ultra-long context tests ([report](bench/BENCHMARK_BF16_VS_OMLX.md) · [JSON](bench/results/bf16_vs_omlx.json)).

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **10.0** | 41.0 | **4.10×** |
| Story decode (`C=1`), tok/s | **113.08** *(direct **112.4 / 143.5**)* | 74.09 | **1.53×** |
| Story cached repeat TTFT, ms | **2.45** | 77.22 | **31.5×** |
| Code rename decode (`C=1`), tok/s | **845.26** *(direct **841.7 / 728.9**)* | 229.61 | **3.68×** |
| C++20 refactor / New Python (`C=1` / `C=2`), tok/s | **474.6 / 631.1** · **172.5 / 233.3** | — | — |
| `C=1` sum / wall, tok/s | **140.86 / 134.20** | 88.79 / 86.45 | **1.59× / 1.55×** |
| `C=2` sum / wall, tok/s | **158.45 / 148.42** | 110.31 / 99.18 | **1.44× / 1.50×** |
| `C=4` sum / wall, tok/s | **179.92 / 177.08** | 150.49 / 130.70 | **1.20× / 1.35×** |
| `C=8` sum / wall, tok/s | **233.96 / 229.82** | 226.90 / 175.47 | **1.03× / 1.31×** |
| `C=16` sum / wall, tok/s | **420.74 / 419.74** | — *(max C=8)* | **2.39×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **711.35 / 709.52** | — *(max C=8)* | **4.04×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **685.94 / 683.57** | — *(max C=8)* | **3.90×** vs C=8 wall |
| Cold prefill `7.5k` / `29.3k`, tok/s | **2,921.02 / 2,930.93** | 2,804.79 / 2,788.73 | **1.04× / 1.05×** |
| `7.5k` Changed question TTFT, ms | **148.37** | 1,504.37 | **10.1×** |
| `29.3k` Cold TTFT, ms | **9,987.15** | 10,629.86 | **1.06×** |
| `29.3k` Exact repeat TTFT, ms | **2.81** | 456.97 | **162.6×** |
| `29.3k` Changed question TTFT, ms | **145.56** | 927.32 | **6.37×** |
| `29.3k` Follow-up TTFT, ms | **88.95** | 445.67 | **5.01×** |
| `146.6k` Cold prefill, tok/s | 2,276.67 | **2,615.47** | 0.87× |
| `146.6k` Changed question TTFT, ms | **184.10** *(146,560 cached)* | 3,338.57 *(143,360 cached)* | **18.1×** |
| `146.6k` Exact repeat TTFT, ms | **15.02** *(146,642 cached)* | 1,218.05 *(146,637 cached)* | **81.1×** |

## Key Optimizations over oMLX

1. **Zero-Framework Metal 4.1 & Bit-Exact Lossless `LL12` BF16 (`1.53×–1.59×` faster `C=1` prose/general decode)**
   Bypasses Python/MLX graph construction and per-op dispatch overhead. At startup on 512 GiB hosts, bandwidth-bound BF16 weights pack on GPU into **100% bit-exact lossless 12-bit exponent planes (`LL12`, 0 ULP error)**, cutting DRAM traffic by **25%** across multi-row fused Hyper-Connections (`HC`), 4-way Split-K projections (`M ≤ 48`), fused BF16 router + indirect/tiled `LL12` MoE, and a 3,880-TG zero-logits-write LM head.
2. **Fused `MTP + DFlash2` Probability Tree + Substitution Copy/SAM (`3.68×` faster code editing, `845.26 tok/s`)**
   Unifies Qwen4's native 1-layer BF16 **MTP** head (`H_39` + anchor) with the 5-layer **DFlash2** block-diffusion drafter (`L=8/16`, `{20, 24, 28, 32, 36}` taps, hierarchical top-32 coupled Gumbel tree) and an O(1) learned edit-substitution **Copy / Skeleton SAM** drafter under a cost-calibrated `E[tok]/ms` planner (**2.05 tok/step** on prose, **34.11 tok/step** on code edits).
3. **64-Token CoW Radix GDN+QSA Prefix Cache (`6.4×–18.1×` faster multi-turn TTFT, `81×–163×` faster exact replay)**
   Checkpoints recurrent GatedDeltaNet states, short/dilated conv rings, 4 KiB final mixer vectors, and 64-token Copy-on-Write QSA + MTP KV pages at fine boundaries—eliminating oMLX's multi-thousand-token tail re-prefills (`146.6k` changed-question TTFT drops from **3,338.57 ms** to **184.10 ms**).
4. **Single-`MTLBuffer` Zero-Copy `.sfpack` & 64-Slot 1M Continuous Batching (`4.04×` higher peak throughput, `4.1×` faster startup)**
   Maps target weights, MTP, DFlash2, and BPE tokenizer in one `mmap` (`~10 s` ready vs `41 s` on oMLX) and scales continuous batching across **64 concurrent slots** up to **711.35 tok/s** (`4.04×` oMLX's `C=8` wall ceiling) over a native **1M (`1,048,576`)** paged KV pool (~25.4 GiB across Qwen4's 10+1 sparse-indexed QSA layers).

## Quickstart

Requires macOS with Metal 4.1, Apple Clang (C++20), Cargo, and Python 3.10+.

```sh
# 1. Repack BF16 target + DFlash2 weights into a single zero-copy .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent \
    --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. Build & run unit/mock checks (links only macOS system frameworks)
make all cli && bin/superfast-serve --mock-test && make test

# 3. Serve at native 1M context (OpenAI Chat/Responses + Anthropic Messages)
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --max-model-len 1048576 \
    --spec-mode dflash2-tree --max-verify-rows 48
```

- **Endpoints:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (+ `/count_tokens`, full 5-level `output_config.effort` & `adaptive` thinking), `/v1/models`, `/tokenize`, `/detokenize`, `/metrics`, `/health`, `/cache/reset`.
- **Agents & Tools:** Bidirectional Qwen4 `<tool_call>` conversion across all 3 APIs; Claude Code nested `WebSearch` (`web_search_20250305`) via `ddgs` (`SF_WEBSEARCH_PYTHON`, disable with `OFFLINE=1`).

## Reproduce Benchmarks

```sh
make test-kernels && make test-verify
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:8004 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m --extended --metrics --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
```
