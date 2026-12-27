# superfast

**English** | [简体中文](README.zh-CN.md)

Native Apple Silicon **Qwen4-35B-A3B** GPU inference engine built directly on **Metal 4.1**, C++20/ObjC++, and a zero-dependency (`std`-only) Rust HTTP/SSE server—no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp. Runs **Full BF16** (`105.5 GiB`, runtime bit-exact lossless 12-bit exponent packing `LL12`) across a native **1M (`1,048,576`-token)** context window with fused **MTP + 5-layer DFlash2 + Copy/SAM** tree speculation, **64-token CoW Radix GDN+QSA** prefix caching, and **64 concurrent slots**.

## Full BF16 @ 1M Context vs oMLX 0.8.9 (M3 Ultra · 80 GPU · 512 GiB)

Paired streaming HTTP benchmark at **1M (`1,048,576`)** max context on identical `Qwen4-35B-A3B-Uncensored` BF16 target weights and `DFlash2` draft weights across SHA-256-matched requests up to `146.6k` tokens and `C=64` concurrency ([Report](bench/BENCHMARK_BF16_VS_OMLX.md) · [JSON](bench/results/bf16_vs_omlx.json)).

### 1. Time to First Token — TTFT (ms, lower is faster)

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Story (`C=1`) cold / cached repeat, ms | **62.81 / 1.99** | 78.39 / 77.22 | **1.25× / 38.8×** |
| New Python (`C=1`) / C++20 refactor (`C=1` cold), ms | **72.85 / 186.62** | 80.97 / 303.02 | **1.11× / 1.62×** |
| Code rename (`C=1`) cached repeat, ms | **2.00** | 86.88 | **43.4×** |
| `7.5k` cold / changed question, ms | **2,441.67 / 111.01** | 2,701.80 / 1,504.37 | **1.11× / 13.6×** |
| `29.3k` cold / changed question, ms | **9,680.90 / 115.55** | 10,629.86 / 927.32 | **1.10× / 8.03×** |
| `29.3k` multi-turn follow-up / exact repeat, ms | **75.94 / 2.30** | 445.67 / 456.97 | **5.87× / 198.9×** |
| `146.6k` changed question / exact repeat, ms | **139.98 / 15.31** | 3,338.57 / 1,218.05 | **23.9× / 79.6×** |
| `C=8` / `C=16` / `C=32` batch mean TTFT, ms | **91.02 / 12.62 / 25.27** | 526.20 / 5,639.60 / 16,638.47 | **5.78× / 447× / 658×** |
| `C=64` batch mean TTFT, ms | **46.73** | Failed (queue full > 40) | **64/64 served vs 30 rejected** |

### 2. Single-Stream End-to-End Token Speed — `C=1` E2E (tok/s, higher is faster)

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Code rename (`C=1`) cached E2E / decode, tok/s | **951.52 / 953.04** | 223.04 / 230.17 | **4.27× / 4.14×** |
| Code rename (`C=1`) cold E2E / decode, tok/s | **684.09 / 956.04** | 222.09 / 229.06 | **3.08× / 4.17×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **664.20 / 968.98** | 169.22 / 194.23 | **3.93× / 4.99×** |
| New Python (`C=1`) E2E / decode, tok/s | **187.16 / 196.93** | 92.19 / 94.60 | **2.03× / 2.08×** |
| General (`C=1`) E2E / decode, tok/s | **135.86 / 140.84** | 86.45 / 88.79 | **1.57× / 1.59×** |
| Story (`C=1`) E2E / decode, tok/s | **114.59 / 116.36** | 72.77 / 74.09 | **1.57× / 1.57×** |
| `7.5k` / `29.3k` changed-question E2E, tok/s | **88.89 / 77.32** | 16.18 / 22.77 | **5.49× / 3.40×** |
| `29.3k` follow-up / exact-repeat E2E, tok/s | **88.79 / 115.51** | 37.23 / 39.14 | **2.38× / 2.95×** |
| `146.6k` changed-question / exact-repeat E2E, tok/s | **59.15 / 44.97** | 15.17 / 28.15 | **3.90× / 1.60×** |

### 3. Multi-Stream Concurrent End-to-End Speed — `C=2..64` Wall E2E (tok/s)

| Concurrency | superfast (1M) E2E | oMLX 0.8.9 (1M) E2E | Speedup |
| --- | ---: | ---: | ---: |
| `C=2` concurrent E2E, tok/s | **147.43** | 99.18 | **1.49×** |
| `C=4` concurrent E2E, tok/s | **200.97** | 130.70 | **1.54×** |
| `C=8` concurrent E2E, tok/s | **279.11** | 175.47 | **1.59×** |
| `C=16` concurrent E2E, tok/s | **507.22** | 182.70 | **2.78×** |
| `C=32` concurrent E2E, tok/s | **809.81** | 180.52 | **4.49×** |
| `C=64` concurrent E2E, tok/s | **907.71** | Failed (queue full > 40) | **4.97×** vs oMLX `182.70` peak |

### 4. Cold Startup & Long-Context Cold Prefill

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **10.0** | 41.0 | **4.10×** |
| Cold prefill `7.5k` / `29.3k` / `146.6k`, tok/s | **3,103.62 / 3,030.41 / 2,476.11** | 2,804.79 / 2,788.73 / 2,615.47 | **1.11× / 1.09× / 0.95×** |

## Core Optimizations over oMLX

1. **Zero-Framework Metal 4.1 & Bit-Exact `LL12` BF16 (`1.57×–2.03×` faster `C=1` prose/general/code E2E, `1.11×` faster prefill)**
   Eliminates Python/MLX graph dispatch overhead. Packs bandwidth-bound BF16 projections, MTP, and routed/shared MoE weights into **0-ULP lossless 12-bit exponent planes (`LL12`, `-25%` DRAM traffic)**, paired with fused 80-sublayer Hyper-Connections (`HC` injection + down + SiLU + stream-mix), single-pass `< 4096` packed `32×64` BF16 prefill, 8-row `simdgroup_matrix` fused shared+routed MoE tiles, and a GPU top-K shortlist + zero-logits-write LM head.
2. **Hybrid `MTP + DFlash2 + Copy/SAM` Tree Speculation (`3.93×–4.27×` faster code-refactor/edit E2E up to `951.52 tok/s`)**
   Combines Qwen4's 1-layer BF16 **MTP** head, 5-layer **DFlash2** top-32 coupled-Gumbel tree, and target-verified identifier-substitution **Copy/SAM** drafting under a confidence-gated `E[tok]/ms` planner (**2.05 tok/step** on prose, **39.2–42.6 tok/step** on code edits), with full 1M sparse QSA + GDN branch verification and overlapped async `C=1` SSE emission + next-step drafting.
3. **64-Token CoW Radix GDN+QSA Prefix Cache (`8.0×–23.9×` faster changed-question TTFT, `3.4×–5.5×` higher multi-turn E2E, `198.9×` faster repeat TTFT)**
   Snapshots recurrent GatedDeltaNet states, conv rings, 4 KiB final mixer vectors, and 64-token Copy-on-Write QSA + MTP KV pages, cutting `146.6k` changed-question TTFT from **3,338.57 ms** to **139.98 ms**.
4. **Single-`MTLBuffer` Zero-Copy `.sfpack` & 64-Slot 1M Continuous Batching (`4.97×` oMLX peak E2E at `907.71 tok/s`, `447×–658×` lower `C=16..32` TTFT)**
   Maps target weights, MTP, DFlash2, and BPE vocabulary in one `mmap` (**10 s** cold startup vs **41 s**) and runs all **64 concurrent slots** simultaneously over a **1M (`1,048,576`)** paged KV pool (~25.4 GiB across 10+1 sparse-indexed QSA layers) without oMLX's 8-slot queueing bottleneck or `> 40` queue-overflow errors, while also supporting 4-bit `.sfpack` packs.

## Quickstart

Requires macOS with Metal 4.1, Apple Clang (C++20), Cargo, and Python 3.10+.

```sh
# 1. Pack Full BF16 target + DFlash2 weights into a single zero-copy .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent \
    --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. Build & run kernel, verification, LL12, engine, Rust, and mock checks
make -j8 all cli && make test test-kernels test-verify test-ll12 && ./bin/superfast-serve --mock-test

# 3. Serve at native 1M context (OpenAI Chat/Responses + Anthropic Messages)
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --max-model-len 1048576 \
    --kv-pool-tokens 1048576 --spec-mode dflash2-tree --max-verify-rows 48
```

- **Endpoints:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (`/count_tokens`, 5-level `output_config.effort` mapped to native Qwen4 `off / low / high / xhigh`, `adaptive` thinking), `/v1/models`, `/tokenize`, `/detokenize`, `/metrics`, `/health`, `/cache/reset`.
- **Sampling:** Defaults to `temperature=0.6` (`--default-temperature`), with `top_k=20` and `top_p=0.95` when omitted at positive temperatures (`top_k=0` or `-1` disables top-K, `top_p=1` disables nucleus, `temperature=0` runs greedy).
- **Tools & Search:** Schema-aware Qwen4 `<tool_call>` translation across OpenAI and Anthropic protocols, plus built-in `web_search_20250305` (`ddgs` via `SF_WEBSEARCH_PYTHON`, disable with `OFFLINE=1`).

## Reproduce Benchmarks

```sh
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:8004 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m-20261227 --extended --metrics --extra-code \
    --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --full-context --output bench/results/paired_c12.json
```
