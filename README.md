# superfast

**English** | [简体中文](README.zh-CN.md)

Native Apple Silicon **Qwen4-35B-A3B** inference engine built directly on **Metal 4.1**, C++20/ObjC++, and a zero-dependency (`std`-only) Rust HTTP/SSE server—no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp. Runs **Full BF16** (`105.5 GiB`, runtime bit-exact lossless 12-bit exponent packing `LL12`) across a native **1M (`1,048,576`-token)** context window with fused **MTP + 5-layer DFlash2 + Copy/SAM** tree speculation, **64-token CoW Radix GDN+QSA** prefix caching, and **64 concurrent slots**.

## Full BF16 @ 1M Context vs oMLX 0.8.9 (M3 Ultra · 80 GPU · 512 GiB)

Paired streaming HTTP benchmark at **1M (`1,048,576`)** max context on identical `Qwen4-35B-A3B-Uncensored` BF16 target weights and `DFlash2` draft weights across 29 SHA-256-matched requests plus `146.6k`-token long-context tests ([Report](bench/BENCHMARK_BF16_VS_OMLX.md) · [JSON](bench/results/bf16_vs_omlx.json)).

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **10.0** | 41.0 | **4.10×** |
| Story (`C=1`) E2E / decode, tok/s | **114.59 / 116.36** | 72.77 / 74.09 | **1.57× / 1.57×** |
| Story cached repeat TTFT, ms | **1.99** | 77.22 | **38.8×** |
| Code rename (`C=1`) cold / cached E2E, tok/s | **684.09 / 951.52** | 222.09 / 223.04 | **3.08× / 4.27×** |
| Code rename (`C=1`) decode, tok/s | **954.54** | 229.61 | **4.16×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **664.20 / 968.98** | — | — |
| New Python (`C=1` cold) E2E / decode, tok/s | **187.16 / 196.93** | — | — |
| `C=1` wall / sum, tok/s | **135.86 / 140.84** | 86.45 / 88.79 | **1.57× / 1.59×** |
| `C=2` wall / sum, tok/s | **147.43 / 168.43** | 99.18 / 110.31 | **1.49× / 1.53×** |
| `C=4` wall / sum, tok/s | **200.97 / 204.38** | 130.70 / 150.49 | **1.54× / 1.36×** |
| `C=8` wall / sum, tok/s | **279.11 / 282.11** | 175.47 / 226.90 | **1.59× / 1.24×** |
| `C=16` wall / sum, tok/s | **507.22 / 509.04** | — | **2.89×** vs oMLX `C=8` peak |
| `C=32` wall / sum, tok/s | **809.81 / 811.19** | — | **4.62×** vs oMLX `C=8` peak |
| `C=64` wall / sum, tok/s | **907.71 / 907.82** | — | **5.17×** vs oMLX `C=8` peak |
| Cold prefill `7.5k` / `29.3k`, tok/s | **3,103.62 / 3,030.41** | 2,804.79 / 2,788.73 | **1.11× / 1.09×** |
| `7.5k` changed question TTFT, ms / E2E, tok/s | **111.01 / 88.89** | 1,504.37 / 16.18 | **13.6× / 5.49×** |
| `29.3k` cold TTFT, ms | **9,680.90** | 10,629.86 | **1.10×** |
| `29.3k` exact repeat TTFT, ms / E2E, tok/s | **2.30 / 115.51** | 456.97 / 39.14 | **198.7× / 2.95×** |
| `29.3k` changed question TTFT, ms / E2E, tok/s | **115.55 / 77.32** | 927.32 / 22.77 | **8.03× / 3.40×** |
| `29.3k` follow-up TTFT, ms / E2E, tok/s | **75.94 / 88.79** | 445.67 / 37.23 | **5.87× / 2.38×** |
| `146.6k` cold prefill, tok/s | 2,476.11 | **2,615.47** | 0.95× |
| `146.6k` changed question TTFT, ms / E2E, tok/s | **139.98 / 59.15** | 3,338.57 / 15.17 | **23.9× / 3.90×** |
| `146.6k` exact repeat TTFT, ms / E2E, tok/s | **15.31 / 44.97** | 1,218.05 / 28.15 | **79.6× / 1.60×** |

## Core Optimizations over oMLX

1. **Zero-Framework Metal 4.1 & Bit-Exact `LL12` BF16 (`1.57×–1.59×` faster `C=1` prose/general E2E, `1.11×` faster prefill)**
   Eliminates Python/MLX graph dispatch overhead. Packs bandwidth-bound BF16 projections, MTP, and routed/shared MoE weights into **0-ULP lossless 12-bit exponent planes (`LL12`, `-25%` DRAM traffic)**, paired with fused 80-sublayer Hyper-Connections (`HC` injection + down + SiLU + stream-mix), single-pass `< 4096` packed `32×64` BF16 prefill, 8-row `simdgroup_matrix` fused shared+routed MoE tiles, and a zero-logits-write LM head.
2. **Hybrid `MTP + DFlash2 + Copy/SAM` Tree Speculation (`4.27×` faster code-edit E2E at `951.52 tok/s`, `664.20 tok/s` C++20 refactor E2E)**
   Combines Qwen4's 1-layer BF16 **MTP** head, 5-layer **DFlash2** top-32 coupled-Gumbel tree, and target-verified identifier-substitution **Copy/SAM** drafting under a confidence-gated `E[tok]/ms` planner (**2.05 tok/step** on prose, **39.2–42.6 tok/step** on code edits), with full 1M sparse QSA + GDN branch verification and overlapped async `C=1` SSE emission + next-step drafting.
3. **64-Token CoW Radix GDN+QSA Prefix Cache (`8.0×–23.9×` faster changed-question TTFT, `3.4×–5.5×` higher multi-turn E2E, `198.7×` faster repeat TTFT)**
   Snapshots recurrent GatedDeltaNet states, conv rings, 4 KiB final mixer vectors, and 64-token Copy-on-Write QSA + MTP KV pages, cutting `146.6k` changed-question TTFT from **3,338.57 ms** to **139.98 ms**.
4. **Single-`MTLBuffer` Zero-Copy `.sfpack` & 64-Slot 1M Continuous Batching (`5.17×` oMLX peak throughput at `907.71 tok/s`, `4.10×` faster startup)**
   Maps target weights, MTP, DFlash2, and BPE vocabulary in one `mmap` (**10 s** cold startup vs **41 s**) and scales continuous batching across **64 slots** over a **1M (`1,048,576`)** paged KV pool (~25.4 GiB across 10+1 sparse-indexed QSA layers), while also supporting 4-bit `.sfpack` packs.

## Quickstart

Requires macOS with Metal 4.1, Apple Clang (C++20), Cargo, and Python 3.10+.

```sh
# 1. Pack Full BF16 target + DFlash2 weights into a single zero-copy .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent \
    --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. Build & run kernel, verification, LL12, engine, and mock checks
make -j8 all cli && make test test-kernels test-verify test-ll12 && ./bin/superfast-serve --mock-test

# 3. Serve at native 1M context (OpenAI Chat/Responses + Anthropic Messages)
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --max-model-len 1048576 \
    --kv-pool-tokens 1048576 --spec-mode dflash2-tree --max-verify-rows 48
```

- **Endpoints:** `/v1/chat/completions`, `/v1/responses`, `/v1/messages` (`/count_tokens`, 5-level `output_config.effort`, `adaptive` thinking), `/v1/models`, `/tokenize`, `/detokenize`, `/metrics`, `/health`, `/cache/reset`.
- **Tools & Search:** Bidirectional Qwen4 `<tool_call>` translation across OpenAI and Anthropic protocols, plus built-in `web_search_20250305` (`ddgs` via `SF_WEBSEARCH_PYTHON`, disable with `OFFLINE=1`).

## Reproduce Benchmarks

```sh
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:8004 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m-20261227 --extended --metrics --extra-code \
    --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --full-context --output bench/results/paired_c12.json
```
