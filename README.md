# superfast

**English** | [简体中文](README.zh-CN.md)

Zero-framework **Qwen4-35B-A3B** native GPU inference engine for Apple Silicon — written directly on **Metal 4.1**, C++20/ObjC++, and a `std`-only Rust HTTP/SSE server (no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp).

This branch builds the lossless `SFPACK02` architecture specifically for **128 GiB Unified Memory Macs (Apple M5 Max · 40-core GPU)**: by encoding all **40 layers of Routed MoE weights offline into bit-exact row-major `LL12`** (`60 GiB → 45.48 GiB`, `0-bit` mismatch) and reading the **`38.15 GiB` PLE n-gram table on demand via read-only CPU `mmap`**, the entire Full BF16 target fits inside a single **`52.35 GiB` zero-copy `MTLBuffer`** (staying safely under M5 Max's `80.64 GiB` single-buffer hardware limit) with full **1M (`1,048,576`-token)** logical context, **MTP + 5-layer DFlash2 + Copy/SAM** speculative decoding, and **64-token CoW Radix GDN+QSA** prefix caching.

---

## Full BF16 Benchmark vs oMLX 0.8.5 (M5 Max · 40-core GPU · 128 GiB)

📄 **Prompts & Benchmark Files**: [Full Single/Multi-Stream Prompts](bench/PROMPTS_M5_HORIZONTAL.md) · [Portable Prompt Fixture JSON](tests/golden/m5_horizontal_prompts.json) · [Zero-Dependency Benchmark Client](bench/paired_m5.py) · [Full Benchmark Report](bench/BENCHMARK_M5_MAX_128G.md) · [Paired Summary JSON](bench/results/m5_max_128g_paired_summary.json) · [Raw Runs](bench/results/m5_max_128g/)

Measured sequentially on the same **M5 Max (40-core GPU · 128 GiB)** running identical `OpenUncensored/Qwen4-35B-A3B-Uncensored` Full BF16 weights (thinking disabled, greedy decoding, streaming HTTP):

- **Single-stream (`C=1`) throughput & TTFT**: Chinese/English Q&A reaches **`54.0 tok/s` E2E** vs `27.0–27.2 tok/s` on oMLX (**`1.98×–2.00×` faster**) with **`186.9–242.2 ms` TTFT** (**`1.85×–2.39×` faster**); `Story` decode hits **`53.39 tok/s`** (**`2.71×` faster**); `Code Rename` decode reaches **`218.44 tok/s`** vs `48.73 tok/s` (**`4.48×` faster**).
- **Multi-stream (`C=2..16`) throughput & TTFT**: 8-way Chinese batch E2E hits **`107.42 tok/s`** vs `60.40 tok/s` (**`1.78×` faster**) while cutting median TTFT from `2,053.7 ms` down to **`126.3 ms`** (**`16.26×` faster**), scaling further to **`130.38 tok/s` at `C=16`** (oMLX caps at `C=8`).
- **Long-context prefix cache & cold startup**: `29.3K / 127.5K` changed-question TTFT drops to **`294.3 / 325.3 ms`** (**`11.1× / 12.3×` faster**), and exact-repeat TTFT drops to **`4.31 / 3.67 ms`** (**`135× / 312×` faster**); cold startup to ready takes **`4.42 s`** vs `18.24 s` (**`4.13×` faster**). The sole trailing metric is uncached cold long-prompt prefill (`~800–975 tok/s` vs `~1,909–2,135 tok/s` on oMLX).

### 1. Single-Stream (`C=1`) TTFT and E2E / Decode Speed

| Single-Stream Workload (Output Tokens) | Metric | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | Speedup (MTP / DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese Q&A (400 tok) | TTFT, ms | 187.9 | **186.9** | 447.4 | **2.38× / 2.39×** |
| `llm/C1` Chinese Q&A (400 tok) | E2E (Decode), tok/s | 53.82 (55.08) | **54.00** (55.26) | 27.24 (28.03) | **1.98× / 1.98×** |
| `sf/C1` English Q&A (256 tok) | TTFT, ms | **242.2** | 262.4 | 448.2 | **1.85× / 1.71×** |
| `sf/C1` English Q&A (256 tok) | E2E (Decode), tok/s | **54.05** (56.74) | 53.72 (56.63) | 26.97 (28.22) | **2.00× / 1.99×** |
| `Story` Creative Writing (256 tok) | First TTFT, ms | **95.5** | 95.6 | 186.0 | **1.95× / 1.95×** |
| `Story` Creative Writing (256 tok) | E2E (Decode), tok/s | **52.99** (**53.39**) | 47.82 (48.50) | 19.48 (19.71) | **2.72× / 2.46×** |
| `Code Rename` Refactor (597 tok EOS) | First TTFT, ms | 1,299.0 | 1,263.5 | **630.7** | 0.49× / 0.50× |
| `Code Rename` Refactor (597 tok EOS) | E2E, tok/s | 172.84 | **181.80** | 46.66 | **3.70× / 3.90×** |
| `Code Rename` Refactor (597 tok EOS) | Decode, tok/s | 209.68 | **218.44** | 48.73 | **4.30× / 4.48×** |

### 2. Multi-Stream (`C=2 / 4 / 8 / 16`) Median TTFT and Batch E2E Speed

| Concurrent Workload (Output Tokens) | Metric | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | Speedup (MTP / DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese 2-way (2×400 tok) | Batch E2E (Σ Decode), tok/s | **71.65** (74.48) | 65.16 (74.48) | 35.17 (38.88) | **2.04× / 1.85×** |
| `llm/C2` Chinese 2-way | Median TTFT, ms | 111.1 | **106.2** | 960.8 | **8.65× / 9.05×** |
| `llm/C4` Chinese 4-way (4×400 tok) | Batch E2E (Σ Decode), tok/s | **87.87** (90.70) | 86.59 (89.36) | 53.78 (57.84) | **1.63× / 1.61×** |
| `llm/C4` Chinese 4-way | Median TTFT, ms | 111.7 | **110.4** | 1,659.4 | **14.85× / 15.03×** |
| `llm/C8` Chinese 8-way (8×400 tok) | Batch E2E (Σ Decode), tok/s | 107.27 (112.75) | **107.42** (112.54) | 60.40 (64.72) | **1.78× / 1.78×** |
| `llm/C8` Chinese 8-way | Median TTFT, ms | 207.7 | **126.3** | 2,053.7 | **9.89× / 16.26×** |
| `llm/C16` Chinese 16-way (16×400 tok, cold) | Batch E2E (Σ Decode), tok/s | — | **130.38** (137.16) | — *(max C=8)* | **2.16×** *(vs oMLX C=8)* |
| `llm/C16` Chinese 16-way | Median TTFT, ms | — | **758.8** | — *(max C=8)* | — |
| `sf/C2` Mixed CN/EN 2-way (2×256 tok) | Batch E2E (Σ Decode), tok/s | **67.89** (69.92) | 57.19 (66.26) | 34.73 (37.48) | **1.96× / 1.65×** |
| `sf/C2` Mixed CN/EN 2-way | Median TTFT, ms | **103.8** | 111.5 | 573.1 | **5.52× / 5.14×** |
| `sf/C4` Mixed CN/EN 4-way (4×256 tok) | Batch E2E (Σ Decode), tok/s | **88.68** (90.33) | 88.09 (89.77) | 61.29 (68.21) | **1.45× / 1.44×** |
| `sf/C4` Mixed CN/EN 4-way | Median TTFT, ms | **122.7** | 129.5 | 1,399.5 | **11.40× / 10.81×** |
| `sf/C8` Mixed CN/EN 8-way (8×256 tok) | Batch E2E (Σ Decode), tok/s | 101.64 (104.53) | **102.12** (105.10) | 85.38 (93.21) | **1.19× / 1.20×** |
| `sf/C8` Mixed CN/EN 8-way | Median TTFT, ms | **264.6** | 275.3 | 1,317.4 | **4.98× / 4.79×** |
| `sf/C16` Mixed CN/EN 16-way (16×256 tok, cold) | Batch E2E (Σ Decode), tok/s | — | **115.77** (123.56) | — *(max C=8)* | **1.36×** *(vs oMLX C=8)* |
| `sf/C16` Mixed CN/EN 16-way | Median TTFT, ms | — | **1,621.3** | — *(max C=8)* | — |

> **Metric Definitions**: **TTFT** measures end-to-end latency from request dispatch to the first non-empty streamed token; **E2E** divides total batch output tokens by wall-clock time from batch release until the final stream finishes (parentheses show summed pure decode rates between first and last deltas). **MTP** enables native MTP + Copy/SAM; **DFlash2** adds the 5-layer RadixArk BF16 drafter. For non-speculative baselines (`none` vs oMLX `MTP=0`), see the [full benchmark report](bench/BENCHMARK_M5_MAX_128G.md).

### 3. Long-Context Prefill / Prefix-Cache TTFT & System Footprint

| Long-Context / System Metric | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | Speedup (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `7.5K` Cold TTFT, ms (effective prefill tok/s) | 7,769.7 (974.9) | 7,984.2 (948.8) | **3,967.7** (**1,909.2**) | 0.51× / 0.50× |
| `29.3K` Cold TTFT, ms (effective prefill tok/s) | 31,456.4 (933.8) | 32,190.4 (912.5) | **13,756.0** (**2,135.3**) | 0.44× / 0.43× |
| `127.5K` Cold TTFT, ms (effective prefill tok/s) | — | 159,703.6 (798.4) | **62,170.8** (**2,051.0**) | — / 0.39× |
| `7.5K` Exact Repeat TTFT, ms | **3.91** | 5.51 | 327.30 | **83.8× / 59.4×** |
| `29.3K` Exact Repeat TTFT, ms | 4.33 | **4.31** | 582.65 | **134.4× / 135.2×** |
| `127.5K` Exact Repeat TTFT, ms (127,514 tok hit) | — | **3.67** | 1,146.59 | — / **312.3×** |
| `7.5K` Changed Question TTFT, ms | 403.86 | **368.14** | 4,150.90 *(0 tok reused)* | **10.3× / 11.3×** |
| `29.3K` Changed Question TTFT, ms | **294.31** | 325.58 | 3,253.93 | **11.1× / 10.0×** |
| `127.5K` Changed Question TTFT, ms (127,424 tok hit) | — | **325.30** | 3,996.53 | — / **12.3×** |
| `29.3K` Multi-Turn Follow-up TTFT, ms | **166.63** | 167.71 | 632.62 | **3.80× / 3.77×** |
| Cold Startup to `/health` 200, s | **4.42** | 4.45 | 18.24 | **4.13× / 4.10×** |
| Explicit Metal Buffers (512K / 1M KV pool), GiB | 76.61 / 89.33 | 77.35 / 90.07 | — | 0 BF16 fallbacks |

---

## Single-Stream & Concurrent Prompts for Cross-Laptop Benchmarks

To benchmark other Mac, Windows, or Linux laptops/workstations under identical prompts and timing definitions, all single-stream, concurrent, and long-context prompts are packaged alongside a zero-dependency (`stdlib`-only Python 3.10+) OpenAI streaming benchmark client:

| File Link | Contents |
| --- | --- |
| **[bench/PROMPTS_M5_HORIZONTAL.md](bench/PROMPTS_M5_HORIZONTAL.md)** | **Human-readable full prompt text**: `Story`, `Code Rename` with full source, CN/EN `C=1`, both `C=1..16` concurrent suites, and all long-context questions |
| **[tests/golden/m5_horizontal_prompts.json](tests/golden/m5_horizontal_prompts.json)** | **Portable JSON fixture**: 4 single-stream entries, 16 Chinese × 400-tok prompts, 16 mixed CN/EN × 256-tok prompts, long-context Q&A, and sampling settings |
| **[tests/golden/qwen4_bench_docs.json](tests/golden/qwen4_bench_docs.json)** | **Fixed long-context corpus slices**: deterministic document slices for `7.5K`, `29.3K`, and `127.5K` tests so prompt token counts match 100% across hosts |
| **[bench/paired_m5.py](bench/paired_m5.py)** | **Zero-dependency benchmark client**: works against superfast, oMLX, vLLM, llama.cpp, LM Studio, or any OpenAI-compatible `/v1/chat/completions` SSE endpoint |

### 3-Step Cross-Machine Comparison

Run from the repository root (adjust `--base-url`, `--model`, and `--strategy` label for each server; speedups `> 1` mean Machine B is faster):

```sh
# 1. Run the portable suite on Machine A (C=1 + C=1..8 concurrent + 7.5K/29.3K long context: 23 batches / 45 requests)
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy dflash2-tree \
    --base-url http://127.0.0.1:8000 --model qwen4-35b-local --out A-portable.json

# 2. Run the exact same suite on Machine B
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy dflash2-tree \
    --base-url http://127.0.0.1:18080 --model qwen4-35b-local --out B-portable.json

# 3. Compare head-to-head (pass --cross-mode when comparing different quantization or speculation configs)
python3 -B bench/paired_m5.py compare --cross-mode A-portable.json B-portable.json
```

To benchmark **16-way concurrency** or **128K long context**, restart each server cleanly with sufficient slot/KV capacity and replace `--suite portable` with `--suite c16` (2 batches / 32 requests) or `--suite long128` (3 batches / 3 requests).

---

## M5 Max (128 GiB) Architecture & Key Optimizations

1. **Single-`MTLBuffer` `SFPACK02` + On-Demand CPU `mmap` PLE (Breaking the `80.64 GiB` Buffer Limit)**
   On M5 Max 128 GiB, `MTLDevice.maxBufferLength` caps a single Metal buffer at **`80.64 GiB`** (`recommendedMaxWorkingSetSize = 107.52 GiB`), preventing the raw `105.5 GiB` BF16 checkpoint from mapping into one GPU buffer. `SFPACK02` keeps the **`38.15 GiB` PLE n-gram table** (36% of total bytes, sparsely accessed at `4 KiB/token`) outside the Metal residency set via read-only host `mmap` with async chunked prefetching (`8.71 ms` wait across `127.5K` prefill), shrinking the zero-copy GPU target pack to **`52.35 GiB`**.
2. **Offline Bit-Exact Row-Major `LL12` Routed MoE (`60 GiB → 45.48 GiB`, `0-bit` Mismatch)**
   All 80 routed MoE tensors across 40 layers are packed offline into `Lossless12RowMajor` and immediately decoded and byte-verified against source BF16 during packing—eliminating startup GPU repacking and any raw `60 GiB` BF16 copy, backed by dedicated Metal kernels across `M≤12`, `13..15`, and `M≥16` with **0 BF16 fallbacks**.
3. **Fused `MTP + 5-Layer DFlash2` Probability Tree + `Copy/SAM` Speculation (`4.48×` Faster Code Refactoring)**
   Combines Qwen4's native 1-layer BF16 **MTP** head, the 5-layer **RadixArk DFlash2** block-diffusion drafter (`0.74 GiB`), and an O(1) online identifier-substitution **Copy/SAM** drafter under a cost-calibrated verify planner.
4. **64-Token CoW Radix `GDN+QSA` Prefix Cache & Aligned Reductions (`11×–12.3×` Faster Changed-Question TTFT)**
   Shares Copy-on-Write QSA + MTP KV pages at 64-token granularity alongside recurrent GatedDeltaNet states, conv rings, and final mixer snapshots, while aligning small-batch (`M≤8`) compact BF16 `HC` and `GDN` reductions so greedy outputs remain consistent across `none`, `mtp`, and `dflash2-tree`.

---

## Quickstart

Requires macOS with Metal 4.1, Apple Clang (C++20), Cargo, and Python 3.10+. Keep the original safetensors directory in place while serving so the engine can read-only `mmap` the PLE shards.

```sh
# 1. Build engine & server (links only native macOS system frameworks)
make -j4 all cli && bin/superfast-serve --mock-test
export SF_PLE_ROOT="$HOME/llm/models/Qwen4-35B-A3B-Uncensored"

# 2. Pack the lossless BF16+LL12 target pack (all that's needed for native MTP)
python3 pack/sf_pack_qwen4.py --model "$SF_PLE_ROOT" --compact-ll12 \
    --threads 12 --output models/qwen4-bf16-ll12.sfpack
make test-m5 && make test-kernels

# 3. (Optional) Download and pack the public DFlash2 BF16 draft model
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/RadixArk-DFlash2
python3 pack/sf_pack_qwen4.py --dflash models/RadixArk-DFlash2 \
    --dflash-quant bf16 --output models/qwen4-dflash2-bf16.sfpack

# 4. Launch server (defaults to 127.0.0.1:18080, model qwen4-35b-local, 512K physical KV / 1M logical context)
scripts/serve-m5-qwen4.sh dflash2-tree          # Recommended: MTP + DFlash2 + Copy/SAM
scripts/serve-m5-qwen4.sh mtp                   # Native MTP + Copy/SAM only
scripts/serve-m5-qwen4.sh dflash2-tree --max-slots 16
KV_POOL_TOKENS=1048576 scripts/serve-m5-qwen4.sh dflash2-tree
```

- **Protocols & Endpoints**: OpenAI `/v1/chat/completions` & `/v1/responses`, Anthropic `/v1/messages` (including `/v1/messages/count_tokens` and `output_config.effort` / `adaptive` thinking controls), plus `/v1/models`, `/tokenize`, `/detokenize`, `/metrics`, `/health`, and `/cache/reset`.
- **Agents & Tool Use**: Bidirectional Qwen4 `<tool_call>` translation across all three APIs and built-in Claude Code nested `WebSearch` support (disable with `OFFLINE=1`). See [docs/m5-max-128g.md](docs/m5-max-128g.md) for full capacity and validation details.

---

## Cross-Device Comparison vs RTX Spark N1X (Blackwell) & Zero-Loss BF16 Precision Analysis

🔗 **Cross-Device Repository & Reports**: [doge-rgb/superfast-blackwell](https://github.com/doge-rgb/superfast-blackwell) · [RTX Spark vs M5 Max Paired Report](https://github.com/doge-rgb/superfast-blackwell/blob/52ab9ee/bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md) · [Summary JSON](https://github.com/doge-rgb/superfast-blackwell/blob/52ab9ee/bench/results/m5_horizontal/summary_vs_m5_max_128g.json) · [Benchmark Client](bench/paired_m5.py) · [Full Prompts](bench/PROMPTS_M5_HORIZONTAL.md)

**Conclusion: There is no precision format that is both lossless and faster than our current setup (including `FP8` / `MXFP8`). Keeping Full `BF16` paired with bit-exact lossless `LL12` is the optimal zero-loss configuration on this M5 Max.**

### 1. Direct Head-to-Head Table (RTX Spark N1X `NVFP4` vs M5 Max `Full BF16 LL12`)

Both machines ran the identical [`paired_m5.py`](bench/paired_m5.py) suites (`portable` 45 requests + `c16` 32 requests + `long128` 3 requests, `80/80` matched input token counts and message hashes, `DFlash2` enabled, thinking disabled, greedy streaming HTTP):

| Workload | RTX Spark N1X · NVFP4 + INT8 KV | M5 Max · Full BF16 LL12 + BF16 KV | Spark Speedup |
| --- | ---: | ---: | ---: |
| `llm/C1` Chinese · TTFT, ms | **61.39** | 186.93 | 3.04× |
| `llm/C1` Chinese · E2E, tok/s | **80.64** | 54.00 | 1.49× |
| `sf/C1` English · TTFT, ms | **76.33** | 262.43 | 3.44× |
| `sf/C1` English · E2E, tok/s | **94.59** | 53.72 | 1.76× |
| `Story` · 256 · decode, tok/s | **81.26** | 48.50 *(MTP 53.39)* | 1.68× |
| `Code Rename` · 597 (EOS) · E2E, tok/s | **485.34** | 181.80 | 2.67× |
| `Code Rename` · 597 (EOS) · decode, tok/s | **548.44** | 218.44 | 2.51× |
| `llm/C8` Chinese · E2E, tok/s | **217.99** | 107.42 | 2.03× |
| `llm/C8` Chinese · Median TTFT, ms | 249.33 | **126.29** | **0.51× (M5 1.97× faster)** |
| `llm/C16` Chinese · E2E, tok/s | **304.85** | 130.38 | 2.34× |
| `sf/C16` Mixed CN/EN · E2E, tok/s | **252.51** | 115.77 | 2.18× |
| `29.3K` Cold · TTFT, ms | **10,072.48** | 32,190.36 | 3.20× |
| `29.3K` Exact Repeat · TTFT, ms | **1.74** | 4.31 | 2.48× |
| `29.3K` Changed Question · TTFT, ms | **56.60** | 325.58 | 5.75× |
| `127.5K` Cold · TTFT, ms | **49,171.71** | 159,703.61 | 3.25× |
| `127.5K` Exact Repeat · TTFT, ms | 4.06 | **3.67** | **0.90× (M5 faster)** |
| `127.5K` Changed Question · TTFT, ms | **64.76** | 325.30 | 5.02× |
| First Suite Cold Launch to `/health` 200, s | 9.06 | **4.45** | **0.49× (M5 2.04× faster)** |
| `c16` / `long128` Warm Launch to Ready, s | **1.43 / 1.43** | 4.40 / 3.16 | 3.08× / 2.20× |
| Peak RSS (across 3 suites), GiB | 56.46 / 53.41 / 56.76 | 65.83 / 57.37 / 66.34 | — |
| Peak GPU / Explicit Metal Buffers, GiB | 45.69 / 45.71 / 45.68 *(GPU)* | 77.35 / 77.97 / 77.35 *(Metal)* | — |

### 2. Why RTX Spark Is Faster (Lossy `NVFP4` vs Lossless Full `BF16`)

The benchmark compares **two different precision tiers** (4-bit lossy quantization on Blackwell vs 16-bit lossless BF16 on Apple Silicon):

| Metric | RTX Spark N1X (`NVFP4` + `INT8` KV) | M5 Max (`Full BF16 LL12` + `BF16` KV) | Explanation |
| --- | ---: | ---: | --- |
| Weight & KV Precision | **4-bit lossy float (`~4.5 bit`) + INT8 KV** | **16-bit lossless (`~12.1 bit LL12`) + BF16 KV** | Per-parameter memory traffic differs by **~2.7×** (KV by **2×**) |
| Chinese Single-Stream `llm/C1` E2E | 80.64 tok/s (`61.4 ms` TTFT) | 54.00 tok/s (`186.9 ms` TTFT) | Full BF16 reaches **67%** of 4-bit lossy speed |
| Single-Stream `Story` / `Code Rename` decode | 81.26 / 548.44 tok/s | 53.39 *(DFlash2 48.50)* / 218.44 tok/s | Code-edit draft acceptance is amplified by 4-bit verify bandwidth |
| Chinese Multi-Stream `C=8` / `C=16` E2E | 217.99 / 304.85 tok/s | 107.42 / 130.38 tok/s | M5 Max achieves lower median TTFT at `C=8` (`126 ms` vs `249 ms`) |
| `127.5K` Cold / Exact-Repeat TTFT | **49.17 s** / 4.06 ms | 159.70 s / **3.67 ms** | M5 Max is faster on exact replay; the gap is mainly initial cold read |

### 3. Why We Cannot Switch to `FP8` / `MXFP8` (Three Hard Reasons)

1. **The master checkpoint is native `BF16`; official `FP8` is lossy post-training quantization (PTQ)**:
   - Both local `config.json` (`OpenUncensored/Qwen4-35B-A3B-Uncensored`) and upstream `Qwen/Qwen4-35B-A3B` are trained and published in `"dtype": "bfloat16"`, with no native lossless FP8 master weights.
   - Inspecting the official `Qwen/Qwen4-35B-A3B-FP8` repository confirms its `quantization_config` is **post-trained FP8 quantization** (lossily quantized from BF16 while keeping sensitive layers like `hc_*`, `mtp.*`, and `router` in BF16).
2. **Mathematically, `FP8` drops over half the mantissa bits, whereas `LL12` is already at `BF16`'s lossless physical limit**:
   - `BF16` = `1` sign bit + `8` exponent bits + **`7` mantissa bits**; `FP8 E4M3` (including MLX `mxfp8`) has only **`3` mantissa bits** + `4` exponent bits. Converting `BF16` to `FP8` / `MXFP8` directly truncates **4 out of 7 mantissa bits** (which shared block scales cannot recover), inevitably introducing quantization loss.
   - Our **[`LL12` codec](pack/sf_ll12_codec.hpp)** preserves the sign bit and **all `7` mantissa bits**, losslessly compressing only the `99.976%` of exponents falling in `[110..124]` into `4 bits` (with the remaining `0.024%` / `7,816,164` elements restored bit-for-bit via an escape table — verified across `32,212,254,720` BF16 parameters with **`0 bit mismatch`**). Without losing any mantissa bits, **`12.13 bits/weight` is already at the lossless physical floor of Full BF16** and cannot be losslessly compressed to `8 bits`.
3. **M5 Max (`MTLGPUFamilyApple10`) has no native hardware `FP8 × FP8` matrix multiply; MLX `mxfp8` is software dequantization**:
   - Probing Metal 4.1 and `MLX 0.32.5` on this M5 Max GPU confirms Apple GPU matrix units natively support `bfloat16` and `float16` (with FP32 accumulation), with **no** Hopper/Blackwell-style native `FP8 × FP8` hardware MMA instruction.
   - While `MLX 0.32.5` supports `mx.quantize(..., mode="mxfp8")` (32-element `E4M3` blocks + `E8M0` scale, no bias), it performs **lossy weight quantization + in-register software dequantization back to `BF16/FP16` for compute** — losing precision without gaining hardware FP8 Tensor Core throughput.

> **Next Zero-Loss Optimization Headroom**: Closing the cold long-context prefill gap while remaining 100% lossless in Full BF16 comes from tuning large-matrix BF16 prefill kernels in [`sf_qmm.metal`](kernels/sf_qmm.metal) for M5 Max `MTLGPUFamilyApple10` (currently `54.1%` of 4,096-row segmented prefill GPU time, while CPU PLE wait across `127.5K` is only `8.71 ms`). On the exact same M5 Max, Full BF16 `oMLX` already hits **`1,909–2,135 tok/s`** cold prefill — showing **over `2×` lossless BF16 compute headroom** remains on the hardware.
