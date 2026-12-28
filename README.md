# superfast

**English** | [简体中文](README.zh-CN.md)

Zero-framework **Qwen4-35B-A3B** low-level GPU inference engine for **Apple M5 Max (`AGXAcceleratorG17X` · 40-core GPU · 128 GiB Unified Memory)** — built with a C++20/ObjC++ runtime and a `std`-only Rust HTTP/SSE server (no MLX, oMLX, MPSGraph, PyTorch, or llama.cpp), supporting **both `direct` and `metal` execution backends simultaneously** in one codebase (side-by-side `BACKEND=direct` and `BACKEND=metal` builds plus runtime `--backend auto|direct|metal` / `SF_BACKEND=direct|metal` selection, mirroring [`doge-rgb/superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell)'s side-by-side `BACKEND=direct` Zero-CUDA and `BACKEND=cuda` builds):

- **`direct` backend (default, `bin/superfast-serve` / `--backend direct`)**: Bypasses legacy Metal 3 `simdgroup_matrix` (`8×8` SIMT MMA, `11.3–13.9 TFLOPS` practical ceiling) to drive M5's 40 **Per-Core Neural Accelerators** directly via **Metal 4.1 `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d` + `tensor_inline`, `63.65 TFLOPS` BF16 / `120.55 TOPS` INT8 measured)**, paired with GPU-built unique-expert indirect MoE, proposal-only `Q4_G64` 5-layer DFlash2 + `81,920`-row dual-tier draft vocabulary + multi-order `SuffixAutomaton`, async `MTLSharedEvent` tail overlap, and structure-aware 64-token CoW Radix `GDN+QSA` snapshots.
- **`metal` backend (`bin/metal-ref/superfast-serve` / `--backend metal`)**: Compiles zero MPP Neural Accelerator pipelines (`SF_DISABLE_MPP=1`, **0** MPP PSOs loaded, isolated `sf_kernels_metal.binarch` shader archive), preserving the pure standard Metal `simdgroup_matrix` / scalar reduction path for same-host A/B benchmarking and non-M5 Apple Silicon compatibility.

Both backends natively run **100% lossless `Full BF16 LL12`** (`52.35 GiB` single-`MTLBuffer` zero-copy pack + `38.15 GiB` on-demand `mmap` PLE) and **near-lossless `MLX-8bit` (`Q8_G64`)** (`57.09 GiB` self-contained pack) with **1M (`1,048,576`-token)** logical context.

---

## Lossless `Full BF16 LL12` Benchmark (M5 Max · `direct` vs `metal` vs `oMLX`)

📄 **Prompts & Benchmark Files**: [Full Single/Multi-Stream Prompts](bench/PROMPTS_M5_HORIZONTAL.md) · [Portable Prompt Fixture JSON](tests/golden/m5_horizontal_prompts.json) · [Fixed Long-Context Corpus Slices](tests/golden/qwen4_bench_docs.json) · [Zero-Dependency Benchmark Client](bench/paired_m5.py) · [Direct-M5 Dual-Precision JSONs](bench/results/m5_max_128g_direct2x/) · [Metal Baseline Archive](bench/results/m5_max_128g/)

Measured exclusively on the same **M5 Max (40-core GPU · 128 GiB)** running identical `OpenUncensored/Qwen4-35B-A3B-Uncensored` Full BF16 weights (`DFlash2` enabled, thinking disabled, greedy decoding, streaming HTTP, `thermal=0` cooled start):

- **2×+ Single-stream (`C=1`) throughput & 3.3×–3.9× faster TTFT**: On `--backend direct`, Chinese `llm/C1` E2E rises from `54.00` (`metal`) to **`120.06 tok/s`** (**`2.22×`**, **`4.41×` vs oMLX `27.24`**) while TTFT drops from `186.9 ms` to **`56.0 ms`** (**`3.34×` faster**, **`8.00×` vs oMLX**); English `sf/C1` reaches **`101.89 tok/s`** (**`1.90×`**) at **`74.5 ms` TTFT** (**`3.52×` faster**); `Story` median E2E reaches **`101.37 tok/s`** (**`2.12×`**); `Code Rename` median E2E jumps from `181.80` to **`501.43 tok/s`** (`428.47` cold / `574.39` warm, **`2.76×`**, **`10.75×` vs oMLX**) with cold TTFT cut from `1,263.5 ms` to **`327.6 ms`** (**`3.86×` faster**).
- **2× Multi-stream (`C=2..16`) scaling**: Chinese `C=2 / 4 / 8 / 16` batch E2E reaches **`136.87 / 151.60 / 204.75 / 270.12 tok/s`** (**`1.75×–2.10×`** over `metal`; `C=16` is **`4.47×`** oMLX's 8-stream ceiling) with **`67.0 ms`** median TTFT at `C=8` (**`30.6×` faster** than oMLX `2,053.7 ms`).
- **3.53× Faster `127.5K` cold prefill & sub-70 ms changed-question TTFT**: Driving M5's Neural Accelerators cuts `127.5K` cold TTFT from `159.70 s` to **`45.27 s`** (`2,817 tok/s`, **`3.53×` faster**, outperforming oMLX `62.17 s`), while `7.5K / 29.3K / 127.5K` changed-question TTFT drops from `325–368 ms` to **`54.1 / 56.3 / 68.8 ms`** (**`4.73×–6.81×` faster**, **`57×–76×` vs oMLX**).

### 1. Single-Stream (`C=1`) TTFT and E2E / Decode Speed

| Single-Stream Workload (Output Tokens) | Metric | `direct` Backend (`--backend direct`) | `metal` Backend (`--backend metal` / `173869c`) | oMLX 0.8.5 (`MTP=1`) | Gain `direct` vs `metal` / vs oMLX |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese Q&A (400 tok) | TTFT, ms | **55.95** | 186.93 | 447.4 | **3.34× / 8.00×** |
| `llm/C1` Chinese Q&A (400 tok) | E2E (Decode), tok/s | **120.06 (121.81)** | 54.00 (55.26) | 27.24 (28.03) | **2.22× / 4.41×** |
| `sf/C1` English Q&A (256 tok) | TTFT, ms | **74.50** *(isolated `72.51`)* | 262.43 | 448.2 | **3.52× / 6.02×** |
| `sf/C1` English Q&A (256 tok) | E2E (Decode), tok/s | **101.89 (104.60)** | 53.72 (56.63) | 26.97 (28.22) | **1.90× / 3.78×** |
| `Story` Creative Writing (256 tok ×3 median) | Cold / Repeat TTFT, ms | **54.25 / 2.99** | 95.63 / 4.31 | 186.0 / — | **1.76× / 3.43×** *(cold)* |
| `Story` Creative Writing (256 tok ×3 median) | E2E (Decode), tok/s | **101.37 (101.15)** | 47.82 (48.50) | 19.48 (19.71) | **2.12× / 5.20×** |
| `Code Rename` Refactor (597 tok EOS ×2) | Cold / Repeat TTFT, ms | **327.63 / 2.60** | 1,263.46 / 4.26 | 630.7 / — | **3.86× / 1.93×** *(cold)* |
| `Code Rename` Refactor (597 tok EOS ×2 median) | E2E *(cold / warm)*, tok/s | **501.43** *(428.47 / 574.39)* | 181.80 *(153.34 / 210.25)* | 46.66 | **2.76× / 10.75×** |
| `Code Rename` Refactor (597 tok EOS ×2 median) | Decode, tok/s | **567.14** | 218.44 | 48.73 | **2.60× / 11.64×** |

### 2. Multi-Stream (`C=2 / 4 / 8 / 16`) Median TTFT and Batch E2E Speed

| Concurrent Workload (Output Tokens) | Metric | `direct` Backend (`--backend direct`) | `metal` Backend (`--backend metal` / `173869c`) | oMLX 0.8.5 (`MTP=1`) | Gain `direct` vs `metal` / vs oMLX |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese 2-way (2×400 tok) | Batch E2E (Σ Decode), tok/s | **136.87 (150.27)** | 65.16 (74.48) | 35.17 (38.88) | **2.10× / 3.89×** |
| `llm/C2` Chinese 2-way | Median TTFT, ms | **62.46** | 106.21 | 960.8 | **1.70× / 15.38×** |
| `llm/C4` Chinese 4-way (4×400 tok) | Batch E2E (Σ Decode), tok/s | **151.60 (158.61)** | 86.59 (89.36) | 53.78 (57.84) | **1.75× / 2.82×** |
| `llm/C4` Chinese 4-way | Median TTFT, ms | **68.03** | 110.41 | 1,659.4 | **1.62× / 24.39×** |
| `llm/C8` Chinese 8-way (8×400 tok) | Batch E2E (Σ Decode), tok/s | **204.75 (218.31)** | 107.42 (112.54) | 60.40 (64.72) | **1.91× / 3.39×** |
| `llm/C8` Chinese 8-way | Median TTFT, ms | **67.04** | 126.29 | 2,053.7 | **1.88× / 30.63×** |
| `llm/C16` Chinese 16-way (16×400 tok, cold) | Batch E2E (Σ Decode), tok/s | **270.12 (286.16)** | 130.38 (137.16) | — *(max C=8)* | **2.07× / 4.47×** *(vs oMLX C=8)* |
| `llm/C16` Chinese 16-way | Median TTFT, ms | **496.34** | 758.82 | — *(max C=8)* | **1.53×** |
| `sf/C2` Mixed CN/EN 2-way (2×256 tok) | Batch E2E (Σ Decode), tok/s | **85.72 (101.12)** | 57.19 (66.26) | 34.73 (37.48) | **1.50× / 2.47×** |
| `sf/C2` Mixed CN/EN 2-way | Median TTFT, ms | **36.35** | 111.45 | 573.1 | **3.07× / 15.77×** |
| `sf/C4` Mixed CN/EN 4-way (4×256 tok) | Batch E2E (Σ Decode), tok/s | **111.06 (112.55)** | 88.09 (89.77) | 61.29 (68.21) | **1.26× / 1.81×** |
| `sf/C4` Mixed CN/EN 4-way | Median TTFT, ms | **79.93** | 129.47 | 1,399.5 | **1.62× / 17.51×** |
| `sf/C8` Mixed CN/EN 8-way (8×256 tok) | Batch E2E (Σ Decode), tok/s | **174.32 (178.61)** | 102.12 (105.10) | 85.38 (93.21) | **1.71× / 2.04×** |
| `sf/C8` Mixed CN/EN 8-way | Median TTFT, ms | **81.18** | 275.25 | 1,317.4 | **3.39× / 16.23×** |
| `sf/C16` Mixed CN/EN 16-way (16×256 tok, cold) | Batch E2E (Σ Decode), tok/s | **225.86 (238.03)** | 115.77 (123.56) | — *(max C=8)* | **1.95× / 2.65×** *(vs oMLX C=8)* |
| `sf/C16` Mixed CN/EN 16-way | Median TTFT, ms | **566.99** | 1,621.33 | — *(max C=8)* | **2.86×** |

> **Metric Definitions**: **TTFT** measures end-to-end streaming latency from request dispatch to the first non-empty token; **E2E** divides total batch output tokens by wall-clock time from batch release until the final stream finishes (parentheses show summed pure decode rates between first and last deltas). Full `MLX-8bit` numbers and the cross-repo Direct-vs-legacy comparison against [`superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell) appear below.

### 3. Long-Context Prefill / Prefix-Cache TTFT & System Footprint

| Long-Context / System Metric | `direct` Backend (`--backend direct`) | `metal` Backend (`--backend metal` / `173869c`) | oMLX 0.8.5 (`MTP=1`) | Gain `direct` vs `metal` / vs oMLX |
| --- | ---: | ---: | ---: | ---: |
| `7.5K` Cold TTFT, ms (effective prefill tok/s) | **3,614.5 (2,097)** *(fresh `2,702.3`)* | 7,984.2 (948.8) | 3,967.7 (1,909.2) | **2.21× / 1.10×** *(fresh `1.47×`)* |
| `29.3K` Cold TTFT, ms (effective prefill tok/s) | **10,846.1 (2,709)** *(fresh `8,477.6`)* | 32,190.4 (912.5) | 13,756.0 (2,135.3) | **2.97× / 1.27×** *(fresh `1.62×`)* |
| `127.5K` Cold TTFT, ms (effective prefill tok/s) | **45,266.6 (2,817)** | 159,703.6 (798.4) | 62,170.8 (2,051.0) | **3.53× / 1.37×** |
| `7.5K` / `29.3K` Exact Repeat TTFT, ms | **4.10** *(fresh `3.20`)* | 5.51 / 4.31 | 327.30 / 582.65 | **1.05×–1.34× / 142×–182×** |
| `127.5K` Exact Repeat TTFT, ms (127,514 tok hit) | **4.06** | **3.67** | 1,146.59 | 0.90× / **282.4×** |
| `7.5K` Changed Question TTFT, ms (7,555 tok hit) | **54.05** | 368.14 | 4,150.90 *(0 tok reused)* | **6.81× / 76.8×** |
| `29.3K` Changed Question TTFT, ms (29,353 tok hit) | **56.25** | 325.58 | 3,253.93 | **5.79× / 57.8×** |
| `127.5K` Changed Question TTFT, ms (127,488 tok hit) | **68.77** | 325.30 | 3,996.53 | **4.73× / 58.1×** |
| `29.3K` Multi-Turn Follow-up TTFT, ms *(fresh cache suite)* | **87.76** | 167.71 | 632.62 | **1.91× / 7.21×** |
| Cold Startup to `/health` 200, s | **3.22** | 4.45 | 18.24 | **1.38× / 5.66×** |
| Explicit Metal Buffers (512K KV pool, 8 / 16 slots), GiB | **73.89 / 74.51** | 77.35 / 77.97 | — | **`−3.46 GiB`** (0 BF16 fallbacks) |

> *Note: Under a laptop thermal envelope, running concurrent batches plus two back-to-back `29.3K` Full BF16 cold prefills without pause (>100 s sustained load, `thermal=1`) can throttle the trailing `sf/cache` edits (`~6.5–11.5 tok/s`); idling ~5 seconds recovers the same server to `110+ tok/s` without a restart (see [`bf_cache.json`](bench/results/m5_max_128g_direct2x/bf_cache.json) and [`bf_portable.json`](bench/results/m5_max_128g_direct2x/bf_portable.json)).*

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

## Direct-M5 Silicon Architecture & Dual `direct` / `metal` Backends

1. **Compile-Time & Runtime Isolated `direct` / `metal` Backends (ABI v1 Binary Compatible)**
   - `Makefile` supports side-by-side `BACKEND=direct` (`build/` & `bin/`, defaulting to `direct_m5`) and `BACKEND=metal` (`build/metal-ref/` & `bin/metal-ref/`, isolated `sf_kernels_metal.binarch` shader archive) without overwriting each other.
   - `include/sf_abi.h` preserves the exact 72-byte `sf_init_cfg_t` ABI v1 layout while exposing `SF_BACKEND_AUTO | DIRECT | METAL`; both `superfast-serve` and `sf-bench` accept `--backend auto|direct|metal` (or `SF_BACKEND`), reporting `"backend": "direct" | "metal"` and `"direct_m5"` in `/health` and `/metrics`. Under `metal`, all 39 MPP Neural Accelerator pipelines are omitted at compile time (`SF_DISABLE_MPP=1`) and `ll12_direct_dispatches == 0`.
2. **Bypassing `simdgroup_matrix` to Drive M5 Per-Core Neural Accelerators (`63.65 TFLOPS` BF16)**
   Legacy Metal 3 `simdgroup_matrix<bfloat, 8, 8>` kernels plateau at `11.3–13.9 TFLOPS` on M5 Max. On `direct`, Metal 4.1 `MetalPerformancePrimitives` ([`kernels/sf_mpp.metal`](kernels/sf_mpp.metal), [`kernels/sf_moe_mpp.metal`](kernels/sf_moe_mpp.metal)) executes wide dense projections (`M > 16`), 4-stream Hyper-Connection reductions, QSA sparse block scoring (`sf_qsa_mpp_score`), and hot grouped MoE experts directly on the 40 GPU cores' hardware Neural Accelerators (**`4.26×–4.34×` faster** per projection), lifting `127.5K` cold prefill to **`2,817–2,866 tok/s`** (**`2.85×–3.53×`**) while dropping 120 unused packed dense replicas (`−3.46 GiB` net Metal memory).
3. **GPU-Built Unique-Expert Grouped MoE + Bit-Exact Row-Major `LL12` (`0-bit` Mismatch)**
   Narrow `Q8` batches (`M=1..7`) use zero-indirect direct kernels; at `M=8..16`, the GPU router emits one grouped descriptor and indirect grid per active unique expert (fusing the shared expert and reusing loaded weights across rows); at `M > 16`, cold experts (`m_e < 5` or `< 9`) and hot experts split into disjoint vector and `matmul2d` worklists over `SFPACK02` lossless `LL12` (`60 GiB → 45.48 GiB`), paired with parallel `MADV_DONTNEED` cold-page reclamation on external PLE shards ([`src/sf_ple_host.mm`](src/sf_ple_host.mm)).
4. **Proposal-Only `Q4_G64` DFlash2 + `81,920`-Row Tiered Draft Vocabulary + Multi-Order `SuffixAutomaton` Grafting**
   Target weights remain **100% untouched `BF16+LL12` or `Q8_G64`**; at startup on `direct`, only the proposal-side 5-layer DFlash2 linears and draft head are converted on-GPU to `Q4_G64` (compacting and releasing the original draft GPU buffer), combined with an **`81,920`-row Latin/code + Han dual-tier BPE draft table (`+2,048` dynamic history IDs)** ([`include/sf_draft_vocab.hpp`](include/sf_draft_vocab.hpp)), `12/6/3` multi-order suffix-automaton branch grafting ([`include/sf_suffix.hpp`](include/sf_suffix.hpp)), and unified DVFS clock-scaled pricing ([`include/sf_spec.hpp`](include/sf_spec.hpp)), driving `Code Rename` to **`501–655 tok/s`**.
5. **Structure-Aware CoW Radix Snapshots + Async `MTLSharedEvent` Tail Overlap + 120s Residency Keepalive**
   Prefill automatically splits at chat `<|im_end|>`, blank-line, and question boundaries (`127.5K` changed-question re-evaluates only **`26` tokens** in **`56.8–68.8 ms` TTFT**); first-token delivery overlaps DFlash2 context append and initial drafting asynchronously via `MTLSharedEvent`; unified `MTLBinaryArchive` prewarming plus an idle-parked 120-second `MTLResidencySet` keepalive eliminates `~740 ms` AGX idle re-wire stalls between interactive chat turns.

---

## Quickstart (Side-by-Side `direct` & `metal` Backends)

Requires macOS on Apple Silicon (`direct` requires Apple M5 `MTLGPUFamilyApple10` + Metal 4.1; `metal` supports M3/M4/M5 `MTLGPUFamilyApple9+`), Apple Clang (C++20), Cargo, and Python 3.10+. Keep the original safetensors directory available while serving Full `BF16+LL12` so the engine can read-only `mmap` the PLE shards.

```sh
# 1. Build Direct-M5 (default -> build/ & bin/) and standard Metal (-> build/metal-ref/ & bin/metal-ref/) side-by-side
make -j12 all cli && bin/superfast-serve --mock-test
make -j12 BACKEND=metal all cli && bin/metal-ref/superfast-serve --mock-test
export SF_PLE_ROOT="$HOME/llm/models/Qwen4-35B-A3B-Uncensored"

# 2. Pack the lossless BF16+LL12 target pack & public DFlash2 BF16 drafter (skip if already generated)
python3 pack/sf_pack_qwen4.py --model "$SF_PLE_ROOT" --compact-ll12 \
    --threads 12 --output models/qwen4-bf16-ll12.sfpack
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/RadixArk-DFlash2
python3 pack/sf_pack_qwen4.py --dflash models/RadixArk-DFlash2 \
    --dflash-quant bf16 --output models/qwen4-dflash2-bf16.sfpack

# 3. Launch server (defaults to --backend direct on 127.0.0.1:18080, 512K physical KV / 1M logical context)
scripts/serve-m5-qwen4.sh dflash2-tree                                                         # Direct + Lossless Full BF16+LL12
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack              # Direct + High-throughput MLX-8bit
scripts/serve-m5-qwen4.sh dflash2-tree --backend metal                                         # Metal backend + BF16+LL12 (A/B reference)
scripts/serve-m5-qwen4.sh dflash2-tree --backend metal --pack models/qwen4-atomicchat-8bit.sfpack
```

- **Backend Verification & Protocols**: `curl -s http://127.0.0.1:18080/health` reports `"backend": "direct"` (or `"metal"`) and `"capabilities"`; full support for OpenAI `/v1/chat/completions` & `/v1/responses` and Anthropic `/v1/messages` (including `/v1/messages/count_tokens`, thinking effort controls, bidirectional Qwen4 `<tool_call>` parsing, and built-in Claude Code `WebSearch`). See [docs/m5-max-128g.md](docs/m5-max-128g.md) for capacity details.

---

## Cross-Platform Direct Hardware Bypass: Apple M5 Max (`Direct` / `Metal`) vs NVIDIA Blackwell RTX Spark (`Zero-CUDA Direct` / `CUDA`)

🔗 **Cross-Device Repository & Raw Data**: [doge-rgb/superfast-blackwell](https://github.com/doge-rgb/superfast-blackwell) · [Blackwell Zero-CUDA Architecture](https://github.com/doge-rgb/superfast-blackwell/blob/main/docs/direct-blackwell.md) · [Blackwell Round 8 Direct vs CUDA](https://github.com/doge-rgb/superfast-blackwell/blob/main/docs/round8.md) · [Blackwell vs M5 Horizontal Report](https://github.com/doge-rgb/superfast-blackwell/blob/main/bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md) · [Blackwell Zero-CUDA Raw JSONs](https://github.com/doge-rgb/superfast-blackwell/tree/main/bench/results/round8/m5) · [Direct-M5 Dual-Precision JSONs](bench/results/m5_max_128g_direct2x/) · [Legacy Three-Way Summary JSON](bench/results/m5_max_128g_q8_vs_bf16_vs_spark.json)

Both `superfast` and [`superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell) simultaneously support a **low-level hardware `direct` backend (`BACKEND=direct`)** alongside a **reference runtime backend (`BACKEND=metal` / `BACKEND=cuda`)**, bypassing different bottlenecks in their respective software stacks:

### 1. Direct Bypass Mechanism & Same-Machine Speedup Comparison

| Dimension | `superfast` · Apple M5 Max (`128 GiB`) | [`superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell) · RTX Spark N1X (`sm_121a · 128 GiB`) |
| --- | --- | --- |
| **Side-by-Side Builds & Switching** | `BACKEND=direct` (`bin/superfast-serve`) + `BACKEND=metal` (`bin/metal-ref/superfast-serve`), runtime `--backend direct\|metal` | `BACKEND=direct` (`bin/superfast`) + `BACKEND=cuda` (`bin/cuda-ref/superfast`), runtime `--backend direct\|cuda` |
| **Bypassed Stack & Direct Hardware Path** | Bypasses Metal 3 `simdgroup_matrix` (`11.3–13.9 TFLOPS` SIMT ceiling) to drive 40 **Per-Core Neural Accelerators** directly via MPP `matmul2d` + `tensor_inline` (`63.65 TFLOPS` BF16 / `120.55 TOPS` INT8) + GPU-built indirect MoE + async `MTLSharedEvent` tail overlap | **Zero `libcuda.so.1` / `libcudart.so` / PTX JIT**: drives Blackwell directly via Linux OpenRM `/dev/nvidiactl` + `/dev/nvidia-uvm` `ioctl`s, 2-MiB GPU page tables, GPFIFO rings, `C9C0` Compute QMD v5.0 descriptors, custom ELF cubin loading, and user-mode MMIO doorbells |
| **Same-Host Single-Stream Gain (`Direct` vs Legacy)** | **BF16**: CN `54.00 → 120.06 tok/s` (**`2.22×`**, TTFT **`3.34×`**), `Story` `47.82 → 101.37` (**`2.12×`**); **8-bit**: CN `133.70 → 182.95 tok/s` (**`1.37×`**, TTFT **`1.61×`**), `Story` `125.79 → 145.33` (**`1.16×`**) | Same-binary ABBA paired ([`round8-paired`](https://github.com/doge-rgb/superfast-blackwell/blob/main/docs/round8.md), `NVFP4`): 8-prompt cold `C=1` geomean `177.36 → 200.15 tok/s` (**`1.13×`**, **`1.64×`** vs Basalt `121.80`); `Story` cold / warm `82.45 / 84.33 → 90.66 / 95.39` (**`1.10× / 1.13×`**); short chat `103.60 → 118.02` (**`1.14×`**) |
| **Same-Host Code Refactor Gain (`Code Rename`)** | **BF16** median `181.80 → 501.43 tok/s` (**`2.76×`**, warm `574.39`); **8-bit** median `281.38 → 654.73 tok/s` (**`2.33×`**, warm **`737.19`**) | Same-binary cold / warm `500.32 / 578.86 → 666.56 / 877.83 tok/s` (**`1.33× / 1.52×`**); `paired_m5.py` cold / warm **`622.05 / 831.24 tok/s`** (median **`726.64`**, pure decode **`838.92 tok/s`**) |
| **Same-Host Concurrency, Long Context & Startup** | `C=16` **BF16** `130.38 → 270.12 tok/s` (**`2.07×`**), **8-bit** `342.85 → 365.97`; `127.5K` cold **BF16** `159.70 s → 45.27 s` (**`3.53×`**), **8-bit** `126.61 s → 44.49 s` (**`2.85×`**); changed-question TTFT **`3.56×–7.18×`** faster; **`−3.46 GiB`** Metal memory | `round8-paired` `C=16 / 32 / 64` reaches **`312.04 / 417.92 / 511.37 tok/s`** (**`1.10×–1.12×`** over CUDA Graph, **`1.80×–2.35×`** over Basalt); startup `2.12 s → 1.87 s` (**`1.13×`**, **`12.80×`** vs Basalt `23.96 s`) with 137/137 exact output SHA-256 parity vs CUDA |

> **Why do the two `Direct` bypasses exhibit different speedup profiles?** On Blackwell, CUDA kernels already execute on `sm_121a`'s native 4-bit Tensor Cores, so `superfast-blackwell`'s Zero-CUDA Direct primarily eliminates CUDA Driver / CUDA Graph launch overhead and driver-managed memory (yielding `+33%–52%` on short-step `Code Rename` bursts and `+10%–14%` across steady-state decode and `C=16..64` batching). On Apple M5 Max, legacy Metal 3 `simdgroup_matrix` never touched M5's new Per-Core Neural Accelerators at all — so `superfast`'s Direct-M5 combines a **`4.3×` hardware tensor-unit jump** with async dispatch and vocabulary/tree optimizations, delivering **`2.1×–3.5×`** gains across Full BF16, `Code Rename`, and `128K` cold prefill.

### 2. 80-Request Head-to-Head Table (RTX Spark `Zero-CUDA Direct / CUDA` vs M5 Max `Direct / Metal`)

All systems ran the identical 80-request [`paired_m5.py`](bench/paired_m5.py) suites (`DFlash2` enabled, thinking disabled, greedy streaming HTTP; RTX Spark lists both [`superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell)'s default **Zero-CUDA Direct** `1549b17` and archived **CUDA** `8d73939` runs — note that archived CUDA `8d73939` ran pre-fix `--spec 32`, whereas matched-config Direct-vs-CUDA gains appear in `round8-paired` above; M5 columns show `direct` alongside parenthesized `metal` baselines):

| Workload | RTX Spark N1X (`NVFP4` Direct / CUDA) | M5 Max `MLX-8bit` (`direct` / *`metal`*) | M5 Max `Full BF16 LL12` (`direct` / *`metal`*) | M5 8-bit `direct` vs `metal` | M5 BF16 `direct` vs `metal` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese · TTFT, ms | 65.51 / 56.84 | **42.71** *(68.58)* | 55.95 *(186.93)* | **1.61×** | **3.34×** |
| `llm/C1` Chinese · E2E (decode), tok/s | 145.10 / 160.23 | **182.95 (186.14)** *(133.70)* | 120.06 (121.81) *(54.00)* | **1.37×** | **2.22×** |
| `sf/C1` English · TTFT, ms | 73.17 / 66.25 | **58.39** *(101.00)* | 74.50 *(262.43)* | **1.73×** | **3.52×** |
| `sf/C1` English · E2E *(isolated)*, tok/s | 109.22 / 113.82 | **140.39 *(155.77)*** *(131.42)* | 101.89 *(100.22)* *(53.72)* | **1.07× *(1.19×)*** | **1.90×** |
| `Story` ×3 · Cold / Repeat TTFT, ms | 65.31 / 3.18 *(CUDA 57.62 / 2.70)* | **43.60 / 1.93** *(69.85 / 2.07)* | 54.25 / 2.99 *(95.63 / 4.31)* | **1.60×** *(cold)* | **1.76×** *(cold)* |
| `Story` ×3 Median · E2E (decode), tok/s | 92.94 (93.12) / 101.06 (101.54) | **145.33 (144.95)** *(125.79)* | 101.37 (101.15) *(47.82)* | **1.16×** | **2.12×** |
| `Code Rename` · Cold / Repeat TTFT, ms | 241.85 / 3.79 *(CUDA **233.74 / 2.50**)* | 257.69 / **1.89** *(556.26 / 2.13)* | 327.63 / 2.60 *(1,263.46 / 4.26)* | **2.16×** *(cold)* | **3.86×** *(cold)* |
| `Code Rename` · Cold / Warm E2E, tok/s | **622.05 / 831.24** *(med **726.64**; CUDA 669.22)* | 572.28 / 737.19 *(med 654.73; metal 281.38)* | 428.47 / 574.39 *(med 501.43; metal 181.80)* | **2.33×** *(median)* | **2.76×** *(median)* |
| `Code Rename` ×2 Median · Decode, tok/s | **838.92** / 757.08 | 748.49 *(warm 758.88; metal 318.54)* | 567.14 *(metal 218.44)* | **2.35×** | **2.60×** |
| `llm/C2` Chinese · E2E (Median TTFT) | 181.02 (35.01 ms) / **208.70** (73.08 ms) | 190.46 (**25.06 ms**) *(metal 175.35)* | 136.87 (62.46 ms) *(metal 65.16)* | **1.09×** (TTFT **1.69×**) | **2.10×** (TTFT **1.70×**) |
| `llm/C4` Chinese · E2E (Median TTFT) | 261.67 (43.96 ms) / **292.62** (71.13 ms) | 235.56 (**27.30 ms**) *(metal 220.68)* | 151.60 (68.03 ms) *(metal 86.59)* | **1.07×** (TTFT **1.56×**) | **1.75×** (TTFT **1.62×**) |
| `llm/C8` Chinese · E2E (Median TTFT) | 253.31 (97.61 ms) / **287.93** (79.55 ms) | 278.11 (**29.17 ms**) *(metal 260.67)* | 204.75 (67.04 ms) *(metal 107.42)* | **1.07×** (TTFT **2.59×**) | **1.91×** (TTFT **1.88×**) |
| `llm/C16` Chinese · E2E (Median TTFT) | 344.28 (**197.49 ms**) / **431.66** (315.88 ms) | 365.97 (410.99 ms) *(metal 342.85)* | 270.12 (496.34 ms) *(metal 130.38)* | **1.07×** (TTFT **1.38×**) | **2.07×** (TTFT **1.53×**) |
| `sf/C8` Mixed CN/EN · E2E, tok/s | 232.96 / **287.87** | 259.28 *(233.05)* | 174.32 *(102.12)* | **1.11×** | **1.71×** |
| `sf/C16` Mixed CN/EN · E2E (Median TTFT) | 310.27 (414.41 ms) / **394.39** (**386.52 ms**) | 308.22 (433.48 ms) *(metal 303.04)* | 225.86 (566.99 ms) *(metal 115.77)* | 1.02× (TTFT **1.54×**) | **1.95×** (TTFT **2.86×**) |
| `7.5K` Cold · TTFT, ms *(fresh start)* | 2,122.3 / **1,880.1** | 2,787.5 *(**1,977.8**; metal 5,412.5)* | 3,614.5 *(2,702.3; metal 7,984.2)* | **1.94× *(2.74×)*** | **2.21× *(2.95×)*** |
| `29.3K` Cold · TTFT, ms *(fresh start)* | 7,895.2 / **7,188.7** | 11,026.4 *(8,694.1; metal 20,980.2)* | 10,846.1 *(8,477.6; metal 32,190.4)* | **1.90× *(2.41×)*** | **2.97× *(3.80×)*** |
| `127.5K` Cold · TTFT, ms (Prefill tok/s) | 37,559.0 (3,395) / **35,002.4 (3,643)** | 44,485.7 (2,866) *(metal 126,614.5)* | 45,266.6 (2,817) *(metal 159,703.6)* | **2.85×** | **3.53×** |
| `7.5K` Changed Question · TTFT, ms | 52.51 / 46.45 | 51.80 *(fresh **43.97**; metal 372.02)* | 54.05 *(metal 368.14)* | **7.18× *(8.46×)*** | **6.81×** |
| `29.3K` Changed Question · TTFT, ms | 50.39 / **48.47** | **47.34** *(fresh 49.05; metal 171.19)* | 56.25 *(fresh 54.22; metal 325.58)* | **3.62×** | **5.79×** |
| `127.5K` Changed Question · TTFT, ms | 65.28 / **56.75** | 56.78 *(metal 202.00)* | 68.77 *(metal 325.30)* | **3.56×** | **4.73×** |
| `127.5K` Exact Repeat · TTFT, ms | 5.89 / **1.56** | 2.80 *(metal 2.87)* | 4.06 *(metal 3.67)* | 1.02× | 0.90× |
| Launch to `/health` 200 (`portable` / `c16`), s | 1.97 / 1.63 *(paired `round8` **1.87**)* | **1.84 / 1.93** *(metal 1.66)* | 3.22 / 3.42 *(metal 4.45)* | ~0.90× | **1.38×** |
| Peak GPU / Explicit Metal (8 / 16 slots), GiB | 56.85 / 56.42 *(GPU)* | 73.07 / 73.69 *(Metal)* | 73.89 / 74.51 *(metal 77.35 / 77.97)* | −0.47 GiB *(vs R3)* | **`−3.46 GiB`** |

### 3. Cross-Platform Architectural Notes

- **Single-stream prose (memory bandwidth + proposal compression vs physical byte floor)**: M5 Max's `~2×` wider unified memory bus relative to RTX Spark's 128-bit LPDDR5x offsets `8.5-bit` vs `4.5-bit` target weight volume; adding `Q4_G64` proposal overlays and the `81,920`-row dual-tier draft vocabulary brings M5 8-bit to `140–183 tok/s` across CN/EN `C=1` and `Story`. Because target weights remain `8.5-bit` without lossy 4-bit re-quantization, a `4–6`-row verify step still streams `~4.8–5.8 GB` across 40 layers (`~12–15 ms/step`), bounding open-ended greedy prose (`1.9–3.0` accepted tokens/step) near `~180–190 tok/s`.
- **Code edits, high concurrency, and cold prefill (native FP4 Tensor Cores + Zero-CUDA doorbells vs BF16 Neural Accelerators)**: Blackwell Zero-CUDA Direct eliminates CUDA Graph launch overhead via user-mode MMIO doorbells, pushing 10-step `Code Rename` bursts to `622–878 tok/s`; M5's multi-order `SuffixAutomaton` and `matmul2d` likewise accelerate `Code Rename` (`572–737 tok/s`) and `127.5K` cold prefill (`44.5–45.3 s`) by `2.3×–3.5×`. On ultra-long cold prefill and wide concurrency, Blackwell `sm_121a`'s native 4-bit `mxf4nvf4` Tensor Cores + `INT8` KV retain a `~1.19×–1.27×` compute/bandwidth advantage over M5's 16-bit `matmul2d` (which dequantizes `Q8` tiles to `BF16` in SRAM with `BF16` KV).
- **Changed-question reuse (structural boundary alignment)**: Both engines checkpoint recurrent GDN state and CoW QSA pages at document-to-question boundaries (`26` uncached suffix tokens on `127.5K`), converging changed-question TTFT to `~47–69 ms`.

### 4. Precision Loss vs Throughput Positioning (`Full BF16 LL12` vs `MLX-8bit` / `FP8` vs `NVFP4`)

- **Zero-Loss Option**: Under a strict **100% zero-precision-loss** requirement, **Full `BF16` with bit-exact lossless `LL12`** remains the optimal choice on M5 Max (no `FP8` / `MXFP8` format is lossless), reaching **`101.9–120.1 tok/s`** on single-stream Q&A and **`501.4 tok/s`** on `Code Rename` under `--backend direct`.
- **Near-Lossless High-Throughput Option (`MLX-8bit`)**: Running [`AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit) (`Q8_G64`, `93.98%` top-1 agreement vs BF16), `--backend direct` reaches **`182.95 tok/s`** (`42.71 ms` TTFT) on Chinese `C=1`, **`140.39–155.77 tok/s`** on English `C=1`, and **`654.73 tok/s`** median on `Code Rename`.

| Dimension | M5 Max `Full BF16 LL12` | M5 Max `MLX-8bit` (`Q8_G64` Affine) | RTX Spark `NVFP4` (`E2M1` + `INT8` KV) | Explanation |
| --- | --- | --- | --- | --- |
| **Bitwidth & Discrete Levels** | `16-bit` full float (`12.13 bit` lossless), **65,280** float values | `8-bit` uniform affine + 64-elem `scale/bias` (`8.50 bit`), **256** levels | `4-bit` float + 16-elem scale (`4.50 bit`), **only 16 levels** | **8-bit and 4-bit loss are an order of magnitude apart**: 4-bit has only 8 positive levels, increasing quantization MSE by **`~16×+`** |
| **Quality / Loss Tier** | **0-loss baseline** (32.2B MoE params `0-bit` mismatch) | **Near-lossless tier** (`93.98%` top-1 match vs BF16 teacher, `~0.1%` eval delta) | **Noticeably lossy tier** (more sensitive on 256-choose-8 sparse MoE & refusal-ablation edits) | Proposal-side `Q4` only proposes candidate trees; every accepted token is verified by the full target |
| **GPU Residency & Pack Layout** | `52.35 GiB` pack + external `mmap` `38.15 GiB` BF16 PLE | **`57.09 GiB` self-contained pack** (incl. `20.27 GiB` GPU-resident Q8 PLE) | `33.12 GiB` `2-MiB` GPU large-page pack (incl. `10.73 GiB` PLE) | Both platforms support 1M logical context and `1.8–3.2 s` cold launch |
| **Single / Multi-Stream / 128K** | CN `C=1` `120.06`, Code `501.43`, `C=16` `270.12 tok/s`, `128K` `45.27 s` | CN `C=1` `182.95`, EN `140.39–155.77`, Code `654.73`, `C=16` `365.97 tok/s`, `128K` `44.49 s` | Direct / CUDA CN `C=1` `145.10 / 160.23`, Code `726.64 / 669.22`, `C=16` `344.28 / 431.66 tok/s`, `128K` `37.56 / 35.00 s` | Lossless BF16 exceeds `100–120 tok/s` single-stream; 8-bit pairs near-BF16 fidelity with fast `C=1` |

### 5. Why Use `MLX-8bit` Instead of `FP8` / `MXFP8` on Mac? (And Why Only `BF16 + LL12` Is Truly Lossless)

1. **The master checkpoint is native `BF16`; official `FP8` is lossy CUDA/vLLM post-training quantization (PTQ)**:
   - Upstream `Qwen/Qwen4-35B-A3B` and `OpenUncensored/Qwen4-35B-A3B-Uncensored` are published natively in `"dtype": "bfloat16"` with no lossless FP8 master; official `Qwen/Qwen4-35B-A3B-FP8` is post-trained dynamic `float8_e4m3fn` PTQ built for NVIDIA vLLM.
   - On Apple Silicon, **`MLX-8bit` (`Q8_G64` 8-bit affine)** is the native 8-bit format — offering **256 uniform levels + per-64-element `scale` and `bias`** (lower quantization error than 3-mantissa-bit `FP8 E4M3`'s 240 non-uniform values), supported natively across both `direct` and `metal` backends alongside **Full `BF16 + LL12`**.
2. **Mathematically, every 8-bit format (`FP8` / `MXFP8` / `MLX-8bit`) incurs rounding loss, whereas `LL12` is already at `BF16`'s lossless physical floor**:
   - `BF16` carries `1` sign bit + `8` exponent bits + **`7` mantissa bits**; `FP8 E4M3` / MLX `mxfp8` keeps only **`3` mantissa bits**, truncating **4 out of 7 mantissa bits**.
   - Our **[`LL12` codec](pack/sf_ll12_codec.hpp)** preserves the sign bit and **all `7` mantissa bits**, losslessly packing only the `99.976%` of exponents in `[110..124]` into `4 bits` (restoring the remaining `0.024%` bit-for-bit from an escape table — **`0 bit mismatch`** across `32,212,254,720` BF16 parameters) at **`12.13 bits/weight`**, the physical lossless floor for Full BF16.
3. **M5 Max (`MTLGPUFamilyApple10`) has no native hardware `FP8 × FP8` matrix multiply; MLX `mxfp8` is software dequantization**:
   - Probing Metal 4.1 `mpp::tensor_ops::matmul2d` and `MLX 0.32.5` on M5 Max confirms the Neural Accelerators natively execute `bfloat16`, `float16`, and `int8` integer tensor MMA, with **no** native `FP8 × FP8` floating-point MMA instruction; `mxfp8` still dequantizes back to 16-bit float on chip without gaining FP8 Tensor Core compute doubling.

### 6. Packing & Serving `AtomicChat MLX-8bit` Across `direct` & `metal` Backends

```sh
# 1. Download and pack AtomicChat MLX-8bit (~30s -> 57.09 GiB self-contained pack, 149 MiB peak CPU RSS)
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit \
    --local-dir "$HOME/llm/models/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit"
python3 pack/sf_pack_qwen4.py \
    --model "$HOME/llm/models/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit" \
    --threads 12 --output models/qwen4-atomicchat-8bit.sfpack

# 2. Launch MLX-8bit (defaults to --backend direct; pass --backend metal to switch to standard Metal)
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack --max-slots 16
scripts/serve-m5-qwen4.sh dflash2-tree --backend metal --pack models/qwen4-atomicchat-8bit.sfpack
```
