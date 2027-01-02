# superfast

**English** | [简体中文](README.zh-CN.md)

**superfast** is a zero-framework low-level GPU inference engine for **Qwen4-35B-A3B** on **Apple M5 Max (`MTLGPUFamilyApple10` · 40-core GPU · 128 GiB Unified Memory)** — written in C++20/ObjC++, Metal 4.1, and `std`-only Rust without MLX, oMLX, MPSGraph, PyTorch, or llama.cpp. By default (`BACKEND=direct`), it bypasses legacy Metal 3 `simdgroup_matrix` (`15.11 TFLOPS`) to drive M5's 40 Per-Core Neural Accelerators directly via `mpp::tensor_ops::matmul2d` (`64.41 TFLOPS` BF16 / `126.21 TOPS` INT8 sustained; `533.96 GB/s` measured sustained UMA read vs. `546.0 GB/s` theoretical peak), while keeping a side-by-side `BACKEND=metal` reference build. It runs both **`MLX-8bit` (`Q8_G64`)** and **100% lossless `0-bit` `Full BF16 + LL12`** with **DFlash2**, native **1M-token (`1,048,576`)** logical context (`512K` physical paged KV pool), `16` concurrent slots, structure-aware CoW Radix `GDN+QSA` snapshots, and full OpenAI (`/v1/chat/completions`, `/v1/responses`) & Anthropic (`/v1/messages`, `/v1/messages/count_tokens`) tool-calling compatibility.

Benchmark prompts & reproducible fixtures: [Full Prompt Sheet](bench/PROMPTS_M5_HORIZONTAL.md) · [Portable Prompt JSON](tests/golden/m5_horizontal_prompts.json) · [Long-Context Corpus Slices](tests/golden/qwen4_bench_docs.json) · [Zero-Dependency SSE Client](bench/paired_m5.py) · [Archived Raw Results](bench/results/m5_max_128g_final/)

<!-- same-machine-table -->

| Workload | superfast MLX-8bit (DFlash2) | superfast Full BF16+LL12 (DFlash2) | superfast Full BF16+LL12 (MTP) | oMLX 0.8.5 (Full BF16 MTP=1) | Speedup vs. oMLX (8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Startup to `/health` 200 (`c16` / `portable`), s | **1.97** / 2.00 | 3.46 / 6.97 | 3.50 / 3.45 | 18.24 | **9.12×** / 5.27× |
| Peak process RSS (`portable` / `long128`), GiB | 59.95 / 59.88 | 63.73 / 66.45 | 62.57 / 65.54 | **57.82** / **45.96** | — |
| Explicit Metal buffers (8 / 16 slots, 512K KV), GiB | 73.01 / 73.57 | 73.83 / 74.39 | **72.79** / **73.35** | — | — |
| `llm/C1` Chinese · E2E, tok/s | **180.98** | 121.91 | 98.70 | 27.24 | **6.64×** / 4.48× |
| `llm/C1` Chinese · TTFT, ms | **43.14** | 57.40 | 54.21 | 447.44 | **10.37×** / 7.79× |
| `sf/C1` English · E2E, tok/s | **133.94** | 96.83 | 93.25 | 26.97 | **4.97×** / 3.59× |
| `sf/C1` English · TTFT, ms | **60.35** | 69.34 | 72.20 | 448.20 | **7.43×** / 6.46× |
| `Story` · first TTFT, ms | **43.42** | 53.79 | 52.63 | 186.05 | **4.29×** / 3.46× |
| `Story` ×3 median · E2E, tok/s | **148.00** | 102.77 | 91.11 | 19.48 | **7.60×** / 5.28× |
| `Story` · cached repeat TTFT (run 2 / 3), ms | **2.12** / **2.04** | 2.89 / 3.10 | 2.96 / 3.07 | 469.00 / 371.50 | **221.50×** / 162.14× |
| `Code Rename` · first E2E, tok/s | **545.10** | 428.44 | 433.78 | 37.03 | **14.72×** / 11.57× |
| `Code Rename` · first TTFT, ms | **265.82** | 332.43 | 274.65 | 630.74 | **2.37×** / 1.90× |
| `Code Rename` · cached repeat E2E, tok/s | **724.74** | 572.23 | 546.17 | 56.29 | **12.88×** / 10.17× |
| `Code Rename` · cached repeat TTFT, ms | **2.18** | 3.08 | 2.64 | 502.60 | **230.28×** / 163.01× |
| `llm/C2` E2E, tok/s | **190.62** | 157.37 | 138.64 | 35.17 | **5.42×** / 4.47× |
| `llm/C2` median TTFT, ms | **25.80** | 30.38 | 30.72 | 960.79 | **37.24×** / 31.63× |
| `llm/C4` E2E, tok/s | **232.90** | 155.74 | 173.72 | 53.78 | **4.33×** / 2.90× |
| `llm/C4` median TTFT, ms | 57.29 | 51.82 | **33.97** | 1,659.45 | 28.96× / **32.03×** |
| `llm/C8` E2E, tok/s | **270.63** | 218.70 | 224.36 | 60.40 | **4.48×** / 3.62× |
| `llm/C8` median TTFT, ms | 57.05 | 97.92 | **36.76** | 2,053.70 | **36.00×** / 20.97× |
| `llm/C16` E2E, tok/s | **378.81** | 292.95 | 287.67 | — *(max C=8)* | **6.27×** / 4.85× *(vs. C=8)* |
| `llm/C16` median TTFT, ms | 433.85 | **431.64** | 494.00 | — *(max C=8)* | — |
| `sf/C2` E2E, tok/s | **156.28** | 115.57 | 125.87 | 34.73 | **4.50×** / 3.33× |
| `sf/C2` median TTFT, ms | 32.91 | **31.34** | 32.60 | 573.08 | 17.41× / **18.29×** |
| `sf/C4` E2E, tok/s | **217.62** | 149.50 | 166.05 | 61.29 | **3.55×** / 2.44× |
| `sf/C4` median TTFT, ms | 59.54 | **55.06** | 69.66 | 1,399.51 | 23.51× / **25.42×** |
| `sf/C8` E2E, tok/s | **257.35** | 194.89 | 202.15 | 85.38 | **3.01×** / 2.28× |
| `sf/C8` median TTFT, ms | 100.91 | 100.25 | **87.14** | 1,317.41 | 13.06× / **13.14×** |
| `sf/C16` E2E, tok/s | **323.75** | 251.70 | 251.26 | — *(max C=8)* | **3.79×** / 2.95× *(vs. C=8)* |
| `sf/C16` median TTFT, ms | 539.84 | 542.56 | **533.98** | — *(max C=8)* | — |
| `7.5K` cold TTFT, ms | 2,830.94 | 2,962.87 | **2,662.31** | 3,967.71 | **1.40×** / 1.34× |
| `7.5K` cold prefill, tok/s | 2,675.79 | 2,556.64 | **2,845.27** | 1,909.16 | **1.40×** / 1.34× |
| `29.3K` cold TTFT, ms | **10,611.76** | 10,737.33 | 10,678.20 | 13,755.99 | **1.30×** / 1.28× |
| `29.3K` cold prefill, tok/s | **2,767.97** | 2,735.60 | 2,750.74 | 2,135.29 | **1.30×** / 1.28× |
| `127.5K` cold TTFT, ms | **44,544.16** | 44,828.84 | 49,407.14 | 62,170.80 | **1.40×** / 1.39× |
| `127.5K` cold prefill, tok/s | **2,862.64** | 2,844.46 | 2,580.88 | 2,051.03 | **1.40×** / 1.39× |
| `29.3K` exact repeat TTFT, ms | 8.41 | **3.34** | 3.93 | 582.65 | 69.26× / **174.34×** |
| `127.5K` exact repeat TTFT, ms | **2.82** | 4.06 | 11.40 | 1,146.59 | **406.02×** / 282.50× |
| `7.5K` changed question TTFT, ms | **48.53** | 55.98 | 56.75 | 4,150.90 | **85.54×** / 74.15× |
| `29.3K` changed question (`reask` / `change_1`) TTFT, ms | 165.48 / **47.96** | **54.86** / 61.10 | 55.55 / 63.20 | 3,253.93 / 2,964.50 | **61.82×** / **59.31×** |
| `127.5K` changed question TTFT, ms | **58.42** | 66.71 | 73.12 | 3,996.53 | **68.42×** / 59.91× |
| `29.3K` multi-turn follow-up TTFT, ms | **81.89** | 103.29 | 109.09 | 632.62 | **7.73×** / 6.12× |
| Lossless `LL12` bit errors (32.2B words) | — *(8-bit affine)* | **0** | **0** | — | — |
| Cross-mode exact output SHA-256 (`DFlash2` vs. `MTP`) | — | **78/80** | **78/80** | — | — |
| Tool-calling (`Chat SSE` + `Responses` + `Anthropic SSE`) | **3/3** | **3/3** | **3/3** | — | — |

<!-- /same-machine-table -->

## Cross-Device Comparison vs. NVIDIA Blackwell GB10B (`Zero-CUDA Direct`)

Direct 80-request (`--tag m5-1227-1448`: `portable` 45 + `c16` 32 + `long128` 3, `100%` matched request SHA-256 and prompt token counts) comparison against [`doge-rgb/superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell) (`Zero-CUDA Direct` commit `f323607` on RTX Spark GB10B `sm_121a`, 128 GiB LPDDR5X, `NVFP4 + INT8 KV`):

<!-- cross-device-table -->

| Workload | M5 Max MLX-8bit (Direct) | M5 Max Full BF16+LL12 (Direct) | RTX Spark GB10B Zero-CUDA (NVFP4) | M5 vs. Spark Ratio (8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: |
| Startup to `/health` 200 (`portable` / `c16`), s | 2.00 / 1.97 | 6.97 / 3.46 | **1.88** / 2.01 | 0.94× / 0.27× *(c16: 1.02× / 0.58×)* |
| Peak process RSS (`portable` / `c16`), GiB | 59.95 / 60.42 | 63.73 / 57.56 | **57.50** / **56.93** | 1.04× / 1.11× *(RSS ratio)* |
| `llm/C1` E2E, tok/s | **180.98** | 121.91 | 159.31 | **1.14×** / 0.77× |
| `llm/C1` TTFT, ms | **43.14** | 57.40 | 63.95 | **1.48×** / 1.11× |
| `sf/C1` E2E, tok/s | **133.94** | 96.83 | 115.84 | **1.16×** / 0.84× |
| `sf/C1` TTFT, ms | **60.35** | 69.34 | 74.16 | **1.23×** / 1.07× |
| `Story` · first TTFT, ms | **43.42** | 53.79 | 60.07 | **1.38×** / 1.12× |
| `Story` ×3 median · E2E, tok/s | **148.00** | 102.77 | 101.80 | **1.45×** / **1.01×** |
| `Story` · cached repeat TTFT (run 2 / 3), ms | **2.12** / **2.04** | 2.89 / 3.10 | 3.79 / 3.31 | **1.79×** / 1.31× |
| `Code Rename` · first E2E, tok/s | 545.10 | 428.44 | **631.79** | 0.86× / 0.68× |
| `Code Rename` · first TTFT, ms | 265.82 | 332.43 | **244.75** | 0.92× / 0.74× |
| `Code Rename` · cached repeat E2E, tok/s | 724.74 | 572.23 | **839.69** | 0.86× / 0.68× |
| `Code Rename` · cached repeat TTFT, ms | **2.18** | 3.08 | 3.04 | **1.39×** / 0.99× |
| `llm/C2` E2E, tok/s | 190.62 | 157.37 | **193.53** | 0.99× / 0.81× |
| `llm/C2` median TTFT, ms | **25.80** | 30.38 | 36.16 | **1.40×** / 1.19× |
| `llm/C4` E2E, tok/s | 232.90 | 155.74 | **284.92** | 0.82× / 0.55× |
| `llm/C4` median TTFT, ms | 57.29 | 51.82 | **44.25** | 0.77× / 0.85× |
| `llm/C8` E2E, tok/s | **270.63** | 218.70 | 269.23 | **1.01×** / 0.81× |
| `llm/C8` median TTFT, ms | **57.05** | 97.92 | 83.24 | **1.46×** / 0.85× |
| `llm/C16` E2E, tok/s | **378.81** | 292.95 | 366.13 | **1.03×** / 0.80× |
| `llm/C16` median TTFT, ms | 433.85 | 431.64 | **191.20** | 0.44× / 0.44× |
| `sf/C2` E2E, tok/s | **156.28** | 115.57 | 148.47 | **1.05×** / 0.78× |
| `sf/C2` median TTFT, ms | 32.91 | **31.34** | 33.15 | 1.01× / **1.06×** |
| `sf/C4` E2E, tok/s | **217.62** | 149.50 | 213.45 | **1.02×** / 0.70× |
| `sf/C4` median TTFT, ms | 59.54 | 55.06 | **48.81** | 0.82× / 0.89× |
| `sf/C8` E2E, tok/s | **257.35** | 194.89 | 246.82 | **1.04×** / 0.79× |
| `sf/C8` median TTFT, ms | 100.91 | **100.25** | 143.43 | 1.42× / **1.43×** |
| `sf/C16` E2E, tok/s | 323.75 | 251.70 | **328.75** | 0.98× / 0.77× |
| `sf/C16` median TTFT, ms | 539.84 | 542.56 | **408.72** | 0.76× / 0.75× |
| `7.5K` cold TTFT, ms | 2,830.94 | 2,962.87 | **2,085.81** | 0.74× / 0.70× |
| `7.5K` cold prefill, tok/s | 2,675.79 | 2,556.64 | **3,631.69** | 0.74× / 0.70× |
| `29.3K` cold TTFT, ms | 10,611.76 | 10,737.33 | **7,775.29** | 0.73× / 0.72× |
| `29.3K` cold prefill, tok/s | 2,767.97 | 2,735.60 | **3,777.74** | 0.73× / 0.72× |
| `127.5K` cold TTFT, ms | 44,544.16 | 44,828.84 | **37,610.89** | 0.84× / 0.84× |
| `127.5K` cold prefill, tok/s | 2,862.64 | 2,844.46 | **3,390.35** | 0.84× / 0.84× |
| `29.3K` exact repeat TTFT, ms | 8.41 | 3.34 | **2.66** | 0.32× / 0.79× |
| `127.5K` exact repeat TTFT, ms | **2.82** | 4.06 | 5.74 | **2.03×** / 1.41× |
| `7.5K` changed question TTFT, ms | **48.53** | 55.98 | 52.28 | **1.08×** / 0.93× |
| `29.3K` changed question (`change_1`) TTFT, ms | **47.96** | 61.10 | 52.09 | **1.09×** / 0.85× |
| `127.5K` changed question TTFT, ms | **58.42** | 66.71 | 65.94 | **1.13×** / 0.99× |
| `29.3K` multi-turn follow-up TTFT, ms | 81.89 | 103.29 | **56.39** | 0.69× / 0.55× |

<!-- /cross-device-table -->

## Physical Roofline Analysis

![Apple M5 Max vs. Blackwell GB10B Physical Roofline](docs/assets/roofline-en.svg)

| Regime / Traffic | Physical Floor (`533.96 GB/s` sustained / `546.0 GB/s` peak UMA; `64.41 TFLOPS` BF16 MPP) | Measured (`superfast Direct-M5`) | Roofline Utilization & Remaining Physical Bottleneck |
| :--- | ---: | ---: | :--- |
| `M=1` verify (`U = 8` experts/layer; `3.69 GB` 8-bit / `5.51 GB` BF16) | `6.90 / 6.75 ms` (8-bit); `10.32 / 10.10 ms` (BF16) | **`8.25 ms`** (8-bit); **`12.05 ms`** (BF16) | **`83.7%` / `81.8%`** (8-bit); **`85.7%` / `83.8%`** (BF16) — 40-layer serial barrier edges & `60 MiB` FP32 GDN state R/W |
| `M=2..4` verify (`Story`, `U = 11.2–20.1`; `4.03–4.66 GB` 8-bit / `6.14–7.54 GB` BF16) | `7.55–8.73 ms` (8-bit); `11.50–14.12 ms` (BF16) | `8.87–11.33 ms` GPU (`Story` **`12.52 ms/step`**, **`148.00 tok/s`**); BF16 `13.78–16.70 ms` (**`18.24 ms/step`**, **`102.77 tok/s`**) | **`77.1%–85.1%`** (8-bit); **`83.5%–84.5%`** (BF16) — DFlash2 `0.74 GiB` proposal tail (`~1.3–1.9 ms`) overlapped via `MTLSharedEvent` |
| `M=8..12` verify (`llm/C1` & `sf/C1`, `U = 20.4–33.8`; `5.25–6.09 GB` 8-bit / `9.08–10.14 GB` BF16) | `9.84–11.40 ms` (8-bit); `17.01–18.98 ms` (BF16) | 8-bit `16.44–22.72 ms` (`llm/C1` **`180.98 tok/s`**); BF16 `21.33–26.44 ms` (`llm/C1` **`121.91 tok/s`**) | **`50.2%–59.9%`** (8-bit); **`71.8%–79.7%`** (BF16) — `0-ULP` vector MoE (`1–3` rows/expert) trades tensor tiling for exact greedy parity |
| `M=16` verify (`U = 28.2` 8-bit / `38.2` BF16; `6.30 GB` / `10.96 GB`) | `11.80 ms` (8-bit); `20.53 ms` (BF16) | `29.91 ms` (8-bit); `32.68 ms` (BF16) | `39.4%` (8-bit); **`62.8%`** (BF16) — sparse scattered `1–2`-token experts induce SLC cache-line amplification & SIMT dequant ALU overhead |
| Wide-chain edits (`Code Rename`, `M > 16` Copy/SAM `~37.3 tok/step`) | Switches dense & hot MoE tiles (`m_e ≥ 9`) to `64.41 TFLOPS` `matmul2d` | 8-bit **`545.10`** cold / **`724.74 tok/s`** cached; BF16 **`428.44`** / **`572.23 tok/s`** | **`12.88×–14.72×`** `oMLX` — bounded by target KV/GDN state commit across `37+` accepted tokens/step |
| Multi-stream `C=8..16` (`60 MiB/slot` FP32 GDN state + packed short prefill) | `0.94 GiB` (`C=16`) live FP32 GDN state R/W + `U(16) ≈ 38–55` experts/layer | `llm/C16` **`378.81`** (8-bit) / **`292.95 tok/s`** (BF16); `sf/C16` **`323.75`** / **`251.70 tok/s`** | Coalesced multi-slot GDN chains + packed `16`-slot MPP prefill (`4.85×–6.27×` `oMLX` 8-stream ceiling) |
| Cold prefill `M=4096` (`7.5K / 29.3K / 127.5K`, `24.06–24.74 TFLOP/chunk`) | Compute-bound: **`373.5–384.0 ms`** @ `64.41 TFLOPS` (vs. `64.3–92.5 ms` UMA BW floor) | `1,080–1,336 ms/chunk` (`127.5K`: **`2,862.64 tok/s`** 8-bit / **`2,844.46 tok/s`** BF16) | **`28.7%–34.6%`** of raw dense MPP peak (`18.5–22.3 TFLOPS` achieved) — sequential 30-layer GDN recurrence + `15.1 TFLOPS` `simdgroup_matrix` QSA + software weight unpack |

## `MLX-8bit (Q8_G64)` vs. `NVFP4`: Precision & Cross-Architecture Roofline Impact

| Dimension | Apple M5 Max · `MLX-8bit (Q8_G64)` | Apple M5 Max · `Full BF16 + LL12` | NVIDIA Blackwell GB10B · `NVFP4` ([`superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell)) |
| :--- | :--- | :--- | :--- |
| **Weight & KV Format** | `8-bit` affine (`group=64`, `8.50 bit/w`, `256` levels) + `BF16` KV | **Lossless `0-bit` error** (`~12.14 bit/w` Huffman/fixed `LL12` routed + `BF16` dense/KV) | `4-bit` `e2m1` float + `FP8` scale (`~4.50 bit/w`, `16` levels) + `INT8` KV |
| **Sustained Memory Bandwidth** | **`533.96 GB/s`** (`546.0 GB/s` theoretical, 512-bit LPDDR5X UMA) | **`533.96 GB/s`** (`546.0 GB/s` theoretical) | **`250.0 GB/s`** (`273.0 GB/s` theoretical, 256-bit LPDDR5X) |
| **Bandwidth ÷ Weight-Bit Ratio** | **`62.82 (GB/s)/bit`** (`1.13×` GB10B `NVFP4`) | `43.98 (GB/s)/bit` (`0.79×` GB10B `NVFP4`) | `55.56 (GB/s)/bit` |
| **Hardware Matrix Unit** | Apple10 Neural Accelerator `matmul2d`: **`64.41 TFLOPS`** BF16 / **`126.21 TOPS`** INT8 (software unpack to BF16) | Apple10 `matmul2d` **`64.41 TFLOPS`** BF16 (lossless `LL12 → BF16` register/TG decode) | `sm_121a` Tensor Core `mma.block_scale`: **native hardware `FP4` (`e2m1`) MMA** (`0` software dequant) |
| **`M ≤ 8` Bandwidth-Bound Decode** | **`8.25–16.44 ms`** (`Story` **`148.00`**, `llm/C1` **`180.98 tok/s`**) — **fastest** | `12.05–21.33 ms` (`Story` **`102.77`**, matches `NVFP4`!) | `13.03–18.61 ms` (`Story` `101.80`, `llm/C1` `159.31 tok/s`) |
| **`M ≥ 10` & `M=4096` Compute/Tile Regime** | `20.12–29.91 ms` (`M=10..16`); `127.5K` cold **`2,862.64 tok/s`** | `23.97–32.68 ms` (`M=10..16`); `127.5K` cold **`2,844.46 tok/s`** | **`19.66–21.58 ms`** (`M=10..16`); `127.5K` cold **`3,390.35 tok/s`** (`Code Rename` **`839.69 tok/s`**) |

1. **Why M5 `MLX-8bit` leads at `M ≤ 8` and `C = 1 / 8 / 16` (`62.8` vs. `55.6 (GB/s)/bit`)**: Although `Q8_G64` transfers `1.89×` more bits per weight than `NVFP4` (`8.50` vs. `4.50 bit/w`), M5 Max delivers **`2.14×` higher sustained UMA read bandwidth** (`533.96` vs. `250.0 GB/s`). In pure bandwidth-dominated small-tree decode (`M = 1..8`), M5 `MLX-8bit` therefore achieves a lower physical latency floor (`6.90–9.84 ms` vs. GB10B's `11.95–17.46 ms`), driving `14%–45%` higher open-ended single-stream speed (`llm/C1` `180.98` vs. `159.31`, `sf/C1` `133.94` vs. `115.84`, `Story` `148.00` vs. `101.80 tok/s`) and `378.81` vs. `366.13 tok/s` at `llm/C16` while retaining full 8-bit quantization fidelity and `BF16` KV cache precision.
2. **Why Blackwell `NVFP4` crosses over at `M ≥ 10`, `Code Rename`, and `127.5K` cold prefill**: `sm_121a` Tensor Cores consume `NVFP4` (`e2m1` + block scale) operands natively inside hardware matrix instructions, keeping `M = 12..16` grouped-expert verify flat (`20.24–21.58 ms`, `94%` of `250 GB/s`). Apple10's `matmul2d` hardware accepts `BF16/FP16` or `INT8`, so `superfast` preserves `0-ULP` SIMT vector reductions through `M = 16` and unpacks `Q8_G64`/`LL12` tiles into `BF16` Threadgroup memory for `M > 16` `matmul2d`. At `M = 4096`, cold prefill becomes strictly compute- and recurrence-bound rather than weight-bandwidth-bound — explaining why M5 `MLX-8bit` (`2,862.64 tok/s`) and `Full BF16 + LL12` (`2,844.46 tok/s`) converge within **`0.64%`**, while GB10B's native `FP4` Tensor Core throughput reaches `3,390.35 tok/s` (`1.18×`).
3. **Zero-loss `Full BF16 + LL12` sweet spot**: By compressing only BF16 exponent/mantissa entropy losslessly (`0` differing bits across `32,212,254,720` routed words), M5 Max runs bit-exact master `BF16` weights at `102.77–121.91 tok/s` (`C=1`) and `292.95 tok/s` (`C=16`) — matching `4-bit` `NVFP4` Spark on `Story` (`102.77` vs. `101.80 tok/s`) and outperforming same-machine `oMLX` by **`4.48×–14.72×`**.

## Quickstart & Reproducible Benchmarks

```sh
# 1. Build Direct-M5 (default -> bin/superfast-serve) and Metal reference (-> bin/metal-ref/superfast-serve)
make -j8 all cli && make -j8 BACKEND=metal all cli
make test-m5 && make test-kernels
export SF_PLE_ROOT="$HOME/llm/models/Qwen4-35B-A3B-Uncensored"

# 2. Launch one server at a time on 127.0.0.1:18080 (512K physical KV / 1M logical context)
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack   # Direct + MLX-8bit (Q8_G64)
scripts/serve-m5-qwen4.sh dflash2-tree                                              # Direct + Lossless Full BF16+LL12
scripts/serve-m5-qwen4.sh mtp                                                       # Direct + Full BF16+LL12 (MTP)

# 3. Run standard 80-request suites (portable: 45, c16: 32 with --max-slots 16, long128: 3) & regenerate SVGs
python3 -B bench/paired_m5.py run --suite portable --tag m5-1227-1448 --strategy dflash2-tree \
    --base-url http://127.0.0.1:18080 --model qwen4-35b-local --metrics --out out-portable.json
python3 -B bench/plot_roofline.py
```
