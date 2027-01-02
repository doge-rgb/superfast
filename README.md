# superfast

**English** | [简体中文](README.zh-CN.md)

**superfast** is a zero-framework GPU inference engine for **Qwen4-35B-A3B** on **Apple M5 Max (`MTLGPUFamilyApple10` · 40-core GPU · 128 GiB UMA)** built in C++20/ObjC++, Metal 4.1, and `std`-only Rust (zero MLX, PyTorch, or llama.cpp). Its default `Direct-M5` backend drives M5's Per-Core Neural Accelerators directly via `mpp::tensor_ops::matmul2d` (**`64.41 TFLOPS` BF16 / `533.96 GB/s` sustained UMA**, alongside a `BACKEND=metal` reference build), supporting **`MLX-8bit (Q8_G64)`** and **lossless `0-bit` `Full BF16 + LL12`**, **DFlash2**, `1M` logical / `512K` physical paged KV, `16` concurrent slots, and OpenAI / Anthropic tool-calling APIs.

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

Matched 80-request (`--tag m5-1227-1448`) comparison against [`doge-rgb/superfast-blackwell`](https://github.com/doge-rgb/superfast-blackwell) (`Zero-CUDA Direct` `f323607`, RTX Spark GB10B · 128 GiB · `NVFP4 + INT8 KV`):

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

## Physical Roofline & Precision Impact (`MLX-8bit` vs. `Full BF16` vs. `NVFP4`)

![Qwen4-35B-A3B Single-Host Physical Roofline & Working Points (M5 Max MLX-8bit vs. RTX Spark NVFP4)](docs/assets/roofline-en.svg)

| Metric | MLX-8bit Limit | MLX-8bit Measured | 8-bit Squeeze | BF16+LL12 Limit | BF16+LL12 Measured | BF16 Squeeze |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M=1` step latency, ms | 6.90 | **8.25** | **83.7%** | 10.32 | **12.05** | **85.7%** |
| `M=2` step latency, ms | 7.55 | **8.87** | **85.1%** | 11.50 | **13.78** | **83.5%** |
| `M=4` step latency, ms | 8.73 | **11.33** | 77.1% | 14.12 | **16.70** | **84.5%** |
| `M=8` step latency, ms | 9.84 | **16.44** | 59.9% | 17.01 | **21.33** | **79.7%** |
| `M=12` step latency, ms | 11.40 | **22.72** | 50.2% | 18.98 | **26.44** | **71.8%** |
| `M=16` step latency, ms | 11.80 | **29.91** | 39.5% | 20.53 | **32.68** | **62.8%** |
| `M=1` mandatory traffic, GB | 3.69 | 3.69 | — | 5.51 | 5.51 | — |
| `M=16` mandatory traffic, GB | 6.30 | 6.30 | — | 10.96 | 10.96 | — |
| `M=4096` cold prefill chunk, ms | 373.51 | **1,080.06** | **34.6%** | 373.51 | **1,187.50** | **31.4%** |
| `M=4096` sustained compute, TFLOPS | 64.41 | **22.28** | **34.6%** | 64.41 | **20.26** | **31.4%** |

### Quantitative Impact on Model Fidelity, Decode Speed & TTFT

| Metric | M5 Max MLX-8bit | M5 Max Full BF16+LL12 | RTX Spark GB10B NVFP4 | M5 vs. Spark (8-bit / BF16) |
| --- | ---: | ---: | ---: | ---: |
| Weight width / KV width, bit | 8.50 / **16** | 12.14 / **16** | **4.50** / 8 | 1.89× / 2.70× *(weight bits)* |
| Quantization levels per group | **256** | **65,536** *(0-bit)* | 16 | **16.00×** / **4,096×** |
| Measured weight RMSE vs. BF16 | 0.53%–0.86% | **0.00%** | 9.19%–9.48% | **11×–17× lower** / **0** |
| Measured weight SQNR, dB | 41.3–45.4 | **∞** | 20.5–20.7 | **+20.8 to +24.7 dB** / **∞** |
| Full-vocab KLD vs. BF16 teacher, nats | 0.03299 | **0.00000** | *4-bit tier ~0.077–0.111* | — |
| Top-1 token match vs. BF16 teacher | 93.98% | **100.00%** | *4-bit tier ~88.0%–90.3%* | — |
| 80-req outputs closer to lossless BF16 | **53 / 80** | **80 / 80** | 25 / 80 *(2 ties)* | **2.12×** / — |
| `Code Rename` / Tool-calling accuracy | **2/2** · **3/3** | **2/2** · **3/3** | **2/2** · **3/3** | 1.00× / 1.00× |
| `portable` mean accepted len, tok/step | 4.52 | **4.65** | — | — |
| `llm/C1` accepted len / step time, tok · ms | 2.93 / **15.93** | **3.14** / 25.38 | — / 18.61 *(M=8)* | — / **1.17×** |
| `llm/C1` pure decode / E2E speed, tok/s | **184.14 / 180.98** | 123.78 / 121.91 | 163.40 / 159.31 | **1.14×** / 0.77× |
| `Story` accepted len / step time, tok · ms | 1.85 / **12.52** | **1.89** / 18.24 | — / 16.17 *(M=4)* | — / **1.29×** |
| `Story` E2E speed, tok/s | **148.00** | 102.77 | 101.80 | **1.45×** / **1.01×** |
| `Code Rename` accepted / cached E2E, tok · tok/s | **37.25** / 724.74 | **37.25** / 572.23 | — / **839.69** | 0.86× / 0.68× |
| `127.5K` pure decode (repeat / re-ask), tok/s | **119.42** / 99.76 | 97.46 / 81.67 | 113.58 / **110.65** | 1.05× / 0.90× |
| Sustained BW / BW per bit, GB/s · (GB/s)/bit | **533.96 / 62.82** | **533.96** / 43.98 | 250.00 / 55.56 | **2.14× / 1.13×** |
| `M=1 / M=8 / M=16` limit squeezed | 83.7% / 59.9% / 39.5% | 85.7% / 79.7% / 62.8% | **91.7% / 93.9% / 94.0%** | — |
| Short-prompt `llm/C1` TTFT (BW-bound), ms | **43.14** | 57.40 | 63.95 | **1.48×** / **1.11×** |
| `127.5K` changed-question TTFT (BW-bound), ms | **58.42** | 66.71 | 65.94 | **1.13×** / 0.99× |
| Multi-stream `llm/C8` / `C16` median TTFT, ms | **57.05** / 433.85 | 97.92 / 431.64 | 83.24 / **191.20** | **1.46×** / 0.44× |
| `127.5K` cold prefill TTFT (compute-bound), ms | 44,544.16 | 44,828.84 | **37,610.89** | 0.84× / 0.84× |

- **Model Fidelity & Speculative Acceptance**: `Q8_G64` cuts weight reconstruction error by **`11×–17×`** vs. `NVFP4` (`0.53%–0.86%` RMSE / `41.3–45.4 dB` vs. `9.19%–9.48%` / `20.5–20.7 dB`), holds `KLD = 0.03299` (`93.98%` Top-1 vs. BF16 teacher), stays closer to lossless BF16 on **`53/80` requests**, and keeps unquantized **`BF16` KV**; because the DFlash2 drafter is BF16-distilled, 8-bit logit drift trims accepted tokens/step by only **`2.1%–6.7%`** (`2.93` vs. `3.14` on `llm/C1`, `0%` loss at **`37.25 tok/step`** on `Code Rename`).
- **Decode & E2E Speed (`tok/step ÷ ms/step`)**: At `M ≤ 8`, `MLX-8bit` cuts step latency by **`31%–37%`** vs. `BF16` (`15.93` vs. `25.38 ms`), easily outweighing `6.7%` fewer accepted tokens/step to boost `llm/C1` E2E by **`+48.5%`** (`180.98` vs. `121.91 tok/s`) and beat `Spark NVFP4` (`159.31`) via **`62.82` vs. `55.56 (GB/s)/bit`**; at `M > 16` (`Code Rename`), Spark's zero-unpack `FP4` Tensor Cores win (`839.69` vs. `724.74`), while at `127.5K` decode Spark's `INT8` KV halves KV traffic (`110.7 tok/s`) vs. M5's lossless `BF16` KV (`99.8–119.4 tok/s`).
- **Two-Regime TTFT Physics (`120.6 FLOP/B` M5 Ridge Point)**: Short prompts and `7.5K–127.5K` changed questions (`M = 36..90`) sit below the ridge point in the **weight-bandwidth-bound** regime, where `MLX-8bit` cuts TTFT by **`25%–33%`** (`43.14 ms` / `58.42 ms`, fastest overall); `127.5K` cold prefill (`M = 4096`) sits far above the ridge point in the **compute + 30-layer GDN serial recurrence** regime, where both M5 precisions unpack into the same `64.41 TFLOPS` `BF16 matmul2d` array — making M5 cold TTFT nearly precision-invariant (**`44.54 s` vs. `44.83 s`, `0.64%` gap**) while Spark's native `FP4` Tensor Cores lead on cold prefill (`37.61 s`) and `C=16` burst (`191.2 ms`).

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
