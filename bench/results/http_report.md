# `superfast` vs `oMLX 0.8.9` End-to-End Benchmark Report

Generated on `2026-12-26T22:49:47` for `qwen4-unbound-4bit-dflash2`.
Ratios use recorded oMLX measurements for matching workloads. A dash indicates no matching baseline.
- Hardware `Apple Mac Studio M3 Ultra (32-core CPU, 80-core GPU, 512 GiB RAM)`
- Engine `superfast-metal4-g15d-v1.0` (`spec_mode=dflash2-tree`, `max_slots=64`, capabilities=`['quant_affine', 'dflash2', 'mtp', 'skeleton_sam', 'copy_drafter', 'radix_cache', 'g15d_reg_direct']`)
- Smoke check (`smoke.py`) `PASS`
- Greedy golden exact text matches `5/8`

---

## 1. Single-Stream Speculative Decoding (`spec_ab.py`)

| Engine & Configuration | Prose (`256` tok, `tok/s`) | vs `oMLX 4b-dflash2` | vs `oMLX BF16-dflash2` | Code Edit (`~600` tok, `tok/s`) | vs `oMLX 4b-dflash2` | vs `oMLX BF16-dflash2` |
|---|---:|---:|---:|---:|---:|---:|
| **`superfast` (`dflash2-tree`)** | **119.5** | **0.83x** | **1.68x** | **462.2** | **1.17x** | **3.07x** |
| `oMLX 0.8.9` (`4bit` + `dflash2`) | 143.5 | 1.00x | **2.01x** | 394.0 | 1.00x | **2.61x** |
| `oMLX 0.8.9` (`4bit` + `mtp`) | 144.0 | **1.00x** | **2.02x** | 300.8 | **0.76x** | **2.00x** |
| `oMLX 0.8.9` (`4bit` + `none`) | 153.0 | **1.07x** | **2.15x** | 150.6 | **0.38x** | **1.00x** |
| `oMLX 0.8.9` (`BF16` + `dflash2`) | 71.3 | **0.50x** | 1.00x | 150.7 | **0.38x** | 1.00x |

## 2. Continuous-Batch Concurrent Decode Throughput (`bench.py decode`)

| Concurrency | `superfast` Per-Req (`tok/s`) | `superfast` Sum (`tok/s`) | `superfast` TTFT (`s`) | `oMLX 4b-dflash2` Sum (`tok/s`) | `oMLX 4b-none` Sum (`tok/s`) | Speedup vs `oMLX 4b-dflash2` | `superfast` wall (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 115.72 | **115.72** | 0.054 | 171.39 | 152.97 | **0.68x** | 114.22 |
| `C=2` | 89.99 | **179.98** | 0.026 | 180.66 | 222.12 | **1.00x** | 179.13 |
| `C=4` | 69.10 | **276.39** | 0.065 | 303.64 | 323.44 | **0.91x** | 270.08 |
| `C=8` | 42.72 | **341.79** | 0.097 | 412.28 | 391.32 | **0.83x** | 335.35 |
| `C=16` | 25.65 | **410.48** | 0.008 | - | - | - | 405.20 |
| `C=32` | 19.68 | **629.79** | 0.014 | - | - | - | 623.12 |
| `C=64` | 13.27 | **849.35** | 0.027 | - | - | - | 833.46 |

- A generation of `2000` tokens ran at **115.10 tok/s** (TTFT `0.001 s`) vs `oMLX 4b-dflash2` `168.94 tok/s` (**0.68x**)

## 3. Long-Context Cold Prefill & Follow-up Question (`bench.py context`)

| Target Size | Actual Tokens | `superfast` Cold Prefill (`tok/s`) | `oMLX 4b-df2` Prefill (`tok/s`) | Prefill Speedup | `superfast` Cached Re-Ask TTFT (`s`) | `oMLX` Re-Ask TTFT (`s`) | Re-Ask TTFT Speedup | `cached_tokens` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7500` | 7567 | **2121.6** | 2869.0 | **0.74x** | **0.0881** | 1.463 | **16.61x** | 7488 |
| `29300` | 29361 | **1996.1** | 2834.1 | **0.70x** | **0.0785** | 0.820 | **10.44x** | 29312 |
| `61300` | 61354 | **1919.0** | - | - | **0.0844** | - | - | 61312 |

## 4. 5-Turn `29300` Radix Prefix-Cache Multi-Turn Replay (`bench.py cache`)

| Turn | `superfast` TTFT (`ms`) | Effective Prompt (`tok/s`) | `cached_tokens` / `prompt_tokens` | `oMLX 0.8.9` TTFT (`ms`) | `oMLX` Cached | TTFT Speedup vs `oMLX` |
|---|---:|---:|---:|---:|---:|---:|
| 首次 | **14608.58** | **2011** | `0` / `29383` | 10326.0 | `0` | **0.71x** |
| 同一问题再问 | **2.19** | **13422258** | `29383` / `29383` | 515.0 | `29353` | **235.25x** |
| 换一个问题 | **84.65** | **347073** | `29312` / `29380` | 633.0 | `28672` | **7.48x** |
| 再换一个 | **85.69** | **342884** | `29312` / `29382` | 423.0 | `29334` | **4.94x** |
| 追加一轮对话 | **81.33** | **362056** | `29383` / `29446` | 405.0 | `29353` | **4.98x** |

## 5. OpenAI Predicted Outputs (`prediction`) & Engine Speculative Telemetry (`/metrics`)

- Code patch without a `prediction` hint ran at **363.2 tok/s**
- The same patch with a hint ran at **361.0 tok/s** (**0.99x** vs unhinted)
- Mean emitted tokens per engine step `7.104`
- Speculative draft acceptance rate `46.5%` (DFlash2: `4.5%`, Baker SAM: `18.4%`, Copy Drafter: `77.2%`)
- Radix prefix token hit rate `63.1%` (`130` hits / `20` misses)
