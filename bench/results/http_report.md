# `superfast` vs `oMLX 0.8.9` End-to-End Benchmark Report

Generated on `2026-12-27T01:53:25` for `qwen4-unbound-4bit-dflash2`.
Ratios use recorded oMLX measurements for matching workloads. A dash indicates no matching baseline.
- Hardware `Apple Mac Studio M3 Ultra (32-core CPU, 80-core GPU, 512 GiB RAM)`
- Engine `superfast-metal4-g15d-v1.0` (`spec_mode=dflash2-tree`, `max_slots=64`, capabilities=`['quant_affine', 'dflash2', 'mtp', 'skeleton_sam', 'copy_drafter', 'radix_cache', 'g15d_reg_direct']`)
- Smoke check (`smoke.py`) `PASS`
- Greedy golden exact text matches `5/8`

---

## 1. Single-Stream Speculative Decoding (`spec_ab.py`)

| Engine & Configuration | Prose (`256` tok, `tok/s`) | vs `oMLX 4b-dflash2` | Code Edit (`~600` tok, `tok/s`) | vs `oMLX 4b-dflash2` |
|---|---:|---:|---:|---:|
| **`superfast` (`dflash2-tree`)** | **127.3** | **0.89x** | **580.4** | **1.47x** |
| `oMLX 0.8.9` (`4bit` + `dflash2`) | 143.5 | 1.00x | 394.0 | 1.00x |
| `oMLX 0.8.9` (`4bit` + `mtp`) | 144.0 | **1.00x** | 300.8 | **0.76x** |
| `oMLX 0.8.9` (`4bit` + `none`) | 153.0 | **1.07x** | 150.6 | **0.38x** |

## 2. Continuous-Batch Concurrent Decode Throughput (`bench.py decode`)

| Concurrency | `superfast` Per-Req (`tok/s`) | `superfast` Sum (`tok/s`) | `superfast` TTFT (`s`) | `oMLX 4b-dflash2` Sum (`tok/s`) | `oMLX 4b-none` Sum (`tok/s`) | Speedup vs `oMLX 4b-dflash2` | `superfast` wall (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C=1` | 135.63 | **135.63** | 0.052 | 171.39 | 152.97 | **0.79x** | 133.60 |
| `C=2` | 99.28 | **198.57** | 0.025 | 180.66 | 222.12 | **1.10x** | 195.82 |
| `C=4` | 80.59 | **322.38** | 0.040 | 303.64 | 323.44 | **1.06x** | 319.19 |
| `C=8` | 57.50 | **460.03** | 0.094 | 412.28 | 391.32 | **1.12x** | 442.44 |
| `C=16` | 34.84 | **557.41** | 0.007 | - | - | - | 552.51 |
| `C=32` | 19.76 | **632.37** | 0.013 | - | - | - | 621.88 |
| `C=64` | 13.70 | **876.75** | 0.026 | - | - | - | 868.77 |

- A generation of `2000` tokens ran at **130.55 tok/s** (TTFT `0.001 s`) vs `oMLX 4b-dflash2` `168.94 tok/s` (**0.77x**)

## 3. Long-Context Cold Prefill & Follow-up Question (`bench.py context`)

| Target Size | Actual Tokens | `superfast` Cold Prefill (`tok/s`) | `oMLX 4b-df2` Prefill (`tok/s`) | Prefill Speedup | `superfast` Cached Re-Ask TTFT (`s`) | `oMLX` Re-Ask TTFT (`s`) | Re-Ask TTFT Speedup | `cached_tokens` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `7500` | 7567 | **3004.1** | 2869.0 | **1.05x** | **0.0897** | 1.463 | **16.30x** | 7488 |
| `29300` | 29361 | **2926.0** | 2834.1 | **1.03x** | **0.0855** | 0.820 | **9.59x** | 29312 |
| `61300` | 61354 | **2766.8** | - | - | **0.0902** | - | - | 61312 |

## 4. 5-Turn `29300` Radix Prefix-Cache Multi-Turn Replay (`bench.py cache`)

| Turn | `superfast` TTFT (`ms`) | Effective Prompt (`tok/s`) | `cached_tokens` / `prompt_tokens` | `oMLX 0.8.9` TTFT (`ms`) | `oMLX` Cached | TTFT Speedup vs `oMLX` |
|---|---:|---:|---:|---:|---:|---:|
| 首次 | **10020.96** | **2932** | `0` / `29383` | 10326.0 | `0` | **1.03x** |
| 同一问题再问 | **2.06** | **14275720** | `29383` / `29383` | 515.0 | `29353` | **250.21x** |
| 换一个问题 | **89.42** | **328551** | `29312` / `29380` | 633.0 | `28672` | **7.08x** |
| 再换一个 | **90.04** | **326314** | `29312` / `29382` | 423.0 | `29334` | **4.70x** |
| 追加一轮对话 | **86.59** | **340034** | `29383` / `29445` | 405.0 | `29353` | **4.68x** |

## 5. OpenAI Predicted Outputs (`prediction`) & Engine Speculative Telemetry (`/metrics`)

- Code patch without a `prediction` hint ran at **477.3 tok/s**
- The same patch with a hint ran at **481.3 tok/s** (**1.01x** vs unhinted)
- Mean emitted tokens per engine step `8.929`
- Speculative draft acceptance rate `42.4%` (DFlash2: `47.3%`, Baker SAM: `9.3%`, Copy Drafter: `43.3%`)
- Radix prefix token hit rate `63.1%` (`130` hits / `20` misses)

## 6. Separate greedy Story probe

Of 66 accepted tokens, 65 came from DFlash2 (98.5%). The request emitted 256 tokens in 190 steps (1.347 tokens/step).
