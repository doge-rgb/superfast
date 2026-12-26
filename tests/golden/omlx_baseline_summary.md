# oMLX 0.8.9 Isolated Baseline Benchmarks & Golden Reference Summary

- **Generated**: `2026-12-26T14:41:59` on `Apple Mac Studio M3 Ultra (32-core CPU, 80-core GPU, 512 GiB RAM)`
- **4-bit Model**: `nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit` (`30.404 GiB`, SHA-256 verified: `24/24`)
- **DFlash2 Drafter**: `quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent` (`0.736 GiB`)

## 1. Single-Stream Speculative Decoding A/B (`spec_ab.py`)

| Model & Mode | Prose Median (`tok/s`) | Prose TTFT (`s`) | Code Edit Median (`tok/s`) | Code TTFT (`s`) | Greedy Exact Match vs `none` |
|---|---:|---:|---:|---:|---:|
| `Unbound-MLX-4bit` (`none`) | **153.0** | 0.113 | **150.6** | 0.231 | baseline (8/8) |
| `Unbound-MLX-4bit` (`mtp`) | **144.0** | 0.11 | **300.8** | 0.224 | 8/8 |
| `Unbound-MLX-4bit` (`dflash2`) | **143.5** | 0.108 | **394.0** | 0.219 | 8/8 |
| `OpenUncensored-BF16` (`dflash2`) | **71.3** | 0.139 | **150.7** | 0.242 | 8/8 smoke ok |

## 2. Concurrent Decode Throughput (`bench.py decode`, 400 tok/req)

| Concurrency | `4bit-none` Per-Req (`tok/s`) | `4bit-none` Sum (`tok/s`) | `4bit-dflash2` Per-Req (`tok/s`) | `4bit-dflash2` Sum (`tok/s`) | `4bit-dflash2` TTFT (`s`) |
|---|---:|---:|---:|---:|---:|
| `C=1` | 152.97 | **152.97** | 171.39 | **171.39** | 0.116 |
| `C=2` | 111.06 | **222.12** | 90.33 | **180.66** | 0.163 |
| `C=4` | 80.86 | **323.44** | 75.91 | **303.64** | 0.323 |
| `C=8` | 48.92 | **391.32** | 51.53 | **412.28** | 0.52 |

- **Long Generation (`1x 2000` tok, `4bit-dflash2`)**: **168.94 tok/s** (TTFT `0.066 s`)

## 3. Long-Context Prefill & Prefix Cache (`4bit-dflash2`, `bench.py context` & `cache`)

| Context Tokens | Prefill Time (`s`) | Prefill Speed (`tok/s`) | Post-Read Decode (`tok/s`) | Cached Re-Ask TTFT (`s`) | Cached Tokens |
|---:|---:|---:|---:|---:|---:|
| 7551 | 2.632 | **2869.0** | 177.52 | **1.463** | 4096 |
| 29353 | 10.357 | **2834.1** | 151.73 | **0.82** | 28672 |

### 5-Turn `~29.3k` Prefix Cache Reuse (`bench.py cache`)

| Step | TTFT (`s`) | Prompt Tokens | Cached Tokens | Decode (`tok/s`) |
|---|---:|---:|---:|---:|
| 首次 | **10.326** | 29358 | 0 | 137.4 |
| 同一问题再问 | **0.515** | 29358 | 29353 | 129.86 |
| 换一个问题 | **0.633** | 29355 | 28672 | 96.21 |
| 再换一个 | **0.423** | 29357 | 29334 | 116.36 |
| 追加一轮对话 | **0.405** | 29421 | 29353 | 126.33 |
