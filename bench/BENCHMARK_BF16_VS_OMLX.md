# Full BF16 @ 1M Context HTTP & Direct Decode Benchmarks (Apple M3 Ultra)

Paired comparison ([results/bf16_vs_omlx.json](results/bf16_vs_omlx.json)) on Apple Mac Studio (M3 Ultra, 80 GPU cores, 512 GiB unified memory) at the native **1M (`1,048,576`-token)** context window using identical `OpenUncensored/Qwen4-35B-A3B-Uncensored` BF16 target bytes and `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft weights (`--spec-mode dflash2-tree --max-slots 64 --max-model-len 1048576 --kv-pool-tokens 1048576 --max-verify-rows 48`).

## 1. Time to First Token — TTFT (ms)

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Story (`C=1`) cold / cached repeat, ms | **62.81 / 1.99** | 78.39 / 77.22 | **1.25× / 38.81×** |
| New Python (`C=1`) / C++20 refactor (`C=1` cold), ms | **72.85 / 186.62** | 80.97 / 303.02 | **1.11× / 1.62×** |
| Code rename (`C=1`) cached repeat, ms | **2.00** | 86.88 | **43.38×** |
| `7.5k` cold / changed question, ms | **2,441.67 / 111.01** | 2,701.80 / 1,504.37 | **1.11× / 13.55×** |
| `29.3k` cold / changed question, ms | **9,680.90 / 115.55** | 10,629.86 / 927.32 | **1.10× / 8.03×** |
| `29.3k` follow-up / exact repeat, ms | **75.94 / 2.30** | 445.67 / 456.97 | **5.87× / 198.91×** |
| `146.6k` changed question / exact repeat, ms | **139.98 / 15.31** | 3,338.57 / 1,218.05 | **23.85× / 79.57×** |
| `C=8` / `C=16` / `C=32` batch mean TTFT, ms | **91.02 / 12.62 / 25.27** | 526.20 / 5,639.60 / 16,638.47 | **5.78× / 447.05× / 658.47×** |
| `C=64` batch mean TTFT, ms | **46.73** | Failed (`32 >= 32` queue full) | **64/64 served vs 30 rejected** |

## 2. Single-Stream End-to-End Speed — `C=1` E2E & Decode (tok/s)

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

## 3. Multi-Stream Concurrent End-to-End Speed — `C=2..64` Wall E2E (tok/s)

| Concurrency | superfast (1M) Wall / Sum | oMLX 0.8.9 (1M) Wall / Sum | Wall E2E Speedup |
| --- | ---: | ---: | ---: |
| `C=2`, tok/s | **147.43 / 168.43** | 99.18 / 110.31 | **1.49×** |
| `C=4`, tok/s | **200.97 / 204.38** | 130.70 / 150.49 | **1.54×** |
| `C=8`, tok/s | **279.11 / 282.11** | 175.47 / 226.90 | **1.59×** |
| `C=16`, tok/s | **507.22 / 509.04** | 182.70 / 435.97 | **2.78×** |
| `C=32`, tok/s | **809.81 / 811.19** | 180.52 / 843.61 | **4.49×** |
| `C=64`, tok/s | **907.71 / 907.82** | Failed (`32 >= 32` queue full) | **4.97×** vs oMLX `182.70` peak |

## 4. Cold Startup, Cold Prefill & Direct C ABI (`C=1` & `C=2`, Greedy, Cache Off)

- **Cold startup to ready:** `superfast` **10.0 s** vs `oMLX 0.8.9` 41.0 s (**4.10×**).
- **Cold prefill (`7.5k` / `29.3k` / `146.6k`):** `superfast` **3,103.62 / 3,030.41 / 2,476.11 tok/s** vs `oMLX 0.8.9` 2,804.79 / 2,788.73 / 2,615.47 tok/s (**1.11× / 1.09× / 0.95×**).

| Direct C ABI Workload | `C=1` tok/s | `C=1` tok/step | `C=2` aggregate tok/s | `C=2` tok/step |
| --- | ---: | ---: | ---: | ---: |
| Story | **116.36** | 2.06 | **158.88** | 3.19 |
| General essay | **142.90** | 2.87 | **150.46** | 3.25 |
| New Python (LRU / LFU) | **195.90** | 4.55 | **235.31** | 5.80 |
| C++20 refactor | **977.06** | 43.44 | **984.39** | 38.95 |
| Code rename | **961.83** | 45.85 | **998.45** | 39.73 |

## Reproduce

```sh
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:8004 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m-20261227 --extended --metrics --extra-code \
    --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --full-context --output bench/results/paired_c12.json
```
