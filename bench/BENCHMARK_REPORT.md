# 4-bit HTTP & Direct Decode Benchmarks (Apple M3 Ultra)

Measured on Apple Mac Studio (M3 Ultra, 80 GPU cores, 512 GiB unified memory) using `qwen4-unbound-4bit-dflash2.sfpack` (`--spec-mode dflash2-tree --max-slots 64 --max-verify-rows 48`) against `oMLX 0.8.9` ([omlx_baseline_results.json](../tests/golden/omlx_baseline_results.json)). Raw HTTP output: [results/vs_omlx_4bit.json](results/vs_omlx_4bit.json) · 64-agent swarm & refactor suite: [BENCHMARK_100X_REPORT.md](BENCHMARK_100X_REPORT.md).

## Streaming HTTP vs oMLX 0.8.9

| Workload | superfast | oMLX 0.8.9 (`dflash2`) | oMLX 0.8.9 (`none`) | Speedup vs `dflash2` |
| --- | ---: | ---: | ---: | ---: |
| Story decode (`T=0`), tok/s | 143.34 | 143.50 | **153.00** | 0.999× |
| Story TTFT (cached repeat), ms | **1.30** | 108.00 | 113.00 | **82.77×** |
| Rename decode (`T=0`), tok/s | **987.79** | 394.00 | 150.60 | **2.51×** *(**6.56×** vs none)* |
| Rename TTFT, ms | **159.13** | 219.00 | 231.00 | **1.38×** |
| `C=1` (`T=1`) sum / wall, tok/s | **174.08 / 170.55** | 171.39 / 163.64 | 152.97 / 146.61 | **1.02× / 1.04×** |
| `C=2` (`T=1`) sum / wall, tok/s | **243.22** / 196.05 | 180.66 / 167.29 | 222.12 / **196.60** | **1.35× / 1.17×** |
| `C=4` (`T=1`) sum / wall, tok/s | **338.06 / 333.73** | 303.64 / 275.27 | 323.44 / 295.04 | **1.11× / 1.21×** |
| `C=8` (`T=1`) sum / wall, tok/s | **476.78 / 467.69** | 412.28 / 382.41 | 391.32 / 348.48 | **1.16× / 1.22×** |
| `C=16` (`T=1`) sum / wall, tok/s | **599.26 / 591.44** | — *(max C=8)* | — | **1.55×** vs C=8 wall |
| `C=32` (`T=1`) sum / wall, tok/s | **782.89 / 771.03** | — *(max C=8)* | — | **2.02×** vs C=8 wall |
| `C=64` (`T=1`) sum / wall, tok/s | **847.57 / 839.04** | — *(max C=8)* | — | **2.19×** vs C=8 wall |
| Long decode (2,000 tok, `T=1`), tok/s | 162.72 | **168.94** | — | 0.96× |
| Cold `7.5k` prefill, tok/s | **3,011.79** | 2,869.00 | — | **1.05×** |
| Changed `7.5k` TTFT, ms | **81.74** | 1,463.00 | — | **17.90×** |
| Cold `29.3k` prefill, tok/s | **2,938.34** | 2,834.10 | — | **1.04×** |
| Changed `29.3k` TTFT, ms | **74.96** | 820.00 | — | **10.94×** |
| Cold `61.3k` prefill, tok/s | **2,780.93** | — | — | — |
| Changed `61.3k` TTFT, ms | **108.32** | — | — | — |
| Cold `29.3k` cache TTFT, ms | **9,973.71** | 10,326.00 | — | **1.04×** |
| Repeat `29.3k` cache TTFT, ms | **2.13** | 515.00 | — | **241.79×** |
| `29.3k` changed question 1 TTFT, ms | **79.02** | 633.00 | — | **8.01×** |
| `29.3k` changed question 2 TTFT, ms | **79.37** | 423.00 | — | **5.33×** |
| Follow-up `29.3k` cache TTFT, ms | **57.01** | 405.00 | — | **7.10×** |

Across the timed Story requests, `superfast` emitted 768 tokens in 579 engine steps (**1.33 tokens/step**, ranging `141.89–151.17 tok/s`). On Rename, `superfast` emitted 1,194 tokens in 37 steps (**32.27 tokens/step**).

## Direct C ABI (`C=1` & `C=2`, Greedy, Prefix Cache Off)

Measured via [paired_c12.py](paired_c12.py) ([results/paired_c12.json](results/paired_c12.json)):

| Workload | `C=1` tok/s | `C=1` tok/step | `C=2` aggregate tok/s | `C=2` tok/step |
| --- | ---: | ---: | ---: | ---: |
| Story | **145.52** | 1.27 | **212.52** | 2.43 |
| General essay | **157.03** | 1.53 | **207.60** | 2.31 |
| New Python (LRU / LFU) | **215.53** | 2.87 | **320.52** | 5.48 |
| C++20 refactor | **625.66** | 16.29 | **886.82** | 27.82 |
| Code rename | **996.93** | 35.06 | **998.91** | 33.11 |

## Reproduce

```sh
make all cli && make test test-kernels test-verify
python3 -B bench/run_vs_omlx.py --launch --local-suite --max-verify-rows 48 --label 4bit
python3 -B bench/bench_100x_suite.py --launch --max-verify-rows 48 --concurrency 1,2,4,8,16,32,64
python3 -B bench/paired_c12.py --pack 4bit --output bench/results/c12_4bit.json
```
