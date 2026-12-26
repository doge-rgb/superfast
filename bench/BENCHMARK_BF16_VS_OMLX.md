# Full BF16 HTTP & Direct Decode Benchmarks (Apple M3 Ultra)

Paired comparison ([results/bf16_vs_omlx.json](results/bf16_vs_omlx.json)) on Apple Mac Studio (M3 Ultra, 80 GPU cores, 512 GiB unified memory) using identical `OpenUncensored/Qwen4-35B-A3B-Uncensored` BF16 target bytes and `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft weights (`--spec-mode dflash2-tree --max-slots 64 --max-verify-rows 48`, full BF16 target verifier). All 29 shared HTTP request hashes and token counts matched.

## Streaming HTTP vs oMLX 0.8.9

| Workload | superfast | oMLX 0.8.9 (`dflash2`) | Speedup |
| --- | ---: | ---: | ---: |
| Story decode, tok/s | **88.29** | 73.33 | **1.20×** |
| Story TTFT (cached repeat), ms | **3.12** | 141.88 | **45.49×** |
| Rename decode, tok/s | **705.89** | 216.35 | **3.26×** |
| Rename TTFT, ms | **205.23** | 245.73 | **1.20×** |
| `C=1` sum / wall, tok/s | **110.37 / 106.32** | 86.76 / 83.09 | **1.27× / 1.28×** |
| `C=2` sum / wall, tok/s | **146.33 / 122.49** | 100.04 / 92.33 | **1.46× / 1.33×** |
| `C=4` sum / wall, tok/s | **173.08 / 170.45** | 149.24 / 130.41 | **1.16× / 1.31×** |
| `C=8` sum / wall, tok/s | **233.51 / 228.29** | 220.41 / 166.12 | **1.06× / 1.37×** |
| `C=16` sum / wall, tok/s | **416.75 / 415.75** | — *(max C=8)* | **2.50×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **707.19 / 705.44** | — *(max C=8)* | **4.25×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **683.13 / 680.75** | — *(max C=8)* | **4.10×** vs C=8 wall |
| Cold `7.5k` prefill, tok/s | **2,954.63** | 2,823.31 | **1.05×** |
| Changed `7.5k` TTFT, ms | **153.34** | 1,507.59 | **9.83×** |
| Cold `29.3k` prefill, tok/s | **2,960.88** | 2,765.18 | **1.07×** |
| Changed `29.3k` TTFT, ms | **144.28** | 876.67 | **6.08×** |
| Cold `29.3k` cache TTFT, ms | **9,891.45** | 10,601.34 | **1.07×** |
| Repeat `29.3k` cache TTFT, ms | **2.75** | 516.72 | **188.23×** |
| `29.3k` changed question 1 TTFT, ms | **151.67** | 682.14 | **4.50×** |
| `29.3k` changed question 2 TTFT, ms | **152.24** | 380.66 | **2.50×** |
| Follow-up `29.3k` cache TTFT, ms | **91.15** | 447.58 | **4.91×** |

Across the timed Story requests, `superfast` emitted 768 tokens in 434 engine steps (**1.77 tokens/step**, 334 DFlash2 proposals accepted). On Rename, `superfast` emitted 1,194 tokens in 35 steps (**34.11 tokens/step**).

## Direct C ABI (`C=1` & `C=2`, Greedy, Prefix Cache Off)

Measured via [paired_c12.py](paired_c12.py) ([results/paired_c12.json](results/paired_c12.json)):

| Workload | `C=1` tok/s | `C=1` tok/step | `C=2` aggregate tok/s | `C=2` tok/step |
| --- | ---: | ---: | ---: | ---: |
| Story | **88.08** | 1.73 | **137.32** | 3.00 |
| General essay | **111.17** | 2.43 | **130.71** | 3.09 |
| New Python (LRU / LFU) | **159.99** | 3.98 | **232.89** | 7.08 |
| C++20 refactor | **409.54** | 17.00 | **623.28** | 27.82 |
| Code rename | **710.78** | 37.25 | **731.00** | 33.11 |

## Reproduce

```sh
python3 -B bench/paired_bf16.py --base-url "$BASE" --model "$MODEL" --tag "$TAG" --extended --metrics --out "$OUT"
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
```
