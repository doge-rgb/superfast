# Full BF16 HTTP & Direct Decode Benchmarks (Apple M3 Ultra)

Paired comparison ([results/bf16_vs_omlx.json](results/bf16_vs_omlx.json)) on Apple Mac Studio (M3 Ultra, 80 GPU cores, 512 GiB unified memory) using identical `OpenUncensored/Qwen4-35B-A3B-Uncensored` BF16 target bytes and `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft weights (`--spec-mode dflash2-tree --max-slots 64 --max-verify-rows 48`, lossless bit-exact `LL12` BF16 target verifier + native `MTP` + 5-layer `DFlash2` top-32 hybrid tree). All 29 shared HTTP request hashes and prompt token counts matched.

## Streaming HTTP vs oMLX 0.8.9

| Workload | superfast | oMLX 0.8.9 (`dflash2`) | Speedup |
| --- | ---: | ---: | ---: |
| Story decode, tok/s | **112.72** | 73.33 | **1.54×** |
| Story TTFT (cached repeat), ms | **2.53** | 141.88 | **56.06×** |
| Rename decode, tok/s | **844.01** | 216.35 | **3.90×** |
| Rename TTFT (median), ms | **206.24** | 245.73 | **1.19×** |
| `C=1` sum / wall, tok/s | **139.74 / 133.28** | 86.76 / 83.09 | **1.61× / 1.60×** |
| `C=2` sum / wall, tok/s | **155.87 / 144.37** | 100.04 / 92.33 | **1.56× / 1.56×** |
| `C=4` sum / wall, tok/s | **179.26 / 175.19** | 149.24 / 130.41 | **1.20× / 1.34×** |
| `C=8` sum / wall, tok/s | **233.60 / 228.48** | 220.41 / 166.12 | **1.06× / 1.38×** |
| `C=16` sum / wall, tok/s | **416.41 / 415.41** | — *(max C=8)* | **2.50×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **706.65 / 704.87** | — *(max C=8)* | **4.24×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **681.98 / 679.63** | — *(max C=8)* | **4.09×** vs C=8 wall |
| Cold `7.5k` prefill, tok/s | **2,920.83** | 2,823.31 | **1.03×** |
| Changed `7.5k` TTFT, ms | **146.99** | 1,507.59 | **10.26×** |
| Cold `29.3k` prefill, tok/s | **2,917.29** | 2,765.18 | **1.06×** |
| Changed `29.3k` TTFT, ms | **145.50** | 876.67 | **6.03×** |
| Cold `29.3k` cache TTFT, ms | **10,040.23** | 10,601.34 | **1.06×** |
| Repeat `29.3k` cache TTFT, ms | **2.77** | 516.72 | **186.53×** |
| `29.3k` changed question 1 TTFT, ms | **154.26** | 682.14 | **4.42×** |
| `29.3k` changed question 2 TTFT, ms | **153.52** | 380.66 | **2.48×** |
| Follow-up `29.3k` cache TTFT, ms | **91.22** | 447.58 | **4.91×** |

Across the timed Story requests, `superfast` emitted 768 tokens in 375 engine steps (**2.05 tokens/step**, 393 `MTP + DFlash2` proposals accepted). On Rename, `superfast` emitted 1,194 tokens in 35 steps (**34.11 tokens/step**).

## Direct C ABI (`C=1` & `C=2`, Greedy, Prefix Cache Off)

Measured via [paired_c12.py](paired_c12.py) ([results/paired_c12.json](results/paired_c12.json)):

| Workload | `C=1` tok/s | `C=1` tok/step | `C=2` aggregate tok/s | `C=2` tok/step |
| --- | ---: | ---: | ---: | ---: |
| Story | **112.37** | 2.06 | **143.53** | 3.11 |
| General essay | **139.90** | 2.90 | **140.64** | 3.38 |
| New Python (LRU / LFU) | **172.52** | 4.11 | **233.28** | 7.08 |
| C++20 refactor | **474.64** | 17.00 | **631.13** | 27.82 |
| Code rename | **841.70** | 37.25 | **728.94** | 33.11 |

## Reproduce

```sh
python3 -B bench/paired_bf16.py --base-url "$BASE" --model "$MODEL" --tag "$TAG" --extended --metrics --out "$OUT"
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
```
