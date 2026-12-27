# Full BF16 @ 1M Context HTTP & Direct Decode Benchmarks (Apple M3 Ultra)

Paired comparison ([results/bf16_vs_omlx.json](results/bf16_vs_omlx.json)) on Apple Mac Studio (M3 Ultra, 80 GPU cores, 512 GiB unified memory) at the native **1M (`1,048,576`-token)** context window using identical `OpenUncensored/Qwen4-35B-A3B-Uncensored` BF16 target bytes and `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft weights (`--spec-mode dflash2-tree --max-slots 64 --max-model-len 1048576 --max-verify-rows 48`, lossless bit-exact `LL12` BF16 target verifier + native `MTP` + 5-layer `DFlash2` top-32 hybrid tree). All 29 shared HTTP request hashes and prompt token counts matched, plus paired `146.6k`-token ultra-long context measurements.

## Streaming HTTP @ 1M Context vs oMLX 0.8.9

| Workload | superfast (1M) | oMLX 0.8.9 (`dflash2`, 1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **10.0** | 41.0 | **4.10×** |
| Story decode, tok/s | **113.08** | 74.09 | **1.53×** |
| Story TTFT (cached repeat), ms | **2.45** | 77.22 | **31.52×** |
| Rename decode, tok/s | **845.26** | 229.61 | **3.68×** |
| `C=1` sum / wall, tok/s | **140.86 / 134.20** | 88.79 / 86.45 | **1.59× / 1.55×** |
| `C=2` sum / wall, tok/s | **158.45 / 148.42** | 110.31 / 99.18 | **1.44× / 1.50×** |
| `C=4` sum / wall, tok/s | **179.92 / 177.08** | 150.49 / 130.70 | **1.20× / 1.35×** |
| `C=8` sum / wall, tok/s | **233.96 / 229.82** | 226.90 / 175.47 | **1.03× / 1.31×** |
| `C=16` sum / wall, tok/s | **420.74 / 419.74** | — *(max C=8)* | **2.39×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **711.35 / 709.52** | — *(max C=8)* | **4.04×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **685.94 / 683.57** | — *(max C=8)* | **3.90×** vs C=8 wall |
| Cold `7.5k` prefill, tok/s | **2,921.02** | 2,804.79 | **1.04×** |
| Changed `7.5k` TTFT, ms | **148.37** | 1,504.37 | **10.14×** |
| Cold `29.3k` prefill, tok/s | **2,930.93** | 2,788.73 | **1.05×** |
| Changed `29.3k` TTFT, ms | **145.56** | 927.32 | **6.37×** |
| Cold `29.3k` cache TTFT, ms | **9,987.15** | 10,629.86 | **1.06×** |
| Repeat `29.3k` cache TTFT, ms | **2.81** | 456.97 | **162.62×** |
| `29.3k` changed question 1 TTFT, ms | **152.77** | 672.28 | **4.40×** |
| `29.3k` changed question 2 TTFT, ms | **152.13** | 431.35 | **2.84×** |
| Follow-up `29.3k` cache TTFT, ms | **88.95** | 445.67 | **5.01×** |
| Cold `146.6k` prefill, tok/s | 2,276.67 | **2,615.47** | 0.87× |
| Changed `146.6k` TTFT, ms | **184.10** *(146,560 cached)* | 3,338.57 *(143,360 cached)* | **18.13×** |
| Repeat `146.6k` TTFT, ms | **15.02** *(146,642 cached)* | 1,218.05 *(146,637 cached)* | **81.10×** |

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
