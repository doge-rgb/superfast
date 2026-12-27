# Full BF16 @ 1M Context HTTP & Direct Decode Benchmarks (Apple M3 Ultra)

Paired comparison ([results/bf16_vs_omlx.json](results/bf16_vs_omlx.json)) on Apple Mac Studio (M3 Ultra, 80 GPU cores, 512 GiB unified memory) at the native **1M (`1,048,576`-token)** context window using identical `OpenUncensored/Qwen4-35B-A3B-Uncensored` BF16 target bytes and `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft weights (`--spec-mode dflash2-tree --max-slots 64 --max-model-len 1048576 --kv-pool-tokens 1048576 --max-verify-rows 48`). All 29 shared HTTP request hashes and prompt token counts matched identically, plus paired `146.6k`-token long-context measurements.

## Streaming HTTP @ 1M Context vs oMLX 0.8.9

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **10.0** | 41.0 | **4.10×** |
| Story (`C=1`) E2E / decode, tok/s | **114.59 / 116.36** | 72.77 / 74.09 | **1.57× / 1.57×** |
| Story cached repeat TTFT, ms | **1.99** | 77.22 | **38.80×** |
| Code rename (`C=1`) cold / cached E2E, tok/s | **684.09 / 951.52** | 222.09 / 223.04 | **3.08× / 4.27×** |
| Code rename (`C=1`) decode, tok/s | **954.54** | 229.61 | **4.16×** |
| C++20 refactor (`C=1` cold) E2E / decode, tok/s | **664.20 / 968.98** | — | — |
| New Python (`C=1` cold) E2E / decode, tok/s | **187.16 / 196.93** | — | — |
| `C=1` wall / sum, tok/s | **135.86 / 140.84** | 86.45 / 88.79 | **1.57× / 1.59×** |
| `C=2` wall / sum, tok/s | **147.43 / 168.43** | 99.18 / 110.31 | **1.49× / 1.53×** |
| `C=4` wall / sum, tok/s | **200.97 / 204.38** | 130.70 / 150.49 | **1.54× / 1.36×** |
| `C=8` wall / sum, tok/s | **279.11 / 282.11** | 175.47 / 226.90 | **1.59× / 1.24×** |
| `C=16` wall / sum, tok/s | **507.22 / 509.04** | — | **2.89×** vs oMLX `C=8` peak |
| `C=32` wall / sum, tok/s | **809.81 / 811.19** | — | **4.62×** vs oMLX `C=8` peak |
| `C=64` wall / sum, tok/s | **907.71 / 907.82** | — | **5.17×** vs oMLX `C=8` peak |
| Cold `7.5k` / `29.3k` prefill, tok/s | **3,103.62 / 3,030.41** | 2,804.79 / 2,788.73 | **1.11× / 1.09×** |
| Changed `7.5k` TTFT, ms / E2E, tok/s | **111.01 / 88.89** | 1,504.37 / 16.18 | **13.55× / 5.49×** |
| Cold `29.3k` cache TTFT, ms | **9,680.90** | 10,629.86 | **1.10×** |
| Repeat `29.3k` cache TTFT, ms / E2E, tok/s | **2.30 / 115.51** | 456.97 / 39.14 | **198.68× / 2.95×** |
| Changed `29.3k` TTFT, ms / E2E, tok/s | **115.55 / 77.32** | 927.32 / 22.77 | **8.03× / 3.40×** |
| Follow-up `29.3k` cache TTFT, ms / E2E, tok/s | **75.94 / 88.79** | 445.67 / 37.23 | **5.87× / 2.38×** |
| Cold `146.6k` prefill, tok/s | 2,476.11 | **2,615.47** | 0.95× |
| Changed `146.6k` TTFT, ms / E2E, tok/s | **139.98 / 59.15** | 3,338.57 / 15.17 | **23.85× / 3.90×** |
| Repeat `146.6k` TTFT, ms / E2E, tok/s | **15.31 / 44.97** | 1,218.05 / 28.15 | **79.56× / 1.60×** |

Across the timed Story requests, `superfast` emitted 768 tokens in 375 engine steps (**2.05 tokens/step**, 393 `MTP + DFlash2` proposals accepted). On Code Rename, `superfast` emitted 1,194 tokens in 28 steps (**42.64 tokens/step**, 1,168/1,168 proposals accepted).

## Direct C ABI (`C=1` & `C=2`, Greedy, Prefix Cache Off, 1M Pool)

Measured via [paired_c12.py](paired_c12.py) ([results/paired_c12.json](results/paired_c12.json)):

| Workload | `C=1` tok/s | `C=1` tok/step | `C=2` aggregate tok/s | `C=2` tok/step |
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
