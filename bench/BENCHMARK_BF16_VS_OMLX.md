# BF16 HTTP and direct decode on M3 Ultra

The [paired results](results/bf16_vs_omlx.json) compare the OpenUncensored BF16 target on a Mac Studio with 80 GPU cores and 512 GiB unified memory. Before is the superfast result at [a06f300](https://github.com/doge-rgb/superfast/tree/a06f300/bench/results). After used a fresh 64-slot server, DFlash2 tree mode, a 48-row C=1 cap and a Q4 proposal head. The verifier kept its full BF16 vocabulary projection.

| Workload | Before | superfast | oMLX DFlash2 | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Story decode, tok/s | 76.27 | **88.29** | 73.33 | **1.20×** |
| Story TTFT, ms | 2.40 | **3.12** | 141.88 | **45.49×** |
| Rename decode, tok/s | 321.69 | **705.89** | 216.35 | **3.26×** |
| Rename TTFT, ms | 205.65 | **205.23** | 245.73 | **1.20×** |
| C=1 sum / wall, tok/s | 100.18 / 96.85 | **110.37** / **106.32** | 86.76 / 83.09 | **1.27×** / **1.28×** |
| C=2 sum / wall, tok/s | 128.83 / 123.59 | **146.33** / **122.49** | 100.04 / 92.33 | **1.46×** / **1.33×** |
| C=4 sum / wall, tok/s | 168.23 / 166.11 | **173.08** / **170.45** | 149.24 / 130.41 | **1.16×** / **1.31×** |
| C=8 sum / wall, tok/s | 225.17 / 221.51 | **233.51** / **228.29** | 220.41 / 166.12 | **1.06×** / **1.37×** |
| C=16 sum / wall, tok/s | 401.50 / 397.34 | 416.75 / 415.75 | — | — |
| C=32 sum / wall, tok/s | 443.43 / 442.54 | 707.19 / 705.44 | — | — |
| C=64 sum / wall, tok/s | 677.55 / 674.79 | 683.13 / 680.75 | — | — |
| Cold 7.5k prefill, tok/s | 2,942.71 | **2,954.63** | 2,823.31 | **1.05×** |
| Changed 7.5k TTFT, ms | 147.36 | **153.34** | 1,507.59 | **9.83×** |
| Cold 29.3k prefill, tok/s | 2,949.01 | **2,960.88** | 2,765.18 | **1.07×** |
| Changed 29.3k TTFT, ms | 145.45 | **144.28** | 876.67 | **6.08×** |
| Cold 29.3k cache TTFT, ms | 9,926.88 | **9,891.45** | 10,601.34 | **1.07×** |
| Repeat 29.3k cache TTFT, ms | 2.61 | **2.75** | 516.72 | **188.23×** |
| 29.3k changed question 1 TTFT, ms | 151.12 | **151.67** | 682.14 | **4.50×** |
| 29.3k changed question 2 TTFT, ms | 151.23 | **152.24** | 380.66 | **2.50×** |
| Follow-up 29.3k cache TTFT, ms | 89.70 | **91.15** | 447.58 | **4.91×** |

Sum adds individual stream decode rates. Wall divides all completions by elapsed time from barrier release through the last response, including queueing and prefill. TTFT is time to first token. Speedup compares the new run with oMLX DFlash2, inverting the ratio for latency. Bold marks the best current rate or latency. A dash means the archive has no equivalent run.

Across the timed Story requests the server emitted 768 tokens in 434 engine steps (1.77 tokens/step). It accepted 334 DFlash2 proposals. Rename emitted 1194 tokens in 35 steps (34.11 tokens/step). Of 1166 accepted proposals, 1152 came from Copy. Counters include prefill steps.

## Pairing

The [client](paired_bf16.py) replayed the archived oMLX 0.8.9 DFlash2 request bodies with tag `bf16-20261227-a`. All 29 common requests matched on SHA-256 excluding only the model ID, prompt count and completion count. Prompt and document digests also matched. Both runs used temperature zero and thinking off. The targets and DFlash2 source weights match. The proposal projection and decoding policies differ.

After one warm-up, Story ran three times at 256 tokens and Rename twice at a 900-token cap. The table reports medians. The batch sweep used one round at 256 tokens per stream. Cold reads used distinct tagged documents. The follow-up used a fixed assistant message. The shared sequence took 66.17 s versus 85.54 s on oMLX. The additional 112 requests at C=16, 32 and 64 brought total time to 111.71 s. They reuse the eight prompts cyclically.

## Direct C ABI

| Greedy decode | C=1 Before | C=1 After | Speedup | C=2 Before | C=2 After | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Story | 81.78 | **88.08** | 1.08× | 128.52 | **137.32** | 1.07× |
| General | 107.25 | **111.17** | 1.04× | 126.08 | **130.71** | 1.04× |
| New Python | 120.32 | **159.99** | 1.33× | 175.02 | **232.89** | 1.33× |
| C++20 refactor | 256.05 | **409.54** | 1.60× | 406.44 | **623.28** | 1.53× |
| Rename | 319.82 | **710.78** | 2.22× | 481.59 | **731.00** | 1.52× |

[Raw pairs and token hashes](results/paired_c12.json) come from [paired_c12.py](paired_c12.py). Both binaries ran on the same machine with one trial per cell. Before used the previous 32-row C=1 budget. After used 48. C=2 uses two different requests and reports aggregate tok/s. Timing starts after both first tokens and includes the slower tail. Cache reuse and thinking were off. Open-ended requests used 256 tokens. Refactor and Rename stopped at EOS or 512 and 900 tokens respectively. The harness records throughput and token hashes, without evaluating edit quality.

With seed 42 and the first 32 tokens of Story and General, the new tree and target-only paths produced identical transcripts on **1/6 greedy**, **2/6 T=1** and **2/6 T=1 with top-k 40 and top-p 0.9** streams. Each group covers C=1 and C=2. These counts measure complete 32-token matches. Even a small change in target rounding or expert selection can change the rest of a transcript.

Across these 18 streams, tree versus target-only matched **9/18 before and 5/18 after**. Target-only hashes matched across builds on 18/18 streams. This is a small, correlated sample. The old build began with eight target-only steps and skipped filtered speculation, which reduces opportunities to diverge. To run a target-only control send `"spec_mode": "none"` at fixed occupancy.

Separately, **all six refactor and rename outputs matched the earlier tree build** by token hash. This checks stability on the two edit fixtures. It does not grade the correctness of the edits.

## Reproduction

Start each server with an empty cache. Use the same fresh tag on both, the model ID from `/v1/models` and a separate output file per server. Add `--extended --metrics` on superfast.

```sh
python3 -B bench/paired_bf16.py --base-url "$BASE" --model "$MODEL" --tag "$TAG" --out "$OUT"
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
python3 -B bench/paired_c12.py --pack bf16 --parity --output bench/results/parity_bf16.json
```
