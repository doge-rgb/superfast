# Full BF16 on Apple M3 Ultra

The [measurement file](results/bf16_vs_omlx.json) pairs a new [5] superfast DFlash2-Tree run with the [3] oMLX 0.8.9 DFlash2 baseline recorded earlier on the same machine. **Before** is superfast at `f5ae09b`. The common sequence took 70.64 seconds on [5] and 85.54 seconds on [3]. The superfast run took 123.74 seconds including the extended batches. The 16,384-token automatic prefill setting applied on this 512 GiB machine.

| Workload | Before | superfast | oMLX DFlash2 |
| --- | ---: | ---: | ---: |
| Story, tok/s | 56.22 | 76.27 | 73.33 |
| Story TTFT, ms | 3.06 | 2.40 | 141.88 |
| Code rename, tok/s | 239.13 | 321.69 | 216.35 |
| Code rename TTFT, ms | 253.98 | 205.65 | 245.73 |
| C=1 sum / wall, tok/s | 57.96 / 56.33 | 100.18 / 96.85 | 86.76 / 83.09 |
| C=2 sum / wall, tok/s | 93.33 / 91.13 | 128.83 / 123.59 | 100.04 / 92.33 |
| C=4 sum / wall, tok/s | 128.12 / 126.13 | 168.23 / 166.11 | 149.24 / 130.41 |
| C=8 sum / wall, tok/s | 150.19 / 147.23 | 225.17 / 221.51 | 220.41 / 166.12 |
| C=16 sum / wall, tok/s | 224.15 / 220.87 | 401.50 / 397.34 | — |
| C=32 sum / wall, tok/s | 395.35 / 393.00 | 443.43 / 442.54 | — |
| C=64 sum / wall, tok/s | 455.46 / 454.33 | 677.55 / 674.79 | — |
| Cold 7.5k, tok/s | 2,068.04 | 2,942.71 | 2,823.31 |
| Cold 29.3k, tok/s | 1,977.38 | 2,949.01 | 2,765.18 |
| Cold TTFT at 29.3k, ms | 14,752.36 | 9,926.88 | 10,601.34 |
| Repeat TTFT at 29.3k, ms | 3.29 | 2.61 | 516.72 |
| Changed question 1 TTFT at 29.3k, ms | 185.40 | 151.12 | 682.14 |
| Changed question 2 TTFT at 29.3k, ms | 185.19 | 151.23 | 380.66 |
| Follow-up TTFT at 29.3k, ms | 99.63 | 89.70 | 447.58 |

Sum adds per-stream decode rates. Wall counts all completions from client barrier release to the last stream finishing, including prompt processing and queueing. Every concurrent stream generated 256 tokens. Above eight clients, superfast cycles the same eight prompts. A dash marks the end of the eight-slot oMLX baseline.

## What DFlash2 contributed

For Story, the client read `/metrics` immediately before and after three 256-token requests. The server emitted 768 tokens in 552 steps (**1.39 tokens/step**). It accepted 216 of 593 proposals across all sources. DFlash2 contributed 216 (**100.0%** of accepted tokens), Copy 0 and SAM 0.

For the two rename requests, the server emitted 1,194 tokens in 67 steps (**17.82 tokens/step**). It accepted 1134 of 1340 proposals across all sources. DFlash2 contributed 0 (**0.0%** of accepted tokens), Copy 1134 and SAM 0. These counters cover only the single-stream requests. See the [GPU profile and no-Copy audit](BENCHMARK_REPORT.md#metal-stage-timings) for the separate linear DFlash2 tests.

## Pairing and method

- The Mac Studio had 80 GPU cores, 512 GiB unified memory and macOS 27.3.1. Each server used port 8004, a 131,072-token context, temperature zero, thinking off and one warm-up. Measurements used streaming HTTP.
- The saved baseline used the same full BF16 OpenUncensored target and the same `Qwen4-35B-A3B-Dflash2-Uncensored-Agent` draft source as the superfast pack. The normal oMLX launcher selects a different draft. The original pack verification covered 112,753,381,400 target bytes and 91 draft views. Both use 4-bit affine quantization in groups of 64 for eligible draft layers.
- The [prompts](../tests/golden/http_prompts.json) and [documents](../tests/golden/qwen4_bench_docs.json) matched their recorded hashes. All 29 shared request hashes matched excluding only the model ID. The prompt and completion counts also matched. The extra 112 requests ran after the comparison. Matching counts do not establish matching output text.
- Story and rename report medians. Decode time spans the first through last nonempty SSE delta and excludes the first token. Each rename completed in 597 tokens. Prompt caching was enabled across repetitions. The concurrent and document tests used one round each.
- Cold prefill divides prompt tokens by time to first token (TTFT). The 7,576- and 29,374-token requests had zero cached tokens. A separate document supplied the five cache turns. The final follow-up uses fixed assistant text. The first turn allows 256 output tokens and later turns allow 32.

## Reproduce the HTTP measurements

Use the [paired client](paired_bf16.py) with Python 3.10+ from the repository root. Its only dependencies are the standard library and files in this repository. Start each server separately with the matching checkpoints and primary ID. Choose a new shared tag for each pair to avoid earlier prefix-cache entries. The script checks the primary ID and rejects cached cold reads.

```sh
mkdir -p bench/results_raw
tag="bf16-$(date +%s)"
# With oMLX 0.8.9, DFlash2 and eight slots
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-uncensored-bf16 \
    --out bench/results_raw/omlx.json

# Stop oMLX and start superfast with DFlash2-Tree, 64 slots and 32 verify rows.
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-superfast-bf16 \
    --extended --metrics --out bench/results_raw/superfast.json
```
