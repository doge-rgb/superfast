# superfast HTTP cache, code editing and batching measurements

Generated on 2026-12-26T22:52:17 with superfast-metal4-g15d-v1.0 in dflash2-tree mode using 64 slots.

These workloads have no matching measurements in the oMLX 0.8.9 archive. See bench/run_vs_omlx.py for paired HTTP comparisons.

## A. Full prompt replay and changed questions

Each repeat TTFT is the median of three full cache hits with different seeds. Changed question TTFT is the median of three distinct questions.

| Context | Cold TTFT (ms) | Full hits (tokens) | Repeat T=0 (ms) | Repeat T=1 (ms) | Changed TTFT (ms) | Changed cached / prompt |
|---|---:|---:|---:|---:|---:|---:|
| 29.3k | 14739.3 | 29369 | 1.627 | 1.885 | 81.26 | 29312 / 29372 |
| 61.3k | 32113.49 | 61343 | 2.511 | 2.573 | 77.49 | 61312 / 61346 |

## B. C++20 refactor with predicted outputs

Median decode speed over two runs per variant was **314.18 tok/s** without a hint and **315.16 tok/s** with a hint.

## C. Continuous batching with 256 tokens per request

| Concurrency | Completed | Per-stream tok/s | Sum tok/s | Wall tok/s |
|---|---:|---:|---:|---:|
| 1 | 1 | 120.14 | 120.14 | 117.97 |
| 8 | 8 | 43.66 | 349.3 | 337.11 |
| 16 | 16 | 27.28 | 436.53 | 418.31 |
| 32 | 32 | 20.56 | 657.91 | 617.68 |
| 64 | 64 | 13.42 | 858.73 | 792.83 |

## D. 64 parallel coding agents sharing a 29.3k prefix

The parallel phase took **22.467 s** after a separate request primed the cache. Agents reused 1,903,360 of 1,907,372 prompt tokens and generated 20,480 completion tokens.

Completion throughput was **911.55 tok/s**. Counting all prompt tokens, including cache hits, gives **85,807.4 tok/s**.
