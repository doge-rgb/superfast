# superfast HTTP cache, code editing and batching measurements

Generated on 2026-12-27T01:55:29 with superfast-metal4-g15d-v1.0 in dflash2-tree mode using 64 slots.

These workloads have no matching measurements in the oMLX 0.8.9 archive. See bench/run_vs_omlx.py for paired HTTP comparisons.

## A. Full prompt replay and changed questions

Each repeat TTFT is the median of three full cache hits with different seeds. Changed question TTFT is the median of three distinct questions.

| Context | Cold TTFT (ms) | Full hits (tokens) | Repeat T=0 (ms) | Repeat T=1 (ms) | Changed TTFT (ms) | Changed cached / prompt |
|---|---:|---:|---:|---:|---:|---:|
| 29.3k | 10052.96 | 29369 | 1.742 | 2.165 | 85.87 | 29312 / 29372 |
| 61.3k | 22179.18 | 61343 | 2.549 | 1.995 | 86.11 | 61312 / 61346 |

## B. C++20 refactor with predicted outputs

Median decode speed over two runs per variant was **460.15 tok/s** without a hint and **459.41 tok/s** with a hint.

## C. Continuous batching with 256 tokens per request

| Concurrency | Completed | Per-stream tok/s | Sum tok/s | Wall tok/s |
|---|---:|---:|---:|---:|
| 1 | 1 | 136.88 | 136.88 | 134.12 |
| 8 | 8 | 56.34 | 450.75 | 430.4 |
| 16 | 16 | 36.91 | 590.59 | 555.71 |
| 32 | 32 | 20.55 | 657.74 | 619.08 |
| 64 | 64 | 13.45 | 860.77 | 796.19 |

## D. 64 parallel coding agents sharing a 29.3k prefix

The parallel phase took **21.289 s** after a separate request primed the cache. Agents reused 1,904,512 of 1,907,372 prompt tokens and generated 20,480 completion tokens.

Completion throughput was **961.99 tok/s**. Counting all prompt tokens, including cache hits, gives **90,555.8 tok/s**.
