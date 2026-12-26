# superfast HTTP cache, code editing and batching measurements

Generated on 2026-12-27T03:50:04 with superfast-metal4-g15d-v1.0 in dflash2-tree mode using 64 slots.

These workloads have no matching measurements in the oMLX 0.8.9 archive. See bench/run_vs_omlx.py for paired HTTP comparisons.

## A. Full prompt replay and changed questions

Each repeat TTFT is the median of three full cache hits with different seeds. Changed question TTFT is the median of three distinct questions.

| Context | Cold TTFT (ms) | Full hits (tokens) | Repeat T=0 (ms) | Repeat T=1 (ms) | Changed TTFT (ms) | Changed cached / prompt |
|---|---:|---:|---:|---:|---:|---:|
| 29.3k | 10028.82 | 29369 | 2.055 | 1.626 | 85.73 | 29312 / 29372 |
| 61.3k | 22121.28 | 61343 | 2.201 | 2.747 | 85.29 | 61312 / 61346 |

## B. C++20 refactor with predicted outputs

Median decode speed over two runs per variant was **624.76 tok/s** without a hint and **619.11 tok/s** with a hint.

## C. Continuous batching with 256 tokens per request

| Concurrency | Completed | Per-stream tok/s | Sum tok/s | Wall tok/s |
|---|---:|---:|---:|---:|
| 1 | 1 | 176.87 | 176.87 | 172.08 |
| 2 | 2 | 127.15 | 254.3 | 235.98 |
| 4 | 4 | 86.18 | 344.74 | 329.3 |
| 8 | 8 | 61.47 | 491.72 | 466.78 |
| 16 | 16 | 40.34 | 645.45 | 607.3 |
| 32 | 32 | 25.82 | 826.13 | 766.42 |
| 64 | 64 | 13.45 | 860.99 | 797.25 |

## D. 64 parallel coding agents sharing a 29.3k prefix

The parallel phase took **21.499 s** after a separate request primed the cache. Agents reused 1,904,512 of 1,907,372 prompt tokens and generated 20,480 completion tokens.

Completion throughput was **952.61 tok/s**. Counting all prompt tokens, including cache hits, gives **89,672.6 tok/s**.

## Comparison with the previous build

[Raw results](results/bench_100x_results.json) used Q4, 64 slots and a maximum of 48 verification rows for one stream. The [earlier run](https://github.com/doge-rgb/superfast/blob/a06f300/bench/results/bench_100x_results.json) did not include C=2 or C=4. The batch workload uses distinct agent IDs, no prefix reuse and the server defaults of T=1, top-p 1 and top-k 0. Code edits and the swarm use T=0. Ratios compare these two superfast runs. For TTFT lower is better.

| Workload | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| 29.3k repeat T=0.0 TTFT, ms | **1.74** | 2.06 | 0.85× |
| 29.3k repeat T=1.0 TTFT, ms | 2.17 | **1.63** | 1.33× |
| 61.3k repeat T=0.0 TTFT, ms | 2.55 | **2.20** | 1.16× |
| 61.3k repeat T=1.0 TTFT, ms | **2.00** | 2.75 | 0.73× |
| C++20 refactor, tok/s | 460.15 | **624.76** | 1.36× |
| C++20 with prediction, tok/s | 459.41 | **619.11** | 1.35× |
| C=1 wall, tok/s | 134.12 | **172.08** | 1.28× |
| C=8 wall, tok/s | 430.40 | **466.78** | 1.08× |
| C=16 wall, tok/s | 555.71 | **607.30** | 1.09× |
| C=32 wall, tok/s | 619.08 | **766.42** | 1.24× |
| C=64 wall, tok/s | 796.19 | **797.25** | 1.00× |
| 64 agents, generated tok/s | **961.99** | 952.61 | 0.99× |
