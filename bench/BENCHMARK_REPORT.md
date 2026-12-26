# Q4 HTTP, direct decode and verification on M3 Ultra

The [local HTTP run](results/vs_omlx_round2-4bit.json) used the Unbound 4-bit pack on an 80-core M3 Ultra with 512 GiB. Before is the [archived superfast run](results/vs_omlx_superfast-4bit-dflash2-tree.json) at [a06f300](https://github.com/doge-rgb/superfast/tree/a06f300/bench/results). The [oMLX 0.8.9 measurements](../tests/golden/omlx_baseline_results.json) are historical. **Q4 ratios are indicative.** The original external clients were unavailable in this checkout and the archive does not establish identical sampling settings. The [BF16 report](BENCHMARK_BF16_VS_OMLX.md) has the hash-matched comparison.

| Workload | Before | superfast | oMLX DFlash2 | oMLX NONE | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Story decode, tok/s | 127.30 | 143.34 | 143.50 | **153.00** | 0.999× |
| Story TTFT, ms | 1.32 | **1.30** | 108.00 | 113.00 | **82.77×** |
| Rename decode, tok/s | 580.40 | **987.79** | 394.00 | 150.60 | **2.51×** |
| Rename TTFT, ms | 156.64 | **159.13** | 219.00 | 231.00 | **1.38×** |
| C=1 sum / wall, tok/s | 135.63 / 133.60 | **174.08** / **170.55** | 171.39 / 163.64 | 152.97 / 146.61 | **1.02×** / **1.04×** |
| C=2 sum / wall, tok/s | 198.57 / 195.82 | **243.22** / 196.05 | 180.66 / 167.29 | 222.12 / **196.60** | **1.35×** / **1.17×** |
| C=4 sum / wall, tok/s | 322.38 / 319.19 | **338.06** / **333.73** | 303.64 / 275.27 | 323.44 / 295.04 | **1.11×** / **1.21×** |
| C=8 sum / wall, tok/s | 460.03 / 442.44 | **476.78** / **467.69** | 412.28 / 382.41 | 391.32 / 348.48 | **1.16×** / **1.22×** |
| C=16 sum / wall, tok/s | 557.41 / 552.51 | 599.26 / 591.44 | — | — | — |
| C=32 sum / wall, tok/s | 632.37 / 621.88 | 782.89 / 771.03 | — | — | — |
| C=64 sum / wall, tok/s | 876.75 / 868.77 | 847.57 / 839.04 | — | — | — |
| Long decode (2,000), tok/s | 130.55 | 162.72 | **168.94** | — | 0.96× |
| Cold 7.5k prefill, tok/s | 3,004.12 | **3,011.79** | 2,869.00 | — | **1.05×** |
| Changed 7.5k TTFT, ms | 89.74 | **81.74** | 1,463.00 | — | **17.90×** |
| Cold 29.3k prefill, tok/s | 2,925.97 | **2,938.34** | 2,834.10 | — | **1.04×** |
| Changed 29.3k TTFT, ms | 85.53 | **74.96** | 820.00 | — | **10.94×** |
| Cold 61.3k prefill, tok/s | 2,766.84 | 2,780.93 | — | — | — |
| Changed 61.3k TTFT, ms | 90.20 | 108.32 | — | — | — |
| Cold 29.3k cache TTFT, ms | 10,020.96 | **9,973.71** | 10,326.00 | — | **1.04×** |
| Repeat 29.3k cache TTFT, ms | 2.06 | **2.13** | 515.00 | — | **241.79×** |
| 29.3k changed question 1 TTFT, ms | 89.42 | **79.02** | 633.00 | — | **8.01×** |
| 29.3k changed question 2 TTFT, ms | 90.04 | **79.37** | 423.00 | — | **5.33×** |
| Follow-up 29.3k cache TTFT, ms | 86.59 | **57.01** | 405.00 | — | **7.10×** |

Sum adds individual stream decode rates. Wall divides all completions by elapsed time from barrier release through the last response, including queueing and prefill. TTFT is time to first token. Speedup compares the new run with oMLX DFlash2, inverting the ratio for latency. Bold marks the best current rate or latency. A dash means the archive has no equivalent run.

## HTTP method

- The local client used the checked-in prompts and documents, 64 slots, a 48-row C=1 cap, thinking off, top-p 1 and top-k 0. The JSON logs the sampler and request hash per timed request. Earlier clients and the oMLX archive differ in document lengths, seeds, cache history and response limits.
- Story used three greedy 256-token requests. Rename used two greedy requests capped at 900. The table shows medians. Story ranged from 141.89 to 151.17 tok/s. The median trailed both oMLX modes. Small differences from a single run are inconclusive.
- General batches used T=1, one synchronized round and 400 tokens per request. At C>8 the client cycles the eight prompts. A separate T=0 control measured **158.84 / 155.95** sum / wall at C=1 and **252.12 / 199.79** at C=2. Long decode, context and cache ran at T=1. Cold requests used 400 tokens and repeats used 32. The final follow-up freezes the assistant turn.
- The [separate suite](BENCHMARK_100X_REPORT.md) measures refactoring, replay, 256-token batches and a 64-agent shared prefix. The new HTTP greedy check matched 5/8 complete golden outputs.

Across the timed Story requests the server emitted 768 tokens in 579 engine steps (1.33 tokens/step). It accepted 189 DFlash2 proposals. Rename emitted 1194 tokens in 37 steps (32.27 tokens/step). Of 1164 accepted proposals, 1150 came from Copy. Counters include prefill steps.

## Direct C ABI

| Greedy decode | C=1 Before | C=1 After | Speedup | C=2 Before | C=2 After | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Story | 130.22 | **145.52** | 1.12× | 210.44 | **212.52** | 1.01× |
| General | **170.69** | 157.03 | 0.92× | 205.11 | **207.60** | 1.01× |
| New Python | 197.91 | **215.53** | 1.09× | 304.46 | **320.52** | 1.05× |
| C++20 refactor | 449.67 | **625.66** | 1.39× | 661.94 | **886.82** | 1.34× |
| Rename | 580.90 | **996.93** | 1.72× | 776.29 | **998.91** | 1.29× |

[Raw pairs and token hashes](results/paired_c12.json) come from [paired_c12.py](paired_c12.py). Both binaries ran on the same machine with one trial per cell. Before used the previous 32-row C=1 budget. After used 48. C=2 uses two different requests and reports aggregate tok/s. Timing starts after both first tokens and includes the slower tail. Cache reuse and thinking were off. Open-ended requests used 256 tokens. Refactor and Rename stopped at EOS or 512 and 900 tokens respectively. The harness records throughput and token hashes, without evaluating edit quality.

With seed 42 and the first 32 tokens of Story and General, the new tree and target-only paths produced identical transcripts on **2/6 greedy**, **3/6 T=1** and **3/6 T=1 with top-k 40 and top-p 0.9** streams. Each group covers C=1 and C=2. These counts measure complete 32-token matches. Even a small change in target rounding or expert selection can change the rest of a transcript.

Across these 18 streams, tree versus target-only matched **11/18 before and 8/18 after**. Target-only hashes matched across builds on 18/18 streams. This is a small, correlated sample. The old build began with eight target-only steps and skipped filtered speculation, which reduces opportunities to diverge. To run a target-only control send `"spec_mode": "none"` at fixed occupancy.

Separately, **all six refactor and rename outputs matched the earlier tree build** by token hash. This checks stability on the two edit fixtures. It does not grade the correctness of the edits.

## Dispatch decisions

- A serial compute encoder handles up to 12 total verify rows. Larger batches overlap independent work. Split-K covers 17–48 rows with FP32 affine accumulation and a narrow router path. A single-chain M=48 microbenchmark went from 41.34 to 33.13 GPU ms on Q4 and 78.93 to 46.33 on BF16. All 657 tested router rankings matched. Some non-root winners changed across shapes.
- Direct MoE stays through M=12. Grouping small Q4 batches lost time. BF16 gains below M=13 were small. For 13–15 rows, unique-expert BF16 GEMV and Q4 BM8 replace the earlier dispatch. At M=14, isolated 40-layer MoE replay went from 25.18 to 19.42 ms on BF16 and 14.61 to 7.88 ms on Q4. Relative L2 drift against the old path reached 0.00025 and 0.00365 respectively.
- Two linear streams use tiled GDN. With 12 rows each the 30-layer replay took 0.625 ms versus 1.668 ms. Small trees use contiguous spans and local parent offsets. The root uses direct FP32 recurrence. Other branches replay ancestor updates. Sparse QSA falls back to chains when the proposed tree would cross 2,051 tokens.
- The proposal head uses Q4, with 98,624 columns for eligible histories and 248,320 otherwise. CandidateSelector scores all 16×16 transitions. Philox perturbations use original token IDs. Prefix probability sums rank tree options. A per-request controller calibrates survival and elapsed costs and compares combined expected tokens per millisecond. L=16 is conditional and shares a rectangular grid when two streams draft together.
- Copy learns substitutions only after observed realignment. DFlash2 can extend from a matched seven-token leaf. Only the target decides emissions. Filtering uses exact CPU ordering and double-precision cutoffs. A changed target reduction can alter a winner even with the same seed.

See [previous instrumentation and forced-draft tests](https://github.com/doge-rgb/superfast/blob/a06f300/bench/BENCHMARK_REPORT.md#metal-stage-timings) for the historical [Metal profile](results/metal_profile.json). Encoder-level instrumentation changes timing and overlap.

## Validation

The clean build passed all seven Q4 end-to-end suites, BF16 smoke checks, radix sampling tests, both Metal test binaries, eight Rust tests and the mock server. Five of eight Q4 greedy transcripts matched the full golden output in both target-only and tree modes. All eight passed the repository’s acceptance criteria.

The real-pack sweep covered 1–48 rows per stream on both packs, C=1 and C=2, greedy and T=1. On the fixed 63-token prefix all chain and fork roots matched the single-row reference. Replicated slots agreed after a branch commit across a page and a chain commit at the first sparse block. Mixed compact/full draft readouts passed for both lengths. Seven ragged GDN kernel comparisons stayed within one BF16 ULP. These checks do not imply transcript equality on arbitrary prompts.

## Reproduction

```sh
make all cli && make test test-kernels test-verify
python3 -B bench/run_vs_omlx.py --launch --local-suite --max-verify-rows 48 --label round2-4bit
python3 -B bench/bench_100x_suite.py --launch --max-verify-rows 48 --concurrency 1,2,4,8,16,32,64
python3 -B bench/paired_c12.py --pack 4bit --output bench/results/c12_4bit.json
python3 -B bench/paired_c12.py --pack 4bit --parity --output bench/results/parity_4bit.json
```
