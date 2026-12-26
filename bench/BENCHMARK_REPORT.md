# 4-bit HTTP and Metal performance on M3 Ultra

The 4-bit Unbound model reached **580.4 tok/s** on code rename and **460.0 tok/s** summed at C=8. Story and 2,000-token generation still trail oMLX. See the [full BF16 comparison](BENCHMARK_BF16_VS_OMLX.md) for the separate Uncensored model.

## HTTP results

The [new measurements](results/vs_omlx_superfast-4bit-dflash2-tree.json) used an isolated 64-slot server on the same M3 Ultra as the [recorded oMLX 0.8.9 runs](../tests/golden/omlx_baseline_results.json). Before is superfast at `f5ae09b`. All speeds are tokens per second. Lower TTFT is faster.

| Workload | Before | superfast | oMLX DFlash2 | oMLX NONE |
| --- | ---: | ---: | ---: | ---: |
| Story, tok/s | 119.50 | 127.30 | 143.50 | 153.00 |
| Story TTFT, ms | 1.29 | 1.32 | 108.00 | 113.00 |
| Code rename, tok/s | 462.20 | 580.40 | 394.00 | 150.60 |
| Code rename TTFT, ms | 194.17 | 156.64 | 219.00 | 231.00 |
| Long decode (2,000), tok/s | 115.10 | 130.55 | 168.94 | — |
| C=1 sum / wall, tok/s | 115.72 / 114.22 | 135.63 / 133.60 | 171.39 / 163.64 | 152.97 / 146.61 |
| C=2 sum / wall, tok/s | 179.98 / 179.13 | 198.57 / 195.82 | 180.66 / 167.29 | 222.12 / 196.60 |
| C=4 sum / wall, tok/s | 276.39 / 270.08 | 322.38 / 319.19 | 303.64 / 275.27 | 323.44 / 295.04 |
| C=8 sum / wall, tok/s | 341.79 / 335.35 | 460.03 / 442.44 | 412.28 / 382.41 | 391.32 / 348.48 |
| C=16 sum / wall, tok/s | 410.48 / 405.20 | 557.41 / 552.51 | — | — |
| C=32 sum / wall, tok/s | 629.79 / 623.12 | 632.37 / 621.88 | — | — |
| C=64 sum / wall, tok/s | 849.35 / 833.46 | 876.75 / 868.77 | — | — |
| C=64 at 256 tokens, sum / wall, tok/s | 858.73 / 792.83 | 860.77 / 796.19 | — | — |
| Cold 7.5k, tok/s | 2,121.56 | 3,004.12 | 2,869.00 | — |
| Cold 29.3k, tok/s | 1,996.05 | 2,925.97 | 2,834.10 | — |
| Cold 61.3k, tok/s | 1,919.02 | 2,766.84 | — | — |
| Changed question at 7.5k, ms | 88.10 | 89.74 | 1,463.00 | — |
| Changed question at 29.3k, ms | 78.54 | 85.53 | 820.00 | — |
| Changed question at 61.3k, ms | 84.36 | 90.20 | — | — |
| Cold TTFT at 29.3k, ms | 14,608.58 | 10,020.96 | 10,326.00 | — |
| Repeat TTFT at 29.3k, ms | 2.19 | 2.06 | 515.00 | — |
| Changed question 1 TTFT at 29.3k, ms | 84.65 | 89.42 | 633.00 | — |
| Changed question 2 TTFT at 29.3k, ms | 85.69 | 90.04 | 423.00 | — |
| Follow-up TTFT at 29.3k, ms | 81.33 | 86.59 | 405.00 | — |

The original `spec_ab.py` client ran Story three times and code twice. Decode and TTFT are medians. `bench.py` ran one round of 400 tokens per stream with a barrier, then long generation, documents and the cache sequence. Sum adds the streams' decode rates. Wall includes queueing, prefill and the slowest stream. Reused prompts can hit the cache. Prompt templates and counts differ slightly across engines. The oMLX archive ends at C=8 and 29.3k. A dash means no matching result.

The [separate suite](BENCHMARK_100X_REPORT.md) used 256 tokens per stream. Its 64 coding agents generated 20,480 tokens in 21.289 s after priming a shared prefix, or 961.99 tok/s excluding cache hits.

### Story counters

A separate greedy Story request ran after the timed suite. The server emitted 256 tokens in 190 steps (**1.35 tokens/step**). It accepted 66 of 162 proposals across all sources. DFlash2 contributed 65 (**98.5%** of accepted tokens), Copy 1 and SAM 0. The full-suite counters also include batches and copy-heavy code, so they measure a different mix of work.

## Direct C ABI

The [4-bit](results/direct_4bit_dflash2_tree.json) and [BF16](results/direct_bf16_dflash2_tree.json) direct harnesses used temperature zero, DFlash2-Tree and no prefix reuse on these tests. Rates are medians and step counts describe the last repetition.

| Workload | Story tok/s | Story tokens/step | Rename tok/s | Rename tokens/step |
| --- | ---: | ---: | ---: | ---: |
| 4-bit | 135.24 | 1.27 | 585.87 | 18.09 |
| BF16 | 81.84 | 1.60 | 323.52 | 18.09 |

## Prefill chunk size

The [chunk-size experiment](results/prefill_chunks.json) used fresh processes with identical tagged documents for both packs. We changed the maximum input per prefill command buffer. These cold rates use prompt tokens divided by HTTP TTFT, in tok/s.

| Workload | 4,096 | 8,192 | 16,384 |
| --- | ---: | ---: | ---: |
| BF16 · 7.5k | 2,847.16 | 2,944.09 | 2,951.90 |
| BF16 · 29.3k | 2,759.67 | 2,883.11 | 2,955.89 |
| 4-bit · 7.5k | 2,913.88 | 2,991.72 | 3,002.66 |
| 4-bit · 29.3k | 2,793.94 | 2,873.85 | 2,922.75 |

A single warm-up preceded both cold requests. Each allowed 32 generated tokens. Request hashes and text sample digests matched across chunk sizes within each precision. These are separate diagnostic requests with a smaller completion cap than the HTTP comparison above.

Larger chunks reduce the number of partially filled expert tiles. They also require more scratch memory and can keep the GPU busy longer between scheduling decisions. The automatic setting uses 16,384 on machines with at least 512 GiB and 4,096 elsewhere. Set `--prefill-chunk-size 4096` to keep the previous maximum.

## Metal stage timings

The [counter data](results/metal_profile.json) cover both packs. Each value below is **milliseconds of GPU work** summed across stage medians. M counts target rows, including the anchor when verifying a chain.

| Workload | BF16 before | BF16 now | 4-bit before | 4-bit now |
| --- | ---: | ---: | ---: | ---: |
| Target M=1 | 17.62 | 14.49 | 8.92 | 8.08 |
| Target M=2 | 21.74 | 17.97 | 11.09 | 10.06 |
| Target M=4 | 32.11 | 23.52 | 13.30 | 12.49 |
| Target M=8 | 50.65 | 31.98 | 20.55 | 16.76 |
| Target M=16 | 80.96 | 38.57 | 40.06 | 23.51 |
| Prefill M=512 | 326.17 | 266.96 | 307.92 | 232.38 |
| Prefill M=2,048 | 900.55 | 716.92 | 896.27 | 703.67 |
| Prefill M=4,096 | 1,825.53 | 1,329.18 | 1,816.58 | 1,322.01 |
| Commit + DFlash2 block | 4.43 | 2.38 | 4.01 | 2.08 |

The diagnostic builds attached Metal timestamp counters to compute encoders at pipeline changes. This separates work that normally overlaps and adds overhead. Target rows came from short, nine-token direct batches with three to five samples per shape after warm-up. Prefill used one fresh repeated Story input per shape with a separate 64-token tail. The draft measurement used seven samples with one active sequence. The JSON also includes GPU command-buffer duration and submit-to-completion wall time. The median difference on the new M=1 and M=8 profiles was 0.24–0.33 ms, including the profiler's explicit wait. Production uses a shared event. A CPU dependency between verification and accepted-path commit remains.

- **M=1.** BF16 dense projections took 4.34 ms, routed up/down projections 3.87 ms, hyper-connections 2.63 ms and the head 1.64 ms. In 4-bit, hyper-connections alone took 2.37 ms. Vector loads, a dedicated router and parallel expert reductions reduced time in these paths.
- **M=8.** Split-K matrix tiles reuse dense weights across rows. BF16 dense projections grew from 4.34 to 5.02 ms, while routed projections grew to 18.46 ms. Different input rows often select different experts. Shared-expert work is included in the up/down stages when fused. Total M=8 cost was still 2.21× M=1 in BF16 and 2.07× in 4-bit.
- **Commit and draft.** One 3D grid commits 30 independent recurrent layers. BF16 GDN commit fell from 0.89 to 0.16 ms. For greedy proposals with all 32 recent token IDs covered, the head scores 98,304 common IDs and 320 tail IDs. BF16 draft head time fell from 1.46 to 0.60 ms. Sampled and mixed batches use the full head. All proposals face full-vocabulary target verification.
- **Prefill.** At 4,096 rows, BF16 QSA including preparation and selection fell from 449 to 106 ms. GDN including preparation and normalization fell from 204 to 99 ms. QSA stages K/V tiles for multiple query rows and merges sorted blocks incrementally. GDN splits each head over four groups. Specialized BF16 and Q4 G64 projections remove branches for aligned K. Dense projections and grouped expert matrices now account for most of the remaining time.

## DFlash2 without Copy or SAM

These direct greedy probes disabled prefix caching and set `SF_REQ_FLAG_NO_SAM_COPY`. The linear DFlash2 diagnostic forced up to seven successors per step or used the throughput gate. Acceptance divides DFlash2 tokens accepted by DFlash2 proposals. Accepted per step divides by **all** engine steps including calibration, prefill and cooldown. The JSON also gives means for complete seven-position attempts. Each cell comes from one run. Timing in this diagnostic includes tracing.

| Task | Configuration | Accepted / proposed | Acceptance | Accepted per step | tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 Story | before, forced | 88 / 1149 | 7.7% | 0.524 | 34.18 |
| BF16 Story | before, gate | 0 / 7 | 0.0% | 0.000 | 56.30 |
| BF16 Story | taps only, forced | 107 / 1019 | 10.5% | 0.718 | 38.63 |
| BF16 Story | now, forced | 108 / 995 | 10.8% | 0.730 | 68.08 |
| BF16 Story | now, gate | 96 / 237 | 40.5% | 0.600 | 85.62 |
| BF16 Rename | before, forced | 435 / 1141 | 38.1% | 2.636 | 74.47 |
| BF16 Rename | before, gate | 400 / 560 | 71.4% | 2.010 | 92.41 |
| BF16 Rename | taps only, forced | 521 / 532 | 97.9% | 6.679 | 160.66 |
| BF16 Rename | now, forced | 521 / 539 | 96.7% | 6.595 | 265.10 |
| BF16 Rename | now, gate | 515 / 525 | 98.1% | 6.059 | 259.40 |
| 4-bit Story | before, forced | 85 / 1166 | 7.3% | 0.497 | 66.40 |
| 4-bit Story | before, gate | 3 / 11 | 27.3% | 0.012 | 122.50 |
| 4-bit Story | taps only, forced | 100 / 1060 | 9.4% | 0.641 | 73.16 |
| 4-bit Story | now, forced | 106 / 1026 | 10.3% | 0.707 | 105.73 |
| 4-bit Story | now, gate | 40 / 133 | 30.1% | 0.185 | 131.02 |
| 4-bit Rename | before, forced | 424 / 1218 | 34.8% | 2.409 | 142.40 |
| 4-bit Rename | before, gate | 353 / 485 | 72.8% | 1.441 | 164.89 |
| 4-bit Rename | taps only, forced | 521 / 539 | 96.7% | 6.595 | 324.85 |
| 4-bit Rename | now, forced | 521 / 539 | 96.7% | 6.595 | 444.81 |
| 4-bit Rename | now, gate | 514 / 530 | 97.0% | 5.977 | 431.52 |

The reference checkpoint uses an anchor plus seven positions. The block size, mask ID and rotary layout agreed. The previous feature taps took an unweighted stream mean. The Qwen4 MoE model expects the next attention input after learned mixing at layers 20, 24, 28, 32 and 36. Changing only this input greatly improved rename acceptance. Each draft query also gets its own sliding-window boundary. Both target precisions use the same Q4 group-64 draft source.

On Story the first position matched on 72 of 140 complete BF16 attempts and 73 of 145 4-bit attempts. Later positions rarely survived. The scheduler now compares prefix survival probabilities with measured row costs and allows eight probes before backing off. It still suspends drafting on difficult passages and at four or more active streams. At two or three streams, GPU DFlash2 proceeds only if every stream will use it. This keeps a single client from adding draft work to every other client’s step. A high share of accepted tokens can coincide with a low acceptance rate or a throughput loss.

## Validation

The C++ engine suite passed all seven sections, including the C=8 checks. All eight prompt encodings matched. The 4-bit greedy HTTP check matched 5/8 reference texts exactly. The three open-ended tasks can diverge after the common prefix. The engine tests check the required prefixes, content and finish conditions. This is evidence for the tested cases only.

The standalone Metal tests cover the dense dispatch boundaries, MoE reductions, QSA block IDs, GDN state, draft selection and coupled sampling. BF16 passed tokenizer and smoke checks. The Rust tests and C ABI mock server passed. The dynamic library linked only macOS system libraries and frameworks.

See the [validation output](results/validation.txt), [reproduction commands](../README.md#reproduce-benchmarks), [client results](results/http_report.md) and [shared-prefix data](results/bench_100x_results.json).
