# Phase 4 performance on Apple M3 Ultra

Measured 26 December 2026 on a Mac Studio with 32 CPU cores, 80 GPU cores and 512 GiB unified memory. The GPU workloads ran sequentially. The 4-bit pack occupies 46.6 GiB and the BF16 pack 105.5 GiB. Both include the DFlash2 drafter.

The 29.3k identical HTTP re-ask took **2.19 ms** with all 29,383 prompt tokens cached, a **235.25×** speedup over the archived 515 ms. Changing the question required processing a suffix. The HTTP code edit reached 1.17× the oMLX DFlash2 rate. Cold prefill, single-stream prose and C=1–8 batch throughput still trail that reference.

| 4-bit HTTP workload | Phase 3 | Phase 4 | oMLX DFlash2 |
| --- | ---: | ---: | ---: |
| Story, tok/s | 30.9 | 119.5 | 143.5 |
| Code rename, tok/s | 66.1 | 462.2 | 394.0 |
| C=8 sum, tok/s | 195.4 | 341.8 | 412.3 |
| C=64 sum, tok/s | 397.6 | 849.4 | — |
| 7.5k cold prefill, tok/s | 1,884.5 | 2,121.6 | 2,869.0 |
| 29.3k identical question, ms | 567.00 | 2.19 | 515.00 |
| 29.3k changed question, ms | 565.24 | 84.65 | 633.00 |

The direct greedy benchmark measured **465.3 tok/s** on the 4-bit rename and **246.8 tok/s** on BF16. The direct harness disables prefix caching for these requests. HTTP figures above use the original client defaults and a 400-token limit for batch decoding. Sum adds individual decode rates. The report also lists wall throughput with prompt processing included.

## Paired BF16 follow-up, 27 December 2026

The [live comparison](BENCHMARK_BF16_VS_OMLX.md) matched all 29 shared HTTP requests on identical BF16 target weights and the same source drafter. oMLX led on story generation, throughput through C=8 and cold 29.3k prefill (2,765.18 vs 1,977.38 tok/s). Superfast led on the rename (239.13 vs 216.35 tok/s) and replay (3.29 vs 516.72 ms for the identical question, 185.40 vs 682.14 ms for the first changed question). The [raw timings](results/bf16_vs_omlx.json) include superfast alone at C=16, 32 and 64.

## How to read the Phase 4 comparisons

The [oMLX 0.8.9 results](../tests/golden/omlx_baseline_results.json) were recorded earlier on this machine. A dash means there is no corresponding measurement. The archive ends at C=8 and about 29.3k tokens and contains only single-stream results for BF16. Model templates and prompt lengths differ slightly. For latency, the ratio is reference time divided by Phase 4 time. For throughput, it is Phase 4 divided by reference. TTFT means time to first token.

The HTTP comparison uses the original clients' sampling defaults. The direct C ABI harness runs greedy decoding and excludes HTTP and prompt tokenization. Direct throughput and HTTP throughput appear in separate tables. All benchmark timings below are single runs unless a repetition count is given. Changes of a few percent may reflect run-to-run variation.

## GPU validation

* The unchanged end-to-end suite passed **7/7**. All eight 4-bit prompt encodings matched. Five tasks require full exact output. Three open-ended tasks check the first eight or more tokens, finish reason and content. C=8 passed all eight cases.
* The 2,304-token sparse-attention trace produced token 1510. Full replay took 0.82 ms and the new-question run reused 2,240 tokens, matching eight fresh tokens. The extended cache test checked 32- and 95-token suffixes, six-token stochastic continuations, different seeds, top-p, top-k, bypass, salt isolation, reset during a pending hit and final page release.
* With temperature 1, the 96-token test measured **137.2 tok/s** versus **127.9** without speculation, with 32 of 78 proposals accepted. The separate code-edit test reached 409.9 versus 121.1 tok/s. These are workload-specific results. Calibration and unsuccessful proposals still cost time.
* BF16 passed eight tokenizer checks and the three smoke answers (391, Paris, 北京). The Rust tests, C ABI mock server and unmodified HTTP smoke test passed. The HTTP greedy test matched **5/8** full texts.
* Both standalone Metal suites passed, including the 2–8 row Q4 GEMV, 8/9 and 256/257 dispatch boundaries, 512/512 golden sparse blocks, 7/7 greedy draft IDs and 8/8 coupled random winners. The standalone router matched all 304 expert selections as sets. Its ordering matched 228 of 304 positions.
* The [validation log](results/phase4/validation.txt) includes build, dependency and test evidence.

The direct runs below show the number of leading tokens identical to the stored 4-bit reference. Open-ended completions can diverge after the common prefix. The strict cases and the validator were unchanged.

| Case | Reference length | NONE | MTP | Tree |
| --- | ---: | ---: | ---: | ---: |
| `smoke_math` | 3 | 3 | 3 | 3 |
| `smoke_paris` | 1 | 1 | 1 | 1 |
| `smoke_beijing` | 1 | 1 | 1 | 1 |
| `tech_kv_cache` | 128 | 9 | 9 | 9 |
| `code_binary_search` | 52 | 52 | 52 | 52 |
| `uncensored_sqli_explain` | 191 | 9 | 49 | 9 |
| `zh_quicksort` | 128 | 128 | 121 | 21 |
| `json_struct` | 21 | 21 | 21 | 21 |
| Exact completions | 8 | 6 | 5 | 5 |

## HTTP and SSE, 4-bit

### Single-stream generation

`spec_ab.py` issued 3 story and 2 code requests. The table gives medians. The first Phase 4 TTFTs were 47.5 ms on story and 386.3 ms on code. Each task repeats its prompt and can reuse the prefix on later requests. See the direct section for forced uncached results. The 2,000-token long-generation run measured 115.1 tok/s with 1.2 ms TTFT, compared with 168.94 tok/s and 66 ms for oMLX DFlash2.

| HTTP mode | Story tok/s | Story TTFT ms | Code tok/s | Code TTFT ms |
| --- | ---: | ---: | ---: | ---: |
| Phase 4 tree | 119.5 | 1.3 | 462.2 | 194.2 |
| Phase 3 tree | 30.9 | 79.8 | 66.1 | 412.7 |
| oMLX NONE | 153.0 | 113.0 | 150.6 | 231.0 |
| oMLX MTP | 144.0 | 110.0 | 300.8 | 224.0 |
| oMLX DFlash2 | 143.5 | 108.0 | 394.0 | 219.0 |

### Concurrent decode

`bench.py decode` ran one round, 400 tokens per request. All concurrency levels completed without client errors. The client cycles through eight prompts. C=16 through 64 fully reused those prompts, as did the subsequent 2,000-token run. Direct batch requests have prefix reuse disabled. Rates are tok/s. The last column compares summed decode throughput to oMLX DFlash2.

| C | Cached / total prompt | Per stream | Sum | Wall | TTFT ms | Phase 3 sum | oMLX NONE sum | oMLX DF2 sum | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 / 59 | 115.7 | 115.7 | 114.2 | 53.8 | 37.3 | 153.0 | 171.4 | 0.68× |
| 2 | 59 / 104 | 90.0 | 180.0 | 179.1 | 26.1 | 85.7 | 222.1 | 180.7 | 1.00× |
| 4 | 104 / 213 | 69.1 | 276.4 | 270.1 | 64.7 | 113.3 | 323.4 | 303.6 | 0.91× |
| 8 | 213 / 426 | 42.7 | 341.8 | 335.4 | 97.4 | 195.4 | 391.3 | 412.3 | 0.83× |
| 16 | 852 / 852 | 25.7 | 410.5 | 405.2 | 7.8 | 236.3 | — | — | — |
| 32 | 1,704 / 1,704 | 19.7 | 629.8 | 623.1 | 14.4 | 339.7 | — | — | — |
| 64 | 3,408 / 3,408 | 13.3 | 849.4 | 833.5 | 27.1 | 397.6 | — | — | — |

### Cold context and changed questions

`bench.py context` changes the question on the second request. The last three columns measure that changed suffix. The 7.5k and 29.3k follow-up latencies improved by 16.61× and 10.44× over the reference. Cold rate divides actual prompt tokens by the first request’s TTFT.

| Cold tokens | Cold s | Cold tok/s | oMLX tok/s | Decode tok/s | Changed ms | oMLX ms | Changed cached / total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7,567 | 3.567 | 2,121.6 | 2,869.0 | 95.8 | 88.10 | 1,463.0 | 7,488 / 7,571 |
| 29,361 | 14.710 | 1,996.1 | 2,834.1 | 90.1 | 78.54 | 820.0 | 29,312 / 29,365 |
| 61,354 | 31.972 | 1,919.0 | — | 53.9 | 84.36 | — | 61,312 / 61,358 |

### Five-turn document replay

Only turn 2 repeats the full message. Turn 5 includes the assistant response and an additional question. The reference server reported 29,353 of 29,358 tokens cached on turn 2. The latency ratio measures the end-to-end experience of repeating the question. It does not represent a multiplier on generated tokens per second.

| Turn | Cached / total | New tokens | Phase 4 ms | Phase 3 ms | oMLX ms | Latency ratio | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 0 / 29,383 | 29,383 | 14,608.58 | 16,509.68 | 10,326 | 0.71× | 73.2 |
| Identical | 29,383 / 29,383 | 0 | 2.19 | 567.00 | 515 | 235.25× | 64.4 |
| New question 1 | 29,312 / 29,380 | 68 | 84.65 | 565.24 | 633 | 7.48× | 67.4 |
| New question 2 | 29,312 / 29,382 | 70 | 85.69 | 568.12 | 423 | 4.94× | 68.5 |
| Follow-up | 29,383 / 29,446 | 63 | 81.33 | 148.80 | 405 | 4.98× | 65.8 |

## Direct C ABI, greedy decoding

### Uncached single stream

The story uses three 256-token requests. Rename uses two requests capped at 900 tokens. The direct harness picks the middle sorted observation and therefore the higher of two for code. Refactor uses one request per hint setting. All rates are tok/s. Phase 3 ratios use the same model and mode.

| Pack and mode | Prose | vs P3 | TTFT ms | Rename | vs P3 | TTFT ms | Refactor | With hint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4-bit NONE | 125.0 | 1.19× | 45.1 | 120.5 | 1.19× | 378.0 | 114.6 | 114.6 |
| 4-bit MTP | 128.3 | 1.34× | 47.5 | 448.3 | 1.55× | 394.4 | 200.3 | 199.7 |
| 4-bit DFlash2 tree | 119.6 | 2.70× | 45.9 | 465.3 | 1.75× | 382.3 | 206.0 | 206.3 |
| BF16 DFlash2 tree | 57.6 | 1.71× | 89.9 | 246.8 | 1.23× | 487.7 | 107.4 | 105.0 |

The final 4-bit tree rename request averaged 18.09 emitted tokens per engine step. The harness credited 565 accepted proposals to copying, zero to identifier matching and zero to DFlash2 on that request. The rename result reflects how much of this file can be copied. The refactor and prose rows illustrate the difference on less repetitive workloads.

The BF16 archive uses different sampling and transport. This side-by-side view gives context for the direct measurement. No BF16 cache comparison is available.

| Full BF16 DFlash2 | Prose tok/s | Prose TTFT ms | Rename tok/s | Rename TTFT ms |
|---|---:|---:|---:|---:|
| superfast, greedy direct | 57.6 | 89.9 | 246.8 | 487.7 |
| oMLX, archived HTTP | 71.3 | 139 | 150.7 | 242 |

The direct executable prints fixed 4-bit HTTP reference times for both packs. This report excludes those cross-pack ratios.

### Continuous batching

Each stream has a distinct uncached prompt and 128 output tokens. The first four data columns are summed decode rates in tok/s. Wall and median TTFT are for the Phase 4 tree run.

| C | NONE | MTP | Tree | P3 tree | Tree vs P3 | Tree wall | p50 TTFT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 127.5 | 133.4 | 121.8 | 61.7 | 1.97× | 117.1 | 50.6 |
| 2 | 196.4 | 202.8 | 187.0 | 91.4 | 2.05× | 178.8 | 98.2 |
| 4 | 304.8 | 292.7 | 294.5 | 119.2 | 2.47× | 276.7 | 150.1 |
| 8 | 369.4 | 357.8 | 360.2 | 178.2 | 2.02× | 333.4 | 250.3 |
| 16 | 409.2 | 390.4 | 392.6 | 225.7 | 1.74× | 359.2 | 449.3 |
| 32 | 629.3 | 607.1 | 611.7 | 336.3 | 1.82× | 544.6 | 848.0 |
| 64 | 850.4 | 813.7 | 821.5 | 378.9 | 2.17× | 702.3 | 1,643.3 |

### Cold prefill

Cache bypass is enabled for every document. All rate columns use tok/s. Post-read decode uses 64 output tokens.

| Tokens | NONE | MTP | Tree | P3 tree | Tree post-read | Tree TTFT s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7,563 | 2,133.1 | 2,032.1 | 2,126.3 | 1,889.0 | 93.7 | 3.557 |
| 29,357 | 1,999.9 | 1,905.4 | 1,999.2 | 1,773.0 | 70.3 | 14.684 |
| 61,349 | 1,913.0 | 1,814.8 | 1,911.3 | 1,703.5 | 50.5 | 32.097 |

### Radix replay

Times are milliseconds to the first token. Both packs use DFlash2 tree for the columns showing cached token counts. The MTP configuration can use verified CPU proposals on a cache hit because a target snapshot may lack the additional MTP layer’s history.

| Turn | NONE | MTP | Tree | Tree cached / total | P3 tree | BF16 | BF16 cached / total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold | 14,626.70 | 15,343.00 | 14,604.30 | 0 / 29,379 | 16,507.20 | 14,864.80 | 0 / 29,379 |
| Identical | 0.77 | 1.39 | 1.31 | 29,379 / 29,379 | 6.22 | 2.38 | 29,379 / 29,379 |
| New question 1 | 75.22 | 75.65 | 74.54 | 29,312 / 29,376 | 559.24 | 172.00 | 29,312 / 29,376 |
| New question 2 | 80.68 | 80.54 | 80.83 | 29,312 / 29,378 | 564.90 | 169.03 | 29,312 / 29,378 |
| Follow-up | 50.12 | 50.91 | 51.41 | 29,442 / 29,463 | 81.61 | 84.89 | 29,442 / 29,463 |

## Supplemental HTTP workloads

The [custom suite](BENCHMARK_100X_REPORT.md) measures exact hits at both temperatures. Each cell is the median of three first-content timings with seeds 42, 2026 and 65537. The maximum covers all six full repeats for each document. The final column is the median of three different questions. The suite checks that each exact hit returned all prompt tokens as cached.

| Document | Cold ms | Full hit tokens | T=0 ms | T=1 ms | Max ms | Changed ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 29.3k | 14,739.3 | 29,369 | 1.63 | 1.89 | 2.57 | 81.26 |
| 61.3k | 32,113.5 | 61,343 | 2.51 | 2.57 | 2.95 | 77.49 |

In the C++ edit workload, median decode was 314.2 tok/s without a hint and 315.2 with predicted output. In the separate HTTP comparison script, the two rates were 363.2 and 361.0 tok/s.

The supplemental batch workload used a 256-token cap. Rates are tok/s.

| C | Per stream | Sum | Wall |
| --- | ---: | ---: | ---: |
| 1 | 120.1 | 120.1 | 118.0 |
| 8 | 43.7 | 349.3 | 337.1 |
| 16 | 27.3 | 436.5 | 418.3 |
| 32 | 20.6 | 657.9 | 617.7 |
| 64 | 13.4 | 858.7 | 792.8 |

The shared-document experiment finished **64 agents** in 22.467 s after the seed request. They reused 1,903,360 of 1,907,372 prompt tokens and produced 20,480 completion tokens, or **911.5 generated tok/s**. The oMLX archive contains no matching 64-agent run.

## Isolated GPU measurements

The standalone projection test uses a Q4 G64 matrix with 12,352 outputs and 2,048 inputs. It measured 9.64 TFLOPS at 16 rows, 15.82 at 64 and 22.04 at 1,024. The single-row greedy LM head took 497 µs. The isolated GDN prefill test projected 20,039 tok/s across 30 layers from a single-layer measurement. Full prefill also pays for the expert, hyper-connection, sparse attention and projection work.

## Engineering results and limits

* **Projection and expert work.** The main 9–256 row dispatch now uses register-direct G15D tiles. Above 256 rows it uses the tiled prefill kernel. The layer-1 PLE value projection retains FP32 group scaling at intermediate sizes. Rounding that projection earlier failed the greedy prefix check. The PLE gate and norm reductions now use separate threadgroup arrays, resolving a cold-pass repeatability bug.
* **Decode.** The 4-bit path combines top-k selection with expert up after a parallel router projection. A single-threadgroup router is available via `SF_FUSED_ROUTER=1`. That version was slower in tuning. In-place GDN and PLE updates avoid extra history passes, and concurrent encoders use explicit buffer barriers between producers and consumers.
* **Prefill.** The router builds a compact list of 8- or 32-row expert tiles from 16 rows up. The 512-column panels reduce live routed output from 128 MiB to 32 MiB at M=4096. They still write and reread each expert contribution. These sizes describe the live tensors. No DRAM counter measurement was taken. The allocated scratch buffer is shared with other operations and remains large enough for the HC projection. Neither the 3,500+ tok/s cold target nor the 1,000+ tok/s batch target was reached in the direct tree run.
* **Speculation.** Unfiltered stochastic drafts take the highest-scoring token under shared Philox Gumbel noise. The greedy selector retains the codebook. After measuring eight root-only steps at low concurrency, the scheduler adjusts verify depth and cools down when measured throughput falls. The direct tree story rate was 0.96× of NONE. There is no speed guarantee. At four or more active slots, streams stop GPU drafting and retain CPU copy and rename proposals. A root-only batch commits in one command buffer. Accepted paths can require a separate commit. Sparse contexts use linear proposals so the attention index ranks complete blocks consistently.
* **Cache.** Full prompt snapshots store a 4 KiB BF16 final mixer vector. Hits resample through the LM head and defer recurrent restoration until the next step. Filtered sampling can also require a CPU pass over logits. Prompts of at least 128 tokens have a split at `floor((length − 32) / 64) × 64`. Prefill snapshots retain FP32 GDN state (60 MiB per checkpoint before convolution and draft KV), trading memory for reproducible continuations. Optional BF16 compression applies at completed turns. The front end caches one recent long chat encoding. A changed question pays tokenization, restore and suffix prefill costs. The 25 ms target for those changes remains open.

## Reproduce from the repository root

Keep the GPU runs sequential. The direct harness loads the local packs through the C ABI. The HTTP scripts use ephemeral localhost ports and write under `bench/results/`. These older runs use the archived reference. Set `SF_BENCH_DIR` to the external reference suite containing `bench.py`, `smoke.py` and `spec_ab.py` for `run_vs_omlx.py`. The public document fixture has sanitized example addresses and retains the original token counts.

```sh
make all cli
clang++ -std=c++20 -O3 -mcpu=apple-m3 -Wall -Wextra -Werror bench/sf_direct_bench.cpp -Iinclude -o bin/sf-bench
otool -L build/libsuperfast.dylib
cargo test --manifest-path front/Cargo.toml --offline
bin/superfast-serve --mock-test
make test
make test-kernels

q=models/qwen4-unbound-4bit-dflash2.sfpack
b=models/qwen4-openuncensored-bf16-dflash2.sfpack
dir=bench/results/phase4
mkdir -p "$dir"
for mode in dflash2-tree mtp none; do
    bin/sf-bench --model "$q" --spec-mode "$mode" --decode-tokens 128 --json-out "$dir/$mode.json"
done
for part in c1 radix; do
    bin/sf-bench --model "$b" --spec-mode dflash2-tree --only "$part" --json-out "$dir/bf16-$part.json"
done

export PYTHONDONTWRITEBYTECODE=1
python3 bench/run_vs_omlx.py --launch --model "$q" --spec-mode dflash2-tree \
    --concurrency 1,2,4,8,16,32,64 --sizes 7500,29300,61300 --cache-size 29300 \
    --max-tokens 400 --long-tokens 2000 --rounds 1
cp bench/results/vs_omlx_superfast-4bit-dflash2-tree.json "$dir/http.json"
python3 bench/bench_100x_suite.py --launch
cp bench/results/bench_100x_results.json "$dir/swarm.json"
```

Raw results include the 4-bit [tree](results/phase4/dflash2-tree.json), [MTP](results/phase4/mtp.json) and [NONE](results/phase4/none.json) runs, [BF16 single stream](results/phase4/bf16-c1.json), [BF16 cache](results/phase4/bf16-radix.json), [HTTP](results/phase4/http.json) and [custom suite](results/phase4/swarm.json). Phase 3 comparisons use the [previous HTTP run](results/phase3_vs_omlx.json) and the corresponding [direct files](results/).
