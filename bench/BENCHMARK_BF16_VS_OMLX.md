# Qwen4 BF16 over HTTP on M3 Ultra

**oMLX led on story generation, cold document reads and throughput at C=1–8.** Superfast completed the rename at 239.13 tok/s versus 216.35 tok/s and returned the first token of the repeated 29.3k question in 3.29 ms versus 516.72 ms. Changing the question raised superfast latency to about 185 ms. At C=64 superfast delivered 454.33 tok/s across all streams including prompt processing.

The [measurement JSON](results/bf16_vs_omlx.json) includes timings, counts, request hashes and weight verification. The common sequence took 85.54 s on [3] oMLX 0.8.9 with DFlash2 and 106.84 s on [5] superfast with DFlash2-Tree. The extended superfast run took 182.30 s in total. Bracketed numbers identify the two launch profiles.

## Single-stream decode

| Single stream | [3] oMLX 0.8.9 | [5] superfast |
| --- | ---: | ---: |
| Story · median decode | 73.33 tok/s | 56.22 tok/s |
| Story · median TTFT | 141.88 ms | 3.06 ms |
| Code rename · median decode | 216.35 tok/s | 239.13 tok/s |
| Code rename · median TTFT | 245.73 ms | 253.98 ms |

## Concurrent decode

| Clients | [3] sum | [5] sum | [3] wall | [5] wall | [3] median TTFT, ms | [5] median TTFT, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C=1 | 86.76 | 57.96 | 83.09 | 56.33 | 141.31 | 144.82 |
| C=2 | 100.04 | 93.33 | 92.33 | 91.13 | 231.05 | 50.04 |
| C=4 | 149.24 | 128.12 | 130.41 | 126.13 | 358.35 | 70.94 |
| C=8 | 220.41 | 150.19 | 166.12 | 147.23 | 780.87 | 103.79 |
| C=16 | — | 224.15 | — | 220.87 | — | 18.42 |
| C=32 | — | 395.35 | — | 393.00 | — | 31.45 |
| C=64 | — | 455.46 | — | 454.33 | — | 64.46 |

Rates are in tok/s. Sum adds the per-stream decode rates. Wall divides all generated tokens by the elapsed time from releasing the client barrier until the last stream finishes. It includes queueing, prompt processing and HTTP overhead. Each stream returned 256 tokens. Above eight clients only superfast was tested, cycling the same eight prompts.

## Cold prefill

| Document | [3] prompt tokens | [5] prompt tokens | [3] TTFT, s | [5] TTFT, s | [3] tok/s | [5] tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7.5k | 7,576 | 7,576 | 2.683 | 3.663 | 2,823.31 | 2,068.04 |
| 29.3k | 29,374 | 29,374 | 10.623 | 14.855 | 2,765.18 | 1,977.38 |

Cold throughput divides server-reported prompt tokens by HTTP time to first token (TTFT). Both servers reported zero cached tokens on these requests. The JSON includes a subsequent changed question for each document.

## Five-turn prefix replay on a separate 29.3k document

| Turn | [3] TTFT, ms | [5] TTFT, ms | [3] cached / total tokens | [5] cached / total tokens |
| --- | ---: | ---: | ---: | ---: |
| 1 · Cold | 10,601.34 | 14,752.36 | 0 / 29,397 | 0 / 29,397 |
| 2 · Identical question | 516.72 | 3.29 | 29,392 / 29,397 | 29,397 / 29,397 |
| 3 · Changed question | 682.14 | 185.40 | 28,672 / 29,394 | 29,312 / 29,394 |
| 4 · Another question | 380.66 | 185.19 | 29,373 / 29,396 | 29,312 / 29,396 |
| 5 · Follow-up | 447.58 | 99.63 | 29,392 / 29,428 | 29,397 / 29,428 |

Turn two resends the same user message. Turns three and four change the suffix. Turn five adds a fixed assistant sentence and user follow-up to the initial message, so both servers see exactly the same history. The first request allows 256 output tokens and subsequent turns allow 32.

## Startup and memory

| Measurement | [3] oMLX | [5] superfast |
| --- | ---: | ---: |
| Launcher start to first one-token HTTP 200 | 22.14 s | 18.94 s |
| Complete launcher, including self-checks | 22.64 s | 25.17 s |
| Resident set after launcher | 63.03 GiB | 110.68 GiB |
| Peak sampled resident set during benchmark | 63.86 GiB | 113.64 GiB |
| Peak macOS physical footprint | 110.02 GiB | 23.82 GiB |
| System reclaimable memory after launcher | 364 GiB | 344 GiB |

Both were fresh process launches. The filesystem cache was left intact after weight verification. The first row includes launcher preflight, readiness polling and warm-up. Only the superfast launcher also synchronized desktop clients and tested the extra endpoints.

Memory uses macOS `proc_pid_rusage` for the server process. RSS was sampled every 100 ms through each benchmark, including the extra high-concurrency requests for superfast. Physical footprint is the OS lifetime peak at the end of the test. File-backed mappings and Metal allocations affect these measures differently. Neither alone measures total unified-memory demand. The system-wide reclaimable estimates before launch were about 470 GiB and 471 GiB, respectively.

## What the comparison holds constant

On 27 December 2026 (UTC+8), a Mac Studio with an M3 Ultra, 80 GPU cores, 512 GiB of unified memory and macOS 27.3.1 ran one server at a time. Both listened on loopback port 8004 with 131,072 tokens of context. The client used streaming `/v1/chat/completions`, temperature zero, thinking off and one warm-up before measurement.

- **Target.** Both used the full BF16 `OpenUncensored/Qwen4-35B-A3B-Uncensored` checkpoint. All 112,753,381,400 bytes of the target payload matched the source shards in pack order.
- **Draft.** The ordinary oMLX profile used a different DFlash2 checkpoint. This run pointed it to `Qwen4-35B-A3B-Dflash2-Uncensored-Agent`, the source embedded in the superfast pack. All 91 packed draft views matched a fresh draft-only repack. Both engines applied 4-bit affine quantization in groups of 64 to eligible draft layers. Their layer selection, proposal strategies and verification kernels differ. BF16 describes the target.
- **Pairing.** All 29 measured request hashes matched after excluding only the model ID. The client ran the same sequence through C=8, cold documents and prefix replay before adding 112 requests on superfast. Exact user prompts are in [the prompt fixture](../tests/golden/http_prompts.json) and [the document fixture](../tests/golden/qwen4_bench_docs.json). Example addresses were sanitized and token lengths rechecked before either run.
- **Timing.** Single-stream decode divides completion tokens minus one by the elapsed time between first and last nonempty SSE deltas. Story used three 256-token requests. Rename used two requests capped at 900 so the entire file could be returned. All four rename completions contained 597 tokens. Prompt caching stayed enabled across repetitions. Concurrency and document measurements used one round. This is a timing comparison, with no scoring of generated text.

## Reproduce the HTTP measurements

Use the [paired client](paired_bf16.py) with Python 3.10+ from the repository root. Its only dependencies are the standard library and files in this repository. Start each server separately with the matching checkpoints and primary ID. Choose a new shared tag for each pair to avoid earlier prefix-cache entries. The script checks the primary ID and rejects cached cold reads. Startup and OS memory were recorded separately by the launcher and process monitor.

```sh
mkdir -p bench/results_raw
tag="bf16-$(date +%s)"
# With oMLX 0.8.9, DFlash2 and eight slots
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-uncensored-bf16 \
    --out bench/results_raw/omlx.json

# Stop oMLX and start superfast with DFlash2-Tree, 64 slots and 32 verify rows.
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-superfast-bf16 \
    --extended --out bench/results_raw/superfast.json
```
