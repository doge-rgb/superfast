# superfast

**English** | [简体中文](README.zh-CN.md)

Zero-framework **Qwen4-35B-A3B** inference on Apple Silicon, built directly on **Metal 4.1**, C++20/ObjC++ and a `std`-only Rust HTTP/SSE server. This branch adds lossless `SFPACK02` for **128 GiB Macs (M5 Max · 40 GPU cores)**. One zero-copy `MTLBuffer` maps the **52.35 GiB** target pack. The 40 layers of routed MoE weights are encoded offline in a single row-major **LL12** representation, eliminating a **60 GiB** BF16 copy. The CPU reads the **38.15 GiB** PLE n-gram table on demand from read-only `mmap` views of the original shards. Full BF16 and 4-bit `SFPACK01` packs for the 512 GiB M3 Ultra remain supported.

## Full BF16 vs oMLX 0.8.5 (M5 Max · 40 GPU cores · 128 GiB)

[Single-stream and concurrent prompts](bench/PROMPTS_M5_HORIZONTAL.md) · [Portable JSON](tests/golden/m5_horizontal_prompts.json) · [Full report](bench/BENCHMARK_M5_MAX_128G.md) · [Summary JSON](bench/results/m5_max_128g_paired_summary.json) · [Raw results](bench/results/m5_max_128g/)

Same Mac, one server at a time, `OpenUncensored/Qwen4-35B-A3B-Uncensored` BF16, greedy streaming HTTP with thinking off. **MTP** uses native MTP + Copy/SAM. **DFlash2** adds the RadixArk BF16 draft. Both columns compare against oMLX with MTP enabled. The `d6487b1` runs used a **512K physical KV pool and 1M logical context** on superfast.

| Single stream · output tokens | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | Speedup (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C1` Chinese 400 · TTFT, ms | 187.9 | **186.9** | 447.4 | 2.38× / 2.39× |
| `llm/C1` Chinese 400 · E2E (decode), tok/s | 53.82 (55.08) | **54.00** (55.26) | 27.24 (28.03) | 1.98× / 1.98× |
| `sf/C1` English 256 · TTFT, ms | **242.2** | 262.4 | 448.2 | 1.85× / 1.71× |
| `sf/C1` English 256 · E2E (decode), tok/s | **54.05** (56.74) | 53.72 (56.63) | 26.97 (28.22) | 2.00× / 1.99× |
| Story · 256 · first TTFT, ms | **95.5** | 95.6 | 186.0 | 1.95× / 1.95× |
| Story · 256 · E2E, tok/s | **52.99** | 47.82 | 19.48 | 2.72× / 2.46× |
| Story · 256 · decode, tok/s | **53.39** | 48.50 | 19.71 | 2.71× / 2.46× |
| Code Rename · 597 (EOS) · first TTFT, ms | 1,299.0 | 1,263.5 | **630.7** | 0.49× / 0.50× |
| Code Rename · 597 (EOS) · E2E, tok/s | 172.84 | **181.80** | 46.66 | 3.70× / 3.90× |
| Code Rename · 597 (EOS) · decode, tok/s | 209.68 | **218.44** | 48.73 | 4.30× / 4.48× |

**TTFT** measures time to the first nonempty text or reasoning delta. **E2E** divides all output tokens by wall time from batch release through the last stream's completion. Parentheses show estimated decode speed between first and last deltas, summed across streams. Speedups use unrounded values outside parentheses, oMLX ÷ superfast for time and superfast ÷ oMLX for rates. Story and Code Rename show first-request TTFT and median rates across three and two runs respectively. Code stopped naturally at 597 tokens on all three servers, below the 900-token cap.

| Concurrent · batch E2E (Σ decode) and median TTFT | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | Speedup (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C2` Chinese · E2E (Σ), tok/s | **71.65** (74.48) | 65.16 (74.48) | 35.17 (38.88) | 2.04× / 1.85× |
| `llm/C2` · TTFT, ms | 111.1 | **106.2** | 960.8 | 8.65× / 9.05× |
| `llm/C4` Chinese · E2E (Σ), tok/s | **87.87** (90.70) | 86.59 (89.36) | 53.78 (57.84) | 1.63× / 1.61× |
| `llm/C4` · TTFT, ms | 111.7 | **110.4** | 1,659.4 | 14.85× / 15.03× |
| `llm/C8` Chinese · E2E (Σ), tok/s | 107.27 (112.75) | **107.42** (112.54) | 60.40 (64.72) | 1.78× / 1.78× |
| `llm/C8` · TTFT, ms | 207.7 | **126.3** | 2,053.7 | 9.89× / 16.26× |
| `llm/C16` Chinese · E2E (Σ), tok/s | — | **130.38** (137.16) | — | — |
| `llm/C16` · TTFT, ms | — | **758.8** | — | — |
| `sf/C2` Mixed · E2E (Σ), tok/s | **67.89** (69.92) | 57.19 (66.26) | 34.73 (37.48) | 1.96× / 1.65× |
| `sf/C2` · TTFT, ms | **103.8** | 111.5 | 573.1 | 5.52× / 5.14× |
| `sf/C4` Mixed · E2E (Σ), tok/s | **88.68** (90.33) | 88.09 (89.77) | 61.29 (68.21) | 1.45× / 1.44× |
| `sf/C4` · TTFT, ms | **122.7** | 129.5 | 1,399.5 | 11.40× / 10.81× |
| `sf/C8` Mixed · E2E (Σ), tok/s | 101.64 (104.53) | **102.12** (105.10) | 85.38 (93.21) | 1.19× / 1.20× |
| `sf/C8` · TTFT, ms | **264.6** | 275.3 | 1,317.4 | 4.98× / 4.79× |
| `sf/C16` Mixed · E2E (Σ), tok/s | — | **115.77** (123.56) | — | — |
| `sf/C16` · TTFT, ms | — | **1,621.3** | — | — |

Each `llm` stream generates 400 tokens and each `sf` stream 256. C1 → C2 → C4 → C8 adds prompts in order, so earlier prompts may hit cache. C16 used a new 16-slot process and both batches started cold. oMLX was limited to eight streams. DFlash2 denotes the server mode. No DFlash proposals were accepted during C16.

**Target only** (superfast `none --no-sam-copy` / oMLX `MTP=0`, tok/s). Chinese C1 and C8 E2E reached **66.28 / 57.32** and **164.68 / 141.29**. Mixed C8 reached **60.77 / 121.48**. Story decoded at **78.06 / 59.17**, Code Rename at **74.07 / 58.40**. In an [independent repeat](bench/results/m5_max_128g/none_short_repeat.json), superfast scored **105.14** on Chinese C8 and **101.30** on mixed C8, reversing the Chinese C8 ranking. Longer greedy outputs can diverge across modes. See [section 9](bench/BENCHMARK_M5_MAX_128G.md).

| Long context · TTFT in ms (cold prefill in tok/s) | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | Speedup (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| 7.5K · cold | 7,769.74 (974.94) | 7,984.18 (948.75) | **3,967.71** (1,909.16) | 0.51× / 0.50× |
| 29.3K · cold | 31,456.43 (933.77) | 32,190.36 (912.48) | **13,755.99** (2,135.29) | 0.44× / 0.43× |
| 127.5K · cold | — | 159,703.61 (798.44) | **62,170.80** (2,051.03) | — / 0.39× |
| 7.5K¹ · exact repeat | **3.91** | 5.51 | 327.30 | 83.79× / 59.36× |
| 29.3K² · exact repeat | 4.33 | **4.31** | 582.65 | 134.44× / 135.23× |
| 127.5K · exact repeat | — | **3.67** | 1,146.59 | — / 312.27× |
| 7.5K³ · changed question | 403.86 | 368.14 | 4,150.90 | — |
| 29.3K · changed question | **294.31** | 325.58 | 3,253.93 | 11.06× / 9.99× |
| 127.5K · changed question | — | **325.30** | 3,996.53 | — / 12.29× |
| 29.3K² · follow-up | **166.63** | 167.71 | 632.62 | 3.80× / 3.77× |

**oMLX was faster on cold long prompts.** Effective prefill is uncached input tokens ÷ TTFT. On the 127,514-token input, superfast reused the entire prompt on replay and 127,424 tokens on the changed question. A dash indicates an untested case, unavailable metric or failed pairing check.

- ¹ The 7.5K repeat is `llm/8000/warm` from `core`, using Python source. The cold and changed-question tests use the fixed `7500@0` document.
- ² The 29.3K repeat and follow-up use `29300@400000`. Cold and changed-question results use `29300@30000`.
- ³ oMLX reused zero tokens on the 7.5K changed question. Both latencies are shown without a warm-cache speedup.

| Startup and memory · 8 slots | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | Speedup (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| Launch to `/health` 200, s | **4.42** | 4.45 | 18.24 | 4.13× / 4.10× |
| Metal buffers · 512K KV, GiB | 76.61 | 77.35 | — | — |
| Metal buffers · 1M KV, GiB | 89.33 | 90.07 | — | — |
| Routed MoE BF16 fallbacks | 0 | 0 | — | — |

Startup ends at the first `/health` 200 with the model loaded. OS file caches were retained. Metal figures use `metal_allocated_bytes`. oMLX reports different model-pool accounting. A [separate 1M capacity test](bench/results/m5_max_128g_1m_capacity.json) allocated 1,048,576 physical tokens. The longest timed input was 127,514. System swap usage stayed at 248.50 MiB across samples from all five superfast runs.

## Single-stream and concurrent prompts for cross-laptop benchmarks

| File | Contents and generation limits |
| --- | --- |
| [Full prompts · Markdown](bench/PROMPTS_M5_HORIZONTAL.md) | Copyable Story and Code Rename including source, Chinese and English C1, both 16-prompt sets and all long-context questions |
| [Portable fixture · JSON](tests/golden/m5_horizontal_prompts.json) | Four single-stream entries, 16 Chinese × 400, 16 mixed × 256, five document questions, follow-up, two 128K questions and sampling parameters |
| [Original HTTP fixture](tests/golden/http_prompts.json) | Story × 256, Code Rename ≤ 900, first eight mixed prompts and five document questions |
| [Fixed document slices](tests/golden/qwen4_bench_docs.json) | 7.5K, two 29.3K and one 61.3K text. Standard cold reads generate 256 tokens, warm reads and `long128` generate 32 |
| [Standard-library client](bench/paired_m5.py) | `--suite portable` 23 batches / 45 requests, `--suite c16` 2 / 32, `--suite long128` 3 / 3 |

**Python 3.10+ standard library only.** On macOS, Windows or Linux, keep the client, portable JSON and document JSON at the relative paths above. Run from the repository root. On Windows, substitute `py -3` for `python3` if needed. Run line 1 on laptop A and line 2 on B. Copy both results to one machine for line 3. This example assumes both servers started with speculation disabled. Match the port and model ID from `/v1/models`. The `--strategy` flag records the server configuration (`none`, `mtp`, `dflash2-tree`) without changing it. Use a fresh shared `--tag` and new filenames per pair.

```sh
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy none --base-url http://127.0.0.1:8000 --model qwen4-35b-local --out A-portable.json
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy none --base-url http://127.0.0.1:18080 --model qwen4-35b-local --out B-portable.json
python3 -B bench/paired_m5.py compare A-portable.json B-portable.json
```

<details>
<summary>Copyable C16 and 128K runs · start fresh servers and check capacity for each suite</summary>

```sh
python3 -B bench/paired_m5.py run --suite c16 --tag lap01 --strategy none --base-url http://127.0.0.1:8000 --model qwen4-35b-local --out A-c16.json
python3 -B bench/paired_m5.py run --suite c16 --tag lap01 --strategy none --base-url http://127.0.0.1:18080 --model qwen4-35b-local --out B-c16.json
python3 -B bench/paired_m5.py compare A-c16.json B-c16.json
```

```sh
python3 -B bench/paired_m5.py run --suite long128 --tag lap01 --strategy none --base-url http://127.0.0.1:8000 --model qwen4-35b-local --out A-long128.json
python3 -B bench/paired_m5.py run --suite long128 --tag lap01 --strategy none --base-url http://127.0.0.1:18080 --model qwen4-35b-local --out B-long128.json
python3 -B bench/paired_m5.py compare A-long128.json B-long128.json
```

</details>

- **Cross-version runs.** `portable` reads fixed fixtures and skips the four requests in the default `core` suite that depend on local Python source. The same suite and tag should yield the same `plan_sha256`. Check offline with `python3 -B bench/paired_m5.py plan --suite portable --tag lap01`. Model aliases may differ. Match target weights, tokenizer, chat template and sampling. Speedups above 1 favor B. Add `--cross-mode` for different strategies or `--strict-output` for exact output checks.
- **Server contract.** Use superfast, oMLX, or a compatible configuration of llama.cpp, vLLM, LM Studio or Ollama. The client uses unauthenticated loopback HTTP. Omit `/v1` from the base URL. Servers must support `/v1/models`, `/v1/chat/completions`, SSE `[DONE]`, `usage` and the fixture's generation options. Early stopping on an `ignore_eos` request fails validation. Missing cache counts trigger warnings. Add `--strict-cache` to require both servers to report them.

## M5 Max (128 GiB) architecture and optimizations

1. **Single-buffer `SFPACK02` + CPU PLE.** The target fits the **80.64 GiB** `maxBufferLength` on this Mac. The CPU hashes the current and previous two tokens, gathers `16 × 128 BF16 = 4 KiB/token` from 128 PLE shards and prefetches chunks into dedicated scratch. The external table stays outside the Metal residency set.
2. **Row-major LL12 for 40 routed MoE layers.** The packer decodes each chunk of the 80 tensors and byte-compares it with the original BF16. Direct, grouped and tiled kernels cover `M≤12`, `13–15` and `M≥16`. Rows=32 reuses both input barriers. Dense projections, shared experts and MTP retain BF16.
3. **Native MTP + public DFlash2 + Copy/SAM.** Prefix hits restore the prompt index and protect the boundary page before the first suffix token or a new anchor resumes MTP. The separate five-layer RadixArk BF16 draft adds about **0.74 GiB**. Active slots and continuity of model state determine which proposals run.
4. **64-token CoW Radix GDN+QSA cache and consistent reductions.** KV pages are shared. Checkpoints restore GDN state, convolution history and readout vectors. Small single-slot compact BF16 batches (`M≤8`) align HC, eligible projections and GDN accumulation order. All **64** Story token IDs in the probe matched across two verify budgets and three modes. On the 256-token HTTP request the tree mode shared 763 characters with the others before diverging.

## Quickstart (M5 Max 128 GiB and general build)

Requires macOS with Metal 4.1, Apple Clang (C++20), Cargo and Python 3.10+. Run from the repository root. Set `SF_PLE_ROOT` to the local model directory containing `tiktoken.model` and the original safetensors. Skip packing if you already have the packs. Packing replaces the specified output. **Keep the source shards in place while serving.**

```sh
# 1. Build and check the server. CPU defaults to native.
make -j4 all cli && bin/superfast-serve --mock-test
export SF_PLE_ROOT="$HOME/llm/models/Qwen4-35B-A3B-Uncensored"

# 2. Pack the target in one step. Native MTP needs only this pack.
python3 pack/sf_pack_qwen4.py --model "$SF_PLE_ROOT" --compact-ll12 \
    --threads 12 --output models/qwen4-bf16-ll12.sfpack
make test-m5 && make test-kernels

# 3. Optional public DFlash2 draft. Download requires the hf CLI.
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/RadixArk-DFlash2
python3 pack/sf_pack_qwen4.py --dflash models/RadixArk-DFlash2 \
    --dflash-quant bf16 --output models/qwen4-dflash2-bf16.sfpack
make test-m5-tokens M5_SOURCE="$SF_PLE_ROOT" && make test-m5-story M5_SOURCE="$SF_PLE_ROOT"

# 4. Choose one. Stop the current process before switching.
scripts/serve-m5-qwen4.sh mtp
scripts/serve-m5-qwen4.sh dflash2-tree
scripts/serve-m5-qwen4.sh dflash2-tree --max-slots 16
KV_POOL_TOKENS=1048576 scripts/serve-m5-qwen4.sh mtp
```

The [launcher](scripts/serve-m5-qwen4.sh) defaults to `127.0.0.1:18080`, model `qwen4-35b-local`, eight slots, 4,096-row prefill chunks, 16 Radix checkpoints and 524,288 shared physical KV tokens. `scripts/serve-m5-qwen4.sh none` also disables Copy/SAM. See [capacity, tests and the complete paired workflow](docs/m5-max-128g.md).

- **Endpoints.** OpenAI `/v1/chat/completions` and `/v1/responses`, Anthropic `/v1/messages` and `/v1/messages/count_tokens`, plus `/v1/models`, `/tokenize`, `/detokenize`, `/metrics`, `/health` and `/cache/reset`.
- **Tools.** The server uses `output_config.effort` and `adaptive` to toggle thinking. All three APIs translate Qwen4 `<tool_call>` messages. Claude Code nested WebSearch uses `ddgs` via `SF_WEBSEARCH_PYTHON`. Set `OFFLINE=1` to disable it.

## Full BF16 @ 1M Context vs oMLX 0.8.9 (M3 Ultra · 80 GPU · 512 GiB)

Paired streaming HTTP benchmark at **1M (`1,048,576`)** max context on identical `Qwen4-35B-A3B-Uncensored` BF16 target bytes and `DFlash2` draft weights across 29 SHA-256-matched requests plus `146.6k`-token ultra-long context tests ([report](bench/BENCHMARK_BF16_VS_OMLX.md) · [JSON](bench/results/bf16_vs_omlx.json)).

| Workload | superfast (1M) | oMLX 0.8.9 (1M) | Speedup |
| --- | ---: | ---: | ---: |
| Cold startup to ready, s | **10.0** | 41.0 | **4.10×** |
| Story decode (`C=1`), tok/s | **113.08** *(direct **112.4 / 143.5**)* | 74.09 | **1.53×** |
| Story cached repeat TTFT, ms | **2.45** | 77.22 | **31.5×** |
| Code rename decode (`C=1`), tok/s | **845.26** *(direct **841.7 / 728.9**)* | 229.61 | **3.68×** |
| C++20 refactor / New Python (`C=1` / `C=2`), tok/s | **474.6 / 631.1** · **172.5 / 233.3** | — | — |
| `C=1` sum / wall, tok/s | **140.86 / 134.20** | 88.79 / 86.45 | **1.59× / 1.55×** |
| `C=2` sum / wall, tok/s | **158.45 / 148.42** | 110.31 / 99.18 | **1.44× / 1.50×** |
| `C=4` sum / wall, tok/s | **179.92 / 177.08** | 150.49 / 130.70 | **1.20× / 1.35×** |
| `C=8` sum / wall, tok/s | **233.96 / 229.82** | 226.90 / 175.47 | **1.03× / 1.31×** |
| `C=16` sum / wall, tok/s | **420.74 / 419.74** | — *(max C=8)* | **2.39×** vs C=8 wall |
| `C=32` sum / wall, tok/s | **711.35 / 709.52** | — *(max C=8)* | **4.04×** vs C=8 wall |
| `C=64` sum / wall, tok/s | **685.94 / 683.57** | — *(max C=8)* | **3.90×** vs C=8 wall |
| Cold prefill `7.5k` / `29.3k`, tok/s | **2,921.02 / 2,930.93** | 2,804.79 / 2,788.73 | **1.04× / 1.05×** |
| `7.5k` Changed question TTFT, ms | **148.37** | 1,504.37 | **10.1×** |
| `29.3k` Cold TTFT, ms | **9,987.15** | 10,629.86 | **1.06×** |
| `29.3k` Exact repeat TTFT, ms | **2.81** | 456.97 | **162.6×** |
| `29.3k` Changed question TTFT, ms | **145.56** | 927.32 | **6.37×** |
| `29.3k` Follow-up TTFT, ms | **88.95** | 445.67 | **5.01×** |
| `146.6k` Cold prefill, tok/s | 2,276.67 | **2,615.47** | 0.87× |
| `146.6k` Changed question TTFT, ms | **184.10** *(146,560 cached)* | 3,338.57 *(143,360 cached)* | **18.1×** |
| `146.6k` Exact repeat TTFT, ms | **15.02** *(146,642 cached)* | 1,218.05 *(146,637 cached)* | **81.1×** |

### Reproduce the M3 Ultra full-pack run

The original 512 GiB configuration encodes LL12 at startup. Its 64-slot results belong to the separate benchmark above. `make test` and `make test-verify` also require the Q4 pack named in the Makefile.

```sh
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent \
    --output models/qwen4-openuncensored-bf16-dflash2.sfpack
make all cli
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --max-model-len 1048576 \
    --spec-mode dflash2-tree --max-verify-rows 48
```

Run the original benchmarks separately. `paired_bf16.py` uses the running HTTP server. Stop the server before the direct C ABI run with `paired_c12.py` or the verification tests.

```sh
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:18080 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m --extended --metrics --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
make test-kernels && make test-verify
```

## Cross-Device Comparison vs RTX Spark N1X (Blackwell) & Zero-Loss BF16 Precision Analysis

### Same prompts with DFlash2, different weight and KV precision

[doge-rgb/superfast-blackwell](https://github.com/doge-rgb/superfast-blackwell) · [Paired report @ 52ab9ee](https://github.com/doge-rgb/superfast-blackwell/blob/52ab9ee/bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md) · [Summary JSON](https://github.com/doge-rgb/superfast-blackwell/blob/52ab9ee/bench/results/m5_horizontal/summary_vs_m5_max_128g.json) · [Benchmark client](bench/paired_m5.py) · [Full prompts](bench/PROMPTS_M5_HORIZONTAL.md)

**Full BF16 on M5 Max reached 67% of Spark’s single-stream Chinese E2E rate** (54.00 vs 80.64 tok/s). M5 delivered the first token sooner at Chinese C8 (126.29 vs 249.33 ms) and was slightly faster on the 127.5K exact repeat (3.67 vs 4.06 ms). Spark led by **2.34× / 2.18×** on Chinese and mixed C16 throughput and **2.51×** on Code Rename decode. Cold TTFT at 127.5K was **49.17 s** on Spark and **159.70 s** on M5 Max.

- **RTX Spark N1X** (Blackwell `sm_121a` · 120 GiB unified memory) used `Qwen4-35B-A3B-Uncensored-1.8-NVFP4.basalt`, hybrid DFlash2 and **INT8 KV** with 1,077,248 physical tokens shared across 64 slots. NVFP4 shares one 8-bit scale across 16 lossy 4-bit E2M1 values, about **4.5 bits/weight**.
- **M5 Max** (40 GPU cores · 128 GiB unified memory) used a **16-bit BF16** target, lossless LL12 routed MoE, DFlash2 and **BF16 KV** with 524,288 physical tokens across eight slots (16 for C16). Each active routed weight occupies about **2.70×** as many encoded bytes as on Spark (12.13 / 4.5). Caching and reuse affect actual memory traffic.
- Both used the same `paired_m5.py`, tag `m5-1227-1448` and greedy streaming HTTP with thinking off. `portable` covered 23 batches / 45 requests, `c16` 2 / 32 and `long128` 3 / 3. Request hashes, message hashes and prompt token counts matched on **80/80** pairs. Output hashes matched on **2/80**, both Code Rename trials. These whole-system timings do not establish model quality.

| Workload | RTX Spark N1X · NVFP4 | M5 Max · BF16 LL12 | Spark speedup |
| --- | ---: | ---: | ---: |
| `llm/C1` Chinese · TTFT, ms | **61.39** | 186.93 | 3.04× |
| `llm/C1` Chinese · E2E, tok/s | **80.64** | 54.00 | 1.49× |
| `sf/C1` English · TTFT, ms | **76.33** | 262.43 | 3.44× |
| `sf/C1` English · E2E, tok/s | **94.59** | 53.72 | 1.76× |
| Story · 256 · decode, tok/s | **81.26** | 48.50 | 1.68× |
| Code Rename · 597 (EOS) · E2E, tok/s | **485.34** | 181.80 | 2.67× |
| Code Rename · 597 (EOS) · decode, tok/s | **548.44** | 218.44 | 2.51× |
| `llm/C8` Chinese · E2E, tok/s | **217.99** | 107.42 | 2.03× |
| `llm/C8` Chinese · median TTFT, ms | 249.33 | **126.29** | 0.51× |
| `llm/C16` Chinese · E2E, tok/s | **304.85** | 130.38 | 2.34× |
| `sf/C16` Mixed · E2E, tok/s | **252.51** | 115.77 | 2.18× |
| 29.3K cold · TTFT, ms | **10,072.48** | 32,190.36 | 3.20× |
| 29.3K exact repeat · TTFT, ms | **1.74** | 4.31 | 2.48× |
| 29.3K changed question · TTFT, ms | **56.60** | 325.58 | 5.75× |
| 127.5K cold · TTFT, ms | **49,171.71** | 159,703.61 | 3.25× |
| 127.5K exact repeat · TTFT, ms | 4.06 | **3.67** | 0.90× |
| 127.5K changed question · TTFT, ms | **64.76** | 325.30 | 5.02× |
| First suite · launch to `/health` 200, s | 9.06 | **4.45** | 0.49× |
| `c16` launch to ready, s | **1.43** | 4.40 | 3.08× |
| `long128` launch to ready, s | **1.43** | 3.16 | 2.20× |
| Peak RSS, GiB | 56.46 / 53.41 / 56.76 | 65.83 / 57.37 / 66.34 | — |
| Peak GPU, GiB | 45.69 / 45.71 / 45.68 | — | — |
| Peak system UMA increase, GiB | 45.77 / 45.26 / 45.02 | — | — |
| Explicit Metal buffers, GiB | — | 77.35 / 77.97 / 77.35 | — |

Ratios use unrounded rates (Spark ÷ M5) or times (M5 ÷ Spark). Spark ran each suite once. Story and Code Rename use median rates over three and two trials within the suite. C1 through C8 progressively reused earlier prompts. Both standalone C16 batches had zero cache hits, and M5 accepted zero DFlash2 draft tokens at C16.

The 29.3K cold read and changed question use `29300@30000`. The exact repeat uses `29300@400000`. On the changed 127.5K question, Spark processed 26 uncached input tokens and M5 processed 90. Startup timing ends when `/health` returns 200 with `loaded=true`. OS file caches were retained.

Memory figures are listed in order for the first suite (Spark `portable`, M5 `core`), `c16` and `long128`. Spark GPU usage peaked near **45.7 GiB**. UMA is the system-wide increase from before launch. M5 Metal figures are explicit allocations at the end of each run. These counters overlap and cannot be added. Spark’s 4-bit weights reduce the bytes needed to read a block, and large prefill batches can use [CUDA Tensor Core block-scaled MMA](https://github.com/doge-rgb/superfast-blackwell/blob/52ab9ee/kernels/gemm/sf_moe.cu#L981-L983). Scheduling, speculation and cache policies also differ, so these runs cannot isolate the contribution of quantization or hardware.

### Why keep BF16 with lossless LL12?

1. **Recover the published weights bit for bit.** The release configurations for `Qwen/Qwen4-35B-A3B` and `OpenUncensored/Qwen4-35B-A3B-Uncensored` specify `bfloat16` (1 sign bit, 8 exponent bits, 7 fraction bits). The OpenUncensored checkpoint used here contains no native FP8 copy. The official `Qwen/Qwen4-35B-A3B-FP8` variant uses dynamic FP8 post-training quantization (PTQ), keeping modules such as `hc_*`, `mtp.*`, the router and vision components in BF16. Zero loss means recovering every original BF16 bit pattern. Floating-point reduction order can still change generated tokens.
2. **LL12 compresses only exponents.** FP8 E4M3 reduces the fraction from 7 bits to 3. Rounding is generally irreversible. MLX `mxfp8` shares one E8M0 scale across 32 E4M3 values without an additive bias. The shared scale cannot recover those four bits of precision. The [LL12 codec](pack/sf_ll12_codec.hpp) preserves the sign and all 7 fraction bits. **99.976%** of the encoded exponents fall in `[110,124]`. A side table restores the remaining **0.024%** (7,816,164 values). The [packer’s byte comparison](pack/sf_pack_qwen4.py) covered 40 layers, 80 tensors and **32,212,254,720 BF16 values with 0 bit mismatches**. Fifteen common exponents plus one escape require 4 bits. Including a 32-bit offset per 256 values and 16 bits per escape gives **12.13 bits/weight**, close to the 12-bit floor for this fixed-width layout. Estimating the entropy bound would require the full weight distribution.
3. **Prioritize large BF16 matrix multiplies.** On M5 Max (`MTLGPUFamilyApple10`), Metal 4.1 `simdgroup_matrix` supports FP16/BF16. The [device probe](src/sf_device_layout.h) verified BF16 inputs with FP32 accumulation. The matrix paths examined here do not issue direct `FP8 × FP8` MMA. MLX 0.32.5’s `fp_quantized_nax.h` decodes and scales MXFP8 weights to 16-bit floating point before matrix multiplication. Nearly halving storage does not imply twice the compute throughput. QMM took **54.1%** of [segmented GPU time over 4,096 rows and the first four layers](bench/BENCHMARK_M5_MAX_128G.md), mostly in [tiled BF16 GEMM](kernels/sf_qmm.metal). On the same Mac, oMLX with MTP reached **1,909 / 2,135 tok/s** on cold 7.5K / 29.3K BF16 prompts. The next targets are tile sizes, data reuse and threadgroup scheduling at large M.
