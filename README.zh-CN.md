# superfast

[English](README.md) | **简体中文**

面向 Apple Silicon 的零框架 **Qwen4-35B-A3B** GPU 推理引擎，直接使用 **Metal 4.1**、C++20/ObjC++ 与仅依赖 `std` 的 Rust HTTP/SSE 服务端。本分支为 **128 GiB 统一内存（M5 Max · 40 核 GPU）** 增加 `SFPACK02` 紧凑无损架构。**52.35 GiB** 主包零拷贝映射到单个 `MTLBuffer`，40 层 routed MoE 离线只存一份行主序 **LL12**，省去 **60 GiB** 的 BF16 副本。**38.15 GiB** PLE n-gram 表从原始分片只读 `mmap` 按需访问。保留 512 GiB M3 Ultra 的全量 BF16 与 4-bit `SFPACK01` 包支持。

## 满血 BF16 实测对比 oMLX 0.8.5（M5 Max · 40 核 GPU · 128 GiB）

[单流 / 多流题目全文](bench/PROMPTS_M5_HORIZONTAL.md) · [便携题集 JSON](tests/golden/m5_horizontal_prompts.json) · [详细报告](bench/BENCHMARK_M5_MAX_128G.md) · [汇总 JSON](bench/results/m5_max_128g_paired_summary.json) · [原始数据](bench/results/m5_max_128g/)

同机分时运行 `OpenUncensored/Qwen4-35B-A3B-Uncensored` BF16，非思考、贪心、流式 HTTP。**MTP** 使用原生 MTP + Copy/SAM，**DFlash2** 在此基础上加入 RadixArk BF16 草稿。两列均对比 oMLX 开启 MTP。主表取自 `d6487b1`，superfast 使用 **512K 物理 KV 池、1M 逻辑窗口**。

| 单流 · 每路生成 token 数 | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | 加速倍数 (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C1` 中文 400 · TTFT, ms | 187.9 | **186.9** | 447.4 | 2.38× / 2.39× |
| `llm/C1` 中文 400 · E2E (decode), tok/s | 53.82 (55.08) | **54.00** (55.26) | 27.24 (28.03) | 1.98× / 1.98× |
| `sf/C1` 英文 256 · TTFT, ms | **242.2** | 262.4 | 448.2 | 1.85× / 1.71× |
| `sf/C1` 英文 256 · E2E (decode), tok/s | **54.05** (56.74) | 53.72 (56.63) | 26.97 (28.22) | 2.00× / 1.99× |
| Story · 256 · 首次 TTFT, ms | **95.5** | 95.6 | 186.0 | 1.95× / 1.95× |
| Story · 256 · E2E, tok/s | **52.99** | 47.82 | 19.48 | 2.72× / 2.46× |
| Story · 256 · decode, tok/s | **53.39** | 48.50 | 19.71 | 2.71× / 2.46× |
| Code Rename · 597 (EOS) · 首次 TTFT, ms | 1,299.0 | 1,263.5 | **630.7** | 0.49× / 0.50× |
| Code Rename · 597 (EOS) · E2E, tok/s | 172.84 | **181.80** | 46.66 | 3.70× / 3.90× |
| Code Rename · 597 (EOS) · decode, tok/s | 209.68 | **218.44** | 48.73 | 4.30× / 4.48× |

**TTFT** 从发起请求计至首个非空文本或推理片段。**E2E** 为整批输出 token 数除以从并发放行到全部流结束的墙钟时间，括号内是首末片段间估算的解码速率，多流取和。倍率按括号外的未舍入值计算，耗时取 oMLX ÷ superfast，吞吐取 superfast ÷ oMLX。Story 取 3 次、Code Rename 取 2 次的 E2E 和解码中位数，TTFT 列第一次请求。Code 上限 900，三端均自然结束于 597 token。

| 多流 · 整批 E2E (Σ decode) 与中位 TTFT | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | 加速倍数 (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `llm/C2` 中文 · E2E (Σ), tok/s | **71.65** (74.48) | 65.16 (74.48) | 35.17 (38.88) | 2.04× / 1.85× |
| `llm/C2` · TTFT, ms | 111.1 | **106.2** | 960.8 | 8.65× / 9.05× |
| `llm/C4` 中文 · E2E (Σ), tok/s | **87.87** (90.70) | 86.59 (89.36) | 53.78 (57.84) | 1.63× / 1.61× |
| `llm/C4` · TTFT, ms | 111.7 | **110.4** | 1,659.4 | 14.85× / 15.03× |
| `llm/C8` 中文 · E2E (Σ), tok/s | 107.27 (112.75) | **107.42** (112.54) | 60.40 (64.72) | 1.78× / 1.78× |
| `llm/C8` · TTFT, ms | 207.7 | **126.3** | 2,053.7 | 9.89× / 16.26× |
| `llm/C16` 中文 · E2E (Σ), tok/s | — | **130.38** (137.16) | — | — |
| `llm/C16` · TTFT, ms | — | **758.8** | — | — |
| `sf/C2` 中英 · E2E (Σ), tok/s | **67.89** (69.92) | 57.19 (66.26) | 34.73 (37.48) | 1.96× / 1.65× |
| `sf/C2` · TTFT, ms | **103.8** | 111.5 | 573.1 | 5.52× / 5.14× |
| `sf/C4` 中英 · E2E (Σ), tok/s | **88.68** (90.33) | 88.09 (89.77) | 61.29 (68.21) | 1.45× / 1.44× |
| `sf/C4` · TTFT, ms | **122.7** | 129.5 | 1,399.5 | 11.40× / 10.81× |
| `sf/C8` 中英 · E2E (Σ), tok/s | 101.64 (104.53) | **102.12** (105.10) | 85.38 (93.21) | 1.19× / 1.20× |
| `sf/C8` · TTFT, ms | **264.6** | 275.3 | 1,317.4 | 4.98× / 4.79× |
| `sf/C16` 中英 · E2E (Σ), tok/s | — | **115.77** (123.56) | — | — |
| `sf/C16` · TTFT, ms | — | **1,621.3** | — | — |

`llm` 每路 400 token，`sf` 每路 256。C1 → C2 → C4 → C8 依次扩充题目，前几题可命中缓存。C16 另启 16 槽进程，两批均冷读。oMLX 上限为 8 路。DFlash2 列标记服务启动模式，C16 接受的 DFlash 候选为 0。

**关闭投机的对照**（superfast `none --no-sam-copy` / oMLX `MTP=0`，tok/s）。中文 C1、C8 的 E2E 分别为 **66.28 / 57.32**、**164.68 / 141.29**，混合 C8 为 **60.77 / 121.48**。Story 解码 **78.06 / 59.17**，Code Rename **74.07 / 58.40**。[独立复测](bench/results/m5_max_128g/none_short_repeat.json)中 superfast 中文、混合 C8 分别为 **105.14、101.30**，中文 C8 两次排名反转。跨模式长输出仍可能分叉，见[报告第 9 节](bench/BENCHMARK_M5_MAX_128G.md)。

| 长文 · TTFT ms（冷读附有效 Prefill tok/s） | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | 加速倍数 (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| 7.5K · 首次冷读 | 7,769.74 (974.94) | 7,984.18 (948.75) | **3,967.71** (1,909.16) | 0.51× / 0.50× |
| 29.3K · 首次冷读 | 31,456.43 (933.77) | 32,190.36 (912.48) | **13,755.99** (2,135.29) | 0.44× / 0.43× |
| 127.5K · 首次冷读 | — | 159,703.61 (798.44) | **62,170.80** (2,051.03) | — / 0.39× |
| 7.5K¹ · 同问重放 | **3.91** | 5.51 | 327.30 | 83.79× / 59.36× |
| 29.3K² · 同问重放 | 4.33 | **4.31** | 582.65 | 134.44× / 135.23× |
| 127.5K · 同问重放 | — | **3.67** | 1,146.59 | — / 312.27× |
| 7.5K³ · 换问 | 403.86 | 368.14 | 4,150.90 | — |
| 29.3K · 换问 | **294.31** | 325.58 | 3,253.93 | 11.06× / 9.99× |
| 127.5K · 换问 | — | **325.30** | 3,996.53 | — / 12.29× |
| 29.3K² · 多轮追问 | **166.63** | 167.71 | 632.62 | 3.80× / 3.77× |

**长文首次冷读 oMLX 更快**。有效 Prefill = 未命中输入 token 数 ÷ TTFT。127,514 token 同问重放时 superfast 全部命中，换问命中 127,424 个。`—` 表示未测、无同口径指标或未通过配对条件。

- ¹ 7.5K 重放取 `core` 的 `llm/8000/warm`，语料来自 Python 标准库。7.5K 冷读和换问取固定文档 `7500@0`。
- ² 29.3K 重放及多轮追问用 `29300@400000`，冷读及换问用 `29300@30000`。
- ³ 7.5K 换问时 oMLX 实际复用 0 个 token，保留延迟，省略热读倍率。

| 启动与内存 · 8 槽 | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | 加速倍数 (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| 启动至 `/health` 200, s | **4.42** | 4.45 | 18.24 | 4.13× / 4.10× |
| Metal 显式分配 · 512K KV, GiB | 76.61 | 77.35 | — | — |
| Metal 显式分配 · 1M KV, GiB | 89.33 | 90.07 | — | — |
| Routed MoE 的 BF16 回退次数 | 0 | 0 | — | — |

启动计至模型加载且 `/health` 首次返回 200，未清理 OS 文件缓存。Metal 取 `metal_allocated_bytes`，oMLX 模型池记账口径不同。[1M 池独立容量冒烟](bench/results/m5_max_128g_1m_capacity.json)验证 1,048,576 个物理 token 的分配，本轮最长实测输入为 127,514。五组 superfast 进程的系统 Swap 采样均为 248.50 MiB。

## 单流 / 多流测试题集与跨笔记本横向评测

| 文件 | 题目与运行范围 |
| --- | --- |
| [题目全文 · Markdown](bench/PROMPTS_M5_HORIZONTAL.md) | Story、Code Rename 完整源码、中文与英文 C1、两套 16 题及全部长文问题，可直接复制 |
| [便携题集 · JSON](tests/golden/m5_horizontal_prompts.json) | 4 个单流入口、中文 16 题 × 400、混合 16 题 × 256、长文 5 问、追问、128K 两问及采样参数 |
| [原版 HTTP 题集](tests/golden/http_prompts.json) | Story × 256、Code Rename ≤ 900、混合前 8 题及固定 5 问 |
| [固定长文切片](tests/golden/qwen4_bench_docs.json) | 7.5K、两份 29.3K 和 61.3K 原文。常规冷读生成 256，热读和 `long128` 各生成 32 |
| [零依赖客户端](bench/paired_m5.py) | `--suite portable` 23 批 / 45 请求，`--suite c16` 2 批 / 32 请求，`--suite long128` 3 批 / 3 请求 |

**只需 Python 3.10+ 标准库**。在 macOS、Windows 或 Linux 上保留客户端、便携 JSON 与长文 JSON 的相对路径。从仓库根目录执行，Windows 可将 `python3` 换为 `py -3`。第一条在 A 机、第二条在 B 机运行，将两份结果放在一起执行第三条。示例假设两端启动时已关闭投机。请替换端口、`/v1/models` 中的模型 ID 和实际策略。`--strategy` 仅记录服务配置（`none`、`mtp`、`dflash2-tree`），不会修改服务。每轮使用相同的新 `--tag` 和全新输出文件名。

```sh
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy none --base-url http://127.0.0.1:8000 --model qwen4-35b-local --out A-portable.json
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy none --base-url http://127.0.0.1:18080 --model qwen4-35b-local --out B-portable.json
python3 -B bench/paired_m5.py compare A-portable.json B-portable.json
```

<details>
<summary>扩展组逐行命令 · 每套重启干净服务，先确认 16 路并发或 128K 上下文容量</summary>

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

- **跨版本**。`portable` 直接读取固定题集，跳过默认 `core` 中依赖本机 Python 源码的四个请求。相同套件和 tag 的 `plan_sha256` 应一致。用 `python3 -B bench/paired_m5.py plan --suite portable --tag lap01` 离线核对。模型别名可不同，主权重、分词器、聊天模板和采样应保持一致。倍率大于 1 表示 B 更快。策略不同加 `--cross-mode`，逐字校验加 `--strict-output`。
- **接口约定**。可测 superfast、oMLX 或提供相应 OpenAI 接口的 llama.cpp、vLLM、LM Studio、Ollama。客户端仅访问本机免鉴权 HTTP，基址不带 `/v1`。服务需支持 `/v1/models`、`/v1/chat/completions`、SSE `[DONE]`、`usage` 和题集的生成参数。忽略 `ignore_eos` 导致提前结束会校验失败。缺少缓存计数会警告，加 `--strict-cache` 可要求两端均报告命中量。

## M5 Max (128 GiB) 架构适配与核心优化点

1. **`SFPACK02` 单缓冲区 + CPU PLE**。主包小于本机 `maxBufferLength` **80.64 GiB**。CPU 按当前和前两个 token 哈希，从 128 个 PLE 分片取 `16 × 128 BF16 = 4 KiB/token`，分块预取到独立 scratch，外部表不进 Metal 驻留集。
2. **40 层 routed MoE 逐位无损 `Lossless12RowMajor`**。80 个张量分块编码后立即解码并与源 BF16 逐字节校验。直接、分组、分块内核分别覆盖 `M≤12`、`13–15`、`M≥16`。Rows=32 复用输入的两次线程组屏障。dense、共享专家和 MTP 保留 BF16。
3. **原生 MTP + 公开 DFlash2 + Copy/SAM**。命中前缀后恢复提示词索引，先保护页边界，再用首个 suffix token 或新 anchor 衔接 MTP。独立的 5 层 RadixArk BF16 草稿约 **0.74 GiB**。调度器随活跃槽数和历史连续性选择提案路径。
4. **64-token CoW Radix GDN+QSA + 归约对齐**。KV 按页共享，GDN 状态、卷积历史与读出向量按检查点恢复。紧凑 BF16 单槽 `M≤8` 对齐 HC、适用投影和 GDN 的累加顺序。Story 两档验证预算 × 三种模式的前 **64/64** 个原始 ID 一致，完整 256-token 请求中树模式与另两种模式共享前 763 个字符。

## 快速开始（M5 Max 128 GiB & 通用构建）

需要支持 Metal 4.1 的 macOS、Apple Clang（C++20）、Cargo 和 Python 3.10+。从仓库根目录运行，`SF_PLE_ROOT` 指向包含 `tiktoken.model` 与原始 safetensors 的本地模型目录。已有包时跳过对应打包命令，打包会覆盖指定输出文件。**运行期间保留源分片**。

```sh
# 1. 编译与自检，CPU 默认 native
make -j4 all cli && bin/superfast-serve --mock-test
export SF_PLE_ROOT="$HOME/llm/models/Qwen4-35B-A3B-Uncensored"

# 2. 一条命令生成紧凑主包，原生 MTP 即可使用
python3 pack/sf_pack_qwen4.py --model "$SF_PLE_ROOT" --compact-ll12 \
    --threads 12 --output models/qwen4-bf16-ll12.sfpack
make test-m5 && make test-kernels

# 3. 可选的公开 DFlash2 草稿，下载需要 hf CLI
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/RadixArk-DFlash2
python3 pack/sf_pack_qwen4.py --dflash models/RadixArk-DFlash2 \
    --dflash-quant bf16 --output models/qwen4-dflash2-bf16.sfpack
make test-m5-tokens M5_SOURCE="$SF_PLE_ROOT" && make test-m5-story M5_SOURCE="$SF_PLE_ROOT"

# 4. 任选一条启动，切换前先停止当前进程
scripts/serve-m5-qwen4.sh mtp
scripts/serve-m5-qwen4.sh dflash2-tree
scripts/serve-m5-qwen4.sh dflash2-tree --max-slots 16
KV_POOL_TOKENS=1048576 scripts/serve-m5-qwen4.sh mtp
```

[启动脚本](scripts/serve-m5-qwen4.sh)默认监听 `127.0.0.1:18080`，模型名 `qwen4-35b-local`，8 槽、4,096 行预填、16 个 Radix 检查点、524,288 个共享物理 KV token。`scripts/serve-m5-qwen4.sh none` 同时关闭 Copy/SAM。详见[容量、验收与完整配对流程](docs/m5-max-128g.md)。

- **接口**。OpenAI `/v1/chat/completions`、`/v1/responses`，Anthropic `/v1/messages` 与 `/v1/messages/count_tokens`，另有 `/v1/models`、`/tokenize`、`/detokenize`、`/metrics`、`/health`、`/cache/reset`。
- **工具调用**。服务按 `output_config.effort` 和 `adaptive` 等字段切换思考模式。三种协议支持 Qwen4 `<tool_call>` 转换，Claude Code 嵌套 WebSearch 可通过 `SF_WEBSEARCH_PYTHON` 调用 `ddgs`，用 `OFFLINE=1` 关闭。

## 满血 BF16 · 1M 上下文实测对比 oMLX 0.8.9（M3 Ultra · 80 核 GPU · 512 GiB）

在统一 **1M（`1,048,576`）** 上下文窗口下，使用完全相同的 `Qwen4-35B-A3B-Uncensored` 满血 BF16 主权重与 `DFlash2` 草稿权重，按 29 组 SHA-256 哈希一致的流式 HTTP 请求外加 `146.6k` 超长上下文配对实测（[详细报告](bench/BENCHMARK_BF16_VS_OMLX.md) · [原始 JSON](bench/results/bf16_vs_omlx.json)）。

| 测试项 | superfast (1M) | oMLX 0.8.9 (1M) | 加速倍数 |
| --- | ---: | ---: | ---: |
| 冷启动就绪耗时, s | **10.0** | 41.0 | **4.10×** |
| Story 自然语言单路 (`C=1`), tok/s | **113.08** *(直测 **112.4 / 143.5**)* | 74.09 | **1.53×** |
| Story 同前缀重问 TTFT, ms | **2.45** | 77.22 | **31.5×** |
| Code rename 代码改写 (`C=1`), tok/s | **845.26** *(直测 **841.7 / 728.9**)* | 229.61 | **3.68×** |
| C++20 重构 / 新写 Python (`C=1` / `C=2`), tok/s | **474.6 / 631.1** · **172.5 / 233.3** | — | — |
| `C=1` 并发 sum / wall, tok/s | **140.86 / 134.20** | 88.79 / 86.45 | **1.59× / 1.55×** |
| `C=2` 并发 sum / wall, tok/s | **158.45 / 148.42** | 110.31 / 99.18 | **1.44× / 1.50×** |
| `C=4` 并发 sum / wall, tok/s | **179.92 / 177.08** | 150.49 / 130.70 | **1.20× / 1.35×** |
| `C=8` 并发 sum / wall, tok/s | **233.96 / 229.82** | 226.90 / 175.47 | **1.03× / 1.31×** |
| `C=16` 并发 sum / wall, tok/s | **420.74 / 419.74** | — *(上限 C=8)* | **2.39×** vs C=8 wall |
| `C=32` 并发 sum / wall, tok/s | **711.35 / 709.52** | — *(上限 C=8)* | **4.04×** vs C=8 wall |
| `C=64` 并发 sum / wall, tok/s | **685.94 / 683.57** | — *(上限 C=8)* | **3.90×** vs C=8 wall |
| 冷 Prefill `7.5k` / `29.3k`, tok/s | **2,921.02 / 2,930.93** | 2,804.79 / 2,788.73 | **1.04× / 1.05×** |
| `7.5k` 换问题缓存命中 TTFT, ms | **148.37** | 1,504.37 | **10.1×** |
| `29.3k` 首次冷首字 TTFT, ms | **9,987.15** | 10,629.86 | **1.06×** |
| `29.3k` 同问题重问 TTFT, ms | **2.81** | 456.97 | **162.6×** |
| `29.3k` 换问题缓存命中 TTFT, ms | **145.56** | 927.32 | **6.37×** |
| `29.3k` 多轮追问 TTFT, ms | **88.95** | 445.67 | **5.01×** |
| `146.6k` 超长上下文冷 Prefill, tok/s | 2,276.67 | **2,615.47** | 0.87× |
| `146.6k` 换问题缓存命中 TTFT, ms | **184.10** *(命中 146,560)* | 3,338.57 *(命中 143,360)* | **18.1×** |
| `146.6k` 同问题重问 TTFT, ms | **15.02** *(命中 146,642)* | 1,218.05 *(命中 146,637)* | **81.1×** |

### 复现 M3 Ultra 全量包

以下为原版 512 GiB 配置。全量 BF16 在启动时构建 LL12，64 槽结果来自上表的独立测试。`make test` 和 `make test-verify` 还需备好 Makefile 指定的 Q4 包。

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

原版基准分开执行。`paired_bf16.py` 连接已启动的 HTTP 服务。运行 `paired_c12.py` 直测 C ABI 或执行验证测试前，先停止服务。

```sh
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:18080 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m --extended --metrics --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
make test-kernels && make test-verify
```
