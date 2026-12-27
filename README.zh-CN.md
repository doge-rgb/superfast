# superfast

[English](README.md) | **简体中文**

面向 Apple Silicon 的零框架 **Qwen4-35B-A3B** 原生 GPU 推理引擎——直接基于 **Metal 4.1**、C++20/ObjC++ 与零第三方依赖（仅 `std`）的 Rust HTTP/SSE 服务端编写，不依赖 MLX、oMLX、MPSGraph、PyTorch 或 llama.cpp。

本分支专为 **128 GiB 统一内存机型（Apple M5 Max · 40 核 GPU）** 打造 `SFPACK02` 满血零损失架构：通过 **40 层 Routed MoE 离线逐位无损 `LL12` 编码**（`60 GiB → 45.48 GiB`，`0 bit` 误差）与 **外部 `mmap` 按需读取 `38.15 GiB` PLE 表**，将整个满血 BF16 主模型压入 **`52.35 GiB` 单 `MTLBuffer` 零拷贝包**（突破 M5 Max 单 Buffer `80.64 GiB` 硬件上限），完整支持 **1M（`1,048,576` tokens）** 逻辑上下文、**MTP + 5 层 DFlash2 + Copy/SAM** 混合投机解码与 **64-token CoW Radix GDN+QSA** 前缀缓存。

---

## 满血 BF16 实测对比 oMLX 0.8.5（M5 Max · 40 核 GPU · 128 GiB）

📄 **评测题集与数据直达**：[单流 / 多流测试题目全文](bench/PROMPTS_M5_HORIZONTAL.md) · [跨笔记本便携题集 JSON](tests/golden/m5_horizontal_prompts.json) · [零依赖评测脚本](bench/paired_m5.py) · [完整评测报告](bench/BENCHMARK_M5_MAX_128G.md) · [配对汇总 JSON](bench/results/m5_max_128g_paired_summary.json) · [原始结果](bench/results/m5_max_128g/)

在同一台 **M5 Max（40 核 GPU · 128 GiB）** 上分时独占运行同一份 `OpenUncensored/Qwen4-35B-A3B-Uncensored` 满血 BF16 权重（关闭思考、贪心解码、流式 HTTP）：

- **单流（`C=1`）出字与首字**：中英文日常问答 E2E 达 **`54.0 tok/s`**（oMLX `27.0–27.2 tok/s`，**快 `1.98×–2.00×`**），首字 TTFT **`186.9–242.2 ms`**（**快 `1.85×–2.39×`**）；长篇故事 Decode **`53.39 tok/s`**（**快 `2.71×`**）；代码改写 Decode 达 **`218.44 tok/s`**（oMLX `48.73 tok/s`，**快 `4.48×`**）。
- **多流并发（`C=2..16`）吞吐与首字**：8 路中文并发整批 E2E 达 **`107.42 tok/s`**（oMLX `60.40 tok/s`，**快 `1.78×`**），中位首字 TTFT 仅 **`126.3 ms`**（oMLX `2,053.7 ms`，**快 `16.26×`**）；可扩展至 **16 路并发 `130.38 tok/s`**（oMLX 上限为 8 路）。
- **长文前缀缓存与冷启动**：`29.3K / 127.5K` 同文档换问 TTFT 仅 **`294.3 / 325.3 ms`**（**快 `11.1× / 12.3×`**），同问重放 **`4.31 / 3.67 ms`**（**快 `135× / 312×`**）；冷启动就绪仅 **`4.42 s`**（oMLX `18.24 s`，**快 `4.13×`**）。唯一短板为首次无缓存超长文冷读 Prefill（`~800–975 tok/s` vs oMLX `~1,909–2,135 tok/s`）。

### 1. 单流（`C=1`）TTFT 与 E2E / Decode 出字速度

| 单流场景（每路生成长度） | 指标 | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | 加速倍数 (MTP / DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C1` 中文问答（400 tok） | 首字 TTFT, ms | 187.9 | **186.9** | 447.4 | **2.38× / 2.39×** |
| `llm/C1` 中文问答（400 tok） | E2E (Decode), tok/s | 53.82 (55.08) | **54.00** (55.26) | 27.24 (28.03) | **1.98× / 1.98×** |
| `sf/C1` 英文问答（256 tok） | 首字 TTFT, ms | **242.2** | 262.4 | 448.2 | **1.85× / 1.71×** |
| `sf/C1` 英文问答（256 tok） | E2E (Decode), tok/s | **54.05** (56.74) | 53.72 (56.63) | 26.97 (28.22) | **2.00× / 1.99×** |
| `Story` 英文故事（256 tok） | 首次 TTFT, ms | **95.5** | 95.6 | 186.0 | **1.95× / 1.95×** |
| `Story` 英文故事（256 tok） | E2E (Decode), tok/s | **52.99** (**53.39**) | 47.82 (48.50) | 19.48 (19.71) | **2.72× / 2.46×** |
| `Code Rename` 代码重构（597 tok EOS） | 首次 TTFT, ms | 1,299.0 | 1,263.5 | **630.7** | 0.49× / 0.50× |
| `Code Rename` 代码重构（597 tok EOS） | E2E, tok/s | 172.84 | **181.80** | 46.66 | **3.70× / 3.90×** |
| `Code Rename` 代码重构（597 tok EOS） | 纯 Decode, tok/s | 209.68 | **218.44** | 48.73 | **4.30× / 4.48×** |

### 2. 多流并发（`C=2 / 4 / 8 / 16`）中位 TTFT 与整批 E2E 出字速度

| 并发场景（每路生成长度） | 指标 | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | 加速倍数 (MTP / DFlash2) |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C2` 中文 2 路（2×400 tok） | 整批 E2E (Σ Decode), tok/s | **71.65** (74.48) | 65.16 (74.48) | 35.17 (38.88) | **2.04× / 1.85×** |
| `llm/C2` 中文 2 路 | 中位 TTFT, ms | 111.1 | **106.2** | 960.8 | **8.65× / 9.05×** |
| `llm/C4` 中文 4 路（4×400 tok） | 整批 E2E (Σ Decode), tok/s | **87.87** (90.70) | 86.59 (89.36) | 53.78 (57.84) | **1.63× / 1.61×** |
| `llm/C4` 中文 4 路 | 中位 TTFT, ms | 111.7 | **110.4** | 1,659.4 | **14.85× / 15.03×** |
| `llm/C8` 中文 8 路（8×400 tok） | 整批 E2E (Σ Decode), tok/s | 107.27 (112.75) | **107.42** (112.54) | 60.40 (64.72) | **1.78× / 1.78×** |
| `llm/C8` 中文 8 路 | 中位 TTFT, ms | 207.7 | **126.3** | 2,053.7 | **9.89× / 16.26×** |
| `llm/C16` 中文 16 路（16×400 tok，冷读） | 整批 E2E (Σ Decode), tok/s | — | **130.38** (137.16) | — *(上限 C=8)* | **2.16×** *(对比 oMLX C=8)* |
| `llm/C16` 中文 16 路 | 中位 TTFT, ms | — | **758.8** | — *(上限 C=8)* | — |
| `sf/C2` 中英混合 2 路（2×256 tok） | 整批 E2E (Σ Decode), tok/s | **67.89** (69.92) | 57.19 (66.26) | 34.73 (37.48) | **1.96× / 1.65×** |
| `sf/C2` 中英混合 2 路 | 中位 TTFT, ms | **103.8** | 111.5 | 573.1 | **5.52× / 5.14×** |
| `sf/C4` 中英混合 4 路（4×256 tok） | 整批 E2E (Σ Decode), tok/s | **88.68** (90.33) | 88.09 (89.77) | 61.29 (68.21) | **1.45× / 1.44×** |
| `sf/C4` 中英混合 4 路 | 中位 TTFT, ms | **122.7** | 129.5 | 1,399.5 | **11.40× / 10.81×** |
| `sf/C8` 中英混合 8 路（8×256 tok） | 整批 E2E (Σ Decode), tok/s | 101.64 (104.53) | **102.12** (105.10) | 85.38 (93.21) | **1.19× / 1.20×** |
| `sf/C8` 中英混合 8 路 | 中位 TTFT, ms | **264.6** | 275.3 | 1,317.4 | **4.98× / 4.79×** |
| `sf/C16` 中英混合 16 路（16×256 tok，冷读） | 整批 E2E (Σ Decode), tok/s | — | **115.77** (123.56) | — *(上限 C=8)* | **1.36×** *(对比 oMLX C=8)* |
| `sf/C16` 中英混合 16 路 | 中位 TTFT, ms | — | **1,621.3** | — *(上限 C=8)* | — |

> **口径说明**：**TTFT** 为请求发出至收到首个非空 token 的端到端耗时；**E2E** 为整批总输出 token 数 ÷ 从并发放行到最后一股流结束的墙钟总耗时（括号内为首末 token 间的纯解码速率之和）。**MTP** 列启用原生 MTP + Copy/SAM；**DFlash2** 列在此基础上加载 RadixArk 5 层 BF16 草稿模型。无投机基线（`none` vs oMLX `MTP=0`）详见 [完整评测报告](bench/BENCHMARK_M5_MAX_128G.md)。

### 3. 长上下文 Prefill / 前缀缓存命中 TTFT 与系统启动内存

| 长上下文 / 系统指标 | superfast (MTP) | superfast (DFlash2) | oMLX 0.8.5 (MTP=1) | 加速倍数 (MTP / DFlash2) |
| --- | ---: | ---: | ---: | ---: |
| `7.5K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | 7,769.7 (974.9) | 7,984.2 (948.8) | **3,967.7** (**1,909.2**) | 0.51× / 0.50× |
| `29.3K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | 31,456.4 (933.8) | 32,190.4 (912.5) | **13,756.0** (**2,135.3**) | 0.44× / 0.43× |
| `127.5K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | — | 159,703.6 (798.4) | **62,170.8** (**2,051.0**) | — / 0.39× |
| `7.5K` 同问重放 TTFT, ms | **3.91** | 5.51 | 327.30 | **83.8× / 59.4×** |
| `29.3K` 同问重放 TTFT, ms | 4.33 | **4.31** | 582.65 | **134.4× / 135.2×** |
| `127.5K` 同问重放 TTFT, ms（全量命中 127,514 tok） | — | **3.67** | 1,146.59 | — / **312.3×** |
| `7.5K` 同文档换问 TTFT, ms | 403.86 | **368.14** | 4,150.90 *(复用 0 tok)* | **10.3× / 11.3×** |
| `29.3K` 同文档换问 TTFT, ms | **294.31** | 325.58 | 3,253.93 | **11.1× / 10.0×** |
| `127.5K` 同文档换问 TTFT, ms（命中 127,424 tok） | — | **325.30** | 3,996.53 | — / **12.3×** |
| `29.3K` 多轮追问 TTFT, ms | **166.63** | 167.71 | 632.62 | **3.80× / 3.77×** |
| 服务冷启动至 `/health` 就绪, s | **4.42** | 4.45 | 18.24 | **4.13× / 4.10×** |
| Metal 显式分配（512K / 1M 物理 KV 池）, GiB | 76.61 / 89.33 | 77.35 / 90.07 | — | 0 次 BF16 回退 |

---

## 单流 / 多流测试题集与跨笔记本横向评测

为了方便在其他 Mac / Windows / Linux 笔记本或工作站上用完全相同的题目与口径做横向对比，所有单流、多流与长文测试题均已整理为独立文件，配套零第三方依赖（仅需 Python 3.10+ 标准库）的流式评测客户端：

| 文件链接 | 内容说明 |
| --- | --- |
| **[bench/PROMPTS_M5_HORIZONTAL.md](bench/PROMPTS_M5_HORIZONTAL.md)** | **人类可读题目全文**：含 `Story`、`Code Rename` 完整源码、中英文 `C=1`、两套 `C=1..16` 并发题集与全部长文问题，可直接打开审阅或复制 |
| **[tests/golden/m5_horizontal_prompts.json](tests/golden/m5_horizontal_prompts.json)** | **跨平台便携题集 JSON**：4 个单流基准、中文 16 并发题 × 400 tok、中英混合 16 并发题 × 256 tok、长文问答与固定采样参数 |
| **[tests/golden/qwen4_bench_docs.json](tests/golden/qwen4_bench_docs.json)** | **固定长文语料切片**：`7.5K`、`29.3K` 与 `127.5K` 测试所用的确定性文本切片，保证不同机器输入 token 数 100% 一致 |
| **[bench/paired_m5.py](bench/paired_m5.py)** | **零依赖横向评测客户端**：支持 superfast、oMLX、vLLM、llama.cpp、LM Studio 等任意兼容 OpenAI `/v1/chat/completions` 流式 SSE 的服务 |

### 跨机器三步横向对比命令

在仓库根目录下执行（替换 `--base-url` 端口、`--model` 模型名与 `--strategy` 标签即可；倍率 `> 1` 代表 B 机更快）：

```sh
# 1. 在 A 机跑标准便携套件（单流 + C1..C8 多流 + 7.5K/29.3K 长文，共 23 批 / 45 请求）
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy dflash2-tree \
    --base-url http://127.0.0.1:8000 --model qwen4-35b-local --out A-portable.json

# 2. 在 B 机跑完全相同的套件
python3 -B bench/paired_m5.py run --suite portable --tag lap01 --strategy dflash2-tree \
    --base-url http://127.0.0.1:18080 --model qwen4-35b-local --out B-portable.json

# 3. 输出逐项配对加速比（若两台机器投机/量化策略不同，加 --cross-mode）
python3 -B bench/paired_m5.py compare --cross-mode A-portable.json B-portable.json
```

如需加测 **16 路高并发** 或 **128K 超长上下文**，在干净重启的服务上分别把 `--suite portable` 替换为 `--suite c16`（2 批 / 32 请求）或 `--suite long128`（3 批 / 3 请求）即可。

---

## M5 Max (128 GiB) 架构适配与核心优化点

1. **`SFPACK02` 单 `MTLBuffer` 零拷贝 + CPU 按需 `mmap` 读取 PLE（突破 `80.64 GiB` 单 Buffer 限制）**
   M5 Max 128 GiB 机型的 `MTLDevice.maxBufferLength` 上限为 **`80.64 GiB`**，推荐最大 GPU 工作集为 **`107.52 GiB`**，无法直接把原始 `105.5 GiB` BF16 全量塞进单个 Metal Buffer。`SFPACK02` 将占总体积 36% 但每 token 仅访问极少行的 **`38.15 GiB` PLE n-gram 表** 移出 Metal 驻留集，由 CPU 从原始 safetensors 只读 `mmap` 按需收集（`4 KiB/token`）并异步流水线预取至轻量 scratch（`127.5K` 长文下 CPU PLE 等待仅 **`8.71 ms`**），使 GPU 主包缩小至 **`52.35 GiB`**，一次零拷贝直通 GPU。
2. **40 层 Routed MoE 离线逐位无损 `LL12` 行主序压缩（省去 `60 GiB` BF16 副本，`0 bit` 误差）**
   打包阶段直接将 40 层共 80 个 Routed MoE 专家权重编码为行主序 `Lossless12RowMajor`（`60 GiB → 45.48 GiB`，每个分块编码后立即解码与源 BF16 逐字节比对校验），彻底省去启动期 GPU 重编码与双份驻留，并针对 `M≤12`、`13..15`、`M≥16` 全区间实现专用 Metal 核函数，全程 **0 次 BF16 回退**。
3. **原生 `MTP + 5 层 DFlash2` 概率树 + `Copy/SAM` 混合投机（代码改写提速 `4.48×`）**
   融合 Qwen4 原生 1 层 BF16 **MTP** 头、5 层 **RadixArk DFlash2** 块扩散草稿（仅 `0.74 GiB`）与 O(1) 在线标识符替换 **Copy/SAM** 草稿，由成本校准规划器根据活跃并发槽数动态调度验证预算。
4. **64-Token 细粒度 CoW Radix `GDN+QSA` 前缀缓存与归约对齐（长文换问提速 `11×–12.3×`）**
   以 64-token 细粒度写时复制共享 QSA + MTP KV 分页，并同步保存循环 GatedDeltaNet 状态、卷积历史与末层读出快照，避免 oMLX 粗粒度缓存导致的尾部大段重算；同时对齐小批量（`M≤8`）紧凑 BF16 下 `HC` 与 `GDN` 的浮点归约顺序，确保 `none / mtp / dflash2-tree` 跨模式验证一致性。

---

## 快速开始

环境要求：支持 Metal 4.1 的 macOS、Apple Clang（C++20）、Cargo、Python 3.10+。运行期间请保留原始 safetensors 目录供 PLE 只读 `mmap` 访问。

```sh
# 1. 编译引擎与服务端（仅依赖 macOS 原生系统框架）
make -j4 all cli && bin/superfast-serve --mock-test
export SF_PLE_ROOT="$HOME/llm/models/Qwen4-35B-A3B-Uncensored"

# 2. 打包紧凑无损 BF16+LL12 主包（仅用原生 MTP 只需这一步）
python3 pack/sf_pack_qwen4.py --model "$SF_PLE_ROOT" --compact-ll12 \
    --threads 12 --output models/qwen4-bf16-ll12.sfpack
make test-m5 && make test-kernels

# 3. （可选）下载并打包公开 DFlash2 BF16 草稿包
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/RadixArk-DFlash2
python3 pack/sf_pack_qwen4.py --dflash models/RadixArk-DFlash2 \
    --dflash-quant bf16 --output models/qwen4-dflash2-bf16.sfpack

# 4. 启动服务（默认 127.0.0.1:18080，模型名 qwen4-35b-local，512K 物理 KV / 1M 逻辑上下文）
scripts/serve-m5-qwen4.sh dflash2-tree          # 推荐：MTP + DFlash2 + Copy/SAM
scripts/serve-m5-qwen4.sh mtp                   # 仅原生 MTP + Copy/SAM
scripts/serve-m5-qwen4.sh dflash2-tree --max-slots 16
KV_POOL_TOKENS=1048576 scripts/serve-m5-qwen4.sh dflash2-tree
```

- **多协议兼容**：同时支持 OpenAI `/v1/chat/completions`、`/v1/responses` 与 Anthropic `/v1/messages`（含 `/v1/messages/count_tokens` 及 `output_config.effort` / `adaptive` 思考档位切换），以及 `/v1/models`、`/tokenize`、`/detokenize`、`/metrics`、`/health`、`/cache/reset`。
- **Agent 与工具调用**：三套协议均支持 Qwen4 `<tool_call>` 双向转换，并内置 Claude Code 嵌套 `WebSearch` 支持（`OFFLINE=1` 可关闭）。更多容量与验证细节见 [docs/m5-max-128g.md](docs/m5-max-128g.md)。

---

## 横向对比 RTX Spark N1X (Blackwell) · M5 Max (`MLX-8bit` vs 满血 `BF16`) 与精度分析

🔗 **跨机对比仓库与原始数据**：[doge-rgb/superfast-blackwell](https://github.com/doge-rgb/superfast-blackwell) · [RTX Spark 最新配对报告 (`8d73939`)](https://github.com/doge-rgb/superfast-blackwell/blob/8d73939/bench/results/m5_horizontal/BENCHMARK_VS_M5_MAX_128G.md) · [三方对比汇总 JSON](bench/results/m5_max_128g_q8_vs_bf16_vs_spark.json) · [M5 8-bit 原始结果](bench/results/m5_max_128g_q8/) · [评测客户端](bench/paired_m5.py) · [题目全文](bench/PROMPTS_M5_HORIZONTAL.md)

- **零损失选型结论**：如果要求 **100% 零精度损失**，不存在既无损又比当前更快的精度（包括 `FP8` / `MXFP8`），保持 **满血 `BF16`（配合逐位无损 `LL12`）** 就是本机零损失下的最优解。
- **微损高吞吐选型与最新对决结论（`MLX-8bit` vs 最新调优版 RTX Spark `NVFP4`）**：
  - 本机 M5 Max 运行 [`AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit)（`Q8_G64` 8-bit 仿射量化，与 BF16 母本 top-1 一致率 **`93.98%`**、KLD 仅 `0.033`，**量化误差比 4-bit `NVFP4` 小一个数量级**），相比本机满血 BF16 全面提速 **`2.28×–2.69×`**（中文单流 `133.70 tok/s`，`C=16` `342.85 tok/s`）。
  - 对比完成最新一轮 `sm_121a` 底层调优（`8d73939`）的 **RTX Spark N1X（4-bit `NVFP4` + `INT8` KV）**：Spark 凭借 4-bit 硬件 Tensor Core 与中文紧凑草稿头扩容，**重新在中文单流（`160.23` vs `133.70 tok/s`，快 `1.20×`）、代码改写（decode `757.08` vs `318.54 tok/s`，快 `2.38×`）、`C=2..16` 整批并发吞吐（`C=16` `431.66` vs `342.85 tok/s`，快 `1.26×`）及长文本冷读预填（`127.5K` `35.00 s` vs `126.61 s`，快 `3.62×`）夺回领先**；而本机 M5 Max `MLX-8bit` 在**位宽翻倍（`8.50 bit` vs `4.50 bit`）**的前提下，**仍在英文单流 `sf/C1`（`131.42` vs `113.82 tok/s`，本机快 `1.15×`）、故事续写 `Story`（decode `125.43` vs `101.54 tok/s`，本机快 `1.24×`）、`C=2 / C=4 / C=8` 并发中位首字延迟（`42.3 / 42.7 / 75.6 ms` vs `73.1 / 71.1 / 79.6 ms`）以及 `29.3K` 同问重放（`2.10` vs `3.10 ms`）保持反超**。

### 1. 三方同题集直接对比表（RTX Spark `NVFP4` vs 本机 M5 Max `MLX-8bit` vs 本机 M5 Max `Full BF16`）

三组均运行完全相同的 [`paired_m5.py`](bench/paired_m5.py) 题集（`portable` 45 请求 + `c16` 32 请求 + `long128` 3 请求，tag `m5-1227-1448`，**`80/80` 输入 token 数与消息哈希完全一致**，均开启 `DFlash2`、关闭思考、贪心流式 HTTP；最后一列按 `superfast-blackwell` 报告口径给出 **Spark 4-bit 相对本机 8-bit 的加速比**，`< 1×` 即本机 M5 8-bit 更快）：

| 测试项 | RTX Spark N1X (`NVFP4` + `INT8` KV) | 本机 M5 Max (`MLX-8bit` + `BF16` KV) | 本机 M5 Max (`Full BF16 LL12` + `BF16` KV) | M5 8-bit vs 本机 BF16 | Spark 4-bit vs 本机 8-bit |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm/C1` 中文 · TTFT, ms | **56.84** | 68.58 | 186.93 | **2.73×** | 1.21× |
| `llm/C1` 中文 · E2E (decode), tok/s | **160.23 (163.69)** | 133.70 (136.50) | 54.00 (55.26) | **2.48×** | 1.20× |
| `sf/C1` 英文 · TTFT, ms | **66.25** | 101.00 | 262.43 | **2.60×** | 1.52× |
| `sf/C1` 英文 · E2E (decode), tok/s | 113.82 (116.91) | **131.42 (138.07)** | 53.72 (56.63) | **2.45×** | **0.87×（本机快 1.15×）** |
| `Story` · 256 · TTFT, ms | **57.62** | 69.85 | 95.63 | **1.37×** | 1.21× |
| `Story` · 256 · decode, tok/s | 101.54 | **125.43** | 48.50 *(MTP 53.39)* | **2.59×** | **0.81×（本机快 1.24×）** |
| `Code Rename` · 597 (EOS) · TTFT, ms | **233.74** | 556.26 | 1,263.46 | **2.27×** | 2.38× |
| `Code Rename` · 597 (EOS) · E2E, tok/s | **669.22** | 281.38 | 181.80 | **1.55×** | 2.38× |
| `Code Rename` · 597 (EOS) · decode, tok/s | **757.08** | 318.54 | 218.44 | **1.46×** | 2.38× |
| `llm/C2` 中文 · E2E, tok/s | **208.70** | 175.35 | 65.16 | **2.69×** | 1.19× |
| `llm/C2` 中文 · 中位 TTFT, ms | 73.08 | **42.26** | 106.21 | **2.51×** | **0.58×（本机快 1.73×）** |
| `llm/C4` 中文 · E2E, tok/s | **292.62** | 220.68 | 86.59 | **2.55×** | 1.33× |
| `llm/C4` 中文 · 中位 TTFT, ms | 71.13 | **42.68** | 110.41 | **2.59×** | **0.60×（本机快 1.67×）** |
| `llm/C8` 中文 · E2E, tok/s | **287.93** | 260.67 | 107.42 | **2.43×** | 1.10× |
| `llm/C8` 中文 · 中位 TTFT, ms | 79.55 | **75.62** | 126.29 | **1.67×** | **0.95×（本机快 1.05×）** |
| `llm/C16` 中文 · E2E (中位 TTFT) | **431.66 tok/s (315.88 ms)** | 342.85 tok/s (568.83 ms) | 130.38 tok/s (758.82 ms) | **2.63×** | 1.26× (TTFT 1.80×) |
| `sf/C8` 中英混合 · E2E, tok/s | **287.87** | 233.05 | 102.12 | **2.28×** | 1.24× |
| `sf/C16` 中英混合 · E2E, tok/s | **394.39** | 303.04 | 115.77 | **2.62×** | 1.30× |
| `7.5K` 冷读 · TTFT, ms (Prefill tok/s) | **1,880.1 (4,029)** | 5,412.5 (1,400) | 7,984.2 (949) | **1.48×** | 2.88× |
| `29.3K` 冷读 · TTFT, ms (Prefill tok/s) | **7,188.7 (4,086)** | 20,980.2 (1,400) | 32,190.4 (912) | **1.53×** | 2.92× |
| `29.3K` 同问重放 · TTFT, ms | 3.10 | **2.10** | 4.31 | **2.06×** | **0.68×（本机快 1.48×）** |
| `29.3K` 同文档换问 · TTFT, ms | **48.47** | 164.14 | 325.58 | **1.98×** | 3.39× |
| `127.5K` 冷读 · TTFT, ms (Prefill tok/s) | **35,002.4 (3,643)** | 126,614.5 (1,007) | 159,703.6 (798) | **1.26×** | 3.62× |
| `127.5K` 同问重放 · TTFT, ms | **1.56** | 2.87 | 3.67 | **1.28×** | 1.84× |
| `127.5K` 同文档换问 · TTFT, ms | **56.75** | 202.00 | 325.30 | **1.61×** | 3.56× |
| 启动至 `/health` 200（首组 / `c16` / `128k`）, s | **1.63** / 1.63 / **1.59** | 1.65 / **1.61** / 1.73 | 4.45 / 4.40 / 3.16 | **2.71×** | ~1.00×（同级秒开） |
| 峰值 RSS（三套依次）, GiB | 57.04 / 56.93 / 56.96 | 59.71 / 60.24 / 59.65 | 65.83 / 57.37 / 66.34 | — | — |
| GPU 峰值 / Metal 显式分配, GiB | 56.42 / 56.42 / 56.42 *(GPU)* | 72.77 / 73.39 / 72.77 *(Metal)* | 77.35 / 77.97 / 77.35 *(Metal)* | 省 4.58 GiB | — |

### 2. 为什么 RTX Spark 新一轮优化后再次反超？（以及为什么英文单流与 `Story` 仍是本机 8-bit 更快）

拆解 [`superfast-blackwell@8d73939`](https://github.com/doge-rgb/superfast-blackwell/commit/8d73939) 的底层改动与两台机器的芯片微架构，胜负分野背后的物理原因非常清晰：

1. **中文单流从 `80.64 -> 160.23 tok/s` 翻倍的直接推手：DFlash2 中文紧凑草稿头扩容 + `10.73 GiB` PLE 全量进 `2-MiB` GPU 大页**：
   - 上一版 Spark 的 DFlash2 紧凑草稿头仅截取前 `98,304` 行（覆盖英文 ASCII 与代码），遇到 Qwen4 分布在 `[98304..163840)` 区间的多字节中文词元时会回退到 `248,320` 全词表慢路径，且 `10.73 GiB` PLE 表留在主机零拷贝页上；新版将紧凑草稿头扩至 `163,840` 行（`1-term NVFP4` 初筛 + `Q8_0` 精排完整覆盖中文高频词），并把整包 `33.12 GiB`（含 PLE）全部晋升进 `2-MiB` GPU 大页显存（GPU 峰值从 `45.7 GiB` 升至 `56.4 GiB`），彻底消除了中文草稿回退与跨页延迟。
   - **反向印证——为什么英文 `sf/C1`（`131.42` vs `113.82`）和 `Story`（`125.43` vs `101.54`）依然是本机 M5 Max 8-bit 胜出**：在原本就命中紧凑词表、草稿接受率回归常规的英文与文学创作场景下，瓶颈回到纯粹的**单步内存有效带宽**。M5 Max 约 **`546–600 GB/s`** 的统一内存带宽接近 RTX Spark N1X（128-bit LPDDR5x `~273 GB/s`）的 **2 倍以上**，恰好抵消了本机 `8.50 bit` 对 Spark `4.50 bit` 的权重体积比，使本机用 **8-bit 准无损精度**依然跑赢了 **4-bit 有损精度**。
2. **`C=16` 多并发（`431.66` vs `342.85 tok/s`）与 `Code Rename`（`757.08` vs `318.54 tok/s`）的差距根源：Blackwell 原生硬件 4-bit Tensor Core vs Apple GPU 寄存器反量化**：
   - 当单步验证行数上升到 `M >= 12`（如 `C=16` 多流并批，或高接受率代码改写一次验证大树 / 31-token Copy/SAM 长草稿链）时，推理从带宽受限转为**矩阵算力受限**。Blackwell `sm_121a` 直接调用硬件级 **`mxf4nvf4.block_scale.m16n8k64` 4-bit 块缩放 Tensor Core 指令** 与 `cp.async.bulk` 异步搬运（在 `M <= 8` 共享单个 `m16n8` tile 时每多验一行边际成本仅 `~1.8%`），外加 `INT8` KV 池减半了多槽注意力读写；
   - 而 Apple M5 Max（`MTLGPUFamilyApple10`）的 `simdgroup_matrix` 硬件矩阵单元仅原生支持 `BF16 / FP16`，`Q8_G64` 必须在寄存器内软件反量化回 16-bit 浮点再做 MMA，且使用满精度 `BF16` KV 池并在 `C=16` 关闭了多槽神经草稿树，因此在大批算力段落后约 `20%–23%`（但在 `C=2 / C=4 / C=8` 轻中度并发下，本机 M5 8-bit 的中位首字延迟 `42–76 ms` 反而比 Spark 更低）。
3. **长文本冷读 Prefill（`3,643–4,086` vs `1,007–1,400 tok/s`）与换问延迟（`56.8` vs `202.0 ms`）的硬件算力墙与快照粒度**：
   - 大块冷读 Prefill 是纯矩阵算力比拼：Spark 在 `M > 256` 启用缓存 `INT8` 注意力投影 + `FP16` HC8 + `NVFP4` 专家硬件 Tensor Core（`M >= 512` 残差/专家中间态压至 `BF16`），等效低比特算力约为 M5 Max 40 核 16-bit 矩阵单元的 **`2.9×–3.6×`**。
   - 同文档换问时，Spark 在**文档末尾与问题交界处**精确保存 GDN 循环态与 CoW 分页快照（`127.5K` 换问仅重算末尾 `26` 个词元，`56.75 ms`），而本机按 `64-token` 整页边界恢复、重算了 `90` 个词元（`202.00 ms`）。

### 3. 三种精度档位（`Full BF16 LL12` vs `MLX-8bit` / `FP8` vs `NVFP4`）的损失与速度定位

| 维度 | 本机满血 `Full BF16 LL12` | 本机 `MLX-8bit`（`Q8_G64` Affine） | RTX Spark `NVFP4`（`E2M1` + `INT8` KV） | 说明 |
| --- | --- | --- | --- | --- |
| **实际位宽与离散刻度** | `16-bit` 满血（无损压至 `12.13 bit`），**65,280** 个浮点值 | `8-bit` 均匀仿射 + 64 元素 `scale/bias`（`8.50 bit`），**256** 个刻度 | `4-bit` 浮点 + 16 元素缩放（`4.50 bit`），**仅 16 个刻度** | **8-bit 与 4-bit 损失不在一个量级**：4-bit 正半轴仅 8 个刻度，量化均方误差（MSE）比 8-bit 大 **`~16×` 以上** |
| **精度损失定位** | **0 损失基准**（322 亿参数 `0 bit` 误差） | **微损 / 准无损档**（与 BF16 母本 top-1 一致率 `93.98%`，评测掉点 `~0.1%`） | **明显有损档**（对 256 选 8 稀疏 MoE 与方向消融破限编辑影响更大） | 8-bit 兼顾近 BF16 质量与高吞吐；4-bit 靠低比特硬件 Tensor Core 换极限并发与预填速度 |
| **显存驻留与单包布局** | `52.35 GiB` 主包 + 外部 `mmap` `38.15 GiB` BF16 PLE | **`57.09 GiB` 全自包含单包**（含 `20.27 GiB` GPU 常驻 Q8 PLE） | `33.12 GiB` `2-MiB` GPU 大页整包（含 `10.73 GiB` PLE，GPU 峰值 `56.42 GiB`） | 两端现均已把完整权重 + PLE 常驻 GPU 并实现 `~1.6 s` 级秒开 |
| **单流 / 多流表现** | 中文 `C=1` `54.00`、英文 `53.72`、`C=16` `130.38 tok/s` | 中文 `C=1` `133.70`、**英文 `131.42`、`Story` `125.43`**、`C=16` `342.85 tok/s` | **中文 `C=1` `160.23`**、英文 `113.82`、`Story` `101.54`、**`C=16` `431.66 tok/s`** | 本机 8-bit 以翻倍精度在英文/故事单流反超 4-bit，在中文单流与 16 并发亦达 Spark 极限速度的 `79%–91%` |

### 4. 为什么在 Mac 上用 `MLX-8bit` 而不是 `FP8` / `MXFP8`？（以及为什么只有 `BF16 + LL12` 才是真零损）

1. **模型母本是原生 `BF16`，官方 `FP8` 也是训练后有损量化（PTQ），且属于 CUDA/vLLM 格式**：
   - `Qwen/Qwen4-35B-A3B` 与 `OpenUncensored/Qwen4-35B-A3B-Uncensored` 的原生发布精度均为 `"dtype": "bfloat16"`，无原生无损 FP8 母本；官方 `Qwen/Qwen4-35B-A3B-FP8` 是面向 NVIDIA vLLM 的训练后有损 `float8_e4m3fn` PTQ。
   - 在 Apple Silicon 上，**`MLX-8bit`（`Q8_G64` 8-bit 仿射量化）** 才是原生 8-bit 标准格式：拥有完整的 **256 个均匀刻度 + 组内 `scale` 与 `bias`**（比只有 3 位尾数、240 个非均匀值的 `FP8 E4M3` 量化误差更小），且 `superfast` 在同一套引擎内同时原生支持 **满血 `BF16 + LL12`** 与 **`MLX-8bit`**。
2. **数学上任何 8-bit（`FP8` / `MXFP8` / `MLX-8bit`）都有舍入损失，而 `LL12` 已是满血 `BF16` 零损失压缩的物理极限**：
   - `BF16` 含 `1` 符号位 + `8` 指数位 + **`7` 尾数位**；`FP8 E4M3` / MLX `mxfp8` 只有 **`3` 尾数位**，必然截断丢弃 **7 位尾数中的 4 位**。
   - 本分支的 **[`LL12` 编码器](pack/sf_ll12_codec.hpp)** 完整保留符号位与 **`7` 位全部尾数**，只把 `99.976%` 落在 `[110..124]` 区间的指数无损压成 `4 bit`（其余 `0.024%` 由旁表逐位精确还原，实测 `32,212,254,720` 个 BF16 参数 **`0 bit mismatch`**），平均 **`12.13 bit/权重`** 已达满血 BF16 的无损物理下界。
3. **M5 Max（`MTLGPUFamilyApple10`）无原生硬件 `FP8 × FP8` 矩阵乘，MLX `mxfp8` 只是软件反量化**：
   - 实测本机 Metal 4.1 `simdgroup_matrix` 与 `MLX 0.32.5`：Apple GPU 硬件矩阵单元原生支持 `bfloat16` 与 `float16`（FP32 累加），**没有**类似 Hopper / Blackwell 的原生 `FP8 × FP8` 硬件 MMA 指令；`MLX 0.32.5` 的 `mxfp8` 仍需在寄存器内反量化回 16-bit 浮点计算，拿不到硬件 FP8 Tensor Core 算力翻倍。

### 5. 在本机打包与启动 `AtomicChat MLX-8bit`（与满血 `BF16` 双精度无缝共存）

`superfast` 现已在同一套二进制与启动脚本中完整兼容 **满血 `BF16 + LL12`** 与 **`MLX-8bit`（`Q8_G64`）**（打包默认保留 `2.15 GiB` 2D 稠密投影寄存器直通 Swizzle、省略 `30 GiB` 3D MoE 重复副本，配合 `M=1..12` `parallel9`、**`M=13..32` 活跃专家分组 `Q8` 核函数** 与 `M>32` 行主序分块 `simdgroup_matrix` MMA）：

```sh
# 1. 下载并一键打包 AtomicChat MLX-8bit（约 29.6s 生成 57.09 GiB 全自包含单包，峰值内存仅 149 MiB）
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit \
    --local-dir "$HOME/llm/models/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit"
python3 pack/sf_pack_qwen4.py \
    --model "$HOME/llm/models/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit" \
    --threads 12 --output models/qwen4-atomicchat-8bit.sfpack

# 2. 挂载 BF16 DFlash2 草稿包启动服务（自动识别 10 层无 MTP KV 池与 tokenizer.json）
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack --max-slots 16
```
