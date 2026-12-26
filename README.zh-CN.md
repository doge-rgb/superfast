# superfast

[English](README.md) | **简体中文**

面向 Apple Silicon 的零框架 **Qwen4-35B-A3B** 原生 GPU 推理引擎——直接基于 **Metal 4.1**、C++20/ObjC++ 与零第三方依赖（仅 `std`）的 Rust HTTP/SSE 服务端编写，不依赖 MLX、oMLX、MPSGraph、PyTorch 或 llama.cpp。支持 **满血 BF16**（105.5 GiB，支持 GPU 启动时逐比特无损 12-bit 指数压缩 `LL12`）与 **4-bit**（46.6 GiB）`.sfpack` 零拷贝权重、原生 **MTP + 5 层 DFlash2**（`L=8/16`、top-32 概率树）+ **学习型替换 Copy/SAM** 投机解码、**Radix GDN+QSA** 前缀缓存，以及 **128K** 上下文下的 **64 并发槽位**。

## 实测对比 oMLX 0.8.9（M3 Ultra · 80 核 GPU · 512 GiB）

### 1. 满血 BF16（`Qwen4-35B-A3B-Uncensored` + DFlash2）

使用完全相同的 BF16 主权重与 DFlash2 草稿权重，按 29 组哈希一致的流式 HTTP 请求配对实测（[详细报告](bench/BENCHMARK_BF16_VS_OMLX.md) · [原始 JSON](bench/results/bf16_vs_omlx.json)）。

| 测试项 | superfast | oMLX 0.8.9 | 加速倍数 |
| --- | ---: | ---: | ---: |
| Story 自然语言单路 (`C=1`), tok/s | **112.72** *(直测 **112.4 / 143.5**)* | 73.33 | **1.54×** |
| Code rename 代码改写 (`C=1` / `C=2`), tok/s | **844.01** *(直测 **841.7 / 728.9**)* | 216.35 | **3.90×** |
| C++20 代码重构 (`C=1` / `C=2`), tok/s | **474.64 / 631.13** | — | — |
| 新写 Python 代码 (`C=1` / `C=2`), tok/s | **172.52 / 233.28** | — | — |
| `C=1` 并发 sum / wall, tok/s | **139.74 / 133.28** | 86.76 / 83.09 | **1.61× / 1.60×** |
| `C=2` 并发 sum / wall, tok/s | **155.87 / 144.37** | 100.04 / 92.33 | **1.56× / 1.56×** |
| `C=4` 并发 sum / wall, tok/s | **179.26 / 175.19** | 149.24 / 130.41 | **1.20× / 1.34×** |
| `C=8` 并发 sum / wall, tok/s | **233.60 / 228.48** | 220.41 / 166.12 | **1.06× / 1.38×** |
| `C=16` 并发 sum / wall, tok/s | **416.41 / 415.41** | — *(上限 C=8)* | **2.50×** vs C=8 wall |
| `C=32` 并发 sum / wall, tok/s | **706.65 / 704.87** | — *(上限 C=8)* | **4.24×** vs C=8 wall |
| `C=64` 并发 sum / wall, tok/s | **681.98 / 679.63** | — *(上限 C=8)* | **4.09×** vs C=8 wall |
| 冷 Prefill `7.5k`, tok/s | **2,920.83** | 2,823.31 | **1.03×** |
| 冷 Prefill `29.3k`, tok/s | **2,917.29** | 2,765.18 | **1.06×** |
| `29.3k` 首次冷首字 TTFT, ms | **10,040.23** | 10,601.34 | **1.06×** |
| `29.3k` 同问题缓存重问 TTFT, ms | **2.77** | 516.72 | **186.5×** |
| `29.3k` 换问题缓存命中 TTFT, ms | **145.50** | 876.67 | **6.03×** |
| `29.3k` 多轮追问 TTFT, ms | **91.22** | 447.58 | **4.91×** |

### 2. 4-bit（`Qwen4-35B-A3B-Unbound` + DFlash2）

流式 HTTP 与 C ABI 直测对比 `oMLX 0.8.9`（[详细报告](bench/BENCHMARK_REPORT.md) · [64-Agent 压测](bench/BENCHMARK_100X_REPORT.md) · [原始 JSON](bench/results/vs_omlx_4bit.json)）。

| 测试项 | superfast | oMLX (`dflash2`) | oMLX (`none`) | 相对 `dflash2` 倍数 |
| --- | ---: | ---: | ---: | ---: |
| Story 自然语言单路 (`C=1`), tok/s | 143.34 *(直测 **145.52**)* | 143.50 | **153.00** | 1.00× |
| Code rename 代码改写 (`C=1` / `C=2`), tok/s | **987.79** *(直测 **996.9 / 998.9**)* | 394.00 | 150.60 | **2.51×** *(**6.56×** vs none)* |
| C++20 代码重构 (`C=1` / `C=2`), tok/s | **625.66 / 886.82** | — | — | — |
| 新写 Python 代码 (`C=1` / `C=2`), tok/s | **215.53 / 320.52** | — | — | — |
| `C=1` (`T=1`) 并发 sum / wall, tok/s | **174.08 / 170.55** | 171.39 / 163.64 | 152.97 / 146.61 | **1.02× / 1.04×** |
| `C=2` (`T=1`) 并发 sum / wall, tok/s | **243.22** / 196.05 | 180.66 / 167.29 | 222.12 / **196.60** | **1.35× / 1.17×** |
| `C=4` (`T=1`) 并发 sum / wall, tok/s | **338.06 / 333.73** | 303.64 / 275.27 | 323.44 / 295.04 | **1.11× / 1.21×** |
| `C=8` (`T=1`) 并发 sum / wall, tok/s | **476.78 / 467.69** | 412.28 / 382.41 | 391.32 / 348.48 | **1.16× / 1.22×** |
| `C=16` (`T=1`) 并发 sum / wall, tok/s | **599.26 / 591.44** | — *(上限 C=8)* | — | **1.55×** vs C=8 wall |
| `C=32` (`T=1`) 并发 sum / wall, tok/s | **782.89 / 771.03** | — *(上限 C=8)* | — | **2.02×** vs C=8 wall |
| `C=64` (`T=1`) 并发 sum / wall, tok/s | **847.57 / 839.04** | — *(上限 C=8)* | — | **2.19×** vs C=8 wall |
| 冷 Prefill `7.5k`, tok/s | **3,011.79** | 2,869.00 | — | **1.05×** |
| 冷 Prefill `29.3k`, tok/s | **2,938.34** | 2,834.10 | — | **1.04×** |
| `7.5k` 换问题缓存命中 TTFT, ms | **81.74** | 1,463.00 | — | **17.9×** |
| `29.3k` 同问题缓存重问 TTFT, ms | **2.13** | 515.00 | — | **241.8×** |
| `29.3k` 换问题缓存命中 TTFT, ms | **74.96** | 820.00 | — | **10.9×** |
| `29.3k` 多轮追问 TTFT, ms | **57.01** | 405.00 | — | **7.10×** |
| **64 并行编程 Agent**（共享 `29.3k` 前缀） | **952.61 生成 tok/s** *(21.50 s)* | — | — | — |

## 快速开始

环境要求：支持 Metal 4.1 的 macOS、Apple Clang（C++20）、Cargo、Python 3.10+。

```sh
# 1. 打包权重为单文件零拷贝 .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Unbound-MLX-4bit \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-unbound-4bit-dflash2.sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. 编译与自检（仅链接 macOS 系统原生框架）
make all cli && bin/superfast-serve --mock-test && make test

# 3. 启动服务（同时兼容 OpenAI 与 Anthropic 协议）
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 48
```

- **接口支持**：`/v1/chat/completions`、`/v1/responses`、`/v1/messages`（含 `/count_tokens`）、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics`、`/health`、`/cache/reset`。
- **Agent 与工具调用**：三套协议双向转换 Qwen4 `<tool_call>`；支持 Claude Code 嵌套 `WebSearch`（`web_search_20250305`，通过 `SF_WEBSEARCH_PYTHON` 调用 `ddgs`，`OFFLINE=1` 可关闭）。

## 核心架构

- **单 `MTLBuffer` 零拷贝 + 无损 `LL12` BF16 压缩**：`.sfpack` 将主模型、原生 MTP、5 层 DFlash2 与 BPE 分词器统一 `mmap` 直通 GPU；在 512 GiB 机器上启动时将带宽受限的 BF16 权重在 GPU 内无损编码为 12-bit 指数位平面（`LL12`，逐比特精确还原，0 ULP 误差）。
- **Metal 4.1 算子（[kernels/](kernels/)）**：多行融合 HC（`inject + norm + up/mix`）、最高 `M = 48` 的 4 路 Split-K `LL12`/预打包投影、`M ≤ 12` 融合 BF16 路由选择、`M = 13–15` 间接分组与 `M ≥ 16` 矩阵分块 `LL12` MoE、3,880 线程组零落盘 LM Head，以及双链分块 GDN + QSA FlashAttention。
- **混合投机解码（[src/sf_engine.mm](src/sf_engine.mm)）**：确定性成本校准 `E[tok]/ms` 规划器，将原生 1 层 BF16 **MTP**（`H_39` + anchor）与 5 层 `L=8/16` **DFlash2**（采集第 `{20, 24, 28, 32, 36}` 层特征 + 分层 top-32 选择器 + 耦合 Philox Gumbel 概率树）及在线编辑替换 Copy/SAM 续写（最高 48 行）协同融合。
- **Radix 前缀缓存（[include/sf_state.hpp](include/sf_state.hpp)）**：64-token CoW QSA + MTP KV 分页、GDN/卷积状态快照、尾部前序检查点与 4 KiB 末层混合向量（同前缀重放首字 ~2.7 ms）。

## 复现基准测试

```sh
make test-kernels && make test-verify
python3 -B bench/paired_c12.py --pack 4bit --output bench/results/c12_4bit.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
python3 -B bench/run_vs_omlx.py --launch --local-suite --max-verify-rows 48
python3 -B bench/bench_100x_suite.py --launch --max-verify-rows 48 --concurrency 1,2,4,8,16,32,64
```
