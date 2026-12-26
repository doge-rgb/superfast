# superfast

[English](README.md) | **简体中文**

面向 Apple Silicon 的零框架 **Qwen4-35B-A3B** 原生 GPU 推理引擎——直接基于 **Metal 4.1**、C++20/ObjC++ 与零第三方依赖（仅 `std`）的 Rust HTTP/SSE 服务端编写，不依赖 MLX、oMLX、MPSGraph、PyTorch 或 llama.cpp。支持 **满血 BF16**（105.5 GiB）与 **4-bit**（46.6 GiB）`.sfpack` 零拷贝权重、5 层 **DFlash2** + **Copy/SAM** 投机解码、**Radix GDN+QSA** 前缀缓存，以及 **128K** 上下文下的 **64 并发槽位**。

## 实测对比 oMLX 0.8.9（M3 Ultra · 80 核 GPU · 512 GiB）

### 1. 满血 BF16（`Qwen4-35B-A3B-Uncensored` + DFlash2）

使用完全相同的 BF16 主权重与 DFlash2 草稿权重，按 29 组哈希一致的流式 HTTP 请求配对实测（[详细报告](bench/BENCHMARK_BF16_VS_OMLX.md) · [原始 JSON](bench/results/bf16_vs_omlx.json)）。

| 测试项 | superfast | oMLX 0.8.9 | 加速倍数 |
| --- | ---: | ---: | ---: |
| Story 自然语言单路, tok/s | **76.27** | 73.33 | **1.04×** |
| Code rename 代码改写, tok/s | **321.69** | 216.35 | **1.49×** |
| `C=1` 并发 sum / wall, tok/s | **100.18 / 96.85** | 86.76 / 83.09 | **1.15× / 1.17×** |
| `C=2` 并发 sum / wall, tok/s | **128.83 / 123.59** | 100.04 / 92.33 | **1.29× / 1.34×** |
| `C=4` 并发 sum / wall, tok/s | **168.23 / 166.11** | 149.24 / 130.41 | **1.13× / 1.27×** |
| `C=8` 并发 sum / wall, tok/s | **225.17 / 221.51** | 220.41 / 166.12 | **1.02× / 1.33×** |
| `C=16` 并发 sum / wall, tok/s | **401.50 / 397.34** | — *(上限 C=8)* | **2.39×** vs C=8 wall |
| `C=32` 并发 sum / wall, tok/s | **443.43 / 442.54** | — *(上限 C=8)* | **2.66×** vs C=8 wall |
| `C=64` 并发 sum / wall, tok/s | **677.55 / 674.79** | — *(上限 C=8)* | **4.06×** vs C=8 wall |
| 冷 Prefill `7.5k`, tok/s | **2,942.71** | 2,823.31 | **1.04×** |
| 冷 Prefill `29.3k`, tok/s | **2,949.01** | 2,765.18 | **1.07×** |
| `29.3k` 首次冷首字 TTFT, ms | **9,926.88** | 10,601.34 | **1.07×** |
| `29.3k` 同问题缓存重问 TTFT, ms | **2.61** | 516.72 | **198.0×** |
| `29.3k` 换问题缓存命中 TTFT, ms | **151.12** | 682.14 | **4.51×** |
| `29.3k` 多轮追问 TTFT, ms | **89.70** | 447.58 | **4.99×** |

### 2. 4-bit（`Qwen4-35B-A3B-Unbound` + DFlash2）

流式 HTTP 对比 `oMLX 0.8.9` 归档基线（[详细报告](bench/BENCHMARK_REPORT.md) · [64-Agent 压测](bench/BENCHMARK_100X_REPORT.md) · [原始 JSON](bench/results/vs_omlx_superfast-4bit-dflash2-tree.json)）。

| 测试项 | superfast | oMLX (`dflash2`) | oMLX (`none`) | 相对 `dflash2` 倍数 |
| --- | ---: | ---: | ---: | ---: |
| Story 自然语言单路, tok/s | 127.30 | 143.50 | **153.00** | 0.89× |
| Code rename 代码改写, tok/s | **580.40** | 394.00 | 150.60 | **1.47×** *(**3.85×** vs none)* |
| C++20 代码重构, tok/s | **460.15** | — | — | — |
| `C=1` 并发 sum / wall, tok/s | 135.63 / 133.60 | **171.39 / 163.64** | 152.97 / 146.61 | 0.79× / 0.82× |
| `C=2` 并发 sum / wall, tok/s | **198.57 / 195.82** | 180.66 / 167.29 | **222.12 / 196.60** | **1.10× / 1.17×** |
| `C=4` 并发 sum / wall, tok/s | **322.38 / 319.19** | 303.64 / 275.27 | **323.44** / 295.04 | **1.06× / 1.16×** |
| `C=8` 并发 sum / wall, tok/s | **460.03 / 442.44** | 412.28 / 382.41 | 391.32 / 348.48 | **1.12× / 1.16×** |
| `C=16` 并发 sum / wall, tok/s | **557.41 / 552.51** | — *(上限 C=8)* | — | **1.44×** vs C=8 wall |
| `C=32` 并发 sum / wall, tok/s | **632.37 / 621.88** | — *(上限 C=8)* | — | **1.63×** vs C=8 wall |
| `C=64` 并发 sum / wall, tok/s | **876.75 / 868.77** | — *(上限 C=8)* | — | **2.27×** vs C=8 wall |
| 冷 Prefill `7.5k`, tok/s | **3,004.12** | 2,869.00 | — | **1.05×** |
| 冷 Prefill `29.3k`, tok/s | **2,925.97** | 2,834.10 | — | **1.03×** |
| `7.5k` 换问题缓存命中 TTFT, ms | **89.74** | 1,463.00 | — | **16.3×** |
| `29.3k` 同问题缓存重问 TTFT, ms | **2.06** | 515.00 | — | **250.0×** |
| `29.3k` 换问题缓存命中 TTFT, ms | **85.53** | 820.00 | — | **9.59×** |
| `29.3k` 多轮追问 TTFT, ms | **86.59** | 405.00 | — | **4.68×** |
| `61.3k` 同问题缓存重问 TTFT (`T=1`), ms | **2.00** | — | — | 较冷读快 **11,100×** |
| **64 并行编程 Agent**（共享 `29.3k` 前缀） | **961.99 生成 tok/s** *(等效 90,556 tok/s, 21.29 s)* | — | — | — |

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
    --host 127.0.0.1 --port 18080 --max-slots 64 --spec-mode dflash2-tree --max-verify-rows 32
```

- **接口支持**：`/v1/chat/completions`、`/v1/responses`、`/v1/messages`（含 `/count_tokens`）、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics`、`/health`、`/cache/reset`。
- **Agent 与工具调用**：三套协议双向转换 Qwen4 `<tool_call>`；支持 Claude Code 嵌套 `WebSearch`（`web_search_20250305`，通过 `SF_WEBSEARCH_PYTHON` 调用 `ddgs`，`OFFLINE=1` 可关闭）。

## 核心架构

- **单 `MTLBuffer` 零拷贝加载**：`.sfpack` 将主模型、5 层 DFlash2 草稿头与 BPE 分词器统一 `mmap` 直通 GPU；MSL 4.1 着色器首次编译后持久化至 `MTLBinaryArchive`。
- **Metal 4.1 算子（[kernels/](kernels/)）**：向量化 GEMV（`M=1`）、Split-K SIMD 矩阵分块（投机验证/小批量）、64×64 Prefill 分块、GPU 压缩活跃专家分块与共享专家并行重叠，以及分块并行 GatedDeltaNet + QSA FlashAttention。
- **混合投机解码（[src/sf_engine.mm](src/sf_engine.mm)）**：采集第 `{20, 24, 28, 32, 36}` 层学习后注意力输入的 5 层 8-token DFlash2 块草稿头，结合零开销 Copy 与 Skeleton-SAM 草稿器、置信度自适应验证深度、耦合 Philox Gumbel 无损随机采样与单次 30 层 GDN Commit 派发。
- **Radix 前缀缓存（[include/sf_state.hpp](include/sf_state.hpp)）**：64-token QSA 分页 + GDN/卷积状态快照 + 尾部前序检查点 + 4 KiB 末层混合向量（同前缀重放首字 ~2 ms）。

## 复现基准测试

```sh
# 满血 BF16 同权重配对 HTTP 测试（分别启动 oMLX 与 superfast，使用相同 --tag）
tag="bf16-$(date +%s)"
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-uncensored-bf16 --out bench/results_raw/omlx.json
python3 -B bench/paired_bf16.py --tag "$tag" --model qwen4-35b-a3b-superfast-bf16 --extended --metrics --out bench/results_raw/superfast.json

# 4-bit C ABI 直测 + 64-Agent 并发压测
bin/sf-bench --model models/qwen4-unbound-4bit-dflash2.sfpack --spec-mode dflash2-tree --decode-tokens 128
python3 -B bench/bench_100x_suite.py --launch
```
