# superfast

[English](README.md) | **简体中文**

面向 Apple Silicon 的原生 **Qwen4-35B-A3B** GPU 推理引擎——直接基于 **Metal 4.1**、C++20/ObjC++ 与零第三方依赖（仅 `std`）的 Rust HTTP/SSE 服务端编写，不依赖 MLX、oMLX、MPSGraph、PyTorch 或 llama.cpp。默认在原生 **1M（`1,048,576` tokens）** 上下文下运行 **满血 BF16**（`105.5 GiB`，GPU 启动时逐比特无损 12-bit 指数位压缩 `LL12`），集成 **MTP + 5 层 DFlash2 + Copy/SAM** 概率树投机解码、**64-token CoW Radix GDN+QSA** 前缀缓存与 **64 并发槽位**。

## 满血 BF16 · 1M 上下文实测对比 oMLX 0.8.9（M3 Ultra · 80 核 GPU · 512 GiB）

在统一 **1M（`1,048,576`）** 上下文窗口下，采用完全相同的 `Qwen4-35B-A3B-Uncensored` 满血 BF16 主权重与 `DFlash2` 草稿权重，按 29 组 SHA-256 哈希一致的流式 HTTP 请求与 `146.6k` 超长上下文配对实测（[详细报告](bench/BENCHMARK_BF16_VS_OMLX.md) · [原始 JSON](bench/results/bf16_vs_omlx.json)）。

| 测试场景 | superfast (1M) | oMLX 0.8.9 (1M) | 加速倍数 |
| --- | ---: | ---: | ---: |
| 冷启动就绪耗时, s | **10.0** | 41.0 | **4.10×** |
| Story 单流 (`C=1`) 端到端 / 解码, tok/s | **114.59 / 116.36** | 72.77 / 74.09 | **1.57× / 1.57×** |
| Story 同前缀重问首字 TTFT, ms | **1.99** | 77.22 | **38.8×** |
| Code rename (`C=1`) 冷启动 / 热缓存端到端, tok/s | **684.09 / 951.52** | 222.09 / 223.04 | **3.08× / 4.27×** |
| Code rename (`C=1`) 纯解码, tok/s | **954.54** | 229.61 | **4.16×** |
| C++20 重构 (`C=1` 冷启动) 端到端 / 解码, tok/s | **664.20 / 968.98** | — | — |
| 新写 Python (`C=1` 冷启动) 端到端 / 解码, tok/s | **187.16 / 196.93** | — | — |
| `C=1` 并发 wall / sum, tok/s | **135.86 / 140.84** | 86.45 / 88.79 | **1.57× / 1.59×** |
| `C=2` 并发 wall / sum, tok/s | **147.43 / 168.43** | 99.18 / 110.31 | **1.49× / 1.53×** |
| `C=4` 并发 wall / sum, tok/s | **200.97 / 204.38** | 130.70 / 150.49 | **1.54× / 1.36×** |
| `C=8` 并发 wall / sum, tok/s | **279.11 / 282.11** | 175.47 / 226.90 | **1.59× / 1.24×** |
| `C=16` 并发 wall / sum, tok/s | **507.22 / 509.04** | — | **2.89×** 对比 oMLX `C=8` 上限 |
| `C=32` 并发 wall / sum, tok/s | **809.81 / 811.19** | — | **4.62×** 对比 oMLX `C=8` 上限 |
| `C=64` 并发 wall / sum, tok/s | **907.71 / 907.82** | — | **5.17×** 对比 oMLX `C=8` 上限 |
| 冷 Prefill `7.5k` / `29.3k`, tok/s | **3,103.62 / 3,030.41** | 2,804.79 / 2,788.73 | **1.11× / 1.09×** |
| `7.5k` 换问题 TTFT, ms / 端到端, tok/s | **111.01 / 88.89** | 1,504.37 / 16.18 | **13.6× / 5.49×** |
| `29.3k` 首次冷首字 TTFT, ms | **9,680.90** | 10,629.86 | **1.10×** |
| `29.3k` 同问重放 TTFT, ms / 端到端, tok/s | **2.30 / 115.51** | 456.97 / 39.14 | **198.7× / 2.95×** |
| `29.3k` 换问题 TTFT, ms / 端到端, tok/s | **115.55 / 77.32** | 927.32 / 22.77 | **8.03× / 3.40×** |
| `29.3k` 多轮追问 TTFT, ms / 端到端, tok/s | **75.94 / 88.79** | 445.67 / 37.23 | **5.87× / 2.38×** |
| `146.6k` 超长冷 Prefill, tok/s | 2,476.11 | **2,615.47** | 0.95× |
| `146.6k` 换问题 TTFT, ms / 端到端, tok/s | **139.98 / 59.15** | 3,338.57 / 15.17 | **23.9× / 3.90×** |
| `146.6k` 同问重放 TTFT, ms / 端到端, tok/s | **15.31 / 44.97** | 1,218.05 / 28.15 | **79.6× / 1.60×** |

## 相对 oMLX 的核心优化点

1. **零框架 Metal 4.1 + 逐比特无损 `LL12` BF16（单流散文/问答端到端快 `1.57×–1.59×`，冷 Prefill 快 `1.11×`）**
   省去 Python/MLX 动态构图与逐算子调度开销；将主模型、MTP 与路由/共享专家 BF16 权重在 GPU 内无损编码为 **12-bit 指数位平面（`LL12`，0 ULP 误差，访存降 `25%`）**，结合 80 子层超连接融合（`HC` 注入 + 降维 + SiLU + 多流混合）、`< 4096` 单次直通打包 `32×64` BF16 预填充、8 行 `simdgroup_matrix` 共享+路由专家单次间接分发，以及零落盘 LM Head。
2. **`MTP + DFlash2 + Copy/SAM` 混合树投机与异步流水线（代码改写端到端快 `4.27×` 达 `951.52 tok/s`，C++20 重构端到端 `664.20 tok/s`）**
   在置信度门控 `E[tok]/ms` 规划器下协同验证 Qwen4 原生 1 层 BF16 **MTP** 头、5 层 **DFlash2** top-32 耦合 Gumbel 树与 100% 目标验证的标识符替换 **Copy/SAM** 草稿（散文 **2.05 tok/步**，代码编辑 **39.2–42.6 tok/步**）；支持直达 **1M** 的稀疏 QSA + GDN 多分支精确重放，并将 `C=1` 已验证 token SSE 推送与下一轮草稿 GPU 执行异步重叠。
3. **64-Token CoW Radix GDN+QSA 前缀缓存（长文换问首字快 `8.0×–23.9×`、端到端快 `3.4×–5.5×`，同问重放快 `198.7×`）**
   按 64-token 细粒度快照写时复制 QSA + MTP KV 分页、循环 GatedDeltaNet 状态、卷积环与 4 KiB 末层混合向量，`146.6k` 长文换问题首字从 **3,338.57 ms** 压至 **139.98 ms**。
4. **单 `MTLBuffer` 零拷贝 `.sfpack` + 64 并发 1M 连续批处理（峰值吞吐 `907.71 tok/s` 达 oMLX 上限 `5.17×`，冷启动快 `4.10×`）**
   主权重、MTP、DFlash2 与 BPE 词表单文件 `mmap` 直通 GPU（**10 s** 就绪对比 **41 s**）；依托 Qwen4 仅 10+1 层稀疏索引全注意力结构，以 ~25.4 GiB 承载原生 **1M（`1,048,576`）** 物理分页 KV 池与 **64 槽位**连续批处理，并同时支持 4-bit `.sfpack` 权重包。

## 快速开始

环境要求：支持 Metal 4.1 的 macOS、Apple Clang（C++20）、Cargo、Python 3.10+。

```sh
# 1. 将满血 BF16 主模型与 DFlash2 草稿打包为单文件零拷贝 .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent \
    --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. 编译并执行算子、投机验证、LL12 无损等价与服务自检
make -j8 all cli && make test test-kernels test-verify test-ll12 && ./bin/superfast-serve --mock-test

# 3. 以原生 1M 上下文启动服务（兼容 OpenAI Chat/Responses 与 Anthropic Messages）
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --max-model-len 1048576 \
    --kv-pool-tokens 1048576 --spec-mode dflash2-tree --max-verify-rows 48
```

- **接口协议**：`/v1/chat/completions`、`/v1/responses`、`/v1/messages`（含 `/count_tokens`、5 档 `output_config.effort` 与 `adaptive` 思考）、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics`、`/health`、`/cache/reset`。
- **工具与联网搜索**：OpenAI / Anthropic 双向转换 Qwen4 `<tool_call>`；内置 `web_search_20250305`（通过 `SF_WEBSEARCH_PYTHON` 调用 `ddgs`，`OFFLINE=1` 可关闭）。

## 复现基准测试

```sh
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:8004 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m-20261227 --extended --metrics --extra-code \
    --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --full-context --output bench/results/paired_c12.json
```
