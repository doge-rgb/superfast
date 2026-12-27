# superfast

[English](README.md) | **简体中文**

面向 Apple Silicon 的零框架 **Qwen4-35B-A3B** 原生 GPU 推理引擎——直接基于 **Metal 4.1**、C++20/ObjC++ 与零第三方依赖（仅 `std`）的 Rust HTTP/SSE 服务端编写，不依赖 MLX、oMLX、MPSGraph、PyTorch 或 llama.cpp。默认以模型原生 **1M（`1,048,576` tokens）** 上下文运行 **满血 BF16**（`105.5 GiB`，GPU 启动时逐比特无损 12-bit 指数压缩 `LL12`），内置 **MTP + 5 层 DFlash2**（`L=8/16`、top-32 概率树）+ **Copy/SAM** 混合投机解码、**64-token CoW Radix GDN+QSA** 前缀缓存与 **64 并发槽位** *(同时兼容 4-bit `.sfpack` 权重)*。

## M5 Max · 40 核 GPU · 128 GiB

紧凑 BF16 主包为 52.35 GiB，routed 专家使用无损 LL12，PLE 从原始分片按需读取。使用原生 MTP 和 524,288 个物理 KV token 时，superfast 在中文 C8 题集上的整批吞吐为 **106.28 tok/s**，oMLX 0.8.5 开启 MTP 时为 **60.40 tok/s**。两端关闭投机后，同题集由 oMLX 领先，分别为 **141.29 和 113.89 tok/s**。冷读与前缀命中的延迟差异明显，跨模式贪心输出也存在分叉。

[构建、打包与验证](docs/m5-max-128g.md) · [M5 Max 实测报告、原始数据与限制](bench/BENCHMARK_M5_MAX_128G.md)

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

## 相对 oMLX 的核心优化点

1. **零框架原生 Metal 4.1 + 逐比特无损 `LL12` BF16 压缩（单流自然语言/综合提速 `1.53×–1.59×`）**
   彻底去除 Python/MLX 动态构图与逐算子调度开销；在 512 GiB 统一内存机器启动时，将带宽受限的 BF16 权重直接在 GPU 内无损编码为 **12-bit 指数位平面（`LL12`，0 ULP 误差）**，访存带宽直接降低 **25%**，并配合多行融合超连接（`HC`）、4 路 Split-K 投影（`M ≤ 48`）、融合 BF16 路由与间接/分块 `LL12` MoE，以及 3,880 线程组零落盘 LM Head。
2. **原生 `MTP + DFlash2` 概率树 + 在线替换 Copy/SAM 混合投机（代码改写提速 `3.68×`，达 `845.26 tok/s`）**
   通过成本校准 `E[tok]/ms` 规划器，将 Qwen4 原生 1 层 BF16 **MTP** 头（`H_39` + anchor）与 5 层 **DFlash2** 块扩散草稿（`L=8/16`，采集第 `{20, 24, 28, 32, 36}` 层特征 + 分层 top-32 耦合 Gumbel 树）及 O(1) 学习型标识符替换 **Copy / Skeleton SAM** 草稿协同验证（自然语言平均 **2.05 tok/步**，代码改写达 **34.11 tok/步**）。
3. **64-Token 细粒度 CoW Radix GDN+QSA 前缀缓存（长文换问首字提速 `6.4×–18.1×`，同问重放提速 `81×–163×`）**
   按 64-token 细粒度保存写时复制 QSA + MTP KV 分页、循环 GatedDeltaNet 状态与卷积环快照及 4 KiB 末层混合向量，避免 oMLX 因粗粒度分块重算上千尾部 token（`146.6k` 长文换问首字从 **3,338.57 ms** 降至 **184.10 ms**）。
4. **单 `MTLBuffer` 零拷贝 `.sfpack` + 64 并发 1M 连续批处理（峰值吞吐达 oMLX 上限 `4.04×`，冷启动快 `4.1×`）**
   主模型、MTP、DFlash2 与分词器单文件 `mmap` 直通 GPU（冷启动仅 **~10 s**，oMLX 需 **41 s**）；依托 Qwen4 仅 10+1 层稀疏索引全注意力的紧凑结构，仅用 ~25.4 GiB 即提供原生 **1M（`1,048,576`）** 物理分页 KV 池，支持 **64 路连续批处理** 扩展至 **711.35 tok/s**（oMLX `C=8` 墙钟上限的 **4.04×**）。

## 快速开始

环境要求：支持 Metal 4.1 的 macOS、Apple Clang（C++20）、Cargo、Python 3.10+。

```sh
# 1. 将满血 BF16 主模型与 DFlash2 草稿打包为单文件零拷贝 .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent \
    --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. 编译与自检（仅链接 macOS 系统原生框架）
make all cli && bin/superfast-serve --mock-test && make test

# 3. 以原生 1M 上下文启动服务（同时兼容 OpenAI 与 Anthropic 协议）
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --max-model-len 1048576 \
    --spec-mode dflash2-tree --max-verify-rows 48
```

- **接口支持**：`/v1/chat/completions`、`/v1/responses`、`/v1/messages`（含 `/count_tokens`，完整支持 Claude 5 档 `output_config.effort` 与 `adaptive` 思考）、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics`、`/health`、`/cache/reset`。
- **Agent 与工具调用**：三套协议双向转换 Qwen4 `<tool_call>`；支持 Claude Code 嵌套 `WebSearch`（`web_search_20250305`，通过 `SF_WEBSEARCH_PYTHON` 调用 `ddgs`，`OFFLINE=1` 可关闭）。

## 复现基准测试

```sh
make test-kernels && make test-verify
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:8004 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m --extended --metrics --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
```
