# superfast

[English](README.md) | **简体中文**

面向 Apple Silicon 的原生 **Qwen4-35B-A3B** GPU 推理引擎——直接基于 **Metal 4.1**、C++20/ObjC++ 与零第三方依赖（仅 `std`）的 Rust HTTP/SSE 服务端编写，不依赖 MLX、oMLX、MPSGraph、PyTorch 或 llama.cpp。默认在原生 **1M（`1,048,576` tokens）** 上下文下运行 **满血 BF16**（`105.5 GiB`，GPU 启动时逐比特无损 12-bit 指数位压缩 `LL12`），集成 **MTP + 5 层 DFlash2 + Copy/SAM** 概率树投机解码、**64-token CoW Radix GDN+QSA** 前缀缓存与 **64 并发槽位**。

## 满血 BF16 · 1M 上下文实测对比 oMLX 0.8.9（M3 Ultra · 80 核 GPU · 512 GiB）

在统一 **1M（`1,048,576`）** 上下文窗口下，采用完全相同的 `Qwen4-35B-A3B-Uncensored` 满血 BF16 主权重与 `DFlash2` 草稿权重，覆盖至 `146.6k` 超长上下文与 `C=64` 并发做 SHA-256 请求对齐流式实测（[详细报告](bench/BENCHMARK_BF16_VS_OMLX.md) · [原始 JSON](bench/results/bf16_vs_omlx.json)）。

### 1. 首字延迟 TTFT（ms，越低越快）

| 测试场景 | superfast (1M) | oMLX 0.8.9 (1M) | 加速倍数 |
| --- | ---: | ---: | ---: |
| Story (`C=1`) 冷启动 / 同前缀重问, ms | **62.81 / 1.99** | 78.39 / 77.22 | **1.25× / 38.8×** |
| 新写 Python (`C=1`) / C++20 重构 (`C=1` 冷启动), ms | **72.85 / 186.62** | 80.97 / 303.02 | **1.11× / 1.62×** |
| Code rename (`C=1`) 同前缀重问, ms | **2.00** | 86.88 | **43.4×** |
| `7.5k` 首次冷启动 / 换问题缓存命中, ms | **2,441.67 / 111.01** | 2,701.80 / 1,504.37 | **1.11× / 13.6×** |
| `29.3k` 首次冷启动 / 换问题缓存命中, ms | **9,680.90 / 115.55** | 10,629.86 / 927.32 | **1.10× / 8.03×** |
| `29.3k` 多轮追问 / 同问重放, ms | **75.94 / 2.30** | 445.67 / 456.97 | **5.87× / 198.9×** |
| `146.6k` 换问题缓存命中 / 同问重放, ms | **139.98 / 15.31** | 3,338.57 / 1,218.05 | **23.9× / 79.6×** |
| `C=8` / `C=16` / `C=32` 并发均值首字, ms | **91.02 / 12.62 / 25.27** | 526.20 / 5,639.60 / 16,638.47 | **5.78× / 447× / 658×** |
| `C=64` 并发均值首字, ms | **46.73** | 队列溢出报错 (> 40 拒单) | **64/64 全成功 vs 30 路报错** |

### 2. 单流端到端出字速度 `C=1` E2E（tok/s，越高越快）

| 测试场景 | superfast (1M) | oMLX 0.8.9 (1M) | 加速倍数 |
| --- | ---: | ---: | ---: |
| Code rename (`C=1`) 热缓存端到端 / 解码, tok/s | **951.52 / 953.04** | 223.04 / 230.17 | **4.27× / 4.14×** |
| Code rename (`C=1`) 冷启动端到端 / 解码, tok/s | **684.09 / 956.04** | 222.09 / 229.06 | **3.08× / 4.17×** |
| C++20 重构 (`C=1` 冷启动) 端到端 / 解码, tok/s | **664.20 / 968.98** | 169.22 / 194.23 | **3.93× / 4.99×** |
| 新写 Python (`C=1`) 端到端 / 解码, tok/s | **187.16 / 196.93** | 92.19 / 94.60 | **2.03× / 2.08×** |
| General 通用问答 (`C=1`) 端到端 / 解码, tok/s | **135.86 / 140.84** | 86.45 / 88.79 | **1.57× / 1.59×** |
| Story 自然语言 (`C=1`) 端到端 / 解码, tok/s | **114.59 / 116.36** | 72.77 / 74.09 | **1.57× / 1.57×** |
| `7.5k` / `29.3k` 长文换问题端到端, tok/s | **88.89 / 77.32** | 16.18 / 22.77 | **5.49× / 3.40×** |
| `29.3k` 多轮追问 / 同问重放端到端, tok/s | **88.79 / 115.51** | 37.23 / 39.14 | **2.38× / 2.95×** |
| `146.6k` 超长换问题 / 同问重放端到端, tok/s | **59.15 / 44.97** | 15.17 / 28.15 | **3.90× / 1.60×** |

### 3. 多流并发端到端出字速度 `C=2..64` Wall E2E（tok/s）

| 并发路数 | superfast (1M) 端到端 | oMLX 0.8.9 (1M) 端到端 | 加速倍数 |
| --- | ---: | ---: | ---: |
| `C=2` 并发端到端, tok/s | **147.43** | 99.18 | **1.49×** |
| `C=4` 并发端到端, tok/s | **200.97** | 130.70 | **1.54×** |
| `C=8` 并发端到端, tok/s | **279.11** | 175.47 | **1.59×** |
| `C=16` 并发端到端, tok/s | **507.22** | 182.70 | **2.78×** |
| `C=32` 并发端到端, tok/s | **809.81** | 180.52 | **4.49×** |
| `C=64` 并发端到端, tok/s | **907.71** | 队列溢出报错 (> 40 拒单) | **4.97×** 对比 oMLX `182.70` 峰值 |

### 4. 冷启动与长上下文冷 Prefill 吞吐

| 测试场景 | superfast (1M) | oMLX 0.8.9 (1M) | 加速倍数 |
| --- | ---: | ---: | ---: |
| 冷启动就绪耗时, s | **10.0** | 41.0 | **4.10×** |
| 冷 Prefill `7.5k` / `29.3k` / `146.6k`, tok/s | **3,103.62 / 3,030.41 / 2,476.11** | 2,804.79 / 2,788.73 / 2,615.47 | **1.11× / 1.09× / 0.95×** |

## 相对 oMLX 的核心优化点

1. **零框架 Metal 4.1 + 逐比特无损 `LL12` BF16（单流散文/问答/新代码端到端快 `1.57×–2.03×`，冷 Prefill 快 `1.11×`）**
   省去 Python/MLX 动态构图与逐算子调度开销；将主模型、MTP 与路由/共享专家 BF16 权重在 GPU 内无损编码为 **12-bit 指数位平面（`LL12`，0 ULP 误差，访存降 `25%`）**，结合 80 子层超连接融合（`HC` 注入 + 降维 + SiLU + 多流混合）、`< 4096` 单次直通打包 `32×64` BF16 预填充、8 行 `simdgroup_matrix` 共享+路由专家单次间接分发，以及 GPU 原生 Top-K 筛选与零落盘 LM Head。
2. **`MTP + DFlash2 + Copy/SAM` 混合树投机与异步流水线（代码重构/改写端到端快 `3.93×–4.27×`，达 `664–952 tok/s`）**
   在置信度门控 `E[tok]/ms` 规划器下协同验证 Qwen4 原生 1 层 BF16 **MTP** 头、5 层 **DFlash2** top-32 耦合 Gumbel 树与 100% 目标验证的标识符替换 **Copy/SAM** 草稿（散文 **2.05 tok/步**，代码编辑 **39.2–42.6 tok/步**）；支持直达 **1M** 的稀疏 QSA + GDN 多分支精确重放，并将 `C=1` 已验证 token SSE 推送与下一轮草稿 GPU 执行异步重叠。
3. **64-Token CoW Radix GDN+QSA 前缀缓存（长文换问首字快 `8.0×–23.9×`、端到端快 `3.4×–5.5×`，同问重放快 `198.9×`）**
   按 64-token 细粒度快照写时复制 QSA + MTP KV 分页、循环 GatedDeltaNet 状态、卷积环与 4 KiB 末层混合向量，`146.6k` 长文换问题首字从 **3,338.57 ms** 压至 **139.98 ms**。
4. **单 `MTLBuffer` 零拷贝 `.sfpack` + 64 槽位 1M 真并行批处理（峰值端到端 `907.71 tok/s` 达 oMLX 峰值 `4.97×`，`C=16..32` 首字快 `447×–658×`）**
   主权重、MTP、DFlash2 与 BPE 词表单文件 `mmap` 直通 GPU（**10 s** 就绪对比 **41 s**）；依托 Qwen4 10+1 层稀疏索引全注意力结构，以 ~25.4 GiB 承载原生 **1M（`1,048,576`）** 物理分页 KV 池，64 槽位单批次同时推进，彻底消除 oMLX 8 槽位排队积压与超过 40 并发队列溢出报错，同时支持 4-bit `.sfpack` 权重包。

## 快速开始

环境要求：支持 Metal 4.1 的 macOS、Apple Clang（C++20）、Cargo、Python 3.10+。

```sh
# 1. 将满血 BF16 主模型与 DFlash2 草稿打包为单文件零拷贝 .sfpack
python3 pack/sf_pack_qwen4.py --model models/Qwen4-35B-A3B-Uncensored \
    --dflash models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent \
    --output models/qwen4-openuncensored-bf16-dflash2.sfpack

# 2. 编译并执行算子、投机验证、LL12 无损等价、Rust 与服务自检
make -j8 all cli && make test test-kernels test-verify test-ll12 && ./bin/superfast-serve --mock-test

# 3. 以原生 1M 上下文启动服务（兼容 OpenAI Chat/Responses 与 Anthropic Messages）
./bin/superfast-serve --lib ./build/libsuperfast.dylib \
    --model ./models/qwen4-openuncensored-bf16-dflash2.sfpack \
    --host 127.0.0.1 --port 18080 --max-slots 64 --max-model-len 1048576 \
    --kv-pool-tokens 1048576 --spec-mode dflash2-tree --max-verify-rows 48
```

- **接口协议**：`/v1/chat/completions`、`/v1/responses`、`/v1/messages`（含 `/count_tokens`、5 档 `output_config.effort` 原生映射至 Qwen4 `off / low / high / xhigh` 与 `adaptive` 思考）、`/v1/models`、`/tokenize`、`/detokenize`、`/metrics`、`/health`、`/cache/reset`。
- **采样默认**：默认 `temperature=0.6`（可通过 `--default-temperature` 配置），`temperature > 0` 且未显式指定时默认启用 Qwen4 官方 `top_k=20, top_p=0.95`（`top_k=0` 或 `-1` 关闭 Top-K，`top_p=1` 关闭核采样，`temperature=0` 走贪心解码）。
- **工具与联网搜索**：基于 JSON Schema 类型感知的 OpenAI / Anthropic 双向 Qwen4 `<tool_call>` 转换；内置 `web_search_20250305`（通过 `SF_WEBSEARCH_PYTHON` 调用 `ddgs`，`OFFLINE=1` 可关闭）。

## 复现基准测试

```sh
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:8004 \
    --model qwen4-35b-a3b-superfast-bf16 --tag bf16-1m-20261227 --extended --metrics --extra-code \
    --out bench/results/sf_bf16_1m.json
python3 -B bench/paired_c12.py --pack bf16 --full-context --output bench/results/paired_c12.json
```
