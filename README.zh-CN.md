# superfast

[English](README.md) | **简体中文**

Superfast 使用 Metal 4.1、Objective-C++20 和 Rust HTTP/SSE 服务，在 Apple Silicon 上运行 **Qwen4-35B-A3B**。支持 105.5 GiB 的 BF16 权重包和 46.6 GiB 的 4 位权重包，最多支持 64 路并发和 128K 上下文。

## M3 Ultra 性能测试

测试机配有 80 核 GPU 和 512 GiB 统一内存，关闭思考模式。**速率和**为各路解码速率之和。**整批吞吐**计入排队、预填充和最慢一路的耗时。**Speedup** 以 oMLX 0.8.9 DFlash2 历史数据为基准。首字延迟（TTFT）越低越好。横线表示缺少可比数据。

### 完整 BF16 · OpenUncensored

29 条共同 HTTP 请求的哈希值及输入、输出词元数全部吻合。温度为零，并发测试每路生成 256 个词元。[优化前后对比](bench/BENCHMARK_BF16_VS_OMLX.md) · [原始数据](bench/results/bf16_vs_omlx.json)

| 测试项 | superfast | oMLX DFlash2 | Speedup |
| --- | ---: | ---: | ---: |
| 故事 解码, tok/s | **88.29** | 73.33 | **1.20×** |
| 代码重命名 解码, tok/s | **705.89** | 216.35 | **3.26×** |
| C=1 速率和 / 整批吞吐, tok/s | **110.37** / **106.32** | 86.76 / 83.09 | **1.27×** / **1.28×** |
| C=2 速率和 / 整批吞吐, tok/s | **146.33** / **122.49** | 100.04 / 92.33 | **1.46×** / **1.33×** |
| C=4 速率和 / 整批吞吐, tok/s | **173.08** / **170.45** | 149.24 / 130.41 | **1.16×** / **1.31×** |
| C=8 速率和 / 整批吞吐, tok/s | **233.51** / **228.29** | 220.41 / 166.12 | **1.06×** / **1.37×** |
| C=16 速率和 / 整批吞吐, tok/s | 416.75 / 415.75 | — | — |
| C=32 速率和 / 整批吞吐, tok/s | 707.19 / 705.44 | — | — |
| C=64 速率和 / 整批吞吐, tok/s | 683.13 / 680.75 | — | — |
| 冷启动 7.5k 预填充, tok/s | **2,954.63** | 2,823.31 | **1.05×** |
| 冷启动 29.3k 预填充, tok/s | **2,960.88** | 2,765.18 | **1.07×** |
| 重复请求 29.3k 缓存 TTFT, ms | **2.75** | 516.72 | **188.23×** |
| 29.3k 换问题 TTFT, ms | **151.67** | 682.14 | **4.50×** |
| 多轮追问 29.3k 缓存 TTFT, ms | **91.15** | 447.58 | **4.91×** |

### 4 位量化 · Unbound

故事和代码重命名使用 T=0。通用并发测试使用 T=1，每路生成 400 个词元。本地客户端与 oMLX 历史测试客户端不同，倍数仅供参考。[优化前后对比](bench/BENCHMARK_REPORT.md) · [原始数据](bench/results/vs_omlx_round2-4bit.json)

| 测试项 | superfast | oMLX DFlash2 | oMLX NONE | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 故事 解码, tok/s | 143.34 | 143.50 | **153.00** | 0.999× |
| 代码重命名 解码, tok/s | **987.79** | 394.00 | 150.60 | **2.51×** |
| C=1 速率和 / 整批吞吐, tok/s | **174.08** / **170.55** | 171.39 / 163.64 | 152.97 / 146.61 | **1.02×** / **1.04×** |
| C=2 速率和 / 整批吞吐, tok/s | **243.22** / 196.05 | 180.66 / 167.29 | 222.12 / **196.60** | **1.35×** / **1.17×** |
| C=4 速率和 / 整批吞吐, tok/s | **338.06** / **333.73** | 303.64 / 275.27 | 323.44 / 295.04 | **1.11×** / **1.21×** |
| C=8 速率和 / 整批吞吐, tok/s | **476.78** / **467.69** | 412.28 / 382.41 | 391.32 / 348.48 | **1.16×** / **1.22×** |
| C=16 速率和 / 整批吞吐, tok/s | 599.26 / 591.44 | — | — | — |
| C=32 速率和 / 整批吞吐, tok/s | 782.89 / 771.03 | — | — | — |
| C=64 速率和 / 整批吞吐, tok/s | 847.57 / 839.04 | — | — | — |
| 冷启动 7.5k 预填充, tok/s | **3,011.79** | 2,869.00 | — | **1.05×** |
| 冷启动 29.3k 预填充, tok/s | **2,938.34** | 2,834.10 | — | **1.04×** |
| 冷启动 61.3k 预填充, tok/s | 2,780.93 | — | — | — |
| 重复请求 29.3k 缓存 TTFT, ms | **2.13** | 515.00 | — | **241.79×** |
| 29.3k 换问题 TTFT, ms | **79.02** | 633.00 | — | **8.01×** |
| 多轮追问 29.3k 缓存 TTFT, ms | **57.01** | 405.00 | — | **7.10×** |

[64 个编程智能体](bench/BENCHMARK_100X_REPORT.md)共享预先缓存的 29.3k 前缀，实际生成吞吐为 **952.61 tok/s**。[单路和双路直测](bench/results/paired_c12.json)涵盖故事、通用问答、新写 Python、C++20 重构和代码重命名。

## 快速开始

需要支持 Metal 4.1 的 macOS、Apple Clang、Cargo 和 Python 3.10 以上版本。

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

服务提供 OpenAI 和 Anthropic 兼容接口、原生工具调用、流式输出以及 `/health`、`/metrics` 和 `/cache/reset`。嵌套 WebSearch 通过 `SF_WEBSEARCH_PYTHON` 调用 ddgs，可设置 `OFFLINE=1` 关闭。

## 实现

- [Metal 内核](kernels/)在验证总行数不超过 12 时使用串行编码器，17–48 行使用宽 Split-K。双路链式验证采用分块 GDN。
- [推测解码](src/sf_engine.mm)按预期每毫秒发出的词元数选择直接解码、链或概率树。DFlash2 使用 8 或 16 个位置，Copy 在验证后学习短替换。目标模型始终覆盖完整词表。
- [前缀缓存](include/sf_state.hpp)结合 64 词元 QSA 分页、GDN 和卷积快照，缓存最终混合向量以加速完整命中。

**复现注意事项。** 输出词元由目标模型决定。验证行数变化会影响目标模型的浮点运算，因此相同种子也可能生成不同文本。需要与单步解码对照时，请设置 `"spec_mode": "none"` 并固定批次大小。两份报告均提供了 32 词元前缀对照结果。

## 复现测试

```sh
make test-kernels && make test-verify
python3 -B bench/paired_c12.py --pack 4bit --output bench/results/c12_4bit.json
python3 -B bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json
python3 -B bench/run_vs_omlx.py --launch --local-suite --max-verify-rows 48
python3 -B bench/bench_100x_suite.py --launch --max-verify-rows 48 --concurrency 1,2,4,8,16,32,64
python3 -B bench/paired_bf16.py --base-url http://127.0.0.1:18080 --tag "bf16-$(date +%s)" \
    --model qwen4-openuncensored-bf16-dflash2 --extended --metrics --out bench/results/bf16.json
```
