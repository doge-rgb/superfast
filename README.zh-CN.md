# superfast

[English](README.md) | **简体中文**

面向 **Apple M5 Max（`AGXAcceleratorG17X` · 40 核 GPU · 128 GiB 统一内存）** 的零框架 **Qwen4-35B-A3B** 原生底层推理引擎——绕开传统 Metal 3 `simdgroup_matrix`（`8×8` SIMT 矩阵，实测上限 `11.3–13.9 TFLOPS`），通过 **Metal 4.1 `MetalPerformancePrimitives`（`mpp::tensor_ops::matmul2d` + `tensor_inline`）** 直接驱动 M5 GPU 核心内建 **Per-Core Neural Accelerators**（微基准实测 **`63.65 TFLOPS` BF16 / `120.55 TOPS` INT8**），配合零依赖（仅 `std`）Rust HTTP/SSE 服务端与 C++20/ObjC++ 运行时，不依赖 MLX、oMLX、MPSGraph、PyTorch 或 llama.cpp。

同一套二进制同时原生兼容 **100% 零损失满血 `Full BF16 LL12`**（`52.35 GiB` 单 `MTLBuffer` 零拷贝包 + `38.15 GiB` 外部按需 `mmap` PLE）与 **准无损 `MLX-8bit`（`Q8_G64`）**（`57.09 GiB` 全自包含单包），完整支持 **1M（`1,048,576` tokens）** 逻辑上下文、**仅提案侧 `Q4_G64` 5 层 DFlash2 + `81,920` 双层 BPE/汉字紧凑草稿词表 + 多阶 `SuffixAutomaton` / `Copy/SAM`** 严格无损验证投机解码，以及 **结构边界感知 64-token CoW Radix `GDN+QSA`** 前缀缓存（`SF_SCALAR_ORDER=1` 可一键切回旧版标量归约路径）。

---

## 满血零损失 `Full BF16 LL12` 实测（M5 Max · 40 核 GPU · 128 GiB）

📄 **评测题集与数据直达**：[单流 / 多流测试题目全文](bench/PROMPTS_M5_HORIZONTAL.md) · [跨笔记本便携题集 JSON](tests/golden/m5_horizontal_prompts.json) · [固定长文切片](tests/golden/qwen4_bench_docs.json) · [零依赖评测脚本](bench/paired_m5.py) · [本分支双精度实测 JSON](bench/results/m5_max_128g_direct2x/) · [旧版基线结果](bench/results/m5_max_128g/)

在同一台 **M5 Max（40 核 GPU · 128 GiB）** 上独占运行同一份 `OpenUncensored/Qwen4-35B-A3B-Uncensored` 满血 BF16 权重（开启 `DFlash2`、关闭思考、贪心解码、流式 HTTP，`thermal=0` 冷却起跑）：

- **单流（`C=1`）出字与首字全面翻倍**：中文 `llm/C1` E2E 从旧版 `54.00` 提升至 **`120.06 tok/s`**（**`2.22×`**，对比 oMLX `27.24` 达 **`4.41×`**），TTFT 从 `186.9 ms` 降至 **`56.0 ms`**（**快 `3.34×`**，对比 oMLX 快 **`7.99×`**）；英文 `sf/C1` E2E 达 **`101.89 tok/s`**（**`1.90×`**），TTFT **`74.5 ms`**（**快 `3.52×`**）；`Story` 中位 E2E 达 **`101.37 tok/s`**（**`2.12×`**）；`Code Rename` 中位 E2E 从 `181.80` 跃升至 **`501.43 tok/s`**（冷读 `428.47` / 缓存热跑 `574.39 tok/s`，**`2.76×`**，对比 oMLX 达 **`10.75×`**），首次 TTFT 从 `1,263.5 ms` 压至 **`327.6 ms`**（**快 `3.86×`**）。
- **多流并发（`C=2..16`）翻倍扩展**：中文 `C=2 / 4 / 8 / 16` 整批 E2E 达 **`136.87 / 151.60 / 204.75 / 270.12 tok/s`**（较旧版提速 **`1.75×–2.10×`**，`C=16` 为 oMLX 8 路上限的 **`4.47×`**），`C=8` 中位 TTFT 仅 **`67.0 ms`**（对比 oMLX `2,053.7 ms` 快 **`30.6×`**）。
- **超长上下文 Prefill 反超与毫秒级换问**：直接驱动 M5 Neural Accelerators 后，`127.5K` 首次冷读 TTFT 从 `159.70 s` 缩短至 **`45.27 s`**（`2,817 tok/s`，**提速 `3.53×`**，反超 oMLX `62.17 s`）；`7.5K / 29.3K / 127.5K` 同文档换问 TTFT 从 `325–368 ms` 降至 **`54.1 / 56.3 / 68.8 ms`**（**快 `4.73×–6.81×`**，对比 oMLX 快 **`57×–76×`**）。

### 1. 单流（`C=1`）TTFT 与 E2E / Decode 出字速度

| 单流场景（每路生成长度） | 指标 | Direct-M5 (`feat/m5-max-direct-2x`) | 旧版 Metal (`173869c`) | oMLX 0.8.5 (`MTP=1`) | 提升 vs `173869c` / vs oMLX |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C1` 中文问答（400 tok） | 首字 TTFT, ms | **55.95** | 186.93 | 447.4 | **3.34× / 8.00×** |
| `llm/C1` 中文问答（400 tok） | E2E (Decode), tok/s | **120.06 (121.81)** | 54.00 (55.26) | 27.24 (28.03) | **2.22× / 4.41×** |
| `sf/C1` 英文问答（256 tok） | 首字 TTFT, ms | **74.50** *(独立 `72.51`)* | 262.43 | 448.2 | **3.52× / 6.02×** |
| `sf/C1` 英文问答（256 tok） | E2E (Decode), tok/s | **101.89 (104.60)** | 53.72 (56.63) | 26.97 (28.22) | **1.90× / 3.78×** |
| `Story` 英文故事（256 tok ×3 中位） | 首次 / 命中 TTFT, ms | **54.25 / 2.99** | 95.63 / 4.31 | 186.0 / — | **1.76× / 3.43×** *(首次)* |
| `Story` 英文故事（256 tok ×3 中位） | E2E (Decode), tok/s | **101.37 (101.15)** | 47.82 (48.50) | 19.48 (19.71) | **2.12× / 5.20×** |
| `Code Rename` 代码重构（597 tok EOS ×2） | 首次 / 命中 TTFT, ms | **327.63 / 2.60** | 1,263.46 / 4.26 | 630.7 / — | **3.86× / 1.93×** *(首次)* |
| `Code Rename` 代码重构（597 tok EOS ×2 中位） | E2E *(冷 / 热)*, tok/s | **501.43** *(428.47 / 574.39)* | 181.80 *(153.34 / 210.25)* | 46.66 | **2.76× / 10.75×** |
| `Code Rename` 代码重构（597 tok EOS ×2 中位） | 纯 Decode, tok/s | **567.14** | 218.44 | 48.73 | **2.60× / 11.64×** |

### 2. 多流并发（`C=2 / 4 / 8 / 16`）中位 TTFT 与整批 E2E 出字速度

| 并发场景（每路生成长度） | 指标 | Direct-M5 (`feat/m5-max-direct-2x`) | 旧版 Metal (`173869c`) | oMLX 0.8.5 (`MTP=1`) | 提升 vs `173869c` / vs oMLX |
| --- | --- | ---: | ---: | ---: | ---: |
| `llm/C2` 中文 2 路（2×400 tok） | 整批 E2E (Σ Decode), tok/s | **136.87 (150.27)** | 65.16 (74.48) | 35.17 (38.88) | **2.10× / 3.89×** |
| `llm/C2` 中文 2 路 | 中位 TTFT, ms | **62.46** | 106.21 | 960.8 | **1.70× / 15.38×** |
| `llm/C4` 中文 4 路（4×400 tok） | 整批 E2E (Σ Decode), tok/s | **151.60 (158.61)** | 86.59 (89.36) | 53.78 (57.84) | **1.75× / 2.82×** |
| `llm/C4` 中文 4 路 | 中位 TTFT, ms | **68.03** | 110.41 | 1,659.4 | **1.62× / 24.39×** |
| `llm/C8` 中文 8 路（8×400 tok） | 整批 E2E (Σ Decode), tok/s | **204.75 (218.31)** | 107.42 (112.54) | 60.40 (64.72) | **1.91× / 3.39×** |
| `llm/C8` 中文 8 路 | 中位 TTFT, ms | **67.04** | 126.29 | 2,053.7 | **1.88× / 30.63×** |
| `llm/C16` 中文 16 路（16×400 tok，冷读） | 整批 E2E (Σ Decode), tok/s | **270.12 (286.16)** | 130.38 (137.16) | — *(上限 C=8)* | **2.07× / 4.47×** *(对比 oMLX C=8)* |
| `llm/C16` 中文 16 路 | 中位 TTFT, ms | **496.34** | 758.82 | — *(上限 C=8)* | **1.53×** |
| `sf/C2` 中英混合 2 路（2×256 tok） | 整批 E2E (Σ Decode), tok/s | **85.72 (101.12)** | 57.19 (66.26) | 34.73 (37.48) | **1.50× / 2.47×** |
| `sf/C2` 中英混合 2 路 | 中位 TTFT, ms | **36.35** | 111.45 | 573.1 | **3.07× / 15.77×** |
| `sf/C4` 中英混合 4 路（4×256 tok） | 整批 E2E (Σ Decode), tok/s | **111.06 (112.55)** | 88.09 (89.77) | 61.29 (68.21) | **1.26× / 1.81×** |
| `sf/C4` 中英混合 4 路 | 中位 TTFT, ms | **79.93** | 129.47 | 1,399.5 | **1.62× / 17.51×** |
| `sf/C8` 中英混合 8 路（8×256 tok） | 整批 E2E (Σ Decode), tok/s | **174.32 (178.61)** | 102.12 (105.10) | 85.38 (93.21) | **1.71× / 2.04×** |
| `sf/C8` 中英混合 8 路 | 中位 TTFT, ms | **81.18** | 275.25 | 1,317.4 | **3.39× / 16.23×** |
| `sf/C16` 中英混合 16 路（16×256 tok，冷读） | 整批 E2E (Σ Decode), tok/s | **225.86 (238.03)** | 115.77 (123.56) | — *(上限 C=8)* | **1.95× / 2.65×** *(对比 oMLX C=8)* |
| `sf/C16` 中英混合 16 路 | 中位 TTFT, ms | **566.99** | 1,621.33 | — *(上限 C=8)* | **2.86×** |

> **口径说明**：**TTFT** 为请求发出至收到首个非空 token 的端到端流式耗时；**E2E** 为整批总输出 token 数 ÷ 从请求放行到最后一股流结束的墙钟总耗时（括号内为首末 token 间的纯解码速率之和）。`MLX-8bit` 全套单流、多流与跨平台对比数据见文末横向对比章节。

### 3. 长上下文 Prefill / 前缀缓存命中 TTFT 与系统启动内存

| 长上下文 / 系统指标 | Direct-M5 (`feat/m5-max-direct-2x`) | 旧版 Metal (`173869c`) | oMLX 0.8.5 (`MTP=1`) | 提升 vs `173869c` / vs oMLX |
| --- | ---: | ---: | ---: | ---: |
| `7.5K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | **3,614.5 (2,097)** *(独立 `2,702.3`)* | 7,984.2 (948.8) | 3,967.7 (1,909.2) | **2.21× / 1.10×** *(独立 `1.47×`)* |
| `29.3K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | **10,846.1 (2,709)** *(独立 `8,477.6`)* | 32,190.4 (912.5) | 13,756.0 (2,135.3) | **2.97× / 1.27×** *(独立 `1.62×`)* |
| `127.5K` 首次冷读 TTFT, ms（有效 Prefill tok/s） | **45,266.6 (2,817)** | 159,703.6 (798.4) | 62,170.8 (2,051.0) | **3.53× / 1.37×** |
| `7.5K` / `29.3K` 同问重放 TTFT, ms | **4.10** *(独立 `3.20`)* | 5.51 / 4.31 | 327.30 / 582.65 | **1.05×–1.34× / 142×–182×** |
| `127.5K` 同问重放 TTFT, ms（全量命中 127,514 tok） | **4.06** | **3.67** | 1,146.59 | 0.90× / **282.4×** |
| `7.5K` 同文档换问 TTFT, ms（命中 7,555 tok） | **54.05** | 368.14 | 4,150.90 *(复用 0 tok)* | **6.81× / 76.8×** |
| `29.3K` 同文档换问 TTFT, ms（命中 29,353 tok） | **56.25** | 325.58 | 3,253.93 | **5.79× / 57.8×** |
| `127.5K` 同文档换问 TTFT, ms（命中 127,488 tok） | **68.77** | 325.30 | 3,996.53 | **4.73× / 58.1×** |
| `29.3K` 多轮追问 TTFT, ms *(独立缓存套件)* | **87.76** | 167.71 | 632.62 | **1.91× / 7.21×** |
| 服务冷启动至 `/health` 就绪, s | **3.22** | 4.45 | 18.24 | **1.38× / 5.66×** |
| Metal 显式分配（512K 物理 KV 池，8 / 16 槽）, GiB | **73.89 / 74.51** | 77.35 / 77.97 | — | **省 `3.46 GiB`**（0 次 BF16 回退） |

> *注：在笔记本散热包络下，若单进程不间断连续跑完多轮并发与两轮 `29.3K` 满血 BF16 冷读（累计 >100 秒高负载，`thermal=1`），紧随其后的尾段 `sf/cache` 连续改问可能触发短时供电/调度降速（`~6.5–11.5 tok/s`），静置约 5 秒无需重启即可恢复至 `110+ tok/s`（详见 [`bf_cache.json`](bench/results/m5_max_128g_direct2x/bf_cache.json) 与 [`bf_portable.json`](bench/results/m5_max_128g_direct2x/bf_portable.json)）。*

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

## Direct-M5 底层硬件直驱架构与核心优化

1. **绕开 `simdgroup_matrix` 直驱 M5 Per-Core Neural Accelerators（`63.65 TFLOPS` BF16）**
   旧版 Metal 3 核函数受限于 `simdgroup_matrix<bfloat, 8, 8>` 的 `11.3–13.9 TFLOPS` 吞吐天花板。本分支通过 Metal 4.1 `MetalPerformancePrimitives`（[`kernels/sf_mpp.metal`](kernels/sf_mpp.metal)、[`kernels/sf_moe_mpp.metal`](kernels/sf_moe_mpp.metal)）在 `M > 16` 稠密投影、4 流 Hyper-Connection 融合归约、QSA 稀疏块打分（`sf_qsa_mpp_score`）与热专家分组矩阵乘中直接调度 40 颗 GPU 核心的硬件张量加速器，单投影实测提速 **`4.26×–4.34×`**，将 `127.5K` 冷读 Prefill 推至 **`2,817–2,866 tok/s`**（提速 **`2.85×–3.53×`**），同时剔除 M5 上未使用的 120 份稠密重排副本，净省 **`3.46 GiB`** 显存。
2. **GPU 侧动态分桶唯一专家 MoE + 离线逐位无损 `LL12`（`0 bit` 误差）**
   `M=1..7`（`Q8`）采用零间接开销直通核函数；`M=8..16` 由路由器在 GPU 内单次写出活跃唯一专家描述符与 Indirect Dispatch 网格（合并共享专家，复用权重包）；`M > 16` 自动将冷门专家（`m_e < 5` 或 `< 9`）与热门专家分流至向量工作表与 `matmul2d` 张量工作表，配合 `SFPACK02` 行主序无损 `LL12`（`60 GiB → 45.48 GiB`）与大块预填后的并行 `MADV_DONTNEED` 外部 PLE 冷页回收（[`src/sf_ple_host.mm`](src/sf_ple_host.mm)）。
3. **仅提案侧 `Q4_G64` DFlash2 + `81,920` 双层紧凑词表 + 多阶 `SuffixAutomaton` 嫁接**
   主模型权重保持 **100% 原生 `BF16+LL12` 或 `Q8_G64` 零重编码损失**；启动期仅在 GPU 上将提案侧 5 层 DFlash2 线性层与草稿投影头在线转换为 `Q4_G64` 并压实释放原始草稿包 GPU 句柄，配合按语种自动切换的 **`81,920` 行拉丁/代码与汉字双层 BPE 词表 + `2,048` 动态历史词表**（[`include/sf_draft_vocab.hpp`](include/sf_draft_vocab.hpp)）、`12/6/3` 多阶后缀自动机树分叉嫁接（[`include/sf_suffix.hpp`](include/sf_suffix.hpp)）及统一 DVFS 时钟缩放成本门控（[`include/sf_spec.hpp`](include/sf_spec.hpp)），使 `Code Rename` 跃升至 **`501–655 tok/s`**。
4. **对话/段落结构边界感知 CoW Radix 快照 + 异步 `MTLSharedEvent` 尾部重叠 + 120s 活跃驻留保活**
   自动识别对话模板 `<|im_end|>`、空行与问题起始边界切分预填快照（`127.5K` 换问仅重算末尾 **`26` 个 token**，TTFT **`56.8–68.8 ms`**）；首字读出后通过 `MTLSharedEvent` 异步重叠 DFlash2 上下文追加与首轮草稿生成；统一归档编译/内联 PSO 并以 120 秒空闲休眠的轻量保活线程规避 macOS AGX 短暂空闲解绑导致的 `~740 ms` 重驻留毛刺。

---

## 快速开始

环境要求：搭载 Apple M5 系列芯片与支持 Metal 4.1 的 macOS、Apple Clang（C++20）、Cargo、Python 3.10+。运行满血 `BF16+LL12` 期间请保留原始 safetensors 目录供 PLE 只读 `mmap` 访问。

```sh
# 1. 编译引擎与服务端（仅依赖 macOS 原生系统框架与 MetalPerformancePrimitives）
make -j12 all cli && bin/superfast-serve --mock-test
export SF_PLE_ROOT="$HOME/llm/models/Qwen4-35B-A3B-Uncensored"

# 2. 打包紧凑无损 BF16+LL12 主包（若已生成可跳过）
python3 pack/sf_pack_qwen4.py --model "$SF_PLE_ROOT" --compact-ll12 \
    --threads 12 --output models/qwen4-bf16-ll12.sfpack

# 3. （推荐）下载并打包公开 DFlash2 BF16 草稿包（启动期在 M5 GPU 上自动生成 Q4 提案层）
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/RadixArk-DFlash2
python3 pack/sf_pack_qwen4.py --dflash models/RadixArk-DFlash2 \
    --dflash-quant bf16 --output models/qwen4-dflash2-bf16.sfpack

# 4. 启动服务（默认 127.0.0.1:18080，模型名 qwen4-35b-local，512K 物理 KV / 1M 逻辑上下文）
scripts/serve-m5-qwen4.sh dflash2-tree                                                  # 满血零损 BF16+LL12
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack       # 高吞吐 MLX-8bit
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack --max-slots 16
```

- **多协议与工具调用**：完整兼容 OpenAI `/v1/chat/completions`、`/v1/responses` 与 Anthropic `/v1/messages`（含 `/v1/messages/count_tokens`、思考档位控制、双向 Qwen4 `<tool_call>` 解析及内置 Claude Code `WebSearch`）。更多细节见 [docs/m5-max-128g.md](docs/m5-max-128g.md)。

---

## 横向对比 RTX Spark N1X (Blackwell) · M5 Max (`MLX-8bit` vs 满血 `BF16`) 与精度分析

🔗 **跨机对比仓库与原始数据**：[doge-rgb/superfast-blackwell](https://github.com/doge-rgb/superfast-blackwell) · [本分支 Direct-M5 双精度实测 JSON](bench/results/m5_max_128g_direct2x/) · [旧版三方汇总 JSON](bench/results/m5_max_128g_q8_vs_bf16_vs_spark.json) · [评测客户端](bench/paired_m5.py) · [题目全文](bench/PROMPTS_M5_HORIZONTAL.md)

- **零损失选型**：要求 **100% 零精度损失** 时，保持 **满血 `BF16`（配合逐位无损 `LL12`）** 即本机最优解（不存在既无损又更快的 `FP8` / `MXFP8`），现单流日常问答已达 **`101.9–120.1 tok/s`**、代码改写 **`501.4 tok/s`**。
- **准无损高吞吐选型（`MLX-8bit`）**：采用 [`AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit)（`Q8_G64`，与 BF16 母本 top-1 一致率 `93.98%`，量化均方误差比 4-bit `NVFP4` 小一个数量级），单流中文达 **`182.95 tok/s`**（`42.71 ms` TTFT）、英文 **`140.39–155.77 tok/s`**、`Story` **`145.33 tok/s`**、`Code Rename` 中位 **`654.73 tok/s`**（热跑 **`737.19 tok/s`**）、`127.5K` 冷读 **`44.49 s`** / 换问 **`56.78 ms`**。

### 1. 同题集直接对比表（RTX Spark `NVFP4` vs 本机 Direct-M5 `MLX-8bit` vs 本机 Direct-M5 `Full BF16`）

全部运行相同的 [`paired_m5.py`](bench/paired_m5.py) 80 请求题集（开启 `DFlash2`、关闭思考、贪心流式 HTTP；RTX Spark 同时列出 `superfast-blackwell` 最新默认 **Zero-CUDA Direct** `2dd15f5` 与历史 **CUDA** `8d73939` 数据；M5 两列括号内标注相对旧版 `173869c` 的提速倍率）：

| 测试项 | RTX Spark N1X (`NVFP4` Direct / CUDA) | 本机 Direct-M5 (`MLX-8bit` + `BF16` KV) | 本机 Direct-M5 (`Full BF16 LL12` + `BF16` KV) | Direct-M5 8-bit 较旧版提升 | Direct-M5 BF16 较旧版提升 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `llm/C1` 中文 · TTFT, ms | 65.51 / 56.84 | **42.71** *(旧 68.58)* | 55.95 *(旧 186.93)* | **1.61×** | **3.34×** |
| `llm/C1` 中文 · E2E (decode), tok/s | 145.10 / 160.23 | **182.95 (186.14)** *(旧 133.70)* | 120.06 (121.81) *(旧 54.00)* | **1.37×** | **2.22×** |
| `sf/C1` 英文 · TTFT, ms | 73.17 / 66.25 | **58.39** *(旧 101.00)* | 74.50 *(旧 262.43)* | **1.73×** | **3.52×** |
| `sf/C1` 英文 · E2E *(独立)*, tok/s | 109.22 / 113.82 | **140.39 *(155.77)*** *(旧 131.42)* | 101.89 *(100.22)* *(旧 53.72)* | **1.07× *(1.19×)*** | **1.90×** |
| `Story` ×3 · 首次 / 命中 TTFT, ms | 66.09 / 3.18 *(CUDA 57.62 / 2.70)* | **43.60 / 1.93** *(旧 69.85 / 2.07)* | 54.25 / 2.99 *(旧 95.63 / 4.31)* | **1.60×** *(首次)* | **1.76×** *(首次)* |
| `Story` ×3 中位 · E2E (decode), tok/s | 92.94 / 101.06 | **145.33 (144.95)** *(旧 125.79)* | 101.37 (101.15) *(旧 47.82)* | **1.16×** | **2.12×** |
| `Code Rename` · 首次 TTFT, ms | 241.85 / **233.74** | 257.69 *(旧 556.26)* | 327.63 *(旧 1,263.46)* | **2.16×** | **3.86×** |
| `Code Rename` · 首次 / 缓存热跑 E2E, tok/s | **622.05 / 831.24** *(CUDA 582.4 / 756.0)* | 572.28 / 737.19 *(中位 654.73)* | 428.47 / 574.39 *(中位 501.43)* | **2.33×** *(中位)* | **2.76×** *(中位)* |
| `Code Rename` ×2 中位 · 纯 Decode, tok/s | — / **757.08** | 748.49 *(热跑 758.88)* | 567.14 *(旧 218.44)* | **2.35×** | **2.60×** |
| `llm/C2` 中文 · E2E (中位 TTFT) | 181.02 / **208.70** (73.08 ms) | 190.46 (**25.06 ms**) | 136.87 (62.46 ms) | **1.09×** (TTFT **1.69×**) | **2.10×** (TTFT **1.70×**) |
| `llm/C4` 中文 · E2E (中位 TTFT) | 261.67 / **292.62** (71.13 ms) | 235.56 (**27.30 ms**) | 151.60 (68.03 ms) | **1.07×** (TTFT **1.56×**) | **1.75×** (TTFT **1.62×**) |
| `llm/C8` 中文 · E2E (中位 TTFT) | 253.31 / **287.93** (79.55 ms) | 278.11 (**29.17 ms**) | 204.75 (67.04 ms) | **1.07×** (TTFT **2.59×**) | **1.91×** (TTFT **1.88×**) |
| `llm/C16` 中文 · E2E (中位 TTFT) | 344.28 / **431.66** (**315.88 ms**) | 365.97 (410.99 ms) | 270.12 (496.34 ms) | **1.07×** (TTFT **1.38×**) | **2.07×** (TTFT **1.53×**) |
| `sf/C8` 中英混合 · E2E, tok/s | 232.96 / **287.87** | 259.28 *(旧 233.05)* | 174.32 *(旧 102.12)* | **1.11×** | **1.71×** |
| `sf/C16` 中英混合 · E2E (中位 TTFT) | 310.27 / **394.39** | 308.22 (**433.48 ms**) | 225.86 (566.99 ms) | 1.02× (TTFT **1.54×**) | **1.95×** (TTFT **2.86×**) |
| `7.5K` 冷读 · TTFT, ms *(独立冷起)* | 2,122.3 / **1,880.1** | 2,787.5 *(**1,977.8**)* | 3,614.5 *(2,702.3)* | **1.94× *(2.74×)*** | **2.21× *(2.95×)*** |
| `29.3K` 冷读 · TTFT, ms *(独立冷起)* | 7,895.2 / **7,188.7** | 11,026.4 *(8,694.1)* | 10,846.1 *(8,477.6)* | **1.90× *(2.41×)*** | **2.97× *(3.80×)*** |
| `127.5K` 冷读 · TTFT, ms (Prefill tok/s) | 37,559.0 / **35,002.4 (3,643)** | 44,485.7 (2,866) | 45,266.6 (2,817) | **2.85×** | **3.53×** |
| `7.5K` 同文档换问 · TTFT, ms | 52.51 / 46.45 | 51.80 *(独立 **43.97**)* | 54.05 | **7.18× *(8.46×)*** | **6.81×** |
| `29.3K` 同文档换问 · TTFT, ms | 50.39 / **48.47** | **47.34** *(独立 49.05 / `reask` 253.7)* | 56.25 *(独立 54.22)* | **3.62×** | **5.79×** |
| `127.5K` 同文档换问 · TTFT, ms | 65.28 / **56.75** | 56.78 *(旧 202.00)* | 68.77 *(旧 325.30)* | **3.56×** | **4.73×** |
| `127.5K` 同问重放 · TTFT, ms | — / **1.56** | 2.80 | 4.06 | 1.02× | 0.90× |
| 启动至 `/health` 200（`portable` / `c16`）, s | 1.87 / 1.63 | 1.84 / 1.93 | 3.22 / 3.42 | ~0.90× | **1.38×** |
| GPU 峰值 / Metal 显式分配（8 / 16 槽）, GiB | 57.32 / 56.42 *(GPU)* | 73.07 / 73.69 *(Metal)* | 73.89 / 74.51 *(Metal)* | 省 0.47 GiB *(vs R3)* | **省 3.46 GiB** |

### 2. 差异原因简析

- **单流日常问答（内存带宽 + 提案压缩 vs 物理访存下界）**：M5 Max 约 `2×` 于 RTX Spark 128-bit LPDDR5x 的统一内存带宽抵消了 `8.5-bit` 对 `4.5-bit` 的主模型权重体积差；叠加 `Q4_G64` 提案层与 `81,920` 双层紧凑词表削减草稿耗时后，M5 8-bit 在中英文单流与 `Story` 上跑出 `140–183 tok/s`。由于主模型坚持不降为 4-bit 有损量化，单步 `4–6` 行验证仍需跨 40 层读取约 `4.8–5.8 GB` 权重（`~12–15 ms/步`），受开放式散文贪心草稿命中率（`1.9–3.0 tok/步`）约束，8-bit 单流散文物理上限落在 `~180–190 tok/s`。
- **代码改写、高并发与长文冷读（硬件 FP4 Tensor Core vs BF16 张量加速器）**：启用多阶 `SuffixAutomaton` 与 M5 `matmul2d` 后，`Code Rename`（`572–737 tok/s`）与 `127.5K` 冷读（`44.5–45.3 s`）较旧版提速 `2.3×–3.5×`；在 `C=16` 大批量与超长预填上，Blackwell `sm_121a` 原生 4-bit `mxf4nvf4` Tensor Core 配 `INT8` KV 仍比 M5 16-bit `matmul2d`（`Q8` 权重需在片上反量化为 `BF16` 计算且使用 `BF16` KV）保有约 `1.19×–1.27×` 的算力与访存优势。
- **同文档换问（结构边界快照对齐）**：两侧均在文档与问题分界处落盘 GDN 循环态与 CoW QSA 页快照（`127.5K` 换问仅重算末尾 `26` 个 token），因此换问 TTFT 均收敛至 `~47–69 ms`。

### 3. 三种精度档位（`Full BF16 LL12` vs `MLX-8bit` / `FP8` vs `NVFP4`）的损失与速度定位

| 维度 | 本机满血 `Full BF16 LL12` | 本机 `MLX-8bit`（`Q8_G64` Affine） | RTX Spark `NVFP4`（`E2M1` + `INT8` KV） | 说明 |
| --- | --- | --- | --- | --- |
| **实际位宽与离散刻度** | `16-bit` 满血（无损压至 `12.13 bit`），**65,280** 个浮点值 | `8-bit` 均匀仿射 + 64 元素 `scale/bias`（`8.50 bit`），**256** 个刻度 | `4-bit` 浮点 + 16 元素缩放（`4.50 bit`），**仅 16 个刻度** | **8-bit 与 4-bit 损失不在一个量级**：4-bit 正半轴仅 8 个刻度，量化均方误差（MSE）比 8-bit 大 **`~16×` 以上** |
| **精度损失定位** | **0 损失基准**（322 亿参数 `0 bit` 误差） | **微损 / 准无损档**（与 BF16 母本 top-1 一致率 `93.98%`，评测掉点 `~0.1%`） | **明显有损档**（对 256 选 8 稀疏 MoE 与方向消融破限编辑影响更大） | 提案侧 `Q4` 仅用于生成候选树，所有输出均经目标精度权重严格独立验证 |
| **显存驻留与单包布局** | `52.35 GiB` 主包 + 外部 `mmap` `38.15 GiB` BF16 PLE | **`57.09 GiB` 全自包含单包**（含 `20.27 GiB` GPU 常驻 Q8 PLE） | `33.12 GiB` `2-MiB` GPU 大页整包（含 `10.73 GiB` PLE） | 两端均支持 1M 逻辑上下文与 `1.8–3.2 s` 级快速启动 |
| **单流 / 多流 / 128K 表现** | 中文 `C=1` `120.06`、代码 `501.43`、`C=16` `270.12 tok/s`、`128K` `45.27 s` | 中文 `C=1` `182.95`、英文 `140.39–155.77`、代码 `654.73`、`C=16` `365.97 tok/s`、`128K` `44.49 s` | Direct / CUDA 中文 `C=1` `145.10 / 160.23`、代码 `622–831`、`C=16` `344.28 / 431.66 tok/s`、`128K` `37.56 / 35.00 s` | 满血 BF16 单流已突破 `100–120 tok/s`；8-bit 兼顾近母本精度与高单流响应 |

### 4. 为什么在 Mac 上用 `MLX-8bit` 而不是 `FP8` / `MXFP8`？（以及为什么只有 `BF16 + LL12` 才是真零损）

1. **模型母本是原生 `BF16`，官方 `FP8` 也是训练后有损量化（PTQ），且属于 CUDA/vLLM 格式**：
   - `Qwen/Qwen4-35B-A3B` 与 `OpenUncensored/Qwen4-35B-A3B-Uncensored` 的原生发布精度均为 `"dtype": "bfloat16"`，无原生无损 FP8 母本；官方 `Qwen/Qwen4-35B-A3B-FP8` 是面向 NVIDIA vLLM 的训练后有损 `float8_e4m3fn` PTQ。
   - 在 Apple Silicon 上，**`MLX-8bit`（`Q8_G64` 8-bit 仿射量化）** 是原生 8-bit 标准格式：拥有完整的 **256 个均匀刻度 + 组内 `scale` 与 `bias`**（比只有 3 位尾数、240 个非均匀值的 `FP8 E4M3` 量化误差更小），且 `superfast` 在同一套引擎内同时原生支持 **满血 `BF16 + LL12`** 与 **`MLX-8bit`**。
2. **数学上任何 8-bit（`FP8` / `MXFP8` / `MLX-8bit`）都有舍入损失，而 `LL12` 已是满血 `BF16` 零损失压缩的物理极限**：
   - `BF16` 含 `1` 符号位 + `8` 指数位 + **`7` 尾数位**；`FP8 E4M3` / MLX `mxfp8` 只有 **`3` 尾数位**，必然截断丢弃 **7 位尾数中的 4 位**。
   - 本仓库的 **[`LL12` 编码器](pack/sf_ll12_codec.hpp)** 完整保留符号位与 **`7` 位全部尾数**，只把 `99.976%` 落在 `[110..124]` 区间的指数无损压成 `4 bit`（其余 `0.024%` 由旁表逐位精确还原，实测 `32,212,254,720` 个 BF16 参数 **`0 bit mismatch`**），平均 **`12.13 bit/权重`** 已达满血 BF16 的无损物理下界。
3. **M5 Max（`MTLGPUFamilyApple10`）无原生硬件 `FP8 × FP8` 矩阵乘，MLX `mxfp8` 只是软件反量化**：
   - 实测本机 Metal 4.1 `mpp::tensor_ops::matmul2d` 与 `MLX 0.32.5`：M5 神经加速器原生支持 `bfloat16`、`float16` 与 `int8` 整数张量乘加，**没有**原生 `FP8 × FP8` 浮点硬件 MMA 指令；`mxfp8` 仍需在寄存器/共享内存反量化回 16-bit 浮点计算，拿不到硬件 FP8 算力翻倍。

### 5. 在本机打包与启动 `AtomicChat MLX-8bit`（与满血 `BF16` 双精度无缝共存）

```sh
# 1. 下载并一键打包 AtomicChat MLX-8bit（约 30s 生成 57.09 GiB 全自包含单包，峰值内存仅 149 MiB）
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit \
    --local-dir "$HOME/llm/models/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit"
python3 pack/sf_pack_qwen4.py \
    --model "$HOME/llm/models/Qwen4-35B-A3B-Uncensored-MLX-AD-8bit" \
    --threads 12 --output models/qwen4-atomicchat-8bit.sfpack

# 2. 挂载 DFlash2 草稿包启动服务（自动启用 M5 Neural Accelerator 路径与 Q4 提案加速）
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack
scripts/serve-m5-qwen4.sh dflash2-tree --pack models/qwen4-atomicchat-8bit.sfpack --max-slots 16
```
