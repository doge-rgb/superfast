# M5 Max 128 GiB 上运行 Qwen4 BF16

以下命令都在 superfast 仓库根目录执行。启动脚本默认从
`/Users/ben/llm/models/Qwen4-35B-A3B-Uncensored` 只读访问 tokenizer 和 PLE。
整个运行期间请保持原 safetensors 文件不变。搬迁到相同内容的新目录时可设置
`SF_PLE_ROOT`。服务验证文件长度、头部 SHA-256、张量名、形状、类型和字节范围。
它不会在启动时顺序扫描 38.15 GiB 的外部 PLE 正文。

## 构建与打包

需要原生 Apple Silicon Clang、Metal 4.1、Python 3 和 Rust。构建使用
`CPU=native`，可以显式覆盖。已有两个包时跳过打包命令。两条打包命令都会
替换指定输出文件。使用显式包路径启动，以免触发通用的原始目录自动打包逻辑。

```bash
make -j4 all cli
make test-kernels
make test-m5

export SF_PLE_ROOT=/Users/ben/llm/models/Qwen4-35B-A3B-Uncensored
CPU=native python3 pack/sf_pack_qwen4.py --model "$SF_PLE_ROOT" \
    --compact-ll12 --threads 12 --output models/qwen4-bf16-ll12.sfpack
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
    --revision 162f0a55c9d0649a91eaf7d4514df15f6c5c95c8 --local-dir models/RadixArk-DFlash2
CPU=native python3 pack/sf_pack_qwen4.py --dflash models/RadixArk-DFlash2 \
    --dflash-quant bf16 --output models/qwen4-dflash2-bf16.sfpack
```

SFPACK02 只用于紧凑主包。读取权重以索引为准。40 层 routed gate/up 和 down
只保存一份行主序 LL12，每个 256 元素 tile 有 384 字节主数据。side 表包含
每 tile 的 4 字节偏移，以及每个 escape 的 2 字节记录。编码时在每个分块
写出前解码并与源 BF16 做 memcmp。加载时校验描述表、主数据和 side 的 SHA-256，
并逐 tile 验证 escape 列表。dense 保留 BF16 供 escape 与大矩阵复用。
共享专家和 MTP 的 BF16 仍在主包内。独立 DFlash2 使用 SFPACK01。
紧凑包缺少需要的 overlay 或开启 SF_DISABLE_LL12 时，初始化失败。

## 启动

先关闭其他大模型服务。下面的命令每次只运行一条，停止当前服务后再切换。
默认监听 127.0.0.1 的 18080 端口，可通过 PORT 切换。模型别名为 qwen4-35b-local。

```bash
scripts/serve-m5-qwen4.sh none
scripts/serve-m5-qwen4.sh mtp
scripts/serve-m5-qwen4.sh dflash2-tree
KV_POOL_TOKENS=1048576 scripts/serve-m5-qwen4.sh mtp
```

默认 8 槽、1,048,576 逻辑上限、524,288 共享物理 token、4,096 行 prefill、
16 个 Radix 检查点和 FP32 GDN 快照。保留引擎的 64-token 上下文余量。
单个请求的输入加可生成上限超过物理池会返回 HTTP 400，多个请求临时争用
会排队。连续的 MTP 检查点保存到 L−2 的 QSA KV 和 H[L−1]。完整命中由新
anchor 桥接，部分命中由首个 suffix token 桥接。两者都先保护 L−1 所在的
CoW 页。生成回合末尾存在历史缺口时复用 target 并保留 Copy/SAM，停用该
请求的 MTP。C≥4 沿用调度器的 CPU 提案策略。

检查 `curl -s http://127.0.0.1:18080/metrics`。LL12 的 direct、group、tiled
计数分别覆盖 M≤12、13..15 和 M≥16。计数只覆盖 target routed MoE 的实际
up/down dispatch，包含分 panel 的 down。bf16_fallback_dispatches 应为 0。
ll12_routed_bytes 已包含在主包，ll12_resident_bytes 还含 overlay。
metal_allocated_bytes 为显式缓冲区之和，metal_current_allocated_bytes 来自
设备采样。两项不可相加，且均不含 CPU 的 Radix 快照与可回收文件缓存。
ple_host_gather_us 与 GPU 执行可以重叠，ple_wait_before_commit_us 只统计提交前
等待，不含直接在 CPU 上同步执行的小批量 gather。max_verify_slots 和
max_verify_rows 是进程启动后的峰值。

## 验收

以下检查顺序执行，避免多个进程同时驻留模型。smoke_m5.py 自行启动并关闭
各组的临时服务。工具调用测试使用模拟的工具结果，不执行模型生成的操作。

```bash
make test-m5
SF_FUSED_ROUTER=1 build/test_ll12_storage
make test-m5-pool
make test-m5-tokens M5_SOURCE="$SF_PLE_ROOT"
make test-m5-story M5_SOURCE="$SF_PLE_ROOT"
bin/superfast-serve --mock-test
cargo test --locked --manifest-path front/Cargo.toml
python3 bench/smoke_m5.py --out build/smoke-512k
python3 bench/smoke_m5.py --pool 1048576 --out build/smoke-1m
```

test-m5-pool 会写满四个 1M KV 缓冲区，检查最高页的 CoW 复制。该测试只验证
物理池。test-m5-tokens 严格比对仓库的四组 BF16 golden、跨策略 token ID、
结束原因、短分组 prefill 以及 256/257-token 边界的缓存重放。
test-kernels 缺少外部 4-bit 权重与 layer_trace_4bit.bin 时会明确跳过对应
检查。需要强制检查时使用 `SF_REQUIRE_Q4_TRACE=1 make test-kernels`。

## 同机配对

[中文实测报告](../bench/BENCHMARK_M5_MAX_128G.md)覆盖 oMLX 0.8.5、三种
superfast 策略、16 路并发和约 128K token 的长文档。可从
[汇总 JSON](../bench/results/m5_max_128g_paired_summary.json) 查看逐请求质量、
缓存与资源采样摘要。原生 MTP 在中文 C8 下为 107.27 tok/s，oMLX 开启 MTP 为 60.40 tok/s。
在 127,514-token 专项中，superfast 的 dflash2-tree 冷读耗时 159.70 秒，
同问重放为 3.67 ms，换问为 325.30 ms。单槽 Story 探针前 64 个 ID 已对齐，256-token HTTP 请求的 tree 输出在第 763 个共同字符后分叉。

在本机安装相同的 oMLX 0.8.5 应用及其沙箱启动文件，备好两个模型包，确保
8000、18080 空闲。自动脚本需要 macOS、Python 3 和本地 oMLX 目录布局。
默认使用 `/Users/ben/llm`，可用 `--llm` 指定其他目录，另按需设置 `SF_PLE_ROOT`。
请使用同一版本的 Python，bench.py 长上下文语料取自该解释器的标准库。

```bash
tag="m5-$(date +%Y%m%d-%H%M%S)"
out="build/$tag"
python3 -B tests/test_paired_m5.py
python3 bench/paired_m5.py plan --tag "$tag"
python3 -u bench/run_m5_matrix.py --tag "$tag" --out "$out"
python3 bench/summarize_m5.py "$out" --out "$out/report"
```

每组都用新进程。oMLX 在临时目录内使用配置副本、独立的缓存和日志，
通过原沙箱访问模型。脚本启动前备份原配置，在退出前逐字节核对。单独重跑
可加 `--runs omlx128 tree128` 等选项。使用相同 tag 和新输出目录，避免
覆盖已有数据。保留原始 JSON 后可用同一解释器重新核验配对。

```bash
python3 bench/paired_m5.py compare "$out/omlx1.json" "$out/mtp.json" --strict-cache
python3 bench/paired_m5.py compare "$out/omlx1.json" "$out/tree.json" --strict-cache --cross-mode
python3 bench/paired_m5.py compare "$out/none.json" "$out/mtp.json" --strict-output --cross-mode
```

每端核心计划包含 27 组、49 个请求。客户端要求输入计数相等、正常结束、
非空输出和正确的强制生成长度。冷文档需同时命中不足 64 个 token 且低于
2%，热文档至少命中 50%。未达到条件的组保留原始数据并省略加速比，
compare 返回非零。使用 `--strict-cache` 时缺失缓存计数也会导致该组不通过。
跨引擎比较单列可见文本、推理内容哈希和自然 EOS 长度差异。用
`--strict-output` 可以要求输出、长度和结束原因完全一致。HTTP 结果无法
证明 token ID 逐个一致，精确 ID 检查用 `test-m5-tokens`。

## 只复测 superfast

沿用已归档的 oMLX 基线时，保持原 tag、请求体和 Python 环境。编排脚本只启动
指定的五个服务，依次关闭后再启动下一个。用独立输出目录，避免覆盖之前的测量。

```bash
tag=m5-1227-1448
out=$(mktemp -d build/m5-retest.XXXXXX)
cp bench/results/m5_max_128g/omlx*.json "$out/"
python3 -B bench/run_m5_matrix.py --tag "$tag" --out "$out" --runs none mtp tree c16 tree128
python3 -B bench/summarize_m5.py "$out" --out "$out/results"
```

## 三项独立诊断

所有服务退出后，使用相同 tag 的 128K 文档复测 PLE 和前四层 GPU 时间。
固定 Story 请求验证单槽不同验证行数下的第 6 个 token。探针均独立于服务端测速。

```bash
make build/m5_ple_probe build/m5_prefill_probe build/m5_greedy_probe
target=models/qwen4-bf16-ll12.sfpack
draft=models/qwen4-dflash2-bf16.sfpack
tokenizer="$SF_PLE_ROOT/tiktoken.model"
PYTHONPATH=bench python3 -B -c '
import paired_m5, sys
req = paired_m5.workloads(sys.argv[1], [], False, "long128")["sf/128k/cold"][0]
sys.stdout.write(req["messages"][0]["content"])
' "$tag" > "$out/user.txt"
build/m5_ple_probe "$target" "$tokenizer" < "$out/user.txt" > "$out/ple_replay.json"
build/m5_prefill_probe "$target" "$tokenizer" < "$out/user.txt" > "$out/prefill_final.json"
SF_VERIFY_TRACE=1 build/m5_greedy_probe "$target" "$draft" "$tokenizer" --check \
    > "$out/greedy_rows.json" 2> "$out/trace.log"
```

- PLE 每个 4,096 行分块读取后立即重读，逐字节校验并记录耗时和进程 faults、page-ins。系统页缓存保留，时间差包含地址转换、CPU 缓存与调度影响。
- 预填探针取前 4,096 个输入运行第 0–3 层，分别测正常并发编码和按算子类别分段的 GPU 时间。两种执行方式的最终隐藏状态必须逐字节一致。分段改变了调度，仅用于判断量级。
- Story 关闭 Copy/SAM 和前缀缓存，保持原 greedy 内核。从实际胜出块读取 FP32 分数，并用相同 BF16 隐藏状态和权重做 FP64 点积复核。加 `--check` 或运行 `make test-m5-story` 会校验两档预算、三种策略下的 64 个原始 ID、前五步隐藏状态、点积误差和多行覆盖。可选的 `SF_VERIFY_TRACE=1` 只在诊断构建中生效，逐层记录首个验证位置与单行参考的差异。
- 紧凑 BF16 单槽小批验证（M≤8）对齐 HC、适用的 dense 投影和 GDN 归约次序。GDN 接受路径提交沿用预填的四段累加次序。旧版单行 greedy 输出可能改变，较宽的验证树及并发批次仍可能分叉。详见[实测报告第 9 节](../bench/BENCHMARK_M5_MAX_128G.md)。
