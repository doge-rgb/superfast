# M5 Max 横向评测题集 · 单流、多流与长上下文

[完整 JSON](../tests/golden/m5_horizontal_prompts.json) · [固定长文](../tests/golden/qwen4_bench_docs.json) · [原始 HTTP 题集](../tests/golden/http_prompts.json) · [标准库客户端](paired_m5.py) · [双机运行命令](../README.zh-CN.md) · [M5 Max 实测](BENCHMARK_M5_MAX_128G.md)

要在另一台笔记本复用相同请求，复制 `bench/paired_m5.py`、`tests/golden/m5_horizontal_prompts.json` 与 `tests/golden/qwen4_bench_docs.json` 并保留目录结构。JSON 中的 `single_streams` 用 JSON Pointer 指向四道单流题。本文表格中的编号从 1 开始，JSON 数组下标从 0 开始。

| 套件 | 按执行顺序排列的测试项 | 批数 × 每批请求数 | 每路生成上限（token） | `ignore_eos` |
| --- | --- | ---: | ---: | --- |
| `portable` | `warmup` | 1 × 1 | 8 | false |
| | Story / Code Rename | 3 × 1 / 2 × 1 | 256 / 900 | true / false |
| | 中文 `llm/C1, C2, C4, C8` | 各 1 × C | 400 | true |
| | 英文及中英混合 `sf/C1, C2, C4, C8` | 各 1 × C | 256 | true |
| | 固定 7.5K、29.3K 文档，分别冷读 → 换问 | 4 × 1 | 256 → 32 | true |
| | 另一份 29.3K 文档，冷读 → 同问 → 换问两次 → 追问 | 5 × 1 | 256 → 32 | true |
| `c16` | 中文 `llm/C16` → 中英混合 `sf/C16` | 2 × 16 | 400 / 256 | true |
| `long128` | 四份固定文档拼接，冷读 → 同问 → 换问 | 3 × 1 | 32 | true |

**请求约定**。使用 `temperature=0`、`top_p=1`、`top_k=0`、`seed=42`、`stream=true`、`stream_options.include_usage=true`、`chat_template_kwargs.enable_thinking=false`。除多轮追问外，每个请求只发送一条 `user` 消息。若 `ignore_eos=true`，客户端要求服务完整生成指定数量的 token，题目中的字数要求不改变上限。Code Rename 允许自然结束，M5 Max 实测生成 597 个 token。

**批次与缓存**。每批同时发送 C 个请求，等待整批结束后进入下一批。C 取前 C 道不同的题，例如 C4 同时发送第 01–04 题，C8 重用前四题并加入第 05–08 题。同一进程保留前缀缓存，早先的短题可能命中。复现主表时，`c16` 和 `long128` 各自另起干净服务。

## 单流原文

### 热身

```text
Say hi.
```

### Story · 3 次 × 256 token

```text
Write a 300-word story about an engineer who builds a lighthouse on Mars.
```

### Code Rename · 2 次 × 最多 900 token

下框包含完整请求，内部的 Python 围栏也属于原文。复制时保留空行和缩进。

````text
Rename the method `parse_line` to `parse_record` everywhere in this file (definition and all calls).
Output the complete updated file in one ```python code block and nothing else.

```python
import csv
import json
from dataclasses import dataclass, field


@dataclass
class Record:
    name: str
    city: str
    score: float
    tags: list = field(default_factory=list)


class Loader:
    """Reads records from CSV or JSON lines and keeps simple statistics."""

    def __init__(self, path, delimiter=","):
        self.path = path
        self.delimiter = delimiter
        self.records = []
        self.errors = 0

    def parse_line(self, row):
        if len(row) < 3:
            self.errors += 1
            return None
        name, city, score = row[0].strip(), row[1].strip(), row[2].strip()
        try:
            value = float(score)
        except ValueError:
            self.errors += 1
            return None
        tags = [t.strip() for t in row[3:] if t.strip()]
        return Record(name=name, city=city, score=value, tags=tags)

    def load_csv(self):
        with open(self.path, newline="") as f:
            for row in csv.reader(f, delimiter=self.delimiter):
                rec = self.parse_line(row)
                if rec is not None:
                    self.records.append(rec)
        return self.records

    def load_jsonl(self):
        with open(self.path) as f:
            for line in f:
                obj = json.loads(line)
                row = [obj.get("name", ""), obj.get("city", ""), str(obj.get("score", ""))]
                row += obj.get("tags", [])
                rec = self.parse_line(row)
                if rec is not None:
                    self.records.append(rec)
        return self.records

    def by_city(self):
        groups = {}
        for rec in self.records:
            groups.setdefault(rec.city, []).append(rec)
        return groups

    def average(self, city=None):
        values = [r.score for r in self.records if city is None or r.city == city]
        return sum(values) / len(values) if values else 0.0

    def top(self, n=3):
        return sorted(self.records, key=lambda r: r.score, reverse=True)[:n]


if __name__ == "__main__":
    loader = Loader("people.csv")
    loader.load_csv()
    print(len(loader.records), "records,", loader.errors, "errors")
    for city, recs in loader.by_city().items():
        print(city, round(loader.average(city), 2), [r.name for r in recs])
    print("top:", [r.name for r in loader.top()])
```
````

### llm/C1 · 400 token

```text
用中文详细讲解 TCP 三次握手和四次挥手的全过程。
```

### sf/C1 · 256 token

```text
Write a detailed technical essay of at least 1500 words explaining how transformer language models generate text: tokenization, attention, the KV cache, sampling and speculative decoding.
```

## 中文多流 · llm

| 题号 | 每路 400 token · `llm.prompts` |
| ---: | --- |
| 01 | 用中文详细讲解 TCP 三次握手和四次挥手的全过程。 |
| 02 | 写一篇介绍 Python 异步编程 (asyncio) 的长文, 带代码示例。 |
| 03 | 详细解释 B+ 树索引的结构, 以及数据库为什么选用它。 |
| 04 | 写一个带详细注释的 Python LRU 缓存实现, 并逐段说明。 |
| 05 | 用中文讲解 Git 的 rebase 与 merge 的区别, 并举例说明。 |
| 06 | 详细介绍 HTTP/2 相比 HTTP/1.1 的改进, 逐条展开。 |
| 07 | 写一篇讲解快速排序及其各种优化的长文。 |
| 08 | 详细说明操作系统中进程与线程的区别以及调度方式。 |
| 09 | 用中文详细解释操作系统中的虚拟内存、缺页中断与页面置换算法。 |
| 10 | 逐步说明编译器如何将一段 C 代码转换为机器指令，并举例演示。 |
| 11 | 介绍数据库事务的隔离级别，逐一举例说明各自解决的并发问题。 |
| 12 | 用带注释的 Python 代码实现生产者消费者队列，详细解释线程同步。 |
| 13 | 讲解 DNS 递归解析、权威应答与缓存过期的全过程。 |
| 14 | 用具体案例说明分布式存储如何实现复制、分片和故障恢复。 |
| 15 | 用代码展示如何遍历一棵二叉树，并对比各种遍历算法的复杂度。 |
| 16 | 写一篇关于图像压缩原理的技术文章，详细介绍 JPEG 的各个阶段。 |

## 英文及中英混合多流 · sf

| 题号 | 每路 256 token · `sf.prompts` |
| ---: | --- |
| 01 | Write a detailed technical essay of at least 1500 words explaining how transformer language models generate text: tokenization, attention, the KV cache, sampling and speculative decoding. |
| 02 | 请写一篇不少于两千字的文章，分章节详细论述中国古代四大发明的起源、传播以及对世界文明的影响。 |
| 03 | Write a complete, production-quality Python module implementing an LRU cache with TTL expiry, thread safety and statistics, with full docstrings, type hints and a pytest test suite. |
| 04 | Explain the history of the Roman Empire from the founding of the city to the fall of Constantinople in great detail, period by period. |
| 05 | 用中文详细讲解快速排序、归并排序和堆排序的原理、时间与空间复杂度、稳定性和适用场景，并为每种算法给出带注释的 C++ 实现。 |
| 06 | Write a long short story of about 2000 words about an engineer who builds a lighthouse on Mars. |
| 07 | Write a comprehensive step-by-step guide to running a production Kubernetes cluster: networking, storage, security, observability and upgrades, explaining the reasoning behind every step. |
| 08 | 请详细规划一次从成都到拉萨的十天自驾旅行，包括每天的路线、里程、景点、住宿建议、高原反应的预防和车辆准备。 |
| 09 | Describe the design of an incremental compiler, including dependency tracking and invalidation. |
| 10 | Write a complete Python CSV parser with quoted fields, multiline values and a suite of unit tests. |
| 11 | Explain how a database handles a transaction from submission to durable storage and crash recovery. |
| 12 | Give a detailed history of the development of mechanical clocks and their use in navigation. |
| 13 | Explain how a radio telescope array reconstructs an image, with examples for each processing stage. |
| 14 | Write an extended scene about two scientists mapping an underground river for the first time. |
| 15 | Design an in-memory search index in Rust and explain indexing, ranking and incremental updates. |
| 16 | Compare the algorithms used by modern video encoders, illustrating each with a detailed example. |

## 固定长文 · portable

[长文 JSON 的 `docs` 对象](../tests/golden/qwen4_bench_docs.json)保存原始切片。整段保留所有空行和首尾字符。7.5K、29.3K 是切片标签，实际输入长度包含会话标记、问题和聊天模板，以响应中的 `usage.prompt_tokens` 为准。

| 语料键 | 计划中的批次 | 消息顺序 |
| --- | --- | --- |
| `7500@0` | `sf/7500@0` | 冷读 Q1 → 换问 Q2 |
| `29300@30000` | `sf/29300@30000` | 冷读 Q1 → 换问 Q2 |
| `29300@400000` | `sf/cache` | 冷读 Q3 → 同问 Q3 → 换问 Q4 → 换问 Q5 → 在 Q3 后追问 |

| 题号 | `documents.questions` 完整原文 |
| ---: | --- |
| Q1 | Summarize the document above in detail, section by section. |
| Q2 | List every command-line option mentioned in the document above and explain what each one does. |
| Q3 | What are the main design trade-offs discussed in the document above? Answer at length. |
| Q4 | Write a FAQ with twenty questions and answers based on the document above. |
| Q5 | Explain the document above to a new engineer joining the team, with examples. |

单条用户消息按 `[document {tag} {key}]\n{text}\n\n{question}` 拼接。`text` 取 `docs[key]`，`\n` 表示一个 LF。重放时用户消息不变，生成上限从 256 改为 32。多轮追问的第一条消息是包含原文和 Q3 的完整用户消息，随后追加以下两条固定消息。两台机器始终使用相同的模拟助手回答。

| 角色 | 完整原文 |
| --- | --- |
| `assistant` | The trade-offs involve speed, memory and portability. |
| `user` | Thanks. Now give three concrete examples. |

## 约 128K · long128

将 `7500@0`、`29300@30000`、`61300@147200`、`29300@400000` 的原文按此顺序用两个 LF 相连，得到 `text`。用户消息为 `[session {nonce}]\n{text}\n\n{question}`。对数组 `[tag,"long128"]` 进行紧凑 JSON 序列化（UTF-8，不转义非 ASCII 字符，不插入空格），取 SHA-256 小写十六进制结果的前 16 个字符作为 `nonce`。M5 Max 归档中三次均为 127,514 个输入 token。

| 顺序 | `long128.questions` 完整原文 |
| --- | --- |
| 冷读、同问重放 | Explain the build and deployment options in these documents in at least 200 words. |
| 换问 | Describe how the documents address performance tuning and portability in at least 200 words. |

## 跨机核对请求计划

`portable` 共 23 批、45 个请求，保留归档 `core` 的前 23 批。归档另有四个 `llm/8000`、`llm/32000` 冷读与重放请求，依赖测评机的 Python 标准库源码。跨版本比较请在两边都选择 `portable`。

运行下面的命令可以离线复核计划，无需启动模型。将 `portable` 替换为 `c16` 或 `long128` 即可检查其他套件。

```bash
python3 -B bench/paired_m5.py plan --tag m5-1227-1448 --suite portable
```

| 套件 | 批数 / 请求数 | 上述 tag 对应的 `plan_sha256` |
| --- | ---: | --- |
| `portable` | 23 / 45 | `f97eebd8a466fd06e7b3e5969dda5a238c4b963e83a9f83dc21017c1c73631ef` |
| `c16` | 2 / 32 | `7f0eee555f5b6a101375ec7e135e2f7c5ba5ed4f773c7a494c0793d65c6522ee` |
| `long128` | 3 / 3 | `089d797e06f64a6baac9df591419d7039f24e637c7309cfb638c6ea235b869ac` |

实测时为每轮配对选择一个新 tag，两端保持一致。tag 会改变长文的会话前缀。计划哈希涵盖有序批次和每条请求的字段，排除本机模型别名。模型权重、分词器、聊天模板与服务端对采样参数的支持仍需单独核对。
