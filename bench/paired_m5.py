#!/usr/bin/env python3
"""Run a deterministic M5 comparison one already-running local server at a time.

  python3 bench/paired_m5.py plan --tag r01
  python3 bench/paired_m5.py run --tag r01 --strategy mtp --model MODEL_A \
      --base-url http://127.0.0.1:8000 --out build/a.json
  python3 bench/paired_m5.py run --tag r01 --strategy mtp --model MODEL_B \
      --base-url http://127.0.0.1:18080 --metrics --out build/b.json
  python3 bench/paired_m5.py compare build/a.json build/b.json

Use one fresh tag per pair, identical source weights and tokenizer, an idle
machine, the same Python installation and fresh server processes. Start and
stop them separately. Measure process startup, first model load and system
memory separately. This client never starts, stops or resets a server. The
strategy records the operator's launch flags. For this branch of superfast,
pass --metrics to verify the live mode, emitted token count and routed LL12
dispatches. Leave it off for oMLX. Use --cross-mode for a separate DFlash2
comparison. For a single 16-token probe pass --smoke to run or plan.
--suite c16 adds two standalone 16-request batches. --suite long128 runs
three single-request passes over the concatenated Qwen4 document fixtures.
Each run checkpoints completed batches to the sibling .partial.json file.

Short prompts are unchanged. Repeated short prompts can hit cache. Only long
documents receive a deterministic session prefix. --context sizes are estimates
for bench.py's stdlib corpus. Check actual prompt_tokens and KV capacity before
scaling up. TTFT ends at the first visible delta. Decode rate is an estimate
from first to last visible delta, sensitive to SSE batching. Wall throughput
includes all requests through [DONE]. Hashes cover complete visible text and
reasoning independently of chunk boundaries. They do not prove token-ID parity.
Compare reports generated-text differences separately from speed. For
same-engine checks use --cross-mode --strict-output. Missing cache telemetry
is reported as unknown and fails comparison with --strict-cache.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
from http.client import HTTPConnection
import json
import math
from pathlib import Path
import statistics
import sysconfig
import threading
import time
from urllib.parse import urlsplit


GOLDEN = Path(__file__).resolve().parents[1] / "tests/golden"
# Frozen bench.py inputs. The other checkout is never imported or modified.
PROMPTS = [
    "用中文详细讲解 TCP 三次握手和四次挥手的全过程。",
    "写一篇介绍 Python 异步编程 (asyncio) 的长文, 带代码示例。",
    "详细解释 B+ 树索引的结构, 以及数据库为什么选用它。",
    "写一个带详细注释的 Python LRU 缓存实现, 并逐段说明。",
    "用中文讲解 Git 的 rebase 与 merge 的区别, 并举例说明。",
    "详细介绍 HTTP/2 相比 HTTP/1.1 的改进, 逐条展开。",
    "写一篇讲解快速排序及其各种优化的长文。",
    "详细说明操作系统中进程与线程的区别以及调度方式。",
]
EXTRA_LLM = [
    "用中文详细解释操作系统中的虚拟内存、缺页中断与页面置换算法。",
    "逐步说明编译器如何将一段 C 代码转换为机器指令，并举例演示。",
    "介绍数据库事务的隔离级别，逐一举例说明各自解决的并发问题。",
    "用带注释的 Python 代码实现生产者消费者队列，详细解释线程同步。",
    "讲解 DNS 递归解析、权威应答与缓存过期的全过程。",
    "用具体案例说明分布式存储如何实现复制、分片和故障恢复。",
    "用代码展示如何遍历一棵二叉树，并对比各种遍历算法的复杂度。",
    "写一篇关于图像压缩原理的技术文章，详细介绍 JPEG 的各个阶段。",
]
EXTRA_SF = [
    "Describe the design of an incremental compiler, including dependency tracking and invalidation.",
    "Write a complete Python CSV parser with quoted fields, multiline values and a suite of unit tests.",
    "Explain how a database handles a transaction from submission to durable storage and crash recovery.",
    "Give a detailed history of the development of mechanical clocks and their use in navigation.",
    "Explain how a radio telescope array reconstructs an image, with examples for each processing stage.",
    "Write an extended scene about two scientists mapping an underground river for the first time.",
    "Design an in-memory search index in Rust and explain indexing, ranking and incremental updates.",
    "Compare the algorithms used by modern video encoders, illustrating each with a detailed example.",
]


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def filler(chars):
    root = Path(sysconfig.get_paths()["stdlib"])
    parts, size = [], 0
    for path in sorted(root.glob("*.py"), key=lambda p: (-p.stat().st_size, p.name)):
        text = path.read_text(encoding="utf-8", errors="replace")
        parts.append(f"# ==== {path.name} ====\n{text}")
        size += len(text)
        if size >= chars:
            return "\n".join(parts)[:chars]
    raise ValueError("Insufficient stdlib source for this --context size")


def user(text):
    return {"role": "user", "content": text}


def body(messages, limit, force=True):
    return dict(messages=messages, temperature=0, top_p=1, top_k=0, seed=42,
                ignore_eos=force, max_tokens=limit, stream=True,
                stream_options={"include_usage": True},
                chat_template_kwargs={"enable_thinking": False})


def workloads(tag, context, smoke, suite="core"):
    if smoke:
        return {"smoke": [body([user(PROMPTS[0])], 16)]}
    prompts = json.loads((GOLDEN / "http_prompts.json").read_text())
    if suite == "c16":
        return {"llm/C16": [body([user(t)], 400) for t in PROMPTS + EXTRA_LLM],
                "sf/C16": [body([user(t)], 256) for t in prompts["batch"] + EXTRA_SF]}
    docs = json.loads((GOLDEN / "qwen4_bench_docs.json").read_text())["docs"]
    if suite == "long128":
        # Fixed order, unique early nonce and identical bytes for both engines.
        keys = ("7500@0", "29300@30000", "61300@147200", "29300@400000")
        doc = f"[session {digest([tag, 'long128'])[:16]}]\n" + "\n\n".join(docs[k] for k in keys)
        q1 = "\n\nExplain the build and deployment options in these documents in at least 200 words."
        q2 = "\n\nDescribe how the documents address performance tuning and portability in at least 200 words."
        return {f"sf/128k/{state}": [body([user(doc + q)], 32)]
                for state, q in (("cold", q1), ("repeat", q1), ("reask", q2))}
    groups = {"warmup": [body([user("Say hi.")], 8, False)]}
    for name, count, limit in [("story", 3, 256), ("code", 2, 900)]:
        for i in range(count):
            groups[f"sf/{name}/{i + 1}"] = [body([user(prompts[name])], limit, name == "story")]
    for suite, texts, limit in [("llm", PROMPTS, 400), ("sf", prompts["batch"], 256)]:
        for n in (1, 2, 4, 8):
            groups[f"{suite}/C{n}"] = [body([user(t)], limit) for t in texts[:n]]

    def document(key):
        return f"[document {tag} {key}]\n{docs[key]}\n\n"

    questions = prompts["questions"]
    for key in ("7500@0", "29300@30000"):
        doc = document(key)
        groups[f"sf/{key}/cold"] = [body([user(doc + questions[0])], 256)]
        groups[f"sf/{key}/reask"] = [body([user(doc + questions[1])], 32)]
    doc = document("29300@400000")
    first = [user(doc + questions[2])]
    follow = first + [{"role": "assistant", "content": "The trade-offs involve speed, memory and portability."},
                      user("Thanks. Now give three concrete examples.")]
    for name, messages in (("cold", first), ("repeat", first), ("change_1", [user(doc + questions[3])]),
                           ("change_2", [user(doc + questions[4])]), ("follow_up", follow)):
        groups[f"sf/cache/{name}"] = [body(messages, 256 if name == "cold" else 32)]

    text = filler(int(max(context) * 3.6))
    for size in context:
        nonce = digest([tag, size])[:16]
        system = f"session {nonce}\n你是代码审阅助手。以下是参考源码:\n\n" + text[:int(size * 3.6)]
        messages = [{"role": "system", "content": system}, user("概括这些源码的用途, 然后逐个模块展开说明。")]
        for state in ("cold", "warm"):
            groups[f"llm/{size}/{state}"] = [body(messages, 200)]
    return groups


def manifest(groups):
    # Ordered, includes concurrency and every wire field except the local model alias.
    return [[name, [digest(req) for req in requests]] for name, requests in groups.items()]


def read_sse(response, start, request):
    first = last = usage = finish = None
    pieces = {"content": [], "reasoning_content": []}
    chunks = 0
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        now = time.perf_counter()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(event["error"])
        usage = event.get("usage") or usage
        for choice in event.get("choices") or []:
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            if any(delta.get(k) for k in pieces):
                first, last = first or now, now
                chunks += 1
                for k in pieces:
                    pieces[k].append(delta.get(k) or "")
    else:
        raise RuntimeError("Missing SSE [DONE]")
    if not first or finish not in ("length", "stop") or not usage:
        raise RuntimeError(f"Incomplete stream ({chunks=}, {finish=}, {usage=})")
    tokens, prompt = usage["completion_tokens"], usage["prompt_tokens"]
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if not 0 < tokens <= request["max_tokens"] or prompt <= 0 or (cached is not None and not 0 <= cached <= prompt):
        raise RuntimeError(f"Invalid usage {usage}")
    if request["ignore_eos"] and tokens != request["max_tokens"]:
        raise RuntimeError(f"Expected {request['max_tokens']} forced tokens, received {tokens}")
    output = {key: "".join(parts) for key, parts in pieces.items()}
    return dict(output=output, output_sha256=digest(output), finish_reason=finish,
                prompt_tokens=prompt, completion_tokens=tokens, cached_tokens=cached,
                chunks=chunks, ttft_s=first - start, e2e_s=now - start,
                decode_tps=(tokens - 1) / (last - first) if tokens > 1 and last > first else None)


def http(base, path, data=None, request=None):
    conn = HTTPConnection(base.hostname, base.port or 80, timeout=3600)
    try:
        start = time.perf_counter()
        conn.request("GET" if data is None else "POST", path, body=data,
                     headers={"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}: {response.read(500)!r}")
            return json.load(response) if data is None else read_sse(response, start, request)
    finally:
        conn.close()


def batch(base, model, requests):
    payloads = [encode(dict(req, model=model)) for req in requests]
    clock = []
    barrier = threading.Barrier(len(requests), action=lambda: clock.append(time.perf_counter()), timeout=60)

    def run(i):
        barrier.wait()
        return http(base, "/v1/chat/completions", payloads[i], requests[i])

    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        rows = list(pool.map(run, range(len(requests))))
        elapsed = time.perf_counter() - clock[0]
    for row, req in zip(rows, requests):
        row.update(request_sha256=digest(req), messages_sha256=digest(req["messages"]))
    total = sum(row["completion_tokens"] for row in rows)
    rates = [row["decode_tps"] for row in rows]
    ttfts = sorted(row["ttft_s"] for row in rows)
    return dict(requests=rows, wall_s=elapsed, wall_tps=total / elapsed,
                sum_decode_tps=sum(rates) if all(rates) else None,
                median_ttft_s=statistics.median(ttfts), p95_ttft_s=ttfts[math.ceil(len(ttfts) * .95) - 1])


def decode_medians(batches, comparison=None):
    out = {}
    for workload in ("story", "code"):
        names = [name for name in batches if name.startswith(f"sf/{workload}/")]
        if comparison and not all(comparison[name]["comparable"] for name in names):
            continue
        rates = [batches[name]["sum_decode_tps"] for name in names]
        if rates and all(rates):
            out[workload] = statistics.median(rates)
    return out


LL12 = ("ll12_direct_dispatches", "ll12_group_dispatches", "ll12_tiled_dispatches")
COUNTERS = (*LL12, "bf16_fallback_dispatches", "emitted_tokens_total")
BUSY = ("active_slots", "waiting_queue_len", "http_active_streams")


def check_snapshot(snapshot, mode):
    if any(type(snapshot.get(k)) is not int or snapshot[k] < 0 for k in COUNTERS + BUSY):
        raise ValueError("Expected superfast LL12 telemetry. Omit --metrics for oMLX.")
    if not snapshot.get("spec_mode") or (mode and snapshot["spec_mode"] != mode):
        raise ValueError(f"Expected --strategy {mode}, server reports {snapshot.get('spec_mode')}")
    if any(snapshot[k] for k in BUSY):
        raise ValueError("Server was busy at the measurement boundary")


def total_usage(result):
    # With no stop strings the engine and Rust assembler both count forced
    # EOS and exclude natural EOS and -1 sentinels, regardless of SSE grouping.
    return sum(r["completion_tokens"] for b in result["batches"].values() for r in b["requests"])


def check_metrics(result):
    if "metrics_before" not in result and "metrics_after" not in result:
        return None
    before, after = result["metrics_before"], result["metrics_after"]
    check_snapshot(before, result["strategy"])
    check_snapshot(after, before["spec_mode"])
    change = {key: after[key] - before[key] for key in COUNTERS}
    if min(change.values()) < 0 or change["emitted_tokens_total"] != total_usage(result):
        raise ValueError(f"Counter reset or unrelated traffic. Expected {total_usage(result)} tokens, got {change}")
    if change["bf16_fallback_dispatches"] or not sum(change[key] for key in LL12):
        raise ValueError(f"Expected only LL12 routed dispatches, got {change}")
    return change


def run(args, groups):
    base = urlsplit(args.base_url)
    if base.scheme != "http" or base.hostname not in {"127.0.0.1", "::1", "localhost"} or base.path.strip("/"):
        raise ValueError("Use a loopback HTTP base URL without /v1")
    partial = args.out.with_suffix(".partial.json")
    for path in (args.out, partial):
        if path.exists():
            raise FileExistsError(path)
    ids = [m["id"] for m in http(base, "/v1/models")["data"]]
    if args.model not in ids:
        raise ValueError(f"{args.model} missing from /v1/models: {ids}")
    result = dict(version=1, started_utc=datetime.now(timezone.utc).isoformat(),
                  tag=args.tag, suite=args.suite, smoke=args.smoke, context=args.context, strategy=args.strategy,
                  model=args.model, base_url=args.base_url, plan_sha256=digest(manifest(groups)), batches={})
    if args.metrics:
        result["metrics_before"] = http(base, "/metrics")
        check_snapshot(result["metrics_before"], args.strategy)
        result["strategy"] = result["metrics_before"]["spec_mode"]
    def sample():
        # The engine refreshes its snapshot on idle. [DONE] can arrive first.
        expected = result["metrics_before"]["emitted_tokens_total"] + total_usage(result)
        deadline = time.perf_counter() + 1.0
        while True:
            after = http(base, "/metrics")
            if after["emitted_tokens_total"] >= expected and not any(after[k] for k in BUSY):
                return after
            if time.perf_counter() >= deadline:
                return after
            time.sleep(.05)

    for name, requests in groups.items():
        result["batches"][name] = b = batch(base, args.model, requests)
        if args.metrics and args.suite in ("long128", "c16"):
            b["metrics_after"] = sample()
        tmp = partial.with_suffix(".tmp")
        with tmp.open("x") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
        tmp.replace(partial)
        hits = [r["cached_tokens"] for r in b["requests"]]
        print(f"{name}  wall {b['wall_tps']:.2f} tok/s  TTFT median {b['median_ttft_s']*1000:.2f} ms"
              f"  cached {hits}", flush=True)
    if args.metrics:
        result["metrics_after"] = sample()
    result["median_decode_tps"] = decode_medians(result["batches"])
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
    if args.metrics:
        print("Verified superfast counter deltas", check_metrics(result))
    partial.unlink()


def validate(result):
    groups = workloads(result["tag"], result["context"], result["smoke"], result.get("suite", "core"))
    plan = manifest(groups)
    batches = result["batches"]
    actual = [[name, [r["request_sha256"] for r in b["requests"]]] for name, b in batches.items()]
    if result["version"] != 1 or plan != actual or digest(plan) != result["plan_sha256"]:
        raise ValueError("Request count, ordering, source corpus or parameters changed")
    for name, requests in groups.items():
        for req, row in zip(requests, batches[name]["requests"]):
            if digest(row["output"]) != row["output_sha256"] or digest(req["messages"]) != row["messages_sha256"]:
                raise ValueError(f"{name} response or prompt hash mismatch")
    return groups


def common_prefix_chars(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))


def compare(args):
    a, b = [json.loads(path.read_text()) for path in (args.baseline, args.candidate)]
    groups = validate(a)
    validate(b)
    deltas = [check_metrics(result) for result in (a, b)]
    if any(a[k] != b[k] for k in ("tag", "smoke", "context", "plan_sha256")):
        raise ValueError("Unpaired workloads")
    modes = [a["strategy"], b["strategy"]]
    if not a["smoke"] and (None in modes or (modes[0] != modes[1] and not args.cross_mode)):
        raise ValueError("Declare both strategies. Different modes require --cross-mode")
    errors, warnings, rows = [], [], {}
    quality = []
    for name, left in a["batches"].items():
        right = b["batches"][name]
        state = name.rsplit("/", 1)[-1]
        warm = state in ("warm", "reask", "repeat", "replay", "follow_up") or state.startswith("change")
        err_count, warn_count = len(errors), len(warnings)
        cache = {"baseline": [], "candidate": []}
        pairs = []
        for i, (x, y) in enumerate(zip(left["requests"], right["requests"])):
            req = groups[name][i]
            match = x["output_sha256"] == y["output_sha256"]
            delta = y["completion_tokens"] - x["completion_tokens"]
            pairs.append(dict(
                exact_output_match=match,
                common_prefix_chars=common_prefix_chars(x["output"]["content"], y["output"]["content"]),
                completion_tokens=[x["completion_tokens"], y["completion_tokens"]],
                completion_tokens_delta=delta,
                finish_reason=[x["finish_reason"], y["finish_reason"]],
                ignore_eos=req["ignore_eos"],
            ))
            if x["prompt_tokens"] != y["prompt_tokens"]:
                errors.append(f"{name}[{i}] prompt_tokens mismatch")
            if args.strict_output and (not match or delta or x["finish_reason"] != y["finish_reason"]):
                errors.append(f"{name}[{i}] strict output mismatch")
            for side, row in (("baseline", x), ("candidate", y)):
                tokens, limit = row["completion_tokens"], req["max_tokens"]
                if not (0 < tokens <= limit) or (req["ignore_eos"] and tokens != limit):
                    errors.append(f"{name}[{i}] {side} invalid completion_tokens={tokens}")
                if row["finish_reason"] not in ("stop", "length") or not any(row["output"].values()):
                    errors.append(f"{name}[{i}] {side} empty or abnormal output")
                prompt = row["prompt_tokens"]
                hit = row["cached_tokens"]
                cache[side].append(hit / prompt if hit is not None and prompt > 0 else None)
                if prompt <= 0 or (hit is not None and not 0 <= hit <= prompt):
                    errors.append(f"{name}[{i}] {side} invalid prompt/cache counts")
                    continue
                if hit is None:
                    warnings.append(f"{name}[{i}] {side} cache unreported")
                elif ((state == "cold" and not (hit < 64 and 50 * hit < prompt))
                      or (warm and 2 * hit < prompt)):
                    errors.append(f"{name}[{i}] {side} unexpected cached_tokens={hit}")

        quality.extend(pairs)
        paired = len(errors) == err_count and (not args.strict_cache or len(warnings) == warn_count)
        row = rows[name] = dict(comparable=paired, cached_fraction=cache,
                                exact_output_match=all(p["exact_output_match"] for p in pairs),
                                quality=pairs)
        if paired:
            row["wall_speedup"] = right["wall_tps"] / left["wall_tps"]
            row["ttft_speedup"] = left["median_ttft_s"] / right["median_ttft_s"]
            if left["sum_decode_tps"] and right["sum_decode_tps"]:
                row["decode_speedup"] = right["sum_decode_tps"] / left["sum_decode_tps"]
    medians = [decode_medians(result["batches"], rows) for result in (a, b)]
    print(json.dumps(dict(strategies=modes, errors=errors, warnings=warnings,
                          strict_output=args.strict_output,
                          exact_output_matches=sum(p["exact_output_match"] for p in quality),
                          total_requests=len(quality),
                          superfast_counter_deltas=deltas, median_decode_tps=medians, batches=rows), indent=2))
    return int(bool(errors or (args.strict_cache and warnings)))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="action", required=True)
    check = sub.add_parser("compare")
    check.add_argument("baseline", type=Path)
    check.add_argument("candidate", type=Path)
    check.add_argument("--cross-mode", action="store_true")
    check.add_argument("--strict-cache", action="store_true", help="Fail on missing cache telemetry")
    check.add_argument("--strict-output", action="store_true",
                       help="Require identical text, reasoning, completion counts and finish reasons")
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--tag", required=True)
    options.add_argument("--suite", choices=["core", "c16", "long128"], default="core")
    options.add_argument("--context", type=int, nargs="+", default=[8000, 32000])
    options.add_argument("--smoke", action="store_true")
    sub.add_parser("plan", parents=[options])
    p = sub.add_parser("run", parents=[options])
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--strategy", choices=["none", "mtp", "dflash2-tree"])
    p.add_argument("--metrics", action="store_true", help="Check superfast LL12 counters and active strategy")
    p.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.action == "compare":
        return compare(args)
    if not args.tag.strip() or min(args.context) < 1 or len(set(args.context)) != len(args.context):
        cli.error("Supply a fresh tag and distinct positive --context sizes")
    if args.smoke and args.suite != "core":
        cli.error("--smoke only applies to the core suite")
    groups = workloads(args.tag, args.context, args.smoke, args.suite)
    if args.action == "plan":
        plan = manifest(groups)
        print(json.dumps(dict(plan_sha256=digest(plan), batches=plan), indent=2))
    else:
        if not args.smoke and not args.strategy:
            cli.error("Formal runs require --strategy")
        run(args, groups)


if __name__ == "__main__":
    raise SystemExit(main())
