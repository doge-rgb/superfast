#!/usr/bin/env python3
"""Measure one side of the paired BF16 benchmark against a running HTTP server."""

import argparse
import hashlib
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from run_vs_omlx import (DEFAULT_DOCS_JSON, GOLDEN_DIR, THINK_OFF, http_get_json,
                         speculation_delta, stream_chat_once)


def user(text):
    return {"role": "user", "content": text}


def digest(body):
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def benchmark(base, model, tag, extended, metrics=False, extra_code=False, cold_batch=None):
    ids = [m["id"] for m in http_get_json(base, "/v1/models")["data"]]
    if not ids or ids[0] != model:
        raise ValueError(f"Expected primary model {model}, received {ids[:1]}")
    prompts = json.loads((GOLDEN_DIR / "http_prompts.json").read_text())
    docs = json.loads(DEFAULT_DOCS_JSON.read_text())["docs"]
    started = time.perf_counter()
    results = dict(model=model, started_utc=datetime.now(timezone.utc).isoformat(), tag=tag,
                   prompts_sha256=digest(prompts), documents_sha256=digest(docs), batch={})

    def counters(before, total):
        delta = speculation_delta(before, http_get_json(base, "/metrics"))
        if delta["emitted_tokens_total"] != total:
            raise RuntimeError(f"Expected {total} emitted tokens on an idle server, got {delta}")
        return delta

    def request(messages, limit, ignore_eos=True, *, batched=False, **options):
        body = dict(messages=messages, stream=True, stream_options={"include_usage": True},
                    temperature=0, ignore_eos=ignore_eos, max_tokens=limit, **THINK_OFF, **options)
        before = http_get_json(base, "/metrics") if metrics and not batched else None
        row = stream_chat_once(base, dict(body, model=model))
        if before is not None:
            row["metrics"] = counters(before, row["completion_tokens"])
        if not row["decode_tps"] or not row["prompt_tokens"]:
            raise ValueError(f"Incomplete usage for {digest(body)}")
        if not row.pop("cache_reported"):
            row["cached_tokens"] = None
        row.pop("text_sample")
        row["e2e_tps"] = row["completion_tokens"] / row["e2e_s"]
        row["request_sha256"] = digest(body)  # Exclude only the server-specific model ID.
        return row

    def batch(n):
        barrier = threading.Barrier(n + 1, timeout=60)
        before = http_get_json(base, "/metrics") if metrics else None

        def run(i):
            text = prompts["batch"][i % len(prompts["batch"])]
            options = {"cache_salt": f"{tag}-batch-{n}-{i}"} if cold_batch else {}
            barrier.wait()
            return request([user(text)], 256, batched=True, **options)

        with ThreadPoolExecutor(max_workers=n) as pool:
            pending = [pool.submit(run, i) for i in range(n)]
            start = time.perf_counter()
            barrier.wait()
            rows = [f.result() for f in pending]
            wall = time.perf_counter() - start
        total = sum(r["completion_tokens"] for r in rows)
        if cold_batch and (total != n * 256 or any(r["cached_tokens"] != 0 for r in rows)):
            raise RuntimeError(f"Expected {n} cold requests with 256 completion tokens each")
        rate = sum(r["decode_tps"] for r in rows)
        results["batch"][str(n)] = dict(sum_tps=rate, wall_tps=total / wall,
                                        elapsed_s=wall, completion_tokens=total, requests=rows)
        if metrics:
            results["batch"][str(n)]["metrics"] = counters(before, total)
        print(f"C={n}  sum {rate:.2f}  wall {total / wall:.2f} tok/s  ({total} tokens)", flush=True)

    def document(key):
        return f"[document {tag} {key}]\n" + docs[key] + "\n\n"

    def read(messages):
        row = request(messages, 256)
        if row["cached_tokens"]:
            raise ValueError("Cold prompt already cached. Choose a fresh --tag for both servers.")
        row["prefill_tps"] = row["prompt_tokens"] / row["ttft_s"]
        return row

    request([user("Say hi.")], 8, False)
    if cold_batch:
        for n in cold_batch:
            batch(n)
        results["total_elapsed_s"] = time.perf_counter() - started
        return results
    for name, count, limit in [("story", 3, 256), ("code", 2, 900)]:
        if metrics:
            before = http_get_json(base, "/metrics")
        runs = [request([user(prompts[name])], limit, name == "story") for _ in range(count)]
        median = statistics.median(r["decode_tps"] for r in runs)
        results[name] = dict(median_tps=median, requests=runs)
        if metrics:
            delta = counters(before, sum(r["completion_tokens"] for r in runs))
            results[name]["metrics"] = delta
            print(f"{name} metrics", delta, flush=True)
        print(f"{name} median {median:.2f} tok/s", [r["completion_tokens"] for r in runs], flush=True)

    for n in (1, 2, 4, 8):
        batch(n)

    questions = prompts["questions"]
    results["context"] = {}
    for key in ("7500@0", "29300@30000"):
        doc = document(key)
        first = read([user(doc + questions[0])])
        again = request([user(doc + questions[1])], 32)
        results["context"][key.split("@")[0]] = dict(first=first, again=again)
        print(f"{key}  {first['prompt_tokens']} tokens  {first['prefill_tps']:.2f} tok/s", flush=True)

    doc = document("29300@400000")
    initial = [user(doc + questions[2])]
    # Freeze the transcript so divergence in generated text cannot change turn five.
    follow = initial + [{"role": "assistant", "content": "The trade-offs involve speed, memory and portability."},
                        user("Thanks. Now give three concrete examples.")]
    cache = results["cache"] = {}
    for name, messages in [("cold", initial), ("repeat", initial), ("change_1", [user(doc + questions[3])]),
                           ("change_2", [user(doc + questions[4])]), ("follow_up", follow)]:
        row = read(messages) if name == "cold" else request(messages, 32)
        cache[name] = row
        print(f"{name}  {row['ttft_s']*1000:.2f} ms  cached {row['cached_tokens']}/{row['prompt_tokens']}", flush=True)

    results["paired_elapsed_s"] = time.perf_counter() - started
    if extended:
        for n in (16, 32, 64):
            batch(n)
    if extra_code:
        from paired_c12 import cases
        # Python is also in the batch mix. Isolate its prefix for cold TTFT.
        for name in ("python", "refactor"):
            limit, ignore, texts = cases()[name]
            row = request([user(texts[0])], limit, ignore, cache_salt=f"{tag}-{name}")
            if row["cached_tokens"]:
                raise ValueError(f"Expected a cold {name} prompt")
            results[name] = row
            print(f"{name}  e2e {row['e2e_tps']:.2f}  decode {row['decode_tps']:.2f} tok/s", flush=True)
    results["total_elapsed_s"] = time.perf_counter() - started
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8004")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True, help="Fresh document tag shared by both servers")
    parser.add_argument("--extended", action="store_true", help="Also measure C=16,32,64 at the end")
    parser.add_argument("--metrics", action="store_true", help="Capture engine counters around individual requests and concurrent batches")
    parser.add_argument("--extra-code", action="store_true", help="Add cold Python and C++ refactor requests using cache_salt")
    parser.add_argument("--cold-batch", type=int, nargs="+", choices=range(1, 9),
                        help="Only run these concurrency levels, with independent cache salts")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = benchmark(args.base_url.rstrip("/"), args.model, args.tag, args.extended, args.metrics,
                       args.extra_code, args.cold_batch)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Completed in {result['total_elapsed_s']:.2f} s")
