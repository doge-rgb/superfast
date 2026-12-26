#!/usr/bin/env python3
"""Measure four HTTP workloads on superfast.

A. Exact repeats and changed questions on 29.3k and 61.3k documents
B. A C++20 refactor with and without an OpenAI prediction hint
C. Concurrent generation of 256 tokens per request
D. A parallel code-editing swarm sharing a primed repository prefix

Use --launch to run an isolated 4-bit DFlash2 server on localhost.
See run_vs_omlx.py for comparisons with matching oMLX baseline workloads.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime as dt
import json
import statistics
import threading
import time
from pathlib import Path

from run_vs_omlx import (
    BENCH_DIR,
    DEFAULT_DOCS_JSON,
    DEFAULT_OMLX_BASELINE,
    RESULTS_DIR,
    THINK_OFF,
    add_server_arguments,
    report_path_label,
    server_endpoint,
    http_get_json,
    http_post_json,
    stream_chat_once,
)

CODE_TEMPLATE_200 = """```cpp
#include <cstdint>
#include <vector>
#include <string>

namespace storage_engine {

struct BlockCacheStats {
    uint64_t total_lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t evicted_blocks = 0;

    double hit_ratio() const noexcept {
        return total_lookups ? static_cast<double>(cache_hits) / static_cast<double>(total_lookups) : 0.0;
    }
};

class ShardedBlockCache {
public:
    explicit ShardedBlockCache(uint32_t num_shards, uint32_t capacity_per_shard)
        : num_shards_(num_shards), capacity_per_shard_(capacity_per_shard) {}

    bool lookup_entry(uint64_t block_key, std::string* out_payload) {
        ++stats_.total_lookups;
        if ((block_key % 7ULL) != 0ULL) {
            ++stats_.cache_hits;
            if (out_payload) *out_payload = "cached_block";
            return true;
        }
        ++stats_.cache_misses;
        return false;
    }

    void insert_entry(uint64_t block_key, const std::string& payload) {
        if (payload.empty()) return;
        if ((block_key % 31ULL) == 0ULL) {
            ++stats_.evicted_blocks;
        }
    }

    const BlockCacheStats& get_stats() const noexcept { return stats_; }

private:
    uint32_t num_shards_;
    uint32_t capacity_per_shard_;
    BlockCacheStats stats_;
};

} // namespace storage_engine
```"""


def bench_regime_a_radix(base: str, alias: str, docs: dict) -> dict:
    print("\n== [Regime A] Radix GDN+QSA Prefix-Cache Replay (29.3k & 61.3k) ==", flush=True)
    out = {}
    for key, label in (("29300@400000", "29.3k"), ("61300@147200", "61.3k")):
        raw_doc = docs[key]
        http_post_json(base, "/cache/reset", {})
        prefix = f"[repo-snapshot-{label}]\n{raw_doc}\n\n"
        initial = {
            "model": alias,
            "messages": [{"role": "user", "content": prefix + "Give a one-sentence overview."}],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            **THINK_OFF,
        }
        cold = stream_chat_once(base, initial)
        if cold["cached_tokens"] or not cold["prompt_tokens"]:
            raise RuntimeError(f"Expected a cold read for {label}: {cold}")
        repeats = {}
        for temperature in (0.0, 1.0):
            rows = []
            for seed in (42, 2026, 65537):
                body = {**initial, "temperature": temperature, "seed": seed, "max_tokens": 4}
                response = stream_chat_once(base, body)
                if not response["cached_tokens"] == response["prompt_tokens"] == cold["prompt_tokens"]:
                    raise RuntimeError(f"Expected full cache hit for {label} T={temperature} seed={seed}: {response}")
                rows.append({"seed": seed, **response})
            median_ms = statistics.median(row["ttft_s"] for row in rows) * 1000.0
            repeats[str(temperature)] = {
                "median_ttft_ms": round(median_ms, 3),
                "cached_tokens": cold["prompt_tokens"],
                "prompt_tokens": cold["prompt_tokens"],
                "runs": rows,
            }
            print(f"  {label} T={temperature}: 3/3 full hits, median TTFT {median_ms:.3f} ms", flush=True)

        warm_runs = []
        for q_idx in range(3):
            w = stream_chat_once(
                base,
                {
                    "model": alias,
                    "messages": [
                        {
                            "role": "user",
                            "content": prefix + f"Question #{q_idx + 1}: Name the primary module discussed.",
                        }
                    ],
                    "max_tokens": 16,
                    "temperature": 0.0,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    **THINK_OFF,
                },
            )
            warm_runs.append(w)

        median_run = sorted(warm_runs, key=lambda row: row["ttft_s"])[1]
        warm_ttft_ms = median_run["ttft_s"] * 1000.0
        ptoks = median_run["prompt_tokens"]
        cached = median_run["cached_tokens"]
        eff_tps = ptoks / (warm_ttft_ms / 1000.0) if warm_ttft_ms > 0 else 0.0
        out[label] = {
            "prompt_tokens": ptoks,
            "cached_tokens": cached,
            "cold_ttft_ms": round(cold["ttft_s"] * 1000.0, 2),
            "warm_median_ttft_ms": round(warm_ttft_ms, 2),
            "effective_prompt_tps": round(eff_tps, 1),
            "cold": cold,
            "exact_repeats": repeats,
            "changed_questions": warm_runs,
        }
        print(
            f"  {label} ({ptoks} tok, cached={cached}): cold {out[label]['cold_ttft_ms']} ms -> "
            f"median changed question {warm_ttft_ms:.2f} ms ({eff_tps:,.0f} effective tok/s)",
            flush=True,
        )
    return out


def bench_regime_b_code_copy(base: str, alias: str) -> dict:
    print("\n== [Regime B] Copy-Rich Code Edit + Baker Skeleton SAM + Predicted Outputs ==", flush=True)
    prompt = (
        "Rename `lookup_entry` to `find_block`, `insert_entry` to `put_block`, and `BlockCacheStats` "
        "to `ShardCacheMetrics` everywhere in this C++20 file. Output only the updated ```cpp block.\n\n"
        + CODE_TEMPLATE_200
    )
    http_post_json(base, "/cache/reset", {})
    unhinted = [
        stream_chat_once(
            base,
            {
                "model": alias,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "no_prefix_cache": True,
                **THINK_OFF,
            },
        )
        for _ in range(2)
    ]
    hinted = [
        stream_chat_once(
            base,
            {
                "model": alias,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 512,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "no_prefix_cache": True,
                "prediction": {"type": "content", "content": CODE_TEMPLATE_200},
                **THINK_OFF,
            },
        )
        for _ in range(2)
    ]
    u_med = statistics.median(r["decode_tps"] for r in unhinted if r.get("decode_tps"))
    h_med = statistics.median(r["decode_tps"] for r in hinted if r.get("decode_tps"))
    res = {
        "unhinted_median_tps": round(u_med, 2),
        "predicted_output_median_tps": round(h_med, 2),
        "hinted_over_unhinted": round(h_med / u_med, 3),
        "unhinted": unhinted,
        "hinted": hinted,
    }
    print(f"  unhinted={u_med:.2f} tok/s | predicted_output={h_med:.2f} tok/s", flush=True)
    return res


def run_parallel(count: int, worker) -> tuple[list[dict], float]:
    # Preserve simultaneous starts and propagate failed workers to the caller.
    barrier = threading.Barrier(count, timeout=60)

    def request(idx: int):
        barrier.wait()
        return worker(idx)

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=count) as pool:
        rows = list(pool.map(request, range(count)))
    elapsed = time.perf_counter() - start
    if any(not row.get("decode_tps") for row in rows):
        raise RuntimeError("Missing completion rate in parallel workload")
    return rows, elapsed


def bench_regime_c_batch64(base: str, alias: str, levels: list[int], max_tokens: int) -> dict:
    print(f"\n== [Regime C] Continuous Batching Sweep C={levels} ({max_tokens} tok/req) ==", flush=True)
    out = {}
    for n in levels:
        http_post_json(base, "/cache/reset", {})

        def worker(idx: int):
            return stream_chat_once(
                base,
                {
                    "model": alias,
                    "messages": [
                        {
                            "role": "user",
                            "content": f"[agent-{idx}] Write a detailed systems engineering analysis of GPU memory hierarchies and speculative verification trees.",
                        }
                    ],
                    "max_tokens": max_tokens,
                    "ignore_eos": True,
                    "no_prefix_cache": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    **THINK_OFF,
                },
            )

        good, wall_s = run_parallel(n, worker)
        sum_tps = sum(r["decode_tps"] for r in good)
        tot_toks = sum(r["completion_tokens"] for r in good)
        wall_tps = tot_toks / wall_s if wall_s > 0 else 0.0
        out[str(n)] = {
            "completed": len(good),
            "per_req_tps": round(sum_tps / len(good), 2) if good else 0.0,
            "sum_tps": round(sum_tps, 2),
            "wall_tps": round(wall_tps, 2),
            "wall_s": round(wall_s, 3),
            "completion_tokens": tot_toks,
        }
        print(f"  C={n:<2d}: sum {sum_tps:8.2f} tok/s (wall {wall_tps:8.2f} tok/s)", flush=True)
    return out


def bench_regime_d_agent_swarm(base: str, alias: str, docs: dict, swarm_size: int = 64) -> dict:
    print(f"\n== [Regime D] Compounded {swarm_size}-Agent Coding Swarm (Shared 29.3k Repo + Code Edits) ==", flush=True)
    doc_text = docs["29300@400000"]
    shared_system = (
        "You are an autonomous C++20/Python refactoring agent working on the following repository context:\n\n"
        + doc_text
        + "\n\n"
        + CODE_TEMPLATE_200
    )
    http_post_json(base, "/cache/reset", {})
    # Seed the shared repository snapshot in the Radix GDN+QSA cache once (just like an agent orchestrator)
    seed = stream_chat_once(
        base,
        {
            "model": alias,
            "messages": [
                {"role": "system", "content": shared_system},
                {"role": "user", "content": "Reply READY."},
            ],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            **THINK_OFF,
        },
    )

    def agent_worker(idx: int):
        return stream_chat_once(
            base,
            {
                "model": alias,
                "messages": [
                    {"role": "system", "content": shared_system},
                    {
                        "role": "user",
                        "content": (
                            f"Agent task #{idx}: Rename `lookup_entry` to `lookup_slot_{idx}` in `ShardedBlockCache` "
                            "and output only the updated ```cpp block."
                        ),
                    },
                ],
                "max_tokens": 320,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "prediction": {"type": "content", "content": CODE_TEMPLATE_200},
                **THINK_OFF,
            },
        )

    good, wall_s = run_parallel(swarm_size, agent_worker)
    total_prompt = sum(r["prompt_tokens"] for r in good)
    total_cached = sum(r["cached_tokens"] for r in good)
    total_cmpl = sum(r["completion_tokens"] for r in good)
    wall_cmpl_tps = total_cmpl / wall_s if wall_s > 0 else 0.0
    effective_total_tps = (total_prompt + total_cmpl) / wall_s if wall_s > 0 else 0.0

    res = {
        "agents": len(good),
        "wall_s": round(wall_s, 3),
        "total_prompt_tokens": total_prompt,
        "total_cached_tokens": total_cached,
        "total_completion_tokens": total_cmpl,
        "wall_completion_tps": round(wall_cmpl_tps, 2),
        "effective_system_tps": round(effective_total_tps, 1),
        "seed_request_excluded_from_wall": seed,
    }
    print(
        f"  {len(good)} agents finished in {wall_s:.2f}s | completion {wall_cmpl_tps:.1f} tok/s | "
        f"effective total {effective_total_tps:,.0f} tok/s",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_server_arguments(ap)
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS_JSON)
    ap.add_argument("--omlx-baseline", type=Path, default=DEFAULT_OMLX_BASELINE,
                    help="Reference archive for provenance only. No paired measurements for these workloads.")
    ap.add_argument("--concurrency", default="1,8,16,32,64")
    ap.add_argument("--batch-tokens", type=int, default=256)
    ap.add_argument("--swarm-agents", type=int, default=64)
    ap.add_argument("--report-out", type=Path, default=BENCH_DIR / "BENCHMARK_100X_REPORT.md")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    docs = json.loads(args.docs.read_text(encoding="utf-8"))["docs"]
    if not all(docs.get(key) for key in ("29300@400000", "61300@147200")):
        ap.error(f"Both 29.3k and 61.3k documents are required in {args.docs}")
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    if not levels or min(levels) < 1 or args.swarm_agents < 1 or args.batch_tokens < 1:
        ap.error("Concurrency, agent count and token counts must be positive")

    with server_endpoint(args, log_path=RESULTS_DIR / "superfast_serve_100x.log") as base:
        health = http_get_json(base, "/health")
        alias = http_get_json(base, "/v1/models")["data"][0]["id"]
        reg_a = bench_regime_a_radix(base, alias, docs)
        reg_b = bench_regime_b_code_copy(base, alias)
        reg_c = bench_regime_c_batch64(base, alias, levels, args.batch_tokens)
        reg_d = bench_regime_d_agent_swarm(base, alias, docs, args.swarm_agents)
        metrics = http_get_json(base, "/metrics")

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "base_url": base,
        "health": health,
        "docs": report_path_label(args.docs),
        "batch_tokens": args.batch_tokens,
        "unpaired_reference_archive": report_path_label(args.omlx_baseline),
        "regime_a_radix": reg_a,
        "regime_b_code_copy": reg_b,
        "regime_c_batch64": reg_c,
        "regime_d_agent_swarm": reg_d,
        "metrics": metrics,
    }
    json_out = RESULTS_DIR / "bench_100x_results.json"
    json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# superfast HTTP cache, code editing and batching measurements",
        "",
        f"Generated on {payload['generated_at']} with {health.get('engine')} "
        f"in {health.get('spec_mode')} mode using {health.get('max_slots')} slots.",
        "",
        "These workloads have no matching measurements in the oMLX 0.8.9 archive. "
        "See bench/run_vs_omlx.py for paired HTTP comparisons.",
        "",
        "## A. Full prompt replay and changed questions",
        "",
        "Each repeat TTFT is the median of three full cache hits with different seeds. "
        "Changed question TTFT is the median of three distinct questions.",
        "",
        "| Context | Cold TTFT (ms) | Full hits (tokens) | Repeat T=0 (ms) | Repeat T=1 (ms) | Changed TTFT (ms) | Changed cached / prompt |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in reg_a.items():
        reps = v["exact_repeats"]
        lines.append(
            f"| {k} | {v['cold_ttft_ms']} | {v['cold']['prompt_tokens']} | "
            f"{reps['0.0']['median_ttft_ms']} | {reps['1.0']['median_ttft_ms']} | "
            f"{v['warm_median_ttft_ms']} | {v['cached_tokens']} / {v['prompt_tokens']} |"
        )

    lines += [
        "",
        "## B. C++20 refactor with predicted outputs",
        "",
        f"Median decode speed over two runs per variant was **{reg_b['unhinted_median_tps']} tok/s** "
        f"without a hint and **{reg_b['predicted_output_median_tps']} tok/s** with a hint.",
        "",
        f"## C. Continuous batching with {args.batch_tokens} tokens per request",
        "",
        "| Concurrency | Completed | Per-stream tok/s | Sum tok/s | Wall tok/s |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in reg_c.items():
        lines.append(
            f"| {k} | {v['completed']} | {v['per_req_tps']} | {v['sum_tps']} | {v['wall_tps']} |"
        )

    lines += [
        "",
        f"## D. {reg_d['agents']} parallel coding agents sharing a 29.3k prefix",
        "",
        f"The parallel phase took **{reg_d['wall_s']} s** after a separate request primed the cache. "
        f"Agents reused {reg_d['total_cached_tokens']:,} of {reg_d['total_prompt_tokens']:,} prompt tokens "
        f"and generated {reg_d['total_completion_tokens']:,} completion tokens.",
        "",
        f"Completion throughput was **{reg_d['wall_completion_tps']} tok/s**. "
        f"Counting all prompt tokens, including cache hits, gives **{reg_d['effective_system_tps']:,.1f} tok/s**.",
        "",
    ]

    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"\nWrote {args.report_out} and {json_out}")


if __name__ == "__main__":
    main()
