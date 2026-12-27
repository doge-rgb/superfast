#!/usr/bin/env python3
"""Offline three-way comparison of matched DFlash2 runs on M5 Max and RTX Spark."""
import argparse
import json
import math
import subprocess
from pathlib import Path
from statistics import median

import paired_m5 as client
from summarize_m5 import delta


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bench/results"
SPARK = "bench/results/m5_horizontal"
TAG = "m5-1227-1448"
MODE = "dflash2-tree"
SUITES = {"portable": ("tree", 23, 45), "c16": ("c16", 2, 32), "long128": ("tree128", 3, 3)}
PAIRS = (("q8", "bf16"), ("spark", "q8"), ("spark", "bf16"))
MATCHES = ("request_sha256", "messages_sha256", "prompt_tokens")


def validate_run(run, suite, platform, groups):
    # The original BF16 core run ends with four host-dependent Python-source batches.
    # Check its full plan digest but compare only the portable prefix to the fixture.
    core = platform == "bf16" and suite == "portable"
    batches = run["batches"]
    plan = [[k, [r["request_sha256"] for r in b["requests"]]] for k, b in batches.items()]
    if (run["version"] != 1 or run["tag"] != TAG or run["strategy"] != MODE or run["smoke"]
            or run["suite"] != ("core" if core else suite) or run["plan_sha256"] != client.digest(plan)
            or len(batches) != len(groups) + (4 if core else 0)
            or plan[:len(groups)] != client.manifest(groups)):
        raise ValueError(f"{platform}/{suite}: unexpected metadata or request plan")
    for key, requests in groups.items():
        b = batches[key]
        rows = b["requests"]
        for i, (req, r) in enumerate(zip(requests, rows)):
            if (r["messages_sha256"] != client.digest(req["messages"])
                    or r["output_sha256"] != client.digest(r["output"]) or not any(r["output"].values())
                    or r["finish_reason"] not in ("stop", "length")
                    or (key.startswith("sf/code/") and r["finish_reason"] != "stop")
                    or not 0 < r["completion_tokens"] <= req["max_tokens"]
                    or (req["ignore_eos"] and r["completion_tokens"] != req["max_tokens"])
                    or not 0 <= r["cached_tokens"] <= r["prompt_tokens"] or r["prompt_tokens"] <= 0
                    or not 0 < r["ttft_s"] <= r["e2e_s"] <= b["wall_s"] < math.inf
                    or not 0 < r["decode_tps"] < math.inf):
                raise ValueError(f"{platform}/{key}[{i}]: invalid request, response or timing")
        if (b["median_ttft_s"] != median(r["ttft_s"] for r in rows)
                or not math.isclose(b["wall_tps"], sum(r["completion_tokens"] for r in rows) / b["wall_s"])
                or not math.isclose(b["sum_decode_tps"], sum(r["decode_tps"] for r in rows))):
            raise ValueError(f"{platform}/{key}: inconsistent batch statistics")


def match(suite, runs, groups):
    for platform, run in runs.items():
        validate_run(run, suite, platform, groups)
    exact = {f"{a}_vs_{b}": 0 for a, b in PAIRS}
    count = 0
    for key, requests in groups.items():
        for i in range(len(requests)):
            rows = {p: run["batches"][key]["requests"][i] for p, run in runs.items()}
            for field in MATCHES:
                if len({r[field] for r in rows.values()}) != 1:
                    raise ValueError(f"{key}[{i}]: three-way {field} mismatch")
            for a, b in PAIRS:
                exact[f"{a}_vs_{b}"] += rows[a]["output_sha256"] == rows[b]["output_sha256"]
            count += 1
    if (len(groups), count) != SUITES[suite][1:]:
        raise ValueError(f"{suite}: wrong fixture dimensions")
    return dict(batches=len(groups), requests=count, plan_sha256=client.digest(client.manifest(groups)),
                exact_output_matches=exact, **{field + "_matches": count for field in MATCHES})


def mac_resources(path, run, platform):
    log = json.loads(path.read_bytes())
    s = log["samples"]
    intervals = [b["t"] - a["t"] for a, b in zip(s, s[1:])]
    if (log["exit"] != 0 or log["tag"] != TAG or log["engine"] != "sf" or log["mode"] != MODE
            or log["suite"] != run["suite"] or path.name != log["name"] + ".resources.json"
            or not 0 < log["health_s"] < log["elapsed_s"] < math.inf or not intervals or min(intervals) < 0
            or log["elapsed_s"] < log["health_s"] + sum(b["wall_s"] for b in run["batches"].values())
            or not 0 <= s[0]["t"] < s[-1]["t"] <= log["elapsed_s"]
            or min(max(v[k] for v in s) for k in ("rss", "footprint")) <= 0):
        raise ValueError(f"{path}: invalid resources or incomplete run")
    client.check_metrics(run)
    before, after = run["metrics_before"], run["metrics_after"]
    for key, m in (("before", before), ("after", after)):
        if (m["kv_total_pages"] * 64 != 524288 or m["metal_allocated_bytes"] <= 0
                or any(m[k] != log[key][k] for k in ("metal_allocated_bytes", "emitted_tokens_total"))):
            raise ValueError(f"{path}: {key} metrics disagree")
    counters = delta(before, after)
    for key in ("draft_proposed_total", "radix_cache_hits", "radix_cache_misses"):
        counters[key] = after[key] - before[key]
    if (before["emitted_tokens_total"] or min(counters.values()) < 0
            or after.get("quant_affine", False) != (platform == "q8")
            or bool(after["ll12_routed_bytes"]) != (platform == "bf16")
            or counters["draft_accepted_total"] > counters["draft_proposed_total"]):
        raise ValueError(f"{path}: unexpected token, routing or draft counters")
    swap = [v["swap_mib"] for v in s]
    fields = ("metal_allocated_bytes", "metal_current_allocated_bytes", "kv_pool_bytes", "scratch_bytes",
              "ll12_routed_bytes", "max_verify_rows", "max_verify_slots")
    if platform == "q8":
        fields += ("quant_affine", "model_bytes_mapped")
    return dict(source=log["name"], suite=log["suite"], started_utc=log["started_utc"],
                health_s=log["health_s"], elapsed_s=log["elapsed_s"], samples=len(s),
                median_sample_interval_s=median(intervals), max_sample_interval_s=max(intervals),
                kv_capacity_tokens=after["kv_total_pages"] * 64,
                metal_gib=after["metal_allocated_bytes"] / 2**30, peak_rss_gib=max(v["rss"] for v in s) / 2**30,
                peak_footprint_gib=max(v["footprint"] for v in s) / 2**30,
                pageins=s[-1]["pageins"] - s[0]["pageins"],
                swap_mib=dict(first=swap[0], last=swap[-1], min=min(swap), max=max(swap)),
                counters=counters, **{k: after[k] for k in fields})


def rates(batches):
    # Match the published Spark convention: first TTFT and median rates across repeats.
    return dict(ttft_ms=batches[0]["median_ttft_s"] * 1000,
                e2e_tps=median(b["wall_tps"] for b in batches),
                decode_tps=median(b["sum_decode_tps"] for b in batches),
                completion_tokens=[[r["completion_tokens"] for r in b["requests"]] for b in batches])


def context(key, batch):
    r, = batch["requests"]
    cold = key.endswith("/cold")
    if (cold and r["cached_tokens"]) or (not cold and 2 * r["cached_tokens"] < r["prompt_tokens"]):
        raise ValueError(f"{key}: unexpected prefix-cache state")
    data = dict(ttft_ms=1000 * r["ttft_s"], cached_tokens=r["cached_tokens"], prompt_tokens=r["prompt_tokens"])
    if cold:
        data["prefill_tps"] = r["prompt_tokens"] / r["ttft_s"]
    return data


def compare(key, archived, row):
    for name, platform in (("blackwell", "spark"), ("tree", "bf16")):
        for field, value in archived[name].items():
            if row[platform][field] != value:
                raise ValueError(f"{key}/{platform}: {field} disagrees with Spark archive")
    row["speedup"] = {}
    for a, b in PAIRS:
        ratios = row["speedup"][f"{a}_vs_{b}"] = {}
        for k in ("health_s", "ttft_ms", "e2e_tps", "decode_tps", "prefill_tps"):
            if k in row[a]:
                x, y = row[a][k], row[b][k]
                ratios[k] = x / y if k.endswith("_tps") else y / x
    return row


def summarize(q8, bf16, blackwell):
    def git(*args):
        return subprocess.check_output(["git", "-C", blackwell, *args])

    commit = git("rev-parse", "origin/main").decode().strip()

    def spark(file):
        return json.loads(git("show", f"{commit}:{SPARK}/{file}.json"))

    archive = spark("summary_vs_m5_max_128g")
    spark_log = spark("blackwell-resources")
    if archive["tag"] != TAG or spark_log["tag"] != TAG:
        raise ValueError("Unexpected Spark tag")
    checks, resources, batches = {}, {}, {"q8": {}, "bf16": {}, "spark": {}}
    for suite, (ref, _, _) in SUITES.items():
        paths = {"q8": q8 / ("q8_" + suite), "bf16": bf16 / ref}
        runs = {p: json.loads(path.with_suffix(".json").read_bytes()) for p, path in paths.items()}
        runs["spark"] = spark("blackwell-" + suite)
        groups = client.workloads(TAG, [], False, suite)
        checks[suite] = match(suite, runs, groups)
        for p, run in runs.items():
            batches[p].update({k: run["batches"][k] for k in groups})
        row = {p: mac_resources(path.with_suffix(".resources.json"), runs[p], p) for p, path in paths.items()}
        if suite == "portable":
            capacity = json.loads((bf16.parent / "m5_max_128g_1m_capacity.json").read_bytes())
            row["bf16"]["metal_1m_gib"] = capacity["metrics"][MODE]["metal_allocated_bytes"] / 2**30
        source = archive["resources"][suite]
        stats = spark_log[suite]
        if not stats["loaded"] or stats["health_s"] <= 0 or stats["samples"] <= 0:
            raise ValueError(f"{suite}: invalid Spark resource snapshot")
        row["spark"] = {k: stats[k] for k in ("health_s", "peak_rss_gib", "peak_gpu_gib", "peak_uma_delta_gib",
                                              "samples", "max_running", "kv_capacity_tokens")}
        resources[suite] = compare(suite, source, row)
    counts = ("batches", "requests", *(f + "_matches" for f in MATCHES))
    total = {k: sum(row[k] for row in checks.values()) for k in counts}
    total["exact_output_matches"] = {k: sum(row["exact_output_matches"][k] for row in checks.values())
                                     for k in checks["portable"]["exact_output_matches"]}
    tables = {}
    for section in ("single_stream", "concurrent", "long_context"):
        table = tables[section] = {}
        for key, source in archive[section].items():
            if section == "long_context":
                row = {p: context(key, b[key]) for p, b in batches.items()}
            else:
                keys = [k for k in batches["q8"] if k.startswith(f"sf/{key}/")] if key in ("story", "code") else [key]
                row = {p: rates([b[k] for k in keys]) for p, b in batches.items()}
            table[key] = compare(key, source, row)
    return dict(tag=TAG, strategy=MODE,
                sources=dict(q8="M5 Max AtomicChat MLX 8-bit G64 + BF16 KV", bf16="M5 Max Full BF16 LL12 + BF16 KV",
                             spark="RTX Spark N1X NVFP4 + INT8 KV", spark_model=spark_log["model"],
                             spark_commit=commit, spark_engine_commit=archive["blackwell_commit"],
                             spark_summary=f"https://github.com/doge-rgb/superfast-blackwell/blob/{commit}/"
                                           f"{SPARK}/summary_vs_m5_max_128g.json"),
                notes=["Story and Code use first TTFT and median E2E/decode. Concurrent decode sums stream rates.",
                       "A_vs_B > 1 favors A. Cold prefill = prompt tokens / TTFT.",
                       "BF16 portable uses the first 23 core batches. BF16 resource counters cover all 27.",
                       "Mac Metal allocations and Spark sampled GPU/UMA peaks use different accounting."],
                validation=dict(total=total, **checks), **tables, resources=resources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q8", type=Path, default=RESULTS / "m5_max_128g_q8")
    parser.add_argument("--bf16", type=Path, default=RESULTS / "m5_max_128g")
    parser.add_argument("--blackwell", type=Path, default=ROOT.parent / "superfast-blackwell")
    parser.add_argument("--out", type=Path, default=RESULTS / "m5_max_128g_q8_vs_bf16_vs_spark.json")
    args = parser.parse_args()
    result = summarize(args.q8, args.bf16, args.blackwell)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out, result["validation"]["total"])


if __name__ == "__main__":
    main()
