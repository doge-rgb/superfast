#!/usr/bin/env python3
"""Validate completed runs, archive raw JSON and compute the M5 comparison tables."""
import argparse
import json
from pathlib import Path
import platform
import re
import subprocess
import sys

import paired_m5 as client

PAIRS = {
    "A": ("omlx0", "none"),
    "B": ("omlx1", "mtp"),
    "C": ("omlx1", "tree"),
    "long128": ("omlx128", "tree128"),
    "strict_none_mtp": ("none", "mtp"),
    "strict_none_tree": ("none", "tree"),
    "strict_mtp_tree": ("mtp", "tree"),
    "strict_omlx0_omlx1": ("omlx0", "omlx1"),
}
RUNS = ("omlx0", "none", "omlx1", "mtp", "tree", "c16", "omlx128", "tree128")
TIMERS = ("ple_host_gather_us", "ple_wait_before_commit_us", "ple_rows",
          "ple_prefetched_rows", "total_prefill_gpu_ms", "total_decode_gpu_ms",
          "total_draft_gpu_ms", "prefill_tokens_total", "cached_prefix_tokens_total",
          "draft_accepted_total", "mtp_accepted_total", "dflash_accepted_total",
          "sam_accepted_total", "copy_accepted_total", *client.COUNTERS)


def compact(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"


def delta(first, last):
    return {k: last[k] - first[k] for k in TIMERS}


def cache_evidence(path, mtp):
    # Retain only aggregate evidence, never local paths, log lines or request IDs.
    log = path.read_text(errors="replace")
    scan = re.search(r"SSD cache scan complete: scanned=(\d+), indexed=(\d+), errors=(\d+)", log)
    if not scan or tuple(map(int, scan.groups())) != (0, 0, 0):
        raise ValueError(f"{path}: no clean SSD cache scan")
    if ("Lightning MTP enabled" in log) != mtp or not re.search(r"PLE mode for .+: mmap", log):
        raise ValueError(f"{path}: unexpected model settings")
    return dict(scan_files=0, scan_indexed=0, scan_errors=0, ple_mode="mmap", lightning_mtp=mtp,
                mtp_batch_park_events=log.count("Lightning MTP batch parked:"),
                mtp_copy_events=len(re.findall(r"MTP\[\d+\] finish=.*? copy=\d+/\d+", log)))


def one_run(key, data, resources):
    client.validate(data)
    sf = resources["engine"] == "sf"
    if (resources.get("exit") != 0 or resources["name"] != key or data["smoke"]
            or resources["mode"] != data["strategy"] or resources["tag"] != data["tag"]
            or resources["suite"] != data["suite"] or sf != bool(client.check_metrics(data))):
        raise ValueError(f"{key}: mismatched or incomplete run")
    s = resources["samples"]
    swap = [v["swap_mib"] for v in s]
    summary = dict(engine=resources["engine"], strategy=data["strategy"], suite=data["suite"],
                   started_utc=resources["started_utc"], plan_sha256=data["plan_sha256"],
                   health_s=resources["health_s"], peak_rss_bytes=max(v["rss"] for v in s),
                   peak_footprint_bytes=max(v["footprint"] for v in s),
                   swap_mib=dict(first=swap[0], min=min(swap), max=max(swap), last=swap[-1]),
                   pageins=s[-1]["pageins"] - s[0]["pageins"],
                   completion_tokens=client.total_usage(data), median_decode_tps=data["median_decode_tps"])
    if sf:
        prev, after = data["metrics_before"], data["metrics_after"]
        summary["counters"] = delta(prev, after)
        summary.update({k: after[k] for k in ("max_verify_rows", "max_verify_slots", "metal_allocated_bytes",
                                             "metal_current_allocated_bytes", "kv_pool_bytes", "scratch_bytes")})
    else:
        pre, post = resources["before"], resources["after"]
        observed = {k: post[k] - pre[k] for k in ("total_requests", "total_completion_tokens", "total_cached_tokens")}
        rows = [r for b in data["batches"].values() for r in b["requests"]]
        if (observed["total_requests"] != len(rows)
                or observed["total_completion_tokens"] != client.total_usage(data)):
            raise ValueError(f"{key}: server and client counts differ: {observed}")
        summary["counters"] = observed
        summary.update(omlx_status_model_memory_used=resources["after"].get("model_memory_used"),
                       isolated_cache_files=resources["isolated_cache_files"])
    batches = summary["batches"] = {}
    for name, b in data["batches"].items():
        rows = b["requests"]
        item = batches[name] = {k: b[k] for k in ("wall_tps", "sum_decode_tps", "median_ttft_s", "p95_ttft_s")}
        item.update({k: [r[k] for r in rows] for k in ("prompt_tokens", "cached_tokens", "completion_tokens")})
        if name.endswith("/cold") and rows[0]["cached_tokens"] is not None:
            item["uncached_tokens_per_ttft_s"] = (rows[0]["prompt_tokens"] - rows[0]["cached_tokens"]) / b["median_ttft_s"]
        if sf and "metrics_after" in b:
            item["counters"] = delta(prev, b["metrics_after"])
            prev = b["metrics_after"]
    return summary


def compare(root, name):
    left, right = PAIRS[name]
    cmd = [sys.executable, client.__file__, "compare", root / (left + ".json"),
           root / (right + ".json"), "--strict-cache"]
    if name not in ("A", "B"):
        cmd.append("--cross-mode")
    if name.startswith("strict_"):
        cmd.append("--strict-output")
    result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    # A cache miss or strict mismatch invalidates that batch. Preserve the others.
    if result.returncode not in (0, 1) or not result.stdout:
        raise RuntimeError(f"{name}: could not validate the request plan")
    report = json.loads(result.stdout)
    report.update(baseline=left, candidate=right, strict_cache=True, exit_code=result.returncode)
    n = sum(b["comparable"] for b in report["batches"].values())
    print(f"{name}: {n}/{len(report['batches'])} comparable batches, "
          f"{report['exact_output_matches']}/{report['total_requests']} identical outputs")
    for msg in report["errors"] + report["warnings"]:
        print("  ", msg)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="Output directory of run_m5_matrix.py")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = p.parse_args()
    archive = args.out / "m5_max_128g"
    entries, runs, tags = {}, {}, set()
    evidence = "omlx_cache_checks.json"
    checks = {}
    if (args.source / evidence).exists():
        checks = json.loads((args.source / evidence).read_bytes())
    for key in RUNS:
        main_file, aux = key + ".json", key + ".resources.json"
        for f in (main_file, aux):
            entries[f] = json.loads((args.source / f).read_bytes())
        tags.add(entries[main_file]["tag"])
        runs[key] = one_run(key, entries[main_file], entries[aux])
        if runs[key]["engine"] == "omlx":
            log = args.source / (key + ".server.log")
            if log.exists():
                checks[key] = cache_evidence(log, runs[key]["strategy"] == "mtp")
            runs[key]["cache_checks"] = checks[key]
    entries[evidence] = checks
    if len(tags) != 1:
        raise ValueError("Mixed tags")
    pairs = {name: compare(args.source, name) for name in PAIRS}
    summary = dict(tag=tags.pop(), validation_python=platform.python_version(), runs=runs, comparisons=pairs)
    args.out.mkdir(parents=True, exist_ok=True)
    archive.mkdir(exist_ok=True)
    for name, raw in entries.items():
        (archive / name).write_text(compact(raw))
    (args.out / "m5_max_128g_paired_summary.json").write_text(compact(summary))


if __name__ == "__main__":
    main()
