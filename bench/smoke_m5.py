#!/usr/bin/env python3
"""Sequential local acceptance checks. Starts and stops only its own servers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import tool_smoke

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen4-35b-local"
MODES = ("none", "mtp", "dflash2-tree")


def metrics(base):
    with urlopen(base + "/metrics", timeout=10) as response:
        return json.load(response)


def ask(base, prompt, limit=32, stream=True, cache=True):
    t = time.monotonic()
    data = tool_smoke.post(base, "chat/completions", model=MODEL, temperature=0, max_tokens=limit,
                           chat_template_kwargs={"enable_thinking": False}, no_prefix_cache=not cache,
                           messages=[{"role": "user", "content": prompt}], stream=stream,
                           stream_options={"include_usage": True})
    if stream:
        choices = [c for item in data for c in item["choices"]]
        text = "".join(c["delta"].get("content") or "" for c in choices)
        usage = data[-1]["usage"]
    else:
        choices = data["choices"]
        text = choices[0]["message"]["content"]
        usage = data["usage"]
    stop = choices[-1]["finish_reason"]
    assert text and stop in ("length", "stop"), (text, stop)
    return dict(text=text, stop=stop, prompt=usage["prompt_tokens"], output=usage["completion_tokens"],
                cached=usage["prompt_tokens_details"]["cached_tokens"], ms=round(1000*(time.monotonic()-t), 1))


def cases(base, mode):
    result = {}
    def check(key, prompt, **kwargs):
        r = result[key] = ask(base, prompt, **kwargs)
        print(mode, key, r, flush=True)
        return r
    cold = check("arithmetic", "What is 13 + 29? Reply with only the number.", stream=False, cache=False)
    assert cold["text"].strip() == "42"
    check("sse", "List the first ten prime numbers in ascending order, separated by commas. No commentary.", limit=48)
    # A complete hit requires the final hidden state. A partial hit also
    # touches the document checkpoint before the changed question.
    doc = "Reference. " + "The order of the planets begins Mercury, Venus, Earth, Mars. " * 19
    q = doc + "\nList the first four planets in their original order. Reply with names only."
    first = check("prompt", q)
    hit = check("exact", q)
    assert first["cached"] == 0 and hit["cached"] == first["prompt"] and first["text"] == hit["text"]
    q2 = doc + "\nIn reverse order, list those four planets. Reply with names only."
    partial = check("partial", q2)
    assert 0 < partial["cached"] < partial["prompt"]
    ref = check("uncached", q2, cache=False)
    assert ref["cached"] == 0 and partial["text"] == ref["text"]
    result["prefix_metrics"] = metrics(base)
    if mode == "mtp":
        assert result["prefix_metrics"]["mtp_prefix_resumes"] >= 2
        assert result["prefix_metrics"]["mtp_prefix_fallbacks"] == 0
    long_prompt = "Memorize the codeword: jade. Padding:" + " red"*4160 + "\nWhat was the codeword? One word only."
    long = check("multi_chunk", long_prompt, limit=8, cache=False)
    assert long["prompt"] > 4096 and "jade" in long["text"].lower()
    tool_smoke.chat(base, MODEL)  # Validate tool argument schema and return a simulated result.
    result["tool_metrics"] = metrics(base)
    for n in (2, 4, 8):
        def concurrent(i):
            return ask(base, f"Batch item {i}. Count from 1 to 20. Comma separated, no other text.",
                       limit=16, cache=False)
        with ThreadPoolExecutor(n) as pool:
            jobs = [pool.submit(concurrent, i) for i in range(n)]
            out = [f.result() for f in jobs]
        # A speculative run may finish before the next telemetry sample.
        # Use the engine's actual batch high water mark in ascending C order.
        for _ in range(50):
            peak = metrics(base)["max_verify_slots"]
            if peak >= n:
                break
            time.sleep(.02)
        print(mode, "concurrent", n, "peak", peak, [a["text"] for a in out], flush=True)
        assert peak == n and all(a["output"] == 16 and a["text"] == "1, 2, 3, 4, 5, 6" for a in out)
        result[f"c{n}"] = out
    time.sleep(0.15)
    m = result["metrics"] = metrics(base)
    print(mode, json.dumps(m), flush=True)
    assert m["spec_mode"] == mode and m["bf16_fallback_dispatches"] == 0
    assert (m["ll12_direct_dispatches"] + m["ll12_group_dispatches"]) > 0 and m["ll12_tiled_dispatches"] > 0 and m["ple_rows"] > 4096
    assert m["ple_prefetched_rows"] > 0
    assert m["metal_current_allocated_bytes"] < 115448725504
    if mode == "mtp":
        assert m["mtp_proposed_total"] and m["mtp_accepted_total"]
    if mode == "dflash2-tree":
        assert m["dflash_accepted_total"]
    return result


def run(mode, port, pool, output):
    base = f"http://127.0.0.1:{port}"
    for test in (8000, port):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", test)) == 0:
                raise RuntimeError(f"Port {test} in use. Run one local engine at a time.")
    log = output / (mode + ".log")
    with log.open("w") as file:
        t = time.monotonic()
        proc = subprocess.Popen([ROOT/"scripts/serve-m5-qwen4.sh", mode], cwd=ROOT, stdout=file,
                                stderr=subprocess.STDOUT, env=dict(os.environ, PORT=str(port), KV_POOL_TOKENS=str(pool)))
        try:
            while proc.poll() is None and time.monotonic() - t < 180:
                try:
                    m = metrics(base)
                    break
                except OSError:
                    time.sleep(.05)
            else:
                raise RuntimeError(f"Startup failed. See {log}")
            startup = round(time.monotonic() - t, 3)
            print(mode, "ready", startup, m, flush=True)
            assert m["kv_total_pages"] * 64 == pool
            if pool == 524288:
                body = dict(model=MODEL, messages=[{"role": "user", "content": "Hi"}], max_tokens=pool)
                req = Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
                try:
                    with urlopen(req, timeout=5):
                        raise AssertionError("accepted an oversized request")
                except HTTPError as exc:
                    assert exc.code == 400 and b"physical KV pool" in exc.read()
            result = cases(base, mode)
            result.update(startup_seconds=startup, initial=m)
            (output / (mode + ".json")).write_text(json.dumps(result, indent=2, ensure_ascii=False))
            return result
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--pool", type=int, choices=[524288, 1048576], default=524288)
    parser.add_argument("--out", type=Path, default=ROOT/"build"/"smoke-m5")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [run(mode, args.port, args.pool, args.out) for mode in args.mode or MODES]
    for key in ("arithmetic", "sse", "prompt", "exact", "partial", "uncached", "multi_chunk"):
        assert len({(r[key]["text"], r[key]["output"], r[key]["stop"]) for r in runs}) == 1, key
    print("PASS", len(runs), "mode(s), matched greedy text, completion counts and finish reasons.")


if __name__ == "__main__":
    main()
