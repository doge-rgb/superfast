#!/usr/bin/env python3
"""Run the unmodified smoke, spec_ab and bench.py HTTP+SSE workloads.

Compare against recorded oMLX 0.8.9 measurements where available. All raw
results and the generated HTTP report default to bench/results/. Use --launch
for an isolated localhost server on an ephemeral port.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import datetime as dt
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SUPERFAST_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = SUPERFAST_ROOT / "bench"
RESULTS_DIR = BENCH_DIR / "results"
GOLDEN_DIR = SUPERFAST_ROOT / "tests" / "golden"

DEFAULT_SERVE_BIN = SUPERFAST_ROOT / "bin" / "superfast-serve"
DEFAULT_LIB_PATH = SUPERFAST_ROOT / "build" / "libsuperfast.dylib"
DEFAULT_MODEL_4BIT = (
    SUPERFAST_ROOT / "models" / "qwen4-unbound-4bit-dflash2.sfpack"
    if (SUPERFAST_ROOT / "models" / "qwen4-unbound-4bit-dflash2.sfpack").exists()
    else SUPERFAST_ROOT / "models" / "Qwen4-35B-A3B-Unbound-MLX-4bit"
)
DEFAULT_DRAFTER = SUPERFAST_ROOT / "models" / "Qwen4-35B-A3B-Dflash2-Uncensored-Agent"
DEFAULT_DOCS_JSON = GOLDEN_DIR / "qwen4_bench_docs.json"
DEFAULT_GOLDEN_4BIT = GOLDEN_DIR / "golden_4bit_greedy.json"
DEFAULT_OMLX_BASELINE = GOLDEN_DIR / "omlx_baseline_results.json"
DEFAULT_REPORT_MD = RESULTS_DIR / "http_report.md"

LLM_BENCH_DIR = Path(os.environ.get("SF_BENCH_DIR", BENCH_DIR)).resolve()
SMOKE_PY = LLM_BENCH_DIR / "smoke.py"
SPEC_AB_PY = LLM_BENCH_DIR / "spec_ab.py"
BENCH_PY = LLM_BENCH_DIR / "bench.py"

THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def report_path_label(path: Path) -> str:
    resolved = path.resolve()
    if resolved.is_relative_to(SUPERFAST_ROOT):
        return str(resolved.relative_to(SUPERFAST_ROOT))
    return path.name


def http_get_json(base: str, path: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(base.rstrip("/") + path, timeout=timeout) as resp:
        return json.load(resp)


def speculation_delta(before: dict, after: dict) -> dict:
    """Isolate a workload on an otherwise idle superfast server."""
    keys = ("steps_total", "emitted_tokens_total", "draft_proposed_total", "draft_accepted_total",
            "dflash_accepted_total", "sam_accepted_total", "copy_accepted_total",
            "total_prefill_gpu_ms", "total_decode_gpu_ms", "total_draft_gpu_ms")
    delta = {k: round(after[k] - before[k], 3) for k in keys}
    accepted = delta["draft_accepted_total"]
    delta["tokens_per_step"] = delta["emitted_tokens_total"] / max(1, delta["steps_total"])
    delta["dflash2_accept_share"] = delta["dflash_accepted_total"] / max(1, accepted)
    delta["accept_rate"] = accepted / max(1, delta["draft_proposed_total"])
    return delta


def http_post_json(base: str, path: str, body: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(
        base.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def stream_chat_once(base: str, body: dict, timeout: float = 600.0) -> dict:
    u = urllib.parse.urlparse(base)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    p0 = time.perf_counter()
    t_first = t_last = None
    n_chunks = 0
    usage = None
    pieces: list[str] = []
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {resp.read(400)!r}")
        while True:
            raw = resp.readline()
            if not raw:
                raise RuntimeError("Incomplete SSE response without [DONE]")
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("error"):
                raise RuntimeError(f"SSE error: {obj['error']}")
            now = time.perf_counter()
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                c = d.get("content") or d.get("reasoning_content")
                if c:
                    n_chunks += 1
                    if t_first is None:
                        t_first = now
                    t_last = now
                    if len(pieces) < 64:
                        pieces.append(c)
    finally:
        conn.close()
    p1 = time.perf_counter()
    if not usage or not usage.get("completion_tokens") or not n_chunks:
        raise RuntimeError(f"No completion or usage in SSE response ({usage!r})")
    ntok = usage["completion_tokens"]
    prompt_toks = (usage or {}).get("prompt_tokens") or 0
    cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    ttft = (t_first - p0) if t_first else (p1 - p0)
    decode_tps = (
        ((ntok - 1) / (t_last - t_first))
        if (t_first and t_last and t_last > t_first and ntok > 1)
        else (ntok / (p1 - p0) if ntok > 0 and p1 > p0 else None)
    )
    return {
        "ttft_s": ttft,
        "e2e_s": p1 - p0,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "cache_reported": "cached_tokens" in (usage.get("prompt_tokens_details") or {}),
        "completion_tokens": ntok,
        "decode_tps": decode_tps,
        "text_sample": "".join(pieces)[:200],
    }


def port_is_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def pick_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


class ManagedSuperfastServer:
    def __init__(
        self,
        serve_bin: Path,
        lib_path: Path,
        model_path: Path,
        draft_path: Path | None,
        host: str,
        port: int,
        spec_mode: str,
        max_slots: int = 64,
        max_verify_rows: int = 32,
        extra_args: list[str] | None = None,
        log_path: Path | None = None,
    ):
        self.serve_bin = serve_bin
        self.lib_path = lib_path
        self.model_path = model_path
        self.draft_path = draft_path
        self.host = host
        self.port = port
        self.spec_mode = spec_mode
        self.max_slots = max_slots
        self.max_verify_rows = max_verify_rows
        self.extra_args = extra_args or []
        self.log_path = log_path or (RESULTS_DIR / f"superfast_serve_{spec_mode}.log")
        self.proc: subprocess.Popen | None = None
        self._log_fh = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def __enter__(self) -> "ManagedSuperfastServer":
        try:
            self._launch()
        except BaseException:
            # A failed __enter__ is never paired with __exit__ by Python.
            self.close()
            raise
        return self

    def _launch(self) -> None:
        if self.port == 8004:
            raise ValueError("Port 8004 is reserved")
        if port_is_open(self.host, self.port):
            raise RuntimeError(f"Port {self.host}:{self.port} is already in use!")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(self.serve_bin),
            "--lib", str(self.lib_path),
            "--model", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "--max-slots", str(self.max_slots),
            "--spec-mode", self.spec_mode,
            "--max-verify-rows", str(self.max_verify_rows),
        ]
        if self.draft_path and str(self.draft_path):
            cmd += ["--draft-model", str(self.draft_path)]
        cmd += self.extra_args

        print(f"\n== Launching superfast-serve ({self.spec_mode}) on {self.base_url} ==", flush=True)
        self._log_fh = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(SUPERFAST_ROOT),
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        t0 = time.monotonic()
        while True:
            if self.proc.poll() is not None:
                self._log_fh.flush()
                tail = "\n".join(self.log_path.read_text(errors="replace").splitlines()[-40:])
                raise RuntimeError(
                    f"superfast-serve exited early with code {self.proc.returncode}:\n{tail}"
                )
            if time.monotonic() - t0 > 300.0:
                raise TimeoutError("Timed out waiting for superfast-serve /health")
            try:
                h = http_get_json(self.base_url, "/health", timeout=2.0)
                if h.get("status") == "ok" and self.proc.poll() is None:
                    break
            except Exception:
                pass
            time.sleep(0.25)
        print(f"  ready in {time.monotonic() - t0:.2f}s (pid={self.proc.pid})", flush=True)

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self) -> None:
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
        finally:
            if self._log_fh:
                self._log_fh.close()


def add_server_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--base", help="HTTP endpoint (default localhost:18080, ephemeral with --launch)")
    ap.add_argument("--launch", action="store_true", help="Launch and clean up an isolated server")
    ap.add_argument("--serve-bin", type=Path, default=DEFAULT_SERVE_BIN)
    ap.add_argument("--lib", type=Path, default=DEFAULT_LIB_PATH)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_4BIT)
    ap.add_argument("--draft-model", type=Path, default=DEFAULT_DRAFTER)
    ap.add_argument("--no-drafter", action="store_true")
    ap.add_argument("--spec-mode", default="dflash2-tree", choices=["dflash2-tree", "dflash2", "mtp", "none"])
    ap.add_argument("--max-slots", type=int, default=64)
    ap.add_argument("--max-verify-rows", type=int, default=32)


@contextmanager
def server_endpoint(args: argparse.Namespace, log_path: Path | None = None):
    base = args.base or "http://127.0.0.1:18080"
    url = urllib.parse.urlparse(base)
    if url.scheme != "http" or not url.hostname:
        raise ValueError("Provide an HTTP endpoint")
    if not args.launch:
        yield base.rstrip("/")
        return

    host = url.hostname
    port = url.port if args.base else None
    if not port:
        port = pick_free_port(host)
    combined = args.model.suffix == ".sfpack" and "dflash2" in args.model.name
    use_external_drafter = not (combined or args.no_drafter or args.spec_mode in ("none", "mtp"))

    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    # start_new_session keeps child logs isolated, so on termination explicitly
    # unwind the context and reap only the process launched by this invocation.
    prev = signal.signal(signal.SIGTERM, terminate)
    try:
        with ManagedSuperfastServer(
            serve_bin=args.serve_bin.resolve(),
            lib_path=args.lib.resolve(),
            model_path=args.model.resolve(),
            draft_path=args.draft_model.resolve() if use_external_drafter else None,
            host=host,
            port=port,
            spec_mode=args.spec_mode,
            max_slots=args.max_slots,
            max_verify_rows=args.max_verify_rows,
            log_path=log_path,
        ) as srv:
            yield srv.base_url
    finally:
        signal.signal(signal.SIGTERM, prev)


def run_unmodified_llm_script(
    script_path: Path,
    argv_args: list[str],
    redirect_parent_dir: Path,
) -> subprocess.CompletedProcess:
    """Redirect the external reference client’s outputs to the local results directory."""
    redirect_parent_dir.mkdir(parents=True, exist_ok=True)
    runner_code = (
        "import importlib.util, sys\n"
        f"sys.path.insert(0, {str(LLM_BENCH_DIR)!r})\n"
        f"spec = importlib.util.spec_from_file_location('target_bench_mod', {str(script_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"mod.HERE = {str(redirect_parent_dir)!r}\n"
        f"sys.argv = [{str(script_path)!r}] + {argv_args!r}\n"
        "rc = mod.main()\n"
        "if type(rc) is int: raise SystemExit(rc)\n"
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", runner_code],
        cwd=str(SUPERFAST_ROOT),
        text=True,
        capture_output=True,
    )


def verify_golden_http(base: str, model_alias: str, golden_path: Path) -> dict:
    if not golden_path.exists():
        return {"available": False}
    g = json.loads(golden_path.read_text(encoding="utf-8"))
    cases = g.get("cases", [])
    http_post_json(base, "/cache/reset", {})
    exact_matches = 0
    substr_matches = 0
    details = []
    for c in cases:
        body = {
            "model": model_alias,
            "messages": [{"role": "user", "content": c["user_prompt"]}],
            "max_tokens": c["max_tokens"],
            "temperature": 0.0,
            "stream": False,
            "no_prefix_cache": True,
            **THINK_OFF,
        }
        t0 = time.perf_counter()
        resp = http_post_json(base, "/v1/chat/completions", body)
        dt_s = time.perf_counter() - t0
        msg = resp["choices"][0]["message"]
        got = msg.get("content") or ""
        exp = c.get("output_text") or ""
        exact = got == exp
        if exact:
            exact_matches += 1
        if exact or (exp and exp[:16] in got):
            substr_matches += 1
        details.append({
            "id": c["id"],
            "exact": exact,
            "elapsed_ms": round(dt_s * 1000.0, 2),
            "expected_preview": exp[:64],
            "got_preview": got[:64],
        })
    print(f"  Golden Greedy HTTP Check: {exact_matches}/{len(cases)} exact match", flush=True)
    return {
        "available": True,
        "exact_matches": exact_matches,
        "total": len(cases),
        "ratio": f"{exact_matches}/{len(cases)}",
        "cases": details,
    }


def run_predicted_output_ab(base: str, model_alias: str) -> dict:
    code_src = (
        "```python\n"
        "class KvPageAllocator:\n"
        "    def __init__(self, page_tokens=16, max_pages=32768):\n"
        "        self.page_tokens = page_tokens\n"
        "        self.max_pages = max_pages\n"
        "        self.free_list = list(range(max_pages))\n"
        "        self.used_pages = 0\n\n"
        "    def alloc_page(self):\n"
        "        if not self.free_list:\n"
        "            return None\n"
        "        self.used_pages += 1\n"
        "        return self.free_list.pop()\n\n"
        "    def free_page(self, pid):\n"
        "        self.used_pages -= 1\n"
        "        self.free_list.append(pid)\n"
        "```"
    )
    prompt = (
        "Rename `alloc_page` to `acquire_page` and `free_page` to `release_page` in this class. "
        "Output only the updated ```python code block.\n\n" + code_src
    )
    http_post_json(base, "/cache/reset", {})
    r_plain = stream_chat_once(
        base,
        {
            "model": model_alias,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "no_prefix_cache": True,
            **THINK_OFF,
        },
    )
    r_pred = stream_chat_once(
        base,
        {
            "model": model_alias,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
            "no_prefix_cache": True,
            "prediction": {"type": "content", "content": code_src},
            **THINK_OFF,
        },
    )
    return {"unhinted": r_plain, "predicted_output": r_pred}


def fmt_num(val: float | int | None, nd: int = 1) -> str:
    if val is None:
        return "-"
    return f"{val:.{nd}f}"


def fmt_speedup(new_tps: float | None, base_tps: float | None) -> str:
    if not new_tps or not base_tps or base_tps <= 0:
        return "-"
    return f"**{new_tps / base_tps:.2f}x**"


def fmt_latency_speedup(base_s: float | None, new_s: float | None) -> str:
    if not base_s or not new_s or new_s <= 0:
        return "-"
    return f"**{base_s / new_s:.2f}x**"


def generate_markdown_report(
    sf_data: dict,
    omlx_data: dict,
    report_path: Path,
) -> str:
    o_runs = omlx_data.get("runs", {})
    o4n = o_runs.get("4bit_none", {})
    o4m = o_runs.get("4bit_mtp", {})
    o4d = o_runs.get("4bit_dflash2", {})

    health = sf_data.get("health", {})
    metrics = sf_data.get("metrics", {})
    derived = metrics.get("derived", {})
    spec_ab = sf_data.get("spec_ab", {})
    bench_res = sf_data.get("bench", {}).get("data", {})
    bench_args = sf_data.get("bench", {}).get("args", {})
    golden = sf_data.get("golden", {})
    pred_ab = sf_data.get("predicted_output_ab", {})

    story_sf = spec_ab.get("story_median")
    code_sf = spec_ab.get("code_median")

    story_o4d = (o4d.get("spec_ab") or {}).get("story_median_tps")
    code_o4d = (o4d.get("spec_ab") or {}).get("code_median_tps")
    story_o4n = (o4n.get("spec_ab") or {}).get("story_median_tps")
    code_o4n = (o4n.get("spec_ab") or {}).get("code_median_tps")
    story_o4m = (o4m.get("spec_ab") or {}).get("story_median_tps")
    code_o4m = (o4m.get("spec_ab") or {}).get("code_median_tps")

    L: list[str] = [
        "# `superfast` vs `oMLX 0.8.9` End-to-End Benchmark Report",
        "",
        f"Generated on `{sf_data['generated_at']}` for `{health.get('model')}`.",
        "Ratios use recorded oMLX measurements for matching workloads. A dash indicates no matching baseline.",
        f"- Hardware `{omlx_data.get('machine', 'Apple Mac Studio M3 Ultra (80-core GPU, 512 GiB RAM)')}`",
        f"- Engine `{health.get('engine', 'superfast')}` (`spec_mode={health.get('spec_mode')}`, `max_slots={health.get('max_slots')}`, capabilities=`{health.get('capabilities')}`)",
        f"- Smoke check (`smoke.py`) `{'PASS' if sf_data.get('smoke', {}).get('passed') else 'SKIPPED/MOCK'}`",
        f"- Greedy golden exact text matches `{golden.get('ratio', 'N/A')}`",
        "",
        "---",
        "",
        "## 1. Single-Stream Speculative Decoding (`spec_ab.py`)",
        "",
        "| Engine & Configuration | Prose (`256` tok, `tok/s`) | vs `oMLX 4b-dflash2` | Code Edit (`~600` tok, `tok/s`) | vs `oMLX 4b-dflash2` |",
        "|---|---:|---:|---:|---:|",
        f"| **`superfast` (`{health.get('spec_mode', 'dflash2-tree')}`)** | **{fmt_num(story_sf)}** | {fmt_speedup(story_sf, story_o4d)} | **{fmt_num(code_sf)}** | {fmt_speedup(code_sf, code_o4d)} |",
        f"| `oMLX 0.8.9` (`4bit` + `dflash2`) | {fmt_num(story_o4d)} | 1.00x | {fmt_num(code_o4d)} | 1.00x |",
        f"| `oMLX 0.8.9` (`4bit` + `mtp`) | {fmt_num(story_o4m)} | {fmt_speedup(story_o4m, story_o4d)} | {fmt_num(code_o4m)} | {fmt_speedup(code_o4m, code_o4d)} |",
        f"| `oMLX 0.8.9` (`4bit` + `none`) | {fmt_num(story_o4n)} | {fmt_speedup(story_o4n, story_o4d)} | {fmt_num(code_o4n)} | {fmt_speedup(code_o4n, code_o4d)} |",
        "",
    ]

    # 2. Concurrent Decode Scaling C=1..64
    dec_sf = bench_res.get("decode", {})
    dec_o4d = (o4d.get("bench") or {}).get("decode", {})
    dec_o4n = (o4n.get("bench") or {}).get("decode", {})
    if bench_args.get("max_tokens") != 400:
        dec_o4d = dec_o4n = {}
    if dec_sf:
        L += [
            "## 2. Continuous-Batch Concurrent Decode Throughput (`bench.py decode`)",
            "",
            "| Concurrency | `superfast` Per-Req (`tok/s`) | `superfast` Sum (`tok/s`) | `superfast` TTFT (`s`) | `oMLX 4b-dflash2` Sum (`tok/s`) | `oMLX 4b-none` Sum (`tok/s`) | Speedup vs `oMLX 4b-dflash2` | `superfast` wall (`tok/s`) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for c_key in sorted(dec_sf.keys(), key=lambda x: int(x)):
            v = dec_sf[c_key]
            od = dec_o4d.get(c_key) or {}
            on = dec_o4n.get(c_key) or {}
            L.append(
                f"| `C={c_key}` | {fmt_num(v.get('per_request_tps'), 2)} | **{fmt_num(v.get('sum_tps'), 2)}** | "
                f"{fmt_num(v.get('ttft'), 3)} | {fmt_num(od.get('sum_tps'), 2)} | {fmt_num(on.get('sum_tps'), 2)} | "
                f"{fmt_speedup(v.get('sum_tps'), od.get('sum_tps'))} | {fmt_num(v.get('wall_tps'), 2)} |"
            )
        L.append("")

    # Long 2000-token decode
    long_sf = bench_res.get("long") or {}
    long_o4d = (o4d.get("bench") or {}).get(f"long_{long_sf.get('completion_tokens')}") or {}
    if long_sf.get("decode_tps"):
        L += [
            f"- A generation of `{long_sf.get('completion_tokens')}` tokens ran at "
            f"**{fmt_num(long_sf.get('decode_tps'), 2)} tok/s** (TTFT `{fmt_num(long_sf.get('ttft'), 3)} s`) "
            f"vs `oMLX 4b-dflash2` `{fmt_num(long_o4d.get('decode_tps'), 2)} tok/s` "
            f"({fmt_speedup(long_sf.get('decode_tps'), long_o4d.get('decode_tps'))})",
            "",
        ]

    # 3. Long-Context Prefill & Re-Ask
    ctx_sf = bench_res.get("context", {})
    ctx_o4d = (o4d.get("bench") or {}).get("context", {})
    if ctx_sf:
        L += [
            "## 3. Long-Context Cold Prefill & Follow-up Question (`bench.py context`)",
            "",
            "| Target Size | Actual Tokens | `superfast` Cold Prefill (`tok/s`) | `oMLX 4b-df2` Prefill (`tok/s`) | Prefill Speedup | `superfast` Cached Re-Ask TTFT (`s`) | `oMLX` Re-Ask TTFT (`s`) | Re-Ask TTFT Speedup | `cached_tokens` |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sz in sorted(ctx_sf.keys(), key=lambda x: int(x)):
            v = ctx_sf[sz]
            o = ctx_o4d.get(sz) or {}
            L.append(
                f"| `{sz}` | {v.get('prompt_tokens')} | **{fmt_num(v.get('read_tps'), 1)}** | "
                f"{fmt_num(o.get('read_tps'), 1)} | {fmt_speedup(v.get('read_tps'), o.get('read_tps'))} | "
                f"**{fmt_num(v.get('reask_ttft'), 4)}** | {fmt_num(o.get('reask_ttft_s'), 3)} | "
                f"{fmt_latency_speedup(o.get('reask_ttft_s'), v.get('reask_ttft'))} | {v.get('reask_cached')} |"
            )
        L.append("")

    # 4. 5-Turn ~29.3k Radix Prefix-Cache Replay
    ca_sf = bench_res.get("cache", {})
    cache_size = bench_args.get("size")
    ca_o4d = (o4d.get("bench") or {}).get(f"cache_{cache_size}", {})
    if ca_sf:
        L += [
            f"## 4. 5-Turn `{cache_size}` Radix Prefix-Cache Multi-Turn Replay (`bench.py cache`)",
            "",
            "| Turn | `superfast` TTFT (`ms`) | Effective Prompt (`tok/s`) | `cached_tokens` / `prompt_tokens` | `oMLX 0.8.9` TTFT (`ms`) | `oMLX` Cached | TTFT Speedup vs `oMLX` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for step_name, r in ca_sf.items():
            o = ca_o4d.get(step_name) or {}
            sf_ttft_s = r.get("ttft")
            sf_ttft_ms = sf_ttft_s * 1000.0 if sf_ttft_s else None
            o_ttft_s = o.get("ttft_s")
            o_ttft_ms = o_ttft_s * 1000.0 if o_ttft_s else None
            ptoks = r.get("prompt_tokens") or 0
            eff_tps = (ptoks / sf_ttft_s) if (sf_ttft_s and sf_ttft_s > 0) else None
            L.append(
                f"| {step_name} | **{fmt_num(sf_ttft_ms, 2)}** | **{fmt_num(eff_tps, 0)}** | "
                f"`{r.get('cached_tokens')}` / `{ptoks}` | {fmt_num(o_ttft_ms, 1)} | "
                f"`{o.get('cached_tokens', '-')}` | {fmt_latency_speedup(o_ttft_s, sf_ttft_s)} |"
            )
        L.append("")

    # 5. Predicted Outputs & Telemetry Breakdown
    if pred_ab:
        u_tps = (pred_ab.get("unhinted") or {}).get("decode_tps")
        p_tps = (pred_ab.get("predicted_output") or {}).get("decode_tps")
        L += [
            "## 5. OpenAI Predicted Outputs (`prediction`) & Engine Speculative Telemetry (`/metrics`)",
            "",
            f"- Code patch without a `prediction` hint ran at **{fmt_num(u_tps, 1)} tok/s**",
            f"- The same patch with a hint ran at **{fmt_num(p_tps, 1)} tok/s** ({fmt_speedup(p_tps, u_tps)} vs unhinted)",
            f"- Mean emitted tokens per engine step `{derived.get('tokens_per_step', 0):.3f}`",
            f"- Speculative draft acceptance rate `{derived.get('spec_accept_rate', 0) * 100:.1f}%` "
            f"(DFlash2: `{derived.get('dflash2_accept_share', 0) * 100:.1f}%`, "
            f"Baker SAM: `{derived.get('sam_accept_share', 0) * 100:.1f}%`, "
            f"Copy Drafter: `{derived.get('copy_accept_share', 0) * 100:.1f}%`)",
            f"- Radix prefix token hit rate `{derived.get('radix_token_hit_rate', 0) * 100:.1f}%` "
            f"(`{metrics.get('radix_cache_hits', 0)}` hits / `{metrics.get('radix_cache_misses', 0)}` misses)",
            "",
        ]

    if probe := sf_data.get("story_probe"):
        L += [
            "## 6. Separate greedy Story probe",
            "",
            f"Of {probe['draft_accepted_total']} accepted tokens, {probe['dflash_accepted_total']} came from DFlash2 "
            f"({probe['dflash2_accept_share']:.1%}). The request emitted {probe['emitted_tokens_total']} tokens "
            f"in {probe['steps_total']} steps ({probe['tokens_per_step']:.3f} tokens/step).",
        ]

    md = "\n".join(L).rstrip() + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(md, encoding="utf-8")
    return md


def run_benchmark_against_base(
    base_url: str,
    label: str,
    docs_path: Path,
    golden_path: Path,
    omlx_baseline_path: Path,
    report_path: Path,
    concurrency_csv: str,
    context_sizes_csv: str,
    cache_size: int,
    max_tokens: int,
    long_tokens: int,
    rounds: int,
    skip_smoke_qa: bool = False,
) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not (BENCH_PY.is_file() and SPEC_AB_PY.is_file() and (skip_smoke_qa or SMOKE_PY.is_file())):
        raise SystemExit("Set SF_BENCH_DIR to a directory with bench.py, spec_ab.py and smoke.py")
    tmp_dir = Path(tempfile.mkdtemp(prefix="sf_vs_omlx_", dir=RESULTS_DIR))
    try:
        health = http_get_json(base_url, "/health")
        models = http_get_json(base_url, "/v1/models")["data"]
        alias = models[0]["id"]

        server_json_path = tmp_dir / "server.json"
        server_json_path.write_text(
            json.dumps(
                {
                    "engine": "superfast",
                    "alias": alias,
                    "think_off": THINK_OFF,
                    "think_can_be_off": True,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # 1. 8/8 Golden Greedy Check
        golden_res = (
            {"available": False, "ratio": "skipped (mock)"}
            if skip_smoke_qa
            else verify_golden_http(base_url, alias, golden_path)
        )

        # 2. Unmodified `smoke.py`
        smoke_res = {"passed": False, "skipped": skip_smoke_qa}
        if not skip_smoke_qa:
            print("== Running unmodified smoke.py ==", flush=True)
            proc = run_unmodified_llm_script(
                SMOKE_PY,
                ["--base", base_url, "--label", label, "--server-json", str(server_json_path)],
                BENCH_DIR,
            )
            print(proc.stdout, end="", flush=True)
            if proc.returncode != 0 or "SMOKE OK" not in proc.stdout:
                raise RuntimeError(f"smoke.py failed:\n{proc.stderr}\n{proc.stdout}")
            smoke_res = {"passed": True, "stdout": proc.stdout.replace(str(SUPERFAST_ROOT) + "/", "")[-2000:]}

        # 3. Unmodified `spec_ab.py`
        print("== Running unmodified spec_ab.py ==", flush=True)
        spec_ab_out = tmp_dir / f"spec_ab_{label}.jsonl"
        http_post_json(base_url, "/cache/reset", {})
        ab_proc = subprocess.run(
            [
                sys.executable, "-B",
                str(SPEC_AB_PY),
                base_url,
                label,
                str(spec_ab_out),
                str(server_json_path),
            ],
            cwd=str(SUPERFAST_ROOT),
            text=True,
            capture_output=True,
        )
        print(ab_proc.stdout, end="", flush=True)
        if ab_proc.returncode != 0:
            raise RuntimeError(f"spec_ab.py failed:\n{ab_proc.stderr}")
        spec_ab_data = json.loads(spec_ab_out.read_text(encoding="utf-8").splitlines()[-1])

        spec_ab_out.replace(RESULTS_DIR / spec_ab_out.name)
        for case in ("story", "code"):
            rows = spec_ab_data["runs"][case]
            if not rows or any(r.get("error") or not r.get("decode_tps") for r in rows):
                raise RuntimeError(f"spec_ab.py {case} failed: {rows}")

        # 4. Unmodified `bench.py all`
        print(f"== Running unmodified bench.py (C={concurrency_csv}) ==", flush=True)
        http_post_json(base_url, "/cache/reset", {})
        bench_args = [
            "all",
            "--base", base_url,
            "--label", label,
            "--server-json", str(server_json_path),
            "--concurrency", concurrency_csv,
            "--max-tokens", str(max_tokens),
            "--rounds", str(rounds),
            "--tokens", str(long_tokens),
            "--sizes", context_sizes_csv,
            "--size", str(cache_size),
            "--prom", "http://127.0.0.1:9",  # disable external Prometheus scrape cleanly
        ]
        if docs_path.exists():
            bench_args += ["--docs", str(docs_path)]

        previous = set(RESULTS_DIR.glob(f"*-{label}"))
        b_proc = run_unmodified_llm_script(BENCH_PY, bench_args, BENCH_DIR)
        print(b_proc.stdout, end="", flush=True)
        if b_proc.returncode != 0:
            raise RuntimeError(f"bench.py failed:\n{b_proc.stderr}\n{b_proc.stdout}")

        # Locate newest `bench/results/*-<label>/results.json` written by `bench.py`
        cand_dirs = sorted(
            (p for p in RESULTS_DIR.glob(f"*-{label}") if p not in previous and p.is_dir()),
            key=lambda p: p.stat().st_mtime,
        )
        if not cand_dirs:
            raise RuntimeError(f"Could not locate bench.py output dir in {RESULTS_DIR}")
        bench_json = json.loads((cand_dirs[-1] / "results.json").read_text(encoding="utf-8"))

        bench_json["dir"] = report_path_label(cand_dirs[-1])
        bench_json["args"]["server_json"] = None  # Temporary file removed after this run.
        bench_json["args"]["docs"] = report_path_label(docs_path)
        bench_json["server"].pop("profile", None)  # May describe another local server.
        (cand_dirs[-1] / "results.json").write_text(
            json.dumps(bench_json, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary = cand_dirs[-1] / "summary.md"
        if summary.exists():
            # Keep the report in sync with the sanitized server metadata.
            lines = summary.read_text().splitlines()
            lines = ["服务：" + str(bench_json["server"]) if line.startswith("服务：") else line for line in lines]
            summary.write_text("\n".join(lines).rstrip() + "\n")
        data = bench_json["data"]
        for c in concurrency_csv.split(","):
            runs = data["decode"][c.strip()]["rounds"]
            if len(runs) != rounds or any(
                r.get("errors") or len(r["requests"]) != int(c) or not r.get("sum_tps") for r in runs
            ):
                raise RuntimeError(f"bench.py decode C={c} incomplete, see {cand_dirs[-1]}")
        if not data["long"].get("decode_tps") or len(data["cache"]) != 5:
            raise RuntimeError(f"Incomplete generation or cache benchmark, see {cand_dirs[-1]}")
        for sz in context_sizes_csv.split(","):
            row = data["context"][sz.strip()]
            if not row.get("read_tps") or not row.get("reask_ttft"):
                raise RuntimeError(f"Incomplete context benchmark for {sz}, see {cand_dirs[-1]}")
        if any(not r.get("ttft") or r.get("error") for r in data["cache"].values()):
            raise RuntimeError(f"Failed cache benchmark, see {cand_dirs[-1]}")

        # 5. Predicted Outputs A/B + Final `/metrics`
        pred_ab = run_predicted_output_ab(base_url, alias)
        final_metrics = http_get_json(base_url, "/metrics")
        # Keep this separate probe out of the unmodified benchmark timings.
        story = json.loads((GOLDEN_DIR / "http_prompts.json").read_text())["story"]
        probe = stream_chat_once(base_url, dict(
            model=alias, messages=[{"role": "user", "content": story}], temperature=0,
            stream=True, stream_options={"include_usage": True}, max_tokens=256,
            ignore_eos=True, **THINK_OFF))
        story_metrics = speculation_delta(final_metrics, http_get_json(base_url, "/metrics"))
        story_metrics.update(temperature=0, decode_tps=probe["decode_tps"])

        omlx_baseline = (
            json.loads(omlx_baseline_path.read_text(encoding="utf-8"))
            if omlx_baseline_path.exists()
            else {}
        )

        combined = {
            "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "base_url": base_url,
            "omlx_baseline_path": report_path_label(omlx_baseline_path),
            "label": label,
            "health": health,
            "golden": golden_res,
            "smoke": smoke_res,
            "spec_ab": spec_ab_data,
            "bench": bench_json,
            "predicted_output_ab": pred_ab,
            "metrics": final_metrics,
            "story_probe": story_metrics,
        }
        out_json = RESULTS_DIR / f"vs_omlx_{label}.json"
        out_json.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")

        md = generate_markdown_report(combined, omlx_baseline, report_path)
        print(f"\n== Wrote Markdown Benchmark Report to {report_path} ==\n")
        print(md)
        return combined
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def extract_rust_mock_c_source() -> str:
    mock_rs = (SUPERFAST_ROOT / "front" / "src" / "mock_test.rs").read_text(encoding="utf-8")
    marker = 'const MOCK_C_SOURCE: &str = r#"'
    start = mock_rs.index(marker) + len(marker)
    end = mock_rs.index('"#;', start)
    return mock_rs[start:end]


def run_mock_end_to_end_check() -> None:
    """Compiles the C11 mock dylib into `/tmp`, boots `bin/superfast-serve`, runs unmodified
    `spec_ab.py` + `bench.py` (`C=1,2,4,8,16,32,64` + `context` + `cache`), and verifies report generation!"""
    tmp = Path(tempfile.mkdtemp(prefix="sf_mock_orchestrator_"))
    try:
        c_file = tmp / "mock.c"
        dylib_file = tmp / "libsuperfast_mock.dylib"
        c_file.write_text(extract_rust_mock_c_source(), encoding="utf-8")
        subprocess.run(
            [
                "clang", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-dynamiclib", "-I", str(SUPERFAST_ROOT / "include"),
                str(c_file), "-o", str(dylib_file),
            ],
            check=True,
        )
        port = pick_free_port()
        mock_report = tmp / "MOCK_BENCHMARK_REPORT.md"
        with ManagedSuperfastServer(
            serve_bin=DEFAULT_SERVE_BIN,
            lib_path=dylib_file,
            model_path=tmp / "mock.sfpack",
            draft_path=tmp / "mock_dflash2.sfpack",
            host="127.0.0.1",
            port=port,
            spec_mode="dflash2-tree",
            max_slots=64,
            log_path=tmp / "serve.log",
        ) as srv:
            res = run_benchmark_against_base(
                base_url=srv.base_url,
                label="mock-e2e",
                docs_path=DEFAULT_DOCS_JSON,
                golden_path=DEFAULT_GOLDEN_4BIT,
                omlx_baseline_path=DEFAULT_OMLX_BASELINE,
                report_path=mock_report,
                concurrency_csv="1,2,4,8,16,32,64",
                context_sizes_csv="7500",
                cache_size=7500,
                max_tokens=32,
                long_tokens=64,
                rounds=1,
                skip_smoke_qa=True,
            )
            assert mock_report.exists()
            c64 = res["bench"]["data"]["decode"]["64"]
            assert c64["sum_tps"] and c64["sum_tps"] > 0, f"C=64 decode failed: {c64}"
        # Clean mock artifacts from RESULTS_DIR so real benchmark dir stays pristine
        for p in RESULTS_DIR.glob("*mock-e2e*"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
        print("[mock-verify] PASS: Unmodified spec_ab.py + bench.py (up to C=64) + report generator verified!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_server_arguments(ap)
    ap.add_argument("--label", default="superfast-4bit-dflash2-tree")
    ap.add_argument("--concurrency", default="1,2,4,8,16,32,64")
    ap.add_argument("--sizes", default="7500,29300,61300")
    ap.add_argument("--cache-size", type=int, default=29300)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--long-tokens", type=int, default=2000)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--docs", type=Path, default=DEFAULT_DOCS_JSON)
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_4BIT)
    ap.add_argument("--omlx-baseline", type=Path, default=DEFAULT_OMLX_BASELINE)
    ap.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_MD)
    ap.add_argument("--mock-verify", action="store_true", help="Self-test orchestrator against compiled C11 mock dylib")
    args = ap.parse_args()

    if args.mock_verify:
        run_mock_end_to_end_check()
        return

    if not args.label or any(not (c.isalnum() or c in "._-") for c in args.label):
        ap.error("Use a filename-safe label")
    if not args.docs.is_file():
        ap.error(f"Missing local benchmark documents at {args.docs}")
    with server_endpoint(args) as base:
        run_benchmark_against_base(
            base_url=base,
            label=args.label,
            docs_path=args.docs,
            golden_path=args.golden,
            omlx_baseline_path=args.omlx_baseline,
            report_path=args.report_out,
            concurrency_csv=args.concurrency,
            context_sizes_csv=args.sizes,
            cache_size=args.cache_size,
            max_tokens=args.max_tokens,
            long_tokens=args.long_tokens,
            rounds=args.rounds,
        )


if __name__ == "__main__":
    main()
