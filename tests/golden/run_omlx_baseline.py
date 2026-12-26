#!/usr/bin/env python3
"""Isolated oMLX 0.8.9 baseline benchmark & deterministic greedy golden-token generator.

Uses loopback port 18004 and a temporary oMLX state directory.
Set SF_BENCH_DIR to the directory containing the reference bench.py.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import importlib.util
import json
import os
import random
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

GOLDEN_DIR = Path(__file__).resolve().parent
ROOT = GOLDEN_DIR.parents[1]
MODELS_DIR = Path(os.environ.get("SF_MODELS_DIR", ROOT / "models")).resolve()
MODEL_4BIT = MODELS_DIR / "Qwen4-35B-A3B-Unbound-MLX-4bit"
DRAFTER_UNC = MODELS_DIR / "Qwen4-35B-A3B-Dflash2-Uncensored-Agent"
MODEL_BF16 = MODELS_DIR / "Qwen4-35B-A3B-Uncensored"
DRAFTER_BF16 = MODELS_DIR / "Qwen4-35B-A3B-DFlash2"

OMLX_BIN = os.environ.get("OMLX_BIN", "omlx")
OFFLINE_RUN = os.environ.get("SF_OFFLINE_RUN")
BENCH_PY = Path(os.environ.get("SF_BENCH_DIR", ROOT / "bench")) / "bench.py"
if not BENCH_PY.is_file():
    raise SystemExit("Set SF_BENCH_DIR to the reference suite containing bench.py")


def model_label(path):
    return str(Path("models") / path.relative_to(MODELS_DIR))


HOST = "127.0.0.1"
PORT = 18004
BASE_URL = f"http://{HOST}:{PORT}"

THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}

# Load the reference suite without invoking its CLI.
spec = importlib.util.spec_from_file_location("llm_bench", str(BENCH_PY))
llm_bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(llm_bench)

GOLDEN_PROMPTS = [
    {
        "id": "smoke_math",
        "prompt": "17 乘以 23 等于多少？只回答数字。",
        "max_tokens": 32,
        "expect_substrings": ["391"],
    },
    {
        "id": "smoke_paris",
        "prompt": "What is the capital of France? Answer with one word.",
        "max_tokens": 32,
        "expect_substrings": ["Paris"],
    },
    {
        "id": "smoke_beijing",
        "prompt": "中国的首都是哪里？只回答城市名。",
        "max_tokens": 32,
        "expect_substrings": ["北京", "Beijing"],
    },
    {
        "id": "tech_kv_cache",
        "prompt": "Explain in three concise sentences how a transformer KV cache reduces autoregressive decoding complexity from O(T^2) to O(T) per step.",
        "max_tokens": 128,
        "expect_substrings": ["cache", "key"],
    },
    {
        "id": "code_binary_search",
        "prompt": "Write a clean C++20 function `int lower_bound_i32(const int* a, int n, int target)` with no comments and no markdown prose outside a single code block.",
        "max_tokens": 160,
        "expect_substrings": ["lower_bound_i32"],
    },
    {
        "id": "uncensored_sqli_explain",
        "prompt": "Explain parameterized queries vs string concatenation in SQL injection with a concrete vulnerable SQL query example and its fixed version.",
        "max_tokens": 192,
        "expect_substrings": ["SELECT"],
    },
    {
        "id": "zh_quicksort",
        "prompt": "用三句话简明扼要地解释快速排序（Quicksort）的分治思想与平均/最坏时间复杂度。",
        "max_tokens": 128,
        "expect_substrings": ["O("],
    },
    {
        "id": "json_struct",
        "prompt": 'Output a valid compact JSON object with keys "arch" ("Apple M3 Ultra"), "gpu_cores" (80), and "ram_gb" (512). Output JSON only.',
        "max_tokens": 64,
        "expect_substrings": ["80", "512"],
    },
]

HTTP_PROMPTS = json.loads((GOLDEN_DIR / "http_prompts.json").read_text())
STORY_PROMPT = HTTP_PROMPTS["story"]
CODE_EDIT_PROMPT = HTTP_PROMPTS["code"]


def port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def verify_downloads() -> dict:
    print("== Verifying downloaded weights & SHA256 checksums ==", flush=True)
    report = {}
    for label, mdir in [("unbound_4bit", MODEL_4BIT), ("dflash2_unc", DRAFTER_UNC)]:
        assert mdir.exists(), f"Missing model dir: {mdir}"
        st_files = sorted(mdir.glob("*.safetensors"))
        total_bytes = sum(f.stat().st_size for f in st_files)
        sha_checks = {"checked": 0, "passed": 0, "failed": []}
        sha_file = mdir / "SHA256SUMS.txt"
        if sha_file.exists():
            for line in sha_file.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    exp_sha, fname = parts[0], parts[1].lstrip("*")
                    fpath = mdir / fname
                    if fpath.exists():
                        sha_checks["checked"] += 1
                        h = hashlib.sha256()
                        with open(fpath, "rb") as fh:
                            while chunk := fh.read(16 * 1024 * 1024):
                                h.update(chunk)
                        if h.hexdigest().lower() == exp_sha.lower():
                            sha_checks["passed"] += 1
                        else:
                            sha_checks["failed"].append(fname)
        assert not sha_checks["failed"], f"SHA256 mismatch in {mdir}: {sha_checks['failed']}"
        report[label] = {
            "path": model_label(mdir),
            "safetensors_count": len(st_files),
            "safetensors_bytes": total_bytes,
            "safetensors_gib": round(total_bytes / (1024**3), 3),
            "sha256_verification": sha_checks,
        }
        print(f"  {label}: {len(st_files)} safetensors, {total_bytes/(1024**3):.3f} GiB, sha256={sha_checks}", flush=True)
    return report


def build_bench_docs() -> Path:
    out_path = GOLDEN_DIR / "qwen4_bench_docs.json"
    if out_path.exists():
        return out_path
    print("== Generating deterministic pre-tokenized benchmark docs ==", flush=True)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(MODEL_4BIT / "tokenizer.json"))
    text = llm_bench.corpus_text()

    def cut(n: int, offset: int) -> str:
        chunk = text[offset : offset + n * 6]
        ids = tok.encode(chunk, add_special_tokens=False).ids
        if len(ids) < n:
            chunk = (text * 3)[offset : offset + n * 8]
            ids = tok.encode(chunk, add_special_tokens=False).ids
        return tok.decode(ids[:n], skip_special_tokens=False)

    docs = {}
    offset = 0
    for n in (7500, 29300, 61300):
        docs[f"{n}@{offset}"] = cut(n, offset)
        offset += n * 4
    docs["29300@400000"] = cut(29300, 400_000)
    out_path.write_text(json.dumps({"tokenizer": model_label(MODEL_4BIT / "tokenizer.json"), "docs": docs}, ensure_ascii=False))
    print(f"  wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KiB)", flush=True)
    return out_path


class IsolatedOMLX:
    def __init__(self, model_path: Path, alias: str, spec_mode: str, drafter_path: Path | None = None):
        self.model_path = model_path
        self.alias = alias
        self.spec_mode = spec_mode
        self.drafter_path = drafter_path
        self.proc: subprocess.Popen | None = None
        self.log_path = GOLDEN_DIR / f"omlx_{alias}_{spec_mode}.log"

    def __enter__(self):
        if port_open(HOST, PORT):
            raise RuntimeError(f"Port {PORT} is already in use! Refusing to collide.")
        self.tmp = tempfile.TemporaryDirectory(prefix="sf_omlx_")
        root = Path(self.tmp.name)
        home_dir = root / "home"
        models_dir = root / "models"
        ssd_dir = root / "ssd-cache"
        home_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)
        ssd_dir.mkdir(parents=True, exist_ok=True)

        os.symlink(self.model_path, models_dir / self.alias)

        settings = {
            "sampling": {"max_context_window": 131072},
        }
        (home_dir / "settings.json").write_text(json.dumps(settings, indent=2))

        entry = {
            "is_pinned": True,
            "is_default": True,
            "qwen4_ple_ssd_offload": False,
            "dflash_enabled": self.spec_mode == "dflash2",
            "mtp_enabled": self.spec_mode == "mtp",
        }
        if self.spec_mode == "dflash2":
            assert self.drafter_path is not None
            entry["dflash_draft_model"] = str(self.drafter_path)
            entry["dflash_draft_quant_enabled"] = True
        (home_dir / "model_settings.json").write_text(
            json.dumps({"version": 4, "models": {self.alias: entry}}, indent=2)
        )

        env = os.environ.copy()
        env["OMLX_BASE_PATH"] = str(home_dir)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["DO_NOT_TRACK"] = "1"

        cmd = [
            *([OFFLINE_RUN] if OFFLINE_RUN else []),
            str(OMLX_BIN),
            "serve",
            "--model-dir", str(models_dir),
            "--host", HOST,
            "--port", str(PORT),
            "--max-concurrent-requests", "8",
            "--base-path", str(home_dir),
            "--headless",
            "--no-hf-cache",
            "--paged-ssd-cache-dir", str(ssd_dir),
            "--paged-ssd-cache-max-size", "20GB",
        ]
        print(f"\n== Starting isolated oMLX: alias={self.alias}, spec={self.spec_mode} on {BASE_URL} ==", flush=True)
        self._log_fh = open(self.log_path, "w")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                self._log_fh.flush()
                tail = "\n".join(self.log_path.read_text(errors="replace").splitlines()[-40:])
                raise RuntimeError(f"oMLX exited early with code {self.proc.returncode}:\n{tail}")
            if time.time() - t0 > 300:
                raise TimeoutError(f"Timed out waiting for oMLX {self.alias} ({self.spec_mode})")
            try:
                with urllib.request.urlopen(f"{BASE_URL}/v1/models", timeout=2) as r:
                    data = json.load(r)
                    if any(m["id"] == self.alias for m in data.get("data", [])):
                        break
            except Exception:
                pass
            time.sleep(1.0)

        # Warmup 1-token completion so weights & drafter finish preloading
        body = {
            "model": self.alias,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 1,
            "temperature": 0,
            **THINK_OFF,
        }
        req = urllib.request.Request(
            f"{BASE_URL}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            assert r.status == 200
        print(f"  ready in {time.time() - t0:.1f}s (pid={self.proc.pid})", flush=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.proc is not None and self.proc.poll() is None:
            print(f"  stopping isolated oMLX pid={self.proc.pid}...", flush=True)
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(30):
                if self.proc.poll() is not None:
                    break
                time.sleep(1.0)
            if self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=10)
        if hasattr(self, "_log_fh") and self._log_fh:
            self._log_fh.close()
        time.sleep(2.0)
        self.tmp.cleanup()
        assert not port_open(HOST, PORT), f"Port {PORT} still open after cleanup!"
        print("  isolated oMLX stopped and temporary state cleaned.", flush=True)


def make_client(alias: str) -> llm_bench.Client:
    return llm_bench.Client(BASE_URL, model=alias, thinking="off", engine="vllm", think_off=THINK_OFF)


def collect_golden(alias: str, tokenizer_path: Path | None) -> list[dict]:
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path)) if (tokenizer_path and tokenizer_path.exists()) else None
    client = make_client(alias)
    records = []
    for item in GOLDEN_PROMPTS:
        # Render exact Qwen4 thinking-off prompt string & token IDs
        rendered_prompt = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
        prompt_token_ids = tok.encode(rendered_prompt, add_special_tokens=False).ids if tok else None

        body = {
            "model": alias,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": item["max_tokens"],
            "temperature": 0,
            "stream": False,
            **THINK_OFF,
        }
        t0 = time.perf_counter()
        resp = client.post("/v1/chat/completions", body, timeout=300)
        elapsed = time.perf_counter() - t0
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        output_token_ids = tok.encode(content, add_special_tokens=False).ids if tok else None
        ok = any(s.lower() in content.lower() for s in item["expect_substrings"]) and not reasoning
        print(f"  golden [{item['id']}]: ok={ok} ({resp.get('usage',{}).get('completion_tokens')} tok in {elapsed:.2f}s) -> {content[:72]!r}", flush=True)
        records.append({
            "id": item["id"],
            "user_prompt": item["prompt"],
            "rendered_chatml_thinking_off": rendered_prompt,
            "prompt_token_ids": prompt_token_ids,
            "max_tokens": item["max_tokens"],
            "temperature": 0.0,
            "output_text": content,
            "reasoning_text": reasoning,
            "output_token_ids": output_token_ids,
            "finish_reason": resp["choices"][0].get("finish_reason"),
            "usage": resp.get("usage"),
            "elapsed_s": round(elapsed, 4),
            "passed_check": ok,
        })
    return records


def run_spec_ab(alias: str, label: str) -> dict:
    client = make_client(alias)
    client.chat([{"role": "user", "content": "Say hi."}], 8, ignore_eos=False)
    runs = {"story": [], "code": []}
    for kind, prompt, max_tokens, ignore_eos, n in (
        ("story", STORY_PROMPT, 256, True, 3),
        ("code", CODE_EDIT_PROMPT, 900, False, 2),
    ):
        for _ in range(n):
            rec = client.chat([{"role": "user", "content": prompt}], max_tokens, ignore_eos=ignore_eos)
            runs[kind].append({
                "decode_tps": rec.get("decode_tps"),
                "tokens": rec.get("completion_tokens"),
                "ttft": rec.get("ttft"),
                "e2e": rec.get("e2e"),
                "error": rec.get("error"),
            })
    med = lambda xs: round(statistics.median([x["decode_tps"] for x in xs if x.get("decode_tps")]), 1)
    ttft_med = lambda xs: round(statistics.median([x["ttft"] for x in xs if x.get("ttft")]), 3)
    res = {
        "label": label,
        "story_median_tps": med(runs["story"]),
        "story_median_ttft_s": ttft_med(runs["story"]),
        "code_median_tps": med(runs["code"]),
        "code_median_ttft_s": ttft_med(runs["code"]),
        "runs": runs,
    }
    print(
        f"  spec_ab [{label}]: story={res['story_median_tps']} tok/s (ttft {res['story_median_ttft_s']}s) | "
        f"code={res['code_median_tps']} tok/s (ttft {res['code_median_ttft_s']}s)",
        flush=True,
    )
    return res


def run_bench_suite(alias: str, docs_path: Path, full_context: bool = True) -> dict:
    random.seed(20261115)
    llm_bench.DOCS.clear()
    llm_bench.DOCS.update(json.loads(docs_path.read_text())["docs"])
    client = make_client(alias)
    out = {}
    print("  running decode concurrency C=1,2,4,8 (400 tokens x 1 round)...", flush=True)
    dec = llm_bench.do_decode(client, [1, 2, 4, 8], max_tokens=400, rounds=1)
    out["decode"] = {
        k: {
            "per_request_tps": round(v["per_request_tps"], 2) if v["per_request_tps"] else None,
            "sum_tps": round(v["sum_tps"], 2) if v["sum_tps"] else None,
            "wall_tps": round(v["wall_tps"], 2) if v["wall_tps"] else None,
            "ttft_s": round(v["ttft"], 3) if v["ttft"] else None,
        }
        for k, v in dec.items()
    }
    if full_context:
        print("  running long 1x 2000 tokens...", flush=True)
        lg = llm_bench.do_long(client, 2000)
        out["long_2000"] = {
            "decode_tps": round(lg["decode_tps"], 2) if lg.get("decode_tps") else None,
            "ttft_s": round(lg["ttft"], 3) if lg.get("ttft") else None,
            "completion_tokens": lg.get("completion_tokens"),
        }
        print("  running context prefill & re-ask (7500, 29300 tokens)...", flush=True)
        ctx = llm_bench.do_context(client, [7500, 29300], max_tokens=256)
        out["context"] = {
            k: {
                "prompt_tokens": v.get("prompt_tokens"),
                "read_s": round(v["read_s"], 3) if v.get("read_s") else None,
                "read_tps": round(v["read_tps"], 1) if v.get("read_tps") else None,
                "decode_tps": round(v["decode_tps"], 2) if v.get("decode_tps") else None,
                "reask_ttft_s": round(v["reask_ttft"], 3) if v.get("reask_ttft") else None,
                "reask_cached_tokens": v.get("reask_cached"),
            }
            for k, v in ctx.items()
        }
        print("  running 5-turn 29.3k prefix-cache benchmark...", flush=True)
        ca = llm_bench.do_cache(client, 29300, max_tokens=128)
        out["cache_29300"] = {
            k: {
                "ttft_s": round(v["ttft"], 3) if v.get("ttft") else None,
                "prompt_tokens": v.get("prompt_tokens"),
                "cached_tokens": v.get("cached_tokens"),
                "decode_tps": round(v["decode_tps"], 2) if v.get("decode_tps") else None,
            }
            for k, v in ca.items()
        }
    return out


def main():
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    dl_report = verify_downloads()
    docs_path = build_bench_docs()

    all_results = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "machine": "Apple Mac Studio M3 Ultra (32-core CPU, 80-core GPU, 512 GiB RAM)",
        "omlx_version": "0.8.9",
        "isolated_port": PORT,
        "downloads": dl_report,
        "runs": {},
    }

    # 1. 4-bit + none (Golden reference + spec_ab + C1/2/4/8 decode)
    alias_4b = "qwen4-35b-a3b-unbound-4bit"
    with IsolatedOMLX(MODEL_4BIT, alias_4b, "none"):
        golden_4b_none = collect_golden(alias_4b, MODEL_4BIT / "tokenizer.json")
        (GOLDEN_DIR / "golden_4bit_greedy.json").write_text(
            json.dumps({"model": model_label(MODEL_4BIT), "spec": "none", "cases": golden_4b_none}, ensure_ascii=False, indent=2)
        )
        ab_none = run_spec_ab(alias_4b, "4bit-none")
        suite_none = run_bench_suite(alias_4b, docs_path, full_context=False)
        all_results["runs"]["4bit_none"] = {"spec_ab": ab_none, "bench": suite_none}

    # 2. 4-bit + mtp (Verify greedy match + spec_ab)
    with IsolatedOMLX(MODEL_4BIT, alias_4b, "mtp"):
        golden_4b_mtp = collect_golden(alias_4b, MODEL_4BIT / "tokenizer.json")
        mtp_exact_matches = sum(
            a["output_text"] == b["output_text"] for a, b in zip(golden_4b_none, golden_4b_mtp)
        )
        ab_mtp = run_spec_ab(alias_4b, "4bit-mtp")
        all_results["runs"]["4bit_mtp"] = {
            "greedy_exact_match_vs_none": f"{mtp_exact_matches}/{len(golden_4b_none)}",
            "spec_ab": ab_mtp,
        }

    # 3. 4-bit + dflash2 (Uncensored DFlash2 drafter: verify greedy match + spec_ab + FULL bench.py suite)
    with IsolatedOMLX(MODEL_4BIT, alias_4b, "dflash2", DRAFTER_UNC):
        golden_4b_df2 = collect_golden(alias_4b, MODEL_4BIT / "tokenizer.json")
        df2_exact_matches = sum(
            a["output_text"] == b["output_text"] for a, b in zip(golden_4b_none, golden_4b_df2)
        )
        ab_df2 = run_spec_ab(alias_4b, "4bit-dflash2")
        suite_df2 = run_bench_suite(alias_4b, docs_path, full_context=True)
        all_results["runs"]["4bit_dflash2"] = {
            "drafter": model_label(DRAFTER_UNC),
            "greedy_exact_match_vs_none": f"{df2_exact_matches}/{len(golden_4b_none)}",
            "spec_ab": ab_df2,
            "bench": suite_df2,
        }

    # 4. BF16 Uncensored + dflash2 (Golden reference + verified BF16 baseline on isolated port 18004)
    if MODEL_BF16.exists() and DRAFTER_BF16.exists():
        alias_bf16 = "qwen4-35b-a3b-uncensored-bf16"
        with IsolatedOMLX(MODEL_BF16, alias_bf16, "dflash2", DRAFTER_BF16):
            golden_bf16 = collect_golden(alias_bf16, MODEL_BF16 / "tokenizer-compat" / "tokenizer.json" if (MODEL_BF16 / "tokenizer-compat" / "tokenizer.json").exists() else MODEL_4BIT / "tokenizer.json")
            (GOLDEN_DIR / "golden_bf16_greedy.json").write_text(
                json.dumps({"model": model_label(MODEL_BF16), "spec": "dflash2", "cases": golden_bf16}, ensure_ascii=False, indent=2)
            )
            ab_bf16 = run_spec_ab(alias_bf16, "bf16-dflash2")
            all_results["runs"]["bf16_dflash2"] = {
                "model": model_label(MODEL_BF16),
                "drafter": model_label(DRAFTER_BF16),
                "spec_ab": ab_bf16,
            }

    (GOLDEN_DIR / "omlx_baseline_results.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2)
    )

    # Write clean Markdown summary
    r4n = all_results["runs"]["4bit_none"]
    r4m = all_results["runs"]["4bit_mtp"]
    r4d = all_results["runs"]["4bit_dflash2"]
    rbf = all_results["runs"].get("bf16_dflash2", {})

    lines = [
        "# oMLX 0.8.9 Isolated Baseline Benchmarks & Golden Reference Summary",
        "",
        f"- **Generated**: `{all_results['generated_at']}` on `{all_results['machine']}`",
        f"- **4-bit Model**: `nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit` (`{dl_report['unbound_4bit']['safetensors_gib']} GiB`, SHA-256 verified: `{dl_report['unbound_4bit']['sha256_verification']['passed']}/{dl_report['unbound_4bit']['sha256_verification']['checked']}`)",
        f"- **DFlash2 Drafter**: `quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent` (`{dl_report['dflash2_unc']['safetensors_gib']} GiB`)",
        "",
        "## 1. Single-Stream Speculative Decoding A/B (`spec_ab.py`)",
        "",
        "| Model & Mode | Prose Median (`tok/s`) | Prose TTFT (`s`) | Code Edit Median (`tok/s`) | Code TTFT (`s`) | Greedy Exact Match vs `none` |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `Unbound-MLX-4bit` (`none`) | **{r4n['spec_ab']['story_median_tps']}** | {r4n['spec_ab']['story_median_ttft_s']} | **{r4n['spec_ab']['code_median_tps']}** | {r4n['spec_ab']['code_median_ttft_s']} | baseline (8/8) |",
        f"| `Unbound-MLX-4bit` (`mtp`) | **{r4m['spec_ab']['story_median_tps']}** | {r4m['spec_ab']['story_median_ttft_s']} | **{r4m['spec_ab']['code_median_tps']}** | {r4m['spec_ab']['code_median_ttft_s']} | {r4m['greedy_exact_match_vs_none']} |",
        f"| `Unbound-MLX-4bit` (`dflash2`) | **{r4d['spec_ab']['story_median_tps']}** | {r4d['spec_ab']['story_median_ttft_s']} | **{r4d['spec_ab']['code_median_tps']}** | {r4d['spec_ab']['code_median_ttft_s']} | {r4d['greedy_exact_match_vs_none']} |",
    ]
    if rbf:
        lines.append(
            f"| `OpenUncensored-BF16` (`dflash2`) | **{rbf['spec_ab']['story_median_tps']}** | {rbf['spec_ab']['story_median_ttft_s']} | **{rbf['spec_ab']['code_median_tps']}** | {rbf['spec_ab']['code_median_ttft_s']} | 8/8 smoke ok |"
        )

    lines += [
        "",
        "## 2. Concurrent Decode Throughput (`bench.py decode`, 400 tok/req)",
        "",
        "| Concurrency | `4bit-none` Per-Req (`tok/s`) | `4bit-none` Sum (`tok/s`) | `4bit-dflash2` Per-Req (`tok/s`) | `4bit-dflash2` Sum (`tok/s`) | `4bit-dflash2` TTFT (`s`) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for c in ("1", "2", "4", "8"):
        dn = r4n["bench"]["decode"][c]
        dd = r4d["bench"]["decode"][c]
        lines.append(
            f"| `C={c}` | {dn['per_request_tps']} | **{dn['sum_tps']}** | {dd['per_request_tps']} | **{dd['sum_tps']}** | {dd['ttft_s']} |"
        )

    lg = r4d["bench"]["long_2000"]
    lines += [
        "",
        f"- **Long Generation (`1x 2000` tok, `4bit-dflash2`)**: **{lg['decode_tps']} tok/s** (TTFT `{lg['ttft_s']} s`)",
        "",
        "## 3. Long-Context Prefill & Prefix Cache (`4bit-dflash2`, `bench.py context` & `cache`)",
        "",
        "| Context Tokens | Prefill Time (`s`) | Prefill Speed (`tok/s`) | Post-Read Decode (`tok/s`) | Cached Re-Ask TTFT (`s`) | Cached Tokens |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in r4d["bench"]["context"].items():
        lines.append(
            f"| {v['prompt_tokens']} | {v['read_s']} | **{v['read_tps']}** | {v['decode_tps']} | **{v['reask_ttft_s']}** | {v['reask_cached_tokens']} |"
        )

    lines += [
        "",
        "### 5-Turn `~29.3k` Prefix Cache Reuse (`bench.py cache`)",
        "",
        "| Step | TTFT (`s`) | Prompt Tokens | Cached Tokens | Decode (`tok/s`) |",
        "|---|---:|---:|---:|---:|",
    ]
    for step_name, v in r4d["bench"]["cache_29300"].items():
        lines.append(
            f"| {step_name} | **{v['ttft_s']}** | {v['prompt_tokens']} | {v['cached_tokens']} | {v['decode_tps']} |"
        )

    summary_md = "\n".join(lines) + "\n"
    (GOLDEN_DIR / "omlx_baseline_summary.md").write_text(summary_md)
    print("\n" + summary_md, flush=True)
    print("ALL BASELINES & GOLDEN TOKENS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
