#!/usr/bin/env python3
"""Direct greedy C ABI benchmark. Run from the repository root after make lib.

python3 bench/paired_c12.py --pack 4bit --output bench/results/c12_4bit.json
python3 bench/paired_c12.py --pack bf16 --output bench/results/c12_bf16.json

C=1 uses the first prompt of each C=2 pair. Decode timing begins when both
requests have their first token and includes any tail after one request ends.
The JSON includes all prompts and SHA-256 hashes of little-endian int32 IDs.
"""
import argparse
import ctypes as ct
import hashlib
import json
import statistics
import struct
import time
from pathlib import Path

from bench_100x_suite import CODE_TEMPLATE_200

PACKS = {"4bit": "models/qwen4-unbound-4bit-dflash2.sfpack",
         "bf16": "models/qwen4-openuncensored-bf16-dflash2.sfpack"}
MODES = {"none": 1, "dflash2": 3, "tree": 4}
IGNORE_EOS, NO_PREFIX_CACHE, NO_SAM_COPY = 2, 4, 8


def cases():
    p = json.loads(Path("tests/golden/http_prompts.json").read_text(encoding="utf-8"))
    refactor = ("Rename `lookup_entry` to `find_block`, `insert_entry` to `put_block`, and `BlockCacheStats` "
                "to `ShardCacheMetrics` everywhere in this C++20 file. Output only the updated ```cpp block.\n\n"
                + CODE_TEMPLATE_200)
    return {
        "story": (256, True, [p["story"], p["story"].replace("Mars", "Venus")]),
        "general": (256, True, p["batch"][:2]),
        "python": (256, True, [p["batch"][2], p["batch"][2].replace("LRU", "LFU")]),
        "refactor": (512, False, [refactor, refactor.replace("find_block", "fetch_block")
                                   .replace("put_block", "save_block").replace("ShardCacheMetrics", "CacheMetrics")]),
        "rename": (900, False, [p["code"], p["code"].replace("parse_record", "parse_entry")]),
    }


# Mirror include/sf_abi.h. Checking the public structure sizes catches ABI drift.
U8, U32, U64, I32, Size = ct.c_uint8, ct.c_uint32, ct.c_uint64, ct.c_int32, ct.c_size_t
Engine, IDs = ct.c_void_p, ct.POINTER(I32)


def fields(kind, names):
    return [(name, kind) for name in names.split()]


class Config(ct.Structure):
    _fields_ = (fields(U32, "abi_version max_slots max_model_len kv_pool_tokens max_radix_checkpoints "
                           "spec_mode max_verify_rows_c1 prefill_chunk_size")
                + fields(ct.c_char_p, "model_path draft_model_path tokenizer_path binary_archive_path")
                + fields(U8, "enable_radix_cache enable_sam_and_copy quantize_drafter_q4 gdn_state_bf16_ckpt")
                + [("reserved", U8 * 4)])


class Request(ct.Structure):
    _fields_ = (fields(U64, "request_id seed cache_salt_hash") + fields(ct.c_float, "temperature top_p")
                + fields(I32, "top_k max_tokens") + fields(U32, "flags spec_mode_override")
                + [("prediction_tokens", IDs)] + fields(U32, "prediction_len reserved"))


class Info(ct.Structure):
    _fields_ = (fields(U32, "abi_version vocab_size max_slots max_model_len kv_pool_tokens active_spec_mode")
                + fields(U64, "capabilities model_bytes_mapped draft_bytes_mapped")
                + fields(ct.c_char * 64, "engine_name model_name"))


class Message(ct.Structure):
    _fields_ = fields(ct.c_char_p, "role content")


class Token(ct.Structure):
    _fields_ = [("request_id", U64), ("token_id", I32)] + fields(U8, "is_finished finish_reason draft_source reserved")


class Metrics(ct.Structure):
    _fields_ = (fields(U64, "steps_total prefill_tokens_total cached_prefix_tokens_total emitted_tokens_total "
                           "draft_proposed_total draft_accepted_total dflash_accepted_total sam_accepted_total "
                           "copy_accepted_total radix_cache_hits radix_cache_misses")
                + fields(U32, "active_slots kv_used_pages kv_total_pages radix_cached_nodes")
                + fields(ct.c_double, "total_prefill_gpu_ms total_decode_gpu_ms total_draft_gpu_ms"))


def load_library(path):
    if [ct.sizeof(c) for c in (Config, Request, Info, Message, Token, Metrics)] != [72, 64, 176, 16, 16, 128]:
        raise RuntimeError("Unsupported C ABI layout")
    lib = ct.CDLL(str(path.resolve()))

    def check(status, fn, args):
        if status:
            raise RuntimeError(f"{fn.__name__} returned {status}")
        return status

    for name, signature in {
        "create": [ct.POINTER(Config), ct.POINTER(Engine)],
        "info": [Engine, ct.POINTER(Info)],
        "reset_cache": [Engine],
        "encode_chat": [Engine, ct.POINTER(Message), Size, ct.c_int, IDs, Size, ct.POINTER(Size)],
        "submit": [Engine, ct.POINTER(Request), IDs, Size, ct.POINTER(U32)],
        "step": [Engine, ct.POINTER(Token), Size, ct.POINTER(Size)],
        "metrics": [Engine, ct.POINTER(Metrics)],
    }.items():
        func = getattr(lib, "sf_engine_" + name)
        func.argtypes, func.restype, func.errcheck = signature, ct.c_int, check
    lib.sf_engine_destroy.argtypes = [Engine]
    lib.sf_engine_destroy.restype = None
    return lib


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def run_pair(lib, engine, base, prompts, limit, flags, *, sampler=(0, 1, 0), mode=0, capture=None):
    # Clear the cross-request recycler even with prompt caching disabled.
    lib.sf_engine_reset_cache(engine)
    outputs = [[] for _ in prompts]
    streams = []
    done = set()
    for i, text in enumerate(prompts):
        msg = Message(b"user", text.encode("utf-8"))
        ids, size = (I32 * 4096)(), Size()
        lib.sf_engine_encode_chat(engine, ct.byref(msg), 1, 0, ids, len(ids), ct.byref(size))
        req = Request(request_id=base + i, seed=42, max_tokens=limit, flags=flags, spec_mode_override=mode,
                      temperature=sampler[0], top_p=sampler[1], top_k=sampler[2])
        lib.sf_engine_submit(engine, ct.byref(req), ids, size.value, None)
        streams.append(dict(prompt_tokens=size.value, prompt_sha256=digest(ids[:size.value])))

    tokens, count = (Token * 256)(), Size()

    def step():
        lib.sf_engine_step(engine, tokens, len(tokens), ct.byref(count))
        for t in tokens[:count.value]:
            i = t.request_id - base
            if not 0 <= i < len(prompts) or i in done:
                raise RuntimeError(f"Unexpected request ID {t.request_id}")
            if t.token_id >= 0:
                outputs[i].append(t.token_id)
            if t.is_finished:
                if t.finish_reason not in (1, 2):
                    raise RuntimeError(f"Unexpected finish reason {t.finish_reason}")
                streams[i]["finish_reason"] = "length" if t.finish_reason == 2 else "stop"
                done.add(i)

    # Each prefill can span multiple steps. Require one initial token per stream.
    while not all(outputs):
        step()
        if done or any(len(o) > 1 for o in outputs):
            raise RuntimeError("Expected exactly one prefill token per stream before decode")
    before, after = Metrics(), Metrics()
    lib.sf_engine_metrics(engine, ct.byref(before))
    start = time.perf_counter()
    active_s, active_n = None, None
    while len(done) < len(prompts):
        step()
        if not count.value:
            raise RuntimeError("Empty step during decode")
        if done and active_s is None:
            active_s = time.perf_counter() - start
            active_n = sum(len(o) - 1 for o in outputs)
    elapsed = time.perf_counter() - start
    lib.sf_engine_metrics(engine, ct.byref(after))

    if capture is not None:
        capture.extend(outputs)
    for stream, ids in zip(streams, outputs):
        stream.update(tokens=len(ids), output_sha256=digest(ids))
    n = sum(len(o) - 1 for o in outputs)
    if n != after.emitted_tokens_total - before.emitted_tokens_total or after.active_slots:
        raise RuntimeError("Engine counters do not match completed requests")
    counters = {name: getattr(after, name) - getattr(before, name) for name in (
        "steps_total", "draft_proposed_total", "draft_accepted_total", "dflash_accepted_total",
        "copy_accepted_total", "sam_accepted_total", "total_decode_gpu_ms", "total_draft_gpu_ms")}
    return dict(streams=streams, decode_tokens=n, decode_s=elapsed, aggregate_decode_tps=n / elapsed,
                all_active_tokens=active_n, all_active_s=active_s, all_active_tps=active_n / active_s,
                tokens_per_step=n / counters["steps_total"], counters=counters)


def parity(lib, engine, workloads, pack):
    """Report first divergence against the same seed with speculation off.

    Different verify widths can change reductions in the target. Exact
    matching given fixed logits does not imply identical generated strings.
    """
    rows = []
    rid = 10
    for name in ("story", "general"):
        for c in (1, 2):
            for sampling in ((0, 1, 0), (1, 1, 0), (1, 0.9, 40)):
                outputs = []
                for mode in (MODES["none"], MODES["tree"]):
                    ids = []
                    run_pair(lib, engine, rid, workloads[name][2][:c], 32, IGNORE_EOS | NO_PREFIX_CACHE,
                             mode=mode, sampler=sampling, capture=ids)
                    rid += c
                    if any(len(stream) != 32 for stream in ids):
                        raise ValueError("Expected 32 tokens per stream")
                    outputs.append(ids)
                for index, (a, b) in enumerate(zip(*outputs)):
                    prefix = next((i for i in range(32) if a[i] != b[i]), 32)
                    if not prefix:
                        raise ValueError("First token changed before verification")
                    rows.append(dict(case=name, concurrency=c, slot=index, temperature=sampling[0],
                                     top_p=sampling[1], top_k=sampling[2], common_prefix=prefix,
                                     none_sha256=digest(a), tree_sha256=digest(b)))
    print(f"{pack} identical transcripts {sum(r['common_prefix']==32 for r in rows)}/{len(rows)}")
    return dict(pack=pack, seed=42, tokens=32, rows=rows)


def main():
    workloads = cases()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=PACKS, required=True)
    parser.add_argument("--full-context", action="store_true",
                        help="Use the HTTP benchmark's 64 slots, 1M window and 1M KV pool")
    parser.add_argument("--library", type=Path, default=Path("build/libsuperfast.dylib"))
    parser.add_argument("--max-verify-rows", type=int, choices=range(1, 49), default=48)
    parser.add_argument("--mode", choices=MODES, default="tree")
    parser.add_argument("--cases", nargs="+", choices=workloads, default=list(workloads))
    parser.add_argument("--concurrency", nargs="+", type=int, choices=[1, 2], default=[1, 2])
    parser.add_argument("--tokens", type=int, help="Override every workload's default token limit")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-sam-copy", action="store_true")
    parser.add_argument("--parity", action="store_true",
                        help="Compare 32-token prefixes for NONE vs tree across greedy and sampled requests")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.parity and args.mode != "tree":
        parser.error("--parity uses --mode tree")
    if args.repeats < 1 or (args.tokens is not None and not 2 <= args.tokens <= 4096):
        parser.error("Use at least one repeat and a token limit from 2 to 4096")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(pack=args.pack, mode=args.mode, max_verify_rows=args.max_verify_rows, temperature=0, top_p=1, top_k=0, seed=42,
                  enable_thinking=False, no_prefix_cache=True, no_sam_copy=args.no_sam_copy,
                  hash_format="SHA-256 of little-endian int32 token IDs including first token",
                  timing="After every stream has one token until all finish, excluding the first token of each",
                  pairs={}, runs=[])
    lib = load_library(args.library)
    cfg = Config(abi_version=1, max_slots=64 if args.full_context else 2,
                 max_model_len=1048576 if args.full_context else 8192,
                 kv_pool_tokens=1048576 if args.full_context else 32768,
                 spec_mode=MODES[args.mode], max_verify_rows_c1=args.max_verify_rows,
                 prefill_chunk_size=0 if args.full_context else 1024,
                 model_path=PACKS[args.pack].encode(), binary_archive_path=str(args.output.parent / "c12.binarch").encode(),
                 enable_sam_and_copy=1, quantize_drafter_q4=1)
    engine = Engine()
    lib.sf_engine_create(ct.byref(cfg), ct.byref(engine))
    try:
        info = Info()
        lib.sf_engine_info(engine, ct.byref(info))
        report.update(max_slots=info.max_slots, max_model_len=info.max_model_len, kv_pool_tokens=info.kv_pool_tokens)
        if info.active_spec_mode != cfg.spec_mode:
            raise RuntimeError(f"Engine selected mode {info.active_spec_mode}, expected {cfg.spec_mode}")
        run_pair(lib, engine, 1, ["List the months of the year in order."], 16, IGNORE_EOS | NO_PREFIX_CACHE)
        if args.parity:
            result = parity(lib, engine, workloads, args.pack)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            return
        base = 2
        for case in args.cases:
            default_limit, ignore_eos, prompts = workloads[case]
            limit = args.tokens or default_limit
            flags = NO_PREFIX_CACHE | (IGNORE_EOS if ignore_eos else 0) | (NO_SAM_COPY if args.no_sam_copy else 0)
            report["pairs"][case] = dict(prompts=prompts, max_tokens=limit, ignore_eos=ignore_eos)
            for c in args.concurrency:
                runs = []
                for _ in range(args.repeats):
                    runs.append(run_pair(lib, engine, base, prompts[:c], limit, flags))
                    base += c
                rate = statistics.median(row["aggregate_decode_tps"] for row in runs)
                report["runs"].append(dict(case=case, concurrency=c, median_aggregate_decode_tps=rate, runs=runs))
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"{args.pack} {args.mode} {case} C={c} {rate:.2f} aggregate decode tok/s", flush=True)
    finally:
        lib.sf_engine_destroy(engine)


if __name__ == "__main__":
    main()
