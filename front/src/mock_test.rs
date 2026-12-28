//! Built-in `--mock-test` and `cargo test` end-to-end FFI + HTTP/SSE + `C=64` concurrency verifier.
//!
//! Compiles a tiny C11 mock `libsuperfast.dylib` against `include/sf_abi.h` in the temporary directory, loads it
//! via POSIX `dlopen`, boots the full HTTP server on an ephemeral loopback port, and verifies:
//!   1. Exact C11 <-> Rust `#[repr(C)]` struct layout & ABI version handshake
//!   2. `/health`, `/v1/models`, `/metrics`, `/tokenize`, `/detokenize`, `/cache/reset`
//!   3. OpenAI `/v1/chat/completions` streaming SSE + non-streaming JSON + `cached_tokens`
//!      prefix-cache accounting + `ignore_eos` + `enable_thinking` + `prediction` tokens
//!   4. Multi-byte UTF-8 Chinese characters split across separate speculative `sf_engine_step`s
//!   5. OpenAI `/v1/responses` (streaming & `previous_response_id`) and Anthropic `/v1/messages` SSE
//!   6. `C=64` simultaneous streaming HTTP connections with multi-token speculative step bursts!
//!   7. Native Qwen4 tool calls and results across all three APIs, including split XML tags

use crate::api::{handle_connection, ServerContext};
use crate::engine_loop::RunningEngine;
use crate::ffi::{self, EngineInitOptions, LoadedEngine, SF_SPEC_DFLASH2_TREE};
use crate::http::serve_listener;
use crate::json::JsonVal;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const MOCK_C_SOURCE: &str = r#"
#include "sf_abi.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

_Static_assert(sizeof(sf_init_cfg_t) == 72, "ABI v1 init size");
_Static_assert(offsetof(sf_init_cfg_t, backend_mode) == 68, "ABI v1 backend offset");
_Static_assert(sizeof(sf_engine_info_t) == 176, "ABI v1 engine info size");

// Byte-level BPE mock: token 1000 + b represents raw byte `b` (0..255).
// Allows testing exact arbitrary UTF-8 multi-byte boundaries split across steps!
#define BYTE_TOK_BASE 1000

typedef struct mock_slot_t {
    int      active;
    uint64_t request_id;
    int32_t  max_tokens;
    int32_t  emitted;
    uint32_t flags;
    uint32_t pred_len;
    int      enable_thinking;
    int      sent_think_end;
    const char* script;
    int      script_len;
} mock_slot_t;

struct sf_engine_t {
    sf_engine_info_t info;
    sf_metrics_t     metrics;
    mock_slot_t      slots[64];
    int32_t          last_prefix[4096];
    size_t           last_prefix_len;
    uint8_t          radix_enabled;
};

sf_status_t sf_engine_create(const sf_init_cfg_t* cfg, sf_engine_t** out_engine) {
    if (!cfg || !out_engine) return SF_ERR_INVALID_ARG;
    if (cfg->abi_version != SF_ABI_VERSION) return SF_ERR_ABI_MISMATCH;
    if (cfg->backend_mode > SF_BACKEND_METAL) return SF_ERR_INVALID_ARG;
    if (cfg->max_slots == 0 || cfg->max_slots > 64) return SF_ERR_INVALID_ARG;

    sf_engine_t* e = (sf_engine_t*)calloc(1, sizeof(sf_engine_t));
    if (!e) return SF_ERR_OUT_OF_MEMORY;

    e->info.abi_version = SF_ABI_VERSION;
    e->info.vocab_size = 248320;
    e->info.max_slots = cfg->max_slots;
    e->info.max_model_len = cfg->max_model_len ? cfg->max_model_len : 1048576;
    e->info.kv_pool_tokens = cfg->kv_pool_tokens ? cfg->kv_pool_tokens : 1048576;
    e->info.active_spec_mode = cfg->spec_mode;
    e->info.capabilities = SF_CAP_QUANT_AFFINE | SF_CAP_DFLASH2 | SF_CAP_MTP |
                           SF_CAP_SKELETON_SAM | SF_CAP_COPY_DRAFTER |
                           SF_CAP_RADIX_CACHE | SF_CAP_G15D_REG_DIRECT;
    if (cfg->backend_mode != SF_BACKEND_METAL) e->info.capabilities |= SF_CAP_DIRECT_M5;
    e->info.model_bytes_mapped = 32645577730ULL;
    e->info.draft_bytes_mapped = 790326352ULL;
    snprintf(e->info.engine_name, sizeof(e->info.engine_name), "superfast-metal4-mock-v0.1");
    snprintf(e->info.model_name, sizeof(e->info.model_name), "qwen4-35b-a3b-unbound-4bit");
    e->metrics.kv_total_pages = (e->info.kv_pool_tokens + 63u) / 64u;
    e->radix_enabled = cfg->enable_radix_cache;

    *out_engine = e;
    return SF_OK;
}

void sf_engine_destroy(sf_engine_t* engine) {
    free(engine);
}

sf_status_t sf_engine_info(const sf_engine_t* engine, sf_engine_info_t* out_info) {
    if (!engine || !out_info) return SF_ERR_INVALID_ARG;
    *out_info = engine->info;
    return SF_OK;
}

sf_status_t sf_engine_metrics(const sf_engine_t* engine, sf_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return SF_ERR_INVALID_ARG;
    *out_metrics = engine->metrics;
    return SF_OK;
}

sf_status_t sf_engine_runtime_metrics(const sf_engine_t* engine, sf_runtime_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return SF_ERR_INVALID_ARG;
    *out_metrics = (sf_runtime_metrics_t) {
        .ll12_direct_dispatches = (engine->info.capabilities & SF_CAP_DIRECT_M5) ? 11 : 0,
        .ll12_group_dispatches = 12,
        .ll12_tiled_dispatches = 13,
        .ple_host_gather_us = 15,
        .ple_wait_before_commit_us = 16,
        .ple_rows = engine->metrics.prefill_tokens_total,
        .ll12_resident_bytes = 48000000000ULL,
        .metal_allocated_bytes = 82000000000ULL,
        .metal_current_allocated_bytes = 82100000000ULL,
        .kv_pool_bytes = 13000000000ULL,
        .scratch_bytes = 512000000ULL,
        .mtp_prefix_resumes = 25,
        .mtp_prefix_fallbacks = 26,
        .max_verify_slots = 27,
        .max_verify_rows = 28,
        .ple_prefetched_rows = 29,
        .ll12_routed_bytes = 30,
    };
    return SF_OK;
}

sf_status_t sf_engine_reset_cache(sf_engine_t* engine) {
    if (!engine) return SF_ERR_INVALID_ARG;
    engine->last_prefix_len = 0;
    engine->metrics.radix_cached_nodes = 0;
    return SF_OK;
}

sf_status_t sf_engine_tokenize(
    const sf_engine_t* engine,
    const char* text,
    size_t text_bytes,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
) {
    if (!engine || !out_len) return SF_ERR_INVALID_ARG;
    *out_len = text_bytes;
    if (!out_tokens || max_out < text_bytes) return SF_OK;
    for (size_t i = 0; i < text_bytes; ++i) {
        out_tokens[i] = BYTE_TOK_BASE + (int32_t)((unsigned char)text[i]);
    }
    return SF_OK;
}

sf_status_t sf_engine_tokenize_ordinary(
    const sf_engine_t* engine, const char* text, size_t text_bytes,
    int32_t* out_tokens, size_t max_out, size_t* out_len
) {
    return sf_engine_tokenize(engine, text, text_bytes, out_tokens, max_out, out_len);
}

sf_status_t sf_engine_encode_chat(
    const sf_engine_t* engine,
    const sf_chat_msg_t* messages,
    size_t num_messages,
    int enable_thinking,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
) {
    if (!engine || (!messages && num_messages > 0) || !out_len) return SF_ERR_INVALID_ARG;
    char buf[16384];
    size_t pos = 0;
    if (!enable_thinking) {
        pos += (size_t)snprintf(buf + pos, sizeof(buf) - pos,
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n");
    }
    for (size_t i = 0; i < num_messages && pos + 64 < sizeof(buf); ++i) {
        const char* r = messages[i].role ? messages[i].role : "user";
        const char* c = messages[i].content ? messages[i].content : "";
        size_t clen = strlen(c);
        if (pos + clen + 32 >= sizeof(buf)) clen = sizeof(buf) - pos - 32;
        pos += (size_t)snprintf(buf + pos, sizeof(buf) - pos, "<|im_start|>%s\n", r);
        memcpy(buf + pos, c, clen);
        pos += clen;
        pos += (size_t)snprintf(buf + pos, sizeof(buf) - pos, "<|im_end|>\n");
    }
    if (enable_thinking) {
        pos += (size_t)snprintf(buf + pos, sizeof(buf) - pos, "<|im_start|>assistant\n<think>\n");
    } else {
        pos += (size_t)snprintf(buf + pos, sizeof(buf) - pos, "<|im_start|>assistant\n<think></think>");
    }
    return sf_engine_tokenize(engine, buf, pos, out_tokens, max_out, out_len);
}

sf_status_t sf_engine_detokenize(
    const sf_engine_t* engine,
    const int32_t* tokens,
    size_t num_tokens,
    char* out_utf8,
    size_t max_bytes,
    size_t* out_bytes
) {
    if (!engine || !out_bytes) return SF_ERR_INVALID_ARG;
    *out_bytes = num_tokens;
    if (!out_utf8 || max_bytes < num_tokens) return SF_OK;
    for (size_t i = 0; i < num_tokens; ++i) {
        int32_t t = tokens[i];
        if (t >= BYTE_TOK_BASE && t < BYTE_TOK_BASE + 256) {
            out_utf8[i] = (char)(t - BYTE_TOK_BASE);
        } else {
            out_utf8[i] = '?';
        }
    }
    return SF_OK;
}

// Use native marker IDs for Bash and ordinary byte tokens for Ping. Five-token
// bursts must hold back partial tags, including the closing tag of the last call.
#define BASH_CALL "\001\n<function=Bash>\n<parameter=command>\npwd\n</parameter>\n</function>\n\002"
static const char* tool_script(const int32_t* ids, size_t n, int thinking) {
    int starts = 0, ends = 0, results = 0;
    const char result[] = "tool\nOK\n";
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] == 248058) starts++;
        if (ids[i] == 248059) ends++;
        if (ids[i] != 248045 || n - i < sizeof(result) + 1) continue;
        size_t j = 0;
        while (j < sizeof(result) - 1 && ids[i + 1 + j] == BYTE_TOK_BASE + result[j]) ++j;
        if (j == sizeof(result) - 1 && ids[i + 1 + j] == 248046) results++;
    }
    if (!starts && !ends && !results) return NULL;
    if (starts != ends || starts != results + 1) return "Malformed tool history";
    if (results) return "Result OK";
    if (!thinking) return BASH_CALL;
    return "Plan\003Checking." BASH_CALL "<tool_call>\n<function=Ping>\n</function>\n</tool_call>";
}

sf_status_t sf_engine_submit(
    sf_engine_t* engine,
    const sf_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    uint32_t* out_cached_tokens
) {
    if (!engine || !params || (!prompt_tokens && prompt_len > 0)) return SF_ERR_INVALID_ARG;
    if (params->max_tokens <= 0) return SF_ERR_INVALID_ARG;
    if (prompt_len + (size_t)params->max_tokens + 64u > engine->info.max_model_len) {
        return SF_ERR_INVALID_ARG;
    }
    int slot_idx = -1;
    for (uint32_t i = 0; i < engine->info.max_slots; ++i) {
        if (!engine->slots[i].active) {
            slot_idx = (int)i;
            break;
        }
    }
    if (slot_idx < 0) return SF_ERR_ADMISSION_FULL;

    uint32_t cached = 0;
    if (engine->radix_enabled && !(params->flags & SF_REQ_FLAG_NO_PREFIX_CACHE)) {
        size_t lim = prompt_len < engine->last_prefix_len ? prompt_len : engine->last_prefix_len;
        if (lim > 4096) lim = 4096;
        while (cached < lim && prompt_tokens[cached] == engine->last_prefix[cached]) {
            cached++;
        }
        // Keep at least 1 uncached token for target logits, matching real prefix cache behavior
        if (cached >= prompt_len && prompt_len > 0) {
            cached = (uint32_t)(prompt_len - 1);
        }
        if (cached > 0) {
            engine->metrics.radix_cache_hits++;
        } else {
            engine->metrics.radix_cache_misses++;
        }
        size_t save_n = prompt_len < 4096 ? prompt_len : 4096;
        memcpy(engine->last_prefix, prompt_tokens, save_n * sizeof(int32_t));
        engine->last_prefix_len = save_n;
        engine->metrics.radix_cached_nodes = 1;
    }

    if (out_cached_tokens) *out_cached_tokens = cached;
    engine->metrics.cached_prefix_tokens_total += cached;
    engine->metrics.prefill_tokens_total += (prompt_len - cached);
    engine->metrics.total_prefill_gpu_ms += 0.25;

    mock_slot_t* s = &engine->slots[slot_idx];
    s->active = 1;
    s->request_id = params->request_id;
    s->max_tokens = params->max_tokens > 0 ? params->max_tokens : 16;
    s->emitted = 0;
    s->flags = params->flags;
    s->pred_len = params->prediction_len;
    s->enable_thinking = (params->flags & SF_REQ_FLAG_ENABLE_THINKING) ? 1 : 0;
    s->sent_think_end = 0;
    s->script = tool_script(prompt_tokens, prompt_len, s->enable_thinking);
    s->script_len = s->script ? (int)strlen(s->script) : 0;
    engine->metrics.active_slots++;
    return SF_OK;
}

sf_status_t sf_engine_cancel(sf_engine_t* engine, uint64_t request_id) {
    if (!engine) return SF_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < engine->info.max_slots; ++i) {
        if (engine->slots[i].active && engine->slots[i].request_id == request_id) {
            engine->slots[i].active = 0;
            if (engine->metrics.active_slots > 0) engine->metrics.active_slots--;
            return SF_OK;
        }
    }
    return SF_ERR_NOT_FOUND;
}

sf_status_t sf_engine_abort_all(sf_engine_t* engine) {
    if (!engine) return SF_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < 64; ++i) engine->slots[i].active = 0;
    engine->metrics.active_slots = 0;
    return SF_OK;
}

// Payload includes a 3-byte UTF-8 Chinese char "中" (0xE4 0xB8 0xAD) deliberately split across step boundary!
static const unsigned char PAYLOAD[] = {
    'P', 'a', 'r', 'i', 0xE4, 0xB8, 0xAD, '3', '9', '1', ' ', 'B', 'e', 'i', 'j', 'i', 'n', 'g', ' '
};

sf_status_t sf_engine_step(
    sf_engine_t* engine,
    sf_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
) {
    if (!engine || !out_tokens || !out_count) return SF_ERR_INVALID_ARG;
    size_t written = 0;
    engine->metrics.steps_total++;
    engine->metrics.total_decode_gpu_ms += 0.5;
    engine->metrics.total_draft_gpu_ms += 0.1;

    for (uint32_t i = 0; i < engine->info.max_slots; ++i) {
        mock_slot_t* s = &engine->slots[i];
        if (!s->active) continue;

        // Emit 5 tokens per step (so byte 4=0xE4 is at end of step 1, and 0xB8,0xAD arrive in step 2!)
        int burst = s->pred_len > 0 ? 8 : 5;
        for (int b = 0; b < burst && written < max_out_tokens; ++b) {
            sf_step_token_t tok;
            memset(&tok, 0, sizeof(tok));
            tok.request_id = s->request_id;
            tok.draft_source = (b == 0) ? 0 : (s->pred_len > 0 ? 4 : 1);

            if (s->script) {
                unsigned char ch = s->script[s->emitted];
                tok.token_id = ch == 1 ? 248058 : ch == 2 ? 248059 :
                               ch == 3 ? 248069 : BYTE_TOK_BASE + ch;
            } else if (s->enable_thinking && !s->sent_think_end && s->emitted == 2) {
                tok.token_id = 248069; // </think>
                s->sent_think_end = 1;
            } else {
                unsigned char ch = PAYLOAD[(size_t)s->emitted % sizeof(PAYLOAD)];
                tok.token_id = BYTE_TOK_BASE + (int32_t)ch;
            }
            s->emitted++;
            engine->metrics.emitted_tokens_total++;
            if (b > 0) {
                engine->metrics.draft_proposed_total++;
                engine->metrics.draft_accepted_total++;
                if (s->pred_len > 0) engine->metrics.copy_accepted_total++;
                else engine->metrics.dflash_accepted_total++;
            }

            // Natural stop at 18 tokens when IGNORE_EOS is NOT set (if max_tokens > 18)
            int natural_eos = (!(s->flags & SF_REQ_FLAG_IGNORE_EOS)) && (s->emitted >= 18) && (s->max_tokens > 18);
            if (s->script ? s->emitted == s->script_len : natural_eos) {
                tok.is_finished = 1;
                tok.finish_reason = SF_FINISH_STOP;
                s->active = 0;
                if (engine->metrics.active_slots > 0) engine->metrics.active_slots--;
                out_tokens[written++] = tok;
                break;
            }
            if (s->emitted >= s->max_tokens) {
                tok.is_finished = 1;
                tok.finish_reason = SF_FINISH_LENGTH;
                s->active = 0;
                if (engine->metrics.active_slots > 0) engine->metrics.active_slots--;
                out_tokens[written++] = tok;
                break;
            }
            out_tokens[written++] = tok;
        }
    }
    *out_count = written;
    return SF_OK;
}
"#;

fn find_include_dir() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        // Support both bin/ and Cargo's nested target directories.
        for dir in exe.ancestors().skip(1) {
            let include = dir.join("include");
            if include.join("sf_abi.h").is_file() {
                return include;
            }
        }
    }
    PathBuf::from("include")
}

pub fn build_mock_dylib() -> Result<PathBuf, String> {
    let pid = std::process::id();
    let c_path = std::env::temp_dir().join(format!("sf_front_mock_{pid}.c"));
    let dylib_path = std::env::temp_dir().join(format!("sf_front_mock_{pid}.dylib"));
    std::fs::write(&c_path, MOCK_C_SOURCE)
        .map_err(|e| format!("failed to write {}: {e}", c_path.display()))?;

    let include_dir = find_include_dir();
    let status = Command::new("clang")
        .args([
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-dynamiclib",
            "-I",
        ])
        .arg(&include_dir)
        .arg(&c_path)
        .arg("-o")
        .arg(&dylib_path)
        .status()
        .map_err(|e| format!("failed to invoke clang for mock dylib: {e}"))?;

    let _ = std::fs::remove_file(&c_path);
    if !status.success() {
        return Err(format!("clang failed building {}", dylib_path.display()));
    }
    Ok(dylib_path)
}

fn raw_http_call(port: u16, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect mock server");
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).expect("write request");
    let mut resp_bytes = Vec::new();
    stream.read_to_end(&mut resp_bytes).expect("read response");
    let resp_str = String::from_utf8_lossy(&resp_bytes).into_owned();
    let (hdr, raw_body) = resp_str.split_once("\r\n\r\n").expect("HTTP header split");
    let status_code: u16 = hdr
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();

    let decoded_body = if hdr
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        decode_chunked_str(raw_body)
    } else {
        raw_body.to_string()
    };
    (status_code, decoded_body)
}

fn decode_chunked_str(mut s: &str) -> String {
    let mut out = String::new();
    while let Some((len_line, rest)) = s.split_once("\r\n") {
        let hex = len_line.split(';').next().unwrap_or("").trim();
        let Ok(n) = usize::from_str_radix(hex, 16) else {
            break;
        };
        if n == 0 {
            break;
        }
        out.push_str(&rest[..n]);
        s = &rest[n + 2..];
    }
    out
}

fn test_tool_roundtrips(port: u16) -> Result<(), String> {
    fn field<'a>(v: &'a JsonVal, k: &str) -> &'a str {
        v.get(k)
            .and_then(JsonVal::as_str)
            .unwrap_or_else(|| panic!("missing {k} in {v:?}"))
    }
    fn array<'a>(v: &'a JsonVal, k: &str) -> &'a [JsonVal] {
        v.get(k)
            .and_then(JsonVal::as_arr)
            .unwrap_or_else(|| panic!("missing {k} in {v:?}"))
    }
    let post = |path: &str, body: &str| {
        let (status, response) = raw_http_call(port, "POST", path, Some(body));
        assert_eq!(status, 200, "{path}: {response}");
        assert!(
            !response.contains("<tool_call>") && !response.contains("<function="),
            "{response}"
        );
        response
    };
    let json = |path: &str, body: &str| JsonVal::parse(&post(path, body));
    let stream = |path: &str, body: &str| {
        let response = post(path, body);
        if path == "/v1/chat/completions" {
            assert!(response.trim().ends_with("data: [DONE]"));
        }
        response
            .lines()
            .filter_map(|line| line.strip_prefix("data:"))
            .map(str::trim)
            .filter(|s| *s != "[DONE]")
            .map(JsonVal::parse)
            .collect::<Result<Vec<_>, _>>()
    };
    let user = r#"{"role":"user","content":"Use Bash for pwd"}"#;
    let args = JsonVal::parse(r#"{"command":"pwd"}"#)?;
    let empty = JsonVal::parse("{}")?;
    let schema = r#"{"type":"object","properties":{"command":{"type":"string"}}}"#;
    let anthropic = format!(
        r#"[{{"name":"Bash","input_schema":{schema}}},{{"name":"Ping","input_schema":{{"type":"object"}}}}]"#
    );
    let bash = format!(r#"{{"name":"Bash","parameters":{schema}}}"#);
    let chat = format!(
        r#"[{{"type":"function","function":{bash}}},{{"type":"function","function":{{"name":"Ping","parameters":{{"type":"object"}}}}}}]"#
    );
    let responses = format!(r#"[{{"type":"function","name":"Bash","parameters":{schema}}}]"#);

    // Replay real first-turn objects and IDs. The mock answers "Result OK" only if
    // the prompt has a native call pair in addition to the template and a tool turn.
    let request = format!(r#"{{"tools":{anthropic},"messages":[{user}]}}"#);
    let count = json("/v1/messages/count_tokens", &request)?;
    let disabled = json(
        "/v1/messages/count_tokens",
        &format!(
            r#"{{"tools":{anthropic},
        "tool_choice":{{"type":"none"}},"messages":[{user}]}}"#
        ),
    )?;
    let plain = json(
        "/v1/messages/count_tokens",
        &format!(r#"{{"messages":[{user}]}}"#),
    )?;
    assert_eq!(disabled.get("input_tokens"), plain.get("input_tokens"));
    assert!(
        count.get("input_tokens").and_then(JsonVal::as_i64).unwrap()
            > plain.get("input_tokens").and_then(JsonVal::as_i64).unwrap()
    );
    let first = json("/v1/messages", &request)?;
    let usage = first.get("usage").unwrap();
    let tokens = |key| usage.get(key).and_then(JsonVal::as_i64).unwrap_or_default();
    assert_eq!(
        count.get("input_tokens").and_then(JsonVal::as_i64),
        Some(tokens("input_tokens") + tokens("cache_read_input_tokens"))
    );
    assert_eq!(field(&first, "stop_reason"), "tool_use");
    let blocks = first.get("content").unwrap();
    let call = array(&first, "content")
        .iter()
        .find(|b| field(b, "type") == "tool_use")
        .unwrap();
    assert_eq!(field(call, "name"), "Bash");
    assert_eq!(call.get("input"), Some(&args));
    let id = field(call, "id");
    assert!(id.starts_with("toolu_sf_"));
    let reply = json(
        "/v1/messages",
        &format!(
            r#"{{"tools":{anthropic},"messages":[{user},
        {{"role":"assistant","content":{blocks}}},
        {{"role":"user","content":[{{"type":"tool_result","tool_use_id":"{id}","content":[{{"type":"text","text":"OK"}}]}}]}}]}}"#
        ),
    )?;
    assert_eq!(field(&reply, "stop_reason"), "end_turn");
    assert_eq!(field(&array(&reply, "content")[0], "text"), "Result OK");

    let first = json(
        "/v1/chat/completions",
        &format!(r#"{{"tools":{chat},"messages":[{user}]}}"#),
    )?;
    let choice = &array(&first, "choices")[0];
    assert_eq!(field(choice, "finish_reason"), "tool_calls");
    let message = choice.get("message").unwrap();
    assert_eq!(message.get("content"), Some(&JsonVal::Null));
    let call = &array(message, "tool_calls")[0];
    let id = field(call, "id");
    assert!(id.starts_with("call_sf_"));
    let function = call.get("function").unwrap();
    assert_eq!(field(function, "name"), "Bash");
    assert_eq!(JsonVal::parse(field(function, "arguments"))?, args);
    let reply = json(
        "/v1/chat/completions",
        &format!(
            r#"{{"tools":{chat},"messages":[
        {user},{message},{{"role":"tool","tool_call_id":"{id}","content":"OK"}}]}}"#
        ),
    )?;
    let choice = &array(&reply, "choices")[0];
    assert_eq!(field(choice, "finish_reason"), "stop");
    assert_eq!(
        field(choice.get("message").unwrap(), "content"),
        "Result OK"
    );

    let first = json(
        "/v1/responses",
        &format!(r#"{{"tools":{responses},"input":"Use Bash for pwd"}}"#),
    )?;
    let call = array(&first, "output")
        .iter()
        .find(|i| field(i, "type") == "function_call")
        .unwrap();
    assert_eq!(field(call, "name"), "Bash");
    assert_eq!(JsonVal::parse(field(call, "arguments"))?, args);
    let result = format!(
        r#"{{"type":"function_call_output","call_id":"{}","output":"OK"}}"#,
        field(call, "call_id")
    );
    for history in [
        format!(
            r#""previous_response_id":"{}","input":[{result}]"#,
            field(&first, "id")
        ),
        format!(r#""input":[{user},{call},{result}]"#),
    ] {
        let reply = json(
            "/v1/responses",
            &format!(r#"{{"tools":{responses},{history}}}"#),
        )?;
        assert_eq!(field(&reply, "output_text"), "Result OK");
    }

    // Stream a thinking block, text, a special-ID call and a fragmented byte call.
    let events = stream(
        "/v1/messages",
        &format!(
            r#"{{"stream":true,"thinking":{{"type":"enabled"}},
        "tools":{anthropic},"messages":[{user}]}}"#
        ),
    )?;
    let mut it = events.iter();
    assert_eq!(field(it.next().unwrap(), "type"), "message_start");
    let mut last_id = "";
    for (idx, kind) in ["thinking", "text", "tool_use", "tool_use"]
        .iter()
        .enumerate()
    {
        let event = it.next().unwrap();
        assert_eq!(field(event, "type"), "content_block_start");
        assert_eq!(
            event.get("index").and_then(JsonVal::as_i64),
            Some(idx as i64)
        );
        let block = event.get("content_block").unwrap();
        assert_eq!(field(block, "type"), *kind);
        let mut data = String::new();
        loop {
            let next = it.next().unwrap();
            assert_eq!(next.get("index"), event.get("index"));
            if field(next, "type") == "content_block_stop" {
                break;
            }
            assert_eq!(field(next, "type"), "content_block_delta");
            let delta = next.get("delta").unwrap();
            if idx >= 2 {
                assert_eq!(field(delta, "type"), "input_json_delta");
                data.push_str(field(delta, "partial_json"));
            } else if *kind == "thinking" && field(delta, "type") == "signature_delta" {
                assert!(!field(delta, "signature").is_empty());
            } else {
                data.push_str(field(delta, kind));
            }
        }
        match idx {
            0 => assert_eq!(data, "Plan"),
            1 => assert_eq!(data, "Checking."),
            _ => {
                let id = field(block, "id");
                assert!(id.starts_with("toolu_sf_") && id != last_id);
                last_id = id;
                assert_eq!(field(block, "name"), if idx == 2 { "Bash" } else { "Ping" });
                assert_eq!(block.get("input"), Some(&empty));
                assert_eq!(
                    &JsonVal::parse(&data)?,
                    if idx == 2 { &args } else { &empty }
                );
            }
        }
    }
    let terminal = it.next().unwrap();
    assert_eq!(field(terminal, "type"), "message_delta");
    assert_eq!(
        field(terminal.get("delta").unwrap(), "stop_reason"),
        "tool_use"
    );
    assert_eq!(field(it.next().unwrap(), "type"), "message_stop");
    assert!(it.next().is_none());

    let events = stream(
        "/v1/chat/completions",
        &format!(
            r#"{{"stream":true,"enable_thinking":true,
        "tools":{chat},"messages":[{user}]}}"#
        ),
    )?;
    let choices: Vec<_> = events.iter().flat_map(|e| array(e, "choices")).collect();
    assert_eq!(
        field(choices.last().unwrap(), "finish_reason"),
        "tool_calls"
    );
    let mut calls = Vec::new();
    let mut text = String::new();
    for choice in choices {
        let delta = choice.get("delta").unwrap();
        text.push_str(delta.get("content").and_then(JsonVal::as_str).unwrap_or(""));
        if let Some(items) = delta.get("tool_calls").and_then(JsonVal::as_arr) {
            calls.extend_from_slice(items);
        }
    }
    assert_eq!(text, "Checking.");
    assert_eq!(calls.len(), 2);
    assert_ne!(field(&calls[0], "id"), field(&calls[1], "id"));
    for (i, call) in calls.iter().enumerate() {
        assert_eq!(call.get("index").and_then(JsonVal::as_i64), Some(i as i64));
        assert!(field(call, "id").starts_with("call_sf_"));
        assert_eq!(field(call, "type"), "function");
        let f = call.get("function").unwrap();
        assert_eq!(field(f, "name"), if i == 0 { "Bash" } else { "Ping" });
        assert_eq!(
            &JsonVal::parse(field(f, "arguments"))?,
            if i == 0 { &args } else { &empty }
        );
    }

    let events = stream(
        "/v1/responses",
        &format!(r#"{{"stream":true,"tools":{responses},"input":"Use Bash for pwd"}}"#),
    )?;
    let last = events.last().unwrap();
    assert_eq!(field(last, "type"), "response.completed");
    let output = array(last.get("response").unwrap(), "output");
    let call = output
        .iter()
        .find(|i| field(i, "type") == "function_call")
        .unwrap();
    assert_eq!(field(call, "name"), "Bash");
    assert_eq!(JsonVal::parse(field(call, "arguments"))?, args);
    assert!(events
        .iter()
        .any(|e| field(e, "type") == "response.output_item.done" && e.get("item") == Some(call)));
    Ok(())
}

pub fn run_mock_self_test() -> Result<(), String> {
    println!("[mock-test] Compiling mock libsuperfast.dylib against include/sf_abi.h...");
    let dylib_path = build_mock_dylib()?;
    let res = run_suite_with_dylib(&dylib_path);
    let _ = std::fs::remove_file(&dylib_path);
    res
}

fn test_smaller_kv_pool(mut opts: EngineInitOptions) -> Result<(), String> {
    opts.kv_pool_tokens = 524_288;
    opts.max_slots = 8;
    opts.backend_mode = ffi::SF_BACKEND_METAL;
    let mut running = RunningEngine::start(Arc::new(LoadedEngine::load(&opts)?));
    let ctx = ServerContext::new(Arc::clone(&running.handle), None, &opts.model_path, 1.0);
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let port = listener.local_addr().unwrap().port();
    let call = |method: &str, path: &str, body: Option<&str>| {
        thread::scope(|scope| {
            scope.spawn(|| handle_connection(&ctx, listener.accept().unwrap().0));
            raw_http_call(port, method, path, body)
        })
    };
    for path in ["/health", "/metrics"] {
        let (status, body) = call("GET", path, None);
        assert_eq!(status, 200, "{path}: {body}");
        let reply = JsonVal::parse(&body)?;
        assert_eq!(
            reply.get("backend").and_then(JsonVal::as_str),
            Some("metal")
        );
        if path == "/health" {
            assert!(!has_direct_m5(&reply));
        } else {
            let count = reply.get("ll12_direct_dispatches").and_then(JsonVal::as_i64);
            assert_eq!(count, Some(0));
        }
    }
    let post = |path: &str, body: &str| call("POST", path, Some(body));
    let messages = r#"[{"role":"user","content":"small pool"}]"#;
    let (status, body) = post(
        "/v1/messages/count_tokens",
        &format!(r#"{{"messages":{messages}}}"#),
    );
    assert_eq!(status, 200);
    let n = JsonVal::parse(&body)?.get("input_tokens").and_then(JsonVal::as_i64).unwrap();
    let max = i64::from(opts.kv_pool_tokens) - n;
    let request = |count| format!(r#"{{"messages":{messages},"max_tokens":{count},"stream":true}}"#);
    let (status, body) = post("/v1/messages", &request(max));
    assert_eq!(status, 200, "request fitting physical pool must be admitted: {body}");
    for (path, request) in [
        ("/v1/messages", request(max + 1)),
        ("/v1/chat/completions", request(524_288)),
        ("/v1/responses", r#"{"input":"small pool","max_output_tokens":524288}"#.to_string()),
    ] {
        let (status, body) = post(path, &request);
        assert_eq!(status, 400, "{path}: {body}");
        assert!(body.contains("physical KV pool"), "{path}: {body}");
    }
    running.shutdown();
    Ok(())
}

fn has_direct_m5(health: &JsonVal) -> bool {
    health
        .get("capabilities")
        .and_then(JsonVal::as_arr)
        .unwrap()
        .iter()
        .any(|cap| cap.as_str() == Some("direct_m5"))
}

fn run_suite_with_dylib(dylib_path: &Path) -> Result<(), String> {
    let mut opts = EngineInitOptions {
        lib_path: dylib_path.to_string_lossy().into_owned(),
        backend_mode: ffi::SF_BACKEND_AUTO,
        model_path: "/tmp/mock.sfpack".to_string(),
        draft_model_path: Some("/tmp/mock_dflash2.sfpack".to_string()),
        tokenizer_path: None,
        binary_archive_path: None,
        max_slots: 64,
        max_model_len: 1_048_576,
        kv_pool_tokens: 1_048_576,
        max_radix_checkpoints: 128,
        spec_mode: SF_SPEC_DFLASH2_TREE,
        max_verify_rows_c1: 32,
        prefill_chunk_size: 4096,
        enable_radix_cache: true,
        enable_sam_and_copy: true,
        quantize_drafter_q4: true,
        gdn_state_bf16_ckpt: true,
    };

    let auto_caps = LoadedEngine::load(&opts)?.info().capabilities;
    assert_ne!(auto_caps & ffi::SF_CAP_DIRECT_M5, 0);
    test_smaller_kv_pool(opts.clone())?;
    opts.backend_mode = ffi::SF_BACKEND_DIRECT;
    let loaded = Arc::new(LoadedEngine::load(&opts)?);
    assert_eq!(loaded.info().abi_version, ffi::SF_ABI_VERSION);
    assert_eq!(loaded.info().vocab_size, 248_320);

    let mut running = RunningEngine::start(loaded);
    let ctx = Arc::new(ServerContext::new(
        Arc::clone(&running.handle),
        None,
        &opts.model_path,
        1.0,
    ));

    let listener =
        TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind 127.0.0.1:0 failed: {e}"))?;
    let port = listener.local_addr().unwrap().port();
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_clone = Arc::clone(&stop_flag);
    let ctx_clone = Arc::clone(&ctx);

    let server_join = thread::spawn(move || {
        let _ = serve_listener(listener, &stop_clone, move |sock| {
            handle_connection(&ctx_clone, sock);
        });
    });

    // 1. Verify /health, /v1/models, and /props -> 404
    let (code_h, body_h) = raw_http_call(port, "GET", "/health", None);
    assert_eq!(code_h, 200, "/health failed: {body_h}");
    let hj = JsonVal::parse(&body_h)?;
    assert_eq!(hj.get("status").and_then(|v| v.as_str()), Some("ok"));
    assert_eq!(hj.get("loaded").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(hj.get("backend").and_then(JsonVal::as_str), Some("direct"));
    assert!(has_direct_m5(&hj));

    let (code_p, _) = raw_http_call(port, "GET", "/props", None);
    assert_eq!(
        code_p, 404,
        "/props must return 404 so bench.py selects vLLM/OpenAI path"
    );

    let (code_m, body_m) = raw_http_call(port, "GET", "/v1/models", None);
    assert_eq!(code_m, 200);
    let mj = JsonVal::parse(&body_m)?;
    let models_data = mj.get("data").and_then(|v| v.as_arr()).unwrap();
    assert!(models_data
        .iter()
        .any(|m| m.get("id").and_then(|v| v.as_str()) == Some("qwen4-35b-a3b-uncensored")));
    assert!(models_data
        .iter()
        .any(|m| m.get("id").and_then(|v| v.as_str()) == Some("claude-sonnet")));

    // 2. Verify non-streaming chat completion + multi-byte UTF-8 boundary reassembly + prefix cache!
    let req1 = r#"{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"Document prefix alpha beta gamma. Question 1?"}],"max_tokens":12,"temperature":0}"#;
    let (c1, b1) = raw_http_call(port, "POST", "/v1/chat/completions", Some(req1));
    assert_eq!(c1, 200, "chat1 failed: {b1}");
    let j1 = JsonVal::parse(&b1)?;
    let txt1 = j1.get("choices").and_then(|v| v.as_arr()).unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .and_then(|v| v.as_str())
        .unwrap();
    assert!(
        txt1.contains('中'),
        "3-byte UTF-8 char '中' split across steps must reassemble cleanly, got: {txt1:?}"
    );
    let cached1 = j1
        .get("usage")
        .unwrap()
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .and_then(|v| v.as_i64())
        .unwrap();
    assert_eq!(cached1, 0);

    // Second request sharing prefix -> `cached_tokens > 0`!
    let req2 = r#"{"model":"qwen4-35b-a3b-uncensored","messages":[{"role":"user","content":"Document prefix alpha beta gamma. Question 2?"}],"max_tokens":16,"stream":true,"stream_options":{"include_usage":true},"ignore_eos":true}"#;
    let (c2, b2) = raw_http_call(port, "POST", "/v1/chat/completions", Some(req2));
    assert_eq!(c2, 200);
    let mut saw_done = false;
    let mut stream_cached = 0i64;
    let mut stream_cmpl = 0i64;
    let mut stream_text = String::new();
    for line in b2.lines() {
        let line = line.trim();
        if !line.starts_with("data:") {
            continue;
        }
        let d = line[5..].trim();
        if d == "[DONE]" {
            saw_done = true;
            break;
        }
        let obj = JsonVal::parse(d)?;
        if let Some(u) = obj.get("usage") {
            stream_cmpl = u
                .get("completion_tokens")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
            stream_cached = u
                .get("prompt_tokens_details")
                .and_then(|p| p.get("cached_tokens"))
                .and_then(|v| v.as_i64())
                .unwrap_or(0);
        }
        if let Some(chs) = obj.get("choices").and_then(|v| v.as_arr()) {
            for ch in chs {
                if let Some(s) = ch
                    .get("delta")
                    .and_then(|dl| dl.get("content"))
                    .and_then(|v| v.as_str())
                {
                    stream_text.push_str(s);
                }
            }
        }
    }
    assert!(saw_done, "SSE stream missing [DONE]");
    assert!(
        stream_cached > 40,
        "expected prefix cached_tokens > 40, got {stream_cached}"
    );
    assert_eq!(
        stream_cmpl, 16,
        "expected 16 completion_tokens, got {stream_cmpl}"
    );
    assert!(
        stream_text.contains('中'),
        "SSE stream UTF-8 boundary failed: {stream_text:?}"
    );

    // 3. Verify `ignore_eos: false` vs `ignore_eos: true`, `enable_thinking: true`, and `prediction`
    let req_eos = r#"{"messages":[{"role":"user","content":"stop test"}],"max_tokens":50,"ignore_eos":false}"#;
    let (_, b_eos) = raw_http_call(port, "POST", "/v1/chat/completions", Some(req_eos));
    let j_eos = JsonVal::parse(&b_eos)?;
    assert_eq!(
        j_eos
            .get("usage")
            .unwrap()
            .get("completion_tokens")
            .and_then(|v| v.as_i64()),
        Some(18),
        "ignore_eos:false should stop at mock natural EOS (18 tokens)"
    );

    let req_ign = r#"{"messages":[{"role":"user","content":"ignore eos test"}],"max_tokens":50,"ignore_eos":true,"prediction":{"type":"content","content":"expected output hint"}}"#;
    let (_, b_ign) = raw_http_call(port, "POST", "/v1/chat/completions", Some(req_ign));
    let j_ign = JsonVal::parse(&b_ign)?;
    assert_eq!(
        j_ign
            .get("usage")
            .unwrap()
            .get("completion_tokens")
            .and_then(|v| v.as_i64()),
        Some(50),
        "ignore_eos:true must run all 50 max_tokens"
    );

    let req_think = r#"{"messages":[{"role":"user","content":"think test"}],"max_tokens":12,"chat_template_kwargs":{"enable_thinking":true}}"#;
    let (_, b_think) = raw_http_call(port, "POST", "/v1/chat/completions", Some(req_think));
    let j_think = JsonVal::parse(&b_think)?;
    let msg_think = j_think.get("choices").and_then(|v| v.as_arr()).unwrap()[0]
        .get("message")
        .unwrap();
    assert!(
        msg_think
            .get("reasoning_content")
            .and_then(|v| v.as_str())
            .map_or(false, |s| !s.is_empty()),
        "enable_thinking:true must populate reasoning_content before </think>"
    );

    // 4. Verify OpenAI `/v1/responses` & Anthropic `/v1/messages` SSE
    let (cr, br) = raw_http_call(
        port,
        "POST",
        "/v1/responses",
        Some(
            r#"{"model":"qwen4-35b-a3b-uncensored","input":"Hello Codex","max_output_tokens":10,"stream":true}"#,
        ),
    );
    assert_eq!(cr, 200);
    assert!(br.contains("event: response.output_text.delta"));
    assert!(br.contains("event: response.completed"));

    let (ca, ba) = raw_http_call(
        port,
        "POST",
        "/v1/messages",
        Some(
            r#"{"model":"claude-sonnet","max_tokens":10,"stream":true,"messages":[{"role":"user","content":"Hello Claude"}]}"#,
        ),
    );
    assert_eq!(ca, 200);
    assert!(ba.contains("event: message_start"));
    assert!(ba.contains("event: content_block_delta"));
    assert!(ba.contains("event: message_delta"));
    assert!(ba.contains("event: message_stop"));

    // Verify Claude 4.6/5.x effort + adaptive thinking (`output_config.effort = "xhigh"`, `thinking.type = "adaptive"`)
    let (ce, be) = raw_http_call(
        port,
        "POST",
        "/v1/messages",
        Some(
            r#"{"model":"claude-opus-5-5","max_tokens":12,"stream":true,"thinking":{"type":"adaptive"},"output_config":{"effort":"xhigh"},"messages":[{"role":"user","content":"Think deeply"}]}"#,
        ),
    );
    assert_eq!(ce, 200);
    assert!(be.contains("\"type\":\"thinking_delta\""), "adaptive xhigh effort should emit thinking_delta: {be}");
    assert!(be.contains("\"type\":\"signature_delta\""), "thinking block should emit signature_delta: {be}");

    // Verify `thinking.type = "disabled"` overrides effort and suppresses thinking blocks
    let (cd, bd) = raw_http_call(
        port,
        "POST",
        "/v1/messages",
        Some(
            r#"{"model":"claude-opus-5-5","max_tokens":10,"stream":false,"thinking":{"type":"disabled"},"output_config":{"effort":"max"},"messages":[{"role":"user","content":"No think"}]}"#,
        ),
    );
    assert_eq!(cd, 200);
    assert!(!bd.contains("\"type\":\"thinking\""), "disabled thinking must omit thinking block: {bd}");

    // Verify Claude Desktop `claude-opus-5-5` Max effort with oversized `max_tokens: 1048576` + large system prompt
    // clamps `max_tokens` to remaining context (`1048576 - 64 - prompt_len`) instead of rejecting with 529!
    let big_sys = "S".repeat(6000);
    let max_payload = format!(
        "{{\"model\":\"claude-opus-5-5\",\"max_tokens\":1048576,\"stream\":true,\
          \"thinking\":{{\"type\":\"adaptive\"}},\"output_config\":{{\"effort\":\"max\"}},\
          \"system\":[{{\"type\":\"text\",\"text\":\"{big_sys}\"}}],\
          \"messages\":[{{\"role\":\"user\",\"content\":\"你好\"}}]}}"
    );
    let (cm, bm) = raw_http_call(port, "POST", "/v1/messages", Some(&max_payload));
    assert_eq!(cm, 200, "128k max_tokens + system prompt must clamp and succeed, not 529: {bm}");
    assert!(bm.contains("\"type\":\"thinking_delta\""), "Max effort must stream thinking_delta: {bm}");

    test_tool_roundtrips(port)?;

    // 5. Verify C=64 Concurrent HTTP Streaming Stress Test!
    let mut threads = Vec::with_capacity(64);
    for idx in 0..64usize {
        threads.push(thread::spawn(move || -> Result<u32, String> {
            let mut sock = TcpStream::connect(("127.0.0.1", port))
                .map_err(|e| format!("C64 worker {idx} connect: {e}"))?;
            let _ = sock.set_nodelay(true);
            let _ = sock.set_read_timeout(Some(Duration::from_secs(20)));
            let body = format!(
                "{{\"model\":\"qwen4-35b-a3b-uncensored\",\"messages\":[{{\"role\":\"user\",\"content\":\"Concurrent worker {idx}\"}}],\
                 \"stream\":true,\"max_tokens\":32,\"ignore_eos\":true,\"stream_options\":{{\"include_usage\":true}}}}"
            );
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
                 Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(req.as_bytes())
                .map_err(|e| format!("C64 worker {idx} write: {e}"))?;

            let mut reader = BufReader::new(sock);
            let mut line = String::new();
            let mut got_done = false;
            let mut cmpl_toks = 0u32;
            loop {
                line.clear();
                let n = reader
                    .read_line(&mut line)
                    .map_err(|e| format!("C64 worker {idx} read: {e}"))?;
                if n == 0 {
                    break;
                }
                let trimmed = line.trim();
                if let Some(rest) = trimmed.strip_prefix("data:") {
                    let data = rest.trim();
                    if data == "[DONE]" {
                        got_done = true;
                        break;
                    }
                    let obj = JsonVal::parse(data)?;
                    if let Some(u) = obj.get("usage") {
                        cmpl_toks = u
                            .get("completion_tokens")
                            .and_then(|v| v.as_i64())
                            .unwrap_or(0) as u32;
                    }
                }
            }
            if !got_done || cmpl_toks != 32 {
                return Err(format!(
                    "C64 worker {idx}: got_done={got_done}, cmpl_toks={cmpl_toks}"
                ));
            }
            Ok(cmpl_toks)
        }));
    }

    let mut total_c64_toks = 0u32;
    for t in threads {
        let n = t.join().map_err(|_| "C64 thread panicked".to_string())??;
        total_c64_toks += n;
    }
    assert_eq!(total_c64_toks, 64 * 32);

    // 6. Verify /metrics reflects copy + dflash2 + radix hits
    let (cm, bm) = raw_http_call(port, "GET", "/metrics", None);
    assert_eq!(cm, 200);
    let met = JsonVal::parse(&bm)?;
    assert_eq!(met.get("backend").and_then(JsonVal::as_str), Some("direct"));
    for (key, value) in [
        ("ll12_direct_dispatches", 11),
        ("ll12_group_dispatches", 12),
        ("ll12_tiled_dispatches", 13),
        ("bf16_fallback_dispatches", 0),
        ("ple_host_gather_us", 15),
        ("ple_wait_before_commit_us", 16),
        ("ll12_resident_bytes", 48_000_000_000),
        ("metal_allocated_bytes", 82_000_000_000),
        ("metal_current_allocated_bytes", 82_100_000_000),
        ("kv_pool_bytes", 13_000_000_000),
        ("scratch_bytes", 512_000_000),
        ("mtp_proposed_total", 0),
        ("mtp_accepted_total", 0),
        ("mtp_prefix_resumes", 25),
        ("mtp_prefix_fallbacks", 26),
        ("max_verify_slots", 27),
        ("max_verify_rows", 28),
        ("ple_prefetched_rows", 29),
        ("ll12_routed_bytes", 30),
    ] {
        assert_eq!(met.get(key).and_then(JsonVal::as_i64), Some(value), "{key}");
    }
    assert_eq!(met.get("ple_rows"), met.get("prefill_tokens_total"));
    let emitted = met
        .get("emitted_tokens_total")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    let copy_acc = met
        .get("copy_accepted_total")
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    assert!(emitted >= 64 * 32, "metrics emitted_tokens_total={emitted}");
    assert!(
        copy_acc > 0,
        "metrics copy_accepted_total should be > 0 from prediction test"
    );

    stop_flag.store(true, Ordering::SeqCst);
    let _ = server_join.join();
    running.shutdown();

    println!(
        "[mock-test] PASS: ABI layout, direct and metal backends, runtime metrics, KV admission, UTF-8 multi-step boundary, cached_tokens, ignore_eos, \
         enable_thinking, prediction, OpenAI Chat/Responses, Anthropic Messages, native tool calls/results, \
         and C=64 streaming ({total_c64_toks} tokens)!"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_full_mock_server_and_c64_streaming() {
        run_mock_self_test().expect("mock self-test failed");
    }
}
