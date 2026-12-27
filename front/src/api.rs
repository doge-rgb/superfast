//! OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`),
//! Anthropic (`/v1/messages`, `/v1/messages/count_tokens`),
//! vLLM/llama.cpp (`/tokenize`, `/detokenize`), and Telemetry (`/health`, `/metrics`, `/cache/reset`).

use crate::engine_loop::{
    anthropic_stop_reason, openai_finish_reason, EngineHandle, StreamEvent, SubmitJob,
    TokenTextAssembler,
};
use crate::ffi::{
    self, SF_REQ_FLAG_ENABLE_THINKING, SF_REQ_FLAG_IGNORE_EOS, SF_REQ_FLAG_NO_PREFIX_CACHE,
    SF_REQ_FLAG_NO_SAM_COPY,
};
use crate::http::{
    write_cors_preflight, write_json_response, ConnReader, HttpRequest, ReadReqError, SseWriter,
};
use crate::json::{json_quote, push_json_str, JsonVal};
use crate::tools::{append_messages, text as extract_content_text, ChatTurn, Tools};
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

static NEXT_SEED: AtomicU64 = AtomicU64::new(0x5346_2026_0000_0001);
const DEFAULT_MAX_TOKENS: i32 = 4096;
const MAX_STORED_RESPONSES: usize = 256;

#[derive(Clone, Debug)]
struct StoredResponseTurn {
    id: String,
    turns: Vec<ChatTurn>,
}

pub struct ServerContext {
    pub handle: Arc<EngineHandle>,
    pub primary_model_id: String,
    pub model_aliases: Vec<String>,
    pub default_temperature: f32,
    response_history: Mutex<VecDeque<StoredResponseTurn>>,
}

impl ServerContext {
    pub fn new(
        handle: Arc<EngineHandle>,
        explicit_model_name: Option<String>,
        model_path: &str,
        default_temperature: f32,
    ) -> Self {
        let info_model = handle.engine().info().model_name_str();
        let derived = std::path::Path::new(model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("qwen4-35b-a3b-uncensored")
            .to_string();

        let primary_model_id = explicit_model_name
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| {
                if !info_model.is_empty() {
                    info_model
                } else {
                    derived
                }
            });

        let mut model_aliases = vec![primary_model_id.clone()];
        for alias in [
            "qwen4-35b-a3b-superfast-4bit",
            "qwen4-35b-a3b-superfast-bf16",
            "qwen4-35b-a3b-uncensored-bf16",
            "qwen4-35b-a3b-bf16",
            "qwen4-35b-a3b-uncensored",
            "qwen4-35b-a3b-unbound-4bit",
            "claude-opus-5-6",
            "claude-opus-5-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-sonnet-5-6",
            "claude-sonnet-5-5",
            "claude-sonnet-5",
            "claude-sonnet-4-6",
            "claude-sonnet-4-5",
            "claude-haiku-5-5",
            "claude-haiku-4-5",
            "claude-opus",
            "claude-sonnet",
            "claude-haiku",
        ] {
            if !model_aliases.iter().any(|m| m == alias) {
                model_aliases.push(alias.to_string());
            }
        }

        Self {
            handle,
            primary_model_id,
            model_aliases,
            default_temperature,
            response_history: Mutex::new(VecDeque::with_capacity(64)),
        }
    }

    fn resolve_model_echo(&self, root: &JsonVal) -> String {
        match root.get("model").and_then(|v| v.as_str()) {
            Some(s) if !s.trim().is_empty() => s.trim().to_string(),
            _ => self.primary_model_id.clone(),
        }
    }

    fn load_previous_turns(&self, prev_id: &str) -> Option<Vec<ChatTurn>> {
        let g = self.response_history.lock().unwrap();
        g.iter().find(|r| r.id == prev_id).map(|r| r.turns.clone())
    }

    fn save_response_turns(&self, id: String, turns: Vec<ChatTurn>) {
        let mut g = self.response_history.lock().unwrap();
        if g.len() >= MAX_STORED_RESPONSES {
            g.pop_front();
        }
        g.push_back(StoredResponseTurn { id, turns });
    }
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1_766_760_000, |d| d.as_secs())
}

fn fnv1a_hash64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

struct ActiveStreamCounter<'a>(&'a EngineHandle);
impl<'a> ActiveStreamCounter<'a> {
    fn new(h: &'a EngineHandle) -> Self {
        h.http_active_streams.fetch_add(1, Ordering::Relaxed);
        Self(h)
    }
}
impl<'a> Drop for ActiveStreamCounter<'a> {
    fn drop(&mut self) {
        self.0.http_active_streams.fetch_sub(1, Ordering::Relaxed);
    }
}

pub fn handle_connection(ctx: &ServerContext, stream: TcpStream) {
    let mut reader = ConnReader::new(stream);
    let mut first = true;
    loop {
        let req = match reader.read_request(first) {
            Ok(r) => r,
            Err(ReadReqError::CleanEof) => break,
            Err(ReadReqError::PayloadTooLarge) => {
                let err = openai_error_json(
                    "Request payload exceeds 64 MiB limit",
                    "invalid_request_error",
                    "payload_too_large",
                );
                let _ =
                    write_json_response(reader.stream_mut(), "413 Payload Too Large", &err, false);
                break;
            }
            Err(ReadReqError::BadRequest(msg)) => {
                let err = openai_error_json(&msg, "invalid_request_error", "bad_request");
                let _ = write_json_response(reader.stream_mut(), "400 Bad Request", &err, false);
                break;
            }
            Err(ReadReqError::Io) => break,
        };
        first = false;
        ctx.handle
            .http_requests_total
            .fetch_add(1, Ordering::Relaxed);

        let keep_alive = req.keep_alive;
        let close_after = dispatch_request(ctx, &req, reader.stream_mut());
        if !keep_alive || close_after {
            break;
        }
    }
}

/// Returns `true` if the connection MUST be closed after handling this request.
fn dispatch_request(ctx: &ServerContext, req: &HttpRequest, stream: &mut TcpStream) -> bool {
    if req.method.eq_ignore_ascii_case("OPTIONS") {
        return write_cors_preflight(stream, req.keep_alive).is_err();
    }

    let method = req.method.as_str();
    let path = req.path.as_str();

    let res = match (method, path) {
        ("GET", "/health") | ("GET", "/v1/health") => handle_health(ctx, req, stream),
        ("GET", "/v1/models") | ("GET", "/models") => handle_models(ctx, req, stream),
        ("GET", "/metrics") | ("GET", "/v1/metrics") => handle_metrics(ctx, req, stream),
        ("POST", "/cache/reset") | ("POST", "/v1/cache/reset") => {
            handle_cache_reset(ctx, req, stream)
        }
        ("POST", "/tokenize") | ("POST", "/v1/tokenize") => handle_tokenize(ctx, req, stream),
        ("POST", "/detokenize") | ("POST", "/v1/detokenize") => handle_detokenize(ctx, req, stream),
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_openai_chat_completions(ctx, req, stream)
        }
        ("POST", "/v1/responses") | ("POST", "/responses") => {
            handle_openai_responses(ctx, req, stream)
        }
        ("POST", "/v1/messages") | ("POST", "/messages") => {
            handle_anthropic_messages(ctx, req, stream)
        }
        ("POST", "/v1/messages/count_tokens") | ("POST", "/messages/count_tokens") => {
            handle_anthropic_count_tokens(ctx, req, stream)
        }
        _ => {
            // Note: `GET /props` intentionally returns 404 Not Found so the benchmark client
            // auto-selects the OpenAI/vLLM `/v1/models` path!
            let body = openai_error_json(
                &format!("Unknown endpoint: {method} {path}"),
                "invalid_request_error",
                "not_found",
            );
            write_json_response(stream, "404 Not Found", &body, req.keep_alive).map(|()| false)
        }
    };

    match res {
        Ok(force_close) => force_close,
        Err(_) => true,
    }
}

fn openai_error_json(msg: &str, err_type: &str, code: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 128);
    out.push_str("{\"error\":{\"message\":");
    push_json_str(&mut out, msg);
    out.push_str(",\"type\":");
    push_json_str(&mut out, err_type);
    out.push_str(",\"param\":null,\"code\":");
    push_json_str(&mut out, code);
    out.push_str("}}");
    out
}

fn anthropic_error_json(err_type: &str, msg: &str) -> String {
    let mut out = String::with_capacity(msg.len() + 96);
    out.push_str("{\"type\":\"error\",\"error\":{\"type\":");
    push_json_str(&mut out, err_type);
    out.push_str(",\"message\":");
    push_json_str(&mut out, msg);
    out.push_str("}}");
    out
}

fn handle_health(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let info = ctx
        .handle
        .engine()
        .refresh_info()
        .unwrap_or_else(|_| *ctx.handle.engine().info());
    let tel = ctx.handle.telemetry_snapshot();
    let caps = ffi::capability_names(info.capabilities);
    let mut caps_json = String::from("[");
    for (i, c) in caps.iter().enumerate() {
        if i > 0 {
            caps_json.push(',');
        }
        push_json_str(&mut caps_json, c);
    }
    caps_json.push(']');

    let mut body = String::with_capacity(512);
    let _ = write!(
        body,
        "{{\"status\":\"ok\",\"engine\":{},\"model\":{},\"abi_version\":{},\"vocab_size\":{},\
         \"max_slots\":{},\"active_slots\":{},\"waiting_queue\":{},\"max_model_len\":{},\
         \"kv_pool_tokens\":{},\"spec_mode\":{},\"capabilities\":{}}}",
        json_quote(&info.engine_name_str()),
        json_quote(&ctx.primary_model_id),
        info.abi_version,
        info.vocab_size,
        info.max_slots,
        tel.raw.active_slots,
        tel.waiting_queue_len,
        info.max_model_len,
        info.kv_pool_tokens,
        json_quote(ffi::spec_mode_name(info.active_spec_mode)),
        caps_json
    );
    write_json_response(stream, "200 OK", &body, req.keep_alive)?;
    Ok(false)
}

fn handle_models(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let info = ctx.handle.engine().info();
    let created = unix_now_secs();
    let mut body = String::with_capacity(512);
    body.push_str("{\"object\":\"list\",\"data\":[");
    for (i, model_id) in ctx.model_aliases.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        let _ = write!(
            body,
            "{{\"id\":{},\"object\":\"model\",\"created\":{created},\"owned_by\":\"superfast\",\
             \"max_model_len\":{},\"context_length\":{}}}",
            json_quote(model_id),
            info.max_model_len,
            info.max_model_len
        );
    }
    body.push_str("]}");
    write_json_response(stream, "200 OK", &body, req.keep_alive)?;
    Ok(false)
}

fn handle_metrics(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let tel = ctx.handle.telemetry_snapshot();
    let m = tel.raw;
    let info = ctx.handle.engine().info();

    let safe_div = |num: f64, den: f64| -> f64 {
        if den > 1e-12 && num.is_finite() && den.is_finite() {
            num / den
        } else {
            0.0
        }
    };

    let prefill_tps = safe_div(
        m.prefill_tokens_total as f64,
        m.total_prefill_gpu_ms / 1000.0,
    );
    let total_gen_gpu_s = (m.total_decode_gpu_ms + m.total_draft_gpu_ms) / 1000.0;
    let decode_tps = safe_div(m.emitted_tokens_total as f64, total_gen_gpu_s);
    let verify_only_tps = safe_div(
        m.emitted_tokens_total as f64,
        m.total_decode_gpu_ms / 1000.0,
    );
    let tokens_per_step = safe_div(m.emitted_tokens_total as f64, m.steps_total as f64);
    let spec_accept_rate = safe_div(m.draft_accepted_total as f64, m.draft_proposed_total as f64);
    let other_accepted = m
        .draft_accepted_total
        .saturating_sub(m.dflash_accepted_total)
        .saturating_sub(m.sam_accepted_total)
        .saturating_sub(m.copy_accepted_total);
    let radix_req_total = m.radix_cache_hits + m.radix_cache_misses;
    let radix_hit_rate = safe_div(m.radix_cache_hits as f64, radix_req_total as f64);
    let total_prompt_toks = m.prefill_tokens_total + m.cached_prefix_tokens_total;
    let radix_token_hit_rate = safe_div(
        m.cached_prefix_tokens_total as f64,
        total_prompt_toks as f64,
    );
    let kv_usage_ratio = safe_div(m.kv_used_pages as f64, m.kv_total_pages as f64);

    let mut body = String::with_capacity(1200);
    let _ = write!(
        body,
        "{{\
         \"engine\":{},\
         \"model\":{},\
         \"spec_mode\":{},\
         \"uptime_s\":{:.3},\
         \"http_requests_total\":{},\
         \"http_active_streams\":{},\
         \"waiting_queue_len\":{},\
         \"steps_total\":{},\
         \"prefill_tokens_total\":{},\
         \"cached_prefix_tokens_total\":{},\
         \"emitted_tokens_total\":{},\
         \"draft_proposed_total\":{},\
         \"draft_accepted_total\":{},\
         \"dflash_accepted_total\":{},\
         \"sam_accepted_total\":{},\
         \"copy_accepted_total\":{},\
         \"other_draft_accepted_total\":{},\
         \"radix_cache_hits\":{},\
         \"radix_cache_misses\":{},\
         \"active_slots\":{},\
         \"kv_used_pages\":{},\
         \"kv_total_pages\":{},\
         \"radix_cached_nodes\":{},\
         \"total_prefill_gpu_ms\":{:.3},\
         \"total_decode_gpu_ms\":{:.3},\
         \"total_draft_gpu_ms\":{:.3},\
         \"derived\":{{\
           \"prefill_tok_per_s\":{:.2},\
           \"decode_tok_per_s\":{:.2},\
           \"target_verify_tok_per_s\":{:.2},\
           \"tokens_per_step\":{:.3},\
           \"spec_accept_rate\":{:.4},\
           \"dflash2_accept_share\":{:.4},\
           \"sam_accept_share\":{:.4},\
           \"copy_accept_share\":{:.4},\
           \"radix_cache_hit_rate\":{:.4},\
           \"radix_token_hit_rate\":{:.4},\
           \"kv_usage_ratio\":{:.4}\
         }}\
         }}",
        json_quote(&info.engine_name_str()),
        json_quote(&ctx.primary_model_id),
        json_quote(ffi::spec_mode_name(info.active_spec_mode)),
        tel.uptime_s,
        ctx.handle.http_requests_total.load(Ordering::Relaxed),
        ctx.handle.http_active_streams.load(Ordering::Relaxed),
        tel.waiting_queue_len,
        m.steps_total,
        m.prefill_tokens_total,
        m.cached_prefix_tokens_total,
        m.emitted_tokens_total,
        m.draft_proposed_total,
        m.draft_accepted_total,
        m.dflash_accepted_total,
        m.sam_accepted_total,
        m.copy_accepted_total,
        other_accepted,
        m.radix_cache_hits,
        m.radix_cache_misses,
        m.active_slots,
        m.kv_used_pages,
        m.kv_total_pages,
        m.radix_cached_nodes,
        m.total_prefill_gpu_ms,
        m.total_decode_gpu_ms,
        m.total_draft_gpu_ms,
        prefill_tps,
        decode_tps,
        verify_only_tps,
        tokens_per_step,
        spec_accept_rate,
        safe_div(
            m.dflash_accepted_total as f64,
            m.draft_accepted_total as f64
        ),
        safe_div(m.sam_accepted_total as f64, m.draft_accepted_total as f64),
        safe_div(m.copy_accepted_total as f64, m.draft_accepted_total as f64),
        radix_hit_rate,
        radix_token_hit_rate,
        kv_usage_ratio,
    );
    write_json_response(stream, "200 OK", &body, req.keep_alive)?;
    Ok(false)
}

fn handle_cache_reset(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let rc = ctx.handle.reset_cache();
    if rc == ffi::SF_OK {
        write_json_response(
            stream,
            "200 OK",
            "{\"status\":\"ok\",\"cache_reset\":true}",
            req.keep_alive,
        )?;
    } else {
        let err = openai_error_json(
            &format!("sf_engine_reset_cache failed: {}", ffi::status_name(rc)),
            "server_error",
            "cache_reset_failed",
        );
        write_json_response(stream, "500 Internal Server Error", &err, req.keep_alive)?;
    }
    Ok(false)
}

fn parse_body_json(req: &HttpRequest) -> Result<JsonVal, String> {
    let s = std::str::from_utf8(&req.body)
        .map_err(|_| "request body is not valid UTF-8".to_string())?;
    JsonVal::parse(s)
}

fn handle_tokenize(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let root = match parse_body_json(req) {
        Ok(v) => v,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "invalid_json");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let text = root
        .get("prompt")
        .and_then(|v| v.as_str())
        .or_else(|| root.get("content").and_then(|v| v.as_str()))
        .unwrap_or("");
    match ctx.handle.engine().tokenize(text) {
        Ok(toks) => {
            let mut body = String::with_capacity(toks.len() * 8 + 64);
            let _ = write!(
                body,
                "{{\"count\":{},\"max_model_len\":{},\"tokens\":[",
                toks.len(),
                ctx.handle.engine().info().max_model_len
            );
            for (i, t) in toks.iter().enumerate() {
                if i > 0 {
                    body.push(',');
                }
                let _ = write!(body, "{t}");
            }
            body.push_str("]}");
            write_json_response(stream, "200 OK", &body, req.keep_alive)?;
        }
        Err(rc) => {
            let err = openai_error_json(
                &format!("sf_engine_tokenize failed: {}", ffi::status_name(rc)),
                "server_error",
                "tokenize_failed",
            );
            write_json_response(stream, "500 Internal Server Error", &err, req.keep_alive)?;
        }
    }
    Ok(false)
}

fn handle_detokenize(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let root = match parse_body_json(req) {
        Ok(v) => v,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "invalid_json");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let Some(arr) = root.get("tokens").and_then(|v| v.as_arr()) else {
        let err = openai_error_json(
            "missing 'tokens' array",
            "invalid_request_error",
            "missing_tokens",
        );
        write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
        return Ok(false);
    };
    let mut ids = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(id) = item.as_i64() else {
            let err = openai_error_json(
                "token IDs must be integers",
                "invalid_request_error",
                "bad_token",
            );
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        };
        ids.push(id as i32);
    }
    match ctx.handle.engine().detokenize_bytes(&ids) {
        Ok(bytes) => {
            let text = String::from_utf8_lossy(&bytes);
            let q = json_quote(&text);
            // Return both `prompt` (vLLM dialect) and `content` (llama.cpp dialect)!
            let body = format!("{{\"prompt\":{q},\"content\":{q}}}");
            write_json_response(stream, "200 OK", &body, req.keep_alive)?;
        }
        Err(rc) => {
            let err = openai_error_json(
                &format!("sf_engine_detokenize failed: {}", ffi::status_name(rc)),
                "server_error",
                "detokenize_failed",
            );
            write_json_response(stream, "500 Internal Server Error", &err, req.keep_alive)?;
        }
    }
    Ok(false)
}

/// Qwen4 has four distinct headers. Medium and high use the same header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReasoningEffort {
    Off,
    Low,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub(crate) fn enabled(self) -> bool {
        self != Self::Off
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    fn parse(value: &JsonVal) -> Option<Self> {
        match value {
            JsonVal::Bool(false) => Some(Self::Off),
            JsonVal::Bool(true) => Some(Self::High),
            JsonVal::Str(s) => match s.trim().to_ascii_lowercase().as_str() {
                "off" | "none" | "disabled" | "false" | "0" => Some(Self::Off),
                "minimal" | "low" => Some(Self::Low),
                "medium" | "high" | "enabled" | "adaptive" | "true" | "1" => Some(Self::High),
                "extra" | "max" | "ultracode" | "xhigh" => Some(Self::XHigh),
                _ => None,
            },
            _ => match value.as_i64() {
                Some(0) => Some(Self::Off),
                Some(1) => Some(Self::High),
                _ => None,
            },
        }
    }

    pub(crate) fn resolve(root: &JsonVal) -> Self {
        let kwargs = root.get("chat_template_kwargs");
        let thinking = root.get("thinking");
        let reasoning = root.get("reasoning");
        let budgets = [
            root.get("reasoning_budget_tokens"),
            root.get("budget_tokens"),
            kwargs.and_then(|k| k.get("reasoning_budget_tokens")),
            thinking.and_then(|t| t.get("budget_tokens")),
            reasoning.and_then(|r| r.get("budget_tokens")),
        ];
        if budgets
            .into_iter()
            .flatten()
            .any(|b| b.as_f64().is_some_and(|n| n <= 0.0))
        {
            return Self::Off;
        }

        // Explicit disables take priority. Otherwise an effort beats a generic
        // enable switch, including Anthropic adaptive thinking.
        let settings = [
            root.get("output_config").and_then(|o| o.get("effort")),
            root.get("effort"),
            root.get("reasoning_effort"),
            kwargs.and_then(|k| k.get("reasoning_effort")),
            reasoning.and_then(|r| r.get("effort")),
            thinking.map(|t| t.get("type").unwrap_or(t)),
            kwargs.and_then(|k| k.get("enable_thinking")),
            root.get("enable_thinking"),
        ];
        let mut selected = None;
        for effort in settings.into_iter().flatten().filter_map(Self::parse) {
            if effort == Self::Off {
                return Self::Off;
            }
            selected.get_or_insert(effort);
        }
        selected.unwrap_or(Self::Off)
    }
}

fn parse_stop_sequences(root: &JsonVal, field: &str) -> Vec<String> {
    let Some(val) = root.get(field) else {
        return Vec::new();
    };
    match val {
        JsonVal::Str(s) if !s.is_empty() => vec![s.clone()],
        JsonVal::Arr(arr) => arr
            .iter()
            .filter_map(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect(),
        _ => Vec::new(),
    }
}

fn extract_prediction_text(root: &JsonVal) -> Option<String> {
    let pred = root.get("prediction")?;
    match pred {
        JsonVal::Null => None,
        JsonVal::Str(s) if !s.is_empty() => Some(s.clone()),
        JsonVal::Obj(_) => {
            if let Some(c) = pred.get("content") {
                let text = extract_content_text(c).ok()?;
                if !text.is_empty() {
                    return Some(text);
                }
            }
            None
        }
        _ => None,
    }
}

struct CommonSampling {
    max_tokens: i32,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    seed: u64,
    cache_salt_hash: u64,
    flags: u32,
    spec_mode_override: u32,
    effort: ReasoningEffort,
    ignore_eos: bool,
}

fn parse_sampling_controls(
    root: &JsonVal,
    default_temperature: f32,
) -> Result<(f32, f32, i32), String> {
    let temperature = match root.get("temperature") {
        None | Some(JsonVal::Null) => default_temperature,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| "temperature must be a finite number".to_string())?;
            if f < 0.0 || !f.is_finite() {
                return Err("temperature must be >= 0.0".to_string());
            }
            f as f32
        }
    };

    let top_p = match root.get("top_p") {
        None | Some(JsonVal::Null) if temperature > 0.0 => 0.95,
        None | Some(JsonVal::Null) => 1.0,
        Some(v) => {
            let f = v
                .as_f64()
                .ok_or_else(|| "top_p must be a finite number".to_string())?;
            if f <= 0.0 || f > 1.0 {
                return Err("top_p must be in (0.0, 1.0]".to_string());
            }
            f as f32
        }
    };

    let top_k = match root.get("top_k") {
        None | Some(JsonVal::Null) if temperature > 0.0 => 20,
        None | Some(JsonVal::Null) => 0,
        Some(v) => v
            .as_i64()
            .ok_or_else(|| "top_k must be an integer".to_string())?
            .clamp(0, i32::MAX as i64) as i32,
    };

    Ok((temperature, top_p, top_k))
}

fn parse_common_sampling(
    ctx: &ServerContext,
    root: &JsonVal,
    default_max_tokens: i32,
) -> Result<CommonSampling, String> {
    let max_cap = ctx.handle.engine().info().max_model_len.max(1024) as i64;
    let max_tok_val = root
        .get("max_completion_tokens")
        .filter(|v| !v.is_null())
        .or_else(|| root.get("max_output_tokens").filter(|v| !v.is_null()))
        .or_else(|| root.get("max_tokens").filter(|v| !v.is_null()));

    let max_tokens = match max_tok_val {
        None => default_max_tokens,
        Some(v) => {
            let n = v
                .as_i64()
                .ok_or_else(|| "max_tokens must be a positive integer".to_string())?;
            if n < 1 {
                return Err("max_tokens must be >= 1".to_string());
            }
            n.min(max_cap) as i32
        }
    };

    let (temperature, top_p, top_k) = parse_sampling_controls(root, ctx.default_temperature)?;

    let seed = match root.get("seed") {
        None | Some(JsonVal::Null) => NEXT_SEED.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed),
        Some(v) => {
            if let Some(i) = v.as_i64() {
                i as u64
            } else if let Some(f) = v.as_f64() {
                f as u64
            } else {
                return Err("seed must be an integer".to_string());
            }
        }
    };

    let cache_salt_hash = match root.get("cache_salt").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => fnv1a_hash64(s.as_bytes()),
        _ => 0,
    };

    let effort = ReasoningEffort::resolve(root);
    let ignore_eos = root
        .get("ignore_eos")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let no_prefix_cache = root
        .get("cache_prompt")
        .and_then(|v| v.as_bool())
        .map_or(false, |cp| !cp)
        || root
            .get("no_prefix_cache")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
    let no_sam_copy = root
        .get("no_sam_copy")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let mut flags: u32 = 0;
    if effort.enabled() {
        flags |= SF_REQ_FLAG_ENABLE_THINKING;
    }
    if ignore_eos {
        flags |= SF_REQ_FLAG_IGNORE_EOS;
    }
    if no_prefix_cache {
        flags |= SF_REQ_FLAG_NO_PREFIX_CACHE;
    }
    if no_sam_copy {
        flags |= SF_REQ_FLAG_NO_SAM_COPY;
    }

    let spec_mode_override = match root.get("spec_mode").and_then(|v| v.as_str()) {
        Some(s) if !s.is_empty() => ffi::parse_spec_mode(s)?,
        _ => ffi::SF_SPEC_DEFAULT,
    };

    Ok(CommonSampling {
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        cache_salt_hash,
        flags,
        spec_mode_override,
        effort,
        ignore_eos,
    })
}

const ENGINE_CONTEXT_HEADROOM_TOKENS: u32 = 64;

/// Clamps `max_tokens` to fit within the remaining context window (`max_model_len - 64 - prompt_len`)
/// so clients like Claude Desktop / Claude Code that always send `max_tokens: 128000` (or `64000`)
/// with multi-thousand-token system + tool prompts admit cleanly rather than hitting `SF_ERR_INVALID_ARG`.
fn clamp_max_tokens_for_prompt(
    ctx: &ServerContext,
    prompt_len: u32,
    requested_max_tokens: i32,
) -> Result<i32, String> {
    let max_model_len = ctx.handle.engine().info().max_model_len;
    let max_prompt_len = max_model_len.saturating_sub(ENGINE_CONTEXT_HEADROOM_TOKENS);
    if prompt_len >= max_prompt_len {
        return Err(format!(
            "prompt is too long: {prompt_len} tokens > {max_prompt_len} maximum"
        ));
    }
    let avail = (max_prompt_len - prompt_len).min(i32::MAX as u32) as i32;
    Ok(requested_max_tokens.min(avail).max(1))
}

fn handle_openai_chat_completions(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let root = match parse_body_json(req) {
        Ok(v) => v,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "invalid_json");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let model_echo = ctx.resolve_model_echo(&root);
    let Some(msgs_arr) = root.get("messages").and_then(|v| v.as_arr()) else {
        let err = openai_error_json(
            "messages must be a non-empty array",
            "invalid_request_error",
            "missing_messages",
        );
        write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
        return Ok(false);
    };
    if msgs_arr.is_empty() {
        let err = openai_error_json(
            "messages array cannot be empty",
            "invalid_request_error",
            "empty_messages",
        );
        write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
        return Ok(false);
    };

    let mut turns = Vec::with_capacity(msgs_arr.len());
    if let Err(e) = append_messages(&mut turns, msgs_arr) {
        let err = openai_error_json(&e, "invalid_request_error", "invalid_content");
        write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
        return Ok(false);
    }

    let sampling = match parse_common_sampling(ctx, &root, DEFAULT_MAX_TOKENS) {
        Ok(s) => s,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "invalid_parameter");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let is_stream = root
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let include_usage = root
        .get("stream_options")
        .and_then(|so| so.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stop_sequences = parse_stop_sequences(&root, "stop");

    let tools = Tools::new(&root);
    let prompt_tokens = match ctx.handle.engine().encode_request(
        &turns,
        &tools,
        sampling.effort,
        sampling.cache_salt_hash,
        sampling.flags,
    ) {
        Ok(toks) => toks,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "encode_chat_failed");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let prompt_len = prompt_tokens.len() as u32;
    let max_tokens = match clamp_max_tokens_for_prompt(ctx, prompt_len, sampling.max_tokens) {
        Ok(n) => n,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "context_length_exceeded");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let prediction_tokens = match extract_prediction_text(&root) {
        Some(pred_str) => ctx.handle.engine().tokenize(&pred_str).unwrap_or_default(),
        None => Vec::new(),
    };

    let req_id = ctx.handle.next_request_id();
    let cmpl_id = format!("chatcmpl-sf-{req_id}");
    let created = unix_now_secs();
    let (event_tx, event_rx) = mpsc::channel::<StreamEvent>();
    let _stream_ctr = ActiveStreamCounter::new(&ctx.handle);

    let mut req_guard = ctx.handle.submit(SubmitJob {
        request_id: req_id,
        seed: sampling.seed,
        cache_salt_hash: sampling.cache_salt_hash,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        max_tokens,
        flags: sampling.flags,
        spec_mode_override: sampling.spec_mode_override,
        prompt_tokens,
        prediction_tokens,
        event_tx,
    });

    // Wait for admission confirmation before sending HTTP 200 headers
    let cached_tokens = match event_rx.recv() {
        Ok(StreamEvent::Admitted { cached_tokens }) => cached_tokens,
        Ok(StreamEvent::AdmitError { status }) => {
            req_guard.mark_completed();
            let err = openai_error_json(
                &format!("Engine rejected request: {}", ffi::status_name(status)),
                "server_error",
                "admission_failed",
            );
            let http_code = if status == ffi::SF_ERR_INVALID_ARG {
                "400 Bad Request"
            } else {
                "503 Service Unavailable"
            };
            write_json_response(stream, http_code, &err, req.keep_alive)?;
            return Ok(false);
        }
        _ => {
            let err = openai_error_json("Engine loop closed", "server_error", "engine_closed");
            write_json_response(stream, "503 Service Unavailable", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let mut assembler = TokenTextAssembler::new(
        ctx.handle.engine(),
        sampling.effort.enabled(),
        sampling.ignore_eos,
        stop_sequences,
        tools.enabled(),
    );

    if !is_stream {
        let mut full_reasoning = String::new();
        let mut full_content = String::new();
        let mut finish_reason_code = ffi::SF_FINISH_STOP;

        while let Ok(ev) = event_rx.recv() {
            if let StreamEvent::Burst(burst) = ev {
                let delta = assembler.push_burst(&burst);
                full_reasoning.push_str(&delta.reasoning_delta);
                full_content.push_str(&delta.content_delta);
                if delta.hit_stop_sequence {
                    ctx.handle.cancel(req_id);
                    req_guard.mark_completed();
                    finish_reason_code = ffi::SF_FINISH_STOP;
                    break;
                }
                if burst.is_finished {
                    req_guard.mark_completed();
                    finish_reason_code = burst.finish_reason;
                    break;
                }
            }
        }

        let calls = tools.calls(&assembler.calls, "call", req_id);
        let finish_str = if calls.is_empty() {
            openai_finish_reason(finish_reason_code)
        } else {
            "tool_calls"
        };
        let cmpl_toks = assembler.completion_tokens;
        let total_toks = prompt_len + cmpl_toks;
        let mut body = String::with_capacity(full_content.len() + full_reasoning.len() + 512);
        let _ = write!(
            body,
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\
             \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}",
            json_quote(&cmpl_id),
            json_quote(&model_echo),
            if calls.is_empty() {
                json_quote(&full_content)
            } else if full_content.trim().is_empty() {
                "null".into()
            } else {
                json_quote(full_content.trim())
            },
        );
        if !calls.is_empty() {
            let list = calls
                .iter()
                .map(|c| c.chat_json(None))
                .collect::<Vec<_>>()
                .join(",");
            let _ = write!(body, ",\"tool_calls\":[{list}]");
        }
        if !full_reasoning.is_empty() {
            body.push_str(",\"reasoning_content\":");
            push_json_str(&mut body, &full_reasoning);
        }
        let _ = write!(
            body,
            "}},\"finish_reason\":{}}}],\
             \"usage\":{{\"prompt_tokens\":{prompt_len},\"completion_tokens\":{cmpl_toks},\
             \"total_tokens\":{total_toks},\
             \"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}},\
             \"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}}}",
            json_quote(finish_str),
            assembler.reasoning_tokens
        );
        write_json_response(stream, "200 OK", &body, req.keep_alive)?;
        return Ok(false);
    }

    // Streaming SSE (`stream: true`)
    let mut sse = SseWriter::start(stream, req.http_11, req.keep_alive)?;
    let mut sent_role = false;
    let mut chunk_count: u32 = 0;
    let mut finish_reason_code = ffi::SF_FINISH_STOP;
    let mut frame_buf = String::with_capacity(1024);

    while let Ok(ev) = event_rx.recv() {
        let StreamEvent::Burst(burst) = ev else {
            continue;
        };

        // Ensure single-step multi-token bursts still emit >= 2 timestamped SSE frames so
        // `bench.py`'s `(ntok - 1) / (t_last - t_first)` computes exact decode tok/s even on
        // ultra-short 1-step speculative completions!
        if chunk_count == 0 && burst.is_finished && burst.token_ids.len() > 1 {
            let first_sub = crate::engine_loop::StepBurst {
                token_ids: vec![burst.token_ids[0]],
                draft_accepted: 0,
                is_finished: false,
                finish_reason: ffi::SF_FINISH_NONE,
            };
            let rest_sub = crate::engine_loop::StepBurst {
                token_ids: burst.token_ids[1..].to_vec(),
                draft_accepted: burst.draft_accepted,
                is_finished: true,
                finish_reason: burst.finish_reason,
            };
            for sub in [first_sub, rest_sub] {
                let delta = assembler.push_burst(&sub);
                if !delta.reasoning_delta.is_empty() || !delta.content_delta.is_empty() {
                    frame_buf.clear();
                    append_chat_sse_delta(
                        &mut frame_buf,
                        &cmpl_id,
                        created,
                        &model_echo,
                        !sent_role,
                        &delta.reasoning_delta,
                        &delta.content_delta,
                    );
                    sent_role = true;
                    chunk_count += 1;
                    sse.send_raw_sse(&frame_buf)?;
                }
                if delta.hit_stop_sequence {
                    ctx.handle.cancel(req_id);
                    req_guard.mark_completed();
                    finish_reason_code = ffi::SF_FINISH_STOP;
                    break;
                }
                if sub.is_finished {
                    req_guard.mark_completed();
                    finish_reason_code = sub.finish_reason;
                    break;
                }
            }
            break;
        }

        let delta = assembler.push_burst(&burst);
        if !delta.reasoning_delta.is_empty() || !delta.content_delta.is_empty() {
            frame_buf.clear();
            append_chat_sse_delta(
                &mut frame_buf,
                &cmpl_id,
                created,
                &model_echo,
                !sent_role,
                &delta.reasoning_delta,
                &delta.content_delta,
            );
            sent_role = true;
            chunk_count += 1;
            sse.send_raw_sse(&frame_buf)?;
        }

        if delta.hit_stop_sequence {
            ctx.handle.cancel(req_id);
            req_guard.mark_completed();
            finish_reason_code = ffi::SF_FINISH_STOP;
            break;
        }
        if burst.is_finished {
            req_guard.mark_completed();
            finish_reason_code = burst.finish_reason;
            break;
        }
    }

    // Batch terminal finish_reason chunk + optional `include_usage` chunk + `[DONE]` cleanly!
    frame_buf.clear();
    let calls = tools.calls(&assembler.calls, "call", req_id);
    for (index, call) in calls.iter().enumerate() {
        let role = if sent_role {
            ""
        } else {
            "\"role\":\"assistant\","
        };
        let _ = write!(
            frame_buf,
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\
             \"choices\":[{{\"index\":0,\"delta\":{{{role}\"tool_calls\":[{}]}},\"finish_reason\":null}}]}}\n\n",
            json_quote(&cmpl_id),json_quote(&model_echo),call.chat_json(Some(index))
        );
        sent_role = true;
    }
    let finish_str = if calls.is_empty() {
        openai_finish_reason(finish_reason_code)
    } else {
        "tool_calls"
    };
    let role_prefix = if !sent_role {
        "\"role\":\"assistant\""
    } else {
        ""
    };
    let _ = write!(
        frame_buf,
        "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\
         \"choices\":[{{\"index\":0,\"delta\":{{{role_prefix}}},\"finish_reason\":{}}}]}}\n\n",
        json_quote(&cmpl_id),
        json_quote(&model_echo),
        json_quote(finish_str)
    );

    if include_usage {
        let cmpl_toks = assembler.completion_tokens;
        let total_toks = prompt_len + cmpl_toks;
        let _ = write!(
            frame_buf,
            "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\
             \"choices\":[],\
             \"usage\":{{\"prompt_tokens\":{prompt_len},\"completion_tokens\":{cmpl_toks},\
             \"total_tokens\":{total_toks},\
             \"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}},\
             \"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}}}}\n\n",
            json_quote(&cmpl_id),
            json_quote(&model_echo),
            assembler.reasoning_tokens
        );
    }
    frame_buf.push_str("data: [DONE]\n\n");
    sse.send_raw_sse(&frame_buf)?;
    sse.finish()?;
    Ok(!req.http_11)
}

fn append_chat_sse_delta(
    dst: &mut String,
    cmpl_id: &str,
    created: u64,
    model: &str,
    include_role: bool,
    reasoning_delta: &str,
    content_delta: &str,
) {
    dst.push_str("data: {\"id\":");
    push_json_str(dst, cmpl_id);
    let _ = write!(
        dst,
        ",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":"
    );
    push_json_str(dst, model);
    dst.push_str(",\"choices\":[{\"index\":0,\"delta\":{");
    let mut need_comma = false;
    if include_role {
        dst.push_str("\"role\":\"assistant\"");
        need_comma = true;
    }
    if !reasoning_delta.is_empty() {
        if need_comma {
            dst.push(',');
        }
        dst.push_str("\"reasoning_content\":");
        push_json_str(dst, reasoning_delta);
        need_comma = true;
    }
    if !content_delta.is_empty() {
        if need_comma {
            dst.push(',');
        }
        dst.push_str("\"content\":");
        push_json_str(dst, content_delta);
    }
    dst.push_str("},\"finish_reason\":null}]}\n\n");
}

// ============================================================================
// OpenAI Responses API (`POST /v1/responses` — Codex CLI & OpenAI Agents SDK)
// ============================================================================
fn handle_openai_responses(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let root = match parse_body_json(req) {
        Ok(v) => v,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "invalid_json");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let model_echo = ctx.resolve_model_echo(&root);
    let mut turns: Vec<ChatTurn> = Vec::new();

    if let Some(prev_id) = root.get("previous_response_id").and_then(|v| v.as_str()) {
        if !prev_id.is_empty() {
            if let Some(prev_turns) = ctx.load_previous_turns(prev_id) {
                turns.extend(prev_turns);
            }
        }
    }

    if let Some(instr) = root
        .get("instructions")
        .and_then(JsonVal::as_str)
        .filter(|s| !s.is_empty())
    {
        turns.insert(0, ChatTurn::new("system", instr.into()));
    }

    match root.get("input") {
        Some(JsonVal::Str(s)) => turns.push(ChatTurn::new("user", s.clone())),
        Some(JsonVal::Arr(items)) => {
            if let Err(e) = append_messages(&mut turns, items) {
                let err = openai_error_json(&e, "invalid_request_error", "invalid_content");
                write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
                return Ok(false);
            }
        }
        _ => {
            let err = openai_error_json(
                "Responses API requires 'input' (string or array)",
                "invalid_request_error",
                "missing_input",
            );
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    }

    if turns.is_empty() {
        let err = openai_error_json(
            "input produced zero messages",
            "invalid_request_error",
            "empty_input",
        );
        write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
        return Ok(false);
    }

    let sampling = match parse_common_sampling(ctx, &root, DEFAULT_MAX_TOKENS) {
        Ok(s) => s,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "invalid_parameter");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let is_stream = root
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let tools = Tools::new(&root);
    let prompt_tokens = match ctx.handle.engine().encode_request(
        &turns,
        &tools,
        sampling.effort,
        sampling.cache_salt_hash,
        sampling.flags,
    ) {
        Ok(toks) => toks,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "encode_chat_failed");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let prompt_len = prompt_tokens.len() as u32;
    let max_tokens = match clamp_max_tokens_for_prompt(ctx, prompt_len, sampling.max_tokens) {
        Ok(n) => n,
        Err(msg) => {
            let err = openai_error_json(&msg, "invalid_request_error", "context_length_exceeded");
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let req_id = ctx.handle.next_request_id();
    let resp_id = format!("resp_sf_{req_id}");
    let msg_id = format!("msg_sf_{req_id}");
    let created = unix_now_secs();
    let (event_tx, event_rx) = mpsc::channel::<StreamEvent>();
    let _stream_ctr = ActiveStreamCounter::new(&ctx.handle);

    let mut req_guard = ctx.handle.submit(SubmitJob {
        request_id: req_id,
        seed: sampling.seed,
        cache_salt_hash: sampling.cache_salt_hash,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        max_tokens,
        flags: sampling.flags,
        spec_mode_override: sampling.spec_mode_override,
        prompt_tokens,
        prediction_tokens: Vec::new(),
        event_tx,
    });

    let cached_tokens = match event_rx.recv() {
        Ok(StreamEvent::Admitted { cached_tokens }) => cached_tokens,
        Ok(StreamEvent::AdmitError { status }) => {
            req_guard.mark_completed();
            let (http_code, err_type) = if status == ffi::SF_ERR_INVALID_ARG {
                ("400 Bad Request", "invalid_request_error")
            } else {
                ("503 Service Unavailable", "server_error")
            };
            let err = openai_error_json(
                &format!("Engine rejected request: {}", ffi::status_name(status)),
                err_type,
                "admission_failed",
            );
            write_json_response(stream, http_code, &err, req.keep_alive)?;
            return Ok(false);
        }
        _ => {
            let err = openai_error_json("Engine loop closed", "server_error", "engine_closed");
            write_json_response(stream, "503 Service Unavailable", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let mut assembler = TokenTextAssembler::new(
        ctx.handle.engine(),
        sampling.effort.enabled(),
        sampling.ignore_eos,
        Vec::new(),
        tools.enabled(),
    );

    let mut writer = if is_stream {
        Some(SseWriter::start(stream, req.http_11, req.keep_alive)?)
    } else {
        None
    };
    let mut seq = 0u32;
    let mut emit = |event: &str, fields: String| -> std::io::Result<()> {
        if let Some(sse) = writer.as_mut() {
            sse.send_event(
                event,
                &format!("{{\"type\":\"{event}\",\"sequence_number\":{seq},{fields}}}"),
            )?;
            seq += 1;
        }
        Ok(())
    };
    let meta = format!(
        "\"id\":{},\"object\":\"response\",\"created_at\":{created},\"model\":{}",
        json_quote(&resp_id),
        json_quote(&model_echo)
    );
    if is_stream {
        let init = format!("\"response\":{{{meta},\"status\":\"in_progress\",\"output\":[]}}");
        emit("response.created", init.clone())?;
        emit("response.in_progress", init)?;
    }
    let mut assistant = ChatTurn::new("assistant", String::new());
    let text_fields = format!("\"item_id\":\"{msg_id}\",\"output_index\":0,\"content_index\":0");
    let open_message = || {
        format!("\"output_index\":0,\"item\":{{\"id\":\"{msg_id}\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}")
    };
    let open_part = || {
        format!(
            "{text_fields},\"part\":{{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}"
        )
    };
    while let Ok(ev) = event_rx.recv() {
        if let StreamEvent::Burst(burst) = ev {
            let delta = assembler.push_burst(&burst);
            assistant.reasoning.push_str(&delta.reasoning_delta);
            if !delta.content_delta.is_empty() {
                if is_stream {
                    if assistant.content.is_empty() {
                        emit("response.output_item.added", open_message())?;
                        emit("response.content_part.added", open_part())?;
                    }
                    emit(
                        "response.output_text.delta",
                        format!(
                            "{text_fields},\"delta\":{}",
                            json_quote(&delta.content_delta)
                        ),
                    )?;
                }
                assistant.content.push_str(&delta.content_delta);
            }
            if burst.is_finished {
                req_guard.mark_completed();
                break;
            }
        }
    }
    assistant.calls = tools.calls(&assembler.calls, "call", req_id);
    let mut output = Vec::new();
    let text = json_quote(&assistant.content);
    if !assistant.content.is_empty() || assistant.calls.is_empty() {
        let part = format!("{{\"type\":\"output_text\",\"text\":{text},\"annotations\":[]}}");
        let item = format!("{{\"id\":\"{msg_id}\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{part}]}}");
        if is_stream {
            if assistant.content.is_empty() {
                emit("response.output_item.added", open_message())?;
                emit("response.content_part.added", open_part())?;
            }
            emit(
                "response.output_text.done",
                format!("{text_fields},\"text\":{text}"),
            )?;
            emit(
                "response.content_part.done",
                format!("{text_fields},\"part\":{part}"),
            )?;
            emit(
                "response.output_item.done",
                format!("\"output_index\":0,\"item\":{item}"),
            )?;
        }
        output.push(item);
    }
    for call in &assistant.calls {
        let item = call.response_json(false);
        if is_stream {
            let index = output.len();
            let args = json_quote(&call.args.to_string());
            let fields = format!("\"item_id\":\"fc_{}\",\"output_index\":{index}", call.id);
            emit(
                "response.output_item.added",
                format!(
                    "\"output_index\":{index},\"item\":{}",
                    call.response_json(true)
                ),
            )?;
            emit(
                "response.function_call_arguments.delta",
                format!("{fields},\"delta\":{args}"),
            )?;
            emit(
                "response.function_call_arguments.done",
                format!(
                    "{fields},\"name\":{},\"arguments\":{args}",
                    json_quote(&call.name)
                ),
            )?;
            emit(
                "response.output_item.done",
                format!("\"output_index\":{index},\"item\":{item}"),
            )?;
        }
        output.push(item);
    }
    if root.get("store").and_then(JsonVal::as_bool) != Some(false) {
        turns.push(assistant);
        ctx.save_response_turns(resp_id, turns);
    }
    let body = format!(
        "{{{meta},\"status\":\"completed\",\"output\":[{}],\"output_text\":{text},\
         \"usage\":{{\"input_tokens\":{prompt_len},\
         \"input_tokens_details\":{{\"cached_tokens\":{cached_tokens}}},\
         \"output_tokens\":{},\"output_tokens_details\":{{\"reasoning_tokens\":{}}},\
         \"total_tokens\":{}}}}}",
        output.join(","),
        assembler.completion_tokens,
        assembler.reasoning_tokens,
        prompt_len + assembler.completion_tokens
    );
    if is_stream {
        emit("response.completed", format!("\"response\":{body}"))?;
    }
    if let Some(sse) = writer {
        sse.finish()?;
        Ok(!req.http_11)
    } else {
        write_json_response(stream, "200 OK", &body, req.keep_alive)?;
        Ok(false)
    }
}

// ============================================================================
// Anthropic Messages API (`POST /v1/messages` & `POST /v1/messages/count_tokens`)
// ============================================================================
fn parse_anthropic_turns(root: &JsonVal) -> Result<Vec<ChatTurn>, String> {
    let mut turns = Vec::new();
    if let Some(sys) = root.get("system") {
        let sys_text = extract_content_text(sys)?;
        if !sys_text.is_empty() {
            turns.push(ChatTurn::new("system", sys_text));
        }
    }
    let msgs = root
        .get("messages")
        .and_then(|v| v.as_arr())
        .ok_or_else(|| "messages must be a non-empty array".to_string())?;
    if msgs.is_empty() {
        return Err("messages array cannot be empty".to_string());
    }
    append_messages(&mut turns, msgs)?;
    Ok(turns)
}

fn handle_anthropic_count_tokens(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let root = match parse_body_json(req) {
        Ok(v) => v,
        Err(msg) => {
            let err = anthropic_error_json("invalid_request_error", &msg);
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let turns = match parse_anthropic_turns(&root) {
        Ok(t) => t,
        Err(msg) => {
            let err = anthropic_error_json("invalid_request_error", &msg);
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let effort = ReasoningEffort::resolve(&root);
    match Tools::new(&root).encode(ctx.handle.engine(), &turns, effort) {
        Ok(toks) => {
            let body = format!("{{\"input_tokens\":{}}}", toks.len());
            write_json_response(stream, "200 OK", &body, req.keep_alive)?;
        }
        Err(msg) => {
            let err = anthropic_error_json("api_error", &msg);
            write_json_response(stream, "500 Internal Server Error", &err, req.keep_alive)?;
        }
    }
    Ok(false)
}

fn handle_anthropic_messages(
    ctx: &ServerContext,
    req: &HttpRequest,
    stream: &mut TcpStream,
) -> std::io::Result<bool> {
    let root = match parse_body_json(req) {
        Ok(v) => v,
        Err(msg) => {
            let err = anthropic_error_json("invalid_request_error", &msg);
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let model_echo = ctx.resolve_model_echo(&root);
    let is_stream = root
        .get("stream")
        .and_then(JsonVal::as_bool)
        .unwrap_or(false);
    // Only Claude Code's nested search request bypasses model inference.
    if let Some(search) = crate::web_search::Search::from_request(&root) {
        return search.respond(
            req,
            stream,
            &model_echo,
            is_stream,
            ctx.handle.next_request_id(),
        );
    }
    let turns = match parse_anthropic_turns(&root) {
        Ok(t) => t,
        Err(msg) => {
            let err = anthropic_error_json("invalid_request_error", &msg);
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let sampling = match parse_common_sampling(ctx, &root, DEFAULT_MAX_TOKENS) {
        Ok(s) => s,
        Err(msg) => {
            let err = anthropic_error_json("invalid_request_error", &msg);
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let stop_sequences = parse_stop_sequences(&root, "stop_sequences");

    let tools = Tools::new(&root);
    let prompt_tokens = match ctx.handle.engine().encode_request(
        &turns,
        &tools,
        sampling.effort,
        sampling.cache_salt_hash,
        sampling.flags,
    ) {
        Ok(toks) => toks,
        Err(msg) => {
            let err = anthropic_error_json("invalid_request_error", &msg);
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };
    let prompt_len = prompt_tokens.len() as u32;
    let max_tokens = match clamp_max_tokens_for_prompt(ctx, prompt_len, sampling.max_tokens) {
        Ok(n) => n,
        Err(msg) => {
            let err = anthropic_error_json("invalid_request_error", &msg);
            write_json_response(stream, "400 Bad Request", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let req_id = ctx.handle.next_request_id();
    let msg_id = format!("msg_sf_{req_id}");
    let (event_tx, event_rx) = mpsc::channel::<StreamEvent>();
    let _stream_ctr = ActiveStreamCounter::new(&ctx.handle);

    let mut req_guard = ctx.handle.submit(SubmitJob {
        request_id: req_id,
        seed: sampling.seed,
        cache_salt_hash: sampling.cache_salt_hash,
        temperature: sampling.temperature,
        top_p: sampling.top_p,
        top_k: sampling.top_k,
        max_tokens,
        flags: sampling.flags,
        spec_mode_override: sampling.spec_mode_override,
        prompt_tokens,
        prediction_tokens: Vec::new(),
        event_tx,
    });

    let cached_tokens = match event_rx.recv() {
        Ok(StreamEvent::Admitted { cached_tokens }) => cached_tokens,
        Ok(StreamEvent::AdmitError { status }) => {
            req_guard.mark_completed();
            let (http_status, err_type) = match status {
                ffi::SF_ERR_INVALID_ARG => ("400 Bad Request", "invalid_request_error"),
                ffi::SF_ERR_ADMISSION_FULL | ffi::SF_ERR_OUT_OF_MEMORY => {
                    ("529 Overloaded", "overloaded_error")
                }
                _ => ("500 Internal Server Error", "api_error"),
            };
            let err = anthropic_error_json(
                err_type,
                &format!("Engine rejected request: {}", ffi::status_name(status)),
            );
            write_json_response(stream, http_status, &err, req.keep_alive)?;
            return Ok(false);
        }
        _ => {
            let err = anthropic_error_json("api_error", "Engine loop closed");
            write_json_response(stream, "500 Internal Server Error", &err, req.keep_alive)?;
            return Ok(false);
        }
    };

    let mut assembler = TokenTextAssembler::new(
        ctx.handle.engine(),
        sampling.effort.enabled(),
        sampling.ignore_eos,
        stop_sequences,
        tools.enabled(),
    );

    if !is_stream {
        let mut full_thinking = String::new();
        let mut full_text = String::new();
        let mut finish_code = ffi::SF_FINISH_STOP;
        let mut hit_stop = false;

        while let Ok(ev) = event_rx.recv() {
            if let StreamEvent::Burst(burst) = ev {
                let delta = assembler.push_burst(&burst);
                full_thinking.push_str(&delta.reasoning_delta);
                full_text.push_str(&delta.content_delta);
                if delta.hit_stop_sequence {
                    hit_stop = true;
                    ctx.handle.cancel(req_id);
                    req_guard.mark_completed();
                    break;
                }
                if burst.is_finished {
                    req_guard.mark_completed();
                    finish_code = burst.finish_reason;
                    break;
                }
            }
        }

        let calls = tools.calls(&assembler.calls, "toolu", req_id);
        let stop_reason = if calls.is_empty() {
            anthropic_stop_reason(finish_code, hit_stop)
        } else {
            "tool_use"
        };
        let stop_seq_json = match &assembler.matched_stop_sequence {
            Some(s) if calls.is_empty() => json_quote(s),
            _ => "null".to_string(),
        };
        let mut blocks = Vec::new();
        if !full_thinking.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"thinking\",\"thinking\":{},\"signature\":\"superfast-local-sig\"}}",
                json_quote(&full_thinking)
            ));
        }
        if !full_text.is_empty() || calls.is_empty() {
            blocks.push(format!(
                "{{\"type\":\"text\",\"text\":{}}}",
                json_quote(&full_text)
            ));
        }
        blocks.extend(calls.iter().map(|call| call.anthropic_json(false)));
        let content_arr = format!("[{}]", blocks.join(","));

        let uncached_input = prompt_len.saturating_sub(cached_tokens);
        let body = format!(
            "{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\"model\":{},\
             \"content\":{content_arr},\"stop_reason\":{},\"stop_sequence\":{stop_seq_json},\
             \"usage\":{{\"input_tokens\":{uncached_input},\"output_tokens\":{},\
             \"cache_read_input_tokens\":{cached_tokens},\"cache_creation_input_tokens\":0}}}}",
            json_quote(&msg_id),
            json_quote(&model_echo),
            json_quote(stop_reason),
            assembler.completion_tokens,
        );
        write_json_response(stream, "200 OK", &body, req.keep_alive)?;
        return Ok(false);
    }

    // Anthropic Streaming SSE (`message_start` -> `content_block_start` -> `content_block_delta` -> `content_block_stop` -> `message_delta` -> `message_stop`)
    let mut sse = SseWriter::start(stream, req.http_11, req.keep_alive)?;
    let uncached_input = prompt_len.saturating_sub(cached_tokens);
    sse.send_event(
        "message_start",
        &format!(
            "{{\"type\":\"message_start\",\"message\":{{\"id\":{},\"type\":\"message\",\"role\":\"assistant\",\
             \"model\":{},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\
             \"usage\":{{\"input_tokens\":{uncached_input},\"output_tokens\":0,\
             \"cache_read_input_tokens\":{cached_tokens},\"cache_creation_input_tokens\":0}}}}}}",
            json_quote(&msg_id),
            json_quote(&model_echo)
        ),
    )?;

    let mut block_index: u32 = 0;
    let mut opened_thinking = false;
    let mut opened_text = false;
    let mut finish_code = ffi::SF_FINISH_STOP;
    let mut hit_stop = false;

    while let Ok(ev) = event_rx.recv() {
        let StreamEvent::Burst(burst) = ev else {
            continue;
        };
        let delta = assembler.push_burst(&burst);

        if !delta.reasoning_delta.is_empty() {
            if !opened_thinking {
                sse.send_event(
                    "content_block_start",
                    &format!(
                        "{{\"type\":\"content_block_start\",\"index\":{block_index},\
                         \"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}"
                    ),
                )?;
                opened_thinking = true;
            }
            sse.send_event(
                "content_block_delta",
                &format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{block_index},\
                     \"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}}}",
                    json_quote(&delta.reasoning_delta)
                ),
            )?;
        }

        if !delta.content_delta.is_empty() {
            if opened_thinking && !opened_text {
                sse.send_event(
                    "content_block_delta",
                    &format!(
                        "{{\"type\":\"content_block_delta\",\"index\":{block_index},\
                         \"delta\":{{\"type\":\"signature_delta\",\"signature\":\"superfast-local-sig\"}}}}"
                    ),
                )?;
                sse.send_event(
                    "content_block_stop",
                    &format!("{{\"type\":\"content_block_stop\",\"index\":{block_index}}}"),
                )?;
                block_index += 1;
            }
            if !opened_text {
                sse.send_event(
                    "content_block_start",
                    &format!(
                        "{{\"type\":\"content_block_start\",\"index\":{block_index},\
                         \"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}"
                    ),
                )?;
                opened_text = true;
            }
            sse.send_event(
                "content_block_delta",
                &format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{block_index},\
                     \"delta\":{{\"type\":\"text_delta\",\"text\":{}}}}}",
                    json_quote(&delta.content_delta)
                ),
            )?;
        }

        if delta.hit_stop_sequence {
            hit_stop = true;
            ctx.handle.cancel(req_id);
            req_guard.mark_completed();
            break;
        }
        if burst.is_finished {
            req_guard.mark_completed();
            finish_code = burst.finish_reason;
            break;
        }
    }

    let calls = tools.calls(&assembler.calls, "toolu", req_id);
    if !opened_thinking && !opened_text && calls.is_empty() {
        sse.send_event(
            "content_block_start",
            "{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}",
        )?;
        opened_text = true;
    }
    if opened_thinking || opened_text {
        if opened_thinking && !opened_text {
            sse.send_event(
                "content_block_delta",
                &format!(
                    "{{\"type\":\"content_block_delta\",\"index\":{block_index},\
                     \"delta\":{{\"type\":\"signature_delta\",\"signature\":\"superfast-local-sig\"}}}}"
                ),
            )?;
        }
        sse.send_event(
            "content_block_stop",
            &format!("{{\"type\":\"content_block_stop\",\"index\":{block_index}}}"),
        )?;
    }

    for (offset, call) in calls.iter().enumerate() {
        let index = block_index as usize + usize::from(opened_thinking || opened_text) + offset;
        sse.send_event(
            "content_block_start",
            &format!(
                "{{\"type\":\"content_block_start\",\"index\":{index},\"content_block\":{}}}",
                call.anthropic_json(true)
            ),
        )?;
        sse.send_event("content_block_delta", &format!(
            "{{\"type\":\"content_block_delta\",\"index\":{index},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}}}",
            json_quote(&call.args.to_string())))?;
        sse.send_event(
            "content_block_stop",
            &format!("{{\"type\":\"content_block_stop\",\"index\":{index}}}"),
        )?;
    }
    let stop_reason = if calls.is_empty() {
        anthropic_stop_reason(finish_code, hit_stop)
    } else {
        "tool_use"
    };
    let stop_seq_json = match &assembler.matched_stop_sequence {
        Some(s) if calls.is_empty() => json_quote(s),
        _ => "null".to_string(),
    };
    sse.send_event(
        "message_delta",
        &format!(
            "{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":{},\"stop_sequence\":{stop_seq_json}}},\
             \"usage\":{{\"output_tokens\":{}}}}}",
            json_quote(stop_reason),
            assembler.completion_tokens
        ),
    )?;
    sse.send_event("message_stop", "{\"type\":\"message_stop\"}")?;
    sse.finish()?;
    Ok(!req.http_11)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_defaults_and_explicit_overrides() {
        let parse = |body: &str| {
            parse_sampling_controls(&JsonVal::parse(body).unwrap(), crate::DEFAULT_TEMPERATURE)
                .unwrap()
        };
        assert_eq!(parse("{}"), (0.6, 0.95, 20));
        assert_eq!(
            parse(r#"{"temperature":null,"top_p":null,"top_k":null}"#),
            (0.6, 0.95, 20)
        );
        assert_eq!(parse(r#"{"temperature":1}"#), (1.0, 0.95, 20));
        assert_eq!(parse(r#"{"temperature":0}"#), (0.0, 1.0, 0));
        assert_eq!(parse(r#"{"top_k":0,"top_p":1}"#), (0.6, 1.0, 0));
        assert_eq!(parse(r#"{"top_k":-1}"#), (0.6, 0.95, 0));
        assert_eq!(parse(r#"{"top_p":1}"#), (0.6, 1.0, 20));
        assert_eq!(parse(r#"{"top_k":64,"top_p":0.8}"#), (0.6, 0.8, 64));
        let empty = JsonVal::parse("{}").unwrap();
        assert_eq!(parse_sampling_controls(&empty, 0.0).unwrap(), (0.0, 1.0, 0));
    }

    #[test]
    fn effort_aliases_and_disable_precedence() {
        use ReasoningEffort::*;
        for (body, expected) in [
            ("{}", Off),
            (r#"{"reasoning_effort":"minimal"}"#, Low),
            (r#"{"reasoning":{"effort":"ultracode"}}"#, XHigh),
            (r#"{"effort":"extra","enable_thinking":true}"#, XHigh),
            (
                r#"{"chat_template_kwargs":{"reasoning_effort":"low"}}"#,
                Low,
            ),
            (r#"{"thinking":{"type":"adaptive"}}"#, High),
            (r#"{"thinking":{"type":"enabled"}}"#, High),
            (r#"{"thinking":{"type":"enabled"},"effort":"none"}"#, Off),
            (r#"{"thinking":false,"effort":"max"}"#, Off),
            (r#"{"thinking":0,"effort":"low"}"#, Off),
            (r#"{"thinking":{"budget_tokens":0},"effort":"xhigh"}"#, Off),
            (
                r#"{"reasoning_budget_tokens":-1,"enable_thinking":true}"#,
                Off,
            ),
        ] {
            let root = JsonVal::parse(body).unwrap();
            assert_eq!(ReasoningEffort::resolve(&root), expected, "{body}");
        }
    }
}
