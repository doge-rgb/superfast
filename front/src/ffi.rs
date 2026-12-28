//! Zero-dependency POSIX `dlopen`/`dlsym` FFI bindings to `include/sf_abi.h` (ABI v1).

use crate::tools::{ChatTurn, Tools};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::Mutex;

pub const SF_ABI_VERSION: u32 = 1;

pub const SF_BACKEND_AUTO: u8 = 0;
pub const SF_BACKEND_DIRECT: u8 = 1;
pub const SF_BACKEND_METAL: u8 = 2;

// Engine capability bitmask (`sf_engine_info_t::capabilities`)
pub const SF_CAP_QUANT_AFFINE: u64 = 1u64 << 0;
pub const SF_CAP_BF16_NATIVE: u64 = 1u64 << 1;
pub const SF_CAP_DFLASH2: u64 = 1u64 << 2;
pub const SF_CAP_MTP: u64 = 1u64 << 3;
pub const SF_CAP_SKELETON_SAM: u64 = 1u64 << 4;
pub const SF_CAP_COPY_DRAFTER: u64 = 1u64 << 5;
pub const SF_CAP_RADIX_CACHE: u64 = 1u64 << 6;
pub const SF_CAP_G15D_REG_DIRECT: u64 = 1u64 << 7;
pub const SF_CAP_DIRECT_M5: u64 = 1u64 << 8;

// Speculative decoding modes (`sf_init_cfg_t::spec_mode` & `sf_req_params_t::spec_mode_override`)
pub const SF_SPEC_DEFAULT: u32 = 0;
pub const SF_SPEC_NONE: u32 = 1;
pub const SF_SPEC_MTP: u32 = 2;
pub const SF_SPEC_DFLASH2: u32 = 3;
pub const SF_SPEC_DFLASH2_TREE: u32 = 4;

// Per-request submission flags (`sf_req_params_t::flags`)
pub const SF_REQ_FLAG_ENABLE_THINKING: u32 = 1u32 << 0;
pub const SF_REQ_FLAG_IGNORE_EOS: u32 = 1u32 << 1;
pub const SF_REQ_FLAG_NO_PREFIX_CACHE: u32 = 1u32 << 2;
pub const SF_REQ_FLAG_NO_SAM_COPY: u32 = 1u32 << 3;

// Finish reasons (`sf_step_token_t::finish_reason`)
pub const SF_FINISH_NONE: u8 = 0;
pub const SF_FINISH_STOP: u8 = 1;
pub const SF_FINISH_LENGTH: u8 = 2;
pub const SF_FINISH_CANCELLED: u8 = 3;
pub const SF_FINISH_FAULT: u8 = 4;

// Special Qwen4 tokens (`include/sf_config.h`)
pub const QWEN4_TOK_ENDOFTEXT: i32 = 248_044;
pub const QWEN4_TOK_IM_START: i32 = 248_045;
pub const QWEN4_TOK_TOOL_START: i32 = 248_058;
pub const QWEN4_TOK_TOOL_END: i32 = 248_059;
pub const QWEN4_TOK_IM_END: i32 = 248_046;
pub const QWEN4_TOK_THINK_START: i32 = 248_068;
pub const QWEN4_TOK_THINK_END: i32 = 248_069;

// Status codes (`sf_status_t`)
pub const SF_OK: i32 = 0;
pub const SF_ERR_INVALID_ARG: i32 = -1;
pub const SF_ERR_ABI_MISMATCH: i32 = -2;
pub const SF_ERR_IO_OR_PACK: i32 = -3;
pub const SF_ERR_METAL_INIT: i32 = -4;
pub const SF_ERR_ADMISSION_FULL: i32 = -5;
pub const SF_ERR_NOT_FOUND: i32 = -6;
pub const SF_ERR_OUT_OF_MEMORY: i32 = -7;
pub const SF_ERR_NUMERICAL_FAULT: i32 = -8;
pub const SF_ERR_INTERNAL: i32 = -9;

pub fn status_name(rc: i32) -> &'static str {
    match rc {
        SF_OK => "SF_OK",
        SF_ERR_INVALID_ARG => "SF_ERR_INVALID_ARG",
        SF_ERR_ABI_MISMATCH => "SF_ERR_ABI_MISMATCH",
        SF_ERR_IO_OR_PACK => "SF_ERR_IO_OR_PACK",
        SF_ERR_METAL_INIT => "SF_ERR_METAL_INIT",
        SF_ERR_ADMISSION_FULL => "SF_ERR_ADMISSION_FULL",
        SF_ERR_NOT_FOUND => "SF_ERR_NOT_FOUND",
        SF_ERR_OUT_OF_MEMORY => "SF_ERR_OUT_OF_MEMORY",
        SF_ERR_NUMERICAL_FAULT => "SF_ERR_NUMERICAL_FAULT",
        SF_ERR_INTERNAL => "SF_ERR_INTERNAL",
        _ => "SF_ERR_UNKNOWN",
    }
}

pub fn spec_mode_name(mode: u32) -> &'static str {
    match mode {
        SF_SPEC_DEFAULT => "default",
        SF_SPEC_NONE => "none",
        SF_SPEC_MTP => "mtp",
        SF_SPEC_DFLASH2 => "dflash2",
        SF_SPEC_DFLASH2_TREE => "dflash2-tree",
        _ => "unknown",
    }
}

pub fn parse_spec_mode(s: &str) -> Result<u32, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "default" => Ok(SF_SPEC_DEFAULT),
        "none" | "off" => Ok(SF_SPEC_NONE),
        "mtp" => Ok(SF_SPEC_MTP),
        "dflash2" | "dflash" => Ok(SF_SPEC_DFLASH2),
        "dflash2-tree" | "dflash2_tree" | "tree" => Ok(SF_SPEC_DFLASH2_TREE),
        other => Err(format!(
            "invalid --spec-mode '{other}' (expected dflash2-tree|dflash2|mtp|none)"
        )),
    }
}

pub fn active_backend_name(capabilities: u64) -> &'static str {
    if capabilities & SF_CAP_DIRECT_M5 != 0 {
        "direct"
    } else {
        "metal"
    }
}

pub fn capability_names(caps: u64) -> Vec<&'static str> {
    let mut out = Vec::new();
    if (caps & SF_CAP_QUANT_AFFINE) != 0 {
        out.push("quant_affine");
    }
    if (caps & SF_CAP_BF16_NATIVE) != 0 {
        out.push("bf16_native");
    }
    if (caps & SF_CAP_DFLASH2) != 0 {
        out.push("dflash2");
    }
    if (caps & SF_CAP_MTP) != 0 {
        out.push("mtp");
    }
    if (caps & SF_CAP_SKELETON_SAM) != 0 {
        out.push("skeleton_sam");
    }
    if (caps & SF_CAP_COPY_DRAFTER) != 0 {
        out.push("copy_drafter");
    }
    if (caps & SF_CAP_RADIX_CACHE) != 0 {
        out.push("radix_cache");
    }
    if (caps & SF_CAP_G15D_REG_DIRECT) != 0 {
        out.push("g15d_reg_direct");
    }
    if (caps & SF_CAP_DIRECT_M5) != 0 {
        out.push("direct_m5");
    }
    out
}

#[repr(C)]
pub struct SfEngineOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfInitCfg {
    pub abi_version: u32,
    pub max_slots: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_radix_checkpoints: u32,
    pub spec_mode: u32,
    pub max_verify_rows_c1: u32,
    pub prefill_chunk_size: u32,
    pub model_path: *const c_char,
    pub draft_model_path: *const c_char,
    pub tokenizer_path: *const c_char,
    pub binary_archive_path: *const c_char,
    pub enable_radix_cache: u8,
    pub enable_sam_and_copy: u8,
    pub quantize_drafter_q4: u8,
    pub gdn_state_bf16_ckpt: u8,
    pub backend_mode: u8,
    pub reserved: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfEngineInfo {
    pub abi_version: u32,
    pub vocab_size: u32,
    pub max_slots: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub active_spec_mode: u32,
    pub capabilities: u64,
    pub model_bytes_mapped: u64,
    pub draft_bytes_mapped: u64,
    pub engine_name: [c_char; 64],
    pub model_name: [c_char; 64],
}

impl SfEngineInfo {
    pub fn engine_name_str(&self) -> String {
        c_char_array_to_string(&self.engine_name)
    }

    pub fn model_name_str(&self) -> String {
        c_char_array_to_string(&self.model_name)
    }
}

fn c_char_array_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .map(|&c| c as u8)
        .take_while(|&b| b != 0)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SfChatMsg {
    pub role: *const c_char,
    pub content: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SfReqParams {
    pub request_id: u64,
    pub seed: u64,
    pub cache_salt_hash: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: i32,
    pub flags: u32,
    pub spec_mode_override: u32,
    pub prediction_tokens: *const i32,
    pub prediction_len: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SfStepToken {
    pub request_id: u64,
    pub token_id: i32,
    pub is_finished: u8,
    pub finish_reason: u8,
    pub draft_source: u8,
    pub reserved: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SfMetrics {
    pub steps_total: u64,
    pub prefill_tokens_total: u64,
    pub cached_prefix_tokens_total: u64,
    pub emitted_tokens_total: u64,
    pub draft_proposed_total: u64,
    pub draft_accepted_total: u64,
    pub dflash_accepted_total: u64,
    pub sam_accepted_total: u64,
    pub copy_accepted_total: u64,
    pub radix_cache_hits: u64,
    pub radix_cache_misses: u64,
    pub active_slots: u32,
    pub kv_used_pages: u32,
    pub kv_total_pages: u32,
    pub radix_cached_nodes: u32,
    pub total_prefill_gpu_ms: f64,
    pub total_decode_gpu_ms: f64,
    pub total_draft_gpu_ms: f64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SfRuntimeMetrics {
    pub ll12_direct_dispatches: u64,
    pub ll12_group_dispatches: u64,
    pub ll12_tiled_dispatches: u64,
    pub bf16_fallback_dispatches: u64,
    pub ple_host_gather_us: u64,
    pub ple_wait_before_commit_us: u64,
    pub ple_rows: u64,
    pub ll12_resident_bytes: u64,
    pub metal_allocated_bytes: u64,
    pub metal_current_allocated_bytes: u64,
    pub kv_pool_bytes: u64,
    pub scratch_bytes: u64,
    pub mtp_proposed_total: u64,
    pub mtp_accepted_total: u64,
    pub mtp_prefix_resumes: u64,
    pub mtp_prefix_fallbacks: u64,
    pub max_verify_slots: u64,
    pub max_verify_rows: u64,
    pub ple_prefetched_rows: u64,
    pub ll12_routed_bytes: u64,
}

// Compile-time struct size, alignment, and byte-offset verification matching `include/sf_abi.h`.
const _: () = {
    assert!(std::mem::size_of::<*const c_void>() == 8);

    assert!(std::mem::size_of::<SfInitCfg>() == 72);
    assert!(std::mem::align_of::<SfInitCfg>() == 8);
    assert!(std::mem::offset_of!(SfInitCfg, abi_version) == 0);
    assert!(std::mem::offset_of!(SfInitCfg, max_slots) == 4);
    assert!(std::mem::offset_of!(SfInitCfg, max_model_len) == 8);
    assert!(std::mem::offset_of!(SfInitCfg, kv_pool_tokens) == 12);
    assert!(std::mem::offset_of!(SfInitCfg, max_radix_checkpoints) == 16);
    assert!(std::mem::offset_of!(SfInitCfg, spec_mode) == 20);
    assert!(std::mem::offset_of!(SfInitCfg, max_verify_rows_c1) == 24);
    assert!(std::mem::offset_of!(SfInitCfg, prefill_chunk_size) == 28);
    assert!(std::mem::offset_of!(SfInitCfg, model_path) == 32);
    assert!(std::mem::offset_of!(SfInitCfg, draft_model_path) == 40);
    assert!(std::mem::offset_of!(SfInitCfg, tokenizer_path) == 48);
    assert!(std::mem::offset_of!(SfInitCfg, binary_archive_path) == 56);
    assert!(std::mem::offset_of!(SfInitCfg, enable_radix_cache) == 64);
    assert!(std::mem::offset_of!(SfInitCfg, enable_sam_and_copy) == 65);
    assert!(std::mem::offset_of!(SfInitCfg, quantize_drafter_q4) == 66);
    assert!(std::mem::offset_of!(SfInitCfg, gdn_state_bf16_ckpt) == 67);
    assert!(std::mem::offset_of!(SfInitCfg, backend_mode) == 68);
    assert!(std::mem::offset_of!(SfInitCfg, reserved) == 69);

    assert!(std::mem::size_of::<SfEngineInfo>() == 176);
    assert!(std::mem::align_of::<SfEngineInfo>() == 8);
    assert!(std::mem::offset_of!(SfEngineInfo, abi_version) == 0);
    assert!(std::mem::offset_of!(SfEngineInfo, vocab_size) == 4);
    assert!(std::mem::offset_of!(SfEngineInfo, max_slots) == 8);
    assert!(std::mem::offset_of!(SfEngineInfo, max_model_len) == 12);
    assert!(std::mem::offset_of!(SfEngineInfo, kv_pool_tokens) == 16);
    assert!(std::mem::offset_of!(SfEngineInfo, active_spec_mode) == 20);
    assert!(std::mem::offset_of!(SfEngineInfo, capabilities) == 24);
    assert!(std::mem::offset_of!(SfEngineInfo, model_bytes_mapped) == 32);
    assert!(std::mem::offset_of!(SfEngineInfo, draft_bytes_mapped) == 40);
    assert!(std::mem::offset_of!(SfEngineInfo, engine_name) == 48);
    assert!(std::mem::offset_of!(SfEngineInfo, model_name) == 112);

    assert!(std::mem::size_of::<SfChatMsg>() == 16);
    assert!(std::mem::align_of::<SfChatMsg>() == 8);
    assert!(std::mem::offset_of!(SfChatMsg, role) == 0);
    assert!(std::mem::offset_of!(SfChatMsg, content) == 8);

    assert!(std::mem::size_of::<SfReqParams>() == 64);
    assert!(std::mem::align_of::<SfReqParams>() == 8);
    assert!(std::mem::offset_of!(SfReqParams, request_id) == 0);
    assert!(std::mem::offset_of!(SfReqParams, seed) == 8);
    assert!(std::mem::offset_of!(SfReqParams, cache_salt_hash) == 16);
    assert!(std::mem::offset_of!(SfReqParams, temperature) == 24);
    assert!(std::mem::offset_of!(SfReqParams, top_p) == 28);
    assert!(std::mem::offset_of!(SfReqParams, top_k) == 32);
    assert!(std::mem::offset_of!(SfReqParams, max_tokens) == 36);
    assert!(std::mem::offset_of!(SfReqParams, flags) == 40);
    assert!(std::mem::offset_of!(SfReqParams, spec_mode_override) == 44);
    assert!(std::mem::offset_of!(SfReqParams, prediction_tokens) == 48);
    assert!(std::mem::offset_of!(SfReqParams, prediction_len) == 56);
    assert!(std::mem::offset_of!(SfReqParams, reserved) == 60);

    assert!(std::mem::size_of::<SfStepToken>() == 16);
    assert!(std::mem::align_of::<SfStepToken>() == 8);
    assert!(std::mem::offset_of!(SfStepToken, request_id) == 0);
    assert!(std::mem::offset_of!(SfStepToken, token_id) == 8);
    assert!(std::mem::offset_of!(SfStepToken, is_finished) == 12);
    assert!(std::mem::offset_of!(SfStepToken, finish_reason) == 13);
    assert!(std::mem::offset_of!(SfStepToken, draft_source) == 14);
    assert!(std::mem::offset_of!(SfStepToken, reserved) == 15);

    assert!(std::mem::size_of::<SfMetrics>() == 128);
    assert!(std::mem::align_of::<SfMetrics>() == 8);
    assert!(std::mem::offset_of!(SfMetrics, steps_total) == 0);
    assert!(std::mem::offset_of!(SfMetrics, prefill_tokens_total) == 8);
    assert!(std::mem::offset_of!(SfMetrics, cached_prefix_tokens_total) == 16);
    assert!(std::mem::offset_of!(SfMetrics, emitted_tokens_total) == 24);
    assert!(std::mem::offset_of!(SfMetrics, draft_proposed_total) == 32);
    assert!(std::mem::offset_of!(SfMetrics, draft_accepted_total) == 40);
    assert!(std::mem::offset_of!(SfMetrics, dflash_accepted_total) == 48);
    assert!(std::mem::offset_of!(SfMetrics, sam_accepted_total) == 56);
    assert!(std::mem::offset_of!(SfMetrics, copy_accepted_total) == 64);
    assert!(std::mem::offset_of!(SfMetrics, radix_cache_hits) == 72);
    assert!(std::mem::offset_of!(SfMetrics, radix_cache_misses) == 80);
    assert!(std::mem::offset_of!(SfMetrics, active_slots) == 88);
    assert!(std::mem::offset_of!(SfMetrics, kv_used_pages) == 92);
    assert!(std::mem::offset_of!(SfMetrics, kv_total_pages) == 96);
    assert!(std::mem::offset_of!(SfMetrics, radix_cached_nodes) == 100);
    assert!(std::mem::offset_of!(SfMetrics, total_prefill_gpu_ms) == 104);
    assert!(std::mem::offset_of!(SfMetrics, total_decode_gpu_ms) == 112);
    assert!(std::mem::offset_of!(SfMetrics, total_draft_gpu_ms) == 120);

    assert!(std::mem::size_of::<SfRuntimeMetrics>() == 160);
    assert!(std::mem::align_of::<SfRuntimeMetrics>() == 8);
    assert!(std::mem::offset_of!(SfRuntimeMetrics, ll12_direct_dispatches) == 0);
    assert!(std::mem::offset_of!(SfRuntimeMetrics, ple_host_gather_us) == 32);
    assert!(std::mem::offset_of!(SfRuntimeMetrics, metal_allocated_bytes) == 64);
    assert!(std::mem::offset_of!(SfRuntimeMetrics, mtp_proposed_total) == 96);
    assert!(std::mem::offset_of!(SfRuntimeMetrics, mtp_prefix_fallbacks) == 120);
};

// Raw POSIX dlopen / dlsym / dlclose / dlerror
const RTLD_NOW: c_int = 0x2;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;
#[cfg(not(target_os = "macos"))]
const RTLD_LOCAL: c_int = 0x0;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
    fn dlerror() -> *const c_char;
}

fn last_dlerror() -> String {
    unsafe {
        let p = dlerror();
        if p.is_null() {
            "unknown dynamic linker error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

type FnEngineCreate = unsafe extern "C" fn(*const SfInitCfg, *mut *mut SfEngineOpaque) -> i32;
type FnEngineDestroy = unsafe extern "C" fn(*mut SfEngineOpaque);
type FnEngineInfo = unsafe extern "C" fn(*const SfEngineOpaque, *mut SfEngineInfo) -> i32;
type FnEngineMetrics = unsafe extern "C" fn(*const SfEngineOpaque, *mut SfMetrics) -> i32;
type FnEngineRuntimeMetrics =
    unsafe extern "C" fn(*const SfEngineOpaque, *mut SfRuntimeMetrics) -> i32;
type FnEngineResetCache = unsafe extern "C" fn(*mut SfEngineOpaque) -> i32;
type FnEngineTokenize = unsafe extern "C" fn(
    *const SfEngineOpaque,
    *const c_char,
    usize,
    *mut i32,
    usize,
    *mut usize,
) -> i32;
type FnEngineEncodeChat = unsafe extern "C" fn(
    *const SfEngineOpaque,
    *const SfChatMsg,
    usize,
    c_int,
    *mut i32,
    usize,
    *mut usize,
) -> i32;
type FnEngineDetokenize = unsafe extern "C" fn(
    *const SfEngineOpaque,
    *const i32,
    usize,
    *mut c_char,
    usize,
    *mut usize,
) -> i32;
type FnEngineSubmit = unsafe extern "C" fn(
    *mut SfEngineOpaque,
    *const SfReqParams,
    *const i32,
    usize,
    *mut u32,
) -> i32;
type FnEngineCancel = unsafe extern "C" fn(*mut SfEngineOpaque, u64) -> i32;
type FnEngineAbortAll = unsafe extern "C" fn(*mut SfEngineOpaque) -> i32;
type FnEngineStep =
    unsafe extern "C" fn(*mut SfEngineOpaque, *mut SfStepToken, usize, *mut usize) -> i32;

#[derive(Clone, Debug)]
pub struct EngineInitOptions {
    pub lib_path: String,
    pub backend_mode: u8,
    pub model_path: String,
    pub draft_model_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub binary_archive_path: Option<String>,
    pub max_slots: u32,
    pub max_model_len: u32,
    pub kv_pool_tokens: u32,
    pub max_radix_checkpoints: u32,
    pub spec_mode: u32,
    pub max_verify_rows_c1: u32,
    pub prefill_chunk_size: u32,
    pub enable_radix_cache: bool,
    pub enable_sam_and_copy: bool,
    pub quantize_drafter_q4: bool,
    pub gdn_state_bf16_ckpt: bool,
}

// Keep only one long chat tokenization. Compare the original role/content
// bytes as well as thinking mode and cache namespace on every hit.
struct ChatEncoding {
    tools: Tools,
    turns: Vec<ChatTurn>,
    thinking: bool,
    salt: u64,
    tokens: Vec<i32>,
}

pub struct LoadedEngine {
    last_chat: Mutex<Option<ChatEncoding>>,
    dl_handle: *mut c_void,
    engine: *mut SfEngineOpaque,
    info: SfEngineInfo,
    fn_destroy: FnEngineDestroy,
    fn_info: FnEngineInfo,
    fn_metrics: FnEngineMetrics,
    fn_runtime_metrics: Option<FnEngineRuntimeMetrics>,
    fn_reset_cache: FnEngineResetCache,
    fn_tokenize: FnEngineTokenize,
    fn_ordinary: FnEngineTokenize,
    fn_encode_chat: FnEngineEncodeChat,
    fn_detokenize: FnEngineDetokenize,
    fn_submit: FnEngineSubmit,
    fn_cancel: FnEngineCancel,
    fn_abort_all: FnEngineAbortAll,
    fn_step: FnEngineStep,
}

// SAFETY: Mutable operations (`submit`, `cancel`, `abort_all`, `step`, `reset_cache`) are strictly
// serialized on the dedicated Engine Loop Thread; read-only tokenizer/detokenizer calls operate on
// immutable vocab tables with caller-owned output buffers (`const sf_engine_t*`).
unsafe impl Send for LoadedEngine {}
unsafe impl Sync for LoadedEngine {}

unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &'static str) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name {name}"))?;
    let _ = dlerror(); // clear previous error
    let raw = dlsym(handle, cname.as_ptr());
    if raw.is_null() {
        return Err(format!("missing symbol '{name}': {}", last_dlerror()));
    }
    debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&raw))
}

impl LoadedEngine {
    pub fn load(opts: &EngineInitOptions) -> Result<Self, String> {
        let c_lib = CString::new(opts.lib_path.as_str())
            .map_err(|_| "lib_path contains interior NUL byte".to_string())?;
        let handle = unsafe { dlopen(c_lib.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            return Err(format!(
                "dlopen('{}') failed: {}",
                opts.lib_path,
                last_dlerror()
            ));
        }

        let res = (|| unsafe {
            let fn_create: FnEngineCreate = load_sym(handle, "sf_engine_create")?;
            let fn_destroy: FnEngineDestroy = load_sym(handle, "sf_engine_destroy")?;
            let fn_info: FnEngineInfo = load_sym(handle, "sf_engine_info")?;
            let fn_metrics: FnEngineMetrics = load_sym(handle, "sf_engine_metrics")?;
            // ABI v1 libraries predating the optional runtime counters remain usable.
            let fn_runtime_metrics = load_sym(handle, "sf_engine_runtime_metrics").ok();
            let fn_reset_cache: FnEngineResetCache = load_sym(handle, "sf_engine_reset_cache")?;
            let fn_tokenize: FnEngineTokenize = load_sym(handle, "sf_engine_tokenize")?;
            let fn_ordinary: FnEngineTokenize = load_sym(handle, "sf_engine_tokenize_ordinary")?;
            let fn_encode_chat: FnEngineEncodeChat = load_sym(handle, "sf_engine_encode_chat")?;
            let fn_detokenize: FnEngineDetokenize = load_sym(handle, "sf_engine_detokenize")?;
            let fn_submit: FnEngineSubmit = load_sym(handle, "sf_engine_submit")?;
            let fn_cancel: FnEngineCancel = load_sym(handle, "sf_engine_cancel")?;
            let fn_abort_all: FnEngineAbortAll = load_sym(handle, "sf_engine_abort_all")?;
            let fn_step: FnEngineStep = load_sym(handle, "sf_engine_step")?;

            let c_model = CString::new(opts.model_path.as_str())
                .map_err(|_| "model_path contains interior NUL".to_string())?;
            let c_draft = match &opts.draft_model_path {
                Some(s) if !s.is_empty() => Some(
                    CString::new(s.as_str())
                        .map_err(|_| "draft_model_path contains interior NUL".to_string())?,
                ),
                _ => None,
            };
            let c_tok = match &opts.tokenizer_path {
                Some(s) if !s.is_empty() => Some(
                    CString::new(s.as_str())
                        .map_err(|_| "tokenizer_path contains interior NUL".to_string())?,
                ),
                _ => None,
            };
            let c_arch = match &opts.binary_archive_path {
                Some(s) if !s.is_empty() => Some(
                    CString::new(s.as_str())
                        .map_err(|_| "binary_archive_path contains interior NUL".to_string())?,
                ),
                _ => None,
            };

            let cfg = SfInitCfg {
                abi_version: SF_ABI_VERSION,
                max_slots: opts.max_slots,
                max_model_len: opts.max_model_len,
                kv_pool_tokens: opts.kv_pool_tokens,
                max_radix_checkpoints: opts.max_radix_checkpoints,
                spec_mode: opts.spec_mode,
                max_verify_rows_c1: opts.max_verify_rows_c1,
                prefill_chunk_size: opts.prefill_chunk_size,
                model_path: c_model.as_ptr(),
                draft_model_path: c_draft.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                tokenizer_path: c_tok.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                binary_archive_path: c_arch.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
                enable_radix_cache: u8::from(opts.enable_radix_cache),
                enable_sam_and_copy: u8::from(opts.enable_sam_and_copy),
                quantize_drafter_q4: u8::from(opts.quantize_drafter_q4),
                gdn_state_bf16_ckpt: u8::from(opts.gdn_state_bf16_ckpt),
                backend_mode: opts.backend_mode,
                reserved: [0u8; 3],
            };

            let mut engine: *mut SfEngineOpaque = ptr::null_mut();
            let rc = fn_create(&cfg, &mut engine);
            if rc != SF_OK || engine.is_null() {
                return Err(format!(
                    "sf_engine_create failed with {} ({rc})",
                    status_name(rc)
                ));
            }

            let mut info: SfEngineInfo = std::mem::zeroed();
            let info_rc = fn_info(engine, &mut info);
            if info_rc != SF_OK {
                fn_destroy(engine);
                return Err(format!(
                    "sf_engine_info failed with {} ({info_rc})",
                    status_name(info_rc)
                ));
            }
            if info.abi_version != SF_ABI_VERSION {
                fn_destroy(engine);
                return Err(format!(
                    "ABI mismatch: front expected ABI {SF_ABI_VERSION}, library reported {}",
                    info.abi_version
                ));
            }

            Ok(LoadedEngine {
                last_chat: Mutex::new(None),
                dl_handle: handle,
                engine,
                info,
                fn_destroy,
                fn_info,
                fn_metrics,
                fn_runtime_metrics,
                fn_reset_cache,
                fn_tokenize,
                fn_ordinary,
                fn_encode_chat,
                fn_detokenize,
                fn_submit,
                fn_cancel,
                fn_abort_all,
                fn_step,
            })
        })();

        if res.is_err() {
            unsafe {
                dlclose(handle);
            }
        }
        res
    }

    pub fn info(&self) -> &SfEngineInfo {
        &self.info
    }

    pub fn refresh_info(&self) -> Result<SfEngineInfo, i32> {
        let mut out: SfEngineInfo = unsafe { std::mem::zeroed() };
        let rc = unsafe { (self.fn_info)(self.engine, &mut out) };
        if rc == SF_OK {
            Ok(out)
        } else {
            Err(rc)
        }
    }

    pub fn metrics(&self) -> Result<SfMetrics, i32> {
        let mut out = SfMetrics::default();
        let rc = unsafe { (self.fn_metrics)(self.engine, &mut out) };
        if rc == SF_OK {
            Ok(out)
        } else {
            Err(rc)
        }
    }

    pub fn runtime_metrics(&self) -> Option<SfRuntimeMetrics> {
        let read = self.fn_runtime_metrics?;
        let mut out = SfRuntimeMetrics::default();
        let rc = unsafe { read(self.engine, &mut out) };
        (rc == SF_OK).then_some(out)
    }

    pub fn tokenize(&self, text: &str) -> Result<Vec<i32>, i32> {
        self.tokenize_with(self.fn_tokenize, text)
    }

    pub fn ordinary(&self, text: &str) -> Result<Vec<i32>, String> {
        self.tokenize_with(self.fn_ordinary, text)
            .map_err(|rc| format!("tokenize segment: {} ({rc})", status_name(rc)))
    }

    fn tokenize_with(&self, tokenize: FnEngineTokenize, text: &str) -> Result<Vec<i32>, i32> {
        if text.is_empty() {
            return Ok(Vec::new());
        }
        // Fast path buffer sized generously for UTF-8 input; falls back to exact query if needed.
        let guess = (text.len() / 2).max(32) + 16;
        let mut buf = vec![0i32; guess];
        let mut out_len: usize = 0;
        let rc = unsafe {
            tokenize(
                self.engine,
                text.as_ptr() as *const c_char,
                text.len(),
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
            )
        };
        if rc == SF_OK && out_len <= buf.len() {
            buf.truncate(out_len);
            return Ok(buf);
        }
        // Query exact length if initial buffer was too small or implementation requires 2-pass.
        let mut exact_len: usize = out_len;
        if exact_len <= buf.len() {
            let qrc = unsafe {
                tokenize(
                    self.engine,
                    text.as_ptr() as *const c_char,
                    text.len(),
                    ptr::null_mut(),
                    0,
                    &mut exact_len,
                )
            };
            if qrc != SF_OK && exact_len == 0 {
                return Err(if rc != SF_OK { rc } else { qrc });
            }
        }
        let mut buf2 = vec![0i32; exact_len.max(1)];
        let mut out_len2: usize = 0;
        let rc2 = unsafe {
            tokenize(
                self.engine,
                text.as_ptr() as *const c_char,
                text.len(),
                buf2.as_mut_ptr(),
                buf2.len(),
                &mut out_len2,
            )
        };
        if rc2 != SF_OK {
            return Err(rc2);
        }
        buf2.truncate(out_len2);
        Ok(buf2)
    }

    pub fn encode_request(
        &self,
        turns: &[ChatTurn],
        tools: &Tools,
        thinking: bool,
        salt: u64,
        flags: u32,
    ) -> Result<Vec<i32>, String> {
        let bytes: usize = turns.iter().map(|t| t.content.len() + t.role.len()).sum();
        if self.info.capabilities & SF_CAP_RADIX_CACHE == 0
            || flags & SF_REQ_FLAG_NO_PREFIX_CACHE != 0
            || !(8192..=2_097_152).contains(&bytes)
            || turns.len() > 256
        {
            return tools.encode(self, turns, thinking);
        }
        {
            let last = self.last_chat.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(chat) = last.as_ref() {
                if chat.salt == salt
                    && chat.thinking == thinking
                    && chat.turns == turns
                    && chat.tools == *tools
                {
                    return Ok(chat.tokens.clone());
                }
            }
        }
        let tokens = tools.encode(self, turns, thinking)?;
        if tokens.len() <= self.info.max_model_len as usize {
            let entry = ChatEncoding {
                tools: tools.clone(),
                turns: turns.to_vec(),
                thinking,
                salt,
                tokens: tokens.clone(),
            };
            *self.last_chat.lock().unwrap_or_else(|e| e.into_inner()) = Some(entry);
        }
        Ok(tokens)
    }

    pub fn encode_chat(
        &self,
        turns: &[ChatTurn],
        enable_thinking: bool,
    ) -> Result<Vec<i32>, String> {
        let mut c_roles = Vec::with_capacity(turns.len());
        let mut c_contents = Vec::with_capacity(turns.len());
        for t in turns {
            // Strip any accidental interior NUL bytes from untrusted JSON text safely.
            let clean_role = if t.role.as_bytes().contains(&0) {
                CString::new(t.role.replace('\0', "")).unwrap()
            } else {
                CString::new(t.role).unwrap()
            };
            let clean_content = if t.content.as_bytes().contains(&0) {
                CString::new(t.content.replace('\0', "")).unwrap()
            } else {
                CString::new(t.content.as_str()).unwrap()
            };
            c_roles.push(clean_role);
            c_contents.push(clean_content);
        }
        let msgs: Vec<SfChatMsg> = c_roles
            .iter()
            .zip(c_contents.iter())
            .map(|(r, c)| SfChatMsg {
                role: r.as_ptr(),
                content: c.as_ptr(),
            })
            .collect();

        let total_chars: usize = turns.iter().map(|t| t.content.len() + 24).sum();
        let guess = (total_chars / 2).max(64) + 64;
        let mut buf = vec![0i32; guess];
        let mut out_len: usize = 0;
        let think_flag: c_int = if enable_thinking { 1 } else { 0 };

        let rc = unsafe {
            (self.fn_encode_chat)(
                self.engine,
                msgs.as_ptr(),
                msgs.len(),
                think_flag,
                buf.as_mut_ptr(),
                buf.len(),
                &mut out_len,
            )
        };
        if rc == SF_OK && out_len <= buf.len() {
            buf.truncate(out_len);
            return Ok(buf);
        }

        let mut exact_len = out_len;
        if exact_len <= buf.len() {
            let qrc = unsafe {
                (self.fn_encode_chat)(
                    self.engine,
                    msgs.as_ptr(),
                    msgs.len(),
                    think_flag,
                    ptr::null_mut(),
                    0,
                    &mut exact_len,
                )
            };
            if qrc != SF_OK && exact_len == 0 {
                let code = if rc != SF_OK { rc } else { qrc };
                return Err(format!(
                    "sf_engine_encode_chat failed: {} ({code})",
                    status_name(code)
                ));
            }
        }
        let mut buf2 = vec![0i32; exact_len.max(1)];
        let mut out_len2: usize = 0;
        let rc2 = unsafe {
            (self.fn_encode_chat)(
                self.engine,
                msgs.as_ptr(),
                msgs.len(),
                think_flag,
                buf2.as_mut_ptr(),
                buf2.len(),
                &mut out_len2,
            )
        };
        if rc2 != SF_OK {
            return Err(format!(
                "sf_engine_encode_chat failed: {} ({rc2})",
                status_name(rc2)
            ));
        }
        buf2.truncate(out_len2);
        Ok(buf2)
    }

    pub fn detokenize_bytes(&self, tokens: &[i32]) -> Result<Vec<u8>, i32> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let guess = (tokens.len() * 16).max(64);
        let mut buf = vec![0u8; guess];
        let mut out_bytes: usize = 0;
        let rc = unsafe {
            (self.fn_detokenize)(
                self.engine,
                tokens.as_ptr(),
                tokens.len(),
                buf.as_mut_ptr() as *mut c_char,
                buf.len(),
                &mut out_bytes,
            )
        };
        if rc == SF_OK && out_bytes <= buf.len() {
            buf.truncate(out_bytes);
            return Ok(buf);
        }

        let mut exact_bytes = out_bytes;
        if exact_bytes <= buf.len() {
            let qrc = unsafe {
                (self.fn_detokenize)(
                    self.engine,
                    tokens.as_ptr(),
                    tokens.len(),
                    ptr::null_mut(),
                    0,
                    &mut exact_bytes,
                )
            };
            if qrc != SF_OK && exact_bytes == 0 {
                return Err(if rc != SF_OK { rc } else { qrc });
            }
        }
        let mut buf2 = vec![0u8; exact_bytes.max(1)];
        let mut out_bytes2: usize = 0;
        let rc2 = unsafe {
            (self.fn_detokenize)(
                self.engine,
                tokens.as_ptr(),
                tokens.len(),
                buf2.as_mut_ptr() as *mut c_char,
                buf2.len(),
                &mut out_bytes2,
            )
        };
        if rc2 != SF_OK {
            return Err(rc2);
        }
        buf2.truncate(out_bytes2);
        Ok(buf2)
    }

    // --- Mutable engine operations (ONLY invoked on the single Engine Loop Thread) ---

    pub unsafe fn submit_on_engine_thread(
        &self,
        params: &SfReqParams,
        prompt_tokens: &[i32],
    ) -> Result<u32, i32> {
        let mut cached_tokens: u32 = 0;
        let rc = (self.fn_submit)(
            self.engine,
            params as *const SfReqParams,
            prompt_tokens.as_ptr(),
            prompt_tokens.len(),
            &mut cached_tokens,
        );
        if rc == SF_OK {
            Ok(cached_tokens)
        } else {
            Err(rc)
        }
    }

    pub unsafe fn cancel_on_engine_thread(&self, request_id: u64) -> i32 {
        (self.fn_cancel)(self.engine, request_id)
    }

    #[allow(dead_code)]
    pub unsafe fn abort_all_on_engine_thread(&self) -> i32 {
        (self.fn_abort_all)(self.engine)
    }

    pub unsafe fn reset_cache_on_engine_thread(&self) -> i32 {
        self.last_chat
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        (self.fn_reset_cache)(self.engine)
    }

    pub unsafe fn step_on_engine_thread(&self, out_buf: &mut [SfStepToken]) -> Result<usize, i32> {
        let mut count: usize = 0;
        let rc = (self.fn_step)(self.engine, out_buf.as_mut_ptr(), out_buf.len(), &mut count);
        if rc == SF_OK {
            Ok(count.min(out_buf.len()))
        } else {
            Err(rc)
        }
    }
}

impl Drop for LoadedEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.engine.is_null() {
                let _ = (self.fn_abort_all)(self.engine);
                (self.fn_destroy)(self.engine);
                self.engine = ptr::null_mut();
            }
            if !self.dl_handle.is_null() {
                dlclose(self.dl_handle);
                self.dl_handle = ptr::null_mut();
            }
        }
    }
}
