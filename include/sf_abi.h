#ifndef SF_ABI_H
#define SF_ABI_H
// ============================================================================
// include/sf_abi.h — Fail-Closed C ABI for `libsuperfast.dylib`
//
// Zero external dependencies (pure C11 / C++20 compatible).
// Loaded via POSIX `dlopen` / `dlsym` by the zero-crate Rust HTTP server
// (`front/`) and C++/Python benchmark harnesses (`bench/`).
// ============================================================================

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SF_ABI_VERSION 1u

#define SF_BACKEND_AUTO   0u
#define SF_BACKEND_DIRECT 1u
#define SF_BACKEND_METAL  2u

// Engine capability bitmask (`sf_engine_info_t::capabilities`)
#define SF_CAP_QUANT_AFFINE      (1ULL << 0) // 4-bit / 8-bit MLX affine kernels active
#define SF_CAP_BF16_NATIVE       (1ULL << 1) // Native BF16 kernels active
#define SF_CAP_DFLASH2           (1ULL << 2) // Companion 5-layer DFlash2 drafter loaded
#define SF_CAP_MTP               (1ULL << 3) // Embedded 1-layer Lightning MTP head loaded
#define SF_CAP_SKELETON_SAM      (1ULL << 4) // O(1) identifier-renaming Suffix Automaton active
#define SF_CAP_COPY_DRAFTER      (1ULL << 5) // Adaptive n-gram context/prompt CopyPredictionDrafter active
#define SF_CAP_RADIX_CACHE       (1ULL << 6) // Radix prefix cache (QSA pages + GDN S checkpoints) active
#define SF_CAP_G15D_REG_DIRECT   (1ULL << 7) // applegpu_g15d Register-Direct Q4/Q8 simdgroup_matrix active
#define SF_CAP_DIRECT_M5         (1ULL << 8) // M5 Per-Core Neural Accelerator direct backend active

// Speculative decoding modes (`sf_init_cfg_t::spec_mode` & `sf_req_params_t::spec_mode_override`)
#define SF_SPEC_DEFAULT          0u // Inherit engine default
#define SF_SPEC_NONE             1u // Pure M=1 target decode (no speculation)
#define SF_SPEC_MTP              2u // Native 1-layer MTP head (+ optional SAM/Copy)
#define SF_SPEC_DFLASH2          3u // DFlash2 adaptive chain + SAM/Copy
#define SF_SPEC_DFLASH2_TREE     4u // DFlash2 probability tree (up to 16 nodes) + SAM/Copy

// Per-request submission flags (`sf_req_params_t::flags`)
#define SF_REQ_FLAG_ENABLE_THINKING  (1u << 0) // 1 = thinking ON; 0 = Qwen4 thinking-off format (oMLX bench default!)
#define SF_REQ_FLAG_IGNORE_EOS       (1u << 1) // 1 = do not stop on <|im_end|> / <|endoftext|> until max_tokens
#define SF_REQ_FLAG_NO_PREFIX_CACHE  (1u << 2) // 1 = force cold prefill (skip radix cache lookup & store)
#define SF_REQ_FLAG_NO_SAM_COPY      (1u << 3) // 1 = disable CPU SAM & Copy drafters for strict drafter-only A/B

// Finish reasons (`sf_step_token_t::finish_reason`)
#define SF_FINISH_NONE           0u
#define SF_FINISH_STOP           1u // EOS token or stop sequence hit
#define SF_FINISH_LENGTH         2u // max_tokens reached
#define SF_FINISH_CANCELLED      3u // Cancelled by caller
#define SF_FINISH_FAULT          4u // Numerical NaN/Inf or admission error

typedef enum sf_status_t {
    SF_OK                   =  0,
    SF_ERR_INVALID_ARG      = -1,
    SF_ERR_ABI_MISMATCH     = -2,
    SF_ERR_IO_OR_PACK       = -3,
    SF_ERR_METAL_INIT       = -4,
    SF_ERR_ADMISSION_FULL   = -5,
    SF_ERR_NOT_FOUND        = -6,
    SF_ERR_OUT_OF_MEMORY    = -7,
    SF_ERR_NUMERICAL_FAULT  = -8,
    SF_ERR_INTERNAL         = -9
} sf_status_t;

typedef struct sf_engine_t sf_engine_t;

typedef struct sf_init_cfg_t {
    uint32_t    abi_version;            // offset  0: must equal SF_ABI_VERSION (1)
    uint32_t    max_slots;              // offset  4: 1..64 (default 32)
    uint32_t    max_model_len;          // offset  8: max context per slot (default 1048576)
    uint32_t    kv_pool_tokens;         // offset 12: total paged QSA KV tokens across pool (0 = auto: 1048576 at >=256 GiB, else 524288)
    uint32_t    max_radix_checkpoints;  // offset 16: max cached GDN+conv prefix snapshots (default 128 -> ~3.8 GiB BF16)
    uint32_t    spec_mode;              // offset 20: SF_SPEC_* (default SF_SPEC_DFLASH2_TREE)
    uint32_t    max_verify_rows_c1;     // offset 24: max speculative/copy verify rows at C=1 (0 = 64 on M5, 32 legacy)
    uint32_t    prefill_chunk_size;     // offset 28: 64..16384, 0 = auto (16384 at >=512 GiB, else 4096)
    const char* model_path;             // offset 32: path to `.sfpack` file OR HF/MLX safetensors model directory
    const char* draft_model_path;       // offset 40: optional path to DFlash2 `.sfpack` or safetensors directory
    const char* tokenizer_path;         // offset 48: optional path to `tiktoken.model` / `tokenizer.json` (NULL = auto from model_path)
    const char* binary_archive_path;    // offset 56: optional MTLBinaryArchive path (NULL = backend default beside model)
    uint8_t     enable_radix_cache;     // offset 64: 1 = ON (default), 0 = OFF
    uint8_t     enable_sam_and_copy;    // offset 65: 1 = ON (default), 0 = OFF
    uint8_t     quantize_drafter_q4;    // offset 66: 1 = Q4 draft head and DFlash2 linears on M5, target weights unchanged
    uint8_t     gdn_state_bf16_ckpt;    // offset 67: 1 = compress parked Radix GDN checkpoints to BF16 (30 MiB vs 60 MiB)
    uint8_t     backend_mode;           // offset 68: SF_BACKEND_*, zero selects auto
    uint8_t     reserved[3];            // offset 69: must be 0
} sf_init_cfg_t;

typedef struct sf_engine_info_t {
    uint32_t abi_version;               // offset  0
    uint32_t vocab_size;                // offset  4: 248320
    uint32_t max_slots;                 // offset  8
    uint32_t max_model_len;             // offset 12
    uint32_t kv_pool_tokens;            // offset 16
    uint32_t active_spec_mode;          // offset 20
    uint64_t capabilities;              // offset 24: SF_CAP_*
    uint64_t model_bytes_mapped;        // offset 32
    uint64_t draft_bytes_mapped;        // offset 40
    char     engine_name[64];           // offset 48: e.g. "superfast-metal4-g15d-v0.1"
    char     model_name[64];            // offset 112
} sf_engine_info_t;

typedef struct sf_chat_msg_t {
    const char* role;                   // "system", "user", "assistant", "tool"
    const char* content;                // UTF-8 text content
} sf_chat_msg_t;

typedef struct sf_req_params_t {
    uint64_t request_id;                // offset  0: unique caller-assigned monotonic ID
    uint64_t seed;                      // offset  8: Philox4x32 RNG seed
    uint64_t cache_salt_hash;           // offset 16: 0 = shared default namespace; non-zero = isolated radix namespace
    float    temperature;               // offset 24: finite, values <= 1e-5f select greedy
    float    top_p;                     // offset 28: (0.0, 1.0] (1.0f = disabled)
    int32_t  top_k;                     // offset 32: <= 0 disables top_k
    int32_t  max_tokens;                // offset 36: max completion tokens
    uint32_t flags;                     // offset 40: SF_REQ_FLAG_*
    uint32_t spec_mode_override;        // offset 44: 0 = engine default, else SF_SPEC_*
    const int32_t* prediction_tokens;   // offset 48: optional OpenAI Predicted Outputs hint tokens (NULL = none)
    uint32_t prediction_len;            // offset 56: length of prediction_tokens
    uint32_t reserved;                  // offset 60: must be 0
} sf_req_params_t;

typedef struct sf_step_token_t {
    uint64_t request_id;                // offset  0
    int32_t  token_id;                  // offset  8: emitted token (<0 if terminal empty stop)
    uint8_t  is_finished;               // offset 12: 1 if request finished on or after this token
    uint8_t  finish_reason;             // offset 13: SF_FINISH_*
    uint8_t  draft_source;              // offset 14: 0=target_root, 1=dflash2, 2=mtp, 3=sam, 4=copy, 5=recycler
    uint8_t  reserved;                  // offset 15: 0
} sf_step_token_t;

typedef struct sf_metrics_t {
    uint64_t steps_total;
    uint64_t prefill_tokens_total;
    uint64_t cached_prefix_tokens_total;
    uint64_t emitted_tokens_total;
    uint64_t draft_proposed_total;
    uint64_t draft_accepted_total;
    uint64_t dflash_accepted_total;
    uint64_t sam_accepted_total;
    uint64_t copy_accepted_total;
    uint64_t radix_cache_hits;
    uint64_t radix_cache_misses;
    uint32_t active_slots;
    uint32_t kv_used_pages;
    uint32_t kv_total_pages;
    uint32_t radix_cached_nodes;
    double   total_prefill_gpu_ms;
    double   total_decode_gpu_ms;
    double   total_draft_gpu_ms;
} sf_metrics_t;

// Optional extension. Keep sf_metrics_t and its original symbol stable for
// existing clients. Counts refer to routed target MoE and standalone MTP.
typedef struct sf_runtime_metrics_t {
    uint64_t ll12_direct_dispatches;
    uint64_t ll12_group_dispatches;
    uint64_t ll12_tiled_dispatches;
    uint64_t bf16_fallback_dispatches;
    uint64_t ple_host_gather_us;
    uint64_t ple_wait_before_commit_us;
    uint64_t ple_rows;
    uint64_t ll12_resident_bytes;
    uint64_t metal_allocated_bytes;
    uint64_t metal_current_allocated_bytes;
    uint64_t kv_pool_bytes;
    uint64_t scratch_bytes;
    uint64_t mtp_proposed_total;
    uint64_t mtp_accepted_total;
    uint64_t mtp_prefix_resumes;
    uint64_t mtp_prefix_fallbacks;
    uint64_t max_verify_slots;
    uint64_t max_verify_rows;
    uint64_t ple_prefetched_rows;
    uint64_t ll12_routed_bytes;
} sf_runtime_metrics_t;

#ifdef __cplusplus
static_assert(sizeof(void*) == 8, "sf_abi.h requires 64-bit pointers");
static_assert(offsetof(sf_init_cfg_t, backend_mode) == 68, "sf_init_cfg_t backend offset");
static_assert(sizeof(sf_init_cfg_t) == 72, "sf_init_cfg_t ABI size");
static_assert(sizeof(sf_engine_info_t) == 176, "sf_engine_info_t ABI size");
static_assert(sizeof(sf_req_params_t) == 64, "sf_req_params_t ABI size");
static_assert(sizeof(sf_step_token_t) == 16, "sf_step_token_t ABI size");
static_assert(sizeof(sf_metrics_t) == 128, "sf_metrics_t ABI size");
static_assert(sizeof(sf_runtime_metrics_t) == 160, "sf_runtime_metrics_t ABI size");
#endif

// ----------------------------------------------------------------------------
// Lifecycle & Telemetry
// ----------------------------------------------------------------------------
sf_status_t sf_engine_create(const sf_init_cfg_t* cfg, sf_engine_t** out_engine);
void        sf_engine_destroy(sf_engine_t* engine);
sf_status_t sf_engine_info(const sf_engine_t* engine, sf_engine_info_t* out_info);
sf_status_t sf_engine_metrics(const sf_engine_t* engine, sf_metrics_t* out_metrics);
sf_status_t sf_engine_runtime_metrics(const sf_engine_t* engine, sf_runtime_metrics_t* out_metrics);
sf_status_t sf_engine_reset_cache(sf_engine_t* engine);

// ----------------------------------------------------------------------------
// Tokenization & Exact Qwen4 Chat Formatting (`enable_thinking = false / true`)
// ----------------------------------------------------------------------------
// Encodes raw UTF-8 text into `out_tokens` (returns required count in `*out_len`;
// pass `out_tokens == NULL` or `max_out == 0` to query length).
sf_status_t sf_engine_tokenize(
    const sf_engine_t* engine,
    const char* text,
    size_t text_bytes,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
);

// Encodes one untrusted data segment with control-token matching disabled.
sf_status_t sf_engine_tokenize_ordinary(
    const sf_engine_t* engine,
    const char* text,
    size_t text_bytes,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
);

// Formats OpenAI/Anthropic chat messages using Qwen4's exact chat template:
//   - When `enable_thinking == 0`, prepends `Reasoning effort is set to off.` system turn
//     (or merges with system prompt per official Qwen4 template) and appends
//     `<|im_start|>assistant\n<think></think>` (no trailing newline!).
//   - When `enable_thinking != 0`, appends `<|im_start|>assistant\n<think>\n`.
sf_status_t sf_engine_encode_chat(
    const sf_engine_t* engine,
    const sf_chat_msg_t* messages,
    size_t num_messages,
    int enable_thinking,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
);

// Detokenizes `tokens[0..num_tokens-1]` into UTF-8 bytes (`out_utf8` may be NULL to query `*out_bytes`).
sf_status_t sf_engine_detokenize(
    const sf_engine_t* engine,
    const int32_t* tokens,
    size_t num_tokens,
    char* out_utf8,
    size_t max_bytes,
    size_t* out_bytes
);

// ----------------------------------------------------------------------------
// Asynchronous Continuous-Batch Request Submission & Lockstep Iteration
// ----------------------------------------------------------------------------
sf_status_t sf_engine_submit(
    sf_engine_t* engine,
    const sf_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    uint32_t* out_cached_tokens
);

sf_status_t sf_engine_cancel(sf_engine_t* engine, uint64_t request_id);
sf_status_t sf_engine_abort_all(sf_engine_t* engine);

// Executes one continuous-batch engine step (interleaved prefill chunk or batched
// DFlash2/SAM/Copy draft + single-CommandBuffer 40-layer Metal verify).
// A request-local failure returns SF_OK with an SF_FINISH_FAULT event for
// that request. Keep draining bounded output buffers for the remaining requests.
// Note: One speculative verify step can emit up to `kMaxTreeVerifyRows` (e.g. 8..64)
// tokens for a single request in `out_tokens`!
sf_status_t sf_engine_step(
    sf_engine_t* engine,
    sf_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
);

// ----------------------------------------------------------------------------
// Direct Zero-HTTP Synchronous Streaming / Benchmark Entrypoint
// ----------------------------------------------------------------------------
// Callback returns 0 to continue, non-zero to cancel generation early.
typedef int (*sf_token_stream_cb)(void* user_ctx, const sf_step_token_t* tok);

sf_status_t sf_engine_generate_sync(
    sf_engine_t* engine,
    const sf_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    sf_token_stream_cb on_token,
    void* user_ctx,
    uint32_t* out_cached_tokens,
    uint32_t* out_emitted_tokens
);

#ifdef __cplusplus
}
#endif

#endif // SF_ABI_H
