#pragma once
// ============================================================================
// src/sf_metal_ctx.h — Metal 4.1 Device, ResidencySet, Runtime MSL 4.1
//                      BinaryArchive Compiler, SharedEvent Low-Latency Sync,
//                      and Zero-Allocation State + Scratch Arena Pools
// ============================================================================

#include "sf_abi.h"
#include "sf_config.h"
#include "sf_state.hpp"
#include "sf_common.h"

#ifdef __OBJC__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sf {

#ifdef __OBJC__
using SfMtlBufferRef = __unsafe_unretained id<MTLBuffer>;
#else
using SfMtlBufferRef = void*;
#endif

// Trivial-ABI 256-byte-aligned sub-buffer view (zero ARC retain/release overhead in hot dispatch loop)
struct SfBufferSlice {
    SfMtlBufferRef buffer   = nullptr;
    uint64_t       offset   = 0ULL;
    uint64_t       nbytes   = 0ULL;
    void*          host_ptr = nullptr; // Non-null for MTLResourceStorageModeShared
    uint64_t       gpu_addr = 0ULL;    // buffer.gpuAddress + offset

    template <typename T = void>
    T* as() const noexcept {
        return reinterpret_cast<T*>(host_ptr);
    }

    SfBufferSlice subslice(uint64_t rel_offset, uint64_t len) const noexcept {
        SfBufferSlice s;
        s.buffer   = buffer;
        s.offset   = offset + rel_offset;
        s.nbytes   = len;
        s.host_ptr = host_ptr ? (static_cast<uint8_t*>(host_ptr) + rel_offset) : nullptr;
        s.gpu_addr = gpu_addr ? (gpu_addr + rel_offset) : 0ULL;
        return s;
    }

    bool valid() const noexcept { return buffer != nullptr && nbytes > 0ULL; }
};

struct SfContextConfig {
    uint32_t    max_slots          = 32u;
    uint32_t    max_model_len      = 1048576u;
    uint32_t    kv_pool_tokens     = 1048576u;
    uint32_t    prefill_chunk_size = 4096u;
    uint32_t    max_batch_verify_m = kMaxBatchVerifyRows; // 512
    bool        enable_mtp         = true;
    bool        enable_dflash2     = true;
    std::string kernels_dir;         // Empty = auto-locate `<repo>/kernels` via dladdr
    std::string binary_archive_path; // Empty on a standalone context skips the disk cache.
    uint8_t     backend_mode       = SF_BACKEND_AUTO;
    bool        enable_mpp         = true;
};

// Persistent GPU State Buffers (matches `sf::state::SfGpuStatePoolLayout`)
struct SfGpuStateBuffers {
    sf::state::SfGpuStatePoolLayout layout{};

    // Private high-bandwidth paged QSA KV + 4:1 Indexer pools
    SfBufferSlice qsa_k;            // [total_kv_pages, qsa_layers, 64, 2, 256] BF16
    SfBufferSlice qsa_v;            // [total_kv_pages, qsa_layers, 64, 2, 256] BF16
    SfBufferSlice qsa_idx_raw;      // [total_kv_pages, qsa_layers, 64, 128] BF16
    SfBufferSlice qsa_idx_blk;      // [total_kv_pages, qsa_layers, 16, 128] BF16

    // Shared unified-memory page table & recurrent state pools (zero-blit Radix snapshot/restore!)
    SfBufferSlice page_table;       // [max_slots, max_pages_per_slot] int32_t
    SfBufferSlice gdn_state;        // [max_slots, 30, 32, 128, 128] float (60 MiB/slot)
    SfBufferSlice gdn_conv;         // [max_slots, 30, 3, 8192] BF16
    SfBufferSlice ple_conv;         // [max_slots, 9, 8192] BF16

    // Per-slot DFlash2 sliding-2048 context ring (both h_ctx [2048] and projected KV [5, 2, 128])
    SfBufferSlice dflash_ctx_h;     // [max_slots, 2048, 2048] BF16
    SfBufferSlice dflash_ctx_k;     // [max_slots, 5, 2048, 2, 128] BF16
    SfBufferSlice dflash_ctx_v;     // [max_slots, 5, 2048, 2, 128] BF16
    SfBufferSlice dflash_ctx_len;   // [max_slots] int32_t
};

// Pre-allocated 256-byte-aligned GPU Scratch Arena for 0-malloc Forward, Verify, MTP & DFlash2 Passes
struct SfScratchArena {
    uint32_t max_m        = 0u; // max(prefill_chunk_size, max_batch_verify_m)
    uint32_t max_verify_m = 0u; // max_batch_verify_m (e.g. 512)
    uint64_t total_bytes  = 0ULL;

    // Input token & tree/batch routing metadata
    SfBufferSlice token_ids;           // [max_m] int32_t
    SfBufferSlice mtp_commit_h;        // [kMaxTreeVerifyRows, 8192] staged accepted H for MTP
    SfBufferSlice next_token_ids;      // [max_m] int32_t (for MTP next-token pairing)
    SfBufferSlice row_meta;            // [max_m] SfTokenRowMeta
    SfBufferSlice slot_seq_lens;       // [kMaxSlots] int32_t
    SfBufferSlice commit_rows;         // [kMaxSlots * (kMaxTreeVerifyRows + 4)] int32_t
    SfBufferSlice commit_counts;       // [kMaxSlots] int32_t
    SfBufferSlice commit_slot_ids;     // [kMaxSlots] int32_t

    // Pre-populated Layer-1 PLE int64 hash constants
    SfBufferSlice ple_multipliers;     // [3] int64_t
    SfBufferSlice ple_vocab_sizes;     // [16] int64_t
    SfBufferSlice ple_offsets;         // [16] int64_t

    // 4-Stream Hyper-Connection & Sublayer Activations
    SfBufferSlice H_main;              // [max_m, 8192] BF16 (4-stream residual state)
    SfBufferSlice H_alt;               // [max_m, 8192] BF16 (MTP input / PLE gated [max_m, 8192])
    SfBufferSlice ple_tmp_8192;        // [max_m, 8192] BF16 (PLE keys / norm_conv)
    SfBufferSlice ple_tmp2_8192;       // [max_m, 8192] BF16 (PLE queries / conv_in)
    SfBufferSlice ple_input_bf16;      // Host gather, independent of HC and MTP scratch
    SfBufferSlice x_mixed;             // [max_m, 2048] BF16 (HC mixed output / PLE gather emb)
    SfBufferSlice branch_out;          // [max_m, 2048] BF16 (Attn/MoE sublayer output / PLE val)
    SfBufferSlice hc_inj_w;            // [max_m, 4] float (or BF16, 16 B/row)
    SfBufferSlice hc_lowrank_tmp;      // [max_m, 256] float/BF16 (if unfused HC fallback used)

    // GDN (12352) & QSA (9856) Projections & Attention Intermediates
    SfBufferSlice proj_qkv;            // [max_m, 12352] BF16 ([qkv(8192); z(4096); b(32); a(32)] or QSA [9856])
    SfBufferSlice gdn_conv_out;        // [max_m, 8192] BF16
    SfBufferSlice gdn_q_norm;          // [max_m, 2048] BF16
    SfBufferSlice gdn_k_norm;          // [max_m, 2048] BF16
    SfBufferSlice gdn_v_prep;          // [max_m, 4096] BF16
    SfBufferSlice gdn_g_f32;           // [max_m, 32] float
    SfBufferSlice gdn_beta_f32;        // [max_m, 32] float

    // 30-Layer GDN Speculative Verify Per-Layer State Cache (`mode == 1` -> `sf_gdn_commit`)
    SfBufferSlice gdn_verify_qkv;      // [30, max_verify_m, 12352] BF16
    SfBufferSlice gdn_verify_k;        // [30, max_verify_m, 2048] BF16
    SfBufferSlice gdn_verify_v;        // [30, max_verify_m, 4096] BF16
    SfBufferSlice gdn_verify_g;        // [30, max_verify_m, 32] float
    SfBufferSlice gdn_verify_beta;     // [30, max_verify_m, 32] float

    SfBufferSlice attn_mid;            // [max_m, 8192] BF16 (GDN gated out [4096] or QSA Q[4096]+Gate[4096])
    SfBufferSlice qsa_k_tmp;           // [max_m, 512] BF16
    SfBufferSlice qsa_v_tmp;           // [max_m, 512] BF16
    SfBufferSlice qsa_idx_tmp;         // [max_m, 640] BF16
    SfBufferSlice qsa_q_idx;           // [max_m, 4, 128] BF16
    SfBufferSlice qsa_sel_blocks;      // [max_m, kQsaTopKBlocks] int32_t ([max_m, 512])
    SfBufferSlice qsa_sel_counts;      // [max_m] int32_t
    SfBufferSlice qsa_block_scores;    // [max_verify_m, 4096] float
    SfBufferSlice qsa_split_kv;        // [max_verify_m, 32, 16, 258] float (Split-KV FlashDecoding accumulators)
    SfBufferSlice qsa_split_lse;       // [max_verify_m, 16, 32] float2

    // Commit Routing Metadata (Local vs Global Batch Indices)
    SfBufferSlice commit_base_pos;     // [kMaxSlots] int32_t
    SfBufferSlice commit_local_rows;   // [kMaxSlots * 64] int32_t
    SfBufferSlice commit_global_rows;  // [kMaxSlots * 64] int32_t

    // Zero-Host-Sync Sparse MoE & Shared Expert Scratch
    SfBufferSlice moe_router_logits;   // [max_m, 256] float
    SfBufferSlice moe_topk_ids;        // [max_m, 8] int32_t
    SfBufferSlice moe_topk_weights;    // [max_m, 8] float
    SfBufferSlice moe_csr_num_active;  // [16] uint32_t
    SfBufferSlice moe_csr_active_ids;  // [256] int32_t
    SfBufferSlice moe_csr_offsets;     // [257] int32_t
    SfBufferSlice moe_csr_row_indices; // [max_m * 8] int32_t
    SfBufferSlice moe_csr_row_weights; // [max_m * 8] float
    SfBufferSlice moe_csr_expert_ids;  // [max_m * 8] int32_t
    SfBufferSlice moe_indirect_args;   // [16] SfIndirectGridArgs (256-B aligned slots)
    SfBufferSlice moe_gate_up_mid;     // [max_m * 8, 1024] BF16
    SfBufferSlice moe_swiglu_mid;      // [max_m * 8, 512] BF16
    SfBufferSlice moe_down_tmp;        // [max_m * 8, 2048] BF16 (or [max_m, 2048] FP32 atomic/gather accum)
    SfBufferSlice shared_gate_scalar;  // [max_m, 4] float
    SfBufferSlice shared_gate_up_mid;  // [max_m, 1024] BF16
    SfBufferSlice shared_swiglu_mid;   // [max_m, 512] BF16

    // DFlash2 Feature Capture (`{19, 23, 27, 31, 35}`) & Block-8 Diffusion Drafter Scratch
    SfBufferSlice dflash_taps;         // [max_m, 10240] BF16 (5 taps x 2048)
    SfBufferSlice dflash_taps_compact; // [max_verify_m, 10240] BF16
    SfBufferSlice dflash_fc_out;       // [max_m, 2048] BF16
    SfBufferSlice dflash_h_ctx_new;    // [max_m, 2048] BF16
    SfBufferSlice dflash_ctx_k_tmp;    // [max_m, 256] BF16
    SfBufferSlice dflash_ctx_v_tmp;    // [max_m, 256] BF16
    SfBufferSlice dflash_ctx_slots;    // [max_m] int32_t
    SfBufferSlice dflash_ctx_pos;      // [max_m] int32_t
    SfBufferSlice dflash_act_slots;    // [kMaxSlots] int32_t
    SfBufferSlice dflash_act_lens;     // [kMaxSlots] int32_t
    SfBufferSlice dflash_anchors;      // [kMaxSlots] int32_t
    SfBufferSlice dflash_blk_ids;      // [kMaxSlots * 8] int32_t
    SfBufferSlice dflash_blk_h;        // [kMaxSlots * 8, 2048] BF16
    SfBufferSlice dflash_blk_norm;     // [kMaxSlots * 8, 2048] BF16
    SfBufferSlice dflash_blk_prep;     // [kMaxSlots * 8, 2048] BF16
    SfBufferSlice dflash_blk_qkv;      // [kMaxSlots * 8, 2560] BF16
    SfBufferSlice dflash_blk_sub;      // [kMaxSlots * 8, 2048] BF16
    SfBufferSlice dflash_blk_mlp_gu;   // [kMaxSlots * 8, 12288] BF16
    SfBufferSlice dflash_blk_mlp_mid;  // [kMaxSlots * 8, 6144] BF16
    SfBufferSlice dflash_conv_dyn;     // [kMaxSlots * 8, 512] BF16
    SfBufferSlice dflash_cand_hproj;   // [kMaxSlots * 7, 256] BF16
    SfBufferSlice dflash_top16_ids;    // [kMaxSlots * 7, 16] int32_t
    SfBufferSlice dflash_top16_logits; // [kMaxSlots * 7, 16] float
    SfBufferSlice dflash_sel_scores;   // [kMaxSlots * 7, 16, 16] float
    SfBufferSlice dflash_draft_out;    // [kMaxSlots * 64] int32_t
    SfBufferSlice dflash_alt_parents;  // [kMaxSlots * 8] int32_t
    SfBufferSlice dflash_alt_tokens;   // [kMaxSlots * 8] int32_t
    SfBufferSlice dflash_alt_probs;    // [kMaxSlots * 8] float

    // Output Logits & Fast Two-Stage Greedy/Top-K Argmax
    SfBufferSlice logits_f32;          // [max_verify_m, kVocabSize] float (508.56 MiB @ 512 rows)
    SfBufferSlice greedy_Stage1_ids;   // [max_verify_m, 1024] int32_t
    SfBufferSlice greedy_stage1_vals;  // [max_verify_m, 1024] float
    SfBufferSlice greedy_out_ids;      // [max_verify_m] int32_t
    SfBufferSlice greedy_out_vals;     // [max_verify_m] float
    SfBufferSlice top16_out_ids;       // [max_verify_m, 16] int32_t
    SfBufferSlice top16_out_vals;      // [max_verify_m, 16] float
    SfBufferSlice lm_gumbel_rows;      // [max_m] SfLmGumbelRow (32 B/row)
};

class SfMetalContext {
public:
    SfMetalContext();
    ~SfMetalContext();

    SfMetalContext(const SfMetalContext&) = delete;
    SfMetalContext& operator=(const SfMetalContext&) = delete;

    // Resolve against the device used for compilation, before selecting a cache path.
    sf_status_t select_backend(SfContextConfig& cfg, std::string* out_err = nullptr);

    // Initializes MTLDevice, MTLCommandQueue, MTLSharedEvent, MTLResidencySet,
    // compiles/loads MSL 4.1 kernels (with SHA-256 validated MTLBinaryArchive),
    // and allocates state + scratch pools.
    bool init(const SfContextConfig& cfg, std::string* out_err = nullptr);

    // Compiles any newly added `.metal` files in `kernels_dir` (idempotent / hot-reloadable)
    bool compile_kernels_dir(
        const std::string& kernels_dir,
        const std::string& archive_path,
        std::string* out_err = nullptr
    );

    // Compiles an inline MSL 4.1 source string (automatically prepending `sf_common.h` if requested)
    bool compile_inline_msl(
        const std::string& module_label,
        const std::string& msl_source,
        bool prepend_sf_common = true,
        std::string* out_err = nullptr
    );

    // Allocates an aligned MTLBuffer, retains ownership in SfMetalContext, and adds to MTLResidencySet
    SfBufferSlice alloc_buffer(uint64_t nbytes, bool shared_cpu_visible = true, const char* label = nullptr);

    // Commits any pending allocations to MTLResidencySet so command buffers skip residency tracking
    bool commit_residency(std::string* out_err = nullptr);

    const SfContextConfig&   config() const noexcept { return cfg_; }
    const SfGpuStateBuffers& state_buffers() const noexcept { return state_bufs_; }
    SfGpuStateBuffers&       state_buffers() noexcept { return state_bufs_; }
    const SfScratchArena&    scratch() const noexcept { return scratch_; }
    SfScratchArena&          scratch() noexcept { return scratch_; }

    std::string device_name() const;
    bool        binary_archive_hit() const noexcept { return archive_hit_; }
    size_t      compiled_kernel_count() const noexcept { return psos_.size(); }
    const std::string& shader_sha256() const noexcept { return shader_sha256_; }
    uint64_t    total_allocated_bytes() const noexcept { return total_allocated_bytes_; }

    bool has_pso(std::string_view kernel_name) const noexcept;

    // Resets a slot's recurrent GDN state, GDN conv state, PLE conv state, and DFlash2 context len to 0
    void zero_slot_recurrent_state(int32_t slot_id);
    void mark_slot_needs_zero(int32_t slot_id) noexcept;
    void clear_slot_zero_pending(int32_t slot_id) noexcept;
    size_t pop_pending_slot_zeros(const int32_t* slot_ids, size_t count, int32_t* out_slot_ids) noexcept;

    // Syncs `slot.page_table` (CPU vector) into `state_bufs_.page_table` row `slot_id`
    void sync_slot_page_table(int32_t slot_id, const int32_t* page_ids, size_t num_pages);

    // Locates `<repo>/kernels` directory reliably regardless of process CWD
    static std::string resolve_default_kernels_dir();

#ifdef __OBJC__
    id<MTLDevice>       device() const noexcept { return device_; }
    id<MTLCommandQueue> queue() const noexcept { return queue_; }
    id<MTLSharedEvent>  shared_event() const noexcept { return shared_event_; }
    id<MTLResidencySet> residency_set() const noexcept { return residency_set_; }

    // Pins an external zero-copy weight MTLBuffer (e.g. from `sf_mmap_loader`) in MTLResidencySet
    bool register_external_buffer(id<MTLBuffer> buf, std::string* out_err = nullptr);

    // O(1) lookup of compiled `MTLComputePipelineState` by `[[kernel]]` function name
    id<MTLComputePipelineState> get_pso(std::string_view kernel_name) const noexcept;

    // Creates a fast unretained-references command buffer (all buffers pinned in MTLResidencySet)
    id<MTLCommandBuffer> new_command_buffer() const;

    // Encodes `[cb encodeSignalEvent:shared_event_ value:next_ticket]` and commits `cb`
    uint64_t commit_and_signal(id<MTLCommandBuffer> cb);

    // Low-latency arm64 `yield` spin-wait on `MTLSharedEvent` (~83 us vs 191 us waitUntilCompleted),
    // with automatic low-CPU backoff for long prefill dispatches (>20 ms) and fail-closed GPU error check.
    bool wait_ticket(
        uint64_t ticket,
        id<MTLCommandBuffer> cb = nil,
        double* out_gpu_ms = nullptr,
        std::string* out_err = nullptr
    );

    // Convenience: commit + SharedEvent wait in one call
    bool submit_and_wait(
        id<MTLCommandBuffer> cb,
        double* out_gpu_ms = nullptr,
        std::string* out_err = nullptr
    );

    // Copies 64-token QSA KV + Indexer pages on GPU (used for partial-tail-page Copy-on-Write)
    bool encode_cow_kv_page_copies(
        id<MTLCommandBuffer> cb,
        const std::vector<std::pair<int32_t, int32_t>>& src_dst_pages
    );

    // Zeroes recurrent GDN/PLE buffers via 700+ GB/s GPU blit `fillBuffer` for any newly admitted slots
    bool encode_pending_slot_zeros(
        id<MTLCommandBuffer> cb,
        const int32_t* slot_ids,
        size_t count
    );
#endif

private:
    // The runtime opens the pack between device creation and pool allocation
    // so both direct and auto-packed models use the actual optional heads.
    friend class SfRuntime;
    bool init_device(const SfContextConfig& cfg, std::string* out_err, const char* helpers = nullptr,
                     const std::string& model_path = {});
    bool compile_sources(const std::string& dir, const std::string& archive,
                         std::string* out_err, const char* helpers);
    bool init_pools(bool enable_mtp, bool enable_dflash2, std::string* out_err);
    bool allocate_state_and_scratch_pools(std::string* out_err);

    SfContextConfig   cfg_{};
    SfGpuStateBuffers state_bufs_{};
    SfScratchArena    scratch_{};
    bool              slot_needs_gpu_zero_[kMaxSlots]{};
    bool              archive_hit_           = false;
    bool              residency_dirty_       = false;
    bool              residency_active_      = false;
    uint64_t          total_allocated_bytes_ = 0ULL;
    std::string       shader_sha256_;
    std::string       sf_common_source_;
    std::atomic<uint64_t> event_counter_{0ULL};

#ifdef __OBJC__
    id<MTLDevice>       device_        = nil;
    id<MTLCommandQueue> queue_         = nil;
    id<MTLSharedEvent>  shared_event_  = nil;
    id<MTLResidencySet> residency_set_ = nil;
    std::vector<id<MTLBuffer>> owned_buffers_;
    std::unordered_map<std::string, id<MTLComputePipelineState>> psos_;
#else
    void* device_        = nullptr;
    void* queue_         = nullptr;
    void* shared_event_  = nullptr;
    void* residency_set_ = nullptr;
    std::vector<void*> owned_buffers_;
    std::unordered_map<std::string, void*> psos_;
#endif
};

} // namespace sf
