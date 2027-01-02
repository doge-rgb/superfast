#pragma once
// ============================================================================
// src/sf_runtime.h — Single-CommandBuffer 40-Layer Qwen4-35B-A3B + Layer-1 PLE
//                    + Zero-Sync MoE + Paged QSA + GatedDeltaNet + MTP +
//                    5-Layer DFlash2 Block-8 Runtime Orchestrator
// ============================================================================

#include "sf_abi.h"
#include "sf_config.h"
#include "sf_pack.h"
#include "sf_spec.hpp"
#include "sf_draft_vocab.hpp"
#include "sf_state.hpp"
#include "sf_metal_ctx.h"
#include "sf_ple_host.h"
#include "pack/sf_mmap_loader.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace sf {

// Lightweight resolved GPU + host view for a single model tensor
struct SfWeightTensor {
    SfBufferSlice     data;
    SfBufferSlice     sb;
    SfBufferSlice     bias;
    SfBufferSlice     swizzled;
    SfBufferSlice     packed_bf16;
    SfBufferSlice     ll12, ll12_packed;
    SfBufferSlice     ll12_moe, ll12_moe_side;
    SfBufferSlice     ll12_moe_wide, ll12_moe_wide_side;
    sf::pack::SfDType dtype      = sf::pack::SF_DTYPE_BF16;
    uint32_t          flags      = 0u;
    uint32_t          group_size = 0u;
    uint32_t          quant_bits = 16u;
    uint32_t          ndim       = 0u;
    uint64_t          shape[4]   = {0ULL, 0ULL, 0ULL, 0ULL};

    bool valid() const noexcept {
        return (flags & pack::SF_TENSOR_FLAG_LL12_ROW)
            ? ll12_moe.valid() && ll12_moe_side.valid() : data.valid();
    }
    bool has_swizzle() const noexcept { return swizzled.valid(); }
    bool is_quantized() const noexcept {
        return dtype == sf::pack::SF_DTYPE_Q4_AFFINE || dtype == sf::pack::SF_DTYPE_Q8_AFFINE;
    }
};

struct SfHcWeights {
    SfWeightTensor norm; // [8192] BF16 (0-centered, group=2048)
    SfWeightTensor down; // [256, 8192]
    SfWeightTensor up;   // [8192, 256]
    SfWeightTensor inj;  // [4, 8192] (absent on final readout mixer)
};

struct SfPleWeights {
    SfWeightTensor shard;      // Consolidated [160003584, 128]
    SfWeightTensor key_proj;   // [8192, 2048]
    SfWeightTensor val_proj;   // [2048, 2048]
    SfWeightTensor norm_key;   // [8192] (0-centered, group=2048)
    SfWeightTensor norm_query; // [8192] (0-centered, group=2048)
    SfWeightTensor norm_conv;  // [8192] (0-centered, group=2048)
    SfWeightTensor conv1d;     // [8192, 4] BF16
};

struct SfGdnWeights {
    SfWeightTensor fused_in_proj; // Optional [12352, 2048] ([qkv(8192); z(4096); b(32); a(32)])
    SfWeightTensor in_proj_qkv;   // [8192, 2048]
    SfWeightTensor in_proj_z;     // [4096, 2048]
    SfWeightTensor in_proj_b;     // [32, 2048]
    SfWeightTensor in_proj_a;     // [32, 2048]
    SfWeightTensor conv1d;        // [8192, 4] BF16
    SfWeightTensor a_log;         // [32] BF16/F32
    SfWeightTensor dt_bias;       // [32] BF16/F32
    SfWeightTensor norm;          // [128] BF16 (1-centered!)
    SfWeightTensor out_proj;      // [2048, 4096]
};

struct SfQsaWeights {
    SfWeightTensor fused_qkv_idx; // Optional [9856, 2048] ([q_gate(8192); k(512); v(512); idx_qk(640)])
    SfWeightTensor q_proj;        // [8192, 2048]
    SfWeightTensor k_proj;        // [512, 2048]
    SfWeightTensor v_proj;        // [512, 2048]
    SfWeightTensor o_proj;        // [2048, 4096]
    SfWeightTensor q_norm;        // [256] (0-centered)
    SfWeightTensor k_norm;        // [256] (0-centered)
    SfWeightTensor idx_qk_proj;   // [640, 2048]
    SfWeightTensor idx_q_norm;    // [128] (0-centered)
    SfWeightTensor idx_k_norm;    // [128] (0-centered)
};

struct SfMoeWeights {
    SfWeightTensor router_gate;        // [256, 2048]
    SfWeightTensor experts_gate_up;    // Fused [256, 1024, 2048]
    SfWeightTensor experts_gate;       // Unfused fallback [256, 512, 2048]
    SfWeightTensor experts_up;         // Unfused fallback [256, 512, 2048]
    SfWeightTensor experts_down;       // [256, 2048, 512]
    SfWeightTensor shared_gate_scalar; // [1, 2048]
    SfWeightTensor shared_gate_up;     // Fused [1024, 2048]
    SfWeightTensor shared_gate;        // Unfused fallback [512, 2048]
    SfWeightTensor shared_up;          // Unfused fallback [512, 2048]
    SfWeightTensor shared_down;        // [2048, 512]
};

struct SfLayerWeights {
    int32_t      layer_idx      = 0;
    bool         is_full_attn   = false;
    int32_t      qsa_ord        = -1; // 0..9 (10 for MTP)
    int32_t      gdn_ord        = -1; // 0..29
    int32_t      dflash_tap_ord = -1; // 0..4 for L in {19, 23, 27, 31, 35}, else -1
    SfHcWeights  attn_hc;
    SfHcWeights  mlp_hc;
    SfGdnWeights gdn;
    SfQsaWeights qsa;
    SfMoeWeights moe;
};

struct SfMtpWeights {
    bool           loaded = false;
    SfWeightTensor pre_norm_emb; // [2048] (0-centered)
    SfWeightTensor pre_norm_hid; // [8192] (0-centered, full 8192 group!)
    SfWeightTensor fc_emb;       // [2048, 2048]
    SfWeightTensor fc_hid;       // [2048, 2048]
    SfLayerWeights layer;        // layer_idx = 40, qsa_ord = 10
    SfHcWeights    final_hc;
};

struct SfDFlashLayerWeights {
    SfWeightTensor in_norm;        // [2048] (1-centered)
    SfWeightTensor attn_conv_base; // [2, 2, 2048] BF16
    SfWeightTensor attn_conv_proj; // [512, 2048]
    SfWeightTensor qkv_fused;      // Optional [2560, 2048]
    SfWeightTensor q_proj;         // [2048, 2048]
    SfWeightTensor k_proj;         // [256, 2048]
    SfWeightTensor v_proj;         // [256, 2048]
    SfWeightTensor o_proj;         // [2048, 2048]
    SfWeightTensor q_norm;         // [128] (1-centered)
    SfWeightTensor k_norm;         // [128] (1-centered)
    SfWeightTensor post_norm;      // [2048] (1-centered)
    SfWeightTensor mlp_conv_base;  // [2, 2, 2048] BF16
    SfWeightTensor mlp_conv_proj;  // [512, 2048]
    SfWeightTensor mlp_gate_up;    // Optional [12288, 2048]
    SfWeightTensor mlp_gate;       // [6144, 2048]
    SfWeightTensor mlp_up;         // [6144, 2048]
    SfWeightTensor mlp_down;       // [2048, 6144]
};

struct SfDFlashWeights {
    bool                 loaded = false;
    SfWeightTensor       fc;           // [2048, 10240]
    SfWeightTensor       hidden_norm;  // [2048] (1-centered)
    std::array<SfDFlashLayerWeights, kDFlashNumLayers> layers{};
    SfWeightTensor       final_norm;   // [2048] (1-centered)
    SfWeightTensor       cand_hproj;   // [256, 2048]
    SfWeightTensor       cand_pred_cb; // [248320, 256]
    SfWeightTensor       cand_succ_cb; // [248320, 256]
};

struct SfModelWeights {
    SfWeightTensor                           embed_tokens; // [248320, 2048]
    SfHcWeights                              final_hc;
    SfWeightTensor                           lm_head;      // [248320, 2048]
    SfPleWeights                             ple;          // Layer 1 PLE
    std::array<SfLayerWeights, kNumLayers>   layers{};
    SfMtpWeights                             mtp{};
    SfDFlashWeights                          dflash{};
};

struct SfPrefillResult {
    int32_t      greedy_token     = -1;
    int32_t      runner_up_token  = -1;
    std::array<uint16_t, kHiddenSize> last_x_mixed_2048;
    double       gpu_ms           = 0.0;
};

struct SfSlotVerifyTask {
    sf::state::SfSlotState* slot             = nullptr;
    sf::spec::SpecTreePlan  plan;
    bool                    need_full_logits = false; // true when temperature > 0
    bool                    in_place_single  = false; // true for all tasks iff every slot verifies only its root
    std::vector<std::pair<int32_t, int32_t>> cow_copies;
};

struct SfBatchVerifyOutput {
    std::vector<std::vector<int32_t>> target_winners;
    std::vector<std::vector<int32_t>> target_alt_winners;
    double                            verify_gpu_ms = 0.0;
};

struct SfSlotDraftProposal {
    // Parent 0 is the anchor. Ranked node i has index i + 1.
    struct RankedNode {
        int32_t parent, token;
        float mass;
        spec::DraftSource source = spec::kDraftDFlash2;
    };
    bool valid = false;
    sf::spec::DraftSource source = sf::spec::kDraftDFlash2;
    std::vector<int32_t> primary_chain;
    std::vector<RankedNode> ranked;
    std::array<float, 15> survival_probs{};
    void clear() {
        valid = false;
        primary_chain.clear();
        ranked.clear();
        survival_probs.fill(0);
    }
};

struct SfSlotCommitTask {
    sf::state::SfSlotState*       slot          = nullptr;
    const sf::spec::SpecTreePlan* plan          = nullptr;
    uint32_t                      batch_row_off = 0u;
    std::vector<int32_t>          accepted_rows; // local node indices [0, r_1, ..., r_k]
    int32_t                       next_anchor   = -1; // newly sampled token at r_k
    bool                          already_committed_in_verify = false;
    bool                          run_drafter   = false;
    uint32_t                      draft_mode    = SF_SPEC_NONE;
    bool                          long_draft    = false;
    bool                          multi_stream  = false; // one draft may remain in a wider batch
    // A fresh anchor can follow a shared prompt page before the first verify.
    std::vector<std::pair<int32_t, int32_t>> anchor_cow;
};

struct SfRuntimeStats {
    uint64_t ll12_direct_dispatches = 0, ll12_group_dispatches = 0, ll12_tiled_dispatches = 0;
    uint64_t bf16_fallback_dispatches = 0;
    uint64_t ple_host_gather_us = 0, ple_wait_before_commit_us = 0, ple_rows = 0;
    uint64_t ll12_resident_bytes = 0, metal_allocated_bytes = 0;
    uint64_t metal_current_allocated_bytes = 0, kv_pool_bytes = 0, scratch_bytes = 0;
    uint64_t max_verify_slots = 0, max_verify_rows = 0, ple_prefetched_rows = 0, ll12_routed_bytes = 0;
};

class SfRuntime {
    friend struct SfMoETestAccess;
    SfRuntimeStats stats_{};
public:
    SfRuntime();
    ~SfRuntime();

    SfRuntime(const SfRuntime&) = delete;
    SfRuntime& operator=(const SfRuntime&) = delete;

    // Opens `.sfpack` (and optional separate DFlash2 `.sfpack`/dir), initializes
    // `SfMetalContext`, compiles all `.metal` + internal helper shaders, pins
    // zero-copy weight buffers in `MTLResidencySet`, and binds all 40L + PLE + MTP + DFlash2 weights.
    bool init(
        const SfContextConfig& ctx_cfg,
        const std::string& model_path,
        const std::string& draft_model_path,
        bool quantize_drafter_q4,
        std::string* out_err = nullptr
    );

    SfMetalContext&             ctx() noexcept { return ctx_; }
    const SfMetalContext&       ctx() const noexcept { return ctx_; }
    const sf::pack::SfMmapLoader& loader() const noexcept { return loader_; }
    const SfModelWeights&       weights() const noexcept { return weights_; }

    bool m5_enabled() const noexcept;
    bool supports_packed_prefill() const noexcept;
    // The engine may publish copied IDs while the single-stream tail is in
    // flight. Before touching any shared scratch or page, retire this ticket.
    bool has_tail() const noexcept;
    bool finish_tail(SfSlotDraftProposal* draft, double* ms, std::string* error);
    template<class Tokenizer>
    void init_draft_vocab(const Tokenizer& tok) {
        if (draft_ids_.valid())
            draft_vocab_.init(tok, draft_static_rows_, draft_ids_.as<int32_t>());
    }
    bool has_companion() const noexcept { return companion_ != nullptr; }
    void prefetch_prompt(const state::SfSlotState& slot);
    bool has_mtp() const noexcept { return weights_.mtp.loaded; }
    bool has_dflash2() const noexcept { return weights_.dflash.loaded; }
    bool has_g15d_swizzle() const noexcept { return loader_.has_g15d_swizzle(); }
    bool is_quant_affine() const noexcept { return loader_.is_quant_affine(); }
    const SfRuntimeStats& stats() const noexcept { return stats_; }
    bool has_ll12_verify() const noexcept { return ll12_verify_; }
    bool is_full_bf16() const noexcept { return loader_.is_full_bf16(); }
    uint64_t target_bytes_mapped() const noexcept { return loader_.target_mapped_bytes(); }
    uint64_t draft_bytes_mapped() const noexcept { return loader_.draft_mapped_bytes(); }

    // ------------------------------------------------------------------------
    // 1. Chunked Target Prefill Pass (`chunk_len = 1 .. prefill_chunk_size`)
    //    Updates QSA paged KV + Indexer, GDN S_committed + conv, Layer-1 PLE conv
    //    + slot.ple_hist, DFlash2 sliding-2048 context ring, and MTP KV cache.
    //    When `compute_last_logits == true`, runs `final_hc_mixer` + `lm_head` on
    //    the final token of the chunk and saves `slot.last_h8192`.
    // ------------------------------------------------------------------------
    // SRPF-ordered final chunks, with no standalone MTP or sparse rows.
    bool run_prefill_batch(
        const std::vector<state::SfSlotState*>& slots,
        const std::vector<std::pair<int32_t, int32_t>>& cow_copies,
        std::vector<SfPrefillResult>* results, std::string* out_err
    );

    bool run_prefill_chunk(
        sf::state::SfSlotState& slot,
        const int32_t* chunk_tokens,
        int32_t chunk_len,
        const std::vector<std::pair<int32_t, int32_t>>& cow_copies,
        bool compute_last_logits,
        bool need_full_logits,
        SfPrefillResult* out_res,
        std::string* out_err = nullptr,
        bool queue_tail = false,
        bool initial_draft = false
    );

    // ------------------------------------------------------------------------
    // 2. Single-CommandBuffer Batched Decode / Speculative Tree-Verify Pass
    // ------------------------------------------------------------------------
    bool run_verify_forward(
        const std::vector<SfSlotVerifyTask>& tasks,
        SfBatchVerifyOutput* out_batch,
        std::string* out_err = nullptr
    );

    // ------------------------------------------------------------------------
    // 3. Fast Post-Verify Accepted-Path State Commit + Batched DFlash2/MTP Draft
    // ------------------------------------------------------------------------
    bool commit_and_draft_batch(
        const std::vector<SfSlotCommitTask>& commits,
        std::vector<SfSlotDraftProposal>* out_drafts,
        double* out_gpu_ms = nullptr,
        std::string* out_err = nullptr,
        bool queue_tail = false
    );

    // Standalone DFlash2 / MTP draft pass right after prefill completion for a slot
    bool draft_for_slot(
        sf::state::SfSlotState& slot,
        int32_t anchor_token,
        uint32_t draft_mode,
        SfSlotDraftProposal* out_draft,
        double* out_gpu_ms = nullptr,
        std::string* out_err = nullptr
    );

    // ------------------------------------------------------------------------
    // 4. Radix Prefix Cache Snapshot & Restore (GDN + PLE + DFlash2 Sidecar!)
    // ------------------------------------------------------------------------
    std::shared_ptr<sf::state::SfRecurrentSnapshot> capture_recurrent_snapshot(
        const sf::state::SfSlotState& slot,
        bool compress_gdn_bf16,
        const uint16_t* last_x_mixed = nullptr
    );

    bool valid_recurrent_snapshot(const state::SfRecurrentSnapshot& snap) const;
    bool restore_recurrent_snapshot(
        sf::state::SfSlotState& slot,
        const std::shared_ptr<const sf::state::SfRecurrentSnapshot>& snap
    );

    bool sample_cached_prompt(
        const sf::state::SfRecurrentSnapshot& snap,
        const sf::spec::SampleParams& params,
        SfPrefillResult& result,
        std::string* out_err
    );

private:
    bool init_impl(const SfContextConfig& cfg, const std::string& model_path,
                   const std::string& draft_model_path, bool quantize_drafter_q4, std::string* out_err);
    struct DraftPrefix;
    bool commit_and_draft_impl(const std::vector<SfSlotCommitTask>& commits,
                               std::vector<SfSlotDraftProposal>* out_drafts, double* out_gpu_ms,
                               std::string* out_err, bool queue_tail, const DraftPrefix* prefix);
    bool prepare_bf16_lossless(std::string* out_err);
    bool prepare_bf16_projections(std::string* out_err);
    bool bind_all_weights(std::string* out_err);
    bool compile_runtime_helper_kernels(std::string* out_err);

    SfMetalContext           ctx_;
    sf::pack::SfMmapLoader   loader_;
    SfPleHost                ple_host_;
    SfModelWeights           weights_{};
    SfWeightTensor           draft_head_{};
    spec::DraftVocabulary    draft_vocab_;
    SfBufferSlice            draft_ids_;
    uint32_t                 draft_static_rows_ = 0;
    bool                     ll12_verify_ = false;

    struct Pending;
    std::unique_ptr<Pending> pending_;
    std::unique_ptr<struct SfMtpCompanion> companion_;
    struct PipelineCache;
    std::unique_ptr<PipelineCache> pso_cache_;
};

} // namespace sf
