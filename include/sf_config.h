#pragma once
// ============================================================================
// include/sf_config.h — Exact Qwen4-35B-A3B + MTP + DFlash2 + M3 Ultra Constants
//
// Cross-checked against docs/qwen4_spec.md and oMLX 0.8.9 (mlx_vlm.models.qwen4_exp).
// ============================================================================

#include <cstddef>
#include <cstdint>

namespace sf {

// ----------------------------------------------------------------------------
// Apple M3 Ultra (applegpu_g15d, 80 GPU cores, 512 GiB Unified Memory)
// ----------------------------------------------------------------------------
inline constexpr uint32_t kApplePageSize            = 16384u;          // 16 KiB VM page & mmap alignment
inline constexpr uint32_t kTensorAlignBytes         = 256u;            // 256 B GPU cache-line/vector alignment
inline constexpr uint32_t kMetalSimdWidth           = 32u;             // applegpu_g15d threadExecutionWidth
inline constexpr uint32_t kMaxThreadgroupMemBytes   = 32768u;          // 32.00 KiB threadgroup SRAM
inline constexpr uint32_t kM3UltraGpuCores          = 80u;
inline constexpr uint64_t kM3UltraMaxBufferBytes    = 373662154752ULL; // 348.00 GiB single MTLBuffer limit
inline constexpr uint64_t kM3UltraMaxWorkingSet     = 472446402560ULL; // 440.00 GiB recommendedMaxWorkingSetSize

// Optimal GEMV / GEMM dispatch crossover measured on M3 Ultra silicon (a Metal microbenchmark):
//   M <= 8:        Row-Major [N, K/pack] Multi-Row SIMD Dot (566.5 GB/s @ M=1, 5.27 us/row @ M=8)
//   9 <= M <= 256: applegpu_g15d Register-Direct [N/8, K/32, 32] simdgroup_matrix (2.7x-3.2x faster, 0-barrier!)
//   M > 256:       Row-Major [N, K/pack] BM=64, BN=64 Tiled simdgroup_matrix (22.55 TFLOPS Q4 / 24.19 TFLOPS BF16!)
inline constexpr uint32_t kQmmRowMajorMaxDecodeM    = 8u;
inline constexpr uint32_t kQmmRegDirectMaxM         = 256u;

// ----------------------------------------------------------------------------
// Vocabulary & Special Token IDs (tiktoken 248,044 BPE + 276 specials)
// ----------------------------------------------------------------------------
inline constexpr int32_t kVocabSize                 = 248320;
inline constexpr int32_t kBaseBpeVocabSize          = 248044;

inline constexpr int32_t kTokEndOfText              = 248044; // <|endoftext|> (BOS / PAD / secondary EOS / PLE reset)
inline constexpr int32_t kTokImStart                = 248045; // <|im_start|>
inline constexpr int32_t kTokImEnd                  = 248046; // <|im_end|> (primary chat EOS)
inline constexpr int32_t kTokToolCallStart          = 248058; // <tool_call>
inline constexpr int32_t kTokToolCallEnd            = 248059; // </tool_call>
inline constexpr int32_t kTokThinkStart             = 248068; // <think>
inline constexpr int32_t kTokThinkEnd               = 248069; // </think>
inline constexpr int32_t kTokDFlashMask             = 248077; // <|MASK|> (DFlash2 block-diffusion mask token)

inline constexpr bool is_eos_token(int32_t tok) noexcept {
    return tok == kTokImEnd || tok == kTokEndOfText;
}

// ----------------------------------------------------------------------------
// Qwen4-35B-A3B Backbone Dimensions
// ----------------------------------------------------------------------------
inline constexpr int kNumLayers                     = 40;
inline constexpr int kNumLinearAttnLayers           = 30;
inline constexpr int kNumFullAttnLayers             = 10;
inline constexpr int kFullAttnInterval              = 4; // L in {3,7,11,15,19,23,27,31,35,39}

inline constexpr int kHiddenSize                    = 2048;
inline constexpr int kHcCount                       = 4;
inline constexpr int kHcHiddenSize                  = kHcCount * kHiddenSize; // 8192
inline constexpr int kHcLowRank                     = 256;
inline constexpr float kRmsNormEps                  = 1e-6f;

// Layer classification helpers
inline constexpr bool is_full_attn_layer(int layer) noexcept {
    return layer >= 0 && layer < kNumLayers && ((layer + 1) % kFullAttnInterval == 0);
}
inline constexpr bool is_linear_attn_layer(int layer) noexcept {
    return layer >= 0 && layer < kNumLayers && !is_full_attn_layer(layer);
}
inline constexpr bool is_ple_layer(int layer) noexcept {
    return layer == 1; // ple_layer_ids=[2] (1-indexed) -> 0-indexed layer 1
}

// Maps 0-indexed layer L in [0..39] to compact [0..9] QSA index (or -1) and [0..29] GDN index (or -1)
inline constexpr int full_attn_ordinal(int layer) noexcept {
    return is_full_attn_layer(layer) ? (layer / kFullAttnInterval) : -1;
}
inline constexpr int linear_attn_ordinal(int layer) noexcept {
    return is_linear_attn_layer(layer) ? (layer - (layer / kFullAttnInterval)) : -1;
}

inline constexpr int kFullAttnLayerIds[kNumFullAttnLayers] = {
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39
};

// ----------------------------------------------------------------------------
// 30x Linear Attention (GatedDeltaNet) Constants
// ----------------------------------------------------------------------------
inline constexpr int kGdnKeyHeads                   = 16;
inline constexpr int kGdnValHeads                   = 32; // kv repeat = 2x per key head
inline constexpr int kGdnHeadDim                    = 128;
inline constexpr int kGdnKeyDim                     = kGdnKeyHeads * kGdnHeadDim; // 2048
inline constexpr int kGdnValDim                     = kGdnValHeads * kGdnHeadDim; // 4096
inline constexpr int kGdnQkvDim                     = 2 * kGdnKeyDim + kGdnValDim; // 8192
inline constexpr int kGdnFusedInDim                 = kGdnQkvDim + kGdnValDim + 2 * kGdnValHeads; // 12352 ([qkv; z; b; a])
inline constexpr int kGdnConvKernel                 = 4;
inline constexpr int kGdnConvStateLen               = kGdnConvKernel - 1; // 3 tokens
inline constexpr int kGdnPrefillChunk               = 64; // WY chunk-parallel prefill block size

// ----------------------------------------------------------------------------
// 10x Full Attention (QSA / GQA 16:2 + 4:1 Block Indexer) Constants
// ----------------------------------------------------------------------------
inline constexpr int kQsaNumQHeads                  = 16;
inline constexpr int kQsaNumKvHeads                 = 2;  // GQA 8:1
inline constexpr int kQsaGqaGroup                   = kQsaNumQHeads / kQsaNumKvHeads; // 8
inline constexpr int kQsaHeadDim                    = 256;
inline constexpr int kQsaQGateProjDim               = kQsaNumQHeads * (2 * kQsaHeadDim); // 8192 (interleaved [16, 512] -> Q[256] + Gate[256])
inline constexpr int kQsaKvProjDim                  = kQsaNumKvHeads * kQsaHeadDim;      // 512
inline constexpr int kQsaOutDim                     = kQsaNumQHeads * kQsaHeadDim;       // 4096
inline constexpr int kQsaRotaryDim                  = 64; // partial_rotary_factor = 0.25 (NeoX half-split on 0..63)
inline constexpr float kQsaAttnScale                = 0.0625f; // 1 / sqrt(256) = 1/16
inline constexpr float kRopeTheta                   = 10000000.0f;
inline constexpr int kMropeSection[3]               = {11, 11, 10}; // 32 pairs = 64 dims

// QSA Sparse Block Indexer
inline constexpr int kQsaIdxQHeads                  = 4;
inline constexpr int kQsaIdxKvHeads                 = 1;
inline constexpr int kQsaIdxHeadDim                 = 128;
inline constexpr int kQsaIdxProjDim                 = (kQsaIdxQHeads + kQsaIdxKvHeads) * kQsaIdxHeadDim; // 640
inline constexpr int kQsaFusedInDim                 = kQsaQGateProjDim + 2 * kQsaKvProjDim + kQsaIdxProjDim; // 9856 ([q_gate; k; v; idx_qk])
inline constexpr int kQsaCompressRatio              = 4;    // 4 tokens per compressed indexer block
inline constexpr int kQsaTokenBudget                = 2048; // indexer_budget
inline constexpr int kQsaTopKBlocks                 = kQsaTokenBudget / kQsaCompressRatio; // 512 blocks
inline constexpr int kQsaDenseBypassMaxTokens       = kQsaTopKBlocks * kQsaCompressRatio + (kQsaCompressRatio - 1); // <= 2051 tokens -> 100% dense GQA!
inline constexpr float kQsaIdxScale                 = 0.08838834764831845f; // 1 / sqrt(128)

// ----------------------------------------------------------------------------
// 40x (+1 MTP) Sparse MoE + Gated Shared Expert Constants
// ----------------------------------------------------------------------------
inline constexpr int kMoeNumExperts                 = 256;
inline constexpr int kMoeTopK                       = 8;
inline constexpr int kMoeInterSize                  = 512;
inline constexpr int kMoeGateUpSize                 = 2 * kMoeInterSize; // 1024 ([gate; up])
inline constexpr int kSharedInterSize               = 512;
inline constexpr int kSharedGateUpSize              = 2 * kSharedInterSize; // 1024

// ----------------------------------------------------------------------------
// Layer 1 Per-Layer N-Gram Embedding (layers.1.ple) Constants
// ----------------------------------------------------------------------------
inline constexpr int kPleLayerIdx                   = 1;
inline constexpr int kPleNgramSize                  = 3; // 2-gram (heads 0..7) + 3-gram (heads 8..15)
inline constexpr int kPleHistoryLen                 = kPleNgramSize - 1; // 2 previous tokens
inline constexpr int kPleHeadsPerNgram              = 8;
inline constexpr int kPleTotalHeads                 = 16;
inline constexpr int kPleHeadDim                    = 128;
inline constexpr int kPleEmbedDim                   = kPleTotalHeads * kPleHeadDim; // 2048
inline constexpr int kPleNumShards                  = 128;
inline constexpr int64_t kPleRowsPerShard           = 1250028LL;
inline constexpr int64_t kPleTotalRows              = 160003584LL; // 128 * 1250028
inline constexpr int kPleConvKernel                 = 4;
inline constexpr int kPleConvDilation               = 3;
inline constexpr int kPleConvStateLen               = (kPleConvKernel - 1) * kPleConvDilation; // 9 tokens

inline constexpr int64_t kPleMultipliers[3] = {
    23703573157769LL, 20109073645365LL, 8052911324071LL
};

inline constexpr int64_t kPleVocabSizes[kPleTotalHeads] = {
    10000019LL, 10000079LL, 10000103LL, 10000121LL,
    10000139LL, 10000141LL, 10000169LL, 10000189LL,
    10000223LL, 10000229LL, 10000247LL, 10000253LL,
    10000261LL, 10000271LL, 10000303LL, 10000339LL
};

inline constexpr int64_t kPleOffsets[kPleTotalHeads] = {
    0LL,         10000019LL,  20000098LL,  30000201LL,
    40000322LL,  50000461LL,  60000602LL,  70000771LL,
    80000960LL,  90001183LL,  100001412LL, 110001659LL,
    120001912LL, 130002173LL, 140002444LL, 150002747LL
};

// ----------------------------------------------------------------------------
// Embedded Native Lightning MTP Head (mtp.*) Constants
// ----------------------------------------------------------------------------
inline constexpr int kMtpNumLayers                  = 1;
inline constexpr int kMtpVirtualQsaOrdinal          = kNumFullAttnLayers; // index 10 in QSA KV pool when MTP enabled

// ----------------------------------------------------------------------------
// Companion DFlash2 Block-Diffusion Drafter Constants
// ----------------------------------------------------------------------------
inline constexpr int kDFlashNumLayers               = 5;
inline constexpr int kDFlashBlockSize               = 8; // [anchor, MASK x 7] -> 7 draft tokens/pass
inline constexpr int kDFlashDraftTokens             = kDFlashBlockSize - 1; // 7
inline constexpr int kDFlashNumTaps                 = 5;
inline constexpr int kDFlashTargetLayerIds[kDFlashNumTaps] = {19, 23, 27, 31, 35};
inline constexpr int kDFlashTapConcatDim            = kDFlashNumTaps * kHiddenSize; // 10240
inline constexpr int kDFlashHiddenSize              = 2048;
inline constexpr int kDFlashInterSize               = 6144;
inline constexpr int kDFlashNumQHeads               = 16;
inline constexpr int kDFlashNumKvHeads              = 2;
inline constexpr int kDFlashHeadDim                 = 128; // full 128-dim NeoX RoPE!
inline constexpr int kDFlashSlidingWindow           = 2048;
inline constexpr int kDFlashMaxContextRing          = kDFlashSlidingWindow - 1; // 2047
inline constexpr int kDFlashConvKernel              = 2;
inline constexpr int kDFlashConvGroupSize           = 16;
inline constexpr int kDFlashConvGroups              = kDFlashHiddenSize / kDFlashConvGroupSize; // 128
inline constexpr int kDFlashConvProjDim             = 2 * kDFlashConvKernel * kDFlashConvGroups; // 512 ([2 sets, 2 taps, 128 groups])
inline constexpr int kDFlashCodebookRank            = 256;
inline constexpr int kDFlashCandidateTopK           = 16;

inline constexpr int dflash_tap_ordinal(int layer) noexcept {
    for (int i = 0; i < kDFlashNumTaps; ++i) {
        if (kDFlashTargetLayerIds[i] == layer) return i;
    }
    return -1;
}

// ----------------------------------------------------------------------------
// Continuous Batching, Paged KV & Speculative Verification Limits
// ----------------------------------------------------------------------------
inline constexpr uint32_t kMaxSlots                 = 64u;
inline constexpr uint32_t kKvPageTokens             = 64u; // multiple of kQsaCompressRatio (4) -> 16 indexer blocks/page
inline constexpr uint32_t kIdxBlocksPerPage         = kKvPageTokens / kQsaCompressRatio; // 16
inline constexpr uint32_t kMaxModelLen              = 1048576u; // 1M native Qwen4-35B-A3B context window
inline constexpr uint32_t kMaxTreeVerifyRows        = 64u;  // up to 16 tree rows or 64 copy/SAM rows per slot
inline constexpr uint32_t kMaxBatchVerifyRows       = 512u; // max active M across continuous batch

} // namespace sf
