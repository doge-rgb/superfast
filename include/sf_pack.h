#pragma once
// ============================================================================
// include/sf_pack.h — Zero-Copy 16 KiB-Aligned `.sfpack` Weight Format (v1 and v2)
//
// Supports:
//   1. MLX 4-bit & 8-bit Affine Quantized models (`Q4_G64`, `Q4_G32`, `Q8_G64`, `Q8_G128`)
//      such as `nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit` & `Chungulus/...-4bit`
//   2. Full BF16 models (`OpenUncensored/Qwen4-35B-A3B-Uncensored`)
//   3. Embedded Lightning MTP (`mtp.*`) AND companion DFlash2 drafter (`dflash2.*`)
//   4. Zero-copy single-MTLBuffer `mmap` + `newBufferWithBytesNoCopy:` within device.maxBufferLength
//   5. Optional Dual-View `applegpu_g15d` Register-Direct `[N/8, K/32, 32 uint32]`
//      swizzled payload alongside canonical Row-Major `[N, K/pack uint32]`, sharing
//      ONE interleaved `bfloat2(scale, bias)` `[N, K/G]` table (`0` scale duplication!).
//
// Silicon justification (verified in a Metal microbenchmark on Apple M3 Ultra):
//   - Row-Major `[N, K/8]` wins at M <= 8 (566.5 GB/s @ M=1, 5.27 us/row @ M=8)
//     and M > 256 (22.55 TFLOPS BM=64, BN=64 tiled prefill).
//   - Swizzled `applegpu_g15d` `[N/8, K/32, 32]` wins by 2.7x-3.2x at M = 9..256
//     (77.8 us @ M=16, 113.9 us @ M=32, 174.7 us @ M=64, 0-barrier, 0-smem!).
//   - On 512 GiB Unified Memory, storing `swizzled_offset` for linear/MoE Q4/Q8
//     matrices adds ~17 GiB (<3.4% of RAM) while unlocking peak speed at ALL M!
//     Setting `swizzled_offset = 0` cleanly falls back to 1x Row-Major everywhere.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "sf_config.h"

namespace sf::pack {

inline constexpr char     kSfPackMagic[8]   = {'S', 'F', 'P', 'A', 'C', 'K', '0', '1'};
inline constexpr uint32_t kSfPackVersion    = 1u;
// v2 keeps both POD sizes. Its two storage flags describe the bytes backing
// a logical BF16 view. A v1-only loader must reject these tensors.
inline constexpr char kSfPackMagicV2[8] = {'S', 'F', 'P', 'A', 'C', 'K', '0', '2'};
inline constexpr uint32_t kSfPackVersionV2 = 2u;
inline constexpr uint64_t kSfPackPageAlign  = sf::kApplePageSize;    // 16384 B (macOS arm64 VM page)
inline constexpr uint64_t kSfTensorAlign    = sf::kTensorAlignBytes; // 256 B

enum SfPackKind : uint32_t {
    SF_PACK_KIND_QWEN4_TARGET  = 1u, // Main 40-layer Qwen4-35B-A3B (+ optional MTP)
    SF_PACK_KIND_DFLASH2_DRAFT = 2u, // Companion 5-layer DFlash2 drafter
    SF_PACK_KIND_COMBINED      = 3u, // Target + MTP + DFlash2 in one zero-copy file
};

enum SfPackFlags : uint32_t {
    SF_PACK_FLAG_NONE              = 0u,
    SF_PACK_FLAG_QUANT_AFFINE      = 1u << 0, // Contains Q4/Q8 affine quantized weights
    SF_PACK_FLAG_FULL_BF16         = 1u << 1, // Unquantized BF16 backbone
    SF_PACK_FLAG_HAS_MTP           = 1u << 2, // Includes `mtp.*` 1-layer head
    SF_PACK_FLAG_HAS_DFLASH2       = 1u << 3, // Includes `dflash2.*` 5-layer drafter
    SF_PACK_FLAG_FUSED_PROJECTIONS = 1u << 4, // Pre-concatenated co-input projections (GDN 12352, QSA 9856, GateUp 1024)
    SF_PACK_FLAG_HAS_G15D_SWIZZLE  = 1u << 5, // 2D Q4/Q8 weights include swizzled_offset [N/8, K/32, 32]
    SF_PACK_FLAG_HAS_CERT_LMHEAD   = 1u << 6, // Includes INT8 coarse norm/projection table for certified LM head pruning
};

enum SfDType : uint32_t {
    SF_DTYPE_F32       = 0u, // float (4 B)
    SF_DTYPE_BF16      = 1u, // bfloat16 (2 B)
    SF_DTYPE_F16       = 2u, // float16 (2 B)
    SF_DTYPE_I64       = 3u, // int64_t (8 B)
    SF_DTYPE_I32       = 4u, // int32_t (4 B)
    SF_DTYPE_U8        = 5u, // uint8_t (1 B)
    SF_DTYPE_Q4_AFFINE = 6u, // MLX 4-bit affine: 8 LSB-first nibbles per uint32_t + interleaved bfloat2(scale,bias)
    SF_DTYPE_Q8_AFFINE = 7u, // MLX 8-bit affine: 4 LSB-first bytes per uint32_t   + interleaved bfloat2(scale,bias)
};

enum SfTensorFlags : uint32_t {
    SF_TENSOR_FLAG_NONE            = 0u,
    SF_TENSOR_FLAG_INTERLEAVED_SB  = 1u << 0, // `sb_offset` stores interleaved `bfloat2{scale, bias}` [..., N, K/G]
    SF_TENSOR_FLAG_SEPARATE_SB     = 1u << 1, // `sb_offset` stores `bfloat scale` [..., N, K/G] and `bias_offset` stores `bfloat bias`
    SF_TENSOR_FLAG_HAS_SWIZZLE     = 1u << 2, // `swizzled_offset` holds applegpu_g15d `[..., N/8, K/32, 32]` uint32s (Q4) or `[..., N/8, K/16, 32]` uint32s (Q8)
    SF_TENSOR_FLAG_NORM_ZERO_CTR   = 1u << 3, // RMSNorm weight uses `(1.0f + float(w))`
    SF_TENSOR_FLAG_NORM_ONE_CTR    = 1u << 4, // RMSNorm weight uses `float(w)`
    SF_TENSOR_FLAG_LL12_ROW        = 1u << 5, // v2: main at data_offset, escape index+payload at sb_offset
    SF_TENSOR_FLAG_EXTERNAL_PLE    = 1u << 6, // v2: UTF-8 JSON manifest at data_offset
};

// Canonical Semantic Tensor Roles (allows O(1) structured table binding without string parsing in hot path)
enum SfTensorRole : uint32_t {
    SF_ROLE_UNKNOWN = 0u,
    // Global backbone
    SF_ROLE_EMBED_TOKENS,            // [248320, 2048]
    SF_ROLE_FINAL_HC_NORM,           // [8192] (0-centered, group=2048)
    SF_ROLE_FINAL_HC_MIX_DOWN,       // [256, 8192]
    SF_ROLE_FINAL_HC_MIX_UP,         // [8192, 256]
    SF_ROLE_LM_HEAD,                 // [248320, 2048]
    SF_ROLE_LM_HEAD_CERT_INT8,       // Optional [248320, 2048] int8 + row scales/residuals

    // Per-layer Hyper-Connections (layer 0..39, sublayer 0=attn, 1=mlp)
    SF_ROLE_ATTN_HC_NORM,            // [8192] (0-centered, group=2048)
    SF_ROLE_ATTN_HC_DOWN,            // [256, 8192]
    SF_ROLE_ATTN_HC_UP,              // [8192, 256]
    SF_ROLE_ATTN_HC_INJ,             // [4, 8192]
    SF_ROLE_MLP_HC_NORM,             // [8192] (0-centered, group=2048)
    SF_ROLE_MLP_HC_DOWN,             // [256, 8192]
    SF_ROLE_MLP_HC_UP,              // [8192, 256]
    SF_ROLE_MLP_HC_INJ,              // [4, 8192]

    // Layer 1 PLE (`layers.1.ple.*`)
    SF_ROLE_PLE_SHARD,               // shard_id in `sub_idx` (0..127), [1250028, 128] (or consolidated [160003584, 128] when sub_idx == -1)
    SF_ROLE_PLE_KEY_PROJ,            // [8192, 2048]
    SF_ROLE_PLE_VAL_PROJ,            // [2048, 2048]
    SF_ROLE_PLE_NORM_KEY,            // [8192] (0-centered, group=2048)
    SF_ROLE_PLE_NORM_QUERY,          // [8192] (0-centered, group=2048)
    SF_ROLE_PLE_NORM_CONV,           // [8192] (0-centered, group=2048)
    SF_ROLE_PLE_CONV1D,              // [8192, 4] BF16

    // 30x Linear Attention (GatedDeltaNet)
    SF_ROLE_GDN_FUSED_IN_PROJ,       // Optional fused [12352, 2048] ([qkv(8192); z(4096); b(32); a(32)])
    SF_ROLE_GDN_IN_PROJ_QKV,         // [8192, 2048] (when unfused)
    SF_ROLE_GDN_IN_PROJ_Z,           // [4096, 2048]
    SF_ROLE_GDN_IN_PROJ_B,           // [32, 2048]
    SF_ROLE_GDN_IN_PROJ_A,           // [32, 2048]
    SF_ROLE_GDN_CONV1D,              // [8192, 4] BF16
    SF_ROLE_GDN_A_LOG,               // [32] BF16/F32
    SF_ROLE_GDN_DT_BIAS,             // [32] BF16/F32
    SF_ROLE_GDN_NORM,                // [128] BF16 (1-centered!)
    SF_ROLE_GDN_OUT_PROJ,            // [2048, 4096]

    // 10x Full Attention (QSA)
    SF_ROLE_QSA_FUSED_QKV_IDX,       // Optional fused [9856, 2048] ([q_gate(8192); k(512); v(512); idx_qk(640)])
    SF_ROLE_QSA_Q_PROJ,              // [8192, 2048]
    SF_ROLE_QSA_K_PROJ,              // [512, 2048]
    SF_ROLE_QSA_V_PROJ,              // [512, 2048]
    SF_ROLE_QSA_O_PROJ,              // [2048, 4096]
    SF_ROLE_QSA_Q_NORM,              // [256] (0-centered)
    SF_ROLE_QSA_K_NORM,              // [256] (0-centered)
    SF_ROLE_QSA_IDX_QK_PROJ,         // [640, 2048]
    SF_ROLE_QSA_IDX_Q_NORM,          // [128] (0-centered)
    SF_ROLE_QSA_IDX_K_NORM,          // [128] (0-centered)

    // 40x (+1 MTP) MoE + Shared Expert
    SF_ROLE_MOE_ROUTER_GATE,         // [256, 2048]
    SF_ROLE_MOE_EXPERTS_GATE_UP,     // Fused [256, 1024, 2048]
    SF_ROLE_MOE_EXPERTS_GATE,        // Unfused [256, 512, 2048]
    SF_ROLE_MOE_EXPERTS_UP,          // Unfused [256, 512, 2048]
    SF_ROLE_MOE_EXPERTS_DOWN,        // [256, 2048, 512]
    SF_ROLE_SHARED_EXPERT_GATE_SCALAR,// [1, 2048]
    SF_ROLE_SHARED_EXPERT_GATE_UP,   // Fused [1024, 2048]
    SF_ROLE_SHARED_EXPERT_GATE,      // Unfused [512, 2048]
    SF_ROLE_SHARED_EXPERT_UP,        // Unfused [512, 2048]
    SF_ROLE_SHARED_EXPERT_DOWN,      // [2048, 512]

    // MTP Head (`layer_idx = 40` for `mtp.layers.0.*`)
    SF_ROLE_MTP_PRE_NORM_EMB,        // [2048] (0-centered)
    SF_ROLE_MTP_PRE_NORM_HID,        // [8192] (0-centered, group=8192 full!)
    SF_ROLE_MTP_FC_EMB,              // [2048, 2048]
    SF_ROLE_MTP_FC_HID,              // [2048, 2048]
    SF_ROLE_MTP_FINAL_HC_NORM,       // [8192] (0-centered, group=2048)
    SF_ROLE_MTP_FINAL_HC_DOWN,       // [256, 8192]
    SF_ROLE_MTP_FINAL_HC_UP,         // [8192, 256]

    // DFlash2 Drafter (`layer_idx = 0..4`)
    SF_ROLE_DFLASH_FC,               // [2048, 10240]
    SF_ROLE_DFLASH_HIDDEN_NORM,      // [2048] (1-centered)
    SF_ROLE_DFLASH_IN_NORM,          // [2048] (1-centered)
    SF_ROLE_DFLASH_ATTN_CONV_BASE,   // [2, 2, 2048] BF16
    SF_ROLE_DFLASH_ATTN_CONV_PROJ,   // [512, 2048]
    SF_ROLE_DFLASH_QKV_FUSED,        // Optional fused [2560, 2048] ([q(2048); k(256); v(256)])
    SF_ROLE_DFLASH_Q_PROJ,           // [2048, 2048]
    SF_ROLE_DFLASH_K_PROJ,           // [256, 2048]
    SF_ROLE_DFLASH_V_PROJ,           // [256, 2048]
    SF_ROLE_DFLASH_O_PROJ,           // [2048, 2048]
    SF_ROLE_DFLASH_Q_NORM,           // [128] (1-centered)
    SF_ROLE_DFLASH_K_NORM,           // [128] (1-centered)
    SF_ROLE_DFLASH_POST_NORM,        // [2048] (1-centered)
    SF_ROLE_DFLASH_MLP_CONV_BASE,    // [2, 2, 2048] BF16
    SF_ROLE_DFLASH_MLP_CONV_PROJ,    // [512, 2048]
    SF_ROLE_DFLASH_MLP_GATE_UP,      // Optional fused [12288, 2048]
    SF_ROLE_DFLASH_MLP_GATE,         // [6144, 2048]
    SF_ROLE_DFLASH_MLP_UP,           // [6144, 2048]
    SF_ROLE_DFLASH_MLP_DOWN,         // [2048, 6144]
    SF_ROLE_DFLASH_FINAL_NORM,       // [2048] (1-centered)
    SF_ROLE_DFLASH_CAND_HPROJ,       // [256, 2048]
    SF_ROLE_DFLASH_CAND_PRED_CB,     // [248320, 256]
    SF_ROLE_DFLASH_CAND_SUCC_CB,     // [248320, 256]
};

#pragma pack(push, 1)

struct SfPackHeader {
    char     magic[8];               // "SFPACK01" or "SFPACK02"
    uint32_t version;                // 1 or 2
    uint32_t pack_kind;              // SfPackKind
    uint32_t flags;                  // SfPackFlags bitmask
    uint32_t default_quant_bits;     // 4, 8, or 16
    uint32_t default_group_size;     // 64, 128, or 0 (unquantized)
    uint32_t num_tensors;            // count of SfTensorDesc entries
    uint64_t table_offset;           // byte offset to SfTensorDesc[num_tensors] (immediately after header = 128)
    uint64_t data_offset;            // 16 KiB-aligned start of zero-copy payload region
    uint64_t total_file_bytes;       // 16 KiB-aligned total file size, checked against MTLDevice.maxBufferLength
    uint64_t reserved0;              // 0 (pads header metadata to 64 B before 64 B hashes)
    uint8_t  source_sha256[32];      // SHA-256 of source config.json + index metadata
    uint8_t  table_sha256[32];       // SHA-256 over SfPackHeader[0..95] + entire SfTensorDesc table
};
static_assert(sizeof(SfPackHeader) == 128, "SfPackHeader must be exactly 128 bytes");

struct SfTensorDesc {
    char     name[96];               // Null-terminated canonical tensor name (max Qwen4 name is 67 chars)
    uint32_t role;                   // SfTensorRole
    int32_t  layer_idx;              // 0..39 backbone, 40 MTP, 0..4 DFlash2, -1 global
    int32_t  sub_idx;                // PLE shard 0..127, or -1
    uint32_t dtype;                  // SfDType
    uint32_t flags;                  // SfTensorFlags
    uint32_t group_size;             // 32, 64, 128 for Q4/Q8 affine; 0 otherwise
    uint32_t ndim;                   // 1..4 (logical shape! e.g. [N_out, K_in] or [256, N_out, K_in])
    uint32_t reserved0;              // 0
    uint64_t shape[4];               // Logical dimensions (unpacked element counts)

    // All payload offsets are 256-byte aligned absolute file offsets inside [data_offset, total_file_bytes):
    uint64_t data_offset;            // Primary Row-Major weights: BF16/F32/I64, OR MLX LSB-first uint32 [..., N, K*bits/32]
    uint64_t data_nbytes;            // Byte length of primary data
    uint64_t sb_offset;              // Interleaved `bfloat2{scale, bias}` [..., N, K/G] (or `bfloat scale` if SEPARATE_SB)
    uint64_t sb_nbytes;              // Byte length of scales(+biases)
    uint64_t bias_offset;            // Separate `bfloat bias` [..., N, K/G] ONLY when SF_TENSOR_FLAG_SEPARATE_SB set; else 0
    uint64_t bias_nbytes;            // 0 when INTERLEAVED_SB
    uint64_t swizzled_offset;        // Optional applegpu_g15d Register-Direct tile [..., N/8, K/32, 32] uint32 (Q4) or [..., N/8, K/16, 32] uint32 (Q8); 0 if absent
    uint64_t swizzled_nbytes;        // Byte length of swizzled payload (0 if absent)

    uint8_t  sha256[32];             // SHA-256 over primary data bytes, followed by side bytes for LL12
};
static_assert(sizeof(SfTensorDesc) == 256, "SfTensorDesc must be exactly 256 bytes");

#pragma pack(pop)

// ============================================================================
// Exact Host Reference Packing Helpers for `applegpu_g15d` Register-Direct Tile
//
// Maps `simdgroup_matrix<T, 8, 8>` lane `0..31` on Apple M3 Ultra (`applegpu_g15d`):
//   k_sub  = ((lane >> 4) << 2) | ((lane >> 1) & 3u)       // 0..7
//   n_sub0 = (((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1) // 0, 2, 4, 6
//   n_sub1 = n_sub0 + 1                                     // 1, 3, 5, 7
//
// 1) Q4 Affine Swizzle (`[N, K/8]` uint32 -> `[N/8, K/32, 32]` uint32):
//    Requires N % 8 == 0 and K % 32 == 0 (holds for every 2D matrix in Qwen4 & DFlash2
//    except `shared_expert_gate [1, 2048]` and `hc_inj [4, 8192]`, which are tiny GEMVs
//    with N < 8 and keep `swizzled_offset = 0`).
//    For strip = n / 8, kt = k / 32, lane = 0..31:
//      Byte `s` (0..3) of output `uint32_t` packs sub-tile `k = kt*32 + s*8 + k_sub`:
//        low nibble  (bits 0..3) = q4[strip*8 + n_sub0,     kt*32 + s*8 + k_sub]
//        high nibble (bits 4..7) = q4[strip*8 + n_sub0 + 1, kt*32 + s*8 + k_sub]
//
// 2) Q8 Affine Swizzle (`[N, K/4]` uint32 -> `[N/8, K/16, 32]` uint32):
//    Requires N % 8 == 0 and K % 16 == 0.
//    For strip = n / 8, kt16 = k / 16, lane = 0..31:
//      Halfword `s` (0..1) of output `uint32_t` packs sub-tile `k = kt16*16 + s*8 + k_sub`:
//        byte 2*s     = q8[strip*8 + n_sub0,     kt16*16 + s*8 + k_sub]
//        byte 2*s + 1 = q8[strip*8 + n_sub0 + 1, kt16*16 + s*8 + k_sub]
// ============================================================================

inline constexpr uint32_t g15d_lane_k_sub(uint32_t lane) noexcept {
    return ((lane >> 4) << 2) | ((lane >> 1) & 3u);
}

inline constexpr uint32_t g15d_lane_n_sub0(uint32_t lane) noexcept {
    return (((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1);
}

inline constexpr bool can_swizzle_g15d_q4(uint64_t N, uint64_t K) noexcept {
    return N >= 8u && (N % 8u) == 0u && K >= 32u && (K % 32u) == 0u;
}

inline constexpr bool can_swizzle_g15d_q8(uint64_t N, uint64_t K) noexcept {
    return N >= 8u && (N % 8u) == 0u && K >= 16u && (K % 16u) == 0u;
}

// Extract 4-bit code q_{n, k} in [0..15] from MLX row-major uint32 weight [N, K/8]
inline uint8_t mlx_extract_q4(const uint32_t* row_u32, uint64_t k) noexcept {
    const uint32_t word = row_u32[k >> 3];
    return static_cast<uint8_t>((word >> ((k & 7u) * 4u)) & 0xFu);
}

// Extract 8-bit code q_{n, k} in [0..255] from MLX row-major uint32 weight [N, K/4]
inline uint8_t mlx_extract_q8(const uint32_t* row_u32, uint64_t k) noexcept {
    const uint32_t word = row_u32[k >> 2];
    return static_cast<uint8_t>((word >> ((k & 3u) * 8u)) & 0xFFu);
}

// Reference C++ Q4 2D matrix swizzler (`src_rowmajor [N, K/8]` -> `dst_swizzled [N/8, K/32, 32]`)
inline void swizzle_q4_matrix_g15d(
    const uint32_t* src_rowmajor,
    uint32_t* dst_swizzled,
    uint64_t N,
    uint64_t K
) noexcept {
    const uint64_t u32_per_row = K >> 3;
    const uint64_t n_strips    = N >> 3;
    const uint64_t k_tiles32   = K >> 5;
    for (uint64_t strip = 0; strip < n_strips; ++strip) {
        for (uint64_t kt = 0; kt < k_tiles32; ++kt) {
            uint32_t* tile_out = dst_swizzled + ((strip * k_tiles32 + kt) << 5);
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint64_t k_sub  = g15d_lane_k_sub(lane);
                const uint64_t n0     = strip * 8u + g15d_lane_n_sub0(lane);
                const uint64_t n1     = n0 + 1u;
                const uint32_t* r0    = src_rowmajor + n0 * u32_per_row;
                const uint32_t* r1    = src_rowmajor + n1 * u32_per_row;
                uint32_t packed = 0u;
                for (uint32_t s = 0; s < 4u; ++s) {
                    const uint64_t k = kt * 32u + s * 8u + k_sub;
                    const uint8_t q0 = mlx_extract_q4(r0, k);
                    const uint8_t q1 = mlx_extract_q4(r1, k);
                    packed |= static_cast<uint32_t>(q0 | (q1 << 4)) << (s * 8u);
                }
                tile_out[lane] = packed;
            }
        }
    }
}

// Reference C++ Q8 2D matrix swizzler (`src_rowmajor [N, K/4]` -> `dst_swizzled [N/8, K/16, 32]`)
inline void swizzle_q8_matrix_g15d(
    const uint32_t* src_rowmajor,
    uint32_t* dst_swizzled,
    uint64_t N,
    uint64_t K
) noexcept {
    const uint64_t u32_per_row = K >> 2;
    const uint64_t n_strips    = N >> 3;
    const uint64_t k_tiles16   = K >> 4;
    for (uint64_t strip = 0; strip < n_strips; ++strip) {
        for (uint64_t kt = 0; kt < k_tiles16; ++kt) {
            uint32_t* tile_out = dst_swizzled + ((strip * k_tiles16 + kt) << 5);
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint64_t k_sub  = g15d_lane_k_sub(lane);
                const uint64_t n0     = strip * 8u + g15d_lane_n_sub0(lane);
                const uint64_t n1     = n0 + 1u;
                const uint32_t* r0    = src_rowmajor + n0 * u32_per_row;
                const uint32_t* r1    = src_rowmajor + n1 * u32_per_row;
                uint32_t packed = 0u;
                for (uint32_t s = 0; s < 2u; ++s) {
                    const uint64_t k = kt * 16u + s * 8u + k_sub;
                    const uint8_t q0 = mlx_extract_q8(r0, k);
                    const uint8_t q1 = mlx_extract_q8(r1, k);
                    packed |= (static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 8u)) << (s * 16u);
                }
                tile_out[lane] = packed;
            }
        }
    }
}

inline constexpr uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
    return (align == 0u) ? v : ((v + align - 1u) / align) * align;
}

} // namespace sf::pack
