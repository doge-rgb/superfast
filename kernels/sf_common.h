#ifndef SF_COMMON_H
#define SF_COMMON_H
// ============================================================================
// kernels/sf_common.h — Dual C++20 / Metal Shading Language 4.1 Shared Header
//
// Included by BOTH Objective-C++/C++ host code AND `.metal` GPU shaders!
//
// Enforces critical M3 Ultra (`applegpu_g15d`, MSL 4.1) & Qwen4 invariants:
//   1. Never calls `metal::fma(...)` on `bfloat` / `bfloat4` (compile error in MSL 4.1!).
//   2. Explicit 0-centered (`1.0f + float(w)`) vs 1-centered (`float(w)`) RMSNorms!
//      Remember: ALL Qwen4 norms are 0-centered (`group_size=2048` on 8192-wide norms,
//      EXCEPT `mtp.pre_fc_norm_hidden` which uses `group_size=8192`!), whereas ONLY
//      `linear_attn.norm` (gated) and DFlash2 norms are 1-centered (`float(w)`)!
//   3. Exact `applegpu_g15d` `simdgroup_matrix<bfloat, 8, 8>` lane mapping & Q4/Q8
//      LSB-first affine dequantizers (`w = float(q) * scale + bias`).
//   4. `threadgroup` memory variables in `.metal` files MUST be declared in the
//      `kernel` entrypoint and passed as pointers into inline helpers.
// ============================================================================

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
#define SF_INLINE inline __attribute__((__always_inline__))
#define SF_CONSTANT constant
#define SF_DEVICE device
#define SF_THREAD thread
#define SF_THREADGROUP threadgroup
#else
#include <cstdint>
#define SF_INLINE inline
#define SF_CONSTANT const
#define SF_DEVICE
#define SF_THREAD
#define SF_THREADGROUP
#endif

// ============================================================================
// Shared Host <-> GPU Kernel Parameter Blocks (16-byte / 8-byte aligned PODs)
// ============================================================================

struct SfQmmParams {
    uint32_t M;            // Batch / verify rows
    uint32_t K;            // Input dimension
    uint32_t N;            // Output dimension
    uint32_t group_size;   // 32, 64, or 128 (0 for BF16)
    uint32_t quant_bits;   // 4, 8, or 16 (BF16)
    uint32_t flags;        // bit 0: add bias/residual, bit 1: apply silu
    uint32_t ld_x;         // Leading dimension of X (default K)
    uint32_t ld_y;         // Leading dimension of Y (default N)
};

struct SfHcParams {
    uint32_t M;            // Active token rows
    uint32_t has_inject;   // 1 for layer attn/mlp HC (computes inj_w[M, 4]), 0 for final readout mixer
    float    eps;          // 1e-6f
    uint32_t capture_slot; // Optional DFlash2 tap ordinal (0..4) or 0xFFFFFFFFu when off
};

struct SfPleParams {
    uint32_t M;            // Active token rows
    uint32_t shard_format; // 0 = BF16, 1 = legacy Q4_G64, else bits | (log2(group_size) << 8)
    float    eps;          // 1e-6f
    uint32_t pad0;
};

SF_INLINE uint32_t sf_ple_shard_format(uint32_t bits, uint32_t group_size) {
    if (bits == 16u) return 0u;
    const uint32_t shift = group_size == 32u ? 5u : group_size == 128u ? 7u : 6u;
    return bits | (shift << 8);
}

struct SfGdnParams {
    uint32_t M;            // Total rows across active batch/tree
    uint32_t num_seqs;     // Number of independent sequences / verify trees
    uint32_t layer_ord;    // 0..29 GDN ordinal into GDN state pool [num_slots, 30, 32, 128, 128]
    uint32_t mode;         // 0 = single-token decode, 1 = tree/chain verify (non-destructive), 2 = commit accepted path, 3 = chunk-64 prefill
    float    eps;          // 1e-6f
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct SfQsaParams {
    uint32_t M;            // Total query rows
    uint32_t layer_ord;    // 0..9 QSA ordinal (10 for MTP)
    uint32_t page_tokens;  // 64
    uint32_t topk_blocks;  // 512 (budget = 2048 tokens)
    float    attn_scale;   // 1/16 = 0.0625f
    float    idx_scale;    // 1/sqrt(128) = 0.0883883476f
    float    rope_theta;   // 10,000,000.0f
    float    eps;          // 1e-6f
};

struct SfMoeParams {
    uint32_t M;            // Active token rows
    uint32_t num_experts;  // 256
    uint32_t top_k;        // 8
    uint32_t hidden_size;  // 2048
    uint32_t inter_size;   // 512
    uint32_t group_size;   // 32, 64, 128 (or 0 for BF16)
    uint32_t gate_bits;    // 8 or 16 (router gate precision)
    uint32_t expert_bits;  // 4, 8 or 16 (expert precision)
};

struct SfDFlashParams {
    uint32_t num_slots;    // Active slots drafting in parallel (1..64)
    uint32_t block_size;   // 8 ([anchor, MASK x 7])
    uint32_t layer_idx;    // 0..4
    uint32_t top_k;        // 16 (CandidateSelector)
    float    attn_scale;   // 1/sqrt(128)
    float    rope_theta;   // 10,000,000.0f
    float    eps;          // 1e-6f
    float    temperature;  // 0.0f greedy or >0 coupled Gumbel
};

// Metal Indirect Dispatch layout matching `MTLDispatchThreadgroupsIndirectArguments`
struct SfIndirectGridArgs {
    uint32_t threadgroups_per_grid[3];
};

// Per-row tree/batch routing metadata passed to GDN, QSA, PLE, and Verify kernels
struct SfTokenRowMeta {
    int32_t  slot_id;      // Physical slot 0..63
    int32_t  seq_pos;      // Logical 1D RoPE / causal position
    int32_t  parent_row;   // Index in [0..M-1] of causal parent within this verify step (-1 if root of slot)
    int32_t  tok_prev1;    // Immediate previous token t_{-1} (or 248044 after EOS reset) for Layer-1 PLE
    int32_t  tok_prev2;    // Second previous token t_{-2} (or 248044 after EOS reset) for Layer-1 PLE
    uint32_t tree_mask_lo; // Bitmask of ancestor rows (0..31) within current slot's verify tree
    uint32_t tree_mask_hi; // Bitmask of ancestor rows (32..63) within current slot's verify tree
    uint32_t flags;        // bit 0: write_kv, bit 1: compute_logits, bit 2: capture_dflash_taps
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SfQmmParams) == 32, "SfQmmParams ABI");
static_assert(sizeof(SfHcParams) == 16, "SfHcParams ABI");
static_assert(sizeof(SfPleParams) == 16, "SfPleParams ABI");
static_assert(sizeof(SfGdnParams) == 32, "SfGdnParams ABI");
static_assert(sizeof(SfQsaParams) == 32, "SfQsaParams ABI");
static_assert(sizeof(SfMoeParams) == 32, "SfMoeParams ABI");
static_assert(sizeof(SfDFlashParams) == 32, "SfDFlashParams ABI");
static_assert(sizeof(SfIndirectGridArgs) == 12, "SfIndirectGridArgs ABI");
static_assert(sizeof(SfTokenRowMeta) == 32, "SfTokenRowMeta ABI");
#endif

// ============================================================================
// Metal Shading Language 4.1 Device Primitives (`applegpu_g15d`)
// ============================================================================
#ifdef __METAL_VERSION__

// Exact `applegpu_g15d` `simdgroup_matrix<T, 8, 8>` lane -> (row, col0) mapping
// Verified 32/32 lanes on Apple M3 Ultra:
//   lane owns (row, col0) in thread_elements()[0] and (row, col0 + 1) in thread_elements()[1].
SF_INLINE uint sf_g15d_row(uint lane) {
    return ((lane >> 4) << 2) | ((lane >> 1) & 3u);
}

SF_INLINE uint sf_g15d_col0(uint lane) {
    return (((lane >> 3) & 1u) << 2) | ((lane & 1u) << 1);
}

// Reduce across the 8 lanes that share the same `(col0, col0 + 1)` across `row = 0..7`
SF_INLINE float sf_g15d_reduce_rows(float v) {
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 16u);
    return v;
}

// Reduce across the 4 lanes that share the same `row` across `col = 0..7`
SF_INLINE float sf_g15d_reduce_cols(float v) {
    v += simd_shuffle_xor(v, 1u);
    v += simd_shuffle_xor(v, 8u);
    return v;
}

SF_INLINE float sf_philox4x32_gumbel(ulong seed, ulong pos, uint token_id) {
    uint c0 = token_id;
    uint c1 = uint(pos);
    uint c2 = uint(pos >> 32);
    uint c3 = 0x53463431u; // "SF41"
    uint k0 = uint(seed);
    uint k1 = uint(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint hi0 = mulhi(0xD2511F53u, c0);
        uint lo0 = 0xD2511F53u * c0;
        uint hi1 = mulhi(0xCD9E8D57u, c2);
        uint lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    // Use the same 52 Philox bits as uniform_open_f64. The old 24-bit
    // midpoint rounded to 1 for the largest bucket, producing +inf.
    // Near 1 compute the complement first and expand -log(1-q) through
    // q^3 (relative truncation error < 1.5e-8 for q <= 1/256).
    if (c0 >= 0xff000000u) {
        const float q = float(~c0) * 0x1p-32f + (float((~c1) & 0xfffffu) + 0.5f) * 0x1p-52f;
        return -log(q * (1.0f + q * (0.5f + q * (1.0f / 3.0f))));
    }
    const float u = float(c0) * 0x1p-32f + (float(c1 & 0xfffffu) + 0.5f) * 0x1p-52f;
    return -log(-log(u));
}

// Safe FP32 activations (never call metal::fma on bfloat!)
SF_INLINE float sf_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

SF_INLINE float sf_silu(float x) {
    return x / (1.0f + exp(-x));
}

SF_INLINE float sf_softplus(float x) {
    // Numerically stable log(1 + exp(x)) avoiding overflow for x > 20
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// Zero-centered Qwen4ExpRMSNorm scale factor: `(1.0f + float(w)) * inv_rms`
SF_INLINE bfloat sf_apply_rmsnorm_zero_centered(bfloat x, bfloat w, float inv_rms) {
    return bfloat(float(x) * inv_rms * (1.0f + float(w)));
}

// Standard one-centered RMSNorm scale factor: `float(w) * inv_rms` (GDN gated norm & DFlash2)
SF_INLINE bfloat sf_apply_rmsnorm_one_centered(bfloat x, bfloat w, float inv_rms) {
    return bfloat(float(x) * inv_rms * float(w));
}

// Gated one-centered RMSNorm (`Qwen4ExpRMSNormGated` on GDN 32x128 value heads)
SF_INLINE bfloat sf_apply_rmsnorm_gated(float y_val, bfloat z_gate, bfloat w, float inv_rms) {
    float normed = y_val * inv_rms * float(w);
    return bfloat(normed * sf_sigmoid(float(z_gate)));
}

// NeoX Half-Split RoPE pair rotation on (x_lo = x[i], x_hi = x[i + half_rotary_dim])
// QSA uses rotary_dim = 64 -> half_rotary_dim = 32 (dims 0..63 rotated, 64..255 untouched).
// DFlash2 uses rotary_dim = 128 -> half_rotary_dim = 64 (dims 0..127 rotated).
SF_INLINE void sf_rope_neox_pair(
    thread float& x_lo,
    thread float& x_hi,
    uint pair_idx,
    uint rotary_dim,
    int32_t pos,
    float theta_base
) {
    float inv_freq = pow(theta_base, -float(2u * pair_idx) / float(rotary_dim));
    float angle = float(pos) * inv_freq;
    float c = cos(angle);
    float s = sin(angle);
    float lo = x_lo;
    float hi = x_hi;
    x_lo = fma(lo, c, -hi * s);
    x_hi = fma(hi, c,  lo * s);
}

// Unpack 1 `applegpu_g15d` swizzled Q4 byte (2 adjacent columns for this lane) into `simdgroup_matrix<bfloat, 8, 8>`
SF_INLINE simdgroup_matrix<bfloat, 8, 8> sf_unpack_g15d_q4_tile(
    uint byte_val,
    float scale0, float bias0,
    float scale1, float bias1
) {
    simdgroup_matrix<bfloat, 8, 8> m;
    m.thread_elements()[0] = bfloat(fma(float(byte_val & 0xFu),        scale0, bias0));
    m.thread_elements()[1] = bfloat(fma(float((byte_val >> 4) & 0xFu), scale1, bias1));
    return m;
}

// Unpack 1 `applegpu_g15d` swizzled Q8 16-bit pair (2 adjacent columns for this lane) into `simdgroup_matrix<bfloat, 8, 8>`
SF_INLINE simdgroup_matrix<bfloat, 8, 8> sf_unpack_g15d_q8_tile(
    uint halfword_val,
    float scale0, float bias0,
    float scale1, float bias1
) {
    simdgroup_matrix<bfloat, 8, 8> m;
    m.thread_elements()[0] = bfloat(fma(float(halfword_val & 0xFFu),        scale0, bias0));
    m.thread_elements()[1] = bfloat(fma(float((halfword_val >> 8) & 0xFFu), scale1, bias1));
    return m;
}

// Exact Layer-1 PLE Int64 Hash in MSL (`long` in MSL is 64-bit signed integer; products < 2^63-1)
SF_INLINE long sf_ple_row_index(
    int32_t tok0,
    int32_t tok1,
    int32_t tok2,
    uint head_idx,
    constant const long* multipliers,  // [3]
    constant const long* vocab_sizes,  // [16]
    constant const long* offsets       // [16]
) {
    long h = (long(tok0) * multipliers[0]) ^ (long(tok1) * multipliers[1]);
    if (head_idx >= 8u) {
        h ^= (long(tok2) * multipliers[2]);
    }
    return (h % vocab_sizes[head_idx]) + offsets[head_idx];
}

// One lane reads eight columns. Return the byte offset and the bfloat2
// index separately. Even a Q4 table crosses the 32-bit byte address limit.
SF_INLINE ulong2 sf_ple_offsets(ulong row, uint lane16, uint format) {
    if (format == 1u) format = sf_ple_shard_format(4u, 64u);
    const ulong chunk = row * 16ul + lane16;
    if (format == 0u) return ulong2(chunk * 16ul, 0ul);
    return ulong2(chunk * (format & 255u), (chunk * 8ul) >> (format >> 8));
}

// LL12 preserves the original lane order of eight BF16 words, including
// sign, zero, subnormals and non-finite encodings. Operate only on bits.
SF_INLINE uint4 sf_moe_ll12(device const uchar* main, device const uchar* side, uint i) {
    const uint tile = i >> 5, lane = i & 31u;
    device const uchar* p = main + tile * 384u;
    const uint2 sm = reinterpret_cast<device const uint2*>(p)[lane];
    const uint n = reinterpret_cast<device const uint*>(p + 256u)[lane];
    const uint4 shifts = uint4(0, 8, 16, 24);
    uint4 out = ((uint4(sm.x) >> shifts) & 255u) | (((uint4(sm.y) >> shifts) & 255u) << 16);
    out += (out & 0x00800080u) * 255u;
    const uint4 nib = uint4(n) >> shifts;
    const uint4 exps = (nib & 15u) | ((nib & 240u) << 12);
    out += (exps + 0x006e006eu) << 7;
    uint mask = n & (n >> 1);
    mask &= (mask >> 2) & 0x11111111u;
    if (mask) {
        const uint offset = reinterpret_cast<device const uint*>(side)[tile];
        device const ushort* table = reinterpret_cast<device const ushort*>(side + offset);
        uint k = 0u;
        do {
            const uint pair = table[k++];
            const uint j = (pair & 255u) - lane * 8u;
            if (j < 8u) {
                out[j >> 1] += ((pair >> 8) - 125u) << (7u + (j & 1u) * 16u);
                mask &= ~(1u << (4u * j));
            }
        } while (mask && k < 256u); // At most one escape per BF16 in a tile.
    }
    return out;
}

#endif // __METAL_VERSION__

#endif // SF_COMMON_H
