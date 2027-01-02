// ============================================================================
// kernels/sf_qsa_attn.metal — 10-Layer QSA Sparse Attention + MTP Full Attention
//
// Target Architecture: Apple M3 Ultra (`applegpu_g15d`, Metal Shading Language 4.1)
// Ground-Truth Spec:   docs/qwen4_spec.md Section 7 & Section 3.1
//
// Paged KV & Indexer Pool Layouts (matching `SfGpuStatePoolLayout` in `include/sf_state.hpp`):
//   - `k_pool`:       BF16  [total_kv_pages, num_qsa_layers, 64, 2, 256]
//   - `v_pool`:       BF16  [total_kv_pages, num_qsa_layers, 64, 2, 256]
//   - `idx_raw_pool`: BF16  [total_kv_pages, num_qsa_layers, 64, 128]
//   - `idx_blk_pool`: BF16  [total_kv_pages, num_qsa_layers, 16, 128] (4:1 compressed blocks)
//   - `page_table`:   int32 [max_slots, page_table_stride]
//
// Shared `uint4 pool_cfg` Parameter (`16` bytes, passed via `setBytes:`):
//   - `pool_cfg.x`: `num_qsa_layers`    (e.g. 11 = 10 backbone + 1 MTP, matching SfGpuStatePoolLayout)
//   - `pool_cfg.y`: `page_table_stride` (`max_pages_per_slot`, e.g. 4096)
//   - `pool_cfg.z`:
//       * in `sf_qsa_prep_kv_idx`:  `in_fused_stride` (0 = separate [8192],[512],[512],[640] buffers;
//                                    9856 = fused [M, 9856] buffer with sub-buffer offsets!)
//       * in `sf_qsa_attn_decode_tree` & `sf_qsa_attn_split_reduce`: `num_splits` (1 = single-pass
//                                    direct BF16 gated output; >1 = Split-KV parallel FlashDecoding!)
//       * in `sf_qsa_commit_tree`:  `acc_stride` (0 -> defaults to 64)
//   - `pool_cfg.w`: `flags` bitmask:
//       * bit 0 (1u): if set, pool axis order is `[num_qsa_layers, total_kv_pages, ...]`;
//                     default 0 = `[total_kv_pages, num_qsa_layers, ...]` per `include/sf_state.hpp`.
//       * bit 1 (2u): `has_selected_blocks` (1 when `sf_qsa_select_blocks` output is bound for
//                     queries with `completed_blocks > 512`, i.e. `seq_pos >= 2051`).
//       * bit 2 (4u): skip QSA indexer processing in `sf_qsa_prep_kv_idx` if 1 (default 0 = run indexer).
//
// ============================================================================
// EXACT KERNEL SIGNATURES & BUFFER BINDINGS FOR `@runtime-engine`:
//
// 1) `sf_qsa_prep_kv_idx`
//    Unpacks `q_gate_raw [M, 8192]` -> `Q [M, 16, 256]` + `Q_gate [M, 4096]`; applies 0-centered
//    `q_norm [256]` & `k_norm [256]`; applies exact 64-dim NeoX half-split `(i, i+32)` partial
//    RoPE (`dims 0..63` rotated, `64..255` untouched, `theta=1e7`); writes `K, V` into paged KV
//    pool (at `base_pos + local_tree_idx` when `tree_mask != 0` so sibling tree branches never
//    collide!); applies 0-centered `idx_q_norm [128]` + 64-dim RoPE to `Q_idx [M, 4, 128]`; stores
//    raw `K_idx [128]`, and whenever a 4-token block `[4*b..4*b+3]` completes, computes FP32 mean
//    -> BF16 -> 0-centered `idx_k_norm [128]` -> 64-dim NeoX RoPE at `pos = 4*b` -> `idx_blk_pool`!
//      Grid:        threadgroups = (23, M, 1), threads_per_threadgroup = (128, 1, 1)
//                   (gid.x: 0..15 -> Q+Gate heads 0..15; 16..17 -> K+V heads 0..1;
//                           18..21 -> Q_idx heads 0..3; 22 -> K_idx raw + 4-tok block summary!)
//      [[buffer(0)]]  const device bfloat*         q_gate_raw    [M, 8192 or in_fused_stride]
//      [[buffer(1)]]  const device bfloat*         k_raw         [M, 512  or in_fused_stride]
//      [[buffer(2)]]  const device bfloat*         v_raw         [M, 512  or in_fused_stride]
//      [[buffer(3)]]  const device bfloat*         idx_qk_raw    [M, 640  or in_fused_stride]
//      [[buffer(4)]]  const device bfloat*         q_norm_w      [256] BF16 (0-centered)
//      [[buffer(5)]]  const device bfloat*         k_norm_w      [256] BF16 (0-centered)
//      [[buffer(6)]]  const device bfloat*         idx_q_norm_w  [128] BF16 (0-centered)
//      [[buffer(7)]]  const device bfloat*         idx_k_norm_w  [128] BF16 (0-centered)
//      [[buffer(8)]]  const device SfTokenRowMeta* row_meta      [M]
//      [[buffer(9)]]  const device int32_t*        page_table    [max_slots, page_table_stride]
//      [[buffer(10)]] device bfloat*               q_out         [M, 16, 256]
//      [[buffer(11)]] device bfloat*               q_gate_out    [M, 4096]
//      [[buffer(12)]] device bfloat*               q_idx_out     [M, 4, 128]
//      [[buffer(13)]] device bfloat*               k_pool        [total_pages, qsa_layers, 64, 2, 256]
//      [[buffer(14)]] device bfloat*               v_pool        [total_pages, qsa_layers, 64, 2, 256]
//      [[buffer(15)]] device bfloat*               idx_raw_pool  [total_pages, qsa_layers, 64, 128]
//      [[buffer(16)]] device bfloat*               idx_blk_pool  [total_pages, qsa_layers, 16, 128]
//      [[buffer(17)]] constant SfQsaParams&        params
//      [[buffer(18)]] constant uint4&              pool_cfg
//
// 2) `sf_qsa_select_blocks`
//    QSA Top-512 Block Indexer (launch ONLY when `max_seq_len > 2051`!).
//    Scores all completed 4-token blocks `b < completed_blocks` in FP32:
//      `score(b) = sum_{h=0..3} max(0.0f, dot(Q_idx[m,h], K_blk[b])) * params.idx_scale`
//    Selects exact top-512 blocks (ascending block_id tie-break) via streaming bitonic merge in
//    SRAM (0 DRAM scratch!) and outputs ascending-sorted `selected_blocks [M, 512]`!
//      Grid:        threadgroups = (M, 1, 1), threads_per_threadgroup = (512, 1, 1)
//      [[buffer(0)]]  const device bfloat*         q_idx_in        [M, 4, 128]
//      [[buffer(1)]]  const device bfloat*         idx_blk_pool    [total_pages, qsa_layers, 16, 128]
//      [[buffer(2)]]  const device SfTokenRowMeta* row_meta        [M]
//      [[buffer(3)]]  const device int32_t*        page_table      [max_slots, page_table_stride]
//      [[buffer(4)]]  device int32_t*              selected_blocks [M, 512]
//      [[buffer(5)]]  constant SfQsaParams&        params
//      [[buffer(6)]]  constant uint4&              pool_cfg
//
// 3) `sf_qsa_attn_decode_tree` (& `sf_qsa_attn_split_reduce` when `num_splits > 1`)
//    8:1 GQA (`16 Q : 2 KV`, `D=256`, `scale=0.0625f`) grouping all 8 Q heads per KV head into
//    one 256-thread TG (8x KV bandwidth savings!), supporting paged KV, dense causal (`<= 2051`),
//    QSA top-512 sparse blocks + incomplete tail (`> 2051`), 64-bit intra-step tree ancestor mask
//    (`tree_mask_lo/hi`), single-pass (`pool_cfg.z <= 1`) AND Split-KV FlashDecoding (`pool_cfg.z > 1`),
//    and fused output gate `bfloat(sdpa_out * sf_sigmoid(float(Q_gate)))` -> `[M, 4096]`!
//      Grid:        threadgroups = (2, M, max(1u, num_splits)), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device bfloat*         q_in            [M, 16, 256]
//      [[buffer(1)]]  const device bfloat*         q_gate_in       [M, 4096]
//      [[buffer(2)]]  const device bfloat*         k_pool          [total_pages, qsa_layers, 64, 2, 256]
//      [[buffer(3)]]  const device bfloat*         v_pool          [total_pages, qsa_layers, 64, 2, 256]
//      [[buffer(4)]]  const device SfTokenRowMeta* row_meta        [M]
//      [[buffer(5)]]  const device int32_t*        page_table      [max_slots, page_table_stride]
//      [[buffer(6)]]  const device int32_t*        selected_blocks [M, 512] (may alias dummy when <=2051)
//      [[buffer(7)]]  device bfloat*               out             [M, 4096] (written when num_splits <= 1)
//      [[buffer(8)]]  device float*                split_acc       [M, 16, num_splits, 256] (when > 1)
//      [[buffer(9)]]  device float2*               split_lse       [M, 16, num_splits]      (when > 1)
//      [[buffer(10)]] constant SfQsaParams&        params
//      [[buffer(11)]] constant uint4&              pool_cfg
//
//    `sf_qsa_attn_split_reduce` (launched ONLY when `num_splits = pool_cfg.z > 1`):
//      Grid:        threadgroups = (16, M, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device float*          split_acc       [M, 16, num_splits, 256]
//      [[buffer(1)]]  const device float2*         split_lse       [M, 16, num_splits]
//      [[buffer(2)]]  const device bfloat*         q_gate_in       [M, 4096]
//      [[buffer(3)]]  device bfloat*               out             [M, 4096]
//      [[buffer(4)]]  constant SfQsaParams&        params
//      [[buffer(5)]]  constant uint4&              pool_cfg
//
// 4) `sf_qsa_attn_prefill`
//    Hardware `simdgroup_matrix<bfloat, 8, 8>` -> `float` Tiled FlashAttention for prefill
//    (8 GQA Q heads x D=256 sharing BK=16 paged KV tiles in SRAM, in-register `sf_g15d_row`
//    online-softmax rescaling, supporting both `<= 2051` dense causal and `> 2051` QSA top-512
//    sparse blocks + incomplete tail, plus fused sigmoid output gate -> `[M, 4096]`!).
//      Grid:        threadgroups = (2, ceil(M / 4), 1), threads_per_threadgroup = (128, 1, 1)
//      [[buffer(0)]]  const device bfloat*         q_in            [M, 16, 256]
//      [[buffer(1)]]  const device bfloat*         q_gate_in       [M, 4096]
//      [[buffer(2)]]  const device bfloat*         k_pool          [total_pages, qsa_layers, 64, 2, 256]
//      [[buffer(3)]]  const device bfloat*         v_pool          [total_pages, qsa_layers, 64, 2, 256]
//      [[buffer(4)]]  const device SfTokenRowMeta* row_meta        [M]
//      [[buffer(5)]]  const device int32_t*        page_table      [max_slots, page_table_stride]
//      [[buffer(6)]]  const device int32_t*        selected_blocks [M, 512] (may alias dummy when <=2051)
//      [[buffer(7)]]  device bfloat*               out             [M, 4096]
//      [[buffer(8)]]  constant SfQsaParams&        params
//      [[buffer(9)]]  constant uint4&              pool_cfg
//
// 5) `sf_qsa_commit_tree` (Optional < 1 us post-verify KV compactor ONLY needed when a
//    non-primary secondary branch in a multi-branch speculative tree is accepted!)
//      Grid:        threadgroups = (num_seqs, 1, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device int32_t*        active_slots    [num_seqs]
//      [[buffer(1)]]  const device int32_t*        base_positions  [num_seqs]
//      [[buffer(2)]]  const device int32_t*        accepted_local  [num_seqs, acc_stride]
//      [[buffer(3)]]  const device int32_t*        accepted_cnts   [num_seqs]
//      [[buffer(4)]]  const device int32_t*        page_table      [max_slots, page_table_stride]
//      [[buffer(5)]]  const device bfloat*         idx_k_norm_w    [128] BF16 (0-centered)
//      [[buffer(6)]]  device bfloat*               k_pool
//      [[buffer(7)]]  device bfloat*               v_pool
//      [[buffer(8)]]  device bfloat*               idx_raw_pool
//      [[buffer(9)]]  device bfloat*               idx_blk_pool
//      [[buffer(10)]] constant SfQsaParams&        params
//      [[buffer(11)]] constant uint4&              pool_cfg
// ============================================================================

#include "sf_common.h"

// Exact FP64-rounded IEEE-754 FP32 inv_freq = 10000000.0^(-2*i / 64) for i = 0..31
// Prevents fast-math pow() frequency drift at 61k..262k context lengths!
constant float kQsaRopeInvFreq64_1e7[32] = {
    0x1.0000000000000p+0f,  0x1.3566562253c7ep-1f,  0x1.75f034d79e965p-2f,  0x1.c3f06b4e265cep-3f,
    0x1.111aedafb9a9dp-3f,  0x1.4a12ad8379eb8p-4f,  0x1.8eec7def5d56cp-5f,  0x1.e222ec75094e2p-6f,
    0x1.235a71c5ee5ccp-6f,  0x1.6020a364b1284p-7f,  0x1.a99428b3d26b3p-8f,  0x1.012cfaad0da13p-8f,
    0x1.36d219065ac0cp-9f,  0x1.77a7d87ee61b0p-10f, 0x1.c603c39630446p-11f, 0x1.125c04ab2d71fp-11f,
    0x1.4b96be9c2da2cp-12f, 0x1.90c181b38fe22p-13f, 0x1.e459c57e28a47p-14f, 0x1.24b0fd0e890d4p-14f,
    0x1.61bea2721385fp-15f, 0x1.ab88830de4ad5p-16f, 0x1.025b57369650bp-16f, 0x1.383f8796f72a9p-17f,
    0x1.7961810874a9fp-18f, 0x1.c8198c91f9fccp-19f, 0x1.139e9527f964ep-19f, 0x1.4d1c97f4e952fp-20f,
    0x1.9298ace36f12ep-21f, 0x1.e69338f8adcd3p-22f, 0x1.26091b11c8665p-22f, 0x1.635e883bbc816p-23f,
};

SF_INLINE void sf_qsa_rope64_pair(thread float& x_lo, thread float& x_hi, uint pair_idx, int32_t pos, float theta) {
    if (abs(theta - 10000000.0f) < 1.0f) {
        const float angle = float(pos) * kQsaRopeInvFreq64_1e7[pair_idx];
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const float lo = x_lo;
        const float hi = x_hi;
        x_lo = fma(lo, c, -hi * s);
        x_hi = fma(hi, c,  lo * s);
    } else {
        sf_rope_neox_pair(x_lo, x_hi, pair_idx, 64u, pos, theta);
    }
}

SF_INLINE uint sf_qsa_highest_bit(uint lo, uint hi) {
    return (hi != 0u) ? (63u - clz(hi)) : (31u - clz(lo));
}

SF_INLINE bool sf_qsa_test_tree_bit(uint lo, uint hi, uint bit_idx) {
    return (bit_idx < 32u) ? (((lo >> bit_idx) & 1u) != 0u)
                           : (((hi >> (bit_idx - 32u)) & 1u) != 0u);
}

SF_INLINE bool sf_qsa_is_linear_mask(uint lo, uint hi, uint local_idx) {
    if (local_idx < 31u) {
        return (hi == 0u) && (lo == ((1u << (local_idx + 1u)) - 1u));
    } else if (local_idx == 31u) {
        return (hi == 0u) && (lo == 0xFFFFFFFFu);
    } else if (local_idx < 63u) {
        return (lo == 0xFFFFFFFFu) && (hi == ((1u << (local_idx - 31u)) - 1u));
    } else {
        return (lo == 0xFFFFFFFFu) && (hi == 0xFFFFFFFFu);
    }
}

// Paged pool offset calculators supporting default `[page, layer, ...]` (`include/sf_state.hpp`)
// and optional `[layer, page, ...]` (`pool_cfg.w & 1u`)
SF_INLINE ulong sf_qsa_kv_offset(
    uint phys_page, uint layer_ord, uint tok_in_page, uint kvh,
    uint num_layers, uint page_tokens, uint total_pages_if_layer_major, uint flags
) {
    const ulong page_slot = ((flags & 1u) != 0u)
        ? (ulong(layer_ord) * ulong(total_pages_if_layer_major) + ulong(phys_page))
        : (ulong(phys_page) * ulong(num_layers) + ulong(layer_ord));
    return ((page_slot * ulong(page_tokens) + ulong(tok_in_page)) * 2ul + ulong(kvh)) * 256ul;
}

SF_INLINE ulong sf_qsa_idx_raw_offset(
    uint phys_page, uint layer_ord, uint tok_in_page,
    uint num_layers, uint page_tokens
) {
    return ((ulong(phys_page) * ulong(num_layers) + ulong(layer_ord)) * ulong(page_tokens) + ulong(tok_in_page)) * 128ul;
}

SF_INLINE ulong sf_qsa_idx_blk_offset(
    uint phys_page, uint layer_ord, uint blk_in_page,
    uint num_layers, uint blks_per_page
) {
    return ((ulong(phys_page) * ulong(num_layers) + ulong(layer_ord)) * ulong(blks_per_page) + ulong(blk_in_page)) * 128ul;
}

// Resolve `(base_pos, cache_pos, is_branch_node)` for row `m`
SF_INLINE void sf_qsa_resolve_row_pos(
    const device SfTokenRowMeta* row_meta,
    uint m,
    thread int32_t& out_base_pos,
    thread int32_t& out_cache_pos,
    thread bool& out_is_branch
) {
    const SfTokenRowMeta meta = row_meta[m];
    const uint lo = meta.tree_mask_lo;
    const uint hi = meta.tree_mask_hi;
    if (lo == 0u && hi == 0u) {
        out_base_pos  = meta.seq_pos;
        out_cache_pos = meta.seq_pos;
        out_is_branch = false;
        return;
    }
    const uint local_idx = sf_qsa_highest_bit(lo, hi);
    int cur = int(m);
    int guard = 0;
    while (row_meta[cur].parent_row >= 0 && guard < 64) {
        cur = row_meta[cur].parent_row;
        ++guard;
    }
    const int32_t base_pos = row_meta[cur].seq_pos;
    const int32_t cache_pos = base_pos + int32_t(local_idx);
    const bool linear = (cache_pos == meta.seq_pos) && sf_qsa_is_linear_mask(lo, hi, local_idx);
    out_base_pos  = base_pos;
    out_cache_pos = cache_pos;
    out_is_branch = !linear;
}

// ============================================================================
// 1. `sf_qsa_prep_kv_idx`: Unpack Q+Gate, 0-Centered Norms, 64-Dim NeoX RoPE,
//    Paged KV Write & 4:1 QSA Block Indexer Cache Write
//    Grid: (23, M, 1) threadgroups of (128, 1, 1) threads
// ============================================================================
kernel void sf_qsa_prep_kv_idx(
    const device bfloat*         q_gate_raw   [[buffer(0)]],
    const device bfloat*         k_raw        [[buffer(1)]],
    const device bfloat*         v_raw        [[buffer(2)]],
    const device bfloat*         idx_qk_raw   [[buffer(3)]],
    const device bfloat*         q_norm_w     [[buffer(4)]],
    const device bfloat*         k_norm_w     [[buffer(5)]],
    const device bfloat*         idx_q_norm_w [[buffer(6)]],
    const device bfloat*         idx_k_norm_w [[buffer(7)]],
    const device SfTokenRowMeta* row_meta     [[buffer(8)]],
    const device int32_t*        page_table   [[buffer(9)]],
    device bfloat*               q_out        [[buffer(10)]],
    device bfloat*               q_gate_out   [[buffer(11)]],
    device bfloat*               q_idx_out    [[buffer(12)]],
    device bfloat*               k_pool       [[buffer(13)]],
    device bfloat*               v_pool       [[buffer(14)]],
    device bfloat*               idx_raw_pool [[buffer(15)]],
    device bfloat*               idx_blk_pool [[buffer(16)]],
    constant SfQsaParams&        params       [[buffer(17)]],
    constant uint4&              pool_cfg     [[buffer(18)]],
    uint3                        tg_pos       [[threadgroup_position_in_grid]],
    uint                         tid          [[thread_index_in_threadgroup]],
    uint                         simd_gid     [[simdgroup_index_in_threadgroup]],
    uint                         simd_lid     [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sq[4];
    threadgroup float tg_buf[256];

    const uint unit = tg_pos.x; // 0..22
    const uint m    = tg_pos.y; // 0..M-1
    if (unit >= 23u || m >= params.M || tid >= 128u) return;

    const SfTokenRowMeta meta = row_meta[m];
    const uint num_layers  = max(1u, pool_cfg.x);
    const uint pt_stride   = pool_cfg.y;
    const uint fused_ld    = pool_cfg.z;
    const uint cfg_flags   = pool_cfg.w;
    const uint page_tokens = max(1u, params.page_tokens);
    const uint blks_per_pg = page_tokens >> 2;

    if (unit < 16u) {
        // --------------------------------------------------------------------
        // Unit 0..15: Q head `qh = unit` (dim 256) + Q_gate (dim 256)
        // `q_gate_raw` row layout: [16, 512] -> head `qh` has Q at [0..255], Gate at [256..511]
        // --------------------------------------------------------------------
        const uint qh = unit;
        const ulong ld_qg = (fused_ld > 0u) ? ulong(fused_ld) : 8192ul;
        const device bfloat* src = q_gate_raw + ulong(m) * ld_qg + ulong(qh) * 512ul;

        // Unpack Q_gate [256] directly
        q_gate_out[(ulong(m) * 16ul + ulong(qh)) * 256ul + ulong(tid)]        = src[256u + tid];
        q_gate_out[(ulong(m) * 16ul + ulong(qh)) * 256ul + ulong(tid + 128u)] = src[384u + tid];

        // Load Q [256] (2 elements per thread) & apply 0-centered RMSNorm
        const float x0 = float(src[tid]);
        const float x1 = float(src[tid + 128u]);
        const float sg_sq = simd_sum(fma(x0, x0, x1 * x1));
        if (simd_lid == 0u) tg_sq[simd_gid] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 256.0f) + params.eps);
        tg_buf[tid]        = float(sf_apply_rmsnorm_zero_centered(bfloat(x0), q_norm_w[tid],        inv_rms));
        tg_buf[tid + 128u] = float(sf_apply_rmsnorm_zero_centered(bfloat(x1), q_norm_w[tid + 128u], inv_rms));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Partial 64-dim NeoX half-split RoPE on pairs (i, i+32) for i = 0..31; dims 64..255 untouched!
        device bfloat* dst = q_out + (ulong(m) * 16ul + ulong(qh)) * 256ul;
        if (tid < 32u) {
            float lo = tg_buf[tid];
            float hi = tg_buf[tid + 32u];
            sf_qsa_rope64_pair(lo, hi, tid, meta.seq_pos, params.rope_theta);
            dst[tid]       = bfloat(lo);
            dst[tid + 32u] = bfloat(hi);
        }
        if (tid >= 64u) {
            dst[tid] = bfloat(tg_buf[tid]);
        }
        dst[tid + 128u] = bfloat(tg_buf[tid + 128u]);
        return;
    }

    if (unit < 18u) {
        // --------------------------------------------------------------------
        // Unit 16..17: KV head `kvh = unit - 16` (0..1) -> 0-centered k_norm + 64-dim RoPE + Paged Write
        // Respects `meta.flags & 1u` (`write_kv`); note if `meta.flags == 0` default write is enabled
        // unless bit 31 (`0x80000000u` = skip_kv_write) is set, so callers leaving flags=0 or flags=1 both work!
        // --------------------------------------------------------------------
        if ((meta.flags & 0x80000000u) != 0u) return;
        const uint kvh = unit - 16u;
        const ulong ld_kv = (fused_ld > 0u) ? ulong(fused_ld) : 512ul;
        const device bfloat* ks = k_raw + ulong(m) * ld_kv + ulong(kvh) * 256ul;
        const device bfloat* vs = v_raw + ulong(m) * ld_kv + ulong(kvh) * 256ul;

        int32_t base_pos = 0, cache_pos = 0;
        bool is_branch = false;
        sf_qsa_resolve_row_pos(row_meta, m, base_pos, cache_pos, is_branch);
        (void)base_pos;
        (void)is_branch;
        if (cache_pos < 0) return;

        const uint log_page    = uint(cache_pos) / page_tokens;
        const uint tok_in_page = uint(cache_pos) % page_tokens;
        const int32_t phys_pg  = page_table[ulong(uint(meta.slot_id)) * ulong(pt_stride) + ulong(log_page)];
        if (phys_pg < 0) return;

        const ulong kv_off = sf_qsa_kv_offset(
            uint(phys_pg), params.layer_ord, tok_in_page, kvh, num_layers, page_tokens, 0u, cfg_flags);
        device bfloat* kd = k_pool + kv_off;
        device bfloat* vd = v_pool + kv_off;

        // Write V [256] directly
        vd[tid]        = vs[tid];
        vd[tid + 128u] = vs[tid + 128u];

        // 0-centered k_norm [256] + 64-dim NeoX RoPE at true `meta.seq_pos`!
        const float x0 = float(ks[tid]);
        const float x1 = float(ks[tid + 128u]);
        const float sg_sq = simd_sum(fma(x0, x0, x1 * x1));
        if (simd_lid == 0u) tg_sq[simd_gid] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 256.0f) + params.eps);
        tg_buf[tid]        = float(sf_apply_rmsnorm_zero_centered(bfloat(x0), k_norm_w[tid],        inv_rms));
        tg_buf[tid + 128u] = float(sf_apply_rmsnorm_zero_centered(bfloat(x1), k_norm_w[tid + 128u], inv_rms));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 32u) {
            float lo = tg_buf[tid];
            float hi = tg_buf[tid + 32u];
            sf_qsa_rope64_pair(lo, hi, tid, meta.seq_pos, params.rope_theta);
            kd[tid]       = bfloat(lo);
            kd[tid + 32u] = bfloat(hi);
        }
        if (tid >= 64u) {
            kd[tid] = bfloat(tg_buf[tid]);
        }
        kd[tid + 128u] = bfloat(tg_buf[tid + 128u]);
        return;
    }

    if ((cfg_flags & 4u) != 0u) return; // Optional skip-indexer flag

    const ulong ld_idx = (fused_ld > 0u) ? ulong(fused_ld) : 640ul;
    if (unit < 22u) {
        // --------------------------------------------------------------------
        // Unit 18..21: Indexer Query Head `ih = unit - 18` (0..3, dim 128)
        // 0-centered `idx_q_norm [128]` + 64-dim NeoX half-split RoPE at `meta.seq_pos`
        // --------------------------------------------------------------------
        const uint ih = unit - 18u;
        const float x = float(idx_qk_raw[ulong(m) * ld_idx + ulong(ih) * 128ul + ulong(tid)]);
        const float sg_sq = simd_sum(x * x);
        if (simd_lid == 0u) tg_sq[simd_gid] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 128.0f) + params.eps);
        tg_buf[tid] = float(sf_apply_rmsnorm_zero_centered(bfloat(x), idx_q_norm_w[tid], inv_rms));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* dst = q_idx_out + (ulong(m) * 4ul + ulong(ih)) * 128ul;
        if (tid < 32u) {
            float lo = tg_buf[tid];
            float hi = tg_buf[tid + 32u];
            sf_qsa_rope64_pair(lo, hi, tid, meta.seq_pos, params.rope_theta);
            dst[tid]       = bfloat(lo);
            dst[tid + 32u] = bfloat(hi);
        } else if (tid >= 64u) {
            dst[tid] = bfloat(tg_buf[tid]);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Unit 22: Indexer Raw Key [128] (`idx_qk_raw[m, 512..639]`) + Race-Free
    // 4-Token Block Summarizer (`FP32 mean -> BF16 -> 0-ctr idx_k_norm -> RoPE64(4*b)`)
    // ------------------------------------------------------------------------
    if ((meta.flags & 0x80000000u) != 0u) return;

    int32_t base_pos = 0, cache_pos = 0;
    bool is_branch = false;
    sf_qsa_resolve_row_pos(row_meta, m, base_pos, cache_pos, is_branch);
    (void)base_pos;
    if (cache_pos < 0) return;

    const uint log_page    = uint(cache_pos) / page_tokens;
    const uint tok_in_page = uint(cache_pos) % page_tokens;
    const int32_t phys_pg  = page_table[ulong(uint(meta.slot_id)) * ulong(pt_stride) + ulong(log_page)];
    if (phys_pg < 0) return;

    const bfloat k3_bf = idx_qk_raw[ulong(m) * ld_idx + 512ul + ulong(tid)];
    idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page, num_layers, page_tokens) + tid] = k3_bf;

    // Summarize completed 4-token block `[4*b .. 4*b+3]` when non-branching & `(seq_pos & 3) == 3`.
    // Note: since `page_tokens = 64` is divisible by 4, all 4 tokens `4*b..4*b+3` reside in `phys_pg`!
    // To avoid ANY cross-threadgroup write race within the current batch, tokens from the current
    // batch are read directly from read-only `idx_qk_raw`, while prior-step tokens come from `idx_raw_pool`!
    if (!is_branch && ((uint(meta.seq_pos) & 3u) == 3u)) {
        const uint blk_id      = uint(meta.seq_pos) >> 2;
        const uint blk_in_page = blk_id % blks_per_pg;

        bfloat k2_bf, k1_bf, k0_bf;
        const bool contig_prefill = (meta.tree_mask_lo == 0u && meta.tree_mask_hi == 0u && meta.parent_row < 0
                                     && m > 0u && row_meta[m - 1u].slot_id == meta.slot_id
                                     && row_meta[m - 1u].seq_pos + 1 == meta.seq_pos);
        if (contig_prefill) {
            k2_bf = (m >= 1u && row_meta[m - 1u].slot_id == meta.slot_id)
                ? idx_qk_raw[ulong(m - 1u) * ld_idx + 512ul + ulong(tid)]
                : idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 1u, num_layers, page_tokens) + tid];
            k1_bf = (m >= 2u && row_meta[m - 2u].slot_id == meta.slot_id)
                ? idx_qk_raw[ulong(m - 2u) * ld_idx + 512ul + ulong(tid)]
                : idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 2u, num_layers, page_tokens) + tid];
            k0_bf = (m >= 3u && row_meta[m - 3u].slot_id == meta.slot_id)
                ? idx_qk_raw[ulong(m - 3u) * ld_idx + 512ul + ulong(tid)]
                : idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 3u, num_layers, page_tokens) + tid];
        } else {
            const int p1 = meta.parent_row;
            if (p1 >= 0) {
                k2_bf = idx_qk_raw[ulong(uint(p1)) * ld_idx + 512ul + ulong(tid)];
                const int p2 = row_meta[p1].parent_row;
                if (p2 >= 0) {
                    k1_bf = idx_qk_raw[ulong(uint(p2)) * ld_idx + 512ul + ulong(tid)];
                    const int p3 = row_meta[p2].parent_row;
                    if (p3 >= 0) {
                        k0_bf = idx_qk_raw[ulong(uint(p3)) * ld_idx + 512ul + ulong(tid)];
                    } else {
                        k0_bf = idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 3u, num_layers, page_tokens) + tid];
                    }
                } else {
                    k1_bf = idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 2u, num_layers, page_tokens) + tid];
                    k0_bf = idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 3u, num_layers, page_tokens) + tid];
                }
            } else {
                k2_bf = idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 1u, num_layers, page_tokens) + tid];
                k1_bf = idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 2u, num_layers, page_tokens) + tid];
                k0_bf = idx_raw_pool[sf_qsa_idx_raw_offset(uint(phys_pg), params.layer_ord, tok_in_page - 3u, num_layers, page_tokens) + tid];
            }
        }

        // Exact docs/qwen4_spec.md Sec 7.3: bf16(mean_fp32) -> 0-centered idx_k_norm -> RoPE64(pos = 4*b)
        const bfloat mean_bf = bfloat(0.25f * (float(k0_bf) + float(k1_bf) + float(k2_bf) + float(k3_bf)));
        const float  mf      = float(mean_bf);
        const float  sg_sq   = simd_sum(mf * mf);
        if (simd_lid == 0u) tg_sq[simd_gid] = sg_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 128.0f) + params.eps);
        tg_buf[tid] = float(sf_apply_rmsnorm_zero_centered(mean_bf, idx_k_norm_w[tid], inv_rms));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* blk_dst = idx_blk_pool + sf_qsa_idx_blk_offset(
            uint(phys_pg), params.layer_ord, blk_in_page, num_layers, blks_per_pg);
        const int32_t blk_pos = int32_t(blk_id * 4u);
        if (tid < 32u) {
            float lo = tg_buf[tid];
            float hi = tg_buf[tid + 32u];
            sf_qsa_rope64_pair(lo, hi, tid, blk_pos, params.rope_theta);
            blk_dst[tid]       = bfloat(lo);
            blk_dst[tid + 32u] = bfloat(hi);
        } else if (tid >= 64u) {
            blk_dst[tid] = bfloat(tg_buf[tid]);
        }
    }
}

// ============================================================================
// 2. `sf_qsa_select_blocks`: Exact QSA Top-512 Block Indexer
//    Grid: (M, 1, 1) threadgroups of (512, 1, 1) threads
//    16 SIMD-groups evaluate 16 blocks (= 1 full 64-token KV page!) per step,
//    maintain exact top-512 via streaming bitonic merge (ascending ID tie-break),
//    and output ascending-sorted block indices `selected_blocks [M, 512]`.
// ============================================================================
SF_INLINE bool sf_qsa_better(float sa, int32_t ia, float sb, int32_t ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

// Each lane owns one candidate. Only exchanges across SIMD groups need
// threadgroup storage. Alternate between two banks so that the next
// exchange can start as soon as this lane has read its partner.
SF_INLINE void sf_qsa_merge(
    thread float& score, thread int32_t& id, uint tid, uint first_stride, bool descending,
    threadgroup float* scratch_scores, threadgroup int32_t* scratch_ids, thread uint& bank
) {
    for (uint j = first_stride; j > 0u; j >>= 1u) {
        float other;
        int32_t other_id;
        if (j >= 32u) {
            const uint i = bank + tid;
            scratch_scores[i] = score;
            scratch_ids[i] = id;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            other = scratch_scores[i ^ j];
            other_id = scratch_ids[i ^ j];
            bank ^= 512u;
        } else {
            other = simd_shuffle_xor(score, j);
            other_id = simd_shuffle_xor(id, j);
        }
        const bool keep_better = ((tid & j) == 0u) == descending;
        if (sf_qsa_better(other, other_id, score, id) == keep_better) {
            score = other;
            id = other_id;
        }
    }
}

SF_INLINE void sf_qsa_sort512(
    thread float& score, thread int32_t& id, uint tid, bool descending,
    threadgroup float* scratch_scores, threadgroup int32_t* scratch_ids, thread uint& bank
) {
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        sf_qsa_merge(score, id, tid, k >> 1u, ((tid & k) == 0u) == descending,
                     scratch_scores, scratch_ids, bank);
    }
}

kernel void sf_qsa_select_blocks(
    const device bfloat*         q_idx_in        [[buffer(0)]],
    const device bfloat*         idx_blk_pool    [[buffer(1)]],
    const device SfTokenRowMeta* row_meta        [[buffer(2)]],
    const device int32_t*        page_table      [[buffer(3)]],
    device int32_t*              selected_blocks [[buffer(4)]],
    constant SfQsaParams&        params          [[buffer(5)]],
    constant uint4&              pool_cfg        [[buffer(6)]],
    uint3                        tg_pos          [[threadgroup_position_in_grid]],
    uint                         tid             [[thread_index_in_threadgroup]],
    uint                         simd_gid        [[simdgroup_index_in_threadgroup]],
    uint                         simd_lid        [[thread_index_in_simdgroup]]
) {
    threadgroup float   tg_s[1024];
    threadgroup int32_t tg_i[1024];

    const uint m = tg_pos.x;
    if (m >= params.M || tid >= 512u) return;

    int32_t base_pos = 0, cache_pos = 0;
    bool is_branch = false;
    sf_qsa_resolve_row_pos(row_meta, m, base_pos, cache_pos, is_branch);
    (void)cache_pos;

    const SfTokenRowMeta meta = row_meta[m];
    const int32_t query_end   = is_branch ? base_pos : (meta.seq_pos + 1);
    const uint completed_blks = (query_end > 0) ? (uint(query_end) >> 2) : 0u;
    const uint topk           = min(512u, max(1u, params.topk_blocks));

    // Short-context fast fill if row `m` in a mixed batch has `completed_blks <= topk`
    if (completed_blks <= topk) {
        if (tid < params.topk_blocks) {
            selected_blocks[ulong(m) * ulong(params.topk_blocks) + ulong(tid)] =
                (tid < completed_blks) ? int32_t(tid) : -1;
        }
        return;
    }

    const uint d0 = simd_lid * 4u;
    const device bfloat4* query = reinterpret_cast<const device bfloat4*>(q_idx_in + m * 512u + d0);
    const float4 q0 = float4(query[0]);
    const float4 q1 = float4(query[32]);
    const float4 q2 = float4(query[64]);
    const float4 q3 = float4(query[96]);

    const uint num_layers  = max(1u, pool_cfg.x);
    const uint pt_stride   = pool_cfg.y;
    const uint page_tokens = max(1u, params.page_tokens);
    const uint blks_per_pg = max(1u, page_tokens >> 2); // 16
    const device int32_t* slot_pt = page_table + ulong(uint(meta.slot_id)) * ulong(pt_stride);

    uint bank = 0u;
    float best = -INFINITY;
    int32_t winner = 0x7fffffff;
    for (uint blk_base = 0u; blk_base < completed_blks; blk_base += 512u) {
        // 16 groups score one page each round. Each group retains its
        // 32 scores across its 32 lanes without a shared-memory scatter.
        float score = -INFINITY;
        int32_t id = 0x7fffffff;
        for (uint sub = 0u; sub < 32u; ++sub) {
            const uint b = blk_base + sub * 16u + simd_gid;
            if (b >= completed_blks) break;
            const int32_t phys_pg = slot_pt[b / blks_per_pg];
            if (phys_pg < 0) continue;
            const device bfloat* kp = idx_blk_pool + sf_qsa_idx_blk_offset(
                uint(phys_pg), params.layer_ord, b % blks_per_pg, num_layers, blks_per_pg) + d0;
            const float4 kv = float4(*reinterpret_cast<const device bfloat4*>(kp));
            const float s0 = simd_sum(dot(q0, kv));
            const float s1 = simd_sum(dot(q1, kv));
            const float s2 = simd_sum(dot(q2, kv));
            const float s3 = simd_sum(dot(q3, kv));
            if (simd_lid == sub) {
                score = (max(0.0f, s0) + max(0.0f, s1) + max(0.0f, s2) + max(0.0f, s3)) * params.idx_scale;
                id = int32_t(b);
            }
        }

        // The running winners are sorted best-first. Sort the next
        // chunk worst-first, discard the bottom half pairwise, then
        // perform just the final merge of the surviving bitonic sequence.
        sf_qsa_sort512(score, id, tid, blk_base == 0u, tg_s, tg_i, bank);
        if (blk_base == 0u) {
            best = score;
            winner = id;
        } else {
            if (sf_qsa_better(score, id, best, winner)) {
                best = score;
                winner = id;
            }
            sf_qsa_merge(best, winner, tid, 256u, true, tg_s, tg_i, bank);
        }
    }

    // Equal scores make the tie-break key the only sort key. Preserve
    // the top-K cut before reordering the selected IDs for paged gathers.
    if (tid >= topk) winner = 0x7fffffff;
    best = 0.0f;
    sf_qsa_sort512(best, winner, tid, true, tg_s, tg_i, bank);
    if (tid < topk) {
        selected_blocks[ulong(m) * ulong(params.topk_blocks) + ulong(tid)] =
            (winner < int32_t(completed_blks)) ? winner : -1;
    }
}

// ============================================================================
// 3. `sf_qsa_attn_decode_tree` & `sf_qsa_attn_split_reduce`:
//    8:1 GQA FlashDecoding + Paged KV + QSA Top-512 + 64-Bit Tree Mask + Sigmoid Gate
//    Grid: (2, M, max(1, num_splits)) threadgroups of (256, 1, 1) threads
//    8 SIMD-groups/TG -> 1 SIMD-group per Q head sharing KV head `kvh`!
// ============================================================================
// A longer child must not change the partition or reduction of its root.
// pool_cfg.z remains the physical stride, even when this row uses fewer splits.
SF_INLINE uint sf_qsa_row_splits(uint4 cfg, int pos) {
    const uint stride = max(1u, cfg.z);
    if (!(cfg.w & 4u)) return stride;
    return min(stride, pos < 511 ? 1u : (pos < 1535 ? 4u : 8u));
}

kernel void sf_qsa_attn_decode_tree(
    const device bfloat*         q_in            [[buffer(0)]],
    const device bfloat*         q_gate_in       [[buffer(1)]],
    const device bfloat*         k_pool          [[buffer(2)]],
    const device bfloat*         v_pool          [[buffer(3)]],
    const device SfTokenRowMeta* row_meta        [[buffer(4)]],
    const device int32_t*        page_table      [[buffer(5)]],
    const device int32_t*        selected_blocks [[buffer(6)]],
    device bfloat*               out             [[buffer(7)]],
    device float*                split_acc       [[buffer(8)]],
    device float2*               split_lse       [[buffer(9)]],
    constant SfQsaParams&        params          [[buffer(10)]],
    constant uint4&              pool_cfg        [[buffer(11)]],
    uint3                        tg_pos          [[threadgroup_position_in_grid]],
    uint                         tid             [[thread_index_in_threadgroup]],
    uint                         simd_gid        [[simdgroup_index_in_threadgroup]],
    uint                         simd_lid        [[thread_index_in_simdgroup]]
) {
    // Threadgroup SRAM: BK=16 * 256 * 2B * 2 (K & V) + 16 ints = 16,448 B (16.1 KiB < 32 KiB!)
    threadgroup bfloat  tg_k[16 * 256];
    threadgroup bfloat  tg_v[16 * 256];
    threadgroup int32_t tg_kpos[16];

    const uint kvh        = tg_pos.x; // 0..1
    const uint m          = tg_pos.y; // 0..M-1
    const uint split_idx  = tg_pos.z; // 0..num_splits-1
    if (kvh >= 2u || m >= params.M || tid >= 256u) return;
    const uint num_splits = sf_qsa_row_splits(pool_cfg, row_meta[m].seq_pos);
    if (split_idx >= num_splits) return;

    const uint qh         = kvh * 8u + simd_gid; // 0..15 (1 SIMD-group per Q head!)
    const uint d_base     = simd_lid * 8u;       // 8 contiguous dims per lane (32 * 8 = 256)
    const uint num_layers = max(1u, pool_cfg.x);
    const uint pt_stride  = pool_cfg.y;
    const uint cfg_flags  = pool_cfg.w;
    const uint page_toks  = max(1u, params.page_tokens);

    // Preload Q[m, qh, d_base..+7] scaled by `params.attn_scale` (0.0625f) into registers
    const device bfloat* q_ptr = q_in + (ulong(m) * 16ul + ulong(qh)) * 256ul + ulong(d_base);
    float q_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        q_reg[i] = float(q_ptr[i]) * params.attn_scale;
    }

    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max    = -INFINITY;
    float l_sum    = 0.0f;

    const SfTokenRowMeta meta = row_meta[m];
    const device int32_t* slot_pt = page_table + ulong(uint(meta.slot_id)) * ulong(pt_stride);

    int32_t base_pos = 0, cache_pos = 0;
    bool is_branch = false;
    sf_qsa_resolve_row_pos(row_meta, m, base_pos, cache_pos, is_branch);
    (void)cache_pos;

    // Dense forks gather their causal path into the same logical positions as
    // a standalone decode. Adding ancestors to split zero changes FP32 order.
    const bool dense_path = (cfg_flags & 4u) && is_branch && meta.seq_pos < 2051;
    const uint hist_end = is_branch && !dense_path ? uint(max(0, base_pos)) : uint(max(0, meta.seq_pos + 1));
    const uint completed_blks = hist_end >> 2;
    const uint topk_blks      = max(1u, params.topk_blocks);
    const bool use_sparse     = ((cfg_flags & 2u) != 0u) && (completed_blks > topk_blks);

    // Total historical tokens to attend (either `hist_end` dense, or `topk_blks*4 + tail_len` sparse)
    const uint tail_start = completed_blks * 4u;
    const uint tail_len   = hist_end - tail_start;
    const uint total_hist = use_sparse ? (topk_blks * 4u + tail_len) : hist_end;

    // Partition `total_hist` across `num_splits` in multiples of 16
    const uint total_tiles = (total_hist + 15u) >> 4;
    const uint tiles_per_s = (total_tiles + num_splits - 1u) / num_splits;
    const uint tile_begin  = min(total_tiles, split_idx * tiles_per_s);
    const uint tile_end    = min(total_tiles, tile_begin + tiles_per_s);

    // Process historical KV tiles (`BK = 16` tokens per tile)
    for (uint t = tile_begin; t < tile_end; ++t) {
        const uint idx0 = t * 16u;
        if (tid < 16u) {
            const uint logical_tok = idx0 + tid;
            int32_t kpos = -1;
            if (logical_tok < total_hist) {
                if (!use_sparse) {
                    kpos = int32_t(logical_tok);
                    if (dense_path && kpos >= base_pos) {
                        // The engine caps neural trees at 16 rows. Select the
                        // ancestor at this depth, skipping unrelated siblings.
                        uint mask = meta.tree_mask_lo;
                        for (int j = base_pos; j < kpos; ++j) mask &= mask - 1u;
                        kpos = base_pos + int(ctz(mask));
                    }
                } else if (logical_tok < topk_blks * 4u) {
                    const uint bslot = logical_tok >> 2;
                    const uint boff  = logical_tok & 3u;
                    const int32_t blk = selected_blocks[ulong(m) * ulong(topk_blks) + ulong(bslot)];
                    if (blk >= 0 && uint(blk) < completed_blks) {
                        kpos = blk * 4 + int32_t(boff);
                    }
                } else {
                    kpos = int32_t(tail_start + (logical_tok - topk_blks * 4u));
                }
            }
            tg_kpos[tid] = kpos;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 256 threads cooperatively load `16 x 256 = 4096` BF16s (16 elements = 2 vec8s per thread)
        for (uint e = tid * 2u; e < 16u * 32u; e += 512u) {
            // Better direct mapping: 16 keys * 256 dims = 4096 elements -> 16 elements/thread
            (void)e;
            break;
        }
        const uint key_i = tid >> 4;        // 0..15 (16 threads per key!)
        const uint dim_i = (tid & 15u) * 16u; // 16 contiguous BF16s per thread!
        const int32_t kp = tg_kpos[key_i];
        if (kp >= 0) {
            const uint lpg = uint(kp) / page_toks;
            const uint tip = uint(kp) % page_toks;
            const int32_t ppg = slot_pt[lpg];
            const ulong kv_off = sf_qsa_kv_offset(
                uint(max(0, ppg)), params.layer_ord, tip, kvh, num_layers, page_toks, 0u, cfg_flags) + dim_i;
            for (uint u = 0u; u < 16u; ++u) {
                tg_k[key_i * 256u + dim_i + u] = (ppg >= 0) ? k_pool[kv_off + u] : bfloat(0.0f);
                tg_v[key_i * 256u + dim_i + u] = (ppg >= 0) ? v_pool[kv_off + u] : bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each of the 8 SIMD-groups scores & accumulates all valid keys in `0..15`
        for (uint c = 0u; c < 16u; ++c) {
            if (tg_kpos[c] < 0) continue;
            const threadgroup bfloat* kc = tg_k + c * 256u + d_base;
            float dot_part = 0.0f;
            for (uint i = 0u; i < 8u; ++i) {
                dot_part = fma(q_reg[i], float(kc[i]), dot_part);
            }
            const float score   = simd_sum(dot_part);
            const float new_max = max(m_max, score);
            const float factor  = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
            const float p_exp   = exp(score - new_max);
            m_max = new_max;
            l_sum = fma(l_sum, factor, p_exp);

            const threadgroup bfloat* vc = tg_v + c * 256u + d_base;
            for (uint i = 0u; i < 8u; ++i) {
                o_reg[i] = fma(o_reg[i], factor, p_exp * float(vc[i]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Intra-step branching tree ancestors (`is_branch == true`): handled by `split_idx == 0`
    if (is_branch && !dense_path && split_idx == 0u) {
        const uint lo = meta.tree_mask_lo;
        const uint hi = meta.tree_mask_hi;
        const uint max_local = sf_qsa_highest_bit(lo, hi);
        for (uint t_base = 0u; t_base <= max_local; t_base += 16u) {
            if (tid < 16u) {
                const uint lj = t_base + tid;
                tg_kpos[tid] = (lj <= max_local && sf_qsa_test_tree_bit(lo, hi, lj))
                               ? (base_pos + int32_t(lj))
                               : -1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint key_i = tid >> 4;
            const uint dim_i = (tid & 15u) * 16u;
            const int32_t kp = tg_kpos[key_i];
            if (kp >= 0) {
                const uint lpg = uint(kp) / page_toks;
                const uint tip = uint(kp) % page_toks;
                const int32_t ppg = slot_pt[lpg];
                const ulong kv_off = sf_qsa_kv_offset(
                    uint(max(0, ppg)), params.layer_ord, tip, kvh, num_layers, page_toks, 0u, cfg_flags) + dim_i;
                for (uint u = 0u; u < 16u; ++u) {
                    tg_k[key_i * 256u + dim_i + u] = (ppg >= 0) ? k_pool[kv_off + u] : bfloat(0.0f);
                    tg_v[key_i * 256u + dim_i + u] = (ppg >= 0) ? v_pool[kv_off + u] : bfloat(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint c = 0u; c < 16u; ++c) {
                if (tg_kpos[c] < 0) continue;
                const threadgroup bfloat* kc = tg_k + c * 256u + d_base;
                float dot_part = 0.0f;
                for (uint i = 0u; i < 8u; ++i) {
                    dot_part = fma(q_reg[i], float(kc[i]), dot_part);
                }
                const float score   = simd_sum(dot_part);
                const float new_max = max(m_max, score);
                const float factor  = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
                const float p_exp   = exp(score - new_max);
                m_max = new_max;
                l_sum = fma(l_sum, factor, p_exp);

                const threadgroup bfloat* vc = tg_v + c * 256u + d_base;
                for (uint i = 0u; i < 8u; ++i) {
                    o_reg[i] = fma(o_reg[i], factor, p_exp * float(vc[i]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (num_splits == 1u) {
        // Direct single-pass write with fused output sigmoid gate!
        const float inv_sum = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const ulong base_out = (ulong(m) * 16ul + ulong(qh)) * 256ul + ulong(d_base);
        for (uint i = 0u; i < 8u; ++i) {
            const float sdpa_val = o_reg[i] * inv_sum;
            const float gate_val = sf_sigmoid(float(q_gate_in[base_out + i]));
            out[base_out + i]    = bfloat(sdpa_val * gate_val);
        }
    } else {
        // Store unnormalized Split-KV state for `sf_qsa_attn_split_reduce`
        const ulong split_slot = ((ulong(m) * 16ul + ulong(qh)) * ulong(pool_cfg.z) + ulong(split_idx));
        if (simd_lid == 0u) {
            split_lse[split_slot] = float2(m_max, l_sum);
        }
        device float* acc_dst = split_acc + split_slot * 256ul + ulong(d_base);
        for (uint i = 0u; i < 8u; ++i) {
            acc_dst[i] = o_reg[i];
        }
    }
}

// Companion Split-KV Reducer + Fused Output Sigmoid Gate (`num_splits = pool_cfg.z > 1`)
kernel void sf_qsa_attn_split_reduce(
    const device float*   split_acc [[buffer(0)]],
    const device float2*  split_lse [[buffer(1)]],
    const device bfloat*  q_gate_in [[buffer(2)]],
    device bfloat*        out       [[buffer(3)]],
    constant SfQsaParams& params    [[buffer(4)]],
    constant uint4&       pool_cfg  [[buffer(5)]],
    const device SfTokenRowMeta* row_meta [[buffer(6)]],
    uint3                 tg_pos    [[threadgroup_position_in_grid]],
    uint                  tid       [[thread_index_in_threadgroup]]
) {
    const uint qh         = tg_pos.x; // 0..15
    const uint m          = tg_pos.y; // 0..M-1
    if (qh >= 16u || m >= params.M || tid >= 256u) return;
    const uint num_splits = sf_qsa_row_splits(pool_cfg, row_meta[m].seq_pos);
    if (num_splits == 1u) return; // already written by the decode kernel

    const ulong base_slot = (ulong(m) * 16ul + ulong(qh)) * ulong(pool_cfg.z);
    float global_max = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) {
        global_max = max(global_max, split_lse[base_slot + s].x);
    }

    float total_sum = 0.0f;
    float acc_val   = 0.0f;
    if (global_max > -INFINITY) {
        for (uint s = 0u; s < num_splits; ++s) {
            const float2 lse = split_lse[base_slot + s];
            if (lse.y > 0.0f && lse.x > -INFINITY) {
                const float w = exp(lse.x - global_max);
                total_sum = fma(lse.y, w, total_sum);
                acc_val   = fma(split_acc[(base_slot + s) * 256ul + ulong(tid)], w, acc_val);
            }
        }
    }

    const float sdpa_val = (total_sum > 0.0f) ? (acc_val / total_sum) : 0.0f;
    const ulong out_idx  = (ulong(m) * 16ul + ulong(qh)) * 256ul + ulong(tid);
    out[out_idx] = bfloat(sdpa_val * sf_sigmoid(float(q_gate_in[out_idx])));
}

// ============================================================================
// 4. `sf_qsa_attn_prefill`: Hardware `simdgroup_matrix<bfloat, 8, 8>` Tiled
//    GQA FlashAttention (8 Q heads/KV head x D=256, BK=16, Dense + QSA Top-512)
//    Grid: (2, ceil(M / 4), 1) threadgroups of 128 threads (4 SIMD groups/TG)
// ============================================================================
kernel void sf_qsa_attn_prefill(
    const device bfloat*         q_in            [[buffer(0)]],
    const device bfloat*         q_gate_in       [[buffer(1)]],
    const device bfloat*         k_pool          [[buffer(2)]],
    const device bfloat*         v_pool          [[buffer(3)]],
    const device SfTokenRowMeta* row_meta        [[buffer(4)]],
    const device int32_t*        page_table      [[buffer(5)]],
    const device int32_t*        selected_blocks [[buffer(6)]],
    device bfloat*               out             [[buffer(7)]],
    constant SfQsaParams&        params          [[buffer(8)]],
    constant uint4&              pool_cfg        [[buffer(9)]],
    uint3                        tg_pos          [[threadgroup_position_in_grid]],
    uint                         simd_gid        [[simdgroup_index_in_threadgroup]],
    uint                         simd_lid        [[thread_index_in_simdgroup]]
) {
    // Four SIMD groups each compute one half-key, half-channel score
    // fragment and retain 64 output channels per head in registers.
    // Stage K/V with 128-bit vector loads. All groups independently
    // normalize the same 16 scores, eliminating shared softmax scratch.
    threadgroup uint4 data_k[16 * 33];
    threadgroup uint4 data_v[16 * 33];
    threadgroup float parts[2 * 8 * 16];
    threadgroup uint valid[16];
    const uint kvh = tg_pos.x;
    const uint row = sf_g15d_row(simd_lid);
    const uint col = sf_g15d_col0(simd_lid);
    const uint num_layers = max(1u, pool_cfg.x);
    const uint page_toks = max(1u, params.page_tokens);
    const uint cfg_flags = pool_cfg.w;
    const uint tid = simd_gid * 32u + simd_lid;
    const uint key = tid >> 3;
    const uint dim = tid & 7u;
    const uint d_half = (simd_gid & 1u) * 128u;
    const uint k_half = (simd_gid >> 1) * 8u;
    const device uint4* keys = reinterpret_cast<const device uint4*>(k_pool);
    const device uint4* values = reinterpret_cast<const device uint4*>(v_pool);
    threadgroup bfloat* staged_k = reinterpret_cast<threadgroup bfloat*>(data_k);
    threadgroup bfloat* staged_v = reinterpret_cast<threadgroup bfloat*>(data_v);

    for (uint m = tg_pos.y * 4u; m < min(params.M, tg_pos.y * 4u + 4u); ++m) {
        const SfTokenRowMeta meta = row_meta[m];
        const device int32_t* slot_pt = page_table + ulong(uint(meta.slot_id)) * pool_cfg.y;
        const uint query_end = uint(max(0, meta.seq_pos + 1));
        const uint completed = query_end >> 2;
        const uint budget = max(1u, params.topk_blocks);
        const bool sparse = ((cfg_flags & 2u) != 0u) && (completed > budget);
        const uint total = sparse ? budget * 4u + (query_end & 3u) : query_end;

        const ulong base = ulong(m) * 4096ul + kvh * 2048u;
        simdgroup_matrix<bfloat, 8, 8> q[16];
        simdgroup_matrix<float, 8, 8> acc[8];
        #pragma unroll
        for (uint d = 0; d < 16u; ++d)
            simdgroup_load(q[d], q_in + base + d_half + d * 8u, 256ul);
        #pragma unroll
        for (uint d = 0; d < 8u; ++d)
            acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float max_score = -INFINITY;
        float sum = 0.0f;

        for (uint idx = 0; idx < total; idx += 16u) {
            const uint logical = idx + key;
            int pos = int(logical);
            if (logical >= total) {
                pos = -1;
            } else if (sparse && logical < budget * 4u) {
                const int blk = selected_blocks[ulong(m) * budget + (logical >> 2u)];
                pos = (blk >= 0 && uint(blk) < completed) ? blk * 4 + int(logical & 3u) : -1;
            } else if (sparse) {
                pos = int(completed * 4u + logical - budget * 4u);
            }
            const int pg = pos >= 0 ? slot_pt[uint(pos) / page_toks] : -1;
            const ulong src = sf_qsa_kv_offset(uint(max(0, pg)), params.layer_ord,
                uint(max(0, pos)) % page_toks, kvh, num_layers, page_toks, 0u, cfg_flags) / 8ul;
            if (dim == 0u) valid[key] = uint(pg >= 0);
            #pragma unroll
            for (uint i = dim; i < 32u; i += 8u) {
                data_k[key * 33u + i] = pg >= 0 ? keys[src + i] : uint4(0);
                data_v[key * 33u + i] = pg >= 0 ? values[src + i] : uint4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_matrix<float, 8, 8> s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0; d < 16u; ++d) {
                simdgroup_matrix<bfloat, 8, 8> kt;
                simdgroup_load(kt, staged_k + k_half * 264u + d_half + d * 8u, 264u, ulong2(0,0), true);
                simdgroup_multiply_accumulate(s, q[d], kt, s);
            }
            simdgroup_store(s, parts + d_half + k_half, 16u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float scores[2][2];
            float tile_max = -INFINITY;
            #pragma unroll
            for (uint b = 0u; b < 2u; ++b) {
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    const uint c = b * 8u + col + t;
                    const uint i = row * 16u + c;
                    const float v = (parts[i] + parts[128u + i]) * params.attn_scale;
                    scores[b][t] = valid[c] ? v : -INFINITY;
                    tile_max = max(tile_max, scores[b][t]);
                }
            }
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1u));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8u));
            const float next_max = max(max_score, tile_max);
            const float alpha = max_score == -INFINITY ? 0.0f : exp(max_score - next_max);
            max_score = next_max;
            simdgroup_matrix<bfloat, 8, 8> prob[2];
            float ps[2][2];
            #pragma unroll
            for (uint b = 0u; b < 2u; ++b) {
                #pragma unroll
                for (uint t = 0u; t < 2u; ++t) {
                    const float sc = scores[b][t];
                    ps[b][t] = sc > -INFINITY ? exp(sc - next_max) : 0.0f;
                    prob[b].thread_elements()[t] = bfloat(ps[b][t]);
                }
            }
            // Sum consecutive groups of four probabilities in FP32, then
            // reduce adjacent groups and halves in that order.
            const bool odd = (simd_lid & 1u) != 0u;
            const float x = simd_shuffle_xor(odd ? ps[0][0] : ps[1][0], 1u);
            const float y = simd_shuffle_xor(odd ? ps[0][1] : ps[1][1], 1u);
            float tile_sum = odd ? ((x + y) + ps[1][0]) + ps[1][1]
                                 : ((ps[0][0] + ps[0][1]) + x) + y;
            tile_sum += simd_shuffle_xor(tile_sum, 8u);
            tile_sum += simd_shuffle_xor(tile_sum, 1u);
            sum = fma(sum, alpha, tile_sum);
            #pragma unroll
            for (uint d = 0; d < 8u; ++d) {
                acc[d].thread_elements()[0] *= alpha;
                acc[d].thread_elements()[1] *= alpha;
                #pragma unroll
                for (uint b = 0; b < 2u; ++b) {
                    simdgroup_matrix<bfloat, 8, 8> v;
                    simdgroup_load(v, staged_v + b * 8u * 264u + simd_gid * 64u + d * 8u, 264u);
                    simdgroup_multiply_accumulate(acc[d], prob[b], v, acc[d]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
        #pragma unroll
        for (uint d = 0; d < 8u; ++d) {
            const ulong dst = base + row * 256u + simd_gid * 64u + d * 8u + col;
            const bfloat2 gate = *reinterpret_cast<const device bfloat2*>(q_gate_in + dst);
            const float o0 = acc[d].thread_elements()[0] * inv_sum;
            const float o1 = acc[d].thread_elements()[1] * inv_sum;
            *reinterpret_cast<device bfloat2*>(out + dst) =
                bfloat2(bfloat(o0 * sf_sigmoid(float(gate.x))), bfloat(o1 * sf_sigmoid(float(gate.y))));
        }
    }
}

// ============================================================================
// 5. `sf_qsa_commit_tree`: Fast Accepted-Branch KV & Indexer Compactor (< 1 us)
//    Compacts accepted tree nodes `base_pos + accepted_local[s] -> base_pos + s`
//    when a secondary branch (`accepted_local[s] != s`) wins speculative verification,
//    and summarizes any newly completed 4-token indexer blocks!
// ============================================================================
kernel void sf_qsa_commit_tree(
    const device int32_t* active_slots   [[buffer(0)]],
    const device int32_t* base_positions [[buffer(1)]],
    const device int32_t* accepted_local [[buffer(2)]],
    const device int32_t* accepted_cnts  [[buffer(3)]],
    const device int32_t* page_table     [[buffer(4)]],
    const device bfloat*  idx_k_norm_w   [[buffer(5)]],
    device bfloat*        k_pool         [[buffer(6)]],
    device bfloat*        v_pool         [[buffer(7)]],
    device bfloat*        idx_raw_pool   [[buffer(8)]],
    device bfloat*        idx_blk_pool   [[buffer(9)]],
    constant SfQsaParams& params         [[buffer(10)]],
    constant uint4&       pool_cfg       [[buffer(11)]],
    uint3                 tg_pos         [[threadgroup_position_in_grid]],
    uint                  tid            [[thread_index_in_threadgroup]],
    uint                  simd_gid       [[simdgroup_index_in_threadgroup]],
    uint                  simd_lid       [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sq[4];
    threadgroup float tg_buf[128];

    const uint seq_idx = tg_pos.x;
    if (tid >= 256u) return;

    const int32_t k_acc = accepted_cnts[seq_idx];
    if (k_acc <= 0) return;

    const uint slot_id    = uint(active_slots[seq_idx]);
    const uint base_pos   = uint(base_positions[seq_idx]);
    const uint num_layers = max(1u, pool_cfg.x);
    const uint pt_stride  = pool_cfg.y;
    const uint acc_stride = (pool_cfg.z > 0u) ? pool_cfg.z : 64u;
    const uint cfg_flags  = pool_cfg.w;
    const uint page_toks  = max(1u, params.page_tokens);
    const uint blks_pg    = max(1u, page_toks >> 2);

    const device int32_t* slot_pt = page_table + ulong(slot_id) * ulong(pt_stride);
    const device int32_t* acc_loc = accepted_local + ulong(seq_idx) * ulong(acc_stride);

    // Since `accepted_local[s]` is strictly increasing (`0 = acc_loc[0] < acc_loc[1] < ...`),
    // `src_pos = base_pos + acc_loc[s] >= dst_pos = base_pos + s`, so forward compaction `s = 0..k_acc-1`
    // NEVER overwrites a not-yet-read source entry!
    for (uint s = 0u; s < uint(k_acc); ++s) {
        const uint src_loc = uint(acc_loc[s]);
        const uint dst_pos = base_pos + s;
        if (src_loc != s) {
            const uint src_pos = base_pos + src_loc;
            const int32_t src_pg = slot_pt[src_pos / page_toks];
            const int32_t dst_pg = slot_pt[dst_pos / page_toks];
            if (src_pg >= 0 && dst_pg >= 0) {
                for (uint kvh = 0u; kvh < 2u; ++kvh) {
                    const ulong s_off = sf_qsa_kv_offset(uint(src_pg), params.layer_ord, src_pos % page_toks, kvh, num_layers, page_toks, 0u, cfg_flags);
                    const ulong d_off = sf_qsa_kv_offset(uint(dst_pg), params.layer_ord, dst_pos % page_toks, kvh, num_layers, page_toks, 0u, cfg_flags);
                    k_pool[d_off + tid] = k_pool[s_off + tid];
                    v_pool[d_off + tid] = v_pool[s_off + tid];
                }
                if ((cfg_flags & 4u) == 0u && tid < 128u) {
                    const ulong sr_off = sf_qsa_idx_raw_offset(uint(src_pg), params.layer_ord, src_pos % page_toks, num_layers, page_toks);
                    const ulong dr_off = sf_qsa_idx_raw_offset(uint(dst_pg), params.layer_ord, dst_pos % page_toks, num_layers, page_toks);
                    idx_raw_pool[dr_off + tid] = idx_raw_pool[sr_off + tid];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        // Re-summarize completed 4-token indexer block whenever `(dst_pos & 3) == 3`
        if ((cfg_flags & 4u) == 0u && ((dst_pos & 3u) == 3u)) {
            const uint blk_id  = dst_pos >> 2;
            const int32_t ppg  = slot_pt[dst_pos / page_toks];
            if (ppg >= 0 && tid < 128u) {
                const uint tip3 = dst_pos % page_toks;
                const bfloat r0 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 3u, num_layers, page_toks) + tid];
                const bfloat r1 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 2u, num_layers, page_toks) + tid];
                const bfloat r2 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 1u, num_layers, page_toks) + tid];
                const bfloat r3 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 0u, num_layers, page_toks) + tid];
                const bfloat mean_bf = bfloat(0.25f * (float(r0) + float(r1) + float(r2) + float(r3)));
                const float mf = float(mean_bf);
                const float sg_sq = simd_sum(mf * mf);
                if (simd_lid == 0u) tg_sq[simd_gid] = sg_sq;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ppg >= 0 && tid < 128u) {
                const uint tip3 = dst_pos % page_toks;
                const bfloat r0 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 3u, num_layers, page_toks) + tid];
                const bfloat r1 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 2u, num_layers, page_toks) + tid];
                const bfloat r2 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 1u, num_layers, page_toks) + tid];
                const bfloat r3 = idx_raw_pool[sf_qsa_idx_raw_offset(uint(ppg), params.layer_ord, tip3 - 0u, num_layers, page_toks) + tid];
                const bfloat mean_bf = bfloat(0.25f * (float(r0) + float(r1) + float(r2) + float(r3)));
                const float inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 128.0f) + params.eps);
                tg_buf[tid] = float(sf_apply_rmsnorm_zero_centered(mean_bf, idx_k_norm_w[tid], inv_rms));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ppg >= 0 && tid < 128u) {
                device bfloat* blk_dst = idx_blk_pool + sf_qsa_idx_blk_offset(
                    uint(ppg), params.layer_ord, blk_id % blks_pg, num_layers, blks_pg);
                if (tid < 32u) {
                    float lo = tg_buf[tid];
                    float hi = tg_buf[tid + 32u];
                    sf_qsa_rope64_pair(lo, hi, tid, int32_t(blk_id * 4u), params.rope_theta);
                    blk_dst[tid]       = bfloat(lo);
                    blk_dst[tid + 32u] = bfloat(hi);
                } else if (tid >= 64u) {
                    blk_dst[tid] = bfloat(tg_buf[tid]);
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
    }
}

#ifndef SF_DISABLE_MPP
// A prefill tile belongs to one slot. Score eight query rows (four index
// heads each) against two logical pages. Only completed blocks are ranked.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using QsaShape = dextents<int32_t, 2>;

kernel void sf_qsa_mpp_score(
    device bfloat*               query   [[buffer(0)]],
    device const bfloat*         pool    [[buffer(1)]],
    device const SfTokenRowMeta* rows    [[buffer(2)]],
    device const int32_t*        pages   [[buffer(3)]],
    device float*                scores  [[buffer(4)]],
    constant SfQsaParams&        p       [[buffer(5)]],
    constant uint4&              cfg     [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 keys[32 * 16];
    threadgroup float matrix[32 * 32];
    const uint first = cfg.w + group.y * 8u;
    const uint start = min(first, p.M - 8u);
    const uint col = group.x * 32u;
    const auto pt = pages + uint(rows[first].slot_id) * cfg.y;
    const uint end = uint(rows[min(first + 7u, p.M - 1u)].seq_pos + 1) / 4u;
    if (col >= end) return;
    for (uint i = tid; i < 32u * 16u; i += 128u) {
        const uint b = col + i / 16u;
        const int page = b < end ? pt[b / 16u] : -1;
        const ulong at = sf_qsa_idx_blk_offset(uint(max(0, page)), p.layer_ord, b & 15u, cfg.x, 16u);
        keys[i] = page < 0 ? uint4(0) : reinterpret_cast<device const uint4*>(pool + at)[i & 15u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<device bfloat, QsaShape, tensor_inline> Q(query + start * 512u, QsaShape(128, 32));
    tensor<threadgroup bfloat, QsaShape, tensor_inline> K(reinterpret_cast<threadgroup bfloat*>(keys), QsaShape(128, 32));
    tensor<threadgroup float, QsaShape, tensor_inline> S(matrix, QsaShape(32, 32));
    constexpr auto desc = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(Q, K, S);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b = col + (tid & 31u);
    for (uint r = tid >> 5; r < 8u; r += 4u) {
        if (start + r < first || start + r >= min(first + 8u, p.M) || b >= end) continue;
        const uint at = r * 128u + (tid & 31u);
        const float s = max(0.f, matrix[at]) + max(0.f, matrix[at + 32]) +
                        max(0.f, matrix[at + 64]) + max(0.f, matrix[at + 96]);
        scores[ulong(start + r - cfg.w) * cfg.z + b] = pt[b / 16u] < 0 ? -INFINITY : s * p.idx_scale;
    }
}

#endif // SF_DISABLE_MPP

// Tree rows read completed blocks only up to the committed prefix.
SF_INLINE uint sf_qsa_completed(const device SfTokenRowMeta* rows, uint m) {
    int base, cache;
    bool branch;
    sf_qsa_resolve_row_pos(rows, m, base, cache, branch);
    const int end = branch ? base : rows[m].seq_pos + 1;
    return end > 0 ? uint(end) >> 2 : 0u;
}

// Each SIMD group holds eight index vectors, one bfloat4 per lane per
// vector. Subdivide long chains so more threadgroups can score blocks
// concurrently. Each slot run in a tile has exactly one owner.
kernel void sf_qsa_score_slots(
    device const bfloat* query [[buffer(0)]],
    device const bfloat* pool [[buffer(1)]],
    device const SfTokenRowMeta* rows [[buffer(2)]],
    device const int* pages [[buffer(3)]],
    device float* scores [[buffer(4)]],
    constant SfQsaParams& p [[buffer(5)]],
    constant uint4& cfg [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint first = tg.y;
    const int slot = rows[first].slot_id;
    const uint begin = p.M <= 20u ? 0u : first & ~7u;
    const uint stop = p.M <= 20u ? p.M : min(p.M, begin + 8u);
    if (first > begin && rows[first - 1].slot_id == slot) return;
    const uint start = tg.x * 32u + 8u * sg;
    uint last = first, limit = 0;
    while (last < stop && rows[last].slot_id == slot) {
        limit = max(limit, sf_qsa_completed(rows, last));
        ++last;
    }
    if (start >= limit) return;
    // Groups of eight blocks never cross a 64-token page.
    const int page = pages[ulong(uint(slot)) * cfg.y + start / 16u];
    bfloat4 keys[8];
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const ulong at = sf_qsa_idx_blk_offset(uint(max(page, 0)), p.layer_ord,
                                                (start + j) & 15u, cfg.x, 16u);
        keys[j] = page >= 0 && start + j < limit
                ? reinterpret_cast<device const bfloat4*>(pool + at)[lane] : bfloat4(0);
    }
    for (uint m = first; m < last; ++m) {
        const uint end = sf_qsa_completed(rows, m);
        if (start >= end) continue;
        const device bfloat4* q = reinterpret_cast<device const bfloat4*>(query + m * 512u) + lane;
        const float4 q0 = float4(q[0]), q1 = float4(q[32]), q2 = float4(q[64]), q3 = float4(q[96]);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            const float4 kv = float4(keys[j]);
            const float s0 = simd_sum(dot(q0, kv));
            const float s1 = simd_sum(dot(q1, kv));
            const float s2 = simd_sum(dot(q2, kv));
            const float s3 = simd_sum(dot(q3, kv));
            if (lane == j && start + j < end) {
                const float score = (max(0.f, s0) + max(0.f, s1) + max(0.f, s2) + max(0.f, s3)) * p.idx_scale;
                scores[ulong(m) * cfg.z + start + j] = page < 0 ? -INFINITY : score;
            }
        }
    }
}

template<bool Tree>
kernel void sf_qsa_rank(
    device const float*          scores [[buffer(0)]],
    device const SfTokenRowMeta* rows   [[buffer(1)]],
    device int*                  ids    [[buffer(2)]],
    constant uint4&              cfg    [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float tmp[1024];
    threadgroup int alt[1024];
    const uint m = r + cfg.w;
    const uint end = Tree ? sf_qsa_completed(rows, m) : uint(rows[m].seq_pos + 1) / 4u;
    if (end <= 512u) {
        ids[m*512u + tid] = tid < end ? int(tid) : -1;
        return;
    }
    uint bank = 0;
    int winner = 0x7fffffff;
    float best = -INFINITY;
    scores += ulong(r) * cfg.z;
    for (uint start = 0; start < end; start += 512u) {
        const uint b = start + tid;
        float s = b < end ? scores[b] : -INFINITY;
        int id = s > -INFINITY ? int(b) : 0x7fffffff;
        sf_qsa_sort512(s, id, tid, start == 0u, tmp, alt, bank);
        if (sf_qsa_better(s, id, best, winner)) {
            best = s;
            winner = id;
        }
        if (start) sf_qsa_merge(best, winner, tid, 256u, true, tmp, alt, bank);
    }
    best = 0;
    sf_qsa_sort512(best, winner, tid, true, tmp, alt, bank);
    ids[m*512u + tid] = winner < int(end) ? winner : -1;
}
template [[host_name("sf_qsa_rank_prefill")]] kernel void sf_qsa_rank<false>(
    device const float*, device const SfTokenRowMeta*, device int*, constant uint4&, uint, uint);
template [[host_name("sf_qsa_rank_slots")]] kernel void sf_qsa_rank<true>(
    device const float*, device const SfTokenRowMeta*, device int*, constant uint4&, uint, uint);

#ifndef SF_DISABLE_MPP
// Eight Q heads share a single KV stream. Reuse the staging area for K and V
// so a 32-key online-softmax tile fits in the threadgroup memory budget.
kernel void sf_qsa_mpp_prefill(
    device bfloat*               query   [[buffer(0)]],
    device const bfloat*         gate    [[buffer(1)]],
    device const uint4*          keys    [[buffer(2)]],
    device const uint4*          values  [[buffer(3)]],
    device const SfTokenRowMeta* rows    [[buffer(4)]],
    device const int*            pages   [[buffer(5)]],
    device const int*            ids     [[buffer(6)]],
    device bfloat*               output  [[buffer(7)]],
    constant SfQsaParams&        p       [[buffer(8)]],
    constant uint4&              cfg     [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup uint4 stage[32*32];
    threadgroup uint valid[32];
    threadgroup float scores[8*32], update[8];
    threadgroup bfloat prob[8*32];
    const uint m = group.y, kvh = group.x;
    const auto meta = rows[m];
    const auto pt = pages + uint(meta.slot_id) * cfg.y;
    const uint end = uint(meta.seq_pos + 1), blocks = end >> 2;
    const bool sparse = blocks > 512u;
    const uint total = sparse ? 2048u + (end & 3u) : end;
    const uint base = m * 4096u + kvh * 2048u;
    tensor<device bfloat, QsaShape, tensor_inline> Q(query + base, QsaShape(256, 8));
    tensor<threadgroup bfloat, QsaShape, tensor_inline> KV(reinterpret_cast<threadgroup bfloat*>(stage), QsaShape(256, 32));
    tensor<threadgroup float, QsaShape, tensor_inline> S(scores, QsaShape(32, 8));
    tensor<threadgroup bfloat, QsaShape, tensor_inline> P(prob, QsaShape(32, 8));
    constexpr auto sd = matmul2d_descriptor(8, 32, 256, false, true, false);
    constexpr auto pd = matmul2d_descriptor(8, 256, 32, false, false, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<sd, execution_simdgroups<4>> qk;
    matmul2d<pd, execution_simdgroups<4>> pv;
    auto acc = pv.get_destination_cooperative_tensor<decltype(P), decltype(KV), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    float maxima[2] = {-INFINITY, -INFINITY};
    float sums[2] = {};
    const uint key = tid >> 2, d0 = tid & 3u;
    for (uint first = 0; first < total; first += 32u) {
        const uint logical = first + key;
        int pos = int(logical);
        if (logical >= total) pos = -1;
        else if (sparse && logical < 2048u) {
            const int block = ids[m * 512u + (logical >> 2)];
            pos = block < 0 || uint(block) >= blocks ? -1 : 4 * block + int(logical & 3u);
        } else if (sparse) pos = int(blocks * 4u + logical - 2048u);
        const int page = pos >= 0 ? pt[uint(pos) >> 6] : -1;
        const ulong off = sf_qsa_kv_offset(uint(max(page, 0)), p.layer_ord, uint(pos) & 63u,
                                          kvh, cfg.x, 64u, 0u, 0u) / 8u;
        if (!d0) valid[key] = page >= 0;
        #pragma unroll
        for (uint j = d0; j < 32u; j += 4u)
            stage[key * 32u + j] = page >= 0 ? keys[off + j] : uint4(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        qk.run(Q, KV, S);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j = d0; j < 32u; j += 4u)
            stage[key * 32u + j] = page >= 0 ? values[off + j] : uint4(0);
        #pragma unroll
        for (uint i = 0; i < 2u; ++i) {
            const uint r = i * 4u + sg, at = r * 32u + lane;
            const float s = valid[lane] ? scores[at] * p.attn_scale : -INFINITY;
            const float mx = max(maxima[i], simd_max(s));
            const float scale = maxima[i] == -INFINITY ? 0.0f : exp(maxima[i] - mx);
            const float v = valid[lane] ? exp(s - mx) : 0.0f;
            prob[at] = bfloat(v);
            if (!lane) update[r] = scale;
            maxima[i] = mx;
            sums[i] = fma(sums[i], scale, simd_sum(v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] *= update[acc.get_multidimensional_index(i)[1]];
        pv.run(P, KV, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!lane) {
        update[sg] = sums[0] > 0.f ? 1.f / sums[0] : 0.f;
        update[sg + 4u] = sums[1] > 0.f ? 1.f / sums[1] : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto rc = acc.get_multidimensional_index(i);
        const uint dst = base + 256u * rc[1] + rc[0];
        output[dst] = bfloat(acc[i] * update[rc[1]] * sf_sigmoid(float(gate[dst])));
    }
}
#endif // SF_DISABLE_MPP
