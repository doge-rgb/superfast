// ============================================================================
// kernels/sf_dflash2_head.metal — MTP Pre-Fusion + 5-Layer DFlash2 Block-8
//                                 Drafter + `CandidateSelector` MSL 4.1 Kernels
//
// Target Architecture: Apple M3 Ultra (`applegpu_g15d`, Metal Shading Language 4.1)
// Ground-Truth Spec:   docs/qwen4_spec.md Sections 3, 9, and 10
//
// CRITICAL RMSNORM & CONV INVARIANTS ENFORCED:
//   - MTP `pre_fc_norm_embedding [2048]` is **0-centered** (`1.0f + float(w)`, group=2048).
//   - MTP `pre_fc_norm_hidden [8192]`    is **0-centered** (`1.0f + float(w)`, **group=8192 full!**).
//   - ALL DFlash2 RMSNorms (`hidden_norm`, `input_layernorm`, `post_attention_layernorm`,
//     `q_norm`, `k_norm`, final `norm`) are **1-centered** (`float(w)`).
//   - `GroupedDynamicCausalConv` (`KS=2, GS=16, G=128`): `dyn_proj` has exact row-major layout
//     `[B*8, 2(set), 2(offset), 128(group)]`; `base_kernel` is `[2(set), 2(offset), 2048]`;
//     `offset=0` multiplies current block pos `t` (`0..7`), `offset=1` multiplies `t-1`
//     (zero-padded at `t == 0`, NO cross-block state!). `prepare` uses `set=0`; `finish`
//     uses `set=1` + adds sublayer residual!
//   - Context KV Pool Layout (matching `SfGpuStatePoolLayout` in `include/sf_state.hpp`):
//     `ctx_k_pool`: BF16 [max_slots, 5, 2048, 2, 128]
//     `ctx_v_pool`: BF16 [max_slots, 5, 2048, 2, 128]
//     Ring index for committed token at `seq_pos` is `uint(seq_pos) & 2047u`.
//
// ============================================================================
// EXACT KERNEL SIGNATURES & BUFFER BINDINGS FOR `@runtime-engine`:
//
// 1) `sf_mtp_input_fuse`
//    Applies 0-centered `pre_fc_norm_embedding [2048]` to `embed_in [M, 2048]` AND
//    0-centered full-8192 (`group_size=8192`!) `pre_fc_norm_hidden [8192]` to `h39_in [M, 8192]`.
//      Grid:        threadgroups = (M, 1, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device bfloat* embed_in        [M, 2048]
//      [[buffer(1)]]  const device bfloat* h39_in          [M, 8192]
//      [[buffer(2)]]  const device bfloat* norm_emb_w      [2048] BF16 (0-centered)
//      [[buffer(3)]]  const device bfloat* norm_hid_w      [8192] BF16 (0-centered, group=8192!)
//      [[buffer(4)]]  device bfloat*       normed_emb_out  [M, 2048] (-> feed to `mtp.fc_embedding`)
//      [[buffer(5)]]  device bfloat*       normed_hid_out  [M, 8192] (-> feed as [4*M, 2048] to `mtp.fc_hidden`)
//      [[buffer(6)]]  constant uint&       M
//      [[buffer(7)]]  constant float&      eps             (1e-6f)
//
// 2) `sf_mtp_combine_streams`
//    Computes `H_mtp[m, s*2048 + d] = bfloat(float(proj_emb[m, d]) + float(proj_hid[m, s*2048 + d]))`
//    for `s = 0..3, d = 0..2047` -> `[M, 8192]` BF16!
//      Grid:        threadgroups = ((M * 2048 + 255) / 256, 1, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device bfloat* proj_emb        [M, 2048]
//      [[buffer(1)]]  const device bfloat* proj_hid        [M, 8192]
//      [[buffer(2)]]  device bfloat*       mtp_h_out       [M, 8192]
//      [[buffer(3)]]  constant uint&       M
//
// 3) `sf_dflash_ctx_write` (& `sf_dflash_ctx_kv_write`)
//    `sf_dflash_ctx_write`: Applies 1-centered `hidden_norm [2048]` to `fc_in [N_toks, 2048]` ->
//    writes contiguous `h_ctx_out [N_toks, 2048]` BF16 AND (when `write_ring != 0`) writes into
//    per-slot sliding-2048 `h_ctx_ring [max_slots, 2048, 2048]` at `uint(seq_pos) & 2047u`!
//      Grid:        threadgroups = (N_toks, 1, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device bfloat*  fc_in          [N_toks, 2048]
//      [[buffer(1)]]  const device bfloat*  hidden_norm_w  [2048] BF16 (1-centered)
//      [[buffer(2)]]  const device int32_t* slot_ids       [N_toks]
//      [[buffer(3)]]  const device int32_t* seq_positions  [N_toks]
//      [[buffer(4)]]  device bfloat*        h_ctx_out      [N_toks, 2048]
//      [[buffer(5)]]  device bfloat*        h_ctx_ring     [max_slots, 2048, 2048] (optional if write_ring==0)
//      [[buffer(6)]]  constant uint2&       ctx_cfg        ({N_toks, write_ring})
//      [[buffer(7)]]  constant float&       eps            (1e-6f)
//
//    `sf_dflash_ctx_kv_write`: Applies 1-centered `k_norm [128]` + full 128-dim NeoX RoPE to
//    projected context `k_in, v_in` (`ld_kv=256` separate or `ld_kv=2560` fused QKV!) and writes
//    into `ctx_k_pool / ctx_v_pool [max_slots, 5, 2048, 2, 128]` at `uint(seq_pos) & 2047u`!
//      Grid:        threadgroups = (2, N_toks, 1), threads_per_threadgroup = (128, 1, 1)
//      [[buffer(0)]]  const device bfloat*  k_in           [N_toks, ld_kv]
//      [[buffer(1)]]  const device bfloat*  v_in           [N_toks, ld_kv]
//      [[buffer(2)]]  const device bfloat*  k_norm_w       [128] BF16 (1-centered)
//      [[buffer(3)]]  const device int32_t* slot_ids       [N_toks]
//      [[buffer(4)]]  const device int32_t* seq_positions  [N_toks]
//      [[buffer(5)]]  device bfloat*        ctx_k_pool     [max_slots, 5, 2048, 2, 128]
//      [[buffer(6)]]  device bfloat*        ctx_v_pool     [max_slots, 5, 2048, 2, 128]
//      [[buffer(7)]]  constant SfDFlashParams& params      (layer_idx=0..4, rope_theta=1e7, eps=1e-6)
//      [[buffer(8)]]  constant uint2&       kv_cfg         ({N_toks, ld_kv}; ld_kv==0 -> 256)
//
// 4) `sf_dflash_rmsnorm`
//    1-centered RMSNorm (`D = 2048`):
//      - `norm_cfg.y == 0`: normalizes all `N_rows = norm_cfg.x` rows `[N_rows, 2048] -> [N_rows, 2048]`.
//      - `norm_cfg.y == 1`: readout slice mode! `N_rows = B * 7`: skips anchor slot 0 of each
//        8-token block, normalizing `x_in[(b*8 + 1 + p), 0..2047] -> y_out[(b*7 + p), 0..2047]`!
//      Grid:        threadgroups = (N_rows, 1, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device bfloat*  x_in           [N_rows or B*8, 2048]
//      [[buffer(1)]]  const device bfloat*  norm_w         [2048] BF16 (1-centered)
//      [[buffer(2)]]  device bfloat*        y_out          [N_rows, 2048]
//      [[buffer(3)]]  constant uint2&       norm_cfg       ({N_rows, slice_drafts_mode})
//      [[buffer(4)]]  constant float&       eps            (1e-6f)
//
// 5) `sf_dflash_dyn_conv_prepare` & `sf_dflash_dyn_conv_finish`
//    `GroupedDynamicCausalConv` (`KS=2, GS=16, G=128`, `B = params.num_slots`, `L = params.block_size = 8`).
//      Grid:        threadgroups = ((B * L * 2048 + 255) / 256, 1, 1), threads_per_threadgroup = (256, 1, 1)
//    `sf_dflash_dyn_conv_prepare` (`set = 0`):
//      [[buffer(0)]]  const device bfloat*  u_in           [B * L, 2048]
//      [[buffer(1)]]  const device bfloat*  dyn_proj       [B * L, 512]  ([B*L, 2(set), 2(off), 128(grp)])
//      [[buffer(2)]]  const device bfloat*  base_kernel    [2, 2, 2048]  BF16
//      [[buffer(3)]]  device bfloat*        prep_out       [B * L, 2048]
//      [[buffer(4)]]  constant SfDFlashParams& params
//    `sf_dflash_dyn_conv_finish` (`set = 1` + sublayer residual add!):
//      [[buffer(0)]]  const device bfloat*  v_in           [B * L, 2048]
//      [[buffer(1)]]  const device bfloat*  dyn_proj       [B * L, 512]
//      [[buffer(2)]]  const device bfloat*  base_kernel    [2, 2, 2048]  BF16
//      [[buffer(3)]]  const device bfloat*  residual_in    [B * L, 2048]
//      [[buffer(4)]]  device bfloat*        h_out          [B * L, 2048] (may alias `residual_in`!)
//      [[buffer(5)]]  constant SfDFlashParams& params
//
// 6) `sf_dflash_attn_block8` & `sf_dflash_swiglu`
//    `sf_dflash_attn_block8`: Fused 1-centered `q_norm [128]` & `k_norm [128]` + full 128-dim NeoX
//    half-split `(i, i+64)` RoPE (`theta=1e7`) + 16:2 GQA attending sliding-2048 (`newest <= 2047`)
//    `ctx_k_pool / ctx_v_pool` + causal block `0..t` KV (`scale = 1/sqrt(128)`).
//    Supports separate Q[2048]/K[256]/V[256] (`qkv_stride == 0`) OR fused `[B*8, 2560]` (`qkv_stride = 2560`)!
//      Grid:        threadgroups = (16, L, B), threads_per_threadgroup = (128, 1, 1)
//                   (gid.x = qh 0..15, gid.y = block_t 0..7, gid.z = s_idx 0..B-1)
//      [[buffer(0)]]  const device bfloat*  q_raw          [B * L, 2048 or qkv_stride]
//      [[buffer(1)]]  const device bfloat*  k_raw          [B * L, 256  or qkv_stride]
//      [[buffer(2)]]  const device bfloat*  v_raw          [B * L, 256  or qkv_stride]
//      [[buffer(3)]]  const device bfloat*  q_norm_w       [128] BF16 (1-centered)
//      [[buffer(4)]]  const device bfloat*  k_norm_w       [128] BF16 (1-centered)
//      [[buffer(5)]]  const device bfloat*  ctx_k_pool     [max_slots, 5, 2048, 2, 128]
//      [[buffer(6)]]  const device bfloat*  ctx_v_pool     [max_slots, 5, 2048, 2, 128]
//      [[buffer(7)]]  const device int32_t* active_slots   [B]
//      [[buffer(8)]]  const device int32_t* ctx_lens       [B] (total committed tokens `p_blk` per slot)
//      [[buffer(9)]]  device bfloat*        attn_out       [B * L, 2048]
//      [[buffer(10)]] constant SfDFlashParams& params
//      [[buffer(11)]] constant uint&        qkv_stride     (0 -> separate 2048/256/256; 2560 -> fused)
//
//    `sf_dflash_swiglu`: `bfloat(sf_silu(float(gate)) * float(up))` (`[N_rows, 6144]`).
//      Grid:        threadgroups = ((N_rows * 6144 + 255) / 256, 1, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device bfloat*  gate_in        [N_rows, 6144 or gu_stride]
//      [[buffer(1)]]  const device bfloat*  up_in          [N_rows, 6144 or gu_stride]
//      [[buffer(2)]]  device bfloat*        swiglu_out     [N_rows, 6144]
//      [[buffer(3)]]  constant uint2&       gu_cfg         ({N_rows, gu_stride}; gu_stride==0 -> 6144)
//
// 7) `sf_dflash_extract_top16` & `sf_dflash_candidate_select`
//    `sf_dflash_extract_top16`: Extracts exact descending top-16 `(token_id, logit)` (ascending
//    token_id tie-break) from FP32 `logits [N_rows, vocab_size]` (`vocab_size = 248320`, `N_rows = B * 7`).
//      Grid:        threadgroups = (N_rows, 1, 1), threads_per_threadgroup = (1024, 1, 1)
//      [[buffer(0)]]  const device float*   logits_in      [N_rows, vocab_size]
//      [[buffer(1)]]  device int32_t*       top16_ids_out  [N_rows, 16]
//      [[buffer(2)]]  device float*         top16_vals_out [N_rows, 16]
//      [[buffer(3)]]  constant uint4&       topk_cfg       ({N_rows, scored_rows, prefix_rows, vocab_size})
//
//    `sf_dflash_candidate_select`: Traces BOTH the primary 7-token Markov path AND top-8
//    topological secondary branching tree nodes (`SpecTreePlan`-ready!) using:
//      `score(c) = logit(c) + dot(pred_cb[prev_tok, 0..255], proj_h[pos, 0..255] * succ_cb[c, 0..255])`
//      Grid:        threadgroups = (params.num_slots, 1, 1), threads_per_threadgroup = (512, 1, 1)
//      [[buffer(0)]]  const device int32_t* top16_ids      [B * 7, 16]
//      [[buffer(1)]]  const device float*   top16_logits   [B * 7, 16]
//      [[buffer(2)]]  const device bfloat*  proj_h         [B * 7, 256]
//      [[buffer(3)]]  const device int32_t* anchor_ids     [B]
//      [[buffer(4)]]  const device bfloat*  pred_cb        [248320, 256] BF16
//      [[buffer(5)]]  const device bfloat*  succ_cb        [248320, 256] BF16
//      [[buffer(6)]]  device int32_t*       primary_drafts [B, 7]
//      [[buffer(7)]]  device float*         all_scores_out [B * 7, 16]
//      [[buffer(8)]]  device int32_t*       alt_parents    [B, 8] (SpecTreePlan parent node idx 0..14)
//      [[buffer(9)]]  device int32_t*       alt_tokens     [B, 8] (proposed branch token ID)
//      [[buffer(10)]] device float*         alt_probs      [B, 8] (cumulative branch survival prob)
//      [[buffer(11)]] constant SfDFlashParams& params
// ============================================================================

#include "sf_common.h"

// Exact FP64-rounded IEEE-754 FP32 inv_freq = 10000000.0^(-2*i / 128) for i = 0..63
constant float kDFlashRopeInvFreq128_1e7[64] = {
    0x1.0000000000000p+0f,  0x1.8e02ca0bdbf3ap-1f,  0x1.3566562253c7ep-1f,  0x1.e10878e71fb72p-2f,
    0x1.75f034d79e965p-2f,  0x1.22afc2943f44dp-2f,  0x1.c3f06b4e265cep-3f,  0x1.5f5259b27d46ep-3f,
    0x1.111aedafb9a9dp-3f,  0x1.a89ad748f4604p-4f,  0x1.4a12ad8379eb8p-4f,  0x1.00965134e4f13p-4f,
    0x1.8eec7def5d56cp-5f,  0x1.361c023e1aa1fp-5f,  0x1.e222ec75094e2p-6f,  0x1.76cbc634d8da6p-6f,
    0x1.235a71c5ee5ccp-6f,  0x1.c4f9c989791ccp-7f,  0x1.6020a364b1284p-7f,  0x1.11bb4a18f18acp-7f,
    0x1.a99428b3d26b3p-8f,  0x1.4ad47d2940d66p-8f,  0x1.012cfaad0da13p-8f,  0x1.8fd6bb0c683c3p-9f,
    0x1.36d219065ac0cp-9f,  0x1.e33e05dc40f80p-10f, 0x1.77a7d87ee61b0p-10f, 0x1.2405853069443p-10f,
    0x1.c603c39630446p-11f, 0x1.60ef66378364fp-11f, 0x1.125c04ab2d71fp-11f, 0x1.aa8e0c837b5a9p-12f,
    0x1.4b96be9c2da2cp-12f, 0x1.01c3fc9c4d793p-12f, 0x1.90c181b38fe22p-13f, 0x1.37889ab9b709fp-13f,
    0x1.e459c57e28a47p-14f, 0x1.78846c017a016p-14f, 0x1.24b0fd0e890d4p-14f, 0x1.c70e59cfc9f1fp-15f,
    0x1.61bea2721385fp-15f, 0x1.12fd1d9db7461p-15f, 0x1.ab88830de4ad5p-16f, 0x1.4c59721f129e4p-16f,
    0x1.025b57369650bp-16f, 0x1.91acd23596d68p-17f, 0x1.383f8796f72a9p-17f, 0x1.e5762bbc5b718p-18f,
    0x1.7961810874a9fp-18f, 0x1.255cd99b4957fp-18f, 0x1.c8198c91f9fccp-19f, 0x1.628e585baad79p-19f,
    0x1.139e9527f964ep-19f, 0x1.ac838ca9365bbp-20f, 0x1.4d1c97f4e952fp-20f, 0x1.02f30aaff87f8p-20f,
    0x1.9298ace36f12ep-21f, 0x1.38f6dfdd07ac7p-21f, 0x1.e69338f8adcd3p-22f, 0x1.7a3f17dfe2be8p-22f,
    0x1.26091b11c8665p-22f, 0x1.c9255c38aa147p-23f, 0x1.635e883bbc816p-23f, 0x1.14406b817eb5ep-23f,
};

SF_INLINE void sf_dflash_rope128_pair(thread float& x_lo, thread float& x_hi, uint pair_idx, int32_t pos, float theta) {
    if (abs(theta - 10000000.0f) < 1.0f) {
        const float angle = float(pos) * kDFlashRopeInvFreq128_1e7[pair_idx];
        const float c = precise::cos(angle);
        const float s = precise::sin(angle);
        const float lo = x_lo;
        const float hi = x_hi;
        x_lo = fma(lo, c, -hi * s);
        x_hi = fma(hi, c,  lo * s);
    } else {
        sf_rope_neox_pair(x_lo, x_hi, pair_idx, 128u, pos, theta);
    }
}

// `[max_slots, 5, 2048, 2, 128]` BF16 offset calculator
SF_INLINE ulong sf_dflash_ctx_kv_offset(uint slot_id, uint layer_idx, uint ring_idx, uint kvh) {
    return (((ulong(slot_id) * 5ul + ulong(layer_idx)) * 2048ul + ulong(ring_idx)) * 2ul + ulong(kvh)) * 128ul;
}

// ============================================================================
// 1. `sf_mtp_input_fuse`: 0-Centered Embedding Norm (2048) + Full-8192 Hidden Norm!
// ============================================================================
kernel void sf_mtp_input_fuse(
    const device bfloat* embed_in       [[buffer(0)]],
    const device bfloat* h39_in         [[buffer(1)]],
    const device bfloat* norm_emb_w     [[buffer(2)]],
    const device bfloat* norm_hid_w     [[buffer(3)]],
    device bfloat*       normed_emb_out [[buffer(4)]],
    device bfloat*       normed_hid_out [[buffer(5)]],
    constant uint&       M              [[buffer(6)]],
    constant float&      eps            [[buffer(7)]],
    uint3                tg_pos         [[threadgroup_position_in_grid]],
    uint                 tid            [[thread_index_in_threadgroup]],
    uint                 simd_gid       [[simdgroup_index_in_threadgroup]],
    uint                 simd_lid       [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sq_emb[8];
    threadgroup float tg_sq_hid[8];

    const uint m = tg_pos.x;
    if (m >= M || tid >= 256u) return;

    // 1) 0-centered `pre_fc_norm_embedding` [2048] (8 elements/thread)
    const device bfloat* es = embed_in + ulong(m) * 2048ul;
    float sq_e = 0.0f;
    for (uint d = tid; d < 2048u; d += 256u) {
        const float v = float(es[d]);
        sq_e = fma(v, v, sq_e);
    }
    sq_e = simd_sum(sq_e);
    if (simd_lid == 0u) tg_sq_emb[simd_gid] = sq_e;

    // 2) 0-centered `pre_fc_norm_hidden` [8192] (**full group_size = 8192!** 32 elements/thread)
    const device bfloat* hs = h39_in + ulong(m) * 8192ul;
    float sq_h = 0.0f;
    for (uint d = tid; d < 8192u; d += 256u) {
        const float v = float(hs[d]);
        sq_h = fma(v, v, sq_h);
    }
    sq_h = simd_sum(sq_h);
    if (simd_lid == 0u) tg_sq_hid[simd_gid] = sq_h;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sum_e = tg_sq_emb[0] + tg_sq_emb[1] + tg_sq_emb[2] + tg_sq_emb[3]
                      + tg_sq_emb[4] + tg_sq_emb[5] + tg_sq_emb[6] + tg_sq_emb[7];
    const float sum_h = tg_sq_hid[0] + tg_sq_hid[1] + tg_sq_hid[2] + tg_sq_hid[3]
                      + tg_sq_hid[4] + tg_sq_hid[5] + tg_sq_hid[6] + tg_sq_hid[7];
    const float inv_rms_e = rsqrt(sum_e * (1.0f / 2048.0f) + eps);
    const float inv_rms_h = rsqrt(sum_h * (1.0f / 8192.0f) + eps);

    device bfloat* ed = normed_emb_out + ulong(m) * 2048ul;
    for (uint d = tid; d < 2048u; d += 256u) {
        ed[d] = sf_apply_rmsnorm_zero_centered(es[d], norm_emb_w[d], inv_rms_e);
    }

    device bfloat* hd = normed_hid_out + ulong(m) * 8192ul;
    for (uint d = tid; d < 8192u; d += 256u) {
        hd[d] = sf_apply_rmsnorm_zero_centered(hs[d], norm_hid_w[d], inv_rms_h);
    }
}

// ============================================================================
// 2. `sf_mtp_combine_streams`: `(proj_emb[:, None, :] + proj_hid.reshape(M, 4, 2048))`
// ============================================================================
kernel void sf_mtp_combine_streams(
    const device bfloat* proj_emb  [[buffer(0)]],
    const device bfloat* proj_hid  [[buffer(1)]],
    device bfloat*       mtp_h_out [[buffer(2)]],
    constant uint&       M         [[buffer(3)]],
    uint                 gid       [[thread_position_in_grid]]
) {
    const uint total = M * 2048u;
    if (gid >= total) return;

    const uint m = gid >> 11;    // gid / 2048
    const uint d = gid & 2047u;  // gid % 2048
    const float e_val = float(proj_emb[ulong(m) * 2048ul + ulong(d)]);

    const ulong base_h = ulong(m) * 8192ul + ulong(d);
    mtp_h_out[base_h + 0ul * 2048ul] = bfloat(e_val + float(proj_hid[base_h + 0ul * 2048ul]));
    mtp_h_out[base_h + 1ul * 2048ul] = bfloat(e_val + float(proj_hid[base_h + 1ul * 2048ul]));
    mtp_h_out[base_h + 2ul * 2048ul] = bfloat(e_val + float(proj_hid[base_h + 2ul * 2048ul]));
    mtp_h_out[base_h + 3ul * 2048ul] = bfloat(e_val + float(proj_hid[base_h + 3ul * 2048ul]));
}

// ============================================================================
// 3. `sf_dflash_ctx_write` & `sf_dflash_ctx_kv_write`:
//    1-Centered `hidden_norm [2048]` + Sliding-2048 Context Ring & 5-Layer KV Ring
// ============================================================================
kernel void sf_dflash_ctx_write(
    const device bfloat*  fc_in         [[buffer(0)]],
    const device bfloat*  hidden_norm_w [[buffer(1)]],
    const device int32_t* slot_ids      [[buffer(2)]],
    const device int32_t* seq_positions [[buffer(3)]],
    device bfloat*        h_ctx_out     [[buffer(4)]],
    device bfloat*        h_ctx_ring    [[buffer(5)]],
    constant uint2&       ctx_cfg       [[buffer(6)]],
    constant float&       eps           [[buffer(7)]],
    uint3                 tg_pos        [[threadgroup_position_in_grid]],
    uint                  tid           [[thread_index_in_threadgroup]],
    uint                  simd_gid      [[simdgroup_index_in_threadgroup]],
    uint                  simd_lid      [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sq[8];

    const uint i = tg_pos.x;
    if (i >= ctx_cfg.x || tid >= 256u) return;

    const device bfloat* src = fc_in + ulong(i) * 2048ul;
    float sq = 0.0f;
    for (uint d = tid; d < 2048u; d += 256u) {
        const float v = float(src[d]);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (simd_lid == 0u) tg_sq[simd_gid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sum_sq  = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]
                        + tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
    const float inv_rms = rsqrt(sum_sq * (1.0f / 2048.0f) + eps);

    device bfloat* dst = h_ctx_out + ulong(i) * 2048ul;
    const bool do_ring = (ctx_cfg.y != 0u);
    const uint slot_id = do_ring ? uint(slot_ids[i]) : 0u;
    const uint ring_ix = do_ring ? (uint(seq_positions[i]) & 2047u) : 0u;
    device bfloat* rdst = do_ring ? (h_ctx_ring + (ulong(slot_id) * 2048ul + ulong(ring_ix)) * 2048ul) : dst;

    for (uint d = tid; d < 2048u; d += 256u) {
        const bfloat normed = sf_apply_rmsnorm_one_centered(src[d], hidden_norm_w[d], inv_rms);
        dst[d] = normed;
        if (do_ring) {
            rdst[d] = normed;
        }
    }
}

kernel void sf_dflash_ctx_kv_write(
    const device bfloat*    k_in          [[buffer(0)]],
    const device bfloat*    v_in          [[buffer(1)]],
    const device bfloat*    k_norm_w      [[buffer(2)]],
    const device int32_t*   slot_ids      [[buffer(3)]],
    const device int32_t*   seq_positions [[buffer(4)]],
    device bfloat*          ctx_k_pool    [[buffer(5)]],
    device bfloat*          ctx_v_pool    [[buffer(6)]],
    constant SfDFlashParams& params       [[buffer(7)]],
    constant uint2&         kv_cfg        [[buffer(8)]],
    uint3                   tg_pos        [[threadgroup_position_in_grid]],
    uint                    tid           [[thread_index_in_threadgroup]],
    uint                    simd_gid      [[simdgroup_index_in_threadgroup]],
    uint                    simd_lid      [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sq[4];
    threadgroup float tg_k[128];

    const uint kvh = tg_pos.x; // 0..1
    const uint i   = tg_pos.y; // 0..N_toks-1
    if (kvh >= 2u || i >= kv_cfg.x || tid >= 128u) return;

    const ulong ld_kv   = (kv_cfg.y > 0u) ? ulong(kv_cfg.y) : 256ul;
    const uint slot_id  = uint(slot_ids[i]);
    const int32_t pos   = seq_positions[i];
    const uint ring_idx = uint(pos) & 2047u;

    const ulong pool_off = sf_dflash_ctx_kv_offset(slot_id, params.layer_idx, ring_idx, kvh);
    ctx_v_pool[pool_off + tid] = v_in[ulong(i) * ld_kv + ulong(kvh) * 128ul + ulong(tid)];

    const bfloat k_raw = k_in[ulong(i) * ld_kv + ulong(kvh) * 128ul + ulong(tid)];
    const float  kf    = float(k_raw);
    const float  sg_sq = simd_sum(kf * kf);
    if (simd_lid == 0u) tg_sq[simd_gid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 128.0f) + params.eps);
    tg_k[tid] = float(sf_apply_rmsnorm_one_centered(k_raw, k_norm_w[tid], inv_rms));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Full 128-dim NeoX half-split `(d, d+64)` RoPE
    if (tid < 64u) {
        float lo = tg_k[tid];
        float hi = tg_k[tid + 64u];
        sf_dflash_rope128_pair(lo, hi, tid, pos, params.rope_theta);
        ctx_k_pool[pool_off + tid]       = bfloat(lo);
        ctx_k_pool[pool_off + tid + 64u] = bfloat(hi);
    }
}

// ============================================================================
// 4. `sf_dflash_rmsnorm`: 1-Centered RMSNorm (Full [N, 2048] or Draft Slice 1..7)
// ============================================================================
kernel void sf_dflash_rmsnorm(
    const device bfloat* x_in     [[buffer(0)]],
    const device bfloat* norm_w   [[buffer(1)]],
    device bfloat*       y_out    [[buffer(2)]],
    constant uint2&      norm_cfg [[buffer(3)]],
    constant float&      eps      [[buffer(4)]],
    uint3                tg_pos   [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]],
    uint                 simd_gid [[simdgroup_index_in_threadgroup]],
    uint                 simd_lid [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sq[8];

    const uint out_row = tg_pos.x;
    if (out_row >= norm_cfg.x || tid >= 256u) return;

    // Legacy mode 1 means seven draft rows. Otherwise pass L - 1.
    const uint in_row = norm_cfg.y ? out_row + 1u + out_row / max(7u, norm_cfg.y) : out_row;

    const device bfloat* src = x_in + ulong(in_row) * 2048ul;

    float sq = 0.0f;
    for (uint d = tid; d < 2048u; d += 256u) {
        const float v = float(src[d]);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    if (simd_lid == 0u) tg_sq[simd_gid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sum_sq  = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]
                        + tg_sq[4] + tg_sq[5] + tg_sq[6] + tg_sq[7];
    const float inv_rms = rsqrt(sum_sq * (1.0f / 2048.0f) + eps);

    device bfloat* dst = y_out + ulong(out_row) * 2048ul;
    for (uint d = tid; d < 2048u; d += 256u) {
        dst[d] = sf_apply_rmsnorm_one_centered(src[d], norm_w[d], inv_rms);
    }
}

// ============================================================================
// 5. `sf_dflash_dyn_conv_prepare` & `sf_dflash_dyn_conv_finish`
//    Exact `GroupedDynamicCausalConv` (KS=2, GS=16, G=128):
//      offset=0 multiplies current `t`, offset=1 multiplies `t-1` (0 at `t==0`)!
// ============================================================================
kernel void sf_dflash_dyn_conv_prepare(
    const device bfloat*     u_in        [[buffer(0)]],
    const device bfloat*     dyn_proj    [[buffer(1)]],
    const device bfloat*     base_kernel [[buffer(2)]],
    device bfloat*           prep_out    [[buffer(3)]],
    constant SfDFlashParams& params      [[buffer(4)]],
    uint                     gid         [[thread_position_in_grid]]
) {
    const uint L     = max(1u, params.block_size); // 8
    const uint total = params.num_slots * L * 2048u;
    if (gid >= total) return;

    const uint c  = gid & 2047u;     // channel 0..2047
    const uint bl = gid >> 11;       // row 0..B*L-1
    const uint t  = bl % L;          // block pos 0..7
    const uint g  = c >> 4;          // group 0..127 (GS = 16)

    // set = 0: `dyn_proj` is [B*L, 2(set), 2(offset), 128(group)] -> offset 0 at +0, offset 1 at +128
    const float w0 = float(base_kernel[0u * 2048u + c]) + float(dyn_proj[ulong(bl) * 512ul + 0ul + ulong(g)]);
    float acc      = w0 * float(u_in[gid]);

    if (t >= 1u) {
        const float w1 = float(base_kernel[1u * 2048u + c]) + float(dyn_proj[ulong(bl) * 512ul + 128ul + ulong(g)]);
        acc = fma(w1, float(u_in[gid - 2048u]), acc);
    }
    prep_out[gid] = bfloat(acc);
}

kernel void sf_dflash_dyn_conv_finish(
    const device bfloat*     v_in        [[buffer(0)]],
    const device bfloat*     dyn_proj    [[buffer(1)]],
    const device bfloat*     base_kernel [[buffer(2)]],
    const device bfloat*     residual_in [[buffer(3)]],
    device bfloat*           h_out       [[buffer(4)]],
    constant SfDFlashParams& params      [[buffer(5)]],
    uint                     gid         [[thread_position_in_grid]]
) {
    const uint L     = max(1u, params.block_size); // 8
    const uint total = params.num_slots * L * 2048u;
    if (gid >= total) return;

    const uint c  = gid & 2047u;
    const uint bl = gid >> 11;
    const uint t  = bl % L;
    const uint g  = c >> 4;

    // set = 1: `base_kernel` set 1 starts at 2*2048; `dyn_proj` set 1 starts at +256 (offset 0) & +384 (offset 1)
    const float w0 = float(base_kernel[2u * 2048u + c]) + float(dyn_proj[ulong(bl) * 512ul + 256ul + ulong(g)]);
    float acc      = w0 * float(v_in[gid]);

    if (t >= 1u) {
        const float w1 = float(base_kernel[3u * 2048u + c]) + float(dyn_proj[ulong(bl) * 512ul + 384ul + ulong(g)]);
        acc = fma(w1, float(v_in[gid - 2048u]), acc);
    }
    h_out[gid] = bfloat(float(residual_in[gid]) + acc);
}

// ============================================================================
// 6. `sf_dflash_attn_block8` & `sf_dflash_swiglu`:
//    Fused 1-Centered q_norm/k_norm + 128-Dim NeoX RoPE + Sliding-2048 Causal GQA
//    Grid: (16, L=8, B) threadgroups of (128, 1, 1) threads (4 SIMD-groups/TG)
// ============================================================================
kernel void sf_dflash_attn_block8(
    const device bfloat*     q_raw        [[buffer(0)]],
    const device bfloat*     k_raw        [[buffer(1)]],
    const device bfloat*     v_raw        [[buffer(2)]],
    const device bfloat*     q_norm_w     [[buffer(3)]],
    const device bfloat*     k_norm_w     [[buffer(4)]],
    const device bfloat*     ctx_k_pool   [[buffer(5)]],
    const device bfloat*     ctx_v_pool   [[buffer(6)]],
    const device int32_t*    active_slots [[buffer(7)]],
    const device int32_t*    ctx_lens     [[buffer(8)]],
    device bfloat*           attn_out     [[buffer(9)]],
    constant SfDFlashParams& params       [[buffer(10)]],
    constant uint&           qkv_stride   [[buffer(11)]],
    uint3                    tg_pos       [[threadgroup_position_in_grid]],
    uint                     tid          [[thread_index_in_threadgroup]],
    uint                     simd_gid     [[simdgroup_index_in_threadgroup]],
    uint                     simd_lid     [[thread_index_in_simdgroup]]
) {
    // Threadgroup SRAM: < 5 KiB!
    threadgroup float tg_sq[4];
    threadgroup float tg_q_full[128];
    threadgroup float tg_blk_k[16 * 128];
    threadgroup float tg_blk_v[16 * 128];
    threadgroup float tg_sg_max[4];
    threadgroup float tg_sg_sum[4];
    threadgroup float tg_sg_out[4 * 128];

    const uint qh    = tg_pos.x; // 0..15
    const uint t     = tg_pos.y; // 0..7
    const uint s_idx = tg_pos.z; // 0..B-1
    const uint L     = max(1u, params.block_size);
    if (qh >= 16u || t >= L || s_idx >= params.num_slots || tid >= 128u) return;

    const uint kvh     = qh >> 3; // 8:1 GQA (0..1)
    const uint slot_id = uint(active_slots[s_idx]);
    const int32_t p_blk = max(0, ctx_lens[s_idx]); // total committed context tokens

    const ulong ld_q  = (qkv_stride > 0u) ? ulong(qkv_stride) : 2048ul;
    const ulong ld_kv = (qkv_stride > 0u) ? ulong(qkv_stride) : 256ul;

    // 1) Normalize & 128-dim NeoX RoPE on Q[s_idx*L + t, qh, 0..127] at `pos = p_blk + t`
    const uint q_row = s_idx * L + t;
    const bfloat q_bf = q_raw[ulong(q_row) * ld_q + ulong(qh) * 128ul + ulong(tid)];
    const float  qf   = float(q_bf);
    float sg_sq       = simd_sum(qf * qf);
    if (simd_lid == 0u) tg_sq[simd_gid] = sg_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float q_inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 128.0f) + params.eps);
    tg_q_full[tid] = float(sf_apply_rmsnorm_one_centered(q_bf, q_norm_w[tid], q_inv_rms));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        float lo = tg_q_full[tid];
        float hi = tg_q_full[tid + 64u];
        sf_dflash_rope128_pair(lo, hi, tid, p_blk + int32_t(t), params.rope_theta);
        tg_q_full[tid]       = float(bfloat(lo)) * params.attn_scale;
        tg_q_full[tid + 64u] = float(bfloat(hi)) * params.attn_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Normalize & 128-dim NeoX RoPE on causal block K, V `j = 0..t` (`t < 8`)
    for (uint j = 0u; j <= t; ++j) {
        const uint brow = s_idx * L + j;
        const bfloat kj_bf = k_raw[ulong(brow) * ld_kv + ulong(kvh) * 128ul + ulong(tid)];
        const bfloat vj_bf = v_raw[ulong(brow) * ld_kv + ulong(kvh) * 128ul + ulong(tid)];
        tg_blk_v[j * 128u + tid] = float(vj_bf);

        const float kjf = float(kj_bf);
        const float ksq = simd_sum(kjf * kjf);
        if (simd_lid == 0u) tg_sq[simd_gid] = ksq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float k_inv_rms = rsqrt((tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3]) * (1.0f / 128.0f) + params.eps);
        tg_blk_k[j * 128u + tid] = float(sf_apply_rmsnorm_one_centered(kj_bf, k_norm_w[tid], k_inv_rms));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            float lo = tg_blk_k[j * 128u + tid];
            float hi = tg_blk_k[j * 128u + tid + 64u];
            sf_dflash_rope128_pair(lo, hi, tid, p_blk + int32_t(j), params.rope_theta);
            tg_blk_k[j * 128u + tid]       = float(bfloat(lo));
            tg_blk_k[j * 128u + tid + 64u] = float(bfloat(hi));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3) Sliding attention ends at this query's position, p_blk + t.
    // Its t+1 causal block keys count toward the 2048-key window.
    const uint d0 = simd_lid * 4u; // 4 contiguous dims per lane (32 * 4 = 128)
    const float4 q_vec = float4(tg_q_full[d0], tg_q_full[d0 + 1u], tg_q_full[d0 + 2u], tg_q_full[d0 + 3u]);

    float4 o_vec = float4(0.0f);
    float  m_max = -INFINITY;
    float  l_sum = 0.0f;

    const uint keep_ctx  = min(uint(p_blk), 2047u - t);
    const uint ctx_start = uint(p_blk) - keep_ctx;
    const ulong ctx_layer_base = (ulong(slot_id) * 5ul + ulong(params.layer_idx)) * (2048ul * 2ul * 128ul)
                               + ulong(kvh) * 128ul + ulong(d0);

    // Split context keys across the 4 SIMD-groups (`simd_gid = 0..3`)
    for (uint c = simd_gid; c < keep_ctx; c += 4u) {
        const uint ring_idx = (ctx_start + c) & 2047u;
        const ulong off     = ctx_layer_base + ulong(ring_idx) * 256ul;
        const device bfloat* kp = ctx_k_pool + off;
        const device bfloat* vp = ctx_v_pool + off;
        const float4 kv = float4(float(kp[0]), float(kp[1]), float(kp[2]), float(kp[3]));
        const float score   = simd_sum(dot(q_vec, kv));
        const float new_max = max(m_max, score);
        const float factor  = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        const float p_exp   = exp(score - new_max);
        m_max = new_max;
        l_sum = fma(l_sum, factor, p_exp);
        const float4 vv = float4(float(vp[0]), float(vp[1]), float(vp[2]), float(vp[3]));
        o_vec = fma(o_vec, float4(factor), float4(p_exp) * vv);
    }

    // Split causal block keys `0..t` across the 4 SIMD-groups
    for (uint j = simd_gid; j <= t; j += 4u) {
        const threadgroup float* kp = tg_blk_k + j * 128u + d0;
        const threadgroup float* vp = tg_blk_v + j * 128u + d0;
        const float4 kv = float4(kp[0], kp[1], kp[2], kp[3]);
        const float score   = simd_sum(dot(q_vec, kv));
        const float new_max = max(m_max, score);
        const float factor  = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_max);
        const float p_exp   = exp(score - new_max);
        m_max = new_max;
        l_sum = fma(l_sum, factor, p_exp);
        const float4 vv = float4(vp[0], vp[1], vp[2], vp[3]);
        o_vec = fma(o_vec, float4(factor), float4(p_exp) * vv);
    }

    if (simd_lid == 0u) {
        tg_sg_max[simd_gid] = m_max;
        tg_sg_sum[simd_gid] = l_sum;
    }
    tg_sg_out[simd_gid * 128u + d0 + 0u] = o_vec.x;
    tg_sg_out[simd_gid * 128u + d0 + 1u] = o_vec.y;
    tg_sg_out[simd_gid * 128u + d0 + 2u] = o_vec.z;
    tg_sg_out[simd_gid * 128u + d0 + 3u] = o_vec.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Combine across the 4 SIMD-groups (all 128 threads combine 1 dim `tid = 0..127`)
    const float g_max = max(max(tg_sg_max[0], tg_sg_max[1]), max(tg_sg_max[2], tg_sg_max[3]));
    float total_sum = 0.0f;
    float final_o   = 0.0f;
    if (g_max > -INFINITY) {
        for (uint g = 0u; g < 4u; ++g) {
            if (tg_sg_sum[g] > 0.0f && tg_sg_max[g] > -INFINITY) {
                const float w = exp(tg_sg_max[g] - g_max);
                total_sum = fma(tg_sg_sum[g], w, total_sum);
                final_o   = fma(tg_sg_out[g * 128u + tid], w, final_o);
            }
        }
    }
    const float out_f = (total_sum > 0.0f) ? (final_o / total_sum) : 0.0f;
    attn_out[(ulong(q_row) * 16ul + ulong(qh)) * 128ul + ulong(tid)] = bfloat(out_f);
}

kernel void sf_dflash_swiglu(
    const device bfloat* gate_in    [[buffer(0)]],
    const device bfloat* up_in      [[buffer(1)]],
    device bfloat*       swiglu_out [[buffer(2)]],
    constant uint2&      gu_cfg     [[buffer(3)]],
    uint                 gid        [[thread_position_in_grid]]
) {
    const uint total = gu_cfg.x * 6144u;
    if (gid >= total) return;

    const uint row = gid / 6144u;
    const uint col = gid % 6144u;
    const ulong ld = (gu_cfg.y > 0u) ? ulong(gu_cfg.y) : 6144ul;

    const float g = float(gate_in[ulong(row) * ld + ulong(col)]);
    const float u = float(up_in[ulong(row) * ld + ulong(col)]);
    swiglu_out[gid] = bfloat(sf_silu(g) * u);
}

// ============================================================================
// 7. `sf_dflash_extract_top16` & `sf_dflash_candidate_select`:
//    Exact Vocabulary Top-16 Extraction + Markov Path & Multi-Branch Tree Selector
// ============================================================================
SF_INLINE bool sf_df_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

kernel void sf_dflash_extract_top16(
    const device float* logits_in      [[buffer(0)]],
    device int32_t*     top16_ids_out  [[buffer(1)]],
    device float*       top16_vals_out [[buffer(2)]],
    constant uint4&     topk_cfg       [[buffer(3)]],
    uint3               tg_pos         [[threadgroup_position_in_grid]],
    uint                tid            [[thread_index_in_threadgroup]],
    uint                simd_gid       [[simdgroup_index_in_threadgroup]],
    uint                simd_lid       [[thread_index_in_simdgroup]]
) {
    // 32 SIMD-groups x 16 = 512 candidates in SRAM (4 KiB total!)
    threadgroup float   tg_v[512];
    threadgroup int32_t tg_i[512];

    const uint row   = tg_pos.x;
    const uint vocab = topk_cfg.y;
    if (row >= topk_cfg.x || tid >= 1024u) return;

    const device float* row_logits = logits_in + ulong(row) * ulong(vocab);

    // Each SIMD-group (`simd_gid = 0..31`) owns a contiguous slice of `~7,760` vocab entries
    // and maintains its exact running top-16 in `top_v / top_i` across lanes `0..15`!
    const uint slice_chunks = ((vocab + 31u) / 32u + 31u) / 32u;
    const uint v_start      = simd_gid * slice_chunks * 32u;
    const uint v_end        = min(vocab, v_start + slice_chunks * 32u);

    float   run_v = -INFINITY;
    int32_t run_i = 0x7FFFFFFF;

    for (uint base = v_start; base < v_end; base += 32u) {
        const uint idx = base + simd_lid;
        float   cv = (idx < vocab) ? row_logits[idx] : -INFINITY;
        int32_t ci = (idx < vocab) ? int32_t(idx)    : 0x7FFFFFFF;

        // Fast skip: 98%+ of 32-token windows cannot beat the SIMD-group's current 16th best!
        const float min_top16 = simd_shuffle(run_v, ushort(15u));
        if (simd_max(cv) < min_top16) {
            continue;
        }

        // 1) 32-lane in-register bitonic sort of `(cv, ci)` ASCENDING so lanes 16..31 hold top-16 of window!
        for (uint k = 2u; k <= 32u; k <<= 1u) {
            for (uint j = (k >> 1u); j > 0u; j >>= 1u) {
                const float   ov = simd_shuffle_xor(cv, ushort(j));
                const int32_t oi = simd_shuffle_xor(ci, ushort(j));
                const bool upper = ((simd_lid & j) != 0u);
                const bool asc   = ((simd_lid & k) == 0u);
                const bool i_win = sf_df_better(cv, ci, ov, oi);
                // In ascending order (`asc == true`), worse goes to lower lane (`!upper`), better to `upper`
                const bool want_better = (asc == upper);
                if (i_win != want_better) {
                    cv = ov;
                    ci = oi;
                }
            }
        }

        // 2) Combine running top-16 (in lanes 0..15, descending) with new window's top-16 (in lanes 16..31, ascending)
        //    Notice `[descending 0..15, ascending 16..31]` is ALREADY a 32-element bitonic sequence!
        //    One 5-step bitonic merge sorts all 32 elements DESCENDING so lanes 0..15 hold the exact new top-16!
        float   mv = (simd_lid < 16u) ? run_v : cv;
        int32_t mi = (simd_lid < 16u) ? run_i : ci;
        for (uint j = 16u; j > 0u; j >>= 1u) {
            const float   ov = simd_shuffle_xor(mv, ushort(j));
            const int32_t oi = simd_shuffle_xor(mi, ushort(j));
            const bool upper = ((simd_lid & j) != 0u);
            const bool i_win = sf_df_better(mv, mi, ov, oi);
            // Descending: lower lane (`!upper`) keeps better (`want_better = !upper`)
            if (i_win == upper) {
                mv = ov;
                mi = oi;
            }
        }
        run_v = mv;
        run_i = mi;
    }

    if (simd_lid < 16u) {
        tg_v[simd_gid * 16u + simd_lid] = run_v;
        tg_i[simd_gid * 16u + simd_lid] = run_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 512-element Bitonic Sort descending across the 32 SIMD-groups' top-16s (first 256 threads active)
    for (uint k = 2u; k <= 512u; k <<= 1u) {
        for (uint j = (k >> 1u); j > 0u; j >>= 1u) {
            if (tid < 256u) {
                const uint low  = tid & (j - 1u);
                const uint idx0 = ((tid - low) << 1u) + low;
                const uint idx1 = idx0 ^ j;
                const bool desc = ((idx0 & k) == 0u);

                const float   v0 = tg_v[idx0], v1 = tg_v[idx1];
                const int32_t i0 = tg_i[idx0], i1 = tg_i[idx1];
                if (sf_df_better(v0, i0, v1, i1) != desc) {
                    tg_v[idx0] = v1; tg_i[idx0] = i1;
                    tg_v[idx1] = v0; tg_i[idx1] = i0;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < 16u) {
        // The compact projection concatenates two ascending ID ranges.
        // Restore the original IDs before reading the selector codebooks.
        const uint idx = uint(tg_i[tid]);
        const uint id = idx < topk_cfg.z ? idx : idx + (topk_cfg.w - vocab);
        top16_ids_out[ulong(row) * 16ul + ulong(tid)]  = int32_t(id);
        top16_vals_out[ulong(row) * 16ul + ulong(tid)] = tg_v[tid];
    }
}

kernel void sf_dflash_candidate_select(
    const device int32_t*    top16_ids      [[buffer(0)]],
    const device float*      top16_logits   [[buffer(1)]],
    const device bfloat*     proj_h         [[buffer(2)]],
    const device int32_t*    anchor_ids     [[buffer(3)]],
    const device bfloat*     pred_cb        [[buffer(4)]],
    const device bfloat*     succ_cb        [[buffer(5)]],
    device int32_t*          primary_drafts [[buffer(6)]],
    device float*            all_scores_out [[buffer(7)]],
    device int32_t*          alt_parents    [[buffer(8)]],
    device int32_t*          alt_tokens     [[buffer(9)]],
    device float*            alt_probs      [[buffer(10)]],
    constant SfDFlashParams& params         [[buffer(11)]],
    uint3                    tg_pos         [[threadgroup_position_in_grid]],
    uint                     tid            [[thread_index_in_threadgroup]],
    uint                     simd_gid       [[simdgroup_index_in_threadgroup]],
    uint                     simd_lid       [[thread_index_in_simdgroup]]
) {
    // 512 threads = 16 SIMD-groups (`simd_gid = 0..15` scores candidate `k = simd_gid`!)
    threadgroup float   tg_scores[7 * 16];
    threadgroup float   tg_probs[7 * 16];
    threadgroup uint    tg_prim_k[7];
    threadgroup int32_t tg_prim_tok[7];
    threadgroup float   tg_cum_surv[7];
    threadgroup int32_t tg_prev_tok;

    threadgroup uint    tg_fork_pos[4];
    threadgroup int32_t tg_fork_tok[4];
    threadgroup float   tg_fork_prob[4];
    threadgroup float   tg_cont_scores[16];

    const uint b = tg_pos.x;
    if (b >= params.num_slots || tid >= 512u) return;

    if (tid == 0u) {
        tg_prev_tok = anchor_ids[b];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ------------------------------------------------------------------------
    // Phase 1: Sequential 7-step Markov Primary Path Tracing (`p = 0..6`)
    // ------------------------------------------------------------------------
    float cum_surv = 1.0f;
    for (uint p = 0u; p < 7u; ++p) {
        const uint    row  = b * 7u + p;
        const int32_t prev = tg_prev_tok;
        const int32_t cid  = top16_ids[ulong(row) * 16ul + ulong(simd_gid)];

        const device bfloat* pc = pred_cb + ulong(uint(prev)) * 256ul;
        const device bfloat* sc = succ_cb + ulong(uint(cid))  * 256ul;
        const device bfloat* pj = proj_h  + ulong(row)        * 256ul;

        float acc = 0.0f;
        for (uint i = 0u; i < 8u; ++i) {
            const uint d = simd_lid + i * 32u;
            acc = fma(float(pc[d]) * float(pj[d]), float(sc[d]), acc);
        }
        const float edge  = simd_sum(acc);
        const float score = top16_logits[ulong(row) * 16ul + ulong(simd_gid)] + edge;

        if (simd_lid == 0u) {
            tg_scores[p * 16u + simd_gid]                  = score;
            all_scores_out[ulong(row) * 16ul + ulong(simd_gid)] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // SIMD-group 0 selects primary token & computes candidate softmax probabilities
        if (simd_gid == 0u) {
            const bool  live = (simd_lid < 16u);
            const float s    = live ? tg_scores[p * 16u + simd_lid] : -INFINITY;
            const float smax = simd_max(s);
            const float e    = (live && smax > -INFINITY) ? exp(s - smax) : 0.0f;
            const float esum = max(1e-12f, simd_sum(e));
            const float prob = e / esum;
            if (live) {
                tg_probs[p * 16u + simd_lid] = prob;
            }

            // Greedy argmax with lowest candidate index tie-break
            const uint pick = uint(simd_min((live && s == smax) ? int(simd_lid) : 16));
            const float win_prob = simd_shuffle(prob, ushort(pick));
            if (simd_lid == 0u) {
                const int32_t win_tok = top16_ids[ulong(row) * 16ul + ulong(pick)];
                primary_drafts[ulong(b) * 7ul + ulong(p)] = win_tok;
                tg_prim_k[p]   = pick;
                tg_prim_tok[p] = win_tok;
                tg_cum_surv[p] = cum_surv;
                tg_prev_tok    = win_tok;
                cum_surv      *= win_prob;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ------------------------------------------------------------------------
    // Phase 2: Top Secondary Branching Tree Candidates (`SpecTreePlan`-Ready!)
    //   - Nodes 0..7 in `SpecTreePlan` are `[anchor, primary_0 .. primary_6]`.
    //   - Slots 0..3 (`nodes 8..11`) are the top-4 non-primary fork candidates
    //     across `p in 0..6` ranked by `cum_surv[p] * prob(p, k)` (`parent = p` in 0..6).
    //   - Slots 4..7 (`nodes 12..15`) are 1-step Markov continuations of those top-4 forks
    //     using `pred_cb[fork_tok]` at `p + 1` (`parent = 8 + f` when `p + 1 < 7`, or
    //     next-best direct forks if `p == 6`) — guaranteed topological order `parent < node_idx`!
    // ------------------------------------------------------------------------
    if (tid == 0u) {
        bool used[7 * 16];
        for (uint idx = 0u; idx < 7u * 16u; ++idx) used[idx] = false;
        for (uint p = 0u; p < 7u; ++p) used[p * 16u + tg_prim_k[p]] = true;

        for (uint f = 0u; f < 4u; ++f) {
            float best_val = -1.0f;
            uint  best_p   = 0u;
            uint  best_k   = 1u;
            for (uint p = 0u; p < 7u; ++p) {
                const float surv = tg_cum_surv[p];
                for (uint k = 0u; k < 16u; ++k) {
                    if (used[p * 16u + k]) continue;
                    const float val = surv * tg_probs[p * 16u + k];
                    if (val > best_val) {
                        best_val = val;
                        best_p   = p;
                        best_k   = k;
                    }
                }
            }
            used[best_p * 16u + best_k] = true;
            const int32_t ftok = top16_ids[ulong(b * 7u + best_p) * 16ul + ulong(best_k)];
            tg_fork_pos[f]  = best_p;
            tg_fork_tok[f]  = ftok;
            tg_fork_prob[f] = max(0.0f, best_val);

            // SpecTreePlan node index `8 + f` attaches to parent node `best_p` (0=anchor, 1..6=primary)
            alt_parents[ulong(b) * 8ul + ulong(f)] = int32_t(best_p);
            alt_tokens[ulong(b) * 8ul + ulong(f)]  = ftok;
            alt_probs[ulong(b) * 8ul + ulong(f)]   = max(0.0f, best_val);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Score 1-step Markov continuation for each of the 4 top forks in parallel across 16 SIMD-groups
    for (uint f = 0u; f < 4u; ++f) {
        const uint next_p = tg_fork_pos[f] + 1u;
        if (next_p < 7u) {
            const uint    row  = b * 7u + next_p;
            const int32_t prev = tg_fork_tok[f];
            const int32_t cid  = top16_ids[ulong(row) * 16ul + ulong(simd_gid)];

            const device bfloat* pc = pred_cb + ulong(uint(prev)) * 256ul;
            const device bfloat* sc = succ_cb + ulong(uint(cid))  * 256ul;
            const device bfloat* pj = proj_h  + ulong(row)        * 256ul;

            float acc = 0.0f;
            for (uint i = 0u; i < 8u; ++i) {
                const uint d = simd_lid + i * 32u;
                acc = fma(float(pc[d]) * float(pj[d]), float(sc[d]), acc);
            }
            const float edge = simd_sum(acc);
            if (simd_lid == 0u) {
                tg_cont_scores[simd_gid] = top16_logits[ulong(row) * 16ul + ulong(simd_gid)] + edge;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_gid == 0u) {
                const bool  live = (simd_lid < 16u);
                const float s    = live ? tg_cont_scores[simd_lid] : -INFINITY;
                const float smax = simd_max(s);
                const float e    = (live && smax > -INFINITY) ? exp(s - smax) : 0.0f;
                const float prob = e / max(1e-12f, simd_sum(e));
                const uint  pick = uint(simd_min((live && s == smax) ? int(simd_lid) : 16));
                const float cprb = simd_shuffle(prob, ushort(pick));
                if (simd_lid == 0u) {
                    alt_parents[ulong(b) * 8ul + ulong(4u + f)] = int32_t(8u + f);
                    alt_tokens[ulong(b) * 8ul + ulong(4u + f)]  = top16_ids[ulong(row) * 16ul + ulong(pick)];
                    alt_probs[ulong(b) * 8ul + ulong(4u + f)]   = tg_fork_prob[f] * cprb;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Fork was at final position p == 6 -> emit another direct fork at p = 0 (parent = 0)
            if (tid == 0u) {
                const uint fallback_k = min(15u, f + 2u);
                const uint k_use = (fallback_k == tg_prim_k[0]) ? min(15u, fallback_k + 1u) : fallback_k;
                alt_parents[ulong(b) * 8ul + ulong(4u + f)] = 0;
                alt_tokens[ulong(b) * 8ul + ulong(4u + f)]  = top16_ids[ulong(b * 7u) * 16ul + ulong(k_use)];
                alt_probs[ulong(b) * 8ul + ulong(4u + f)]   = tg_probs[k_use];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Only the proposal head uses this one-time conversion. The verifier always
// reads the pack's original matrix. Each SIMD group quantizes 64 BF16 values.
kernel void sf_df_quant(const device bfloat2* src [[buffer(0)]],
                        device bfloat2* sb [[buffer(1)]], device uchar* dst [[buffer(2)]],
                        uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float2 x = float2(src[i]);
    float mn = simd_min(min(x.x, x.y)), mx = simd_max(max(x.x, x.y));
    float scale = max((mx - mn) / 15.0f, 1.e-20f);
    if (!lane) sb[i / 32] = bfloat2(float2(scale, mn));
    uint2 q = uint2(clamp(rint((x - mn) / scale), 0.0f, 15.0f));
    dst[i] = uchar(q.x | (q.y << 4));
}

// One SIMD group owns an affine group. Quantize against the actual rounded
// scale and bias so the optimizer sees the same grid that kernels decode.
kernel void sf_df_quant_affine(
    device const uchar* src [[buffer(0)]],
    device const bfloat2* src_sb [[buffer(1)]],
    device uchar* dst [[buffer(2)]],
    device bfloat2* dst_sb [[buffer(3)]],
    constant uint2& bits [[buffer(4)]],
    uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float2 x;
    if (bits.x == 8u) {
        const float2 s = float2(src_sb[i >> 5]);
        const float2 q = float2(reinterpret_cast<device const uchar2*>(src)[i]);
        x = float2(bfloat2(fma(q, float2(s.x), float2(s.y))));
    } else {
        x = float2(reinterpret_cast<device const bfloat2*>(src)[i]);
    }
    const float mn = simd_min(min(x.x, x.y)), mx = simd_max(max(x.x, x.y));
    const float max_q = bits.y == 4u ? 15.0f : 255.0f;
    const bfloat2 sb = bfloat2(float2(max((mx - mn) / max_q, 1.e-20f), mn));
    if (lane == 0u) dst_sb[i >> 5] = sb;
    const uint2 q = uint2(clamp(rint((x - float(sb.y)) / float(sb.x)), 0.0f, max_q));
    if (bits.y == 4u) dst[i] = uchar(q.x | (q.y << 4));
    else reinterpret_cast<device uchar2*>(dst)[i] = uchar2(q);
}

// Pack an 8 x K tile in the same lane order as the split-K Q4 reader.
kernel void sf_df_swizzle(const device uchar* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                          constant uint& K [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint lane = i % 32;
    uint n = (i / K) * 8 + ((lane >> 3) & 1) * 4 + (lane & 1) * 2;
    uint k = (i / 32 % (K / 32)) * 32 + (lane >> 4) * 4 + ((lane >> 1) & 3);
    uint base = n * (K / 2) + k / 2;
    uint z = 0;
    for (uint j = 0; j < 4; j++) {
        uint a = (src[base + j * 4] >> ((k & 1) * 4)) & 15;
        uint b = (src[base + K / 2 + j * 4] >> ((k & 1) * 4)) & 15;
        z |= (a | (b << 4)) << (j * 8);
    }
    dst[i] = z;
}

struct SfDraftNoise {
    ulong seed, pos;
    float inv_temp, temp;
    uint flags, mtp_quarters;
};

SF_INLINE bool sf_df_valid_id(int id) {
    return uint(id) < 248320u;
}

SF_INLINE float sf_df_edge_probability(float score) {
    const float peak = simd_max(score);
    // A missing predecessor or a fully masked successor list has no edges.
    // Check the bit pattern before subtracting two infinities in fast mode.
    if (as_type<uint>(peak) == as_type<uint>(-INFINITY)) return 0.f;
    const float e = exp(score - peak);
    return e / simd_sum(e);
}

// One group per (position, predecessor). The perturbation is keyed by
// vocabulary ID, never the candidate's rank or the compacted column.
kernel void sf_df_edges(const device int* ids [[buffer(0)]],
                        const device float* logits [[buffer(1)]],
                        const device bfloat* proj [[buffer(2)]],
                        const device int* anchors [[buffer(3)]],
                        const device bfloat* pred [[buffer(4)]],
                        const device bfloat* succ [[buffer(5)]],
                        const device SfDraftNoise* noise [[buffer(6)]],
                        device float* probs [[buffer(7)]], constant uint& width [[buffer(8)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16];
    uint row = group.x, prev_rank = group.y;
    bool first = row % width == 0;
    if (first && prev_rank != 0) return;
    int prev = first ? anchors[row / width] : ids[(row - 1) * 16 + prev_rank];
    int cid = ids[row * 16 + sg];
    if (sf_df_valid_id(prev) && sf_df_valid_id(cid)) {
        float acc = 0;
        for (uint d = lane; d < 256; d += 32) {
            acc = fma(float(pred[prev * 256 + d]) * float(proj[row * 256 + d]),
                      float(succ[cid * 256 + d]), acc);
        }
        float s = logits[row * 16 + sg] + simd_sum(acc);
        if (lane == 0) {
            SfDraftNoise g = noise[row];
            scores[sg] = g.flags ? fma(s, g.inv_temp, sf_philox4x32_gumbel(g.seed, g.pos, uint(cid))) : s;
        }
    } else if (lane == 0) {
        scores[sg] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = lane < 16 ? scores[lane] : -INFINITY;
        float p = sf_df_edge_probability(v);
        if (lane < 16) probs[(row * 16 + prev_rank) * 16 + lane] = p;
    }
}

// Intermediate lists are sorted by (logit desc, global token ID asc).
// Hierarchical exact top-K, one SIMD group per slice of 512 values per position.
kernel void sf_df_top32(const device float* logits [[buffer(0)]], const device int* ids [[buffer(1)]],
        device float* out [[buffer(2)]], device int* oi [[buffer(3)]], constant uint4& cfg [[buffer(4)]],
        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint K = 32;
    float v[16];
    int id[16];
    uint begin = tg.x*512u+lane;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    #pragma unroll
    for (uint i = 0; i<16; i++) {
        uint col = begin+i*32u;
        uint j = tg.y*cfg.x+col;
        v[i] = col<cfg.x?logits[j]:-INFINITY;
        if (cfg.y == 2 && tg.y == 0 && col < cfg.x) v[i] = mix(v[i], logits[7*cfg.x+j], 0.75f);
        id[i] = col<cfg.x?(cfg.y?int(col<cfg.z?col:col+cfg.w-cfg.x):ids[j]):0x7fffffff;
        if (sf_df_better(v[i], id[i], bv, bi)) {bv = v[i]; bi = id[i];}
    }
    const uint offset = (tg.y*((cfg.x+511u)>>9)+tg.x)*K;
    for (uint t = 0; t<K; t++) {
        float mv = simd_max(bv);
        int mi = simd_min(bv == mv?bi:0x7fffffff);
        if (lane == 0) { out[offset+t] = mv; oi[offset+t] = mi; }
        if (mi == bi) {
            bv = -INFINITY;
            bi = 0x7fffffff;
            #pragma unroll
            for (uint i = 0; i<16; i++) {
                if (id[i] == mi) {v[i] = -INFINITY; id[i] = 0x7fffffff;}
                if (sf_df_better(v[i], id[i], bv, bi)) {bv = v[i]; bi = id[i];}
            }
        }
    }
}

// Score one predecessor and K possible successors, matching sf_df_edges.
kernel void sf_df_edges32(const device int* ids [[buffer(0)]],
                        const device float* logits [[buffer(1)]],
                        const device bfloat* proj [[buffer(2)]],
                        const device int* anchors [[buffer(3)]],
                        const device bfloat* pred [[buffer(4)]],
                        const device bfloat* succ [[buffer(5)]],
                        const device SfDraftNoise* noise [[buffer(6)]],
                        device float* probs [[buffer(7)]], constant uint& width [[buffer(8)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint K = 32;
    threadgroup float scores[32];
    uint row = group.x, prev_rank = group.y;
    bool first = row%width == 0;
    if (first && prev_rank != 0)return;
    int prev = first?anchors[row/width]:ids[(row-1)*K+prev_rank];
    for (uint j = sg; j<K; j += 16) {
        int cid = ids[row*K+j];
        if (!sf_df_valid_id(prev) || !sf_df_valid_id(cid)) {
            if (lane == 0) scores[j] = -INFINITY;
            continue;
        }
        float s = logits[row*K+j];
        // The transition correction belongs only to the DFlash component.
        // Successors use the actual predecessor ID selected from the mixture.
        const float df_weight = 1.f - 0.25f * float(noise[row].mtp_quarters);
        if (df_weight > 0.f) {
            float acc = 0;
            for (uint d = lane; d < 256; d += 32)
                acc = fma(float(pred[prev*256+d]) * float(proj[row*256+d]), float(succ[cid*256+d]), acc);
            s += df_weight * simd_sum(acc);
        }
        if (lane == 0) {
            SfDraftNoise g = noise[row];
            scores[j] = g.flags?fma(s, g.inv_temp, sf_philox4x32_gumbel(g.seed, g.pos, uint(cid))):s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        probs[(row * K + prev_rank) * K + lane] = sf_df_edge_probability(scores[lane]);
    }
}

// Restore global IDs before candidate codebook indexing and Philox noise.
kernel void sf_df_restore_ids(device int* shortlist [[buffer(0)]],
                              device const int* mapping [[buffer(1)]],
                              constant uint& count [[buffer(2)]],
                              uint index [[thread_position_in_grid]]) {
    const uint col = uint(shortlist[index]);
    const int id = col < count ? mapping[col] : 0x7fffffff;
    shortlist[index] = sf_df_valid_id(id) ? id : 0x7fffffff;
}

// BF16 draft-only projections. A lane sees eight adjacent BF16 values.
// Preserve the BF16 boundary before normalization, SiLU and the down GEMM.
SF_INLINE float sf_df_dot4(float4 a, float4 b) {
    return fma(a.x,b.x,fma(a.y,b.y,fma(a.z,b.z,a.w*b.w)));
}
SF_INLINE float sf_df_dot8(uint4 a, uint4 b) {
    return sf_df_dot4(float4(as_type<bfloat4>(a.xy)),float4(as_type<bfloat4>(b.xy))) +
           sf_df_dot4(float4(as_type<bfloat4>(a.zw)),float4(as_type<bfloat4>(b.zw)));
}

// One (layer, token, KV head) per group. The input packet is reused for
// every pair of K/V columns. No temporary projection or head scatter pass.
kernel void sf_df_append5(
    device const uint4* x [[buffer(0)]],
    device const uint4* weights [[buffer(1)]],
    device const bfloat* norm [[buffer(2)]],
    device const int* slots [[buffer(3)]],
    device const int* positions [[buffer(4)]],
    device bfloat* keys [[buffer(5)]],
    device bfloat* values [[buffer(6)]],
    constant float2& cfg [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup bfloat raw[128];
    threadgroup float normalized[128], partial[4];
    const int pos = positions[tg.y];
    const ulong off = sf_dflash_ctx_kv_offset(uint(slots[tg.y]), tg.z, uint(pos)&2047u, tg.x);
    uint4 input[8];
    for (uint i=0; i<8; ++i) input[i] = x[tg.y*256 + 32*i + lane];
    for (uint j=sg; j<128; j+=8) {
        const uint col = (512*tg.z + 128*tg.x + j)*256;
        float k=0, v=0;
        for (uint i=0; i<8; ++i) {
            const uint p = col + 32*i + lane;
            k += sf_df_dot8(input[i], weights[p]);
            v += sf_df_dot8(input[i], weights[p+256*256]);
        }
        k = simd_sum(k);
        v = simd_sum(v);
        if (!lane) { raw[j] = bfloat(k); values[off+j] = bfloat(v); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float a = float(raw[tid]);
        float sq = simd_sum(a*a);
        if (!lane) partial[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float inv = rsqrt((partial[0]+partial[1]+partial[2]+partial[3])*(1.0f/128.0f)+cfg.x);
        normalized[tid] = float(sf_apply_rmsnorm_one_centered(raw[tid],norm[tg.z*128+tid],inv));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float lo = normalized[tid], hi = normalized[tid+64];
        sf_dflash_rope128_pair(lo,hi,tid,pos,cfg.y);
        keys[off+tid] = bfloat(lo);
        keys[off+tid+64] = bfloat(hi);
    }
}

// Gate/up and preparation of the down-projection input in a single pass.
// Each SIMD group reads two weight rows and reuses them across eight tokens.
kernel void sf_df_gate8(
    device const uint4* x [[buffer(0)]],
    device const uint4* w [[buffer(1)]],
    device bfloat* mid [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = tg.x*4+sg;
    float gate[8] = {}, up[8] = {};
    for (uint i=lane;i<256;i+=32) {
        const uint4 g = w[col*256+i], u=w[(6144+col)*256+i];
        #pragma unroll
        for (uint j=0;j<8;++j) {
            const uint4 a = x[(8*tg.y+j)*256+i];
            gate[j] += sf_df_dot8(a,g);
            up[j] += sf_df_dot8(a,u);
        }
    }
    #pragma unroll
    for (uint j=0;j<8;++j) {
        const bfloat g = bfloat(simd_sum(gate[j])), u = bfloat(simd_sum(up[j]));
        if (!lane) mid[(8*tg.y+j)*6144+col] = bfloat(sf_silu(float(g))*float(u));
    }
}

// Compact Q4 draft head. Dequantize a packet once in registers and stream
// the activation fragments through it, including both draft blocks at L=16.
template <uint Rows>
inline void sf_df_q4_dot(device const bfloat4* x, device const uint* w, device const bfloat2* sb,
                         device float* y, uint stride, uint lane, uint id, uint id2, bool tail) {
    float sums[Rows] = {}, sums2[Rows] = {};
    for (uint k = lane; k < 256u; k += 32u) {
        const float2 s = float2(sb[32u * id + (k >> 3u)]);
        const uint q = w[k + 256u * id];
        const uint4 shift(0, 4, 8, 12);
        const float4 a = fma(float4((uint4(q) >> shift) & 15u), float4(s.x), float4(s.y));
        const float4 b = fma(float4((uint4(q >> 16u) >> shift) & 15u), float4(s.x), float4(s.y));
        const float2 t = float2(sb[32u * id2 + (k >> 3u)]);
        const uint v = w[k + 256u * id2];
        const float4 c = fma(float4((uint4(v) >> shift) & 15u), float4(t.x), float4(t.y));
        const float4 d = fma(float4((uint4(v >> 16u) >> shift) & 15u), float4(t.x), float4(t.y));
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const uint i = r * 512u + 2u * k;
            sums2[r] += dot(float4(x[i]), c) + dot(float4(x[i + 1]), d);
            sums[r] += dot(float4(x[i]), a) + dot(float4(x[i + 1]), b);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float sum = simd_sum(sums[r]);
        const float sum2 = simd_sum(sums2[r]);
        if (!lane && !tail) y[r * stride + 1] = sum2;
        if (lane == 0) y[r * stride] = sum;
    }
}

kernel void sf_df_project_q4(
    device const bfloat4* x [[buffer(0)]], device const uint* w [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]], device float* y [[buffer(3)]],
    constant SfQmmParams& p [[buffer(4)]], device const uint* ids [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint col = 2 * (tg * 4u + sg);
    if (col >= p.N) return;
    const uint id = ids[col];
    const bool tail = col + 1 == p.N;
    const uint id2 = tail ? id : ids[col + 1];
    switch (p.M) {
        case 7: sf_df_q4_dot<7>(x, w, sb, y + col, p.N, lane, id, id2, tail); break;
        case 8: sf_df_q4_dot<8>(x, w, sb, y + col, p.N, lane, id, id2, tail); break;
        case 14: sf_df_q4_dot<14>(x, w, sb, y + col, p.N, lane, id, id2, tail); break;
        case 15: sf_df_q4_dot<15>(x, w, sb, y + col, p.N, lane, id, id2, tail); break;
        case 16: sf_df_q4_dot<16>(x, w, sb, y + col, p.N, lane, id, id2, tail); break;
    }
}
