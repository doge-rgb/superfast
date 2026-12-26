// ============================================================================
// kernels/sf_gdn.metal — 30-Layer GatedDeltaNet (`linear_attn`) MSL 4.1 Kernels
//
// Target Architecture: Apple M3 Ultra (`applegpu_g15d`, Metal Shading Language 4.1)
// Ground-Truth Spec:   docs/qwen4_spec.md Section 6 & Section 3.2
//
// State Pool Layouts (matching `SfGpuStatePoolLayout` in `include/sf_state.hpp`):
//   - `gdn_state_pool`: FP32 [max_slots, 30, 32, 128, 128]
//       offset(slot, layer_ord, hv) = (((slot * 30 + layer_ord) * 32) + hv) * 16384
//   - `gdn_conv_pool`:  BF16 [max_slots, 30, 3, 8192]  (chronological: 0=t-3, 1=t-2, 2=t-1)
//       offset(slot, layer_ord, tap, ch) = (((slot * 30 + layer_ord) * 3) + tap) * 8192 + ch
//
// Stride Flexibility (`SfGdnParams` pad0/pad1/pad2):
//   - `params.pad0` = `ld_qkv` (0 -> defaults to 8192; set 12352 when binding fused [M, 12352])
//   - `params.pad1` = `ld_z`   (0 -> defaults to 4096; set 12352 when binding fused [M, 12352],
//                               or `acc_stride` in `sf_gdn_commit` where 0 -> defaults to 64)
//   - `params.pad2` = `ld_ba`  (0 -> defaults to 32;   set 12352 when binding fused [M, 12352],
//                               or `slot_id` in `sf_gdn_prefill_chunk` / `mode==3` `sf_gdn_prep`)
//
// ============================================================================
// EXACT KERNEL SIGNATURES & BUFFER BINDINGS FOR `@runtime-engine`:
//
// 1) `sf_gdn_prep`
//    Causal depthwise conv1d (K=4, dim=8192; w[0]*x_{t-3} + ... + w[3]*x_t) + SiLU +
//    split q[16,128], k[16,128], v[32,128] + L2 norm (q scaled by 1/sqrt(128)) +
//    gates g = exp(-exp(A_log) * softplus(a + dt_bias)), beta = sigmoid(b).
//    Supports slot conv-ring + `SfTokenRowMeta.parent_row` tree history AND contiguous
//    prefill chunks (`params.mode == 3`, `params.pad2 = slot_id`).
//    Updates `gdn_conv_pool` directly when `params.mode == 0` (single decode) or `mode == 3`!
//      Grid:        threadgroups = (64, M, 1), threads_per_threadgroup = (128, 1, 1)
//                   (each 128-thread TG = 4 SIMD-groups processes 1 head of 128 channels;
//                    gid.x: 0..15 -> q[hk], 16..31 -> k[hk], 32..63 -> v[hv] + gates!)
//      [[buffer(0)]]  const device bfloat*         qkv_in        [M, ld_qkv]
//      [[buffer(1)]]  const device bfloat*         b_in          [M, ld_ba]
//      [[buffer(2)]]  const device bfloat*         a_in          [M, ld_ba]
//      [[buffer(3)]]  const device bfloat*         conv_weight   [8192, 4] BF16
//      [[buffer(4)]]  const device bfloat*         A_log         [32] BF16
//      [[buffer(5)]]  const device bfloat*         dt_bias       [32] BF16
//      [[buffer(6)]]  const device SfTokenRowMeta* row_meta      [M] (optional in mode==3)
//      [[buffer(7)]]  device bfloat*               gdn_conv_pool [max_slots, 30, 3, 8192]
//      [[buffer(8)]]  device bfloat*               q_norm_out    [M, 16, 128]
//      [[buffer(9)]]  device bfloat*               k_norm_out    [M, 16, 128]
//      [[buffer(10)]] device bfloat*               v_prep_out    [M, 32, 128]
//      [[buffer(11)]] device float*                g_out         [M, 32]
//      [[buffer(12)]] device float*                beta_out      [M, 32]
//      [[buffer(13)]] constant SfGdnParams&        params
//
// 2) `sf_gdn_verify_step`
//    Non-destructive register tree/batch verify (`mode == 1`) & single-step decode (`mode == 0`).
//    Loads `S_committed [128, 128]` FP32 ONCE per `(seq_idx, hv)`, steps causally along the
//    slot's active rows (`M_slot <= 64`, linear-chain in-register fast path AND exact rank-d
//    Woodbury ancestor replay for multi-branch trees via `parent_row`), applies 1-centered
//    gated RMSNorm `sf_apply_rmsnorm_gated(y, z, norm_w, inv_rms)` -> `out [M, 4096]` BF16,
//    and writes updated `S` directly back when `params.mode == 0`!
//      Grid:        threadgroups = (32, params.num_seqs, 1), threads_per_threadgroup = (256, 1, 1)
//      [[buffer(0)]]  const device bfloat*         q_norm_in     [M, 16, 128]
//      [[buffer(1)]]  const device bfloat*         k_norm_in     [M, 16, 128]
//      [[buffer(2)]]  const device bfloat*         v_prep_in     [M, 32, 128]
//      [[buffer(3)]]  const device float*          g_in          [M, 32]
//      [[buffer(4)]]  const device float*          beta_in       [M, 32]
//      [[buffer(5)]]  const device bfloat*         z_in          [M, ld_z]
//      [[buffer(6)]]  const device bfloat*         norm_weight   [128] BF16 (1-centered!)
//      [[buffer(7)]]  const device SfTokenRowMeta* row_meta      [M]
//      [[buffer(8)]]  const device int32_t*        active_slots  [num_seqs]
//      [[buffer(9)]]  device float*                gdn_state_pool[max_slots, 30, 32, 128, 128]
//      [[buffer(10)]] device bfloat*               out           [M, 4096]
//      [[buffer(11)]] constant SfGdnParams&        params
//
// 3) `sf_gdn_commit`
//    Post-verify accepted-path commit (< 5 us): zero-barrier, 100% 128B-cacheline-coalesced!
//    Commits `accepted_rows[0..K_acc-1]` for each active slot into `S_committed` (`gid.x = 0..127`
//    -> `hv = gid.x >> 2, dv_tile = gid.x & 3`, 32 Dv rows/TG = 4 Dv rows per SIMD-group, 100%
//    coalesced `dk = j*32 + simd_lid`) and updates the 3-token `gdn_conv_pool` (`gid.x = 128`)!
//      Grid:        threadgroups = (129, params.num_seqs, num_layers /*1 or 30*/),
//                   threads_per_threadgroup = (256, 1, 1)
//                   (`layer = params.layer_ord + tg_pos.z` -> pass Z=30, layer_ord=0 to commit ALL 30 layers in 1 dispatch!)
//      [[buffer(0)]]  const device bfloat*         k_norm_in     [M, 16, 128]
//      [[buffer(1)]]  const device bfloat*         v_prep_in     [M, 32, 128]
//      [[buffer(2)]]  const device float*          g_in          [M, 32]
//      [[buffer(3)]]  const device float*          beta_in       [M, 32]
//      [[buffer(4)]]  const device bfloat*         qkv_raw_in    [M, ld_qkv]
//      [[buffer(5)]]  const device int32_t*        active_slots  [num_seqs]
//      [[buffer(6)]]  const device int32_t*        accepted_rows [num_seqs, acc_stride]
//      [[buffer(7)]]  const device int32_t*        accepted_cnts [num_seqs]
//      [[buffer(8)]]  device float*                gdn_state_pool[max_slots, 30, 32, 128, 128]
//      [[buffer(9)]]  device bfloat*               gdn_conv_pool [max_slots, 30, 3, 8192]
//      [[buffer(10)]] constant SfGdnParams&        params        (pad0=ld_qkv, pad1=acc_stride)
//
// 4) `sf_gdn_prefill_chunk`
//    Fast chunked (`C=16` SRAM-tiled float Q/K, 512 threads = 16 SIMD-groups/TG, 4 lanes/Dv row
//    holding 32 FP32 state elements/lane in registers, 0 inner-loop barriers + 1-SG/token fused
//    1-centered gated RMSNorm) prefill across `L = params.M` contiguous tokens for slot
//    `slot_id = params.pad2` (run `sf_gdn_prep` with `mode == 3, pad2 = slot_id` right before!).
//      Grid:        threadgroups = (32, 1, 1), threads_per_threadgroup = (512, 1, 1)
//      [[buffer(0)]]  const device bfloat*         q_norm_in     [L, 16, 128]
//      [[buffer(1)]]  const device bfloat*         k_norm_in     [L, 16, 128]
//      [[buffer(2)]]  const device bfloat*         v_prep_in     [L, 32, 128]
//      [[buffer(3)]]  const device float*          g_in          [L, 32]
//      [[buffer(4)]]  const device float*          beta_in       [L, 32]
//      [[buffer(5)]]  const device bfloat*         z_in          [L, ld_z]
//      [[buffer(6)]]  const device bfloat*         norm_weight   [128] BF16 (1-centered!)
//      [[buffer(7)]]  device float*                gdn_state_pool[max_slots, 30, 32, 128, 128]
//      [[buffer(8)]]  device bfloat*               out           [L, 4096]
//      [[buffer(9)]]  constant SfGdnParams&        params        (M=L, pad1=ld_z, pad2=slot_id)
// ============================================================================

#include "sf_common.h"

constant uint  kGdnNumLayersConst = 30u;
constant uint  kGdnNumValHeads    = 32u;
constant uint  kGdnNumKeyHeads    = 16u;
constant uint  kGdnDim            = 128u;
constant uint  kGdnConvDim        = 8192u;
constant float kGdnInvSqrt128     = 0.08838834764831845f; // 1 / sqrt(128)

// Helper: byte/element offsets into global GDN pools
SF_INLINE ulong sf_gdn_state_offset(uint slot_id, uint layer_ord, uint hv) {
    return (((ulong(slot_id) * ulong(kGdnNumLayersConst) + ulong(layer_ord)) * ulong(kGdnNumValHeads)) + ulong(hv))
           * ulong(kGdnDim * kGdnDim);
}

SF_INLINE ulong sf_gdn_conv_base(uint slot_id, uint layer_ord) {
    return ((ulong(slot_id) * ulong(kGdnNumLayersConst) + ulong(layer_ord)) * 3ul) * ulong(kGdnConvDim);
}

// ============================================================================
// 1. `sf_gdn_prep`: Causal Short Conv1d (K=4) + SiLU + Split + L2 Norm + Gates
//    Grid: (64, M, 1) threadgroups of (128, 1, 1) threads
// ============================================================================
kernel void sf_gdn_prep(
    const device bfloat*         qkv_in        [[buffer(0)]],
    const device bfloat*         b_in          [[buffer(1)]],
    const device bfloat*         a_in          [[buffer(2)]],
    const device bfloat*         conv_weight   [[buffer(3)]],
    const device bfloat*         A_log         [[buffer(4)]],
    const device bfloat*         dt_bias       [[buffer(5)]],
    const device SfTokenRowMeta* row_meta      [[buffer(6)]],
    device bfloat*               gdn_conv_pool [[buffer(7)]],
    device bfloat*               q_norm_out    [[buffer(8)]],
    device bfloat*               k_norm_out    [[buffer(9)]],
    device bfloat*               v_prep_out    [[buffer(10)]],
    device float*                g_out         [[buffer(11)]],
    device float*                beta_out      [[buffer(12)]],
    constant SfGdnParams&        params        [[buffer(13)]],
    uint3                        tg_pos        [[threadgroup_position_in_grid]],
    uint                         tid           [[thread_index_in_threadgroup]],
    uint                         simd_gid      [[simdgroup_index_in_threadgroup]],
    uint                         simd_lid      [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sq[4];

    const uint blk_64 = tg_pos.x; // 0..63 -> 64 * 128 = 8192 channels
    const uint m      = tg_pos.y; // 0..M-1
    if (blk_64 >= 64u || m >= params.M || tid >= 128u) return;

    const uint ch     = blk_64 * 128u + tid; // 0..8191
    const ulong ld_qkv = (params.pad0 > 0u) ? ulong(params.pad0) : ulong(kGdnConvDim);
    const ulong ld_ba  = (params.pad2 > 0u && params.mode != 3u) ? ulong(params.pad2) : 32ul;

    // Resolve causal 3-token history [xm3, xm2, xm1] + current x0
    const bfloat x0_bf = qkv_in[ulong(m) * ld_qkv + ulong(ch)];
    bfloat xm1_bf = bfloat(0.0f);
    bfloat xm2_bf = bfloat(0.0f);
    bfloat xm3_bf = bfloat(0.0f);
    uint slot_id = 0u;

    if (params.mode == 3u) {
        // Contiguous prefill chunk for a single slot (`params.pad2 = slot_id`, or `row_meta[0].slot_id`)
        slot_id = params.pad2;
        const ulong cs_base = sf_gdn_conv_base(slot_id, params.layer_ord);
        xm1_bf = (m >= 1u) ? qkv_in[ulong(m - 1u) * ld_qkv + ulong(ch)]
                           : gdn_conv_pool[cs_base + 2ul * ulong(kGdnConvDim) + ulong(ch)];
        xm2_bf = (m >= 2u) ? qkv_in[ulong(m - 2u) * ld_qkv + ulong(ch)]
                           : gdn_conv_pool[cs_base + ulong(1u + m) * ulong(kGdnConvDim) + ulong(ch)];
        xm3_bf = (m >= 3u) ? qkv_in[ulong(m - 3u) * ld_qkv + ulong(ch)]
                           : gdn_conv_pool[cs_base + ulong(m) * ulong(kGdnConvDim) + ulong(ch)];
    } else {
        slot_id = uint(row_meta[m].slot_id);
        const ulong cs_base = sf_gdn_conv_base(slot_id, params.layer_ord);
        // In-place decode has exactly one token per slot. Skip the tree
        // walk and read the three history planes directly.
        const int p1 = params.mode == 0u ? -1 : row_meta[m].parent_row;
        if (p1 >= 0) {
            xm1_bf = qkv_in[ulong(uint(p1)) * ld_qkv + ulong(ch)];
            const int p2 = row_meta[p1].parent_row;
            if (p2 >= 0) {
                xm2_bf = qkv_in[ulong(uint(p2)) * ld_qkv + ulong(ch)];
                const int p3 = row_meta[p2].parent_row;
                if (p3 >= 0) {
                    xm3_bf = qkv_in[ulong(uint(p3)) * ld_qkv + ulong(ch)];
                } else {
                    xm3_bf = gdn_conv_pool[cs_base + 2ul * ulong(kGdnConvDim) + ulong(ch)];
                }
            } else {
                xm2_bf = gdn_conv_pool[cs_base + 2ul * ulong(kGdnConvDim) + ulong(ch)];
                xm3_bf = gdn_conv_pool[cs_base + 1ul * ulong(kGdnConvDim) + ulong(ch)];
            }
        } else {
            xm1_bf = gdn_conv_pool[cs_base + 2ul * ulong(kGdnConvDim) + ulong(ch)];
            xm2_bf = gdn_conv_pool[cs_base + 1ul * ulong(kGdnConvDim) + ulong(ch)];
            xm3_bf = gdn_conv_pool[cs_base + 0ul * ulong(kGdnConvDim) + ulong(ch)];
        }
    }

    // Conv1d (`w[0]` oldest t-3 .. `w[3]` current t) + SiLU
    const device bfloat* w = conv_weight + ulong(ch) * 4ul;
    const float conv_sum = float(w[0]) * float(xm3_bf)
                         + float(w[1]) * float(xm2_bf)
                         + float(w[2]) * float(xm1_bf)
                         + float(w[3]) * float(x0_bf);
    // Match MLX BF16 conv+silu output boundary before L2 normalization
    const bfloat act_bf = bfloat(sf_silu(conv_sum));
    const float  act_f  = float(act_bf);

    // Direct conv_state update for single-token non-spec decode (mode == 0)
    // and contiguous prefill chunk end (mode == 3, written once by m == M - 1)
    if (params.mode == 0u || (params.mode == 3u && m + 1u == params.M)) {
        const ulong cs_base = sf_gdn_conv_base(slot_id, params.layer_ord);
        gdn_conv_pool[cs_base + 0ul * ulong(kGdnConvDim) + ulong(ch)] = xm2_bf;
        gdn_conv_pool[cs_base + 1ul * ulong(kGdnConvDim) + ulong(ch)] = xm1_bf;
        gdn_conv_pool[cs_base + 2ul * ulong(kGdnConvDim) + ulong(ch)] = x0_bf;
    }

    if (blk_64 < 16u) {
        // Query head hk = blk_64: L2 norm + 1/sqrt(128)
        const float sg_sum = simd_sum(act_f * act_f);
        if (simd_lid == 0u) tg_sq[simd_gid] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
        const float scale_q = rsqrt(sum_sq + params.eps) * kGdnInvSqrt128;
        q_norm_out[(ulong(m) * 16ul + ulong(blk_64)) * 128ul + ulong(tid)] = bfloat(act_f * scale_q);
    } else if (blk_64 < 32u) {
        // Key head hk = blk_64 - 16: L2 norm
        const uint hk = blk_64 - 16u;
        const float sg_sum = simd_sum(act_f * act_f);
        if (simd_lid == 0u) tg_sq[simd_gid] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float sum_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
        const float scale_k = rsqrt(sum_sq + params.eps);
        k_norm_out[(ulong(m) * 16ul + ulong(hk)) * 128ul + ulong(tid)] = bfloat(act_f * scale_k);
    } else {
        // One SIMD group covers all 32 gates for the row, with contiguous
        // loads and stores instead of a single active lane in every head.
        const uint hv = blk_64 - 32u;
        v_prep_out[(ulong(m) * 32ul + ulong(hv)) * 128ul + ulong(tid)] = act_bf;
        if (hv == 0u && simd_gid == 0u) {
            const ulong a_idx = ulong(m) * ld_ba + simd_lid;
            const ulong gate_idx = ulong(m) * 32ul + simd_lid;
            const float A_exp = exp(float(A_log[simd_lid]));
            const float sp = sf_softplus(float(a_in[a_idx]) + float(dt_bias[simd_lid]));
            g_out[gate_idx] = exp(-A_exp * sp);
            beta_out[gate_idx] = sf_sigmoid(float(b_in[a_idx]));
        }
    }
}

// ============================================================================
// 2. `sf_gdn_verify_step`: Non-Destructive Register Tree/Batch Verify & Decode
//    Grid: (32, num_seqs, 1) threadgroups of (256, 1, 1) threads
//    Thread mapping: 2 threads per Dv row (dv = tid >> 1, half_k = tid & 1),
//    holding 64 FP32 state elements per thread (`S[dv, half_k*64 .. +63]`).
// ============================================================================
kernel void sf_gdn_verify_step(
    const device bfloat*         q_norm_in      [[buffer(0)]],
    const device bfloat*         k_norm_in      [[buffer(1)]],
    const device bfloat*         v_prep_in      [[buffer(2)]],
    const device float*          g_in           [[buffer(3)]],
    const device float*          beta_in        [[buffer(4)]],
    const device bfloat*         z_in           [[buffer(5)]],
    const device bfloat*         norm_weight    [[buffer(6)]],
    const device SfTokenRowMeta* row_meta       [[buffer(7)]],
    const device int32_t*        active_slots   [[buffer(8)]],
    device float*                gdn_state_pool [[buffer(9)]],
    device bfloat*               out            [[buffer(10)]],
    constant SfGdnParams&        params         [[buffer(11)]],
    uint3                        tg_pos         [[threadgroup_position_in_grid]],
    uint                         tid            [[thread_index_in_threadgroup]],
    uint                         simd_gid       [[simdgroup_index_in_threadgroup]],
    uint                         simd_lid       [[thread_index_in_simdgroup]]
) {
    // Threadgroup SRAM: < 18.5 KiB total (comfortably under 32 KiB limit!)
    threadgroup int32_t tg_slot_rows[64];
    threadgroup int32_t tg_local_parent[64];
    threadgroup uint    tg_m_slot;
    threadgroup uint    tg_is_chain;
    threadgroup float   tg_q[128];
    threadgroup bfloat  tg_k_hist[64 * 128]; // 16 KiB BF16 history for branching tree
    threadgroup float   tg_g_hist[64];
    threadgroup float   tg_kk_anc[64];
    threadgroup float   tg_kq_anc[64];
    threadgroup float   tg_norm_part[8];

    const uint hv      = tg_pos.x; // 0..31
    const uint seq_idx = tg_pos.y; // 0..num_seqs-1
    if (hv >= kGdnNumValHeads || seq_idx >= params.num_seqs || tid >= 256u) return;

    const uint hk     = hv >> 1;   // 2:1 repeat across value heads
    const uint dv     = tid >> 1;  // 0..127
    const uint half_k = tid & 1u;  // 0 -> dk 0..63, 1 -> dk 64..127
    const uint dk_off = half_k * 64u;
    const ulong ld_z  = (params.pad1 > 0u) ? ulong(params.pad1) : 4096ul;

    const int32_t target_slot = active_slots[seq_idx];

    // Thread 0 collects this slot's active rows (<= 64) and detects linear chain vs branching tree
    if (tid == 0u) {
        uint cnt = 0u;
        uint chain = 1u;
        for (uint r = 0u; r < params.M && cnt < 64u; ++r) {
            if (row_meta[r].slot_id == target_slot) {
                const int32_t g_parent = row_meta[r].parent_row;
                int32_t l_parent = -1;
                if (g_parent >= 0) {
                    for (uint j = 0u; j < cnt; ++j) {
                        if (tg_slot_rows[j] == g_parent) {
                            l_parent = int32_t(j);
                            break;
                        }
                    }
                }
                if (l_parent != int32_t(cnt) - 1) {
                    chain = 0u;
                }
                tg_slot_rows[cnt]    = int32_t(r);
                tg_local_parent[cnt] = l_parent;
                ++cnt;
            }
        }
        tg_m_slot   = cnt;
        tg_is_chain = chain;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint M_slot = tg_m_slot;
    if (M_slot == 0u) return;

    // Load `S_committed [128, 128]` FP32 ONCE from DRAM into registers
    device float* s_ptr = gdn_state_pool
                        + sf_gdn_state_offset(uint(target_slot), params.layer_ord, hv)
                        + ulong(dv) * 128ul + ulong(dk_off);
    float s_reg[64];
    for (uint j = 0u; j < 64u; j += 4u) {
        const float4 v4 = *reinterpret_cast<const device float4*>(s_ptr + j);
        s_reg[j + 0u] = v4.x;
        s_reg[j + 1u] = v4.y;
        s_reg[j + 2u] = v4.z;
        s_reg[j + 3u] = v4.w;
    }

    const bfloat w_norm = norm_weight[dv];

    if (tg_is_chain != 0u) {
        // ====================================================================
        // FAST PATH: Linear Chain / Single-Token Decode (`M_slot = 1..64`)
        // Updates `s_reg[0..63]` directly in registers!
        // ====================================================================
        for (uint step = 0u; step < M_slot; ++step) {
            const uint m = uint(tg_slot_rows[step]);
            if (tid < 128u) {
                tg_q[tid]             = float(q_norm_in[(ulong(m) * 16ul + ulong(hk)) * 128ul + ulong(tid)]);
                tg_k_hist[tid]        = k_norm_in[(ulong(m) * 16ul + ulong(hk)) * 128ul + ulong(tid)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float gt = g_in[ulong(m) * 32ul + ulong(hv)];
            const float bt = beta_in[ulong(m) * 32ul + ulong(hv)];
            const float vt = float(v_prep_in[(ulong(m) * 32ul + ulong(hv)) * 128ul + ulong(dv)]);

            float kv_part = 0.0f;
            for (uint j = 0u; j < 64u; ++j) {
                const float kj = float(tg_k_hist[dk_off + j]);
                s_reg[j] *= gt;
                kv_part = fma(s_reg[j], kj, kv_part);
            }
            const float kv_mem = kv_part + simd_shuffle_xor(kv_part, 1u);
            const float delta  = (vt - kv_mem) * bt;

            float y_part = 0.0f;
            for (uint j = 0u; j < 64u; ++j) {
                const float kj = float(tg_k_hist[dk_off + j]);
                const float qj = tg_q[dk_off + j];
                s_reg[j] = fma(delta, kj, s_reg[j]);
                y_part   = fma(s_reg[j], qj, y_part);
            }
            const float y_val = y_part + simd_shuffle_xor(y_part, 1u);

            // Fused 1-centered Gated RMSNorm across dv = 0..127
            const float sq = (half_k == 0u) ? (y_val * y_val) : 0.0f;
            const float sg_sq = simd_sum(sq);
            if (simd_lid == 0u) tg_norm_part[simd_gid] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float total_sq = tg_norm_part[0] + tg_norm_part[1] + tg_norm_part[2] + tg_norm_part[3]
                                 + tg_norm_part[4] + tg_norm_part[5] + tg_norm_part[6] + tg_norm_part[7];
            const float inv_rms = rsqrt(total_sq * (1.0f / 128.0f) + params.eps);
            if (half_k == 0u) {
                const bfloat z_gate = z_in[ulong(m) * ld_z + ulong(hv) * 128ul + ulong(dv)];
                out[ulong(m) * 4096ul + ulong(hv) * 128ul + ulong(dv)] =
                    sf_apply_rmsnorm_gated(y_val, z_gate, w_norm, inv_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Write updated `S` directly back ONLY in single-token non-spec decode (`mode == 0`)
        if (params.mode == 0u) {
            for (uint j = 0u; j < 64u; j += 4u) {
                *reinterpret_cast<device float4*>(s_ptr + j) =
                    float4(s_reg[j + 0u], s_reg[j + 1u], s_reg[j + 2u], s_reg[j + 3u]);
            }
        }
    } else {
        // ====================================================================
        // GENERAL BRANCHING TREE PATH (`M_slot <= 64`, arbitrary `parent_row`)
        // Exact matrix-free Woodbury / Rank-d Delta expansion keeping `S_0`
        // read-only in `s_reg[0..63]` and per-row `my_delta[0..63]` in registers!
        // ====================================================================
        float my_delta[64];

        for (uint step = 0u; step < M_slot; ++step) {
            const uint m = uint(tg_slot_rows[step]);
            if (tid < 128u) {
                tg_q[tid]                     = float(q_norm_in[(ulong(m) * 16ul + ulong(hk)) * 128ul + ulong(tid)]);
                tg_k_hist[step * 128u + tid]  = k_norm_in[(ulong(m) * 16ul + ulong(hk)) * 128ul + ulong(tid)];
            }
            if (tid == 0u) {
                tg_g_hist[step] = g_in[ulong(m) * 32ul + ulong(hv)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Compute head-wide dot products (k_p . k_step) and (k_p . q_step) for p <= step.
            // Assign 1 SIMD-group (32 lanes, 4 dims/lane) per p across the 8 SIMD-groups!
            for (uint p = simd_gid; p <= step; p += 8u) {
                float kk_p = 0.0f;
                float kq_p = 0.0f;
                for (uint d = simd_lid; d < 128u; d += 32u) {
                    const float kp = float(tg_k_hist[p * 128u + d]);
                    const float ks = float(tg_k_hist[step * 128u + d]);
                    const float qs = tg_q[d];
                    kk_p = fma(kp, ks, kk_p);
                    kq_p = fma(kp, qs, kq_p);
                }
                kk_p = simd_sum(kk_p);
                kq_p = simd_sum(kq_p);
                if (simd_lid == 0u) {
                    tg_kk_anc[p] = kk_p;
                    tg_kq_anc[p] = kq_p;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Base projections against read-only S_0: u0 = (S_0 * k_step)[dv], w0 = (S_0 * q_step)[dv]
            float u0_part = 0.0f;
            float w0_part = 0.0f;
            for (uint j = 0u; j < 64u; ++j) {
                const float ks = float(tg_k_hist[step * 128u + dk_off + j]);
                const float qs = tg_q[dk_off + j];
                u0_part = fma(s_reg[j], ks, u0_part);
                w0_part = fma(s_reg[j], qs, w0_part);
            }
            const float u0 = u0_part + simd_shuffle_xor(u0_part, 1u);
            const float w0 = w0_part + simd_shuffle_xor(w0_part, 1u);

            const float g_cur = tg_g_hist[step];
            const float b_cur = beta_in[ulong(m) * 32ul + ulong(hv)];
            const float v_cur = float(v_prep_in[(ulong(m) * 32ul + ulong(hv)) * 128ul + ulong(dv)]);

            // Walk strict causal ancestors backwards from parent(step) to root (-1)
            float decay  = g_cur;
            float kv_add = 0.0f;
            int32_t anc  = tg_local_parent[step];
            while (anc >= 0) {
                kv_add = fma(decay * my_delta[anc], tg_kk_anc[anc], kv_add);
                decay *= tg_g_hist[anc];
                anc    = tg_local_parent[anc];
            }
            const float kv_mem    = fma(decay, u0, kv_add);
            const float delta_cur = (v_cur - kv_mem) * b_cur;
            my_delta[step]        = delta_cur;

            // Compute y_step[dv] = (S_{step+1} * q_step)[dv]
            float y_acc  = delta_cur * tg_kq_anc[step];
            float decay2 = g_cur;
            anc          = tg_local_parent[step];
            while (anc >= 0) {
                y_acc   = fma(decay2 * my_delta[anc], tg_kq_anc[anc], y_acc);
                decay2 *= tg_g_hist[anc];
                anc     = tg_local_parent[anc];
            }
            const float y_val = fma(decay2, w0, y_acc);

            // Fused 1-centered Gated RMSNorm
            const float sq = (half_k == 0u) ? (y_val * y_val) : 0.0f;
            const float sg_sq = simd_sum(sq);
            if (simd_lid == 0u) tg_norm_part[simd_gid] = sg_sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float total_sq = tg_norm_part[0] + tg_norm_part[1] + tg_norm_part[2] + tg_norm_part[3]
                                 + tg_norm_part[4] + tg_norm_part[5] + tg_norm_part[6] + tg_norm_part[7];
            const float inv_rms = rsqrt(total_sq * (1.0f / 128.0f) + params.eps);
            if (half_k == 0u) {
                const bfloat z_gate = z_in[ulong(m) * ld_z + ulong(hv) * 128ul + ulong(dv)];
                out[ulong(m) * 4096ul + ulong(hv) * 128ul + ulong(dv)] =
                    sf_apply_rmsnorm_gated(y_val, z_gate, w_norm, inv_rms);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 3. `sf_gdn_commit`: Zero-Barrier, 100%-Coalesced Accepted-Path Commit (< 5 us)
//    Grid: (129, num_seqs, 1) threadgroups of (256, 1, 1) threads
//      gid.x in 0..127 -> 4 TGs per head (`hv = gid.x >> 2`, `dv_tile = gid.x & 3`),
//                         32 Dv rows/TG (8 SIMD-groups x 4 Dv rows/SG,
//                         `dk = j*32 + simd_lid` -> 100% 128B cache-line coalesced,
//                         reuses `k` across 4 rows, ZERO barriers!)
//      gid.x == 128    -> updates 3-token `gdn_conv_pool [3, 8192]` safely!
// ============================================================================
kernel void sf_gdn_commit(
    const device bfloat*  k_norm_in      [[buffer(0)]],
    const device bfloat*  v_prep_in      [[buffer(1)]],
    const device float*   g_in           [[buffer(2)]],
    const device float*   beta_in        [[buffer(3)]],
    const device bfloat*  qkv_raw_in     [[buffer(4)]],
    const device int32_t* active_slots   [[buffer(5)]],
    const device int32_t* accepted_rows  [[buffer(6)]],
    const device int32_t* accepted_cnts  [[buffer(7)]],
    device float*         gdn_state_pool [[buffer(8)]],
    device bfloat*        gdn_conv_pool  [[buffer(9)]],
    constant SfGdnParams& params         [[buffer(10)]],
    uint3                 tg_pos         [[threadgroup_position_in_grid]],
    uint                  tid            [[thread_index_in_threadgroup]],
    uint                  simd_gid       [[simdgroup_index_in_threadgroup]],
    uint                  simd_lid       [[thread_index_in_simdgroup]]
) {
    const uint blk       = tg_pos.x; // 0..128
    const uint seq_idx   = tg_pos.y; // 0..num_seqs-1
    const uint layer_ord = params.layer_ord + tg_pos.z;
    if (blk > 128u || seq_idx >= params.num_seqs || layer_ord >= kGdnNumLayersConst || tid >= 256u) return;

    const int32_t k_acc_i = accepted_cnts[seq_idx];
    if (k_acc_i <= 0) return;
    const uint K_acc      = uint(k_acc_i);
    const uint slot_id    = uint(active_slots[seq_idx]);
    const uint acc_stride = (params.pad1 > 0u) ? params.pad1 : 64u;
    const device int32_t* acc_ptr = accepted_rows + ulong(seq_idx) * ulong(acc_stride);

    if (blk == 128u) {
        const ulong ld_qkv  = (params.pad0 > 0u) ? ulong(params.pad0) : ulong(kGdnConvDim);
        const ulong cs_base = sf_gdn_conv_base(slot_id, layer_ord);

        for (uint c = tid; c < kGdnConvDim; c += 256u) {
            bfloat new_cs[3];
            for (uint s = 0u; s < 3u; ++s) {
                const uint hist_idx = K_acc + s;
                if (hist_idx < 3u) {
                    new_cs[s] = gdn_conv_pool[cs_base + ulong(hist_idx) * ulong(kGdnConvDim) + ulong(c)];
                } else {
                    const uint row = uint(acc_ptr[hist_idx - 3u]);
                    new_cs[s] = qkv_raw_in[ulong(row) * ld_qkv + ulong(c)];
                }
            }
            gdn_conv_pool[cs_base + 0ul * ulong(kGdnConvDim) + ulong(c)] = new_cs[0];
            gdn_conv_pool[cs_base + 1ul * ulong(kGdnConvDim) + ulong(c)] = new_cs[1];
            gdn_conv_pool[cs_base + 2ul * ulong(kGdnConvDim) + ulong(c)] = new_cs[2];
        }
        return;
    }

    // blk in 0..127: 1 SIMD-group (32 lanes) owns 4 Dv rows (`dk = j*32 + simd_lid`)
    const uint hv      = blk >> 2;                             // 0..31
    const uint dv_base = (blk & 3u) * 32u + simd_gid * 4u;     // 0..124
    const uint hk      = hv >> 1;

    device float* s_base = gdn_state_pool
                         + sf_gdn_state_offset(slot_id, layer_ord, hv)
                         + ulong(dv_base) * 128ul;

    float s_r[4][4];
    for (uint r = 0u; r < 4u; ++r) {
        device float* sr = s_base + ulong(r) * 128ul;
        s_r[r][0] = sr[0u  + simd_lid];
        s_r[r][1] = sr[32u + simd_lid];
        s_r[r][2] = sr[64u + simd_lid];
        s_r[r][3] = sr[96u + simd_lid];
    }

    for (uint step = 0u; step < K_acc; ++step) {
        const uint m = uint(acc_ptr[step]);
        const device bfloat* kp = k_norm_in + (ulong(m) * 16ul + ulong(hk)) * 128ul;
        const float k0 = float(kp[0u  + simd_lid]);
        const float k1 = float(kp[32u + simd_lid]);
        const float k2 = float(kp[64u + simd_lid]);
        const float k3 = float(kp[96u + simd_lid]);

        const float gt = g_in[ulong(m) * 32ul + ulong(hv)];
        const float bt = beta_in[ulong(m) * 32ul + ulong(hv)];
        const device bfloat* vp = v_prep_in + (ulong(m) * 32ul + ulong(hv)) * 128ul + ulong(dv_base);

        for (uint r = 0u; r < 4u; ++r) {
            s_r[r][0] *= gt; s_r[r][1] *= gt; s_r[r][2] *= gt; s_r[r][3] *= gt;
            const float kv_mem = simd_sum(fma(s_r[r][0], k0, fma(s_r[r][1], k1, fma(s_r[r][2], k2, s_r[r][3] * k3))));
            const float delta  = (float(vp[r]) - kv_mem) * bt;
            s_r[r][0] = fma(delta, k0, s_r[r][0]);
            s_r[r][1] = fma(delta, k1, s_r[r][1]);
            s_r[r][2] = fma(delta, k2, s_r[r][2]);
            s_r[r][3] = fma(delta, k3, s_r[r][3]);
        }
    }

    for (uint r = 0u; r < 4u; ++r) {
        device float* sr = s_base + ulong(r) * 128ul;
        sr[0u  + simd_lid] = s_r[r][0];
        sr[32u + simd_lid] = s_r[r][1];
        sr[64u + simd_lid] = s_r[r][2];
        sr[96u + simd_lid] = s_r[r][3];
    }
}

// ============================================================================
// 4. `sf_gdn_prefill_chunk`: Fast Chunk-16 SRAM-Tiled Register Prefill
//    Grid: (32, 1, 1) threadgroups of (512, 1, 1) threads
//    512 threads = 16 SIMD-groups; 4 lanes per Dv row (32 FP32 state elements/lane),
//    8 Dv rows per SIMD-group -> all 128 Dv rows resident in registers!
//    Processes chunks of C=16 tokens with 0 inner-loop barriers, then 1 SIMD-group
//    per token applies fused 1-centered Gated RMSNorm with 0 extra barriers!
// ============================================================================
kernel void sf_gdn_prefill_chunk(
    const device bfloat*  q_norm_in      [[buffer(0)]],
    const device bfloat*  k_norm_in      [[buffer(1)]],
    const device bfloat*  v_prep_in      [[buffer(2)]],
    const device float*   g_in           [[buffer(3)]],
    const device float*   beta_in        [[buffer(4)]],
    const device bfloat*  z_in           [[buffer(5)]],
    const device bfloat*  norm_weight    [[buffer(6)]],
    device float*         gdn_state_pool [[buffer(7)]],
    device bfloat*        out            [[buffer(8)]],
    constant SfGdnParams& params         [[buffer(9)]],
    uint3                 tg_pos         [[threadgroup_position_in_grid]],
    uint                  tid            [[thread_index_in_threadgroup]],
    uint                  simd_gid       [[simdgroup_index_in_threadgroup]],
    uint                  simd_lid       [[thread_index_in_simdgroup]]
) {
    // Threadgroup SRAM: 8192 + 8192 + 8192 + 128 = 24,704 B (< 32 KiB!)
    threadgroup float tg_q[16 * 128];
    threadgroup float tg_k[16 * 128];
    threadgroup float tg_y[16 * 128];
    threadgroup float tg_g[16];
    threadgroup float tg_b[16];

    const uint hv = tg_pos.x; // 0..31
    if (hv >= kGdnNumValHeads || tid >= 512u || params.M == 0u) return;

    const uint L       = params.M;
    const uint hk      = hv >> 1;
    const uint slot_id = params.pad2;
    const ulong ld_z   = (params.pad1 > 0u) ? ulong(params.pad1) : 4096ul;

    // 4 lanes per Dv row (lane_k = 0..3 owns 32 contiguous Dk cols), 8 Dv rows per SIMD-group
    const uint lane_k = simd_lid & 3u;
    const uint row_sg = simd_lid >> 2; // 0..7
    const uint dv     = simd_gid * 8u + row_sg; // 0..127
    const uint dk_off = lane_k * 32u;

    device float* s_ptr = gdn_state_pool
                        + sf_gdn_state_offset(slot_id, params.layer_ord, hv)
                        + ulong(dv) * 128ul + ulong(dk_off);
    float s_reg[32];
    for (uint j = 0u; j < 32u; j += 4u) {
        const float4 v4 = *reinterpret_cast<const device float4*>(s_ptr + j);
        s_reg[j + 0u] = v4.x;
        s_reg[j + 1u] = v4.y;
        s_reg[j + 2u] = v4.z;
        s_reg[j + 3u] = v4.w;
    }

    // Preload 4 norm weights per lane for the 1-SG-per-token fused RMSNorm phase
    const uint norm_d0 = simd_lid * 4u;
    const bfloat nw0 = norm_weight[norm_d0 + 0u];
    const bfloat nw1 = norm_weight[norm_d0 + 1u];
    const bfloat nw2 = norm_weight[norm_d0 + 2u];
    const bfloat nw3 = norm_weight[norm_d0 + 3u];

    for (uint t0 = 0u; t0 < L; t0 += 16u) {
        const uint C = min(16u, L - t0);
        const uint total_qk = C * 128u;

        // Cooperative chunk prefetch of Q, K (pre-cast to float!) and gates into SRAM
        for (uint idx = tid; idx < total_qk; idx += 512u) {
            const uint c = idx >> 7;
            const uint d = idx & 127u;
            const ulong qk_idx = (ulong(t0 + c) * 16ul + ulong(hk)) * 128ul + ulong(d);
            tg_q[idx] = float(q_norm_in[qk_idx]);
            tg_k[idx] = float(k_norm_in[qk_idx]);
        }
        if (tid < C) {
            const ulong gb_idx = ulong(t0 + tid) * 32ul + ulong(hv);
            tg_g[tid] = g_in[gb_idx];
            tg_b[tid] = beta_in[gb_idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Zero-barrier inner loop over C <= 16 tokens
        for (uint c = 0u; c < C; ++c) {
            const float gt = tg_g[c];
            const float bt = tg_b[c];
            const float vt = float(v_prep_in[(ulong(t0 + c) * 32ul + ulong(hv)) * 128ul + ulong(dv)]);
            const threadgroup float* kc_ptr = tg_k + c * 128u + dk_off;
            const threadgroup float* qc_ptr = tg_q + c * 128u + dk_off;

            float kv_part = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                s_reg[j] *= gt;
                kv_part = fma(s_reg[j], kc_ptr[j], kv_part);
            }
            kv_part += simd_shuffle_xor(kv_part, 1u);
            kv_part += simd_shuffle_xor(kv_part, 2u);

            const float delta = (vt - kv_part) * bt;

            float y_part = 0.0f;
            for (uint j = 0u; j < 32u; ++j) {
                s_reg[j] = fma(delta, kc_ptr[j], s_reg[j]);
                y_part   = fma(s_reg[j], qc_ptr[j], y_part);
            }
            y_part += simd_shuffle_xor(y_part, 1u);
            y_part += simd_shuffle_xor(y_part, 2u);

            if (lane_k == 0u) {
                tg_y[c * 128u + dv] = y_part;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel fused 1-centered Gated RMSNorm: SIMD-group `c = simd_gid` owns token `t0 + c`!
        if (simd_gid < C) {
            const uint c = simd_gid;
            const float y0 = tg_y[c * 128u + norm_d0 + 0u];
            const float y1 = tg_y[c * 128u + norm_d0 + 1u];
            const float y2 = tg_y[c * 128u + norm_d0 + 2u];
            const float y3 = tg_y[c * 128u + norm_d0 + 3u];

            const float sq = fma(y0, y0, fma(y1, y1, fma(y2, y2, y3 * y3)));
            const float inv_rms = rsqrt(simd_sum(sq) * (1.0f / 128.0f) + params.eps);

            const ulong z_base = ulong(t0 + c) * ld_z + ulong(hv) * 128ul + ulong(norm_d0);
            const ulong o_base = ulong(t0 + c) * 4096ul + ulong(hv) * 128ul + ulong(norm_d0);
            out[o_base + 0u] = sf_apply_rmsnorm_gated(y0, z_in[z_base + 0u], nw0, inv_rms);
            out[o_base + 1u] = sf_apply_rmsnorm_gated(y1, z_in[z_base + 1u], nw1, inv_rms);
            out[o_base + 2u] = sf_apply_rmsnorm_gated(y2, z_in[z_base + 2u], nw2, inv_rms);
            out[o_base + 3u] = sf_apply_rmsnorm_gated(y3, z_in[z_base + 3u], nw3, inv_rms);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store updated FP32 state S ONCE back to DRAM
    for (uint j = 0u; j < 32u; j += 4u) {
        *reinterpret_cast<device float4*>(s_ptr + j) =
            float4(s_reg[j + 0u], s_reg[j + 1u], s_reg[j + 2u], s_reg[j + 3u]);
    }
}

// In-place decode has exactly one row per active slot. Four lanes own a
// value channel, so each pass transfers adjacent float4 vectors of S. No
// tree metadata walk, delta history or per-step threadgroup copies.
kernel void sf_gdn_decode_inplace(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const float* g [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device const bfloat* z [[buffer(5)]],
    device const bfloat* norm [[buffer(6)]],
    device const int* slots [[buffer(8)]],
    device float4* state [[buffer(9)]],
    device bfloat* out [[buffer(10)]],
    constant SfGdnParams& p [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[16];
    const uint hv = tg.x, m = tg.y;
    const uint channel = tid >> 2, part = tid & 3u;
    const uint elem = m * 4096u + hv * 128u + channel;
    const uint head = (m * 16u + (hv >> 1)) * 128u + part * 4u;
    const ulong base = ((ulong(slots[m]) * 30ul + p.layer_ord) * 32ul + hv) * 4096ul
                     + channel * 32u + part;
    const float decay = g[m * 32u + hv];
    float4 s[8], key[8], query[8];
    float kv = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        key[i] = float4(*reinterpret_cast<device const bfloat4*>(k + head + i * 16u));
        query[i] = float4(*reinterpret_cast<device const bfloat4*>(q + head + i * 16u));
        s[i] = state[base + 4u * i] * decay;
        kv += dot(s[i], key[i]);
    }
    kv += simd_shuffle_xor(kv, 1u);
    kv += simd_shuffle_xor(kv, 2u);
    const float delta = (float(v[elem]) - kv) * beta[m * 32u + hv];
    float y = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const float4 next = fma(key[i], float4(delta), s[i]);
        state[base + 4u * i] = next;
        y += dot(next, query[i]);
    }
    y += simd_shuffle_xor(y, 1u);
    y += simd_shuffle_xor(y, 2u);
    const float sq = simd_sum(part == 0u ? y * y : 0.0f);
    if (lane == 0u) partial[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sum_sq = simd_sum(lane < 16u ? partial[lane] : 0.0f);
    if (part == 0u) {
        const float inv_rms = rsqrt(sum_sq * (1.0f / 128.0f) + p.eps);
        const uint z_ld = p.pad1 > 0u ? p.pad1 : 4096u;
        out[elem] = sf_apply_rmsnorm_gated(y, z[m * z_ld + hv * 128u + channel], norm[channel], inv_rms);
    }
}
