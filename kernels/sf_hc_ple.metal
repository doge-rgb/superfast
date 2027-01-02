#include "sf_common.h"
// ============================================================================
// kernels/sf_hc_ple.metal — 4-Stream Gated Hyper-Connections (`Qwen4ExpGatedResidual`)
//                           & Layer-1 Per-Layer N-Gram Embedding (`layers.1.ple`)
//
// Cross-checked bit-for-bit against `docs/qwen4_spec.md` Sections 3, 4, and 5:
//   - ALL RMSNorms in HC and PLE are ZERO-CENTERED (`(1.0f + float(w)) * inv_rms`)
//     with `group_size = 2048` (each of the 4 streams of 2048 normalized independently!).
//   - Multi-TG decomposition saturates ALL 80 M3 Ultra GPU cores even at `M = 1`
//     (`65` TGs on `down+inj`, `512` TGs on `up+mix`), while multi-row `M = 1..8`
//     register blocking streams `W_down` and `W_up` from DRAM ONCE across 8 tokens!
//
// ============================================================================
// EXACT KERNEL ENTRYPOINTS & BUFFER BINDINGS FOR `@runtime-engine`:
//
// --- PART A: 4-STREAM HYPER-CONNECTIONS (Every Layer Attn & MLP + Final Readout) ---
//
// `SfHcWeightMeta` (`16` bytes, passed in `constant` buffer for HC projection dtypes):
//   `{ uint32_t down_bits, uint32_t down_gs, uint32_t up_bits, uint32_t up_gs }`
//   (Note: `W_inj [4, 8192]` always shares `(down_bits, down_gs)` in Qwen4 & MTP!)
//
// 1) `sf_hc_norm_8192`: Zero-centered `group_size=2048` RMSNorm `H [M, 8192] -> U [M, 8192]`
//    - Grid: `(4, M, 1)`, Threads/TG: `(256, 1, 1)`
//    - `[[buffer(0)]]` `device const bfloat* H`       `[M, 8192]`
//    - `[[buffer(1)]]` `device const bfloat* norm_w`  `[8192]` (0-centered `1 + w`)
//    - `[[buffer(2)]]` `device bfloat*       U_out`   `[M, 8192]`
//    - `[[buffer(3)]]` `constant SfHcParams& p`
//
// 2) `sf_hc_down_silu_inj`: Fused `m = bf16(silu(0.25 * (U @ W_down^T)))` `[M, 256]`
//                           AND (when `p.has_inject != 0`) `alpha = 2 * sigmoid(0.25 * (U @ W_inj^T))` `[M, 4]`
//    - Grid: `( p.has_inject ? 65 : 64, (M + 7) / 8, 1 )`, Threads/TG: `(128, 1, 1)` (4 SGs)
//    - `[[buffer(0)]]` `device const bfloat*      U`       `[M, 8192]`
//    - `[[buffer(1)]]` `device const uchar*       w_down`  `[256, 8192]` Row-Major
//    - `[[buffer(2)]]` `device const bfloat2*     sb_down` `[256, 8192/G]` (dummy ok if BF16)
//    - `[[buffer(3)]]` `device const uchar*       w_inj`   `[4, 8192]` Row-Major (dummy ok if `has_inject == 0`)
//    - `[[buffer(4)]]` `device const bfloat2*     sb_inj`  `[4, 8192/G]` (dummy ok if `has_inject == 0` or BF16)
//    - `[[buffer(5)]]` `device bfloat*            m_out`   `[M, 256]`
//    - `[[buffer(6)]]` `device float*             inj_out` `[M, 4]` (dummy ok if `has_inject == 0`)
//    - `[[buffer(7)]]` `constant SfHcParams&      p`
//    - `[[buffer(8)]]` `constant SfHcWeightMeta&  wm`
//
// 3) `sf_hc_up_gate_mix`: Fused `g_up = sigmoid(m @ W_up^T)` + 4-stream average
//                         `x_mixed[d] = bf16(0.25 * sum_{s=0..3} g_up[s,d] * U[s,d])` `[M, 2048]`
//                         + optional zero-overhead DFlash2 tap capture into `taps [M, 5, 2048]`!
//    - Grid: `(512, (M + 7) / 8, 1)`, Threads/TG: `(128, 1, 1)` (4 SGs -> 4 output dims `d` per TG)
//    - `[[buffer(0)]]` `device const bfloat*      U`         `[M, 8192]`
//    - `[[buffer(1)]]` `device const bfloat*      m_in`      `[M, 256]`
//    - `[[buffer(2)]]` `device const uchar*       w_up`      `[8192, 256]` Row-Major
//    - `[[buffer(3)]]` `device const bfloat2*     sb_up`     `[8192, 256/G]` (dummy ok if BF16)
//    - `[[buffer(4)]]` `device bfloat*            mixed_out` `[M, 2048]`
//    - `[[buffer(5)]]` `device bfloat*            tap_out`   `[M, 5, 2048]` (written when `p.capture_slot < 5`; dummy ok when `0xFFFFFFFFu`)
//    - `[[buffer(6)]]` `constant SfHcParams&      p`
//    - `[[buffer(7)]]` `constant SfHcWeightMeta&  wm`
//
// 4) `sf_hc_mix_and_inject`: Single-dispatch convenience entrypoint (fuses `hc_norm + W_down + W_inj + W_up + mix`
//                            completely inside `17 KiB` threadgroup SRAM — great for batched `M >= 64` prefill!)
//    - Grid: `(M, 1, 1)`, Threads/TG: `(256, 1, 1)`
//    - `[[buffer(0)]]` `H [M, 8192]`, `[[buffer(1)]]` `norm_w [8192]`,
//    - `[[buffer(2)]]` `w_down`, `[[buffer(3)]]` `sb_down`, `[[buffer(4)]]` `w_inj`, `[[buffer(5)]]` `sb_inj`,
//    - `[[buffer(6)]]` `w_up`,   `[[buffer(7)]]` `sb_up`,
//    - `[[buffer(8)]]` `mixed_out [M, 2048]`, `[[buffer(9)]]` `inj_out [M, 4]`, `[[buffer(10)]]` `tap_out [M, 5, 2048]`,
//    - `[[buffer(11)]]` `constant SfHcParams& p`, `[[buffer(12)]]` `constant SfHcWeightMeta& wm`
//
// 5) `sf_hc_inject_add`: Post-branch residual `H[m, s*2048 + d] += branch[m, d] * inj_w[m, s]` (`s = 0..3`)
//                        with optional `stream_mean` output for Exp-model fixtures.
//                        Qwen4 MoE takes its taps from the next attention mix.
//    - Grid: `(8, M, 1)`, Threads/TG: `(256, 1, 1)`
//    - `[[buffer(0)]]` `device bfloat*       H`       `[M, 8192]` (in-place update!)
//    - `[[buffer(1)]]` `device const bfloat* branch`  `[M, 2048]`
//    - `[[buffer(2)]]` `device const float*  inj_w`   `[M, 4]`
//    - `[[buffer(3)]]` `device bfloat*       tap_out` `[M, 5, 2048]` (dummy ok when `p.capture_slot == 0xFFFFFFFFu`)
//    - `[[buffer(4)]]` `constant SfHcParams& p`       (`p.M`, `p.capture_slot = 0..4` on MLP of `L={19,23,27,31,35}` else `0xFFFFFFFFu`)
//
// --- PART B: LAYER-1 PER-LAYER N-GRAM EMBEDDING (`layers.1.ple`, before `layers.1.attn_hc`) ---
//
// 6) `sf_ple_gather`: 16-head Int64 N-Gram Hash + 160M-row Gather -> `ple_emb [M, 2048]`
//    - Grid: `(M, 1, 1)`, Threads/TG: `(256, 1, 1)`
//    - `[[buffer(0)]]` `device const int32_t*        token_ids`   `[M]`
//    - `[[buffer(1)]]` `device const SfTokenRowMeta* row_meta`    `[M]` (uses `tok_prev1`, `tok_prev2` + EOS `248044` guard)
//    - `[[buffer(2)]]` `device const uchar*          ple_table`   Consolidated `[160003584, 128]` (Q4, Q8 or BF16)
//    - `[[buffer(3)]]` `device const bfloat2*        ple_sb`      `[160003584, 128/group_size]` (dummy for BF16)
//    - `[[buffer(4)]]` `constant const long*         multipliers` `[3]`
//    - `[[buffer(5)]]` `constant const long*         vocab_sizes` `[16]`
//    - `[[buffer(6)]]` `constant const long*         offsets`     `[16]`
//    - `[[buffer(7)]]` `device bfloat*               ple_emb_out` `[M, 2048]`
//    - `[[buffer(8)]]` `constant SfPleParams&        p`
//
// 7) `sf_ple_gate_norm`: Fuses `norm_key(keys_raw)` + `norm_query(H)` + signed-sqrt stream gate
//                        `G_s = sigmoid(sign(g)*sqrt(max(|g|, 1e-6))) * V` + `C_in = norm_conv(G)`!
//    - Grid: `(4, M, 1)`, Threads/TG: `(256, 1, 1)`
//    - `[[buffer(0)]]` `device const bfloat* keys_raw`     `[M, 8192]` (`ple_emb @ key_proj^T`)
//    - `[[buffer(1)]]` `device const bfloat* values`       `[M, 2048]` (`ple_emb @ val_proj^T`)
//    - `[[buffer(2)]]` `device const bfloat* H`            `[M, 8192]`
//    - `[[buffer(3)]]` `device const bfloat* norm_key_w`   `[8192]` (0-centered, group=2048)
//    - `[[buffer(4)]]` `device const bfloat* norm_query_w` `[8192]` (0-centered, group=2048)
//    - `[[buffer(5)]]` `device const bfloat* norm_conv_w`  `[8192]` (0-centered, group=2048)
//    - `[[buffer(6)]]` `device bfloat*       gated_out`    `[M, 8192]` (`G`)
//    - `[[buffer(7)]]` `device bfloat*       conv_in_out`  `[M, 8192]` (`C_in = norm_conv(G)`)
//    - `[[buffer(8)]]` `constant SfPleParams& p`
//
// 8) `sf_ple_dilated_conv_add`: Causal Dilated Conv1d (`K=4, d=3`, `w[0]` -> `t-9`, `w[3]` -> `t`) + `silu`
//                               + fused `H[m] += gated[m] + conv_out[m]`!
//    Set pad0 = 0x80000000 for one-row-per-slot in-place decode and commit.
//    Supports BOTH tree/batch decode via `SfTokenRowMeta.parent_row` (`is_prefill_chunk == 0`)
//    AND contiguous prefill chunks for a single slot (`is_prefill_chunk != 0`, `slot_id = p.pad0 >> 1`).
//    - Grid: `(32, M, 1)`, Threads/TG: `(256, 1, 1)` (256 threads * 1 elem = 256 channels/TG; 32 * 256 = 8192)
//    - `[[buffer(0)]]` `device bfloat*               H`          `[M, 8192]` (in-place `H += gated + conv`!)
//    - `[[buffer(1)]]` `device const bfloat*         gated`      `[M, 8192]`
//    - `[[buffer(2)]]` `device const bfloat*         conv_in`    `[M, 8192]`
//    - `[[buffer(3)]]` `device const bfloat*         conv_w`     `[8192, 4]` (`w[c*4 + 0..3]`)
//    - `[[buffer(4)]]` `device bfloat*               conv_state` `[max_slots, 9, 8192]` (`0` = `t_root-9` .. `8` = `t_root-1`)
//    - `[[buffer(5)]]` `device const SfTokenRowMeta* row_meta`   `[M]` (ignored when `p.pad0 & 1` prefill mode)
//    - `[[buffer(6)]]` `constant SfPleParams&        p`          (`p.pad0`: bit 0 = prefill, bits 1..30 = slot, bit 31 = in-place decode)
//
// 9) `sf_ple_commit`: Updates 9-token chronological `conv_state [slot_id, 9, 8192]` along accepted path!
//    - Grid: `(32, 1, 1)`, Threads/TG: `(256, 1, 1)` (one call per slot, or `grid.y = num_commits`!)
//    - `[[buffer(0)]]` `device bfloat*       conv_state`    `[max_slots, 9, 8192]`
//    - `[[buffer(1)]]` `device const bfloat* conv_in`       `[M, 8192]`
//    - `[[buffer(2)]]` `device const int32_t* accepted_rows` `[num_accepted]` (if `is_contiguous_range != 0`, uses `[0..num_accepted-1]` directly!)
//    - `[[buffer(3)]]` `constant uint4&      commit_cfg`    `{slot_id, num_accepted, total_M, is_contiguous_range}`
// ============================================================================

struct SfHcWeightMeta {
    uint32_t down_bits; // 4, 8, or 16 (also applies to W_inj [4, 8192])
    uint32_t down_gs;   // 64, 128, or 0
    uint32_t up_bits;   // 4, 8, or 16
    uint32_t up_gs;     // 64, 128, or 0
};

// Reuse exact 1..8 row-major dot helper for HC projections
SF_INLINE void sf_hc_dot_rows(
    device const bfloat* x_base,
    uint ld_x,
    uint m_cnt,
    device const uchar* w_rm,
    device const bfloat2* sb,
    ulong n,
    uint K,
    uint quant_bits,
    uint group_size,
    uint lane,
    thread float (&acc)[8]
) {
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;

    if (quant_bits == 4u) {
        const ulong u32_per_row = ulong(K >> 3);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row = reinterpret_cast<device const uint*>(w_rm) + n * u32_per_row;
        device const bfloat2* sb_row = sb + n * grp_per_row;
        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint pk = w_row[k0 >> 3];
                const bfloat2 sbv = sb_row[k0 / group_size];
                const float sc = float(sbv.x), bi = float(sbv.y);
                for (uint m = 0u; m < m_cnt; ++m) {
                    device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                    bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                    bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                    float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                    float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                    float q_sum = fma(fx0, float(pk & 0xFu), fma(fx1, float((pk >> 4) & 0xFu),
                                  fma(fx2, float((pk >> 8) & 0xFu), fx3 * float((pk >> 12) & 0xFu)))) +
                                  fma(fx4, float((pk >> 16) & 0xFu), fma(fx5, float((pk >> 20) & 0xFu),
                                  fma(fx6, float((pk >> 24) & 0xFu), fx7 * float((pk >> 28) & 0xFu))));
                    float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                    acc[m] = fma(q_sum, sc, fma(x_sum, bi, acc[m]));
                }
            }
        }
    } else if (quant_bits == 8u) {
        const ulong u32_per_row = ulong(K >> 2);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row = reinterpret_cast<device const uint*>(w_rm) + n * u32_per_row;
        device const bfloat2* sb_row = sb + n * grp_per_row;
        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint2 pk = *reinterpret_cast<device const uint2*>(w_row + (k0 >> 2));
                const bfloat2 sbv = sb_row[k0 / group_size];
                const float sc = float(sbv.x), bi = float(sbv.y);
                for (uint m = 0u; m < m_cnt; ++m) {
                    device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                    bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                    bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                    float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                    float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                    float q_sum = fma(fx0, float(pk.x & 0xFFu), fma(fx1, float((pk.x >> 8) & 0xFFu),
                                  fma(fx2, float((pk.x >> 16) & 0xFFu), fx3 * float((pk.x >> 24) & 0xFFu)))) +
                                  fma(fx4, float(pk.y & 0xFFu), fma(fx5, float((pk.y >> 8) & 0xFFu),
                                  fma(fx6, float((pk.y >> 16) & 0xFFu), fx7 * float((pk.y >> 24) & 0xFFu))));
                    float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                    acc[m] = fma(q_sum, sc, fma(x_sum, bi, acc[m]));
                }
            }
        }
    } else {
        device const bfloat* w_row = reinterpret_cast<device const bfloat*>(w_rm) + n * ulong(K);
        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 0u);
                bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 4u);
                float fw0 = float(w0.x), fw1 = float(w0.y), fw2 = float(w0.z), fw3 = float(w0.w);
                float fw4 = float(w1.x), fw5 = float(w1.y), fw6 = float(w1.z), fw7 = float(w1.w);
                for (uint m = 0u; m < m_cnt; ++m) {
                    device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                    bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                    bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                    acc[m] += fma(float(x0.x), fw0, fma(float(x0.y), fw1, fma(float(x0.z), fw2, float(x0.w) * fw3))) +
                              fma(float(x1.x), fw4, fma(float(x1.y), fw5, fma(float(x1.z), fw6, float(x1.w) * fw7)));
                }
            }
        }
    }
    for (uint m = 0u; m < m_cnt; ++m) acc[m] = simd_sum(acc[m]);
}

// ============================================================================
// 1. Multi-TG 80-Core Parallel Hyper-Connection Kernels
// ============================================================================
// Gather the final hidden rows in packed order, independent of physical slot.
// Four groups of 256 threads copy 8192 BF16 payloads per sequence.
kernel void sf_prefill_gather_last(
    device const uint4* H     [[buffer(0)]],
    device const uint4* spans [[buffer(1)]],
    device uint4*       dest  [[buffer(2)]],
    uint2               gid   [[thread_position_in_grid]]
) {
    const uint4 span = spans[gid.y]; // slot, first row, count, linear
    const uint last = span.y + span.z - 1u;
    dest[gid.y * 1024u + gid.x] = H[last * 1024u + gid.x];
}

kernel void sf_hc_norm_8192(
    device const bfloat* H      [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device bfloat*       U_out  [[buffer(2)]],
    constant SfHcParams& p      [[buffer(3)]],
    uint2                tg_id  [[threadgroup_position_in_grid]],
    uint                 sg_id  [[simdgroup_index_in_threadgroup]],
    uint                 lane   [[thread_index_in_simdgroup]],
    uint                 tid    [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sq[8];

    const uint stream = tg_id.x; // 0..3
    const uint row    = tg_id.y; // 0..M-1
    if (stream >= 4u || row >= p.M) return;

    const uint off = stream * 2048u + tid * 8u;
    device const bfloat* h_row = H + ulong(row) * 8192ul;
    bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(h_row + off + 0u);
    bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(h_row + off + 4u);

    float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
    float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
    float sq = fma(fx0, fx0, fma(fx1, fx1, fma(fx2, fx2, fx3 * fx3))) +
               fma(fx4, fx4, fma(fx5, fx5, fma(fx6, fx6, fx7 * fx7)));

    sq = simd_sum(sq);
    if (lane == 0u) sm_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) +
                     (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
    const float inv_rms = rsqrt(total_sq * (1.0f / 2048.0f) + p.eps);

    bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 0u);
    bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 4u);

    device bfloat4* u_dst = reinterpret_cast<device bfloat4*>(U_out + ulong(row) * 8192ul + off);
    u_dst[0] = bfloat4(sf_apply_rmsnorm_zero_centered(x0.x, w0.x, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x0.y, w0.y, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x0.z, w0.z, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x0.w, w0.w, inv_rms));
    u_dst[1] = bfloat4(sf_apply_rmsnorm_zero_centered(x1.x, w1.x, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x1.y, w1.y, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x1.z, w1.z, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x1.w, w1.w, inv_rms));
}

// BF16, Q4_G64 and Q8_G64 narrow HC projections. Splitting a long K=8192 over four SIMD
// groups keeps enough threadgroups resident even for a single 4-row tile.
// The extra four columns compute the injection gate in the same dispatch.
template<bool Q8>
kernel void sf_hc_down_split_impl(
    device const bfloat4* u        [[buffer(0)]],
    device const uint*    w_down   [[buffer(1)]],
    device const bfloat2* sb_down  [[buffer(2)]],
    device const uint*    w_inj    [[buffer(3)]],
    device const bfloat2* sb_inj   [[buffer(4)]],
    device bfloat*        low_rank [[buffer(5)]],
    device float*         inj_out  [[buffer(6)]],
    constant SfHcParams&  p        [[buffer(7)]],
    constant SfHcWeightMeta& wm    [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float partials[4][4];
    const bool down = tg.x < 256u;
    const uint n = down ? tg.x : tg.x - 256u;
    const uint m = tg.y * 4u;
    device const uint* w = (down ? w_down : w_inj) + n * (Q8 ? 2048u : 1024u);
    device const bfloat2* sb = (down ? sb_down : sb_inj) + n * 128u;
    float acc[4] = {};
    // Match the fused Q8 residual kernel's one stream per SIMD group.
    for (uint step = 0; step < 8u; ++step) {
        const uint k = Q8 ? sg * 256u + step * 32u + lane : tid + step * 128u;
        if (!Q8 && wm.down_bits == 16u) {
            device const bfloat4* row = reinterpret_cast<device const bfloat4*>(down ? w_down : w_inj)
                                      + n * 2048u + 2u * k;
            const float4 a = float4(row[0]), b = float4(row[1]);
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                const uint i = min(p.M - 1u, m + j) * 2048u + 2u * k;
                acc[j] += dot(float4(u[i]), a) + dot(float4(u[i+1]), b);
            }
            continue;
        }
        const float2 s = float2(sb[k >> 3]);
        float4 a, b;
        if (Q8) {
            const uint2 q = reinterpret_cast<device const uint2*>(w)[k];
            a = float4(as_type<uchar4>(q.x));
            b = float4(as_type<uchar4>(q.y));
        } else {
            const uint q = w[k];
            const uint4 shift = uint4(0, 4, 8, 12);
            a = float4((uint4(q) >> shift) & 15u);
            b = float4((uint4(q >> 16) >> shift) & 15u);
        }
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint i = min(p.M - 1u, m + j) * 2048u + 2u * k;
            const float4 x = float4(u[i]), y = float4(u[i+1]);
            acc[j] = fma(dot(x, a) + dot(y, b), s.x, fma(dot(x + y, float4(1)), s.y, acc[j]));
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float sum = simd_sum(acc[j]);
        if (lane == 0u) partials[j][sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 4u && m + tid < p.M) {
        const float v = 0.25f * ((partials[tid][0] + partials[tid][1]) +
                                 (partials[tid][2] + partials[tid][3]));
        if (down) low_rank[(m + tid) * 256u + n] = bfloat(sf_silu(v));
        else inj_out[(m + tid) * 4u + n] = float(bfloat(2.0f * sf_sigmoid(v)));
    }
}

template [[host_name("sf_hc_down_split")]]
kernel void sf_hc_down_split_impl<false>(
    device const bfloat4*, device const uint*, device const bfloat2*, device const uint*,
    device const bfloat2*, device bfloat*, device float*, constant SfHcParams&,
    constant SfHcWeightMeta&, uint2, uint, uint, uint);
template [[host_name("sf_hc_down_split_q8")]]
kernel void sf_hc_down_split_impl<true>(
    device const bfloat4*, device const uint*, device const bfloat2*, device const uint*,
    device const bfloat2*, device bfloat*, device float*, constant SfHcParams&,
    constant SfHcWeightMeta&, uint2, uint, uint, uint);

kernel void sf_hc_down_silu_inj(
    device const bfloat*      U       [[buffer(0)]],
    device const uchar*       w_down  [[buffer(1)]],
    device const bfloat2*     sb_down [[buffer(2)]],
    device const uchar*       w_inj   [[buffer(3)]],
    device const bfloat2*     sb_inj  [[buffer(4)]],
    device bfloat*            m_out   [[buffer(5)]],
    device float*             inj_out [[buffer(6)]],
    constant SfHcParams&      p       [[buffer(7)]],
    constant SfHcWeightMeta&  wm      [[buffer(8)]],
    uint2                     tg_id   [[threadgroup_position_in_grid]],
    uint                      sg_id   [[simdgroup_index_in_threadgroup]],
    uint                      lane    [[thread_index_in_simdgroup]]
) {
    const uint m_base = tg_id.y * 8u;
    if (m_base >= p.M) return;
    const uint m_cnt = min(8u, p.M - m_base);
    device const bfloat* u_base = U + ulong(m_base) * 8192ul;

    if (tg_id.x < 64u) {
        // W_down [256, 8192] -> m = bf16(silu(0.25 * dot))
        const uint r = tg_id.x * 4u + sg_id;
        float acc[8];
        sf_hc_dot_rows(u_base, 8192u, m_cnt, w_down, sb_down, ulong(r), 8192u, wm.down_bits, wm.down_gs, lane, acc);
        if (lane == 0u) {
            for (uint m = 0u; m < m_cnt; ++m) {
                m_out[ulong(m_base + m) * 256ul + r] = bfloat(sf_silu(0.25f * acc[m]));
            }
        }
    } else if (tg_id.x == 64u && p.has_inject != 0u) {
        // W_inj [4, 8192] -> alpha = 2.0 * sigmoid(0.25 * dot)
        const uint s = sg_id; // 0..3
        float acc[8];
        sf_hc_dot_rows(u_base, 8192u, m_cnt, w_inj, sb_inj, ulong(s), 8192u, wm.down_bits, wm.down_gs, lane, acc);
        if (lane == 0u) {
            for (uint m = 0u; m < m_cnt; ++m) {
                inj_out[ulong(m_base + m) * 4ul + s] = float(bfloat(2.0f * sf_sigmoid(0.25f * acc[m])));
            }
        }
    }
}

kernel void sf_hc_up_gate_mix(
    device const bfloat*      U         [[buffer(0)]],
    device const bfloat*      m_in      [[buffer(1)]],
    device const uchar*       w_up      [[buffer(2)]],
    device const bfloat2*     sb_up     [[buffer(3)]],
    device bfloat*            mixed_out [[buffer(4)]],
    device bfloat*            tap_out   [[buffer(5)]],
    constant SfHcParams&      p         [[buffer(6)]],
    constant SfHcWeightMeta&  wm        [[buffer(7)]],
    uint2                     tg_id     [[threadgroup_position_in_grid]],
    uint                      sg_id     [[simdgroup_index_in_threadgroup]],
    uint                      lane      [[thread_index_in_simdgroup]]
) {
    const uint d = tg_id.x * 4u + sg_id;
    const uint m_base = tg_id.y * 8u;
    if (d >= 2048u || m_base >= p.M) return;

    const uint m_cnt = min(8u, p.M - m_base);
    device const bfloat* m_ptr = m_in + ulong(m_base) * 256ul;

    float sum_mixed[8];
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) sum_mixed[m] = 0.0f;

    // Accumulate g_up[s, d] * U[s, d] across the 4 streams s = 0..3
    for (uint s = 0u; s < 4u; ++s) {
        float dot_s[8];
        sf_hc_dot_rows(m_ptr, 256u, m_cnt, w_up, sb_up, ulong(s * 2048u + d), 256u, wm.up_bits, wm.up_gs, lane, dot_s);
        if (lane == 0u) {
            for (uint m = 0u; m < m_cnt; ++m) {
                const float g_up = float(bfloat(sf_sigmoid(dot_s[m])));
                const float u_val = float(U[ulong(m_base + m) * 8192ul + s * 2048u + d]);
                sum_mixed[m] = fma(g_up, u_val, sum_mixed[m]);
            }
        }
    }

    if (lane == 0u) {
        for (uint m = 0u; m < m_cnt; ++m) {
            const bfloat out_v = bfloat(0.25f * sum_mixed[m]);
            mixed_out[ulong(m_base + m) * 2048ul + d] = out_v;
            if (p.capture_slot < 5u) {
                tap_out[(ulong(m_base + m) * 5ul + p.capture_slot) * 2048ul + d] = out_v;
            }
        }
    }
}

// Single-TG All-in-17KiB-SRAM Fused Hyper-Connection (`grid = (M, 1, 1)`, `tg = (256, 1, 1)`)
SF_INLINE float sf_smem_dot_row(
    threadgroup const bfloat* sm_x,
    device const uchar* w_rm,
    device const bfloat2* sb,
    ulong n,
    uint K,
    uint quant_bits,
    uint group_size,
    uint lane
) {
    float acc = 0.0f;
    if (quant_bits == 4u) {
        const ulong u32_per_row = ulong(K >> 3);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row = reinterpret_cast<device const uint*>(w_rm) + n * u32_per_row;
        device const bfloat2* sb_row = sb + n * grp_per_row;
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            const uint pk = w_row[k0 >> 3];
            const bfloat2 sbv = sb_row[k0 / group_size];
            const float sc = float(sbv.x), bi = float(sbv.y);
            bfloat4 x0 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 0u);
            bfloat4 x1 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 4u);
            float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
            float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
            float q_sum = fma(fx0, float(pk & 0xFu), fma(fx1, float((pk >> 4) & 0xFu),
                          fma(fx2, float((pk >> 8) & 0xFu), fx3 * float((pk >> 12) & 0xFu)))) +
                          fma(fx4, float((pk >> 16) & 0xFu), fma(fx5, float((pk >> 20) & 0xFu),
                          fma(fx6, float((pk >> 24) & 0xFu), fx7 * float((pk >> 28) & 0xFu))));
            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
            acc = fma(q_sum, sc, fma(x_sum, bi, acc));
        }
    } else if (quant_bits == 8u) {
        const ulong u32_per_row = ulong(K >> 2);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row = reinterpret_cast<device const uint*>(w_rm) + n * u32_per_row;
        device const bfloat2* sb_row = sb + n * grp_per_row;
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            const uint2 pk = *reinterpret_cast<device const uint2*>(w_row + (k0 >> 2));
            const bfloat2 sbv = sb_row[k0 / group_size];
            const float sc = float(sbv.x), bi = float(sbv.y);
            bfloat4 x0 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 0u);
            bfloat4 x1 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 4u);
            float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
            float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
            float q_sum = fma(fx0, float(pk.x & 0xFFu), fma(fx1, float((pk.x >> 8) & 0xFFu),
                          fma(fx2, float((pk.x >> 16) & 0xFFu), fx3 * float((pk.x >> 24) & 0xFFu)))) +
                          fma(fx4, float(pk.y & 0xFFu), fma(fx5, float((pk.y >> 8) & 0xFFu),
                          fma(fx6, float((pk.y >> 16) & 0xFFu), fx7 * float((pk.y >> 24) & 0xFFu))));
            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
            acc = fma(q_sum, sc, fma(x_sum, bi, acc));
        }
    } else {
        device const bfloat* w_row = reinterpret_cast<device const bfloat*>(w_rm) + n * ulong(K);
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 0u);
            bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 4u);
            bfloat4 x0 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 0u);
            bfloat4 x1 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 4u);
            acc += fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), fma(float(x0.z), float(w0.z), float(x0.w) * float(w0.w)))) +
                   fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), fma(float(x1.z), float(w1.z), float(x1.w) * float(w1.w))));
        }
    }
    return simd_sum(acc);
}

kernel void sf_hc_mix_and_inject(
    device const bfloat*      H         [[buffer(0)]],
    device const bfloat*      norm_w    [[buffer(1)]],
    device const uchar*       w_down    [[buffer(2)]],
    device const bfloat2*     sb_down   [[buffer(3)]],
    device const uchar*       w_inj     [[buffer(4)]],
    device const bfloat2*     sb_inj    [[buffer(5)]],
    device const uchar*       w_up      [[buffer(6)]],
    device const bfloat2*     sb_up     [[buffer(7)]],
    device bfloat*            mixed_out [[buffer(8)]],
    device float*             inj_out   [[buffer(9)]],
    device bfloat*            tap_out   [[buffer(10)]],
    constant SfHcParams&      p         [[buffer(11)]],
    constant SfHcWeightMeta&  wm        [[buffer(12)]],
    uint                      row       [[threadgroup_position_in_grid]],
    uint                      sg_id     [[simdgroup_index_in_threadgroup]],
    uint                      lane      [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat sm_u[8192];
    threadgroup bfloat sm_m[256];
    threadgroup float  sm_sq[8];

    if (row >= p.M) return;

    // 1. 4-stream parallel 0-centered RMSNorm (2 simdgroups = 64 threads per 2048-wide stream!)
    const uint s_norm = sg_id >> 1; // 0..3
    const uint sub_tid = (sg_id & 1u) * 32u + lane; // 0..63 -> 32 elements each
    const uint s_base = s_norm * 2048u + sub_tid * 32u;
    device const bfloat* h_row = H + ulong(row) * 8192ul;

    float sq = 0.0f;
    for (uint j = 0u; j < 32u; j += 4u) {
        bfloat4 xv = *reinterpret_cast<device const bfloat4*>(h_row + s_base + j);
        sq += fma(float(xv.x), float(xv.x), fma(float(xv.y), float(xv.y), fma(float(xv.z), float(xv.z), float(xv.w) * float(xv.w))));
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = rsqrt((sm_sq[s_norm * 2u] + sm_sq[s_norm * 2u + 1u]) * (1.0f / 2048.0f) + p.eps);
    for (uint j = 0u; j < 32u; j += 4u) {
        bfloat4 xv = *reinterpret_cast<device const bfloat4*>(h_row + s_base + j);
        bfloat4 wv = *reinterpret_cast<device const bfloat4*>(norm_w + s_base + j);
        *reinterpret_cast<threadgroup bfloat4*>(sm_u + s_base + j) =
            bfloat4(sf_apply_rmsnorm_zero_centered(xv.x, wv.x, inv_rms),
                    sf_apply_rmsnorm_zero_centered(xv.y, wv.y, inv_rms),
                    sf_apply_rmsnorm_zero_centered(xv.z, wv.z, inv_rms),
                    sf_apply_rmsnorm_zero_centered(xv.w, wv.w, inv_rms));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. W_down [256, 8192] -> sm_m [256] (8 SGs * 32 rows each) + W_inj [4, 8192]
    for (uint r = sg_id; r < 256u; r += 8u) {
        float dot = sf_smem_dot_row(sm_u, w_down, sb_down, ulong(r), 8192u, wm.down_bits, wm.down_gs, lane);
        if (lane == 0u) sm_m[r] = bfloat(sf_silu(0.25f * dot));
    }
    if (p.has_inject != 0u && sg_id < 4u) {
        float dot = sf_smem_dot_row(sm_u, w_inj, sb_inj, ulong(sg_id), 8192u, wm.down_bits, wm.down_gs, lane);
        if (lane == 0u) inj_out[ulong(row) * 4ul + sg_id] = float(bfloat(2.0f * sf_sigmoid(0.25f * dot)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. W_up [8192, 256] + 4-stream average -> mixed_out [M, 2048] (+ optional DFlash2 tap!)
    for (uint d = sg_id; d < 2048u; d += 8u) {
        float sum_m = 0.0f;
        for (uint s = 0u; s < 4u; ++s) {
            float dot = sf_smem_dot_row(sm_m, w_up, sb_up, ulong(s * 2048u + d), 256u, wm.up_bits, wm.up_gs, lane);
            if (lane == 0u) {
                float g = float(bfloat(sf_sigmoid(dot)));
                sum_m = fma(g, float(sm_u[s * 2048u + d]), sum_m);
            }
        }
        if (lane == 0u) {
            const bfloat out_v = bfloat(0.25f * sum_m);
            mixed_out[ulong(row) * 2048ul + d] = out_v;
            if (p.capture_slot < 5u) {
                tap_out[(ulong(row) * 5ul + p.capture_slot) * 2048ul + d] = out_v;
            }
        }
    }
}

// Post-branch residual update: `H[m, s*2048 + d] += branch[m, d] * inj_w[m, s]` (`s = 0..3`)
// The optional stream mean is only for the older Exp convention.
kernel void sf_hc_inject_add(
    device bfloat*       H       [[buffer(0)]],
    device const bfloat* branch  [[buffer(1)]],
    device const float*  inj_w   [[buffer(2)]],
    device bfloat*       tap_out [[buffer(3)]],
    constant SfHcParams& p       [[buffer(4)]],
    uint2                tg_id   [[threadgroup_position_in_grid]],
    uint                 tid     [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const uint d   = tg_id.x * 256u + tid; // 8 * 256 = 2048
    if (row >= p.M || d >= 2048u) return;

    const float b_val = float(branch[ulong(row) * 2048ul + d]);
    device const float* alpha = inj_w + ulong(row) * 4ul;
    device bfloat* h_row = H + ulong(row) * 8192ul;

    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
    const bfloat nh0 = bfloat(fma(b_val, a0, float(h_row[0u * 2048u + d])));
    const bfloat nh1 = bfloat(fma(b_val, a1, float(h_row[1u * 2048u + d])));
    const bfloat nh2 = bfloat(fma(b_val, a2, float(h_row[2u * 2048u + d])));
    const bfloat nh3 = bfloat(fma(b_val, a3, float(h_row[3u * 2048u + d])));
    h_row[0u * 2048u + d] = nh0;
    h_row[1u * 2048u + d] = nh1;
    h_row[2u * 2048u + d] = nh2;
    h_row[3u * 2048u + d] = nh3;

    if (p.capture_slot < 5u) {
        tap_out[(ulong(row) * 5ul + p.capture_slot) * 2048ul + d] =
            bfloat(0.25f * ((float(nh0) + float(nh1)) + (float(nh2) + float(nh3))));
    }
}

// ============================================================================
// 2. Layer-1 Per-Layer N-Gram Embedding (`layers.1.ple`)
// ============================================================================
kernel void sf_ple_gather(
    device const int32_t*        token_ids   [[buffer(0)]],
    device const SfTokenRowMeta* row_meta    [[buffer(1)]],
    device const uchar*          ple_table   [[buffer(2)]],
    device const bfloat2*        ple_sb      [[buffer(3)]],
    constant const long*         multipliers [[buffer(4)]],
    constant const long*         vocab_sizes [[buffer(5)]],
    constant const long*         offsets     [[buffer(6)]],
    device bfloat*               ple_emb_out [[buffer(7)]],
    constant SfPleParams&        p           [[buffer(8)]],
    uint                         row         [[threadgroup_position_in_grid]],
    uint                         tid         [[thread_index_in_threadgroup]]
) {
    if (row >= p.M) return;

    const int32_t tok0 = token_ids[row];
    int32_t tok1 = row_meta[row].tok_prev1;
    int32_t tok2 = row_meta[row].tok_prev2;
    // Enforce docs/qwen4_spec.md Sec 5.1 EOS segment reset (`248044`)
    if (tok1 == 248044) {
        tok2 = 248044;
    }

    // 256 threads = 16 heads * 16 threads/head (8 elements per thread -> 128 dims/head)
    const uint head_idx = tid >> 4;   // 0..15
    const uint lane16   = tid & 15u;  // 0..15
    const long r_idx = sf_ple_row_index(tok0, tok1, tok2, head_idx, multipliers, vocab_sizes, offsets);
    const ulong2 addr = sf_ple_offsets(ulong(r_idx), lane16, p.shard_format);
    device const uchar* src = ple_table + addr.x;

    bfloat4 v0, v1;
    if ((p.shard_format & 255u) == 8u) {
        const uchar4 lo = *reinterpret_cast<device const uchar4*>(src);
        const uchar4 hi = *reinterpret_cast<device const uchar4*>(src + 4);
        const float2 sb = float2(ple_sb[addr.y]);
        v0 = bfloat4(fma(float4(lo), float4(sb.x), float4(sb.y)));
        v1 = bfloat4(fma(float4(hi), float4(sb.x), float4(sb.y)));
    } else if (p.shard_format != 0u) {
        const uint pk = *reinterpret_cast<device const uint*>(src);
        const bfloat2 sbv = ple_sb[addr.y];
        const float sc = float(sbv.x), bi = float(sbv.y);
        v0 = bfloat4(bfloat(fma(float(pk & 0xFu), sc, bi)),
                     bfloat(fma(float((pk >> 4) & 0xFu), sc, bi)),
                     bfloat(fma(float((pk >> 8) & 0xFu), sc, bi)),
                     bfloat(fma(float((pk >> 12) & 0xFu), sc, bi)));
        v1 = bfloat4(bfloat(fma(float((pk >> 16) & 0xFu), sc, bi)),
                     bfloat(fma(float((pk >> 20) & 0xFu), sc, bi)),
                     bfloat(fma(float((pk >> 24) & 0xFu), sc, bi)),
                     bfloat(fma(float((pk >> 28) & 0xFu), sc, bi)));
    } else {
        device const bfloat4* raw = reinterpret_cast<device const bfloat4*>(src);
        v0 = raw[0];
        v1 = raw[1];
    }

    device bfloat4* dst = reinterpret_cast<device bfloat4*>(
        ple_emb_out + ulong(row) * 2048ul + tid * 8u);
    dst[0] = v0;
    dst[1] = v1;
}

kernel void sf_ple_gate_norm(
    device const bfloat*  keys_raw     [[buffer(0)]],
    device const bfloat*  values       [[buffer(1)]],
    device const bfloat*  H            [[buffer(2)]],
    device const bfloat*  norm_key_w   [[buffer(3)]],
    device const bfloat*  norm_query_w [[buffer(4)]],
    device const bfloat*  norm_conv_w  [[buffer(5)]],
    device bfloat*        gated_out    [[buffer(6)]],
    device bfloat*        conv_in_out  [[buffer(7)]],
    constant SfPleParams& p            [[buffer(8)]],
    uint2                 tg_id        [[threadgroup_position_in_grid]],
    uint                  sg_id        [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]],
    uint                  tid          [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_k_sq[8];
    threadgroup float sm_q_sq[8];
    threadgroup float sm_dot[8];
    // Other SIMD groups can still be reading sm_dot when the first finishes.
    threadgroup float sm_g_sq[8];

    const uint stream = tg_id.x; // 0..3
    const uint row    = tg_id.y; // 0..M-1
    if (stream >= 4u || row >= p.M) return;

    const uint d_off  = tid * 8u;
    const uint s_off  = stream * 2048u + d_off;

    bfloat4 kr0 = *reinterpret_cast<device const bfloat4*>(keys_raw + ulong(row) * 8192ul + s_off + 0u);
    bfloat4 kr1 = *reinterpret_cast<device const bfloat4*>(keys_raw + ulong(row) * 8192ul + s_off + 4u);
    bfloat4 hr0 = *reinterpret_cast<device const bfloat4*>(H        + ulong(row) * 8192ul + s_off + 0u);
    bfloat4 hr1 = *reinterpret_cast<device const bfloat4*>(H        + ulong(row) * 8192ul + s_off + 4u);

    float k_sq = fma(float(kr0.x), float(kr0.x), fma(float(kr0.y), float(kr0.y), fma(float(kr0.z), float(kr0.z), float(kr0.w) * float(kr0.w)))) +
                 fma(float(kr1.x), float(kr1.x), fma(float(kr1.y), float(kr1.y), fma(float(kr1.z), float(kr1.z), float(kr1.w) * float(kr1.w))));
    float q_sq = fma(float(hr0.x), float(hr0.x), fma(float(hr0.y), float(hr0.y), fma(float(hr0.z), float(hr0.z), float(hr0.w) * float(hr0.w)))) +
                 fma(float(hr1.x), float(hr1.x), fma(float(hr1.y), float(hr1.y), fma(float(hr1.z), float(hr1.z), float(hr1.w) * float(hr1.w))));

    k_sq = simd_sum(k_sq);
    q_sq = simd_sum(q_sq);
    if (lane == 0u) {
        sm_k_sq[sg_id] = k_sq;
        sm_q_sq[sg_id] = q_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms_k = rsqrt(((sm_k_sq[0] + sm_k_sq[1]) + (sm_k_sq[2] + sm_k_sq[3]) +
                                   (sm_k_sq[4] + sm_k_sq[5]) + (sm_k_sq[6] + sm_k_sq[7])) * (1.0f / 2048.0f) + p.eps);
    const float inv_rms_q = rsqrt(((sm_q_sq[0] + sm_q_sq[1]) + (sm_q_sq[2] + sm_q_sq[3]) +
                                   (sm_q_sq[4] + sm_q_sq[5]) + (sm_q_sq[6] + sm_q_sq[7])) * (1.0f / 2048.0f) + p.eps);

    bfloat4 nkw0 = *reinterpret_cast<device const bfloat4*>(norm_key_w   + s_off + 0u);
    bfloat4 nkw1 = *reinterpret_cast<device const bfloat4*>(norm_key_w   + s_off + 4u);
    bfloat4 nqw0 = *reinterpret_cast<device const bfloat4*>(norm_query_w + s_off + 0u);
    bfloat4 nqw1 = *reinterpret_cast<device const bfloat4*>(norm_query_w + s_off + 4u);

    float nk[8], nq[8];
    nk[0] = float(sf_apply_rmsnorm_zero_centered(kr0.x, nkw0.x, inv_rms_k));
    nk[1] = float(sf_apply_rmsnorm_zero_centered(kr0.y, nkw0.y, inv_rms_k));
    nk[2] = float(sf_apply_rmsnorm_zero_centered(kr0.z, nkw0.z, inv_rms_k));
    nk[3] = float(sf_apply_rmsnorm_zero_centered(kr0.w, nkw0.w, inv_rms_k));
    nk[4] = float(sf_apply_rmsnorm_zero_centered(kr1.x, nkw1.x, inv_rms_k));
    nk[5] = float(sf_apply_rmsnorm_zero_centered(kr1.y, nkw1.y, inv_rms_k));
    nk[6] = float(sf_apply_rmsnorm_zero_centered(kr1.z, nkw1.z, inv_rms_k));
    nk[7] = float(sf_apply_rmsnorm_zero_centered(kr1.w, nkw1.w, inv_rms_k));

    nq[0] = float(sf_apply_rmsnorm_zero_centered(hr0.x, nqw0.x, inv_rms_q));
    nq[1] = float(sf_apply_rmsnorm_zero_centered(hr0.y, nqw0.y, inv_rms_q));
    nq[2] = float(sf_apply_rmsnorm_zero_centered(hr0.z, nqw0.z, inv_rms_q));
    nq[3] = float(sf_apply_rmsnorm_zero_centered(hr0.w, nqw0.w, inv_rms_q));
    nq[4] = float(sf_apply_rmsnorm_zero_centered(hr1.x, nqw1.x, inv_rms_q));
    nq[5] = float(sf_apply_rmsnorm_zero_centered(hr1.y, nqw1.y, inv_rms_q));
    nq[6] = float(sf_apply_rmsnorm_zero_centered(hr1.z, nqw1.z, inv_rms_q));
    nq[7] = float(sf_apply_rmsnorm_zero_centered(hr1.w, nqw1.w, inv_rms_q));

    float dot = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) dot = fma(nk[j], nq[j], dot);
    dot = simd_sum(dot);
    if (lane == 0u) sm_dot[sg_id] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact signed-sqrt stream gate: g = dot / sqrt(2048); g~ = sign(g) * sqrt(max(|g|, 1e-6)); sigmoid(g~)
    const float g_s = ((sm_dot[0] + sm_dot[1]) + (sm_dot[2] + sm_dot[3]) +
                       (sm_dot[4] + sm_dot[5]) + (sm_dot[6] + sm_dot[7])) * 0.02209708691207961f;
    const float sign_g = (g_s > 0.0f) ? 1.0f : ((g_s < 0.0f) ? -1.0f : 0.0f);
    const float g_tilde = sign_g * sqrt(max(abs(g_s), 1e-6f));
    const float gate = float(bfloat(sf_sigmoid(g_tilde)));

    bfloat4 v0 = *reinterpret_cast<device const bfloat4*>(values + ulong(row) * 2048ul + d_off + 0u);
    bfloat4 v1 = *reinterpret_cast<device const bfloat4*>(values + ulong(row) * 2048ul + d_off + 4u);

    bfloat4 g0 = bfloat4(bfloat(gate * float(v0.x)), bfloat(gate * float(v0.y)),
                         bfloat(gate * float(v0.z)), bfloat(gate * float(v0.w)));
    bfloat4 g1 = bfloat4(bfloat(gate * float(v1.x)), bfloat(gate * float(v1.y)),
                         bfloat(gate * float(v1.z)), bfloat(gate * float(v1.w)));

    device bfloat4* g_dst = reinterpret_cast<device bfloat4*>(gated_out + ulong(row) * 8192ul + s_off);
    g_dst[0] = g0;
    g_dst[1] = g1;

    // Fused 0-centered norm_conv(G) right from registers!
    float g_sq = fma(float(g0.x), float(g0.x), fma(float(g0.y), float(g0.y), fma(float(g0.z), float(g0.z), float(g0.w) * float(g0.w)))) +
                 fma(float(g1.x), float(g1.x), fma(float(g1.y), float(g1.y), fma(float(g1.z), float(g1.z), float(g1.w) * float(g1.w))));
    g_sq = simd_sum(g_sq);
    if (lane == 0u) sm_g_sq[sg_id] = g_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms_c = rsqrt(((sm_g_sq[0] + sm_g_sq[1]) + (sm_g_sq[2] + sm_g_sq[3]) +
                                   (sm_g_sq[4] + sm_g_sq[5]) + (sm_g_sq[6] + sm_g_sq[7])) * (1.0f / 2048.0f) + p.eps);
    bfloat4 ncw0 = *reinterpret_cast<device const bfloat4*>(norm_conv_w + s_off + 0u);
    bfloat4 ncw1 = *reinterpret_cast<device const bfloat4*>(norm_conv_w + s_off + 4u);

    device bfloat4* c_dst = reinterpret_cast<device bfloat4*>(conv_in_out + ulong(row) * 8192ul + s_off);
    c_dst[0] = bfloat4(sf_apply_rmsnorm_zero_centered(g0.x, ncw0.x, inv_rms_c),
                       sf_apply_rmsnorm_zero_centered(g0.y, ncw0.y, inv_rms_c),
                       sf_apply_rmsnorm_zero_centered(g0.z, ncw0.z, inv_rms_c),
                       sf_apply_rmsnorm_zero_centered(g0.w, ncw0.w, inv_rms_c));
    c_dst[1] = bfloat4(sf_apply_rmsnorm_zero_centered(g1.x, ncw1.x, inv_rms_c),
                       sf_apply_rmsnorm_zero_centered(g1.y, ncw1.y, inv_rms_c),
                       sf_apply_rmsnorm_zero_centered(g1.z, ncw1.z, inv_rms_c),
                       sf_apply_rmsnorm_zero_centered(g1.w, ncw1.w, inv_rms_c));
}

kernel void sf_ple_dilated_conv_add(
    device bfloat*               H          [[buffer(0)]],
    device const bfloat*         gated      [[buffer(1)]],
    device const bfloat*         conv_in    [[buffer(2)]],
    device const bfloat*         conv_w     [[buffer(3)]],
    device bfloat*               conv_state [[buffer(4)]],
    device const SfTokenRowMeta* row_meta   [[buffer(5)]],
    constant SfPleParams&        p          [[buffer(6)]],
    uint2                        tg_id      [[threadgroup_position_in_grid]],
    uint                         tid        [[thread_index_in_threadgroup]]
) {
    const uint row = tg_id.y;
    const uint c   = tg_id.x * 256u + tid;
    if (row >= p.M || c >= 8192u) return;

    float c_m9 = 0.0f, c_m6 = 0.0f, c_m3 = 0.0f;
    const float c_0 = float(conv_in[ulong(row) * 8192ul + c]);

    const bool is_prefill_chunk = ((p.pad0 & 1u) != 0u);
    if (p.pad0 == 0x80000000u) {
        // One thread owns this (slot, channel). Consume all three old taps
        // before shifting the history forward. Speculative trees and prefill
        // share history across rows and still commit in a separate dispatch.
        device bfloat* st = conv_state + ulong(uint(row_meta[row].slot_id)) * 9ul * 8192ul + c;
        c_m9 = float(st[0]);
        c_m6 = float(st[3u * 8192u]);
        c_m3 = float(st[6u * 8192u]);
        #pragma unroll
        for (uint h = 0u; h < 8u; ++h) st[h * 8192u] = st[(h + 1u) * 8192u];
        st[8u * 8192u] = conv_in[ulong(row) * 8192ul + c];
    } else if (is_prefill_chunk) {
        const uint slot_id = p.pad0 >> 1;
        device const bfloat* st = conv_state + ulong(slot_id) * 9ul * 8192ul;
        c_m3 = (row >= 3u) ? float(conv_in[ulong(row - 3u) * 8192ul + c]) : float(st[ulong(9u + row - 3u) * 8192ul + c]);
        c_m6 = (row >= 6u) ? float(conv_in[ulong(row - 6u) * 8192ul + c]) : float(st[ulong(9u + row - 6u) * 8192ul + c]);
        c_m9 = (row >= 9u) ? float(conv_in[ulong(row - 9u) * 8192ul + c]) : float(st[ulong(9u + row - 9u) * 8192ul + c]);
    } else {
        const uint slot_id = uint(row_meta[row].slot_id);
        device const bfloat* st = conv_state + ulong(slot_id) * 9ul * 8192ul;

        int32_t cur = int32_t(row);
        uint steps_to_root = 0u;
        int32_t anc_at_step[10];
        anc_at_step[0] = cur;
        for (uint s = 1u; s <= 9u; ++s) {
            const int32_t par = row_meta[cur].parent_row;
            if (par >= 0 && uint(par) < p.M) {
                cur = par;
                anc_at_step[s] = cur;
                steps_to_root = s;
            } else {
                anc_at_step[s] = -1;
            }
        }

        c_m3 = (anc_at_step[3] >= 0) ? float(conv_in[ulong(uint(anc_at_step[3])) * 8192ul + c])
                                     : float(st[ulong(9u - (3u - steps_to_root)) * 8192ul + c]);
        c_m6 = (anc_at_step[6] >= 0) ? float(conv_in[ulong(uint(anc_at_step[6])) * 8192ul + c])
                                     : float(st[ulong(9u - (6u - steps_to_root)) * 8192ul + c]);
        c_m9 = (anc_at_step[9] >= 0) ? float(conv_in[ulong(uint(anc_at_step[9])) * 8192ul + c])
                                     : float(st[ulong(9u - (9u - steps_to_root)) * 8192ul + c]);
    }

    bfloat4 wv = *reinterpret_cast<device const bfloat4*>(conv_w + ulong(c) * 4ul);
    // docs/qwen4_spec.md Sec 5.3: w[0] multiplies t-9, w[1] -> t-6, w[2] -> t-3, w[3] -> t!
    const float sum = fma(float(wv.x), c_m9, fma(float(wv.y), c_m6, fma(float(wv.z), c_m3, float(wv.w) * c_0)));
    const float conv_out = float(bfloat(sf_silu(sum)));

    const ulong idx = ulong(row) * 8192ul + c;
    H[idx] = bfloat(float(H[idx]) + float(gated[idx]) + conv_out);
}

kernel void sf_ple_commit(
    device bfloat*        conv_state    [[buffer(0)]],
    device const bfloat*  conv_in       [[buffer(1)]],
    device const int32_t* accepted_rows [[buffer(2)]],
    constant uint4&       commit_cfg    [[buffer(3)]], // {slot_id, num_accepted, total_M, is_contiguous_range}
    uint                  tg_x          [[threadgroup_position_in_grid]],
    uint                  tid           [[thread_index_in_threadgroup]]
) {
    const uint c = tg_x * 256u + tid;
    if (c >= 8192u) return;

    const uint slot_id = commit_cfg.x;
    const uint n_acc   = commit_cfg.y;
    const bool is_contig = (commit_cfg.w != 0u);
    if (n_acc == 0u) return;

    device bfloat* st = conv_state + ulong(slot_id) * 9ul * 8192ul;

    // Load all 9 new chronological values into registers BEFORE writing back (100% hazard-free in-place!)
    bfloat next_st[9];
    const uint keep = (n_acc >= 9u) ? 0u : (9u - n_acc);
    const uint start_acc = (n_acc >= 9u) ? (n_acc - 9u) : 0u;

    for (uint h = 0u; h < keep; ++h) {
        next_st[h] = st[ulong(h + n_acc) * 8192ul + c];
    }
    for (uint j = 0u; keep + j < 9u; ++j) {
        const uint acc_idx = start_acc + j;
        const uint row = is_contig ? acc_idx : uint(accepted_rows[acc_idx]);
        next_st[keep + j] = conv_in[ulong(row) * 8192ul + c];
    }
    for (uint h = 0u; h < 9u; ++h) {
        st[ulong(h) * 8192ul + c] = next_st[h];
    }
}

// Materialize the preceding residual before normalization. Round to BF16 at the original boundary.
kernel void sf_hc_inject_norm(
    device bfloat* H      [[buffer(0)]],
    device const bfloat* norm_w [[buffer(1)]],
    device bfloat*       U_out  [[buffer(2)]],
    constant SfHcParams& p      [[buffer(3)]],
    device const bfloat4* b [[buffer(4)]],
    device const float* inj [[buffer(5)]],
    uint2                tg_id  [[threadgroup_position_in_grid]],
    uint                 sg_id  [[simdgroup_index_in_threadgroup]],
    uint                 lane   [[thread_index_in_simdgroup]],
    uint                 tid    [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_sq[8];

    const uint stream = tg_id.x; // 0..3
    const uint row    = tg_id.y; // 0..M-1
    if (stream >= 4u || row >= p.M) return;

    const uint off = stream * 2048u + tid * 8u;
    device const bfloat* h_row = H + ulong(row) * 8192ul;
    bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(h_row + off + 0u);
    bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(h_row + off + 4u);

    const float4 alpha = float4(inj[4*row+stream]);
    x0 = bfloat4(fma(float4(b[row*512+tid*2]), alpha, float4(x0)));
    x1 = bfloat4(fma(float4(b[row*512+tid*2+1]), alpha, float4(x1)));
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(H)+row*2048+(off>>2);
    dst[0] = x0;
    dst[1] = x1;
    float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
    float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
    float sq = fma(fx0, fx0, fma(fx1, fx1, fma(fx2, fx2, fx3 * fx3))) +
               fma(fx4, fx4, fma(fx5, fx5, fma(fx6, fx6, fx7 * fx7)));

    sq = simd_sum(sq);
    if (lane == 0u) sm_sq[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3]) +
                     (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
    const float inv_rms = rsqrt(total_sq * (1.0f / 2048.0f) + p.eps);

    bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 0u);
    bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 4u);

    device bfloat4* u_dst = reinterpret_cast<device bfloat4*>(U_out + ulong(row) * 8192ul + off);
    u_dst[0] = bfloat4(sf_apply_rmsnorm_zero_centered(x0.x, w0.x, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x0.y, w0.y, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x0.z, w0.z, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x0.w, w0.w, inv_rms));
    u_dst[1] = bfloat4(sf_apply_rmsnorm_zero_centered(x1.x, w1.x, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x1.y, w1.y, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x1.z, w1.z, inv_rms),
                       sf_apply_rmsnorm_zero_centered(x1.w, w1.w, inv_rms));
}

// Exact accumulation order for BF16 HC up (production split K = 4).
template<uint T, uint SG>
kernel void sf_hc_mix_bf16(
    device const bfloat2* U [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat2* y [[buffer(4)]],
    device bfloat2* tap [[buffer(5)]],
    constant SfHcParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float2 dots[T][4*SG][32];
    const uint s = sg / SG, ksg = sg%SG;
    uint row = tg.y * 8 * T + sf_g15d_row(lane);
    uint n = tg.x * 4 + sf_g15d_col0(lane)/2;
    device const bfloat *wt = w + (tg.x + s*256)*8*256;
    simdgroup_matrix<float, 8, 8> acc[T][4/SG];
    device const bfloat *xi[T];
    #pragma unroll
    for (uint i = 0; i<T; ++i) {
        xi[i] = x+min(p.M-1, row+i*8)*256+sf_g15d_col0(lane);
        #pragma unroll
        for (uint j = 0; j<4/SG; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    #pragma unroll
    for (uint slice = 0; slice<2; slice++) {
      #pragma unroll
      for (uint j = 0; j<4/SG; ++j) {
        const uint k = 128*slice+ksg*128/SG+j*32;
        #pragma unroll
        for (uint t = 0; t<32; t += 8) {
            simdgroup_matrix<bfloat, 8, 8> b;
            simdgroup_load(b, wt + k + t, 256, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i<T; i++) {
                simdgroup_matrix<bfloat, 8, 8> a;
                bfloat2 u = *reinterpret_cast<device const bfloat2*>(xi[i] + k + t);
                a.thread_elements()[0] = u.x;
                a.thread_elements()[1] = u.y;
                simdgroup_multiply_accumulate(acc[i][j], a, b, acc[i][j]);
            }
        }
      }
    }
    #pragma unroll
    for (uint i = 0; i<T; i++) {
        float2 parts[4/SG];
        #pragma unroll
        for (uint j = 0; j<4/SG; ++j)
            parts[j] = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
        float2 total = parts[0];
        if (SG == 1) total = (parts[0]+parts[1])+(parts[2]+parts[3]);
        dots[i][sg][lane] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row += 8*sg;
    if (sg < T && row < p.M) {
        float2 sum = 0;
        #pragma unroll
        for (uint i = 0; i<4; i++) {
            float2 v = dots[sg][i*SG][lane];
            if (SG == 4) v = (v + dots[sg][i*SG+1][lane]) + (dots[sg][i*SG+2][lane] + dots[sg][i*SG+3][lane]);
            float2 gate = float2(bfloat2(bfloat(sf_sigmoid(v.x)), bfloat(sf_sigmoid(v.y))));
            sum = fma(gate, float2(U[row*4096 + i*1024 + n]), sum);
        }
        bfloat2 value = bfloat2(0.25f * sum);
        y[row*1024+n] = value;
        if (p.capture_slot < 5) tap[(row * 5 + p.capture_slot)*1024+n] = value;
    }
}
#define SF_HC_MIX(T, S, NAME) template [[host_name(NAME)]] kernel void sf_hc_mix_bf16<T, S>(device const bfloat2*, device const bfloat*, device const bfloat*, device bfloat2*, device bfloat2*, constant SfHcParams&, uint2, uint, uint);
SF_HC_MIX(1, 1, "sf_hc_mix8")
SF_HC_MIX(2, 1, "sf_hc_mix16")
SF_HC_MIX(3, 4, "sf_hc_mix24")
#undef SF_HC_MIX

// Compact single-slot verification. Each group computes four output columns
// of the same row. Keep H and the old injection immutable until every group
// has consumed them. The second dispatch owns the in-place residual update.
// Scratch holds M*256 BF16 ranks followed by M*4 FP32 {inv, old, new} triples.
SF_INLINE float sf_hc_dot4(float4 a, float4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

template<bool Q8>
kernel void sf_hc_reg_down(
    device const bfloat4* h       [[buffer(0)]],
    device const bfloat4* branch  [[buffer(1)]],
    device const float*   prev    [[buffer(2)]],
    device const bfloat4* norm    [[buffer(3)]],
    device const uint2*   down    [[buffer(4)]],
    device const bfloat2* down_sb [[buffer(5)]],
    device const uint2*   inj     [[buffer(6)]],
    device const bfloat2* inj_sb  [[buffer(7)]],
    device bfloat*        rank    [[buffer(8)]],
    constant SfHcParams&  p       [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint stream [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sums[4][4];
    device float* info = reinterpret_cast<device float*>(rank + p.M * 256u);
    const uint row = tg.y, i = row*4u + stream;
    const bool inject = tg.x == 64u;
    const uint first = inject ? 0u : tg.x * 4u;
    const auto w = inject ? inj : down;
    const auto sb = inject ? inj_sb : down_sb;
    const bool residual = (p.has_inject & 2u) != 0u;
    const float a = residual ? prev[i] : 0.f;
    bfloat4 x[16];
    float sq[8];
    #pragma unroll
    for (uint k = 0; k < 8; ++k) {
        const uint at = (k * 32u + lane) * 2u;
        const uint off = i*512u + at;
        bfloat4 l = h[off], r = h[off+1];
        if (residual) {
            l = bfloat4(fma(float4(branch[row*512u+at]), float4(a), float4(l)));
            r = bfloat4(fma(float4(branch[row*512u+at+1]), float4(a), float4(r)));
        }
        x[2*k] = l;
        x[2*k+1] = r;
        sq[k] = simd_sum(sf_hc_dot4(float4(l), float4(l)) + sf_hc_dot4(float4(r), float4(r)));
    }
    const float total = (sq[0] + sq[1]) + (sq[2] + sq[3]) + (sq[4] + sq[5]) + (sq[6] + sq[7]);
    const float inv = rsqrt(total * (1.f / 2048.f) + p.eps);
    if (!tg.x && !lane) {
        info[3*i] = inv;
        info[3*i+1] = a;
    }
    float accum[4] = {};
    #pragma unroll 2
    for (uint k = 0; k < 8u; ++k) {
        const uint d = stream * 256u + k * 32u + lane;
        const float4 l = float4(bfloat4(float4(x[2*k]) * inv * (1.f + float4(norm[2*d]))));
        const float4 r = float4(bfloat4(float4(x[2*k+1]) * inv * (1.f + float4(norm[2*d+1]))));
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            const uint n = first + c;
            if constexpr (Q8) {
                const uint2 q = w[n * 1024u + d];
                const float2 s = float2(sb[n * 128u + (d >> 3)]);
                const float v = dot(l, float4(as_type<uchar4>(q.x))) + dot(r, float4(as_type<uchar4>(q.y)));
                accum[c] = fma(v, s.x, fma(dot(l + r, float4(1)), s.y, accum[c]));
            } else {
                auto wb = reinterpret_cast<device const bfloat4*>(w) + n*2048u + 2u*d;
                accum[c] += dot(l, float4(wb[0])) + dot(r, float4(wb[1]));
            }
        }
    }
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        const float v = simd_sum(accum[c]);
        if (!lane) sums[c][stream] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!stream && lane < 4u) {
        const float v = .25f * ((sums[lane][0] + sums[lane][1]) + (sums[lane][2] + sums[lane][3]));
        if (inject) info[3u*(row*4u + lane)+2] = float(bfloat(2.f * sf_sigmoid(v)));
        else rank[row*256u + first + lane] = bfloat(sf_silu(v));
    }
}

template<bool Q8, uint Rows>
kernel void sf_hc_reg_up(
    device bfloat*        h       [[buffer(0)]],
    device const bfloat*  branch  [[buffer(1)]],
    device float*         inj     [[buffer(2)]],
    device const bfloat*  norm    [[buffer(3)]],
    device const uint2*   up      [[buffer(4)]],
    device const bfloat2* sb      [[buffer(5)]],
    device const bfloat*  rank    [[buffer(6)]],
    device bfloat*        mixed   [[buffer(7)]],
    device bfloat*        taps    [[buffer(8)]],
    constant SfHcParams&  p       [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint first = tg.y * Rows;
    const uint col = tg.x * 4u + sg;
    const uint k = lane * 8u;
    const auto info = reinterpret_cast<device const float*>(rank + p.M*256u);
    const auto mp = reinterpret_cast<device const bfloat4*>(rank);
    float4 l[Rows], r[Rows];
    float mix[Rows] = {};
    #pragma unroll
    for (uint j = 0; j < Rows; ++j) {
        const uint idx = min(first + j, p.M - 1u) * 64u + lane * 2u;
        l[j] = float4(mp[idx]);
        r[j] = float4(mp[idx+1]);
    }
    #pragma unroll
    for (uint stream = 0; stream < 4u; ++stream) {
        const uint n = stream * 2048u + col;
        float4 w0, w1;
        float2 s;
        if constexpr (Q8) {
            const uint2 q = up[n*32u+lane];
            w0 = float4(as_type<uchar4>(q.x));
            w1 = float4(as_type<uchar4>(q.y));
            s = float2(sb[n*4u + (k >> 6)]);
        } else {
            auto w = reinterpret_cast<device const bfloat4*>(up) + n*64u + lane*2u;
            w0 = float4(w[0]);
            w1 = float4(w[1]);
        }
        #pragma unroll
        for (uint j = 0; j < Rows; ++j) {
            float v = sf_hc_dot4(l[j], w0) + sf_hc_dot4(r[j], w1);
            if constexpr (Q8) {
                const float sum = ((l[j].x + l[j].y) + (l[j].z + l[j].w)) +
                                  ((r[j].x + r[j].y) + (r[j].z + r[j].w));
                v = fma(v, s.x, sum * s.y);
            }
            const float z = simd_sum(v);
            const uint row = first + j;
            if (lane == 0 && row < p.M) {
                const uint i = row*4u + stream, idx = row*8192u + n;
                bfloat x = h[idx];
                if (p.has_inject & 2u) {
                    x = bfloat(fma(float(branch[row*2048u + col]), info[3*i+1], float(x)));
                    h[idx] = x;
                }
                if (!col && (p.has_inject & 1u)) inj[i] = info[3*i+2];
                const bfloat u = sf_apply_rmsnorm_zero_centered(x, norm[n], info[3*i]);
                mix[j] = fma(float(bfloat(sf_sigmoid(z))), float(u), mix[j]);
            }
        }
    }
    #pragma unroll
    for (uint j = 0; j < Rows; ++j) {
        const uint row = first + j;
        if (!lane && row < p.M) {
            const bfloat v = bfloat(.25f * mix[j]);
            mixed[row*2048u+col] = v;
            if (p.capture_slot < 5u) taps[(row*5u+p.capture_slot)*2048u+col] = v;
        }
    }
}

#define SF_HC_REGISTER(Q,R,NAME) \
template [[host_name(NAME)]] kernel void sf_hc_reg_up<Q,R>(device bfloat*,device const bfloat*, \
    device float*,device const bfloat*,device const uint2*,device const bfloat2*,device const bfloat*, \
    device bfloat*,device bfloat*,constant SfHcParams&,uint2,uint,uint);
SF_HC_REGISTER(true, 1, "sf_hc_reg_up_q8_1")
SF_HC_REGISTER(true, 4, "sf_hc_reg_up_q8_4")
SF_HC_REGISTER(false, 1, "sf_hc_reg_up_bf16_1")
SF_HC_REGISTER(false, 4, "sf_hc_reg_up_bf16_4")
#undef SF_HC_REGISTER
#define SF_HC_DOWN(Q,NAME) \
template [[host_name(NAME)]] kernel void sf_hc_reg_down<Q>(device const bfloat4*,device const bfloat4*, \
    device const float*,device const bfloat4*,device const uint2*,device const bfloat2*,device const uint2*, \
    device const bfloat2*,device bfloat*,constant SfHcParams&,uint2,uint,uint);
SF_HC_DOWN(true, "sf_hc_reg_down_q8")
SF_HC_DOWN(false, "sf_hc_reg_down_bf16")
#undef SF_HC_DOWN

// One SIMD group owns one stream. Every lane consumes all eight of
// its K values and reuses the same affine packet for every active row.
template<uint Rows>
kernel void sf_hc_mix_q8(
    device const bfloat* u [[buffer(0)]],
    device const uint4* rank [[buffer(1)]],
    device const uint2* w [[buffer(2)]],
    device const bfloat2* sb [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device bfloat* taps [[buffer(5)]],
    constant SfHcParams& p [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = sg*2048u + tg;
    const uint2 q = w[n*32u+lane];
    const float2 t = float2(sb[n*4u+(lane>>3u)]);
    const float4 lo = float4(as_type<uchar4>(q.x)), hi = float4(as_type<uchar4>(q.y));
    threadgroup bfloat gates[4][Rows];
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        if (r >= p.M) break;
        const uint4 v = rank[r*32u+lane];
        const float4 a = float4(as_type<bfloat4>(v.xy)), b = float4(as_type<bfloat4>(v.zw));
        const float qs = sf_hc_dot4(a,lo) + sf_hc_dot4(b,hi);
        const float xs = ((a.x+a.y)+(a.z+a.w)) + ((b.x+b.y)+(b.z+b.w));
        const float z = simd_sum(fma(qs, t.x, xs*t.y));
        if (!lane) gates[sg][r] = bfloat(sf_sigmoid(z));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && lane < p.M) {
        float mix = 0.f;
        #pragma unroll
        for (uint s = 0; s < 4u; ++s)
            mix = fma(float(gates[s][lane]), float(u[lane*8192u+s*2048u+tg]), mix);
        const bfloat v = bfloat(.25f*mix);
        out[lane*2048u+tg] = v;
        if (p.capture_slot < 5u) taps[(lane*5u+p.capture_slot)*2048u+tg] = v;
    }
}
#define SF_MIX_Q8(R,NAME) template [[host_name(NAME)]] kernel void sf_hc_mix_q8<R>(device const bfloat*, \
    device const uint4*, device const uint2*, device const bfloat2*, device bfloat*, device bfloat*, \
    constant SfHcParams&, uint, uint, uint);
SF_MIX_Q8(4,"sf_hc_mix_q8_4")
SF_MIX_Q8(8,"sf_hc_mix_q8_8")
SF_MIX_Q8(16,"sf_hc_mix_q8_16")
#undef SF_MIX_Q8
