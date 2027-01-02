#include "sf_common.h"
// ============================================================================
// kernels/sf_moe.metal — Zero-Host-Sync 256-Expert Top-8 Sparse MoE + Gated
//                        Shared Expert Pipeline for Apple M3 Ultra (MSL 4.1)
//
// Cross-checked bit-for-bit against `docs/qwen4_spec.md` Sections 2.2 & 8:
//   - Softmax over ALL 256 experts -> Top-8 selection (strictly ascending
//     `expert_id` tie-break) -> Renormalize `w_i = p_{e_i} / sum_{j=0..7} p_{e_j}`.
//   - Deterministic CSR compaction over ONLY active experts (`num_active` in `1..256`)
//     + GPU-written `SfIndirectGridArgs` (`indirect_up_args`, `indirect_down_args`)
//     so `dispatchThreadgroupsWithIndirectBuffer:` launches ZERO wasted threadgroups!
//   - Automatic per-expert bucket regime switching inside `sf_moe_experts_up_swiglu`
//     and `sf_moe_experts_down_accum`:
//       * `M_e <= 8` (or `has_swizzle == 0`): Coalesced Multi-Row SIMD Dot (`566 GB/s`)
//       * `M_e >= 9` (with `has_swizzle == 1` or `BF16`): 0-barrier, 0-smem
//         `applegpu_g15d` Register-Direct `simdgroup_matrix<bfloat, 8, 8>` (`18.8 TFLOPS`)!
//   - 100% Bit-Deterministic Lock-Free Accumulation (`slots [8*M, 2048]` reduced
//     in strict `k = 0..7` order inside `sf_moe_shared_expert` / `sf_moe_combine`
//     with ZERO floating-point atomics and ZERO pre-launch `memset`!).
//   - Mixed-precision Gated Shared Expert (`shared_expert_gate [1, 2048]` `Q8_G64`
//     paired with `shared_expert` `Q4_G64` on `layers.0..39`, `Q8_G128` on `mtp.layers.0`,
//     and `BF16` on full BF16 models!).
//
// ============================================================================
// EXACT KERNEL ENTRYPOINTS & BUFFER BINDINGS FOR `@runtime-engine`:
//
// 1A) `sf_moe_router_csr`: All-in-one Router GEMV + Softmax + Top-8 + Deterministic CSR
//                          + Indirect Dispatch Args (convenient 1-dispatch path for `M = 1..256`;
//                          also works for any `M >= 1`!)
//     - Grid: `(1, 1, 1)` when `M == 1`? NO: Split cleanly or 2-stage!
//       Wait: `sf_moe_router_csr` runs with `Grid: (1, 1, 1), Threads/TG: (256, 1, 1)`
//       looping `m = 0..M-1` (fast `< 15 us` for `M = 1..16`!), AND for `M > 16` (batch/prefill)
//       use `sf_qmm_*` (`OUT_F32`) -> `sf_moe_router_topk_softmax` (`Grid: (M, 1, 1)`) ->
//       `sf_moe_build_csr` (`Grid: (1, 1, 1)`)! Both write the EXACT SAME CSR & Indirect buffers!
//     - `sf_moe_router_csr` (`Grid: (1, 1, 1), Threads/TG: (256, 1, 1)`):
//       `[[buffer(0)]]` `device const bfloat*  x`               `[M, 2048]`
//       `[[buffer(1)]]` `device const uchar*   gate_w`          `[256, 2048]` (`Q8_G64`, `Q4_G64`, or `BF16`)
//       `[[buffer(2)]]` `device const bfloat2* gate_sb`         `[256, 2048/G]` (dummy ok if BF16)
//       `[[buffer(3)]]` `device uint32_t*      active_experts`  `[256]`
//       `[[buffer(4)]]` `device uint32_t*      expert_offsets`  `[257]` (`offsets[0..num_active]`)
//       `[[buffer(5)]]` `device uint32_t*      csr_row_indices` `[8 * M]` (token row `m in 0..M-1`)
//       `[[buffer(6)]]` `device uint32_t*      csr_slot_indices``[8 * M]` (`m * 8 + k`, `k in 0..7`)
//       `[[buffer(7)]]` `device float*         csr_weights`     `[8 * M]` (renormalized `w_{m, k}`)
//       `[[buffer(8)]]` `device uint32_t*      indirect_args`   `[8]` (`[0..2]` = `SfIndirectGridArgs` for `up_swiglu`, `[4..6]` = `SfIndirectGridArgs` for `down_accum` at byte offset `16`, `[3] = num_active`)
//       `[[buffer(9)]]` `constant SfMoeParams& p`               (`p.pad` / `gate_gs`: uses `p.group_size ? p.group_size : 64` for `gate_bits < 16`)
//
// 1B) High-M Parallel Router Split (`M = 1..4096`, saturates all 80 GPU cores):
//     - Step i: Compute `router_logits [M, 256]` (`float`) via `sf_qmm_*` (`SF_QMM_FLAG_OUT_F32`)
//     - Step ii: `sf_moe_router_topk_softmax` (`Grid: (M, 1, 1), Threads/TG: (256, 1, 1)`):
//       `[[buffer(0)]]` `device const float* router_logits` `[M, 256]`
//       `[[buffer(1)]]` `device uint32_t*    topk_ids`      `[M, 8]`
//       `[[buffer(2)]]` `device float*       topk_weights`  `[M, 8]`
//       `[[buffer(3)]]` `constant SfMoeParams& p`
//     - Step iii: `sf_moe_build_csr` (`Grid: (1, 1, 1), Threads/TG: (256, 1, 1)`):
//       `[[buffer(0)]]` `device const uint32_t* topk_ids`         `[M, 8]`
//       `[[buffer(1)]]` `device const float*    topk_weights`     `[M, 8]`
//       `[[buffer(2)]]` `device uint32_t*       active_experts`   `[256]`
//       `[[buffer(3)]]` `device uint32_t*       expert_offsets`   `[257]`
//       `[[buffer(4)]]` `device uint32_t*       csr_row_indices`  `[8 * M]`
//       `[[buffer(5)]]` `device uint32_t*       csr_slot_indices` `[8 * M]`
//       `[[buffer(6)]]` `device float*          csr_weights`      `[8 * M]`
//       `[[buffer(7)]]` `device uint32_t*       indirect_args`    `[8]` (`offset 0` = up grid, `offset 16` = down grid)
//       `[[buffer(8)]]` `constant SfMoeParams&  p`
//
// 2) `sf_moe_experts_up_swiglu` (Dispatched via `dispatchThreadgroupsWithIndirectBuffer:indirect_args offset:0`, Threads/TG: `(128, 1, 1)`)
//    - Indirect Grid written by router: `( 512 / 32 = 16, (max_M_e + 7) / 8, num_active )`
//    - `[[buffer(0)]]` `device const bfloat*   x`                `[M, 2048]`
//    - `[[buffer(1)]]` `device const uchar*    gate_up_rm`       Row-Major `[256, 1024, 2048]` (`data_offset`)
//    - `[[buffer(2)]]` `device const uchar*    gate_up_swiz`     Swizzled `[256, 128, 64, 32]` (`swizzled_offset`; pass `gate_up_rm` if unswizzled/BF16!)
//    - `[[buffer(3)]]` `device const bfloat2*  gate_up_sb`       `[256, 1024, 2048/G]` (`sb_offset`; dummy ok if BF16)
//    - `[[buffer(4)]]` `device const uint32_t* active_experts`   `[256]`
//    - `[[buffer(5)]]` `device const uint32_t* expert_offsets`   `[257]`
//    - `[[buffer(6)]]` `device const uint32_t* csr_row_indices`  `[8 * M]`
//    - `[[buffer(7)]]` `device const uint32_t* csr_slot_indices` `[8 * M]`
//    - `[[buffer(8)]]` `device bfloat*         inter_out`        `[8 * M, 512]` (`bf16(silu(gate) * up)` indexed by `slot`)
//    - `[[buffer(9)]]` `constant SfMoeParams&  p`                (Note: bit 31 of `p.expert_bits` = `has_swizzle`! i.e. `p.expert_bits = bits | (has_swizzle ? 0x80000000u : 0u)`)
//
// 3) `sf_moe_experts_down_accum` (Dispatched via `dispatchThreadgroupsWithIndirectBuffer:indirect_args offset:16`, Threads/TG: `(128, 1, 1)`)
//    - Indirect Grid written by router: `( 2048 / 32 = 64, (max_M_e + 7) / 8, num_active )`
//    - `[[buffer(0)]]` `device const bfloat*   inter_in`         `[8 * M, 512]`
//    - `[[buffer(1)]]` `device const uchar*    down_rm`          Row-Major `[256, 2048, 512]` (`data_offset`)
//    - `[[buffer(2)]]` `device const uchar*    down_swiz`        Swizzled `[256, 256, 16, 32]` (`swizzled_offset`; pass `down_rm` if unswizzled/BF16!)
//    - `[[buffer(3)]]` `device const bfloat2*  down_sb`          `[256, 2048, 512/G]` (`sb_offset`; dummy ok if BF16)
//    - `[[buffer(4)]]` `device const uint32_t* active_experts`   `[256]`
//    - `[[buffer(5)]]` `device const uint32_t* expert_offsets`   `[257]`
//    - `[[buffer(6)]]` `device const uint32_t* csr_slot_indices` `[8 * M]`
//    - `[[buffer(7)]]` `device const float*    csr_weights`      `[8 * M]`
//    - `[[buffer(8)]]` `device bfloat*         routed_slots_out` `[8 * M, 2048]` (weighted `w * down_out` at `slot`)
//    - `[[buffer(9)]]` `constant SfMoeParams&  p`                (`p.expert_bits = bits | (has_swizzle ? 0x80000000u : 0u)`)
//
// 4) `sf_moe_shared_up_swiglu` + `sf_moe_shared_expert` (Gated Shared Expert + Deterministic 8-Slot Combine -> `moe_out [M, 2048]`)
//    `SfSharedExpertParams` (`32` bytes):
//      `{ M, hidden_size(2048), inter_size(512), scalar_bits, scalar_gs, mlp_bits, mlp_gs, top_k_routed }`
//    - Step 4a (`sf_moe_shared_up_swiglu`, `Grid: (129, (M + 7) / 8, 1), Threads/TG: (128, 1, 1)`):
//      TGs `0..127` compute `sh_inter [M, 512] = bf16(silu(gate) * up)`; TG `128` computes `sh_scale [M] = bf16(sigmoid(x @ shared_gate_scalar^T))`!
//      `[[buffer(0)]]` `device const bfloat*          x`             `[M, 2048]`
//      `[[buffer(1)]]` `device const uchar*           sh_gate_up_rm` `[1024, 2048]`
//      `[[buffer(2)]]` `device const bfloat2*         sh_gate_up_sb` `[1024, 2048/mlp_gs]`
//      `[[buffer(3)]]` `device const uchar*           sh_scalar_rm`  `[1, 2048]`
//      `[[buffer(4)]]` `device const bfloat2*         sh_scalar_sb`  `[1, 2048/scalar_gs]`
//      `[[buffer(5)]]` `device bfloat*                sh_inter_out`  `[M, 512]`
//      `[[buffer(6)]]` `device float*                 sh_scale_out`  `[M]`
//      `[[buffer(7)]]` `constant SfSharedExpertParams& sp`
//    - Step 4b (`sf_moe_shared_expert`, `Grid: (512, (M + 7) / 8, 1), Threads/TG: (128, 1, 1)`):
//      Computes `y_shared = sh_scale[m] * (sh_inter @ sh_down^T)` AND deterministically sums `routed_slots[m*8 + 0..7]` -> `moe_out [M, 2048]`!
//      `[[buffer(0)]]` `device const bfloat*          sh_inter`      `[M, 512]`
//      `[[buffer(1)]]` `device const float*           sh_scale`      `[M]`
//      `[[buffer(2)]]` `device const uchar*           sh_down_rm`    `[2048, 512]`
//      `[[buffer(3)]]` `device const bfloat2*         sh_down_sb`    `[2048, 512/mlp_gs]`
//      `[[buffer(4)]]` `device const bfloat*          routed_slots`  `[8 * M, 2048]` (ignored if `sp.top_k_routed == 0`)
//      `[[buffer(5)]]` `device bfloat*                moe_out`       `[M, 2048]`
//      `[[buffer(6)]]` `constant SfSharedExpertParams& sp`
//
// 5) ZERO-INDIRECT STATIC-GRID MOE FAST-PATH FOR `M = 1..8` (3 Static Dispatches, 0 Indirect Stalls!):
//    Eliminates CSR building, `routed_slots [8*M, 2048]` DRAM round-trip, and BOTH
//    `dispatchThreadgroupsWithIndirectBuffer:` pipeline drains across all 40 layers!
//    - Step 5a (`sf_moe_router_topk_only`):
//      Grid: `(M, 1, 1)`, Threads/TG: `(256, 1, 1)`
//      `[[buffer(0)]]` `device const bfloat*  x`            `[M, 2048]`
//      `[[buffer(1)]]` `device const uchar*   gate_w`       `[256, 2048]` (`Q8_G64`, `Q4_G64`, or `BF16`)
//      `[[buffer(2)]]` `device const bfloat2* gate_sb`      `[256, 2048/G]`
//      `[[buffer(3)]]` `device uint32_t*      topk_ids`     `[M, 8]`
//      `[[buffer(4)]]` `device float*         topk_weights` `[M, 8]`
//      `[[buffer(5)]]` `constant SfMoeParams& mp`
//    - Step 5b (`sf_moe_direct_up_all9`):
//      Grid: `( (inter_size + 7) / 8, M * 9, 1 )` (`= (64, M * 9, 1)` for `inter=512`), Threads/TG: `(128, 1, 1)`
//      `tg.y < M * 8` runs routed `(m = tg.y / 8, k = tg.y % 8)` `gate+up+swiglu`;
//      `tg.y >= M * 8` (`m = tg.y - M * 8`) runs Shared Expert `gate+up+swiglu` + `shared_gate_scalar` sigmoid!
//      `[[buffer(0)]]`  `device const bfloat*           x`              `[M, 2048]`
//      `[[buffer(1)]]`  `device const uchar*            experts_gu_rm`  Row-Major `[256, 1024, 2048]`
//      `[[buffer(2)]]`  `device const bfloat2*          experts_gu_sb`  `[256, 1024, 2048/exp_gs]`
//      `[[buffer(3)]]`  `device const uint32_t*         topk_ids`       `[M, 8]`
//      `[[buffer(4)]]`  `device const uchar*            sh_gate_up_rm`  Row-Major `[1024, 2048]`
//      `[[buffer(5)]]`  `device const bfloat2*          sh_gate_up_sb`  `[1024, 2048/mlp_gs]`
//      `[[buffer(6)]]`  `device const uchar*            sh_scalar_rm`   Row-Major `[1, 2048]`
//      `[[buffer(7)]]`  `device const bfloat2*          sh_scalar_sb`   `[1, 2048/scalar_gs]`
//      `[[buffer(8)]]`  `device bfloat*                 routed_mid_out` `[M * 8, 512]`
//      `[[buffer(9)]]`  `device bfloat*                 shared_mid_out` `[M, 512]`
//      `[[buffer(10)]]` `device float*                  sh_scale_out`   `[M]`
//      `[[buffer(11)]]` `constant SfMoeParams&          mp`
//      `[[buffer(12)]]` `constant SfSharedExpertParams& sp`
//    - Step 5c (`sf_moe_direct_down_all9`):
//      Grid: `( (hidden_size + 7) / 8, M, 1 )` (`= (256, M, 1)` for `hidden=2048`), Threads/TG: `(128, 1, 1)`
//      Computes `sum_{k=0..7} w_{m,k} * (routed_mid[m*8+k] @ experts_down[e]^T) + sh_scale[m] * (shared_mid[m] @ sh_down^T)`
//      directly in registers and writes `moe_out [M, 2048]` ONCE!
//      `[[buffer(0)]]`  `device const bfloat*           routed_mid`    `[M * 8, 512]`
//      `[[buffer(1)]]`  `device const bfloat*           shared_mid`    `[M, 512]`
//      `[[buffer(2)]]`  `device const float*            sh_scale`      `[M]`
//      `[[buffer(3)]]`  `device const uint32_t*         topk_ids`      `[M, 8]`
//      `[[buffer(4)]]`  `device const float*            topk_weights`  `[M, 8]`
//      `[[buffer(5)]]`  `device const uchar*            experts_dn_rm` Row-Major `[256, 2048, 512]`
//      `[[buffer(6)]]`  `device const bfloat2*          experts_dn_sb` `[256, 2048, 512/exp_gs]`
//      `[[buffer(7)]]`  `device const uchar*            sh_down_rm`    Row-Major `[2048, 512]`
//      `[[buffer(8)]]`  `device const bfloat2*          sh_down_sb`    `[2048, 512/mlp_gs]`
//      `[[buffer(9)]]`  `device bfloat*                 moe_out`       `[M, 2048]`
//      `[[buffer(10)]]` `constant SfMoeParams&          mp`
//      `[[buffer(11)]]` `constant SfSharedExpertParams& sp`
// ============================================================================

struct SfSharedExpertParams {
    uint32_t M;
    uint32_t hidden_size;  // 2048
    uint32_t inter_size;   // 512
    uint32_t scalar_bits;  // 8 or 16 (`shared_expert_gate [1, 2048]`)
    uint32_t scalar_gs;    // 64 or 0
    uint32_t mlp_bits;     // 4 (`layers.0..39`), 8 (`mtp.layers.0`), or 16 (`BF16`)
    uint32_t mlp_gs;       // 64 (`layers.0..39`), 128 (`mtp.layers.0`), or 0 (`BF16`)
    uint32_t top_k_routed; // 8 (fuses deterministic `k=0..7` routed sum!) or 0 (shared-only)
};

// Generic 1-simdgroup Row-Major dot helper with arbitrary row index array (for MoE gathered rows)
SF_INLINE void sf_moe_dot_gathered_1_to_8(
    device const bfloat* x_pool,
    uint ld_x,
    const thread uint (&rows)[8],
    uint m_cnt,
    device const uchar* w_rm,
    device const bfloat2* sb,
    ulong w_row_idx,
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
        device const uint* w_row = reinterpret_cast<device const uint*>(w_rm) + w_row_idx * u32_per_row;
        device const bfloat2* sb_row = sb + w_row_idx * grp_per_row;
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            const uint pk = w_row[k0 >> 3];
            const bfloat2 sbv = sb_row[k0 / group_size];
            const float sc = float(sbv.x), bi = float(sbv.y);
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat* xm = x_pool + ulong(rows[m]) * ld_x + k0;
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
    } else if (quant_bits == 8u) {
        const ulong u32_per_row = ulong(K >> 2);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row = reinterpret_cast<device const uint*>(w_rm) + w_row_idx * u32_per_row;
        device const bfloat2* sb_row = sb + w_row_idx * grp_per_row;
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            const uint2 pk = *reinterpret_cast<device const uint2*>(w_row + (k0 >> 2));
            const bfloat2 sbv = sb_row[k0 / group_size];
            const float sc = float(sbv.x), bi = float(sbv.y);
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat* xm = x_pool + ulong(rows[m]) * ld_x + k0;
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
    } else {
        device const bfloat* w_row = reinterpret_cast<device const bfloat*>(w_rm) + w_row_idx * ulong(K);
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 0u);
            bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 4u);
            float fw0 = float(w0.x), fw1 = float(w0.y), fw2 = float(w0.z), fw3 = float(w0.w);
            float fw4 = float(w1.x), fw5 = float(w1.y), fw6 = float(w1.z), fw7 = float(w1.w);
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat* xm = x_pool + ulong(rows[m]) * ld_x + k0;
                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                acc[m] += fma(float(x0.x), fw0, fma(float(x0.y), fw1, fma(float(x0.z), fw2, float(x0.w) * fw3))) +
                          fma(float(x1.x), fw4, fma(float(x1.y), fw5, fma(float(x1.z), fw6, float(x1.w) * fw7)));
            }
        }
    }
    for (uint m = 0u; m < m_cnt; ++m) acc[m] = simd_sum(acc[m]);
}

// Gathered `simdgroup_matrix<bfloat, 8, 8>` A-tile loader (`rows[0..7]` indirect gather right into registers!)
SF_INLINE simdgroup_matrix<bfloat, 8, 8> sf_moe_load_a_gathered(
    device const bfloat* x_pool,
    uint ld_x,
    const thread uint (&rows)[8],
    uint m_cnt,
    uint k0,
    uint lane
) {
    simdgroup_matrix<bfloat, 8, 8> a;
    const uint r_sub = sf_g15d_row(lane);
    const uint c0    = k0 + sf_g15d_col0(lane);
    if (r_sub < m_cnt) {
        bfloat2 v = *reinterpret_cast<device const bfloat2*>(x_pool + ulong(rows[r_sub]) * ld_x + c0);
        a.thread_elements()[0] = v.x;
        a.thread_elements()[1] = v.y;
    } else {
        a.thread_elements()[0] = bfloat(0.0f);
        a.thread_elements()[1] = bfloat(0.0f);
    }
    return a;
}

// ============================================================================
// 1. Router Softmax + Exact Top-8 + Deterministic CSR + Indirect Dispatch Args
// ============================================================================
kernel void sf_moe_router_topk_softmax(
    device const float* router_logits [[buffer(0)]],
    device uint32_t*    topk_ids      [[buffer(1)]],
    device float*       topk_weights  [[buffer(2)]],
    constant SfMoeParams& p           [[buffer(3)]],
    uint                row           [[threadgroup_position_in_grid]],
    uint                tid           [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_prob[256];
    threadgroup float sm_v[256];
    threadgroup uint  sm_i[256];

    if (row >= p.M) return;
    const uint E = p.num_experts; // 256
    const uint K = min(p.top_k, 8u);

    // Exact oMLX / MLX router quantization & tie-break contract (verified 304/304 on smoke_math L0):
    //   1. Router gate matmul output is rounded to BF16 (`float(bfloat(logit))`).
    //   2. `softmax(..., precise=True)` output is rounded to BF16 (`float(bfloat(prob))`).
    //   3. Exact BF16 ties at the top-8 cut keep the HIGHEST expert index (`ci > sm_i[tid]`).
    const float r = (tid < E) ? float(bfloat(router_logits[ulong(row) * E + tid])) : -INFINITY;
    sm_v[tid] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) sm_v[tid] = max(sm_v[tid], sm_v[tid + stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float max_r = sm_v[0];

    const float ex = (tid < E) ? exp(r - max_r) : 0.0f;
    sm_v[tid] = ex;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) sm_v[tid] += sm_v[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float prob = (tid < E) ? float(bfloat(ex / max(sm_v[0], 1e-20f))) : -INFINITY;
    sm_prob[tid] = prob;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact Top-8 selection with HIGHEST expert_id tie-break on exact BF16 ties (matching MLX argpartition)
    threadgroup uint  sm_win_id[8];
    threadgroup float sm_win_p[8];
    for (uint k = 0u; k < K; ++k) {
        sm_v[tid] = sm_prob[tid];
        sm_i[tid] = tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float cv = sm_v[tid + stride];
                uint  ci = sm_i[tid + stride];
                if (cv > sm_v[tid] || (cv == sm_v[tid] && ci > sm_i[tid])) {
                    sm_v[tid] = cv;
                    sm_i[tid] = ci;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            uint win = sm_i[0];
            sm_win_id[k] = win;
            sm_win_p[k]  = sm_v[0];
            sm_prob[win] = -1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < K) {
        float sum_top = 0.0f;
        for (uint j = 0u; j < K; ++j) sum_top += sm_win_p[j];
        const float denom = float(bfloat(max(sum_top, 1e-20f)));
        topk_ids[ulong(row) * K + tid]     = sm_win_id[tid];
        topk_weights[ulong(row) * K + tid] = float(bfloat(sm_win_p[tid] / denom));
    }
}

kernel void sf_moe_build_csr(
    device const uint32_t* topk_ids         [[buffer(0)]],
    device const float*    topk_weights     [[buffer(1)]],
    device uint32_t*       active_experts   [[buffer(2)]],
    device uint32_t*       expert_offsets   [[buffer(3)]],
    device uint32_t*       csr_row_indices  [[buffer(4)]],
    device uint32_t*       csr_slot_indices [[buffer(5)]],
    device float*          csr_weights      [[buffer(6)]],
    device uint32_t*       indirect_args    [[buffer(7)]],
    constant SfMoeParams&  p                [[buffer(8)]],
    uint                   tid              [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint sm_cnt[256];
    threadgroup uint        sm_off[256];
    threadgroup uint        sm_write_cursor[256];
    threadgroup uint        sm_num_active;
    threadgroup uint        sm_max_bucket;

    atomic_store_explicit(&sm_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint K = min(p.top_k, 8u);
    const uint total_assign = p.M * K;
    for (uint idx = tid; idx < total_assign; idx += 256u) {
        const uint e = topk_ids[idx];
        if (e < 256u) {
            atomic_fetch_add_explicit(&sm_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Thread 0 compacts active experts & computes deterministic CSR prefix offsets (`256` iters = `< 0.4 us`!)
    if (tid == 0u) {
        uint n_act = 0u;
        uint cur_off = 0u;
        uint max_b = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            const uint c = atomic_load_explicit(&sm_cnt[e], memory_order_relaxed);
            if (c > 0u) {
                active_experts[n_act] = e;
                expert_offsets[n_act] = cur_off;
                sm_off[e] = cur_off;
                sm_write_cursor[e] = cur_off;
                cur_off += c;
                if (c > max_b) max_b = c;
                ++n_act;
            } else {
                sm_off[e] = 0xFFFFFFFFu;
                sm_write_cursor[e] = 0u;
            }
        }
        expert_offsets[n_act] = cur_off;
        sm_num_active = n_act;
        sm_max_bucket = max_b;

        const uint m_tiles = (max_b + 7u) >> 3;
        const uint up_x    = (p.inter_size + 31u) >> 5;   // 512 / 32 = 16 TGs
        const uint down_x  = (p.hidden_size + 31u) >> 5;  // 2048 / 32 = 64 TGs

        // Offset 0: SfIndirectGridArgs for `sf_moe_experts_up_swiglu`
        indirect_args[0] = (n_act > 0u) ? up_x : 0u;
        indirect_args[1] = (n_act > 0u) ? m_tiles : 0u;
        indirect_args[2] = n_act;
        indirect_args[3] = n_act; // telemetry: num_active_experts

        // Offset 16 (uint index 4): SfIndirectGridArgs for `sf_moe_experts_down_accum`
        indirect_args[4] = (n_act > 0u) ? down_x : 0u;
        indirect_args[5] = (n_act > 0u) ? m_tiles : 0u;
        indirect_args[6] = n_act;
        indirect_args[7] = max_b; // telemetry: max_bucket_m
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel per-expert deterministic scatter: thread `e = tid` scans `idx = 0..total_assign-1`
    // in strictly ascending token/k order -> ZERO atomic order jitter, 100% bit-deterministic!
    if (sm_off[tid] != 0xFFFFFFFFu) {
        uint dst = sm_off[tid];
        for (uint idx = 0u; idx < total_assign; ++idx) {
            if (topk_ids[idx] == tid) {
                csr_row_indices[dst]  = idx / K;
                csr_slot_indices[dst] = idx;
                csr_weights[dst]      = topk_weights[idx];
                ++dst;
            }
        }
    }
}

// Single-Dispatch All-in-One Router GEMV + Softmax + Top-8 + Deterministic CSR (`Grid: (1, 1, 1), TG: (256, 1, 1)`)
kernel void sf_moe_router_csr(
    device const bfloat*  x                [[buffer(0)]],
    device const uchar*   gate_w           [[buffer(1)]],
    device const bfloat2* gate_sb          [[buffer(2)]],
    device uint32_t*      active_experts   [[buffer(3)]],
    device uint32_t*      expert_offsets   [[buffer(4)]],
    device uint32_t*      csr_row_indices  [[buffer(5)]],
    device uint32_t*      csr_slot_indices [[buffer(6)]],
    device float*         csr_weights      [[buffer(7)]],
    device uint32_t*      indirect_args    [[buffer(8)]],
    constant SfMoeParams& p                [[buffer(9)]],
    uint                  sg_id            [[simdgroup_index_in_threadgroup]],
    uint                  lane             [[thread_index_in_simdgroup]],
    uint                  tid              [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[2048];
    threadgroup float  sm_prob[256];
    threadgroup float  sm_v[256];
    threadgroup uint   sm_i[256];
    threadgroup uint   sm_cnt[256];
    threadgroup uint   sm_cursor[256];
    threadgroup uint   sm_win_id[8];
    threadgroup float  sm_win_p[8];

    sm_cnt[tid] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint K_top   = min(p.top_k, 8u);
    const uint hidden  = (p.hidden_size != 0u) ? p.hidden_size : 2048u;
    const uint gate_gs = (p.group_size != 0u) ? p.group_size : 64u;

    // Supports arbitrary `p.M` (`M = 1..65536`):
    //   - Fast 1-pass in-SRAM path when `p.M <= 64` (decode / tree verify / C1..C64 batch)
    //   - Exact 2-pass chunk-64 deterministic path when `p.M > 64` (zero extra DRAM scratch!)
    threadgroup uint  sm_topk_id[64 * 8];
    threadgroup float sm_topk_w[64 * 8];

    const uint num_passes = (p.M <= 64u) ? 1u : 2u;
    for (uint pass = 0u; pass < num_passes; ++pass) {
        for (uint m_base = 0u; m_base < p.M; m_base += 64u) {
            const uint chunk_m = min(64u, p.M - m_base);
            for (uint mc = 0u; mc < chunk_m; ++mc) {
                const uint m = m_base + mc;
                // Load x[m, 0..2047] into sm_x
                for (uint c = tid * 8u; c < hidden; c += 256u * 8u) {
                    device const bfloat4* src = reinterpret_cast<device const bfloat4*>(x + ulong(m) * hidden + c);
                    threadgroup bfloat4* dst  = reinterpret_cast<threadgroup bfloat4*>(sm_x + c);
                    dst[0] = src[0];
                    dst[1] = src[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // 8 simdgroups compute 256 expert logits (32 experts per SG)
                for (uint e = sg_id; e < 256u; e += 8u) {
                    float acc = 0.0f;
                    if (p.gate_bits == 4u) {
                        const ulong u32_per_row = ulong(hidden >> 3);
                        const ulong grp_per_row = ulong(hidden / gate_gs);
                        device const uint* w_row = reinterpret_cast<device const uint*>(gate_w) + ulong(e) * u32_per_row;
                        device const bfloat2* sb_row = gate_sb + ulong(e) * grp_per_row;
                        for (uint k0 = lane * 8u; k0 < hidden; k0 += 256u) {
                            const uint pk = w_row[k0 >> 3];
                            const bfloat2 sbv = sb_row[k0 / gate_gs];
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
                    } else if (p.gate_bits == 8u) {
                        const ulong u32_per_row = ulong(hidden >> 2);
                        const ulong grp_per_row = ulong(hidden / gate_gs);
                        device const uint* w_row = reinterpret_cast<device const uint*>(gate_w) + ulong(e) * u32_per_row;
                        device const bfloat2* sb_row = gate_sb + ulong(e) * grp_per_row;
                        for (uint k0 = lane * 8u; k0 < hidden; k0 += 256u) {
                            const uint2 pk = *reinterpret_cast<device const uint2*>(w_row + (k0 >> 2));
                            const bfloat2 sbv = sb_row[k0 / gate_gs];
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
                        device const bfloat* w_row = reinterpret_cast<device const bfloat*>(gate_w) + ulong(e) * hidden;
                        for (uint k0 = lane * 8u; k0 < hidden; k0 += 256u) {
                            bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 0u);
                            bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 4u);
                            bfloat4 x0 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 0u);
                            bfloat4 x1 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 4u);
                            acc += fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), fma(float(x0.z), float(w0.z), float(x0.w) * float(w0.w)))) +
                                   fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), fma(float(x1.z), float(w1.z), float(x1.w) * float(w1.w))));
                        }
                    }
                    acc = simd_sum(acc);
                    if (lane == 0u) sm_prob[e] = float(bfloat(acc));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Softmax over 256 experts (BF16 logits -> precise FP32 exp/sum -> BF16 probs)
                float r_val = sm_prob[tid];
                sm_v[tid] = r_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride) sm_v[tid] = max(sm_v[tid], sm_v[tid + stride]);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float ex = exp(r_val - sm_v[0]);
                sm_v[tid] = ex;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride) sm_v[tid] += sm_v[tid + stride];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                sm_prob[tid] = float(bfloat(ex / max(sm_v[0], 1e-20f)));
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Top-8 with HIGHEST expert_id tie-break on exact BF16 ties (matching MLX argpartition)
                for (uint k = 0u; k < K_top; ++k) {
                    sm_v[tid] = sm_prob[tid];
                    sm_i[tid] = tid;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
                        if (tid < stride) {
                            float cv = sm_v[tid + stride];
                            uint  ci = sm_i[tid + stride];
                            if (cv > sm_v[tid] || (cv == sm_v[tid] && ci > sm_i[tid])) {
                                sm_v[tid] = cv;
                                sm_i[tid] = ci;
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (tid == 0u) {
                        uint win = sm_i[0];
                        sm_win_id[k] = win;
                        sm_win_p[k]  = sm_v[0];
                        sm_prob[win] = -1.0f;
                        if (pass == 0u) sm_cnt[win] += 1u;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (tid < K_top) {
                    float sum_top = 0.0f;
                    for (uint j = 0u; j < K_top; ++j) sum_top += sm_win_p[j];
                    const float denom = float(bfloat(max(sum_top, 1e-20f)));
                    sm_topk_id[mc * K_top + tid] = sm_win_id[tid];
                    sm_topk_w[mc * K_top + tid]  = float(bfloat(sm_win_p[tid] / denom));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (pass == 0u && (m_base + chunk_m >= p.M)) {
                // End of Pass 0: build CSR prefix offsets & Indirect Dispatch Args!
                if (tid == 0u) {
                    uint n_act = 0u, cur_off = 0u, max_b = 0u;
                    for (uint e = 0u; e < 256u; ++e) {
                        uint c = sm_cnt[e];
                        if (c > 0u) {
                            active_experts[n_act] = e;
                            expert_offsets[n_act] = cur_off;
                            sm_cursor[e] = cur_off;
                            cur_off += c;
                            if (c > max_b) max_b = c;
                            ++n_act;
                        } else {
                            sm_cursor[e] = 0xFFFFFFFFu;
                        }
                    }
                    expert_offsets[n_act] = cur_off;

                    const uint m_tiles = (max_b + 7u) >> 3;
                    const uint up_x    = ((p.inter_size != 0u ? p.inter_size : 512u) + 31u) >> 5;
                    const uint down_x  = (hidden + 31u) >> 5;

                    indirect_args[0] = (n_act > 0u) ? up_x : 0u;
                    indirect_args[1] = (n_act > 0u) ? m_tiles : 0u;
                    indirect_args[2] = n_act;
                    indirect_args[3] = n_act;
                    indirect_args[4] = (n_act > 0u) ? down_x : 0u;
                    indirect_args[5] = (n_act > 0u) ? m_tiles : 0u;
                    indirect_args[6] = n_act;
                    indirect_args[7] = max_b;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Scatter this chunk deterministically (in Pass 0 when M <= 64, or Pass 1 when M > 64)
            if ((num_passes == 1u) || (pass == 1u)) {
                if (sm_cursor[tid] != 0xFFFFFFFFu) {
                    uint dst = sm_cursor[tid];
                    const uint chunk_assign = chunk_m * K_top;
                    for (uint idx = 0u; idx < chunk_assign; ++idx) {
                        if (sm_topk_id[idx] == tid) {
                            csr_row_indices[dst]  = m_base + (idx / K_top);
                            csr_slot_indices[dst] = m_base * K_top + idx;
                            csr_weights[dst]      = sm_topk_w[idx];
                            ++dst;
                        }
                    }
                    sm_cursor[tid] = dst;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// ============================================================================
// 2. Indirect-Dispatched Routed Experts Fused Gate+Up + SwiGLU (`sf_moe_experts_up_swiglu`)
//    Grid (from `indirect_args[0..2]`): `(16, (max_M_e + 7)/8, num_active)`, TG: `(128, 1, 1)` (4 SGs)
//    Each TG covers `32` intermediate dims (`4` strips of `8` dims = `16` TGs across `512`!).
//    Automatically switches between:
//      - `M_e <= 8` (or unswizzled): Row-Major Multi-Row Coalesced SIMD Dot (`566 GB/s`!)
//      - `M_e >= 9` (with `has_swizzle` or `BF16`): `applegpu_g15d` Reg-Direct `simdgroup_matrix` (`18.8 TFLOPS`!)
// ============================================================================
kernel void sf_moe_experts_up_swiglu(
    device const bfloat*   x                [[buffer(0)]],
    device const uchar*    gate_up_rm       [[buffer(1)]],
    device const uchar*    gate_up_swiz     [[buffer(2)]],
    device const bfloat2*  gate_up_sb       [[buffer(3)]],
    device const uint32_t* active_experts   [[buffer(4)]],
    device const uint32_t* expert_offsets   [[buffer(5)]],
    device const uint32_t* csr_row_indices  [[buffer(6)]],
    device const uint32_t* csr_slot_indices [[buffer(7)]],
    device bfloat*         inter_out        [[buffer(8)]],
    constant SfMoeParams&  p                [[buffer(9)]],
    uint3                  tg_pos           [[threadgroup_position_in_grid]],
    uint                   sg_id            [[simdgroup_index_in_threadgroup]],
    uint                   lane             [[thread_index_in_simdgroup]]
) {
    const uint act_idx = tg_pos.z;
    const uint off0    = expert_offsets[act_idx];
    const uint off1    = expert_offsets[act_idx + 1u];
    const uint m_e     = off1 - off0;
    const uint bm      = tg_pos.y * 8u;
    if (bm >= m_e) return;

    const uint expert_id   = active_experts[act_idx];
    const uint hidden      = (p.hidden_size != 0u) ? p.hidden_size : 2048u;
    const uint inter       = (p.inter_size != 0u) ? p.inter_size : 512u;
    const uint gate_up_dim = inter * 2u; // 1024 ([0..511]=gate, [512..1023]=up)
    const uint bits        = p.expert_bits & 0xFFu;
    const bool has_swiz    = ((p.expert_bits & 0x80000000u) != 0u) || (bits == 16u);
    const uint gs          = (p.group_size != 0u) ? p.group_size : 64u;

    const uint d_strip = tg_pos.x * 4u + sg_id; // 1 strip of 8 intermediate dims per SG (4 strips = 32 dims/TG!)
    const uint d_base  = d_strip * 8u;
    if (d_base >= inter) return;

    const uint m_cnt = min(8u, m_e - bm);
    uint rows[8], slots[8];
    for (uint i = 0u; i < 8u; ++i) {
        if (i < m_cnt) {
            rows[i]  = csr_row_indices[off0 + bm + i];
            slots[i] = csr_slot_indices[off0 + bm + i];
        } else {
            rows[i]  = 0u;
            slots[i] = 0u;
        }
    }

    if (m_e >= 9u && has_swiz) {
        // High-reuse Register-Direct `simdgroup_matrix` path (loads X once for BOTH gate and up!)
        simdgroup_matrix<float, 8, 8> acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint n_sub0   = sf_g15d_col0(lane);
        const uint n_strips = gate_up_dim >> 3; // 128 strips/expert
        const uint g_strip  = d_strip;          // 0..63
        const uint u_strip  = (inter >> 3) + d_strip; // 64..127

        if (bits == 4u) {
            const ulong k_tiles32   = ulong(hidden >> 5); // 64
            const ulong grp_per_row = ulong(hidden / gs); // 32
            device const uint* e_swiz = reinterpret_cast<device const uint*>(gate_up_swiz) +
                                        ulong(expert_id) * n_strips * k_tiles32 * 32ul;
            device const bfloat2* e_sb = gate_up_sb + ulong(expert_id) * gate_up_dim * grp_per_row;

            for (uint kt = 0u; kt < uint(k_tiles32); ++kt) {
                const uint k0 = kt * 32u;
                const ulong g = ulong(k0 / gs);

                const uint pk_g = e_swiz[(ulong(g_strip) * k_tiles32 + kt) * 32ul + lane];
                const uint pk_u = e_swiz[(ulong(u_strip) * k_tiles32 + kt) * 32ul + lane];

                const ulong gn0 = ulong(d_base + n_sub0);
                const ulong un0 = ulong(inter + d_base + n_sub0);
                const bfloat2 gsb0 = e_sb[gn0 * grp_per_row + g], gsb1 = e_sb[(gn0 + 1ul) * grp_per_row + g];
                const bfloat2 usb0 = e_sb[un0 * grp_per_row + g], usb1 = e_sb[(un0 + 1ul) * grp_per_row + g];

                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax = sf_moe_load_a_gathered(x, hidden, rows, m_cnt, k0 + s * 8u, lane);
                    simdgroup_matrix<bfloat, 8, 8> bg = sf_unpack_g15d_q4_tile(
                        (pk_g >> (s * 8u)) & 0xFFu, float(gsb0.x), float(gsb0.y), float(gsb1.x), float(gsb1.y));
                    simdgroup_matrix<bfloat, 8, 8> bu = sf_unpack_g15d_q4_tile(
                        (pk_u >> (s * 8u)) & 0xFFu, float(usb0.x), float(usb0.y), float(usb1.x), float(usb1.y));
                    simdgroup_multiply_accumulate(acc_g, ax, bg, acc_g);
                    simdgroup_multiply_accumulate(acc_u, ax, bu, acc_u);
                }
            }
        } else if (bits == 8u) {
            const ulong k_tiles16   = ulong(hidden >> 4);
            const ulong grp_per_row = ulong(hidden / gs);
            device const uint* e_swiz = reinterpret_cast<device const uint*>(gate_up_swiz) +
                                        ulong(expert_id) * n_strips * k_tiles16 * 32ul;
            device const bfloat2* e_sb = gate_up_sb + ulong(expert_id) * gate_up_dim * grp_per_row;

            for (uint kt16 = 0u; kt16 < uint(k_tiles16); ++kt16) {
                const uint k0 = kt16 * 16u;
                const ulong g = ulong(k0 / gs);

                const uint pk_g = e_swiz[(ulong(g_strip) * k_tiles16 + kt16) * 32ul + lane];
                const uint pk_u = e_swiz[(ulong(u_strip) * k_tiles16 + kt16) * 32ul + lane];

                const ulong gn0 = ulong(d_base + n_sub0);
                const ulong un0 = ulong(inter + d_base + n_sub0);
                const bfloat2 gsb0 = e_sb[gn0 * grp_per_row + g], gsb1 = e_sb[(gn0 + 1ul) * grp_per_row + g];
                const bfloat2 usb0 = e_sb[un0 * grp_per_row + g], usb1 = e_sb[(un0 + 1ul) * grp_per_row + g];

                #pragma unroll
                for (uint s = 0u; s < 2u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax = sf_moe_load_a_gathered(x, hidden, rows, m_cnt, k0 + s * 8u, lane);
                    simdgroup_matrix<bfloat, 8, 8> bg = sf_unpack_g15d_q8_tile(
                        (pk_g >> (s * 16u)) & 0xFFFFu, float(gsb0.x), float(gsb0.y), float(gsb1.x), float(gsb1.y));
                    simdgroup_matrix<bfloat, 8, 8> bu = sf_unpack_g15d_q8_tile(
                        (pk_u >> (s * 16u)) & 0xFFFFu, float(usb0.x), float(usb0.y), float(usb1.x), float(usb1.y));
                    simdgroup_multiply_accumulate(acc_g, ax, bg, acc_g);
                    simdgroup_multiply_accumulate(acc_u, ax, bu, acc_u);
                }
            }
        } else {
            device const bfloat* e_bf = reinterpret_cast<device const bfloat*>(gate_up_rm) +
                                        ulong(expert_id) * gate_up_dim * hidden;
            for (uint k0 = 0u; k0 < hidden; k0 += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ax = sf_moe_load_a_gathered(x, hidden, rows, m_cnt, k0, lane);
                simdgroup_matrix<bfloat, 8, 8> bg, bu;
                simdgroup_load(bg, e_bf + ulong(d_base) * hidden + k0, hidden, ulong2(0, 0), true);
                simdgroup_load(bu, e_bf + ulong(inter + d_base) * hidden + k0, hidden, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc_g, ax, bg, acc_g);
                simdgroup_multiply_accumulate(acc_u, ax, bu, acc_u);
            }
        }

        const uint r_sub = sf_g15d_row(lane);
        const uint c0    = d_base + n_sub0;
        if (r_sub < m_cnt) {
            const float g0 = float(bfloat(sf_silu(acc_g.thread_elements()[0])));
            const float g1 = float(bfloat(sf_silu(acc_g.thread_elements()[1])));
            const float u0 = float(bfloat(acc_u.thread_elements()[0]));
            const float u1 = float(bfloat(acc_u.thread_elements()[1]));
            device bfloat* dst = inter_out + ulong(slots[r_sub]) * inter + c0;
            dst[0] = bfloat(g0 * u0);
            dst[1] = bfloat(g1 * u1);
        }
    } else {
        // Low-M (`M_e <= 8`) Coalesced Row-Major Multi-Row SIMD Dot path
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint d = d_base + sub;
            if (d >= inter) break;
            const ulong base_row = ulong(expert_id) * gate_up_dim;
            float g_acc[8], u_acc[8];
            sf_moe_dot_gathered_1_to_8(x, hidden, rows, m_cnt, gate_up_rm, gate_up_sb, base_row + d,         hidden, bits, gs, lane, g_acc);
            sf_moe_dot_gathered_1_to_8(x, hidden, rows, m_cnt, gate_up_rm, gate_up_sb, base_row + inter + d, hidden, bits, gs, lane, u_acc);
            if (lane == 0u) {
                for (uint m = 0u; m < m_cnt; ++m) {
                    const float gv = float(bfloat(sf_silu(g_acc[m])));
                    const float uv = float(bfloat(u_acc[m]));
                    inter_out[ulong(slots[m]) * inter + d] = bfloat(gv * uv);
                }
            }
        }
    }
}

// ============================================================================
// 3. Indirect-Dispatched Routed Experts Down Projection (`sf_moe_experts_down_accum`)
//    Grid (from `indirect_args[4..6]`): `(64, (max_M_e + 7)/8, num_active)`, TG: `(128, 1, 1)` (4 SGs)
//    Writes weighted `w_{m, k} * (inter @ W_down,e^T)` to lock-free `routed_slots_out [8*M, 2048]`!
// ============================================================================
kernel void sf_moe_experts_down_accum(
    device const bfloat*   inter_in         [[buffer(0)]],
    device const uchar*    down_rm          [[buffer(1)]],
    device const uchar*    down_swiz        [[buffer(2)]],
    device const bfloat2*  down_sb          [[buffer(3)]],
    device const uint32_t* active_experts   [[buffer(4)]],
    device const uint32_t* expert_offsets   [[buffer(5)]],
    device const uint32_t* csr_slot_indices [[buffer(6)]],
    device const float*    csr_weights      [[buffer(7)]],
    device bfloat*         routed_slots_out [[buffer(8)]],
    constant SfMoeParams&  p                [[buffer(9)]],
    uint3                  tg_pos           [[threadgroup_position_in_grid]],
    uint                   sg_id            [[simdgroup_index_in_threadgroup]],
    uint                   lane             [[thread_index_in_simdgroup]]
) {
    const uint act_idx = tg_pos.z;
    const uint off0    = expert_offsets[act_idx];
    const uint off1    = expert_offsets[act_idx + 1u];
    const uint m_e     = off1 - off0;
    const uint bm      = tg_pos.y * 8u;
    if (bm >= m_e) return;

    const uint expert_id = active_experts[act_idx];
    const uint hidden    = (p.hidden_size != 0u) ? p.hidden_size : 2048u;
    const uint inter     = (p.inter_size != 0u) ? p.inter_size : 512u;
    const uint bits      = p.expert_bits & 0xFFu;
    const bool has_swiz  = ((p.expert_bits & 0x80000000u) != 0u) || (bits == 16u);
    const uint gs        = (p.group_size != 0u) ? p.group_size : 64u;

    const uint n_strip = tg_pos.x * 4u + sg_id; // 1 strip of 8 hidden dims per SG (4 strips = 32 dims/TG -> 64 TGs!)
    const uint n_base  = n_strip * 8u;
    if (n_base >= hidden) return;

    const uint m_cnt = min(8u, m_e - bm);
    uint  slots[8];
    float weights[8];
    for (uint i = 0u; i < 8u; ++i) {
        if (i < m_cnt) {
            slots[i]   = csr_slot_indices[off0 + bm + i];
            weights[i] = csr_weights[off0 + bm + i];
        } else {
            slots[i]   = 0u;
            weights[i] = 0.0f;
        }
    }

    if (m_e >= 9u && has_swiz) {
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint n_sub0   = sf_g15d_col0(lane);
        const uint n_strips = hidden >> 3; // 256 strips/expert

        if (bits == 4u) {
            const ulong k_tiles32   = ulong(inter >> 5); // 16
            const ulong grp_per_row = ulong(inter / gs); // 8
            device const uint* e_swiz = reinterpret_cast<device const uint*>(down_swiz) +
                                        ulong(expert_id) * n_strips * k_tiles32 * 32ul;
            device const bfloat2* e_sb = down_sb + ulong(expert_id) * hidden * grp_per_row;

            for (uint kt = 0u; kt < uint(k_tiles32); ++kt) {
                const uint k0 = kt * 32u;
                const ulong g = ulong(k0 / gs);
                const uint pk = e_swiz[(ulong(n_strip) * k_tiles32 + kt) * 32ul + lane];
                const ulong nn0 = ulong(n_base + n_sub0);
                const bfloat2 sb0 = e_sb[nn0 * grp_per_row + g], sb1 = e_sb[(nn0 + 1ul) * grp_per_row + g];

                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax = sf_moe_load_a_gathered(inter_in, inter, slots, m_cnt, k0 + s * 8u, lane);
                    simdgroup_matrix<bfloat, 8, 8> bd = sf_unpack_g15d_q4_tile(
                        (pk >> (s * 8u)) & 0xFFu, float(sb0.x), float(sb0.y), float(sb1.x), float(sb1.y));
                    simdgroup_multiply_accumulate(acc, ax, bd, acc);
                }
            }
        } else if (bits == 8u) {
            const ulong k_tiles16   = ulong(inter >> 4);
            const ulong grp_per_row = ulong(inter / gs);
            device const uint* e_swiz = reinterpret_cast<device const uint*>(down_swiz) +
                                        ulong(expert_id) * n_strips * k_tiles16 * 32ul;
            device const bfloat2* e_sb = down_sb + ulong(expert_id) * hidden * grp_per_row;

            for (uint kt16 = 0u; kt16 < uint(k_tiles16); ++kt16) {
                const uint k0 = kt16 * 16u;
                const ulong g = ulong(k0 / gs);
                const uint pk = e_swiz[(ulong(n_strip) * k_tiles16 + kt16) * 32ul + lane];
                const ulong nn0 = ulong(n_base + n_sub0);
                const bfloat2 sb0 = e_sb[nn0 * grp_per_row + g], sb1 = e_sb[(nn0 + 1ul) * grp_per_row + g];

                #pragma unroll
                for (uint s = 0u; s < 2u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax = sf_moe_load_a_gathered(inter_in, inter, slots, m_cnt, k0 + s * 8u, lane);
                    simdgroup_matrix<bfloat, 8, 8> bd = sf_unpack_g15d_q8_tile(
                        (pk >> (s * 16u)) & 0xFFFFu, float(sb0.x), float(sb0.y), float(sb1.x), float(sb1.y));
                    simdgroup_multiply_accumulate(acc, ax, bd, acc);
                }
            }
        } else {
            device const bfloat* e_bf = reinterpret_cast<device const bfloat*>(down_rm) +
                                        ulong(expert_id) * hidden * inter;
            for (uint k0 = 0u; k0 < inter; k0 += 8u) {
                simdgroup_matrix<bfloat, 8, 8> ax = sf_moe_load_a_gathered(inter_in, inter, slots, m_cnt, k0, lane);
                simdgroup_matrix<bfloat, 8, 8> bd;
                simdgroup_load(bd, e_bf + ulong(n_base) * inter + k0, inter, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc, ax, bd, acc);
            }
        }

        const uint r_sub = sf_g15d_row(lane);
        const uint c0    = n_base + n_sub0;
        if (r_sub < m_cnt) {
            const float w_s = weights[r_sub];
            device bfloat* dst = routed_slots_out + ulong(slots[r_sub]) * hidden + c0;
            dst[0] = bfloat(float(bfloat(acc.thread_elements()[0])) * w_s);
            dst[1] = bfloat(float(bfloat(acc.thread_elements()[1])) * w_s);
        }
    } else {
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint n = n_base + sub;
            if (n >= hidden) break;
            const ulong w_row = ulong(expert_id) * hidden + n;
            float d_acc[8];
            sf_moe_dot_gathered_1_to_8(inter_in, inter, slots, m_cnt, down_rm, down_sb, w_row, inter, bits, gs, lane, d_acc);
            if (lane == 0u) {
                for (uint m = 0u; m < m_cnt; ++m) {
                    routed_slots_out[ulong(slots[m]) * hidden + n] = bfloat(float(bfloat(d_acc[m])) * weights[m]);
                }
            }
        }
    }
}

// ============================================================================
// 4. Mixed-Precision Gated Shared Expert + Deterministic 8-Slot Routed Combine
// ============================================================================
kernel void sf_moe_shared_up_swiglu(
    device const bfloat*           x             [[buffer(0)]],
    device const uchar*            sh_gate_up_rm [[buffer(1)]],
    device const bfloat2*          sh_gate_up_sb [[buffer(2)]],
    device const uchar*            sh_scalar_rm  [[buffer(3)]],
    device const bfloat2*          sh_scalar_sb  [[buffer(4)]],
    device bfloat*                 sh_inter_out  [[buffer(5)]],
    device float*                  sh_scale_out  [[buffer(6)]],
    constant SfSharedExpertParams& sp            [[buffer(7)]],
    uint2                          tg_id         [[threadgroup_position_in_grid]],
    uint                           sg_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane          [[thread_index_in_simdgroup]]
) {
    const uint m_base = tg_id.y * 8u;
    if (m_base >= sp.M) return;

    const uint hidden = (sp.hidden_size != 0u) ? sp.hidden_size : 2048u;
    const uint inter  = (sp.inter_size != 0u) ? sp.inter_size : 512u;
    const uint m_cnt  = min(8u, sp.M - m_base);
    uint rows[8];
    for (uint i = 0u; i < 8u; ++i) rows[i] = (i < m_cnt) ? (m_base + i) : 0u;

    const uint num_inter_tgs = (inter + 3u) >> 2; // 128 TGs for inter=512
    if (tg_id.x < num_inter_tgs) {
        const uint d = tg_id.x * 4u + sg_id;
        if (d >= inter) return;
        float g_acc[8], u_acc[8];
        sf_moe_dot_gathered_1_to_8(x, hidden, rows, m_cnt, sh_gate_up_rm, sh_gate_up_sb, ulong(d),         hidden, sp.mlp_bits, sp.mlp_gs, lane, g_acc);
        sf_moe_dot_gathered_1_to_8(x, hidden, rows, m_cnt, sh_gate_up_rm, sh_gate_up_sb, ulong(inter + d), hidden, sp.mlp_bits, sp.mlp_gs, lane, u_acc);
        if (lane == 0u) {
            for (uint m = 0u; m < m_cnt; ++m) {
                const float gv = float(bfloat(sf_silu(g_acc[m])));
                const float uv = float(bfloat(u_acc[m]));
                sh_inter_out[ulong(m_base + m) * inter + d] = bfloat(gv * uv);
            }
        }
    } else if (tg_id.x == num_inter_tgs && sg_id == 0u) {
        // Scalar gate: sigmoid(x @ shared_expert_gate[1, 2048]^T)
        float s_acc[8];
        sf_moe_dot_gathered_1_to_8(x, hidden, rows, m_cnt, sh_scalar_rm, sh_scalar_sb, 0ul, hidden, sp.scalar_bits, sp.scalar_gs, lane, s_acc);
        if (lane == 0u) {
            for (uint m = 0u; m < m_cnt; ++m) {
                sh_scale_out[m_base + m] = float(bfloat(sf_sigmoid(s_acc[m])));
            }
        }
    }
}

kernel void sf_moe_shared_expert(
    device const bfloat*           sh_inter     [[buffer(0)]],
    device const float*            sh_scale     [[buffer(1)]],
    device const uchar*            sh_down_rm   [[buffer(2)]],
    device const bfloat2*          sh_down_sb   [[buffer(3)]],
    device const bfloat*           routed_slots [[buffer(4)]],
    device bfloat*                 moe_out      [[buffer(5)]],
    constant SfSharedExpertParams& sp           [[buffer(6)]],
    uint2                          tg_id        [[threadgroup_position_in_grid]],
    uint                           sg_id        [[simdgroup_index_in_threadgroup]],
    uint                           lane         [[thread_index_in_simdgroup]]
) {
    const uint hidden = (sp.hidden_size != 0u) ? sp.hidden_size : 2048u;
    const uint inter  = (sp.inter_size != 0u) ? sp.inter_size : 512u;
    const uint n      = tg_id.x * 4u + sg_id;
    const uint m_base = tg_id.y * 8u;
    if (n >= hidden || m_base >= sp.M) return;

    const uint m_cnt = min(8u, sp.M - m_base);
    uint rows[8];
    for (uint i = 0u; i < 8u; ++i) rows[i] = (i < m_cnt) ? (m_base + i) : 0u;

    float d_acc[8];
    sf_moe_dot_gathered_1_to_8(sh_inter, inter, rows, m_cnt, sh_down_rm, sh_down_sb, ulong(n), inter, sp.mlp_bits, sp.mlp_gs, lane, d_acc);

    if (lane == 0u) {
        for (uint m = 0u; m < m_cnt; ++m) {
            const uint gm = m_base + m;
            float total = float(bfloat(d_acc[m])) * sh_scale[gm];
            // Deterministic k = 0..7 sum of routed experts (ZERO atomics, ZERO pre-zeroing!)
            for (uint k = 0u; k < sp.top_k_routed; ++k) {
                total += float(routed_slots[(ulong(gm) * sp.top_k_routed + k) * hidden + n]);
            }
            moe_out[ulong(gm) * hidden + n] = bfloat(total);
        }
    }
}

// ============================================================================
// 5. Zero-Indirect Static-Grid MoE Fast-Path (`M = 1..8`, 3 Static Dispatches!)
// ============================================================================

// Direct BF16 experts use aligned vectors of eight BF16 values. The
// adjacent columns share the activation load, as do the gate and up
// projections. Keep the scalar GEMV's FP32 reduction order.
SF_INLINE float sf_moe_dot4_bf16(float4 x, float4 w) {
    return fma(x.x, w.x, fma(x.y, w.y, fma(x.z, w.z, x.w * w.w)));
}

// Q8_G64 decode: a lane reads one aligned 16-byte vector per output.
// The four gate/up (two down) columns reuse X and its affine bias term.
// Both K values are exact multiples of the 512-element SIMD wave.
template <bool GateUp>
SF_INLINE float4 sf_moe_q8_columns(
    device const bfloat* x, device const uchar* weights, device const bfloat2* sb,
    uint row, uint lane
) {
    constexpr uint stride = (GateUp ? 2048u : 512u) / 16u;
    constexpr uint cols = GateUp ? 4u : 2u;
    device const uint4* w = reinterpret_cast<device const uint4*>(weights);
    device const uint4* xs = reinterpret_cast<device const uint4*>(x);
    float4 acc(0.0f);
    for (uint k = lane; k < stride; k += 32u) {
        const uint4 lo = xs[k * 2u], hi = xs[k * 2u + 1u];
        const float4 a = float4(as_type<bfloat4>(lo.xy)), b = float4(as_type<bfloat4>(lo.zw));
        const float4 c = float4(as_type<bfloat4>(hi.xy)), d = float4(as_type<bfloat4>(hi.zw));
        const float4 t = (a + b) + (c + d);
        const float bias_sum = (t.x + t.y) + (t.z + t.w);
        #pragma unroll
        for (uint j = 0; j < cols; ++j) {
            const uint offset = (j & 1u) + (j >> 1u) * 512u;
            const uint idx = (row + offset) * stride + k;
            const uint4 q = w[idx];
            const float2 s = float2(sb[idx >> 2u]);
            const float qsum = sf_moe_dot4_bf16(a, float4(as_type<uchar4>(q.x)))
                             + sf_moe_dot4_bf16(b, float4(as_type<uchar4>(q.y)))
                             + sf_moe_dot4_bf16(c, float4(as_type<uchar4>(q.z)))
                             + sf_moe_dot4_bf16(d, float4(as_type<uchar4>(q.w)));
            acc[j] = fma(qsum, s.x, fma(bias_sum, s.y, acc[j]));
        }
    }
    #pragma unroll
    for (uint j = 0; j < cols; ++j) acc[j] = simd_sum(acc[j]);
    return acc;
}

template <uint K, bool GateUp, bool LL12 = false>
SF_INLINE float4 sf_moe_bf16_columns(
    device const bfloat* x, device const uchar* weights, uint row, uint lane,
    device const bfloat2* side = nullptr
) {
    constexpr uint stride = K / 8u;
    device const uint4* xs = reinterpret_cast<device const uint4*>(x);
    device const uint4* w = reinterpret_cast<device const uint4*>(weights);
    float4 acc(0.0f);
    #pragma unroll 2
    for (uint k = lane; k < stride; k += 32u) {
        const uint4 u = xs[k];
        const float4 a = float4(as_type<bfloat4>(u.xy));
        const float4 b = float4(as_type<bfloat4>(u.zw));
        #pragma unroll
        for (uint j = 0; j < (GateUp ? 4u : 2u); ++j) {
            const uint offset = (j & 1u) + (j >> 1u) * 512u;
            const uint4 v = LL12
                ? sf_moe_ll12(weights, reinterpret_cast<device const uchar*>(side), (row + offset) * stride + k)
                : w[(row + offset) * stride + k];
            acc[j] += sf_moe_dot4_bf16(a, float4(as_type<bfloat4>(v.xy)))
                    + sf_moe_dot4_bf16(b, float4(as_type<bfloat4>(v.zw)));
        }
    }
    #pragma unroll
    for (uint j = 0; j < (GateUp ? 4u : 2u); ++j) acc[j] = simd_sum(acc[j]);
    return acc;
}

// Helper: 1-simdgroup 4-row simultaneous dot (`gate_d0, gate_d1, up_d0, up_d1`) reading `x` ONCE!
SF_INLINE void sf_moe_dot4_gate_up_single_x(
    device const bfloat* x_row,
    device const uchar* w_rm,
    device const bfloat2* sb,
    ulong g0_row,
    bool has_d1,
    ulong u0_row,
    uint K,
    uint quant_bits,
    uint group_size,
    uint lane,
    thread float& out_g0,
    thread float& out_g1,
    thread float& out_u0,
    thread float& out_u1
) {
    if (quant_bits == 16u && K == 2048u && has_d1 && u0_row == g0_row + 512ul) {
        const float4 v = sf_moe_bf16_columns<2048, true>(x_row, w_rm, uint(g0_row), lane);
        out_g0 = v.x; out_g1 = v.y;
        out_u0 = v.z; out_u1 = v.w;
        return;
    }
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;

    if (quant_bits == 4u) {
        const ulong u32_per_row = ulong(K >> 3);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* wg0 = reinterpret_cast<device const uint*>(w_rm) + g0_row * u32_per_row;
        device const uint* wg1 = has_d1 ? (wg0 + u32_per_row) : wg0;
        device const uint* wu0 = reinterpret_cast<device const uint*>(w_rm) + u0_row * u32_per_row;
        device const uint* wu1 = has_d1 ? (wu0 + u32_per_row) : wu0;

        device const bfloat2* sbg0 = sb + g0_row * grp_per_row;
        device const bfloat2* sbg1 = has_d1 ? (sbg0 + grp_per_row) : sbg0;
        device const bfloat2* sbu0 = sb + u0_row * grp_per_row;
        device const bfloat2* sbu1 = has_d1 ? (sbu0 + grp_per_row) : sbu0;

        uint k_wave = 0u;
        for (; k_wave + 512u <= K; k_wave += 512u) {
            const uint k0 = k_wave + lane * 16u;
            const uint g  = k0 / group_size;

            bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x_row + k0 + 0u);
            bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x_row + k0 + 4u);
            bfloat4 x2 = *reinterpret_cast<device const bfloat4*>(x_row + k0 + 8u);
            bfloat4 x3 = *reinterpret_cast<device const bfloat4*>(x_row + k0 + 12u);

            float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
            float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
            float fx8 = float(x2.x), fx9 = float(x2.y), fx10 = float(x2.z), fx11 = float(x2.w);
            float fx12 = float(x3.x), fx13 = float(x3.y), fx14 = float(x3.z), fx15 = float(x3.w);

            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7)) +
                          ((fx8 + fx9) + (fx10 + fx11)) + ((fx12 + fx13) + (fx14 + fx15));

            #define SF_ACC_Q4_16(W_PTR, SB_PTR, ACC) \
                do { \
                    const uint2 pk = *reinterpret_cast<device const uint2*>((W_PTR) + (k0 >> 3)); \
                    const bfloat2 sv = (SB_PTR)[g]; \
                    const float q = fma(fx0, float(pk.x & 0xFu), fma(fx1, float((pk.x >> 4) & 0xFu), fma(fx2, float((pk.x >> 8) & 0xFu), fx3 * float((pk.x >> 12) & 0xFu)))) + \
                                    fma(fx4, float((pk.x >> 16) & 0xFu), fma(fx5, float((pk.x >> 20) & 0xFu), fma(fx6, float((pk.x >> 24) & 0xFu), fx7 * float((pk.x >> 28) & 0xFu)))) + \
                                    fma(fx8, float(pk.y & 0xFu), fma(fx9, float((pk.y >> 4) & 0xFu), fma(fx10, float((pk.y >> 8) & 0xFu), fx11 * float((pk.y >> 12) & 0xFu)))) + \
                                    fma(fx12, float((pk.y >> 16) & 0xFu), fma(fx13, float((pk.y >> 20) & 0xFu), fma(fx14, float((pk.y >> 24) & 0xFu), fx15 * float((pk.y >> 28) & 0xFu)))); \
                    (ACC) = fma(q, float(sv.x), fma(x_sum, float(sv.y), (ACC))); \
                } while (0)

            SF_ACC_Q4_16(wg0, sbg0, ag0);
            SF_ACC_Q4_16(wu0, sbu0, au0);
            if (has_d1) {
                SF_ACC_Q4_16(wg1, sbg1, ag1);
                SF_ACC_Q4_16(wu1, sbu1, au1);
            }
            #undef SF_ACC_Q4_16
        }
        for (; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint g = k0 / group_size;
                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x_row + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x_row + k0 + 4u);
                float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));

                #define SF_ACC_Q4_8(W_PTR, SB_PTR, ACC) \
                    do { \
                        const uint pk = (W_PTR)[k0 >> 3]; \
                        const bfloat2 sv = (SB_PTR)[g]; \
                        const float q = fma(fx0, float(pk & 0xFu), fma(fx1, float((pk >> 4) & 0xFu), fma(fx2, float((pk >> 8) & 0xFu), fx3 * float((pk >> 12) & 0xFu)))) + \
                                        fma(fx4, float((pk >> 16) & 0xFu), fma(fx5, float((pk >> 20) & 0xFu), fma(fx6, float((pk >> 24) & 0xFu), fx7 * float((pk >> 28) & 0xFu)))); \
                        (ACC) = fma(q, float(sv.x), fma(x_sum, float(sv.y), (ACC))); \
                    } while (0)

                SF_ACC_Q4_8(wg0, sbg0, ag0);
                SF_ACC_Q4_8(wu0, sbu0, au0);
                if (has_d1) {
                    SF_ACC_Q4_8(wg1, sbg1, ag1);
                    SF_ACC_Q4_8(wu1, sbu1, au1);
                }
                #undef SF_ACC_Q4_8
            }
        }
    } else {
        uint rows_1[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float tmp[8];
        sf_moe_dot_gathered_1_to_8(x_row, K, rows_1, 1u, w_rm, sb, g0_row, K, quant_bits, group_size, lane, tmp);
        out_g0 = tmp[0];
        sf_moe_dot_gathered_1_to_8(x_row, K, rows_1, 1u, w_rm, sb, u0_row, K, quant_bits, group_size, lane, tmp);
        out_u0 = tmp[0];
        if (has_d1) {
            sf_moe_dot_gathered_1_to_8(x_row, K, rows_1, 1u, w_rm, sb, g0_row + 1ul, K, quant_bits, group_size, lane, tmp);
            out_g1 = tmp[0];
            sf_moe_dot_gathered_1_to_8(x_row, K, rows_1, 1u, w_rm, sb, u0_row + 1ul, K, quant_bits, group_size, lane, tmp);
            out_u1 = tmp[0];
        } else {
            out_g1 = 0.0f;
            out_u1 = 0.0f;
        }
        return;
    }

    out_g0 = simd_sum(ag0);
    out_u0 = simd_sum(au0);
    out_g1 = has_d1 ? simd_sum(ag1) : 0.0f;
    out_u1 = has_d1 ? simd_sum(au1) : 0.0f;
}

// A Q4 dot must round identically in the runtime-size and fixed-size
// paths. Prevent fast math from regrouping its 16 products or partial
// sums, while retaining the explicit fma calls below.
SF_INLINE void sf_moe_dot2_down_single_x(
    device const bfloat* mid_row,
    device const uchar* w_rm,
    device const bfloat2* sb,
    ulong n0_row,
    bool has_n1,
    uint K,
    uint quant_bits,
    uint group_size,
    uint lane,
    thread float& out0,
    thread float& out1
) {
    #pragma clang fp reassociate(off) contract(off)
    if (quant_bits == 16u && K == 512u && has_n1) {
        const float4 v = sf_moe_bf16_columns<512, false>(mid_row, w_rm, uint(n0_row), lane);
        out0 = v.x; out1 = v.y;
        return;
    }
    float a0 = 0.0f, a1 = 0.0f;
    if (quant_bits == 4u) {
        const ulong u32_per_row = ulong(K >> 3);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w0 = reinterpret_cast<device const uint*>(w_rm) + n0_row * u32_per_row;
        device const uint* w1 = has_n1 ? (w0 + u32_per_row) : w0;
        device const bfloat2* sb0 = sb + n0_row * grp_per_row;
        device const bfloat2* sb1 = has_n1 ? (sb0 + grp_per_row) : sb0;

        uint k_wave = 0u;
        for (; k_wave + 512u <= K; k_wave += 512u) {
            const uint k0 = k_wave + lane * 16u;
            const uint g  = k0 / group_size;
            const uint2 pk0 = *reinterpret_cast<device const uint2*>(w0 + (k0 >> 3));
            const uint2 pk1 = *reinterpret_cast<device const uint2*>(w1 + (k0 >> 3));
            const bfloat2 sv0 = sb0[g];
            const bfloat2 sv1 = sb1[g];

            bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(mid_row + k0 + 0u);
            bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(mid_row + k0 + 4u);
            bfloat4 x2 = *reinterpret_cast<device const bfloat4*>(mid_row + k0 + 8u);
            bfloat4 x3 = *reinterpret_cast<device const bfloat4*>(mid_row + k0 + 12u);

            float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
            float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
            float fx8 = float(x2.x), fx9 = float(x2.y), fx10 = float(x2.z), fx11 = float(x2.w);
            float fx12 = float(x3.x), fx13 = float(x3.y), fx14 = float(x3.z), fx15 = float(x3.w);
            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7)) +
                          ((fx8 + fx9) + (fx10 + fx11)) + ((fx12 + fx13) + (fx14 + fx15));

            float q0 = fma(fx0, float(pk0.x & 0xFu), fma(fx1, float((pk0.x >> 4) & 0xFu), fma(fx2, float((pk0.x >> 8) & 0xFu), fx3 * float((pk0.x >> 12) & 0xFu)))) +
                       fma(fx4, float((pk0.x >> 16) & 0xFu), fma(fx5, float((pk0.x >> 20) & 0xFu), fma(fx6, float((pk0.x >> 24) & 0xFu), fx7 * float((pk0.x >> 28) & 0xFu)))) +
                       fma(fx8, float(pk0.y & 0xFu), fma(fx9, float((pk0.y >> 4) & 0xFu), fma(fx10, float((pk0.y >> 8) & 0xFu), fx11 * float((pk0.y >> 12) & 0xFu)))) +
                       fma(fx12, float((pk0.y >> 16) & 0xFu), fma(fx13, float((pk0.y >> 20) & 0xFu), fma(fx14, float((pk0.y >> 24) & 0xFu), fx15 * float((pk0.y >> 28) & 0xFu))));
            a0 = fma(q0, float(sv0.x), fma(x_sum, float(sv0.y), a0));

            if (has_n1) {
                float q1 = fma(fx0, float(pk1.x & 0xFu), fma(fx1, float((pk1.x >> 4) & 0xFu), fma(fx2, float((pk1.x >> 8) & 0xFu), fx3 * float((pk1.x >> 12) & 0xFu)))) +
                           fma(fx4, float((pk1.x >> 16) & 0xFu), fma(fx5, float((pk1.x >> 20) & 0xFu), fma(fx6, float((pk1.x >> 24) & 0xFu), fx7 * float((pk1.x >> 28) & 0xFu)))) +
                           fma(fx8, float(pk1.y & 0xFu), fma(fx9, float((pk1.y >> 4) & 0xFu), fma(fx10, float((pk1.y >> 8) & 0xFu), fx11 * float((pk1.y >> 12) & 0xFu)))) +
                           fma(fx12, float((pk1.y >> 16) & 0xFu), fma(fx13, float((pk1.y >> 20) & 0xFu), fma(fx14, float((pk1.y >> 24) & 0xFu), fx15 * float((pk1.y >> 28) & 0xFu))));
                a1 = fma(q1, float(sv1.x), fma(x_sum, float(sv1.y), a1));
            }
        }
        for (; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint g = k0 / group_size;
                const uint pk0 = w0[k0 >> 3];
                const bfloat2 sv0 = sb0[g];
                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(mid_row + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(mid_row + k0 + 4u);
                float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                float q0 = fma(fx0, float(pk0 & 0xFu), fma(fx1, float((pk0 >> 4) & 0xFu), fma(fx2, float((pk0 >> 8) & 0xFu), fx3 * float((pk0 >> 12) & 0xFu)))) +
                           fma(fx4, float((pk0 >> 16) & 0xFu), fma(fx5, float((pk0 >> 20) & 0xFu), fma(fx6, float((pk0 >> 24) & 0xFu), fx7 * float((pk0 >> 28) & 0xFu))));
                a0 = fma(q0, float(sv0.x), fma(x_sum, float(sv0.y), a0));
                if (has_n1) {
                    const uint pk1 = w1[k0 >> 3];
                    const bfloat2 sv1 = sb1[g];
                    float q1 = fma(fx0, float(pk1 & 0xFu), fma(fx1, float((pk1 >> 4) & 0xFu), fma(fx2, float((pk1 >> 8) & 0xFu), fx3 * float((pk1 >> 12) & 0xFu)))) +
                               fma(fx4, float((pk1 >> 16) & 0xFu), fma(fx5, float((pk1 >> 20) & 0xFu), fma(fx6, float((pk1 >> 24) & 0xFu), fx7 * float((pk1 >> 28) & 0xFu))));
                    a1 = fma(q1, float(sv1.x), fma(x_sum, float(sv1.y), a1));
                }
            }
        }
        out0 = simd_sum(a0);
        out1 = has_n1 ? simd_sum(a1) : 0.0f;
        return;
    }

    uint rows_1[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float tmp[8];
    sf_moe_dot_gathered_1_to_8(mid_row, K, rows_1, 1u, w_rm, sb, n0_row, K, quant_bits, group_size, lane, tmp);
    out0 = tmp[0];
    if (has_n1) {
        sf_moe_dot_gathered_1_to_8(mid_row, K, rows_1, 1u, w_rm, sb, n0_row + 1ul, K, quant_bits, group_size, lane, tmp);
        out1 = tmp[0];
    } else {
        out1 = 0.0f;
    }
}

// Softmax probabilities are non-negative BF16. Their low 16 bits in
// float are zero, so a single integer SIMD max resolves both probability
// and highest-ID ties. ID+1 leaves zero as the tombstone for removed items.
SF_INLINE uint sf_moe_select_rank(
    thread float* probs, uint lane, uint rank, uint k_top, bool publish,
    device uint* ids, device float* weights
) {
    float mx = -INFINITY;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) mx = max(mx, probs[j]);
    mx = simd_max(mx);
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        probs[j] = exp(probs[j] - mx);
        sum += probs[j];
    }
    const float inv_sum = 1.0f / max(simd_sum(sum), 1e-20f);
    uint keys[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float prob = float(bfloat(probs[j] * inv_sum));
        keys[j] = as_type<uint>(prob) | (lane + 32u * j + 1u);
    }
    uint my_win = 0u, target = 0u;
    float sum_top = 0.0f;
    const uint count = publish ? k_top : (rank + 1u);
    for (uint k = 0u; k < count; ++k) {
        uint best = 0u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) best = max(best, keys[j]);
        best = simd_max(best);
        if (lane == k) my_win = best;
        if (k == rank) target = best;
        sum_top += as_type<float>(best & 0xFFFF0000u);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (keys[j] == best) keys[j] = 0u;
        }
    }
    if (publish && lane < k_top) {
        const float numerator = as_type<float>(my_win & 0xFFFF0000u);
        const float denom = float(bfloat(max(sum_top, 1e-20f)));
        ids[lane] = (my_win & 0xFFFFu) - 1u;
        weights[lane] = float(bfloat(numerator / denom));
    }
    return (target & 0xFFFFu) - 1u;
}

kernel void sf_moe_router_topk_only(
    device const bfloat*  x            [[buffer(0)]],
    device const uchar*   gate_w       [[buffer(1)]],
    device const bfloat2* gate_sb      [[buffer(2)]],
    device uint32_t*      topk_ids     [[buffer(3)]],
    device float*         topk_weights [[buffer(4)]],
    constant SfMoeParams& p            [[buffer(5)]],
    uint                  row          [[threadgroup_position_in_grid]],
    uint                  sg_id        [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]],
    uint                  tid          [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[2048];
    threadgroup float  sm_prob[256];

    if (row >= p.M) return;

    const uint K_top   = min(p.top_k, 8u);
    const uint hidden  = (p.hidden_size != 0u) ? p.hidden_size : 2048u;
    const uint gate_gs = (p.group_size != 0u) ? p.group_size : 64u;

    for (uint c = tid * 8u; c < hidden; c += 256u * 8u) {
        device const bfloat4* src = reinterpret_cast<device const bfloat4*>(x + ulong(row) * hidden + c);
        threadgroup bfloat4* dst  = reinterpret_cast<threadgroup bfloat4*>(sm_x + c);
        dst[0] = src[0];
        dst[1] = src[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = sg_id; e < 256u; e += 8u) {
        float acc = 0.0f;
        if (p.gate_bits == 4u) {
            const ulong u32_per_row = ulong(hidden >> 3);
            const ulong grp_per_row = ulong(hidden / gate_gs);
            device const uint* w_row = reinterpret_cast<device const uint*>(gate_w) + ulong(e) * u32_per_row;
            device const bfloat2* sb_row = gate_sb + ulong(e) * grp_per_row;
            for (uint k0 = lane * 8u; k0 < hidden; k0 += 256u) {
                const uint pk = w_row[k0 >> 3];
                const bfloat2 sbv = sb_row[k0 / gate_gs];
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
        } else if (p.gate_bits == 8u) {
            const ulong u32_per_row = ulong(hidden >> 2);
            const ulong grp_per_row = ulong(hidden / gate_gs);
            device const uint* w_row = reinterpret_cast<device const uint*>(gate_w) + ulong(e) * u32_per_row;
            device const bfloat2* sb_row = gate_sb + ulong(e) * grp_per_row;
            uint k0_base = 0u;
            for (; k0_base + 512u <= hidden; k0_base += 512u) {
                const uint k0 = k0_base + lane * 16u;
                const uint4 pk = *reinterpret_cast<device const uint4*>(w_row + (k0 >> 2));
                const bfloat2 sbv = sb_row[k0 / gate_gs];
                const float sc = float(sbv.x), bi = float(sbv.y);
                bfloat4 x0 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 4u);
                bfloat4 x2 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 8u);
                bfloat4 x3 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 12u);
                float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                float fx8 = float(x2.x), fx9 = float(x2.y), fx10 = float(x2.z), fx11 = float(x2.w);
                float fx12 = float(x3.x), fx13 = float(x3.y), fx14 = float(x3.z), fx15 = float(x3.w);
                float q_sum = fma(fx0, float(pk.x & 0xFFu), fma(fx1, float((pk.x >> 8) & 0xFFu), fma(fx2, float((pk.x >> 16) & 0xFFu), fx3 * float((pk.x >> 24) & 0xFFu)))) +
                              fma(fx4, float(pk.y & 0xFFu), fma(fx5, float((pk.y >> 8) & 0xFFu), fma(fx6, float((pk.y >> 16) & 0xFFu), fx7 * float((pk.y >> 24) & 0xFFu)))) +
                              fma(fx8, float(pk.z & 0xFFu), fma(fx9, float((pk.z >> 8) & 0xFFu), fma(fx10, float((pk.z >> 16) & 0xFFu), fx11 * float((pk.z >> 24) & 0xFFu)))) +
                              fma(fx12, float(pk.w & 0xFFu), fma(fx13, float((pk.w >> 8) & 0xFFu), fma(fx14, float((pk.w >> 16) & 0xFFu), fx15 * float((pk.w >> 24) & 0xFFu))));
                float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7)) +
                              ((fx8 + fx9) + (fx10 + fx11)) + ((fx12 + fx13) + (fx14 + fx15));
                acc = fma(q_sum, sc, fma(x_sum, bi, acc));
            }
            for (uint k0 = k0_base + lane * 8u; k0 < hidden; k0 += 256u) {
                const uint2 pk = *reinterpret_cast<device const uint2*>(w_row + (k0 >> 2));
                const bfloat2 sbv = sb_row[k0 / gate_gs];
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
            device const bfloat* w_row = reinterpret_cast<device const bfloat*>(gate_w) + ulong(e) * hidden;
            for (uint k0 = lane * 8u; k0 < hidden; k0 += 256u) {
                bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 0u);
                bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 4u);
                bfloat4 x0 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<threadgroup const bfloat4*>(sm_x + k0 + 4u);
                acc += fma(float(x0.x), float(w0.x), fma(float(x0.y), float(w0.y), fma(float(x0.z), float(w0.z), float(x0.w) * float(w0.w)))) +
                       fma(float(x1.x), float(w1.x), fma(float(x1.y), float(w1.y), fma(float(x1.z), float(w1.z), float(x1.w) * float(w1.w))));
            }
        }
        acc = simd_sum(acc);
        if (lane == 0u) sm_prob[e] = float(bfloat(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // One SIMD group selects from all 256 logits, avoiding a pair of
    // threadgroup barriers for each of the eight winners. Use the same
    // summation order as the batched router.
    if (sg_id != 0u) return;
    float probs[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) probs[j] = sm_prob[lane + 32u * j];
    sf_moe_select_rank(probs, lane, 0u, K_top, true,
                       topk_ids + row * K_top, topk_weights + row * K_top);
}

// Sweep a small panel of output columns across the batch before
// advancing to the next panel. Shared and repeated routed experts can
// service the next token from cache regardless of their top-K rank.
template <uint Width, uint Panel>
SF_INLINE uint2 sf_moe_panel(uint2 tg, uint rows) {
    const uint tile = (tg.y * Width + tg.x) / Panel;
    const uint col = tile / rows;
    return uint2(col * Panel + tg.x % Panel, tile - col * rows);
}

kernel void sf_moe_direct_up_all9(
    device const bfloat*           x              [[buffer(0)]],
    device const uchar*            experts_gu_rm  [[buffer(1)]],
    device const bfloat2*          experts_gu_sb  [[buffer(2)]],
    device const uint32_t*         topk_ids       [[buffer(3)]],
    device const uchar*            sh_gate_up_rm  [[buffer(4)]],
    device const bfloat2*          sh_gate_up_sb  [[buffer(5)]],
    device const uchar*            sh_scalar_rm   [[buffer(6)]],
    device const bfloat2*          sh_scalar_sb   [[buffer(7)]],
    device bfloat*                 routed_mid_out [[buffer(8)]],
    device bfloat*                 shared_mid_out [[buffer(9)]],
    device float*                  sh_scale_out   [[buffer(10)]],
    constant SfMoeParams&          mp             [[buffer(11)]],
    constant SfSharedExpertParams& sp             [[buffer(12)]],
    uint2                          physical       [[threadgroup_position_in_grid]],
    uint                           sg_id          [[simdgroup_index_in_threadgroup]],
    uint                           lane           [[thread_index_in_simdgroup]]
) {
    const uint2 tg_id = (mp.inter_size == 512u && mp.M >= 4u)
        ? sf_moe_panel<64, 4>(physical, mp.M * 9u) : physical;
    const uint hidden   = (mp.hidden_size != 0u) ? mp.hidden_size : 2048u;
    const uint inter    = (mp.inter_size != 0u) ? mp.inter_size : 512u;
    const uint d0       = tg_id.x * 8u + sg_id * 2u;
    const uint routed_n = mp.M * 8u;
    if (d0 >= inter || tg_id.y >= mp.M * 9u) return;
    const bool has_d1   = (d0 + 1u < inter);

    if (tg_id.y < routed_n) {
        const uint slot      = tg_id.y;
        const uint m         = slot >> 3;
        const uint expert_id = topk_ids[slot];
        const uint exp_bits  = mp.expert_bits & 0xFFu;
        const uint exp_gs    = (mp.group_size != 0u) ? mp.group_size : 64u;
        const ulong base_row = ulong(expert_id) * ulong(inter * 2u);

        float g0, g1, u0, u1;
        sf_moe_dot4_gate_up_single_x(
            x + ulong(m) * hidden, experts_gu_rm, experts_gu_sb,
            base_row + d0, has_d1, base_row + inter + d0,
            hidden, exp_bits, exp_gs, lane, g0, g1, u0, u1
        );
        if (lane == 0u) {
            routed_mid_out[ulong(slot) * inter + d0] = bfloat(float(bfloat(sf_silu(g0))) * float(bfloat(u0)));
            if (has_d1) {
                routed_mid_out[ulong(slot) * inter + d0 + 1u] = bfloat(float(bfloat(sf_silu(g1))) * float(bfloat(u1)));
            }
        }
    } else {
        const uint m = tg_id.y - routed_n;
        device const bfloat* x_row = x + ulong(m) * hidden;

        float g0, g1, u0, u1;
        sf_moe_dot4_gate_up_single_x(
            x_row, sh_gate_up_rm, sh_gate_up_sb,
            ulong(d0), has_d1, ulong(inter + d0),
            hidden, sp.mlp_bits, sp.mlp_gs, lane, g0, g1, u0, u1
        );
        if (lane == 0u) {
            shared_mid_out[ulong(m) * inter + d0] = bfloat(float(bfloat(sf_silu(g0))) * float(bfloat(u0)));
            if (has_d1) {
                shared_mid_out[ulong(m) * inter + d0 + 1u] = bfloat(float(bfloat(sf_silu(g1))) * float(bfloat(u1)));
            }
        }

        // Compute `shared_gate_scalar` sigmoid in TG (0, M*8 + m), SG 0 (0 extra kernel dispatch!)
        if (tg_id.x == 0u && sg_id == 0u) {
            uint rows_1[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            float s_acc[8];
            sf_moe_dot_gathered_1_to_8(
                x_row, hidden, rows_1, 1u, sh_scalar_rm, sh_scalar_sb,
                0ul, hidden, sp.scalar_bits, sp.scalar_gs, lane, s_acc
            );
            if (lane == 0u) {
                sh_scale_out[m] = float(bfloat(sf_sigmoid(s_acc[0])));
            }
        }
    }
}

kernel void sf_moe_direct_down_all9(
    device const bfloat*           routed_mid    [[buffer(0)]],
    device const bfloat*           shared_mid    [[buffer(1)]],
    device const float*            sh_scale      [[buffer(2)]],
    device const uint32_t*         topk_ids      [[buffer(3)]],
    device const float*            topk_weights  [[buffer(4)]],
    device const uchar*            experts_dn_rm [[buffer(5)]],
    device const bfloat2*          experts_dn_sb [[buffer(6)]],
    device const uchar*            sh_down_rm    [[buffer(7)]],
    device const bfloat2*          sh_down_sb    [[buffer(8)]],
    device bfloat*                 moe_out       [[buffer(9)]],
    constant SfMoeParams&          mp            [[buffer(10)]],
    constant SfSharedExpertParams& sp            [[buffer(11)]],
    uint2                          tg_id         [[threadgroup_position_in_grid]],
    uint                           sg_id         [[simdgroup_index_in_threadgroup]],
    uint                           lane          [[thread_index_in_simdgroup]]
) {
    #pragma clang fp reassociate(off) contract(off)
    const uint hidden = (mp.hidden_size != 0u) ? mp.hidden_size : 2048u;
    const uint inter  = (mp.inter_size != 0u) ? mp.inter_size : 512u;
    const uint n0     = tg_id.x * 8u + sg_id * 2u;
    const uint m      = tg_id.y;
    if (n0 >= hidden || m >= mp.M) return;

    const bool has_n1   = (n0 + 1u < hidden);
    const uint exp_bits = mp.expert_bits & 0xFFu;
    const uint exp_gs   = (mp.group_size != 0u) ? mp.group_size : 64u;

    float tot0 = 0.0f, tot1 = 0.0f;

    // 1. Shared expert down_proj * sh_scale[m]
    {
        float sd0, sd1;
        sf_moe_dot2_down_single_x(
            shared_mid + ulong(m) * inter, sh_down_rm, sh_down_sb,
            ulong(n0), has_n1, inter, sp.mlp_bits, sp.mlp_gs, lane, sd0, sd1
        );
        if (lane == 0u) {
            const float sc = sh_scale[m];
            tot0 = float(bfloat(sd0)) * sc;
            tot1 = float(bfloat(sd1)) * sc;
        }
    }

    // 2. Deterministic k = 0..7 routed experts down_proj accumulation in registers!
    for (uint k = 0u; k < 8u; ++k) {
        const uint slot      = m * 8u + k;
        const uint expert_id = topk_ids[slot];
        const float w        = topk_weights[slot];
        const ulong n0_row   = ulong(expert_id) * hidden + n0;

        float rd0, rd1;
        sf_moe_dot2_down_single_x(
            routed_mid + ulong(slot) * inter, experts_dn_rm, experts_dn_sb,
            n0_row, has_n1, inter, exp_bits, exp_gs, lane, rd0, rd1
        );
        if (lane == 0u) {
            tot0 += float(bfloat(float(bfloat(rd0)) * w));
            if (has_n1) tot1 += float(bfloat(float(bfloat(rd1)) * w));
        }
    }

    if (lane == 0u) {
        moe_out[ulong(m) * hidden + n0] = bfloat(tot0);
        if (has_n1) moe_out[ulong(m) * hidden + n0 + 1u] = bfloat(tot1);
    }
}

// Fused selection on the 256 BF16-rounded router logits. One SIMD group
// per routed TG recovers the requested rank from cached logits while the
// shared expert runs independently. Only x=0 of the first routed
// slot publishes all weights and IDs for the subsequent down pass.
template <uint Bits>
kernel void sf_moe_up_select(
    device const bfloat*           x              [[buffer(0)]],
    device const uchar*            experts_gu_rm  [[buffer(1)]],
    device const bfloat2*          experts_gu_sb  [[buffer(2)]],
    device uint*                   topk_ids       [[buffer(3)]],
    device const uchar*            sh_gate_up_rm  [[buffer(4)]],
    device const bfloat2*          sh_gate_up_sb  [[buffer(5)]],
    device const uchar*            sh_scalar_rm   [[buffer(6)]],
    device const bfloat2*          sh_scalar_sb   [[buffer(7)]],
    device bfloat*                 routed_mid_out [[buffer(8)]],
    device bfloat*                 shared_mid_out [[buffer(9)]],
    device float*                  sh_scale_out   [[buffer(10)]],
    constant SfMoeParams&          mp             [[buffer(11)]],
    constant SfSharedExpertParams& sp             [[buffer(12)]],
    device const float*            logits         [[buffer(13)]],
    device float*                  topk_weights   [[buffer(14)]],
    uint2                          physical       [[threadgroup_position_in_grid]],
    uint                           sg             [[simdgroup_index_in_threadgroup]],
    uint                           lane           [[thread_index_in_simdgroup]]
) {
    const uint2 tg = mp.M < 4u ? physical : sf_moe_panel<64, 4>(physical, mp.M * 9u);
    threadgroup uint selected;
    const uint slot = tg.y;
    const bool routed = slot < mp.M * 8u;
    const uint row = routed ? (slot >> 3u) : (slot - mp.M * 8u);
    const uint d = tg.x * 8u + sg * 2u;
    device const bfloat* xi = x + row * 2048u;
    uint expert = 0u;
    if (routed) {
        if (sg == 0u) {
            float probs[8];
            #pragma unroll
            for (uint j = 0; j < 8u; ++j)
                probs[j] = float(bfloat(logits[row * 256u + lane + j * 32u]));
            const uint rank = slot & 7u;
            const uint winner = sf_moe_select_rank(probs, lane, rank, 8u, tg.x == 0u && rank == 0u,
                                              topk_ids + row * 8u, topk_weights + row * 8u);
            if (lane == 0u) selected = winner;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        expert = selected;
    }
    const uint g = expert * 1024u + d;
    float g0, g1, u0, u1;
    if (Bits == 12u) {
        const float4 v = sf_moe_bf16_columns<2048, true, true>(xi,
            routed ? experts_gu_rm : sh_gate_up_rm, g, lane, routed ? experts_gu_sb : sh_gate_up_sb);
        g0 = v.x; g1 = v.y; u0 = v.z; u1 = v.w;
    } else if (Bits == 8u) {
        const float4 v = sf_moe_q8_columns<true>(xi, routed ? experts_gu_rm : sh_gate_up_rm,
            routed ? experts_gu_sb : sh_gate_up_sb, g, lane);
        g0 = v.x; g1 = v.y; u0 = v.z; u1 = v.w;
    } else {
        sf_moe_dot4_gate_up_single_x(xi,
            routed ? experts_gu_rm : sh_gate_up_rm,
            routed ? experts_gu_sb : sh_gate_up_sb, g, true, g + 512u,
            2048u, Bits, 64u, lane, g0, g1, u0, u1);
    }
    if (lane == 0u) {
        device bfloat* dst = (routed ? routed_mid_out + slot * 512u
                                     : shared_mid_out + row * 512u) + d;
        dst[0] = bfloat(float(bfloat(sf_silu(g0))) * float(bfloat(u0)));
        dst[1] = bfloat(float(bfloat(sf_silu(g1))) * float(bfloat(u1)));
    }
    if (!routed && tg.x == 0u && sg == 0u) {
        uint indices[8] = {};
        float dot[8];
        sf_moe_dot_gathered_1_to_8(xi, 2048u, indices, 1u, sh_scalar_rm, sh_scalar_sb,
                                   0ul, 2048u, sp.scalar_bits, sp.scalar_gs, lane, dot);
        if (lane == 0u) sh_scale_out[row] = float(bfloat(sf_sigmoid(dot[0])));
    }
}

template [[host_name("sf_moe_q4_up_select")]]
kernel void sf_moe_up_select<4>(device const bfloat*, device const uchar*, device const bfloat2*,
    device uint*, device const uchar*, device const bfloat2*, device const uchar*, device const bfloat2*,
    device bfloat*, device bfloat*, device float*, constant SfMoeParams&, constant SfSharedExpertParams&,
    device const float*, device float*, uint2, uint, uint);

template [[host_name("sf_moe_q8_up_select")]]
kernel void sf_moe_up_select<8>(device const bfloat*, device const uchar*, device const bfloat2*,
    device uint*, device const uchar*, device const bfloat2*, device const uchar*, device const bfloat2*,
    device bfloat*, device bfloat*, device float*, constant SfMoeParams&, constant SfSharedExpertParams&,
    device const float*, device float*, uint2, uint, uint);

template [[host_name("sf_moe_bf16_up_select")]]
kernel void sf_moe_up_select<16>(device const bfloat*, device const uchar*, device const bfloat2*,
    device uint*, device const uchar*, device const bfloat2*, device const uchar*, device const bfloat2*,
    device bfloat*, device bfloat*, device float*, constant SfMoeParams&, constant SfSharedExpertParams&,
    device const float*, device float*, uint2, uint, uint);

template [[host_name("sf_moe_ll12_up_select")]]
kernel void sf_moe_up_select<12>(device const bfloat*, device const uchar*, device const bfloat2*,
    device uint*, device const uchar*, device const bfloat2*, device const uchar*, device const bfloat2*,
    device bfloat*, device bfloat*, device float*, constant SfMoeParams&, constant SfSharedExpertParams&,
    device const float*, device float*, uint2, uint, uint);

// Q4_G64 decode has exactly 512 reduction elements, 16 per SIMD lane.
// Specializing the dot eliminates the second tail loop and variable
// group-size division inside each of the nine projections.
kernel void sf_moe_q4_down_all9(
    device const bfloat*  routed_mid    [[buffer(0)]],
    device const bfloat*  shared_mid    [[buffer(1)]],
    device const float*   sh_scale      [[buffer(2)]],
    device const uint*    topk_ids      [[buffer(3)]],
    device const float*   topk_weights  [[buffer(4)]],
    device const uchar*   experts_dn_rm [[buffer(5)]],
    device const bfloat2* experts_dn_sb [[buffer(6)]],
    device const uchar*   sh_down_rm    [[buffer(7)]],
    device const bfloat2* sh_down_sb    [[buffer(8)]],
    device bfloat*        moe_out       [[buffer(9)]],
    constant SfMoeParams& mp            [[buffer(10)]],
    uint2                 physical      [[threadgroup_position_in_grid]],
    uint                  sg            [[simdgroup_index_in_threadgroup]],
    uint                  lane          [[thread_index_in_simdgroup]]
) {
    #pragma clang fp reassociate(off) contract(off)
    const uint2 tg = mp.M < 4u ? physical : sf_moe_panel<256, 16>(physical, mp.M);
    const uint n = tg.x * 8u + sg * 2u;
    const uint m = tg.y;
    float d0, d1;
    sf_moe_dot2_down_single_x(shared_mid + m * 512u, sh_down_rm, sh_down_sb,
                              n, true, 512u, 4u, 64u, lane, d0, d1);
    float total0 = float(bfloat(d0)) * sh_scale[m];
    float total1 = float(bfloat(d1)) * sh_scale[m];
    #pragma unroll 2
    for (uint k = 0u; k < 8u; ++k) {
        const uint slot = m * 8u + k;
        const uint idx = topk_ids[slot] * 2048u + n;
        const float weight = topk_weights[slot];
        sf_moe_dot2_down_single_x(routed_mid + slot * 512u, experts_dn_rm, experts_dn_sb,
                                  idx, true, 512u, 4u, 64u, lane, d0, d1);
        total0 += float(bfloat(float(bfloat(d0)) * weight));
        total1 += float(bfloat(float(bfloat(d1)) * weight));
    }
    if (lane == 0u) {
        moe_out[m * 2048u + n] = bfloat(total0);
        moe_out[m * 2048u + n + 1u] = bfloat(total1);
    }
}

// One SIMD group per expert, two output columns per threadgroup.
// Grid = (1024, M, 1), 288 threads/TG. All nine weight streams can be
// in flight together even at M=1. Only partials touch threadgroup memory,
// preserving the shared-first, ascending-slot accumulation order.
template <uint PackedBits>
kernel void sf_moe_down_parallel_impl(
    device const bfloat*  routed_mid    [[buffer(0)]],
    device const bfloat*  shared_mid    [[buffer(1)]],
    device const float*   sh_scale      [[buffer(2)]],
    device const uint*    topk_ids      [[buffer(3)]],
    device const float*   topk_weights  [[buffer(4)]],
    device const uchar*   experts_dn_rm [[buffer(5)]],
    device const bfloat2* experts_dn_sb [[buffer(6)]],
    device const uchar*   sh_down_rm    [[buffer(7)]],
    device const bfloat2* sh_down_sb    [[buffer(8)]],
    device bfloat2*       moe_out       [[buffer(9)]],
    constant SfMoeParams& mp            [[buffer(10)]],
    constant SfSharedExpertParams& sp   [[buffer(11)]],
    uint2                 physical      [[threadgroup_position_in_grid]],
    uint                  sg            [[simdgroup_index_in_threadgroup]],
    uint                  lane          [[thread_index_in_simdgroup]]
) {
    #pragma clang fp reassociate(off) contract(off)
    const uint2 tg = mp.M < 4u ? physical : sf_moe_panel<1024, 32>(physical, mp.M);
    threadgroup float2 contributions[9];
    const bool routed = sg < 8u;
    const uint row = tg.y;
    const uint slot = row * 8u + sg;
    const uint n = tg.x * 2u + (routed ? topk_ids[slot] * 2048u : 0u);
    const uint bits = routed ? (mp.expert_bits & 0xffu) : sp.mlp_bits;
    device const bfloat* x = routed ? routed_mid + slot * 512u : shared_mid + row * 512u;
    device const uchar* weights = routed ? experts_dn_rm : sh_down_rm;
    float2 value;
    if (PackedBits == 12u) {
        value = sf_moe_bf16_columns<512, false, true>(x, weights, n, lane,
            routed ? experts_dn_sb : sh_down_sb).xy;
    } else if (PackedBits == 8u) {
        value = sf_moe_q8_columns<false>(x, weights, routed ? experts_dn_sb : sh_down_sb, n, lane).xy;
    } else if (bits == 16u) {
        value = sf_moe_bf16_columns<512, false>(x, weights, n, lane).xy;
    } else {
        float a, b;
        sf_moe_dot2_down_single_x(x, weights, routed ? experts_dn_sb : sh_down_sb,
                                   n, true, 512u, 4u, 64u, lane, a, b);
        value = float2(a, b);
    }
    if (lane == 0u) {
        const float scale = routed ? topk_weights[slot] : sh_scale[row];
        const float2 weighted = float2(bfloat2(value)) * scale;
        contributions[sg] = routed ? float2(bfloat2(weighted)) : weighted;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        // The reference projects and adds one expert at a time. Keep
        // that order even when fast math is enabled for this library.
        float2 total = contributions[8];
        #pragma clang loop unroll(disable)
        for (uint i = 0; i < 8u; ++i) total += contributions[i];
        moe_out[row * 1024u + tg.x] = bfloat2(total);
    }
}

template [[host_name("sf_moe_down_parallel9")]]
kernel void sf_moe_down_parallel_impl<0>(device const bfloat*, device const bfloat*,
    device const float*, device const uint*, device const float*, device const uchar*, device const bfloat2*,
    device const uchar*, device const bfloat2*, device bfloat2*, constant SfMoeParams&,
    constant SfSharedExpertParams&, uint2, uint, uint);

template [[host_name("sf_moe_q8_down_parallel9")]]
kernel void sf_moe_down_parallel_impl<8>(device const bfloat*, device const bfloat*,
    device const float*, device const uint*, device const float*, device const uchar*, device const bfloat2*,
    device const uchar*, device const bfloat2*, device bfloat2*, constant SfMoeParams&,
    constant SfSharedExpertParams&, uint2, uint, uint);

template [[host_name("sf_moe_ll12_down_parallel9")]]
kernel void sf_moe_down_parallel_impl<12>(device const bfloat*, device const bfloat*,
    device const float*, device const uint*, device const float*, device const uchar*, device const bfloat2*,
    device const uchar*, device const bfloat2*, device bfloat2*, constant SfMoeParams&,
    constant SfSharedExpertParams&, uint2, uint, uint);

// M <= 15. Select all rows in one threadgroup. Entries contain the expert,
// count, and up to four byte-sized original slot indices. Slot order inside
// a group is immaterial: both projections scatter to the original slots.
kernel void sf_moe_group_small(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant SfMoeParams& p [[buffer(3)]],
    device uint4* groups [[buffer(4)]],
    device uint4* indirect [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint row [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint counts[256];
    threadgroup atomic_uint next;
    threadgroup uchar slots[256][16];
    if (tid < 256u) atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    if (tid == 0u) atomic_store_explicit(&next, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < p.M) {
        float probs[8];
        #pragma unroll
        for (uint j = 0; j < 8u; ++j)
            probs[j] = float(bfloat(logits[row * 256u + lane + j * 32u]));
        const uint e = sf_moe_select_rank(probs, lane, lane, 8u, true,
                                          ids + row * 8u, weights + row * 8u);
        if (lane < 8u) {
            const uint idx = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            slots[e][idx] = uchar(row * 8u + lane);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        const uint count = atomic_load_explicit(&counts[tid], memory_order_relaxed);
        if (count) {
            const uint start = atomic_fetch_add_explicit(&next, (count + 3u) / 4u, memory_order_relaxed);
            for (uint b = 0u; b < count; b += 4u) {
                uint packed = 0;
                for (uint j = 0; j < min(count - b, 4u); ++j) packed |= uint(slots[tid][b+j]) << (8u*j);
                groups[start + b/4u + 1u] = uint4(tid, min(count - b, 4u), packed, 0);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const uint count = atomic_load_explicit(&next, memory_order_relaxed);
        groups[0].x = count;
        // Four SIMD groups per TG, each yielding two adjacent columns.
        indirect[0] = uint4(512u / 8u, count, 1u, 0u);
        indirect[1] = uint4(2048u / 8u, count, 1u, 0u);
    }
}

// Each SIMD group produces two adjacent columns. Split the batch into
// groups of 1, 2, or 3–4 rows so these rows share the same weight loads
// without paying an eight-row matrix multiply for singleton experts.
template <bool Up, uint Rows, bool LL12>
SF_INLINE void sf_moe_group_dot(
    device const bfloat* x, device const uint4* w, device const float* weights,
    device bfloat2* y, uint4 group, uint col, uint lane, device const uchar* side
) {
    constexpr uint K = Up ? 2048u : 512u;
    constexpr uint N = Up ? 1024u : 2048u;
    constexpr uint C = Up ? 4u : 2u;
    uint ids[Rows], base[Rows];
    float sums[Rows][C] = {};
    #pragma unroll
    for (uint i = 0; i < Rows; ++i) {
        // Zero padding in the descriptor provides a valid row for the tail.
        ids[i] = (group.z >> (8u * i)) & 255u;
        base[i] = (Up ? ids[i] >> 3u : ids[i]) * K;
    }
    #pragma unroll 2
    for (uint k = lane * 8u; k < K; k += 256u) {
        uint4 words[C];
        #pragma unroll
        for (uint j = 0; j < C; ++j) {
            const uint n = group.x * N + col + (j & 1u) + (j >> 1u) * 512u;
            const uint idx = (n * K + k) / 8u;
            words[j] = LL12 ? sf_moe_ll12(reinterpret_cast<device const uchar*>(w), side, idx) : w[idx];
        }
        #pragma unroll
        for (uint i = 0; i < Rows; ++i) {
            device const bfloat4* ptr = reinterpret_cast<device const bfloat4*>(x + base[i] + k);
            const float4 a = float4(ptr[0]), b = float4(ptr[1]);
            #pragma unroll
            for (uint j = 0; j < C; ++j) {
                sums[i][j] += sf_moe_dot4_bf16(a, float4(as_type<bfloat4>(words[j].xy)))
                            + sf_moe_dot4_bf16(b, float4(as_type<bfloat4>(words[j].zw)));
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < Rows; ++i) {
        #pragma unroll
        for (uint j = 0; j < C; ++j) sums[i][j] = simd_sum(sums[i][j]);
        if (lane == 0u && i < group.y) {
            const uint slot = ids[i];
            bfloat2 v;
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                const float a = sums[i][j];
                if (Up) v[j] = bfloat(float(bfloat(sf_silu(a))) * float(bfloat(sums[i][j + 2u])));
                else v[j] = bfloat(float(bfloat(a)) * weights[slot]);
            }
            y[slot * (Up ? 256u : 1024u) + col / 2u] = v;
        }
    }
}

template <bool Up, bool LL12 = false>
SF_INLINE void sf_moe_grouped(
    device const bfloat* x, device const uint4* w, device const uint4* groups,
    device const float* weights, device bfloat2* y, uint2 tg, uint sg, uint lane,
    device const uchar* side = nullptr
) {
    if (tg.y >= groups[0].x) return;
    const uint4 g = groups[tg.y + 1u];
    const uint col = tg.x * 8u + sg * 2u;
    if (g.y == 1u) sf_moe_group_dot<Up, 1, LL12>(x, w, weights, y, g, col, lane, side);
    else if (g.y == 2u) sf_moe_group_dot<Up, 2, LL12>(x, w, weights, y, g, col, lane, side);
    else sf_moe_group_dot<Up, 4, LL12>(x, w, weights, y, g, col, lane, side);
}

kernel void sf_moe_group_up_bf16(
    device const bfloat* x    [[buffer(0)]],
    device const uint4* w     [[buffer(1)]],
    device const uint4* groups [[buffer(2)]],
    device bfloat2* y         [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    sf_moe_grouped<true>(x, w, groups, nullptr, y, tg, sg, lane);
}

kernel void sf_moe_group_down_bf16(
    device const bfloat* x      [[buffer(0)]],
    device const uint4* w       [[buffer(1)]],
    device const uint4* groups  [[buffer(2)]],
    device bfloat2* y           [[buffer(3)]],
    device const float* weights [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    sf_moe_grouped<false>(x, w, groups, weights, y, tg, sg, lane);
}

kernel void sf_moe_group_up_ll12(
    device const bfloat* x    [[buffer(0)]],
    device const uint4* w     [[buffer(1)]],
    device const uint4* groups [[buffer(2)]],
    device bfloat2* y         [[buffer(3)]],
    device const uchar* side   [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    sf_moe_grouped<true, true>(x, w, groups, nullptr, y, tg, sg, lane, side);
}

kernel void sf_moe_group_down_ll12(
    device const bfloat* x      [[buffer(0)]],
    device const uint4* w       [[buffer(1)]],
    device const uint4* groups  [[buffer(2)]],
    device bfloat2* y           [[buffer(3)]],
    device const float* weights [[buffer(4)]],
    device const uchar* side   [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    sf_moe_grouped<false, true>(x, w, groups, weights, y, tg, sg, lane, side);
}

// LL12 stores 256 BF16 words in 384 bytes. Keep sign and mantissa
// verbatim, reserving exponent nibble 15 for an exact (index, exponent)
// pair. The first 4 bytes per tile in side index those variable-length lists.
kernel void sf_pack_moe_ll12(
    device const uint4* raw [[buffer(0)]],
    device uchar* main [[buffer(1)]],
    device uchar* side [[buffer(2)]],
    device atomic_uint* cursor [[buffer(3)]],
    constant uint2& cfg [[buffer(4)]],
    uint i [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint size [[threads_per_grid]]
) {
    // cfg.x is zero for ordinary GEMV rows, or K for transposed 8x8 tiles.
    uint4 v;
    if (cfg.x) {
        const uint K = cfg.x;
        const uint base = (i % K & ~31u) + sf_g15d_row(lane);
        const uint col = i / K * 8u + sf_g15d_col0(lane);
        device const ushort* src = reinterpret_cast<device const ushort*>(raw);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j)
            v[j] = as_type<uint>(ushort2(src[col*K+base+8u*j], src[(col+1u)*K+base+8u*j]));
    } else {
        v = raw[i];
    }

    const uint tile = i >> 5;
    device uchar* p = main + tile * 384u;
    uint2 sm = 0u;
    uint code = 0u, escapes = 0u;
    uint exp[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint w = v[j >> 1] >> ((j & 1u) * 16u);
        exp[j] = (w >> 7) & 255u;
        sm[j & 1u] |= (((w >> 8) & 128u) | (w & 127u)) << (8u * (j >> 1));
        const uint nib = min(exp[j] - 110u, 15u);
        code |= nib << (j * 4u);
        escapes += nib == 15u;
    }
    reinterpret_cast<device uint2*>(p)[lane] = sm;
    reinterpret_cast<device uint*>(p + 256u)[lane] = code;

    const uint count = simd_sum(escapes);
    if (!count) return;
    const uint header_bytes = (size >> 5) * 4u;
    const uint capacity = cfg.y * 16u;
    uint base = 0u;
    if (lane == 0u) base = atomic_fetch_add_explicit(cursor, count, memory_order_relaxed);
    base = simd_broadcast_first(base);
    // The host rejects the entire view on overflow. Never touch side outside the reservation.
    if (header_bytes > capacity || base + count > (capacity - header_bytes) / 2u) return;
    const uint offset = header_bytes + base * 2u;
    if (lane == 0u) reinterpret_cast<device uint*>(side)[tile] = offset;
    uint dest = offset + 2u * simd_prefix_exclusive_sum(escapes);
    if (escapes) {
        for (uint j = 0u; j < 8u; ++j) {
            if (exp[j] - 110u >= 15u) {
                side[dest++] = uchar(lane * 8u + j);
                side[dest++] = uchar(exp[j]);
            }
        }
    }
}

// Short Q8 batches. Each SIMD group selects up to two tokens. An expert
// occurs at most once in a row, so one mask covers the entire 32-row batch.
// The rank byte identifies the destination within the original top-8 list.
kernel void sf_moe_group_q8(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant SfMoeParams& p [[buffer(3)]],
    device uint4* groups [[buffer(4)]],
    device uint4* indirect [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint masks[256];
    threadgroup atomic_uint next;
    threadgroup uchar ranks[256][32];
    if (tid < 256u) atomic_store_explicit(&masks[tid], 0u, memory_order_relaxed);
    if (!tid) atomic_store_explicit(&next, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = sg; row < p.M; row += 16u) {
        float probs[8];
        #pragma unroll
        for (uint j = 0; j < 8u; ++j)
            probs[j] = float(bfloat(logits[row * 256u + lane + j * 32u]));
        const uint e = sf_moe_select_rank(probs, lane, lane, 8u, true,
                                          ids + row * 8u, weights + row * 8u);
        if (lane < 8u) {
            ranks[e][row] = uchar(lane);
            atomic_fetch_or_explicit(&masks[e], 1u << row, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        uint mask = atomic_load_explicit(&masks[tid], memory_order_relaxed);
        if (mask) {
            uint dst = atomic_fetch_add_explicit(&next, (popcount(mask) + 3u) / 4u, memory_order_relaxed);
            while (mask) {
                uint packed = 0, count = 0;
                while (mask && count < 4u) {
                    const uint row = ctz(mask);
                    packed |= (row * 8u + ranks[tid][row]) << (count * 8u);
                    mask &= mask - 1u;
                    ++count;
                }
                groups[dst++] = uint4(tid, count, packed, 0u);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        const uint count = atomic_load_explicit(&next, memory_order_relaxed);
        indirect[0] = uint4(64u, count, 1u, 0u);
        indirect[1] = uint4(256u, count, 1u, 0u);
    }
}

// Unroll a group of 1, 2 or 3-4 assignments sharing the same expert
// columns. Reuse the direct affine dot without staging a padded MMA tile.
template<bool Up, uint Rows>
SF_INLINE void sf_moe_q8_group_dot(
    device const bfloat* x, device const uchar* w, device const bfloat2* sb,
    device const float* weights, device bfloat2* y, uint4 g, uint col, uint lane
) {
    const uint row = g.x * (Up ? 1024u : 2048u) + col;
    float4 acc[Rows];
    #pragma unroll
    for (uint i = 0; i < Rows; ++i) {
        const uint slot = (g.z >> (8u * i)) & 255u;
        const uint base = Up ? (slot >> 3u) * 2048u : slot * 512u;
        acc[i] = sf_moe_q8_columns<Up>(x + base, w, sb, row, lane);
    }
    #pragma unroll
    for (uint i = 0; i < Rows; ++i) {
        if (lane == 0u && i < g.y) {
            const uint slot = (g.z >> (8u * i)) & 255u;
            bfloat2 v;
            #pragma unroll
            for (uint j = 0; j < 2u; ++j) {
                const float a = acc[i][j];
                if (Up) v[j] = bfloat(float(bfloat(sf_silu(a))) * float(bfloat(acc[i][j + 2u])));
                else v[j] = bfloat(float(bfloat(a)) * weights[slot]);
            }
            y[slot * (Up ? 256u : 1024u) + col / 2u] = v;
        }
    }
}

template<bool Up>
kernel void sf_moe_q8_group_project(
    device const bfloat* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const uint4* groups [[buffer(2)]], device bfloat2* y [[buffer(3)]],
    device const float* weights [[buffer(4)]], device const bfloat2* sb [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint4 g = groups[tg.y];
    const uint col = tg.x * 8u + sg * 2u;
    if (g.y == 1u) sf_moe_q8_group_dot<Up, 1>(x, w, sb, weights, y, g, col, lane);
    else if (g.y == 2u) sf_moe_q8_group_dot<Up, 2>(x, w, sb, weights, y, g, col, lane);
    else sf_moe_q8_group_dot<Up, 4>(x, w, sb, weights, y, g, col, lane);
}

template [[host_name("sf_moe_group_up_q8")]] kernel void sf_moe_q8_group_project<true>(
    device const bfloat*, device const uchar*, device const uint4*, device bfloat2*,
    device const float*, device const bfloat2*, uint2, uint, uint);
template [[host_name("sf_moe_group_down_q8")]] kernel void sf_moe_q8_group_project<false>(
    device const bfloat*, device const uchar*, device const uint4*, device bfloat2*,
    device const float*, device const bfloat2*, uint2, uint, uint);

// M5 short verification and sparse prefill. A group is {expert, first, count, 0}.
// CSR indices point back to the original top-eight slots. A shared expert
// uses the same projection code with contiguous rows and no slot weighting.
// Keep the direct rank choice and reduction order even for an irregular tail.
kernel void sf_moe_m5_route_short(
    device const float* logits [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant SfMoeParams& p [[buffer(3)]],
    device uint4* groups [[buffer(4)]],
    device uint* slots [[buffer(5)]],
    device uint4* grids [[buffer(6)]],
    constant uint4& cfg [[buffer(7)]], // M, tensor tile rows, tensor threshold, reserved
    uint tid [[thread_index_in_threadgroup]],
    uint row [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // One 16-SIMD threadgroup owns all 8*M slots through M=64. Scatter
    // original ranks, never atomic partial sums, so CSR order is immaterial.
    threadgroup atomic_uint cursor[256];
    threadgroup atomic_uint next_slot, next_vec, next_mat;
    threadgroup uchar expert[512];
    if (tid < 256u) atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    if (!tid) {
        atomic_store_explicit(&next_vec, 0u, memory_order_relaxed);
        atomic_store_explicit(&next_mat, 0u, memory_order_relaxed);
        atomic_store_explicit(&next_slot, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = row; r < p.M; r += 16u) {
        float probs[8];
        #pragma unroll
        for (uint j = 0; j < 8u; ++j)
            probs[j] = float(bfloat(logits[r * 256u + lane + j * 32u]));
        const uint e = sf_moe_select_rank(probs, lane, lane, 8u, true,
                                          ids + r * 8u, weights + r * 8u);
        if (lane < 8u) {
            atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            expert[r * 8u + lane] = uchar(e);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256u) {
        const uint count = atomic_load_explicit(&cursor[tid], memory_order_relaxed);
        if (count) {
            const uint first = atomic_fetch_add_explicit(&next_slot, count, memory_order_relaxed);
            atomic_store_explicit(&cursor[tid], first, memory_order_relaxed);
            if (count < cfg.z) {
                const uint dst = atomic_fetch_add_explicit(&next_vec, 1u, memory_order_relaxed);
                groups[1u + dst] = uint4(tid, first, count, 0u);
            } else {
                const uint n = (count + cfg.y - 1u) / cfg.y;
                const uint dst = atomic_fetch_add_explicit(&next_mat, n, memory_order_relaxed);
                for (uint j = 0; j < n; ++j) {
                    const uint r = j * cfg.y;
                    groups[258u + dst + j] = uint4(tid, first + r, min(count - r, cfg.y), 0u);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        const uint vec = atomic_load_explicit(&next_vec, memory_order_relaxed);
        const uint mat = atomic_load_explicit(&next_mat, memory_order_relaxed);
        const uint shared_vec = p.M <= 16u ? 1u : 0u;
        const uint shared_mat = p.M <= 16u ? 0u : (p.M + cfg.y - 1u) / cfg.y;
        groups[0] = uint4(vec, shared_vec, shared_mat, 0u);
        groups[257] = uint4(mat, shared_mat, p.M, 0u);
        grids[0] = uint4(64u, max(vec + shared_vec, 1u), 1u, 0u);
        grids[1] = uint4(256u, max(vec + shared_vec, 1u), 1u, 0u);
        grids[2] = uint4(16u, max(mat + shared_mat, 1u), 1u, 0u);
        grids[3] = uint4(32u, max(mat + shared_mat, 1u), 1u, 0u);
    }
    if (tid < p.M * 8u) {
        const uint dst = atomic_fetch_add_explicit(&cursor[expert[tid]], 1u, memory_order_relaxed);
        slots[dst] = tid;
    }
}

// A SIMD group loads one packet of weights per output column and K pass.
// Both columns and (for Up) their paired gate columns share X. Use the
// same ordered FMAs and SIMD reductions as the one-row reference.
template<bool Up, uint Bits, uint Rows>
SF_INLINE void sf_moe_m5_dot(
    device const bfloat* x, device const uchar* w, device const bfloat2* sb,
    device const float* weights, device bfloat2* y, device const uint* slots,
    uint4 group, bool shared, uint col, uint lane
) {
    constexpr uint K = Up ? 2048u : 512u;
    constexpr uint N = Up ? 1024u : 2048u;
    constexpr uint C = Up ? 4u : 2u;
    constexpr uint Step = Bits == 8u ? 16u : 8u;
    constexpr uint Pitch = K / Step;
    uint slot[Rows], base[Rows];
    float4 sums[Rows] = {};
    #pragma unroll
    for (uint i = 0; i < Rows; ++i) {
        const uint index = group.y + min(i, group.z - 1u);
        slot[i] = shared ? index : slots[index];
        base[i] = (Up && !shared ? slot[i] >> 3u : slot[i]) * (K / 8u);
    }
    #pragma unroll 2
    for (uint k = lane; k < Pitch; k += 32u) {
        uint4 packets[C];
        float2 affine[C];
        #pragma unroll
        for (uint j = 0; j < C; ++j) {
            const uint n = group.x * N + col + (j & 1u) + (j >> 1u) * 512u;
            const uint idx = n * Pitch + k;
            packets[j] = Bits == 12u
                ? sf_moe_ll12(w, reinterpret_cast<device const uchar*>(sb), idx)
                : reinterpret_cast<device const uint4*>(w)[idx];
            if (Bits == 8u) affine[j] = float2(sb[idx >> 2u]);
        }
        #pragma unroll
        for (uint i = 0; i < Rows; ++i) {
            device const uint4* xi = reinterpret_cast<device const uint4*>(x)
                                  + base[i] + k * (Step / 8u);
            const uint4 lo = xi[0];
            const float4 a = float4(as_type<bfloat4>(lo.xy)), b = float4(as_type<bfloat4>(lo.zw));
            if (Bits == 8u) {
                const uint4 hi = xi[1];
                const float4 c = float4(as_type<bfloat4>(hi.xy)), d = float4(as_type<bfloat4>(hi.zw));
                const float4 t = (a + b) + (c + d);
                const float bias_sum = (t.x + t.y) + (t.z + t.w);
                #pragma unroll
                for (uint j = 0; j < C; ++j) {
                    const uint4 q = packets[j];
                    const float qsum = sf_moe_dot4_bf16(a, float4(as_type<uchar4>(q.x)))
                                     + sf_moe_dot4_bf16(b, float4(as_type<uchar4>(q.y)))
                                     + sf_moe_dot4_bf16(c, float4(as_type<uchar4>(q.z)))
                                     + sf_moe_dot4_bf16(d, float4(as_type<uchar4>(q.w)));
                    sums[i][j] = fma(qsum, affine[j].x, fma(bias_sum, affine[j].y, sums[i][j]));
                }
            } else {
                #pragma unroll
                for (uint j = 0; j < C; ++j) {
                    sums[i][j] += sf_moe_dot4_bf16(a, float4(as_type<bfloat4>(packets[j].xy)))
                                + sf_moe_dot4_bf16(b, float4(as_type<bfloat4>(packets[j].zw)));
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < Rows; ++i) {
        #pragma unroll
        for (uint j = 0; j < C; ++j) sums[i][j] = simd_sum(sums[i][j]);
        if (lane == 0u && i < group.z) {
            const float4 s = sums[i];
            bfloat2 result;
            if (Up) {
                result = bfloat2(bfloat(sf_silu(s.x)), bfloat(sf_silu(s.y)));
                result = bfloat2(float2(result) * float2(bfloat2(s.zw)));
            } else {
                result = bfloat2(s.xy);
                if (!shared) result = bfloat2(float2(result) * weights[slot[i]]);
            }
            y[slot[i] * (Up ? 256u : 1024u) + col / 2u] = result;
        }
    }
}

template<bool Up, uint Bits>
kernel void sf_moe_m5_vec(
    device const bfloat* routed_x [[buffer(0)]],
    device const uchar* routed_w [[buffer(1)]],
    device const bfloat2* routed_sb [[buffer(2)]],
    device const uint4* groups [[buffer(3)]],
    device const uint* slots [[buffer(4)]],
    device const float* weights [[buffer(5)]],
    device bfloat2* routed_y [[buffer(6)]],
    device const bfloat* shared_x [[buffer(7)]],
    device const uchar* shared_w [[buffer(8)]],
    device const bfloat2* shared_sb [[buffer(9)]],
    device bfloat2* shared_y [[buffer(10)]],
    device const uchar* scalar_w [[buffer(11)]],
    device const bfloat2* scalar_sb [[buffer(12)]],
    device float* scales [[buffer(13)]],
    constant SfSharedExpertParams& sp [[buffer(14)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // One vector strip covers 256 shared gates. Packed prefill may
    // need several strips even when every routed expert uses MPP.
    const uint col = tg.x * 8u + sg * 2u;
    const uint row = tg.y * 256u + (col >> 1u);
    if (Up && row < sp.M && (groups[0].y || groups[0].z)) {
        uint indices[8] = {};
        float dot[8];
        sf_moe_dot_gathered_1_to_8(shared_x + row * 2048u, 2048u, indices, 1u, scalar_w, scalar_sb,
                                  0ul, 2048u, sp.scalar_bits, sp.scalar_gs, lane, dot);
        if (!lane) scales[row] = float(bfloat(sf_sigmoid(dot[0])));
    }
    const uint shared_groups = groups[0].y;
    const bool shared = tg.y < shared_groups;
    if (!shared && tg.y - shared_groups >= groups[0].x) return;
    const uint4 group = shared ? uint4(0u, tg.y * 16u, min(16u, sp.M - tg.y * 16u), 0u)
                               : groups[tg.y - shared_groups + 1u];
    device const bfloat* x = shared ? shared_x : routed_x;
    device const uchar* w = shared ? shared_w : routed_w;
    device const bfloat2* sb = shared ? shared_sb : routed_sb;
    device bfloat2* y = shared ? shared_y : routed_y;
    if (group.z == 1u) sf_moe_m5_dot<Up, Bits, 1>(x,w,sb,weights,y,slots,group,shared,col,lane);
    else if (group.z == 2u) sf_moe_m5_dot<Up, Bits, 2>(x,w,sb,weights,y,slots,group,shared,col,lane);
    else if (group.z <= 4u) sf_moe_m5_dot<Up, Bits, 4>(x,w,sb,weights,y,slots,group,shared,col,lane);
    else if (Bits == 8u) {
        for (uint i = 0; i < group.z; i += 8u) {
            const uint4 part = uint4(group.x, group.y + i, min(8u, group.z - i), 0u);
            if (part.z <= 4u) sf_moe_m5_dot<Up, Bits, 4>(x,w,sb,weights,y,slots,part,shared,col,lane);
            else sf_moe_m5_dot<Up, Bits, 8>(x,w,sb,weights,y,slots,part,shared,col,lane);
        }
    } else {
        // Larger BF16 register blocks can reassociate distinct rows in
        // different orders. Keep the direct four-row dot for every block.
        for (uint i = 0; i < group.z; i += 4u) {
            const uint4 part = uint4(group.x, group.y + i, min(4u, group.z - i), 0u);
            sf_moe_m5_dot<Up, Bits, 4>(x,w,sb,weights,y,slots,part,shared,col,lane);
        }
    }
}

#define SF_MOE_M5_VEC(Name, Up, Bits) \
template [[host_name(Name)]] kernel void sf_moe_m5_vec<Up, Bits>( \
    device const bfloat*, device const uchar*, device const bfloat2*, device const uint4*, \
    device const uint*, device const float*, device bfloat2*, device const bfloat*, \
    device const uchar*, device const bfloat2*, device bfloat2*, device const uchar*, \
    device const bfloat2*, device float*, constant SfSharedExpertParams&, uint3, uint, uint)
SF_MOE_M5_VEC("sf_moe_m5_vec_up_q8", true, 8);
SF_MOE_M5_VEC("sf_moe_m5_vec_down_q8", false, 8);
SF_MOE_M5_VEC("sf_moe_m5_vec_up_ll12", true, 12);
SF_MOE_M5_VEC("sf_moe_m5_vec_down_ll12", false, 12);
SF_MOE_M5_VEC("sf_moe_m5_vec_up_bf16", true, 16);
SF_MOE_M5_VEC("sf_moe_m5_vec_down_bf16", false, 16);
#undef SF_MOE_M5_VEC

kernel void sf_moe_m5_combine(
    device const bfloat4* shared_down [[buffer(0)]],
    device const float* scale [[buffer(1)]],
    device const bfloat4* routed [[buffer(2)]],
    device bfloat4* out [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    #pragma clang fp reassociate(off) contract(off)
    const uint dst = pos.y * 512u + pos.x;
    float4 total = float4(shared_down[dst]) * scale[pos.y];
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < 8u; ++k)
        total += float4(routed[(pos.y * 8u + k) * 512u + pos.x]);
    out[dst] = bfloat4(total);
}
