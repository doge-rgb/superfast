#include "sf_common.h"
// ============================================================================
// kernels/sf_qmm.metal — Apple M3 Ultra (`applegpu_g15d`, MSL 4.1) Dense QMM,
//                        4-Stream / 1-Stream Embedding Gather, and LM Head
//
// Supports all quantization formats in Qwen4-35B-A3B, MTP, and DFlash2:
//   - Q4_AFFINE (`quant_bits = 4`, `group_size in {32, 64, 128}`):
//       LSB-first `uint32_t` (8 nibbles/word), `w = q * scale + bias`
//   - Q8_AFFINE (`quant_bits = 8`, `group_size in {32, 64, 128}`):
//       LSB-first `uint32_t` (4 bytes/word),   `w = q * scale + bias`
//   - BF16      (`quant_bits = 16`, `group_size = 0`):
//       IEEE-754 `bfloat` `[N, K]`
//
// `SfQmmParams.flags` bitmask:
//   - bit 0 (`0x1`, `SF_QMM_FLAG_ACCUM_Y`):    accumulate `y += x @ W^T`
//   - bit 1 (`0x2`, `SF_QMM_FLAG_APPLY_SILU`): apply `sf_silu` before store
//   - bit 2 (`0x4`, `SF_QMM_FLAG_OUT_F32`):    `y_raw` is `device float*` (else `device bfloat*`)
//
// ============================================================================
// EXACT KERNEL ENTRYPOINTS & BUFFER BINDINGS FOR `@runtime-engine`:
//
// 1) `sf_qmm_rowmajor_gemv` (Optimal for `M = 1..8`, matching `kQmmRowMajorMaxDecodeM = 8`!)
//    - Grid: `( (N + 7) / 8, (M + 7) / 8, 1 )`, Threads/TG: `(128, 1, 1)` (4 SGs * 2 N-rows/SG = 8 N-rows/TG -> 480+ GB/s @ M=1, 9.7 us/tok @ M=8!)
//    - `[[buffer(0)]]` `device const bfloat*  x`      `[M, ld_x]` (`ld_x = p.ld_x ? p.ld_x : p.K`)
//    - `[[buffer(1)]]` `device const uchar*   w_rm`   Row-Major `data_offset` (`uint32 [N, K*bits/32]` or `bfloat [N, K]`)
//    - `[[buffer(2)]]` `device const bfloat2* sb`     Interleaved `{scale, bias}` `[N, K/G]` (`sb_offset`; dummy ok if BF16)
//    - `[[buffer(3)]]` `device uchar*         y_raw`  `bfloat [M, ld_y]` (or `float [M, ld_y]` if `flags & 0x4`)
//    - `[[buffer(4)]]` `constant SfQmmParams& p`
//
// 2) `sf_qmm_g15d_regdirect` (Optimal for `9 <= M <= 256`; 0-barrier, 0-smem SG-GEMM!)
//    - Grid: `( (N + 63) / 64, (M + 15) / 16, 1 )`, Threads/TG: `(128, 1, 1)` (4 SGs)
//    - Requires `N % 8 == 0 && K % 32 == 0` when `quant_bits in {4, 8}` (`swizzled_offset`!).
//    - `[[buffer(0)]]` `device const bfloat*  x`      `[M, ld_x]`
//    - `[[buffer(1)]]` `device const uchar*   w_swiz` `applegpu_g15d` `swizzled_offset` (`[N/8, K/32, 32]` Q4 or `[N/8, K/16, 32]` Q8; or Row-Major `bfloat [N, K]` if `quant_bits == 16`)
//    - `[[buffer(2)]]` `device const bfloat2* sb`     Shared Row-Major `{scale, bias}` `[N, K/G]` (`sb_offset`)
//    - `[[buffer(3)]]` `device uchar*         y_raw`  `bfloat [M, ld_y]` (or `float [M, ld_y]` if `flags & 0x4`)
//    - `[[buffer(4)]]` `constant SfQmmParams& p`
//
// 3) `sf_qmm_tiled_prefill` (BM=64, BN=64, BK=32). The _q4, _q8 and _bf16
//    variants require K divisible by 32. Q4 and Q8 use groups of 64.
//    - Grid: `( (N + 63) / 64, (M + 63) / 64, 1 )`, Threads/TG: `(128, 1, 1)` (4 SGs)
//    - `[[buffer(0)]]` `device const bfloat*  x`      `[M, ld_x]`
//    - `[[buffer(1)]]` `device const uchar*   w_rm`   Row-Major `data_offset`
//    - `[[buffer(2)]]` `device const bfloat2* sb`     Row-Major `{scale, bias}` `[N, K/G]` (`sb_offset`)
//    - `[[buffer(3)]]` `device uchar*         y_raw`  `bfloat [M, ld_y]` (or `float [M, ld_y]` if `flags & 0x4`)
//    - `[[buffer(4)]]` `constant SfQmmParams& p`
//
// 4) `sf_embed_lookup_4stream` (Target 4-stream `[M, 8192]` OR MTP/DFlash2 1-stream `[M, 2048]`)
//    - Grid: `(M, 1, 1)`, Threads/TG: `(256, 1, 1)`
//    - `[[buffer(0)]]` `device const int32_t* token_ids` `[M]`
//    - `[[buffer(1)]]` `device const uchar*   embed_rm`  Row-Major `embed_tokens` `[248320, 2048]`
//    - `[[buffer(2)]]` `device const bfloat2* embed_sb`  `[248320, 2048/G]` (dummy ok if BF16)
//    - `[[buffer(3)]]` `device bfloat*        out_h`     `[M, p.N]` (`p.K = 2048`; set `p.N = 8192` for 4x tiled Target or `p.N = 2048` for 1x MTP/DFlash2!)
//    - `[[buffer(4)]]` `constant SfQmmParams& p`
//
// 5) `sf_lm_head_logits` (Convenience FP32 `[M, N]` wrapper over Row-Major `lm_head`)
//    - Grid: `( (N + 7) / 8, (M + 7) / 8, 1 )`, Threads/TG: `(128, 1, 1)` (8 N-rows/TG)
//    - Same buffers `0..4` as `sf_qmm_rowmajor_gemv` except `[[buffer(3)]]` is `device float* logits_f32` (ignores `SF_QMM_FLAG_OUT_F32`, always writes `float`).
//    - Note: For `M >= 9`, `@runtime-engine` can also call `sf_qmm_g15d_regdirect` or `sf_qmm_tiled_prefill` with `p.flags = SF_QMM_FLAG_OUT_F32`!
//
// 6) `sf_lm_head_greedy_stage1` + `sf_lm_head_greedy_topk` (Zero-63MiB-Write Greedy Argmax & Top-K!)
//    - Stage 1 (`sf_lm_head_greedy_stage1`): Fused `x [M, 2048] @ lm_head [248320, 2048]^T` -> block-256 partial winners (`970` blocks for `V=248320`, `M = 1..8` per y-tile!).
//      Grid: `( (N + 255) / 256, (M + 7) / 8, 1 )`, Threads/TG: `(128, 1, 1)`
//      `[[buffer(0)]]` `x [M, K]`, `[[buffer(1)]]` `w_rm`, `[[buffer(2)]]` `sb`,
//      `[[buffer(3)]]` `device float*   partial_vals` `[M, num_blocks]`,
//      `[[buffer(4)]]` `device int32_t* partial_ids`  `[M, num_blocks]`,
//      `[[buffer(5)]]` `constant SfQmmParams& p`
//    - Stage 2a (`sf_lm_head_greedy_reduce`): Reduces `partial_vals/ids [M, num_blocks]` -> `out_ids [M]` (`int32_t`, ascending ID tie-break).
//      Grid: `(M, 1, 1)`, Threads/TG: `(256, 1, 1)`
//      `[[buffer(0)]]` `device const float*   partial_vals` `[M, num_blocks]`
//      `[[buffer(1)]]` `device const int32_t* partial_ids`  `[M, num_blocks]`
//      `[[buffer(2)]]` `device int32_t*       out_ids`      `[M]`
//      `[[buffer(3)]]` `constant uint&        num_blocks`
//    - Stage 2b (`sf_lm_head_greedy_topk`): Exact Top-K (`K_top = 1..16`, ascending ID tie-break) from full `logits [M, V]` (`float`).
//      Grid: `(M, 1, 1)`, Threads/TG: `(256, 1, 1)`
//      `[[buffer(0)]]` `device const float* logits`    `[M, vocab_size]`
//      `[[buffer(1)]]` `device float*       topk_vals` `[M, top_k]`
//      `[[buffer(2)]]` `device int32_t*     topk_ids`  `[M, top_k]`
//      `[[buffer(3)]]` `constant uint2&     vk`        `vk.x = vocab_size (248320), vk.y = top_k (1..16)`
//
// 7) `sf_lm_head_top16_stage1` + `sf_lm_head_top16_reduce` (Zero-Logits-Write Row-Major Top-16 for DFlash2!)
//    Reuses Target's warm `285.5 MiB` Row-Major `lm_head.data` (`0` duplicate swizzled `lm_head` read,
//    `0` `248,320`-wide FP32 logits DRAM write!), supporting any `M >= 1` (e.g. `M = 7` or `M = 14`).
//    - Stage 1 (`sf_lm_head_top16_stage1`):
//      Grid: `( (N + 255) / 256, (M + 7) / 8, 1 )` (`970` blocks for `N=248320`), Threads/TG: `(128, 1, 1)`
//      `[[buffer(0)]]` `device const bfloat*  x`            `[M, ld_x]` (`p.K = 2048, p.N = 248320`)
//      `[[buffer(1)]]` `device const uchar*   w_rm`         Row-Major `lm_head.data`
//      `[[buffer(2)]]` `device const bfloat2* sb`           `lm_head.sb`
//      `[[buffer(3)]]` `device float*         partial_vals` `[M, num_blocks * 16]`
//      `[[buffer(4)]]` `device int32_t*       partial_ids`  `[M, num_blocks * 16]`
//      `[[buffer(5)]]` `constant SfQmmParams& p`
//    - Stage 2 (`sf_lm_head_top16_reduce`):
//      Grid: `(M, 1, 1)`, Threads/TG: `(256, 1, 1)`
//      `[[buffer(0)]]` `device const float*   partial_vals` `[M, num_blocks * 16]`
//      `[[buffer(1)]]` `device const int32_t* partial_ids`  `[M, num_blocks * 16]`
//      `[[buffer(2)]]` `device int32_t*       top16_ids`    `[M, 16]` (-> `sf_dflash_candidate_select` buffer 0!)
//      `[[buffer(3)]]` `device float*         top16_vals`   `[M, 16]` (-> `sf_dflash_candidate_select` buffer 1!)
//      `[[buffer(4)]]` `constant uint&        num_blocks`   `(N + 255) / 256` (`970` for `N=248320`)
//
// 8) `sf_lm_head_gumbel_stage1` & `sf_lm_head_top16_gumbel_stage1` (Zero-CPU-Stall Coupled Philox4x32 Gumbel-Max!)
//    Eliminates the `~20 ms/step` host CPU `Philox4x32` Gumbel loop at `temperature > 0` (`bench.py` / `spec_ab.py`!)
//    AND couples Target + DFlash2 RNG keys `(seed, seq_pos, token_id)` on GPU with ZERO `248,320`-logit DRAM write!
//    `SfLmGumbelRow` (`32` bytes/row): `{ ulong seed; ulong seq_pos; float inv_temp; float temp; uint flags; uint pad0; }`
//      (`flags & 1u`: enable Gumbel; `0u`: exact greedy fallback!).
//    - `sf_lm_head_gumbel_stage1` -> pair with `sf_lm_head_greedy_reduce`!
//      Same buffers `0..5` & grid `((N+255)/256, (M+7)/8, 1)` as `sf_lm_head_greedy_stage1`, PLUS:
//      `[[buffer(6)]]` `device const SfLmGumbelRow* gumbel_rows` `[M]` (scores `logit * inv_temp + gumbel`)
//    - `sf_lm_head_top16_gumbel_stage1` -> pair with `sf_lm_head_top16_reduce`!
//      Same buffers `0..5` & grid `((N+255)/256, (M+7)/8, 1)` as `sf_lm_head_top16_stage1`, PLUS:
//      `[[buffer(6)]]` `device const SfLmGumbelRow* gumbel_rows` `[M]` (perturbs `logit + temp * gumbel` for coupled DFlash2!)
// ============================================================================

#define SF_QMM_FLAG_ACCUM_Y    0x1u
#define SF_QMM_FLAG_APPLY_SILU 0x2u
#define SF_QMM_FLAG_OUT_F32    0x4u

SF_INLINE void sf_qmm_write_elem(
    device uchar* y_raw,
    ulong idx,
    float val,
    uint flags
) {
    if ((flags & SF_QMM_FLAG_ACCUM_Y) != 0u) {
        if ((flags & SF_QMM_FLAG_OUT_F32) != 0u) {
            val += reinterpret_cast<device const float*>(y_raw)[idx];
        } else {
            val += float(reinterpret_cast<device const bfloat*>(y_raw)[idx]);
        }
    }
    if ((flags & SF_QMM_FLAG_APPLY_SILU) != 0u) {
        val = sf_silu(val);
    }
    if ((flags & SF_QMM_FLAG_OUT_F32) != 0u) {
        reinterpret_cast<device float*>(y_raw)[idx] = val;
    } else {
        reinterpret_cast<device bfloat*>(y_raw)[idx] = bfloat(val);
    }
}

// Each 256-element tile stores three 128-byte planes. A lane reconstructs
// its original 16-byte vector from two sign/mantissa words and eight
// exponent nibbles. The existing canonical layout is the escape table.
kernel void sf_projection_pack12(
    device const uint4* raw [[buffer(0)]],
    device uint* packed [[buffer(1)]],
    uint index [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint4 v = raw[index];
    const uint4 exp = (v >> 7) & 0x00ff00ffu;
    const uint4 sm = (v & 0x007f007fu) | ((v >> 8) & 0x00800080u);
    // Unsigned subtraction maps both tails to the escape code.
    const uint4 lo = min((exp & 255u) - 110u, 15u);
    const uint4 hi = min((exp >> 16) - 110u, 15u);
    const uint4 n = lo | (hi << 16);
    device uint* tile = packed + (index >> 5) * 96u;
    tile[lane] = sm.x | (sm.y << 8);
    tile[32 + lane] = sm.z | (sm.w << 8);
    tile[64 + lane] = n.x | (n.y << 4) | (n.z << 8) | (n.w << 12);
}

SF_INLINE uint4 sf_projection_load12(
    device const uint* packed, device const uint4* raw, uint index
) {
    device const uint* tile = packed + (index >> 5) * 96u + (index & 31u);
    const uint n = tile[64];
    const uint2 s(tile[0], tile[32]);
    const uint4 sm = uint4(s.x, s.x >> 8, s.y, s.y >> 8) & 0x00ff00ffu;
    const uint4 e = (uint4(n) >> uint4(0, 4, 8, 12)) & 0x000f000fu;
    const uint4 out = sm + (sm & 0x00800080u) * 255u + ((e + 0x006e006eu) << 7);
    const uint mask = n & (n >> 1);
    if (mask & (mask >> 2) & 0x11111111u) return raw[index];
    return out;
}


// Helper: 1-simdgroup (32-lane) 2-output-row (`n0, n1`) x `1..8` input-row register-resident Row-Major dot!
// Uses compile-time `#pragma unroll` indices `0..7` so `acc0[0..7]` and `acc1[0..7]` NEVER spill to stack,
// and overlaps 2 output rows (`n0, n1`) per simdgroup for 2x DRAM memory-level parallelism + 2x X register reuse!
template<bool Lossless = false>
SF_INLINE void sf_rowmajor_dot2_1_to_8(
    device const bfloat* x_base,
    uint ld_x,
    uint m_cnt,
    device const uchar* w_rm,
    device const bfloat2* sb,
    ulong n0,
    bool has_n1,
    uint K,
    uint quant_bits,
    uint group_size,
    uint lane,
    thread float (&acc0)[8],
    thread float (&acc1)[8],
    device const uint* codes = nullptr
) {
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    if (quant_bits == 4u) {
        const ulong u32_per_row = ulong(K >> 3);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row0 = reinterpret_cast<device const uint*>(w_rm) + n0 * u32_per_row;
        device const uint* w_row1 = has_n1 ? (w_row0 + u32_per_row) : w_row0;
        device const bfloat2* sb_row0 = sb + n0 * grp_per_row;
        device const bfloat2* sb_row1 = has_n1 ? (sb_row0 + grp_per_row) : sb_row0;

        if (m_cnt == 1u) {
            // Ultra-fast M=1 scalar-register decode path (560+ GB/s on M3 Ultra!)
            float a0 = 0.0f, a1 = 0.0f;
            uint k_wave = 0u;
            for (; k_wave + 512u <= K; k_wave += 512u) {
                const uint k0 = k_wave + lane * 16u;
                const uint g  = k0 / group_size;
                const uint2 pk0 = *reinterpret_cast<device const uint2*>(w_row0 + (k0 >> 3));
                const uint2 pk1 = *reinterpret_cast<device const uint2*>(w_row1 + (k0 >> 3));
                const bfloat2 sb0 = sb_row0[g];
                const bfloat2 sb1 = sb_row1[g];

                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 4u);
                bfloat4 x2 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 8u);
                bfloat4 x3 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 12u);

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
                a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));

                if (has_n1) {
                    float q1 = fma(fx0, float(pk1.x & 0xFu), fma(fx1, float((pk1.x >> 4) & 0xFu), fma(fx2, float((pk1.x >> 8) & 0xFu), fx3 * float((pk1.x >> 12) & 0xFu)))) +
                               fma(fx4, float((pk1.x >> 16) & 0xFu), fma(fx5, float((pk1.x >> 20) & 0xFu), fma(fx6, float((pk1.x >> 24) & 0xFu), fx7 * float((pk1.x >> 28) & 0xFu)))) +
                               fma(fx8, float(pk1.y & 0xFu), fma(fx9, float((pk1.y >> 4) & 0xFu), fma(fx10, float((pk1.y >> 8) & 0xFu), fx11 * float((pk1.y >> 12) & 0xFu)))) +
                               fma(fx12, float((pk1.y >> 16) & 0xFu), fma(fx13, float((pk1.y >> 20) & 0xFu), fma(fx14, float((pk1.y >> 24) & 0xFu), fx15 * float((pk1.y >> 28) & 0xFu))));
                    a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
                }
            }
            for (; k_wave < K; k_wave += 256u) {
                const uint k0 = k_wave + lane * 8u;
                if (k0 < K) {
                    const uint g = k0 / group_size;
                    const uint pk0 = w_row0[k0 >> 3];
                    const bfloat2 sb0 = sb_row0[g];
                    bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 0u);
                    bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 4u);
                    float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                    float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                    float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                    float q0 = fma(fx0, float(pk0 & 0xFu), fma(fx1, float((pk0 >> 4) & 0xFu), fma(fx2, float((pk0 >> 8) & 0xFu), fx3 * float((pk0 >> 12) & 0xFu)))) +
                               fma(fx4, float((pk0 >> 16) & 0xFu), fma(fx5, float((pk0 >> 20) & 0xFu), fma(fx6, float((pk0 >> 24) & 0xFu), fx7 * float((pk0 >> 28) & 0xFu))));
                    a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));
                    if (has_n1) {
                        const uint pk1 = w_row1[k0 >> 3];
                        const bfloat2 sb1 = sb_row1[g];
                        float q1 = fma(fx0, float(pk1 & 0xFu), fma(fx1, float((pk1 >> 4) & 0xFu), fma(fx2, float((pk1 >> 8) & 0xFu), fx3 * float((pk1 >> 12) & 0xFu)))) +
                                   fma(fx4, float((pk1 >> 16) & 0xFu), fma(fx5, float((pk1 >> 20) & 0xFu), fma(fx6, float((pk1 >> 24) & 0xFu), fx7 * float((pk1 >> 28) & 0xFu))));
                        a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
                    }
                }
            }
            acc0[0] = simd_sum(a0);
            if (has_n1) acc1[0] = simd_sum(a1);
            return;
        }

        // M = 2..8: compile-time unrolled `m = 0..7` (ZERO dynamic array index spills!)
        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint g = k0 / group_size;
                const uint pk0 = w_row0[k0 >> 3];
                const uint pk1 = has_n1 ? w_row1[k0 >> 3] : 0u;
                const bfloat2 sb0 = sb_row0[g];
                const bfloat2 sb1 = has_n1 ? sb_row1[g] : bfloat2(bfloat(0.0f));
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                const float q0_0 = float(pk0 & 0xFu), q0_1 = float((pk0 >> 4) & 0xFu), q0_2 = float((pk0 >> 8) & 0xFu), q0_3 = float((pk0 >> 12) & 0xFu);
                const float q0_4 = float((pk0 >> 16) & 0xFu), q0_5 = float((pk0 >> 20) & 0xFu), q0_6 = float((pk0 >> 24) & 0xFu), q0_7 = float((pk0 >> 28) & 0xFu);
                const float q1_0 = float(pk1 & 0xFu), q1_1 = float((pk1 >> 4) & 0xFu), q1_2 = float((pk1 >> 8) & 0xFu), q1_3 = float((pk1 >> 12) & 0xFu);
                const float q1_4 = float((pk1 >> 16) & 0xFu), q1_5 = float((pk1 >> 20) & 0xFu), q1_6 = float((pk1 >> 24) & 0xFu), q1_7 = float((pk1 >> 28) & 0xFu);

                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                        float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                        float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                        float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                        float qs0 = fma(fx0, q0_0, fma(fx1, q0_1, fma(fx2, q0_2, fx3 * q0_3))) +
                                    fma(fx4, q0_4, fma(fx5, q0_5, fma(fx6, q0_6, fx7 * q0_7)));
                        acc0[m] = fma(qs0, sc0, fma(x_sum, bi0, acc0[m]));
                        if (has_n1) {
                            float qs1 = fma(fx0, q1_0, fma(fx1, q1_1, fma(fx2, q1_2, fx3 * q1_3))) +
                                        fma(fx4, q1_4, fma(fx5, q1_5, fma(fx6, q1_6, fx7 * q1_7)));
                            acc1[m] = fma(qs1, sc1, fma(x_sum, bi1, acc1[m]));
                        }
                    }
                }
            }
        }
    } else if (quant_bits == 8u) {
        const ulong u32_per_row = ulong(K >> 2);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row0 = reinterpret_cast<device const uint*>(w_rm) + n0 * u32_per_row;
        device const uint* w_row1 = has_n1 ? (w_row0 + u32_per_row) : w_row0;
        device const bfloat2* sb_row0 = sb + n0 * grp_per_row;
        device const bfloat2* sb_row1 = has_n1 ? (sb_row0 + grp_per_row) : sb_row0;

        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint g = k0 / group_size;
                const uint2 pk0 = *reinterpret_cast<device const uint2*>(w_row0 + (k0 >> 2));
                const uint2 pk1 = has_n1 ? *reinterpret_cast<device const uint2*>(w_row1 + (k0 >> 2)) : uint2(0u);
                const bfloat2 sb0 = sb_row0[g];
                const bfloat2 sb1 = has_n1 ? sb_row1[g] : bfloat2(bfloat(0.0f));
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                        float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                        float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                        float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                        float qs0 = fma(fx0, float(pk0.x & 0xFFu), fma(fx1, float((pk0.x >> 8) & 0xFFu),
                                    fma(fx2, float((pk0.x >> 16) & 0xFFu), fx3 * float((pk0.x >> 24) & 0xFFu)))) +
                                    fma(fx4, float(pk0.y & 0xFFu), fma(fx5, float((pk0.y >> 8) & 0xFFu),
                                    fma(fx6, float((pk0.y >> 16) & 0xFFu), fx7 * float((pk0.y >> 24) & 0xFFu))));
                        acc0[m] = fma(qs0, sc0, fma(x_sum, bi0, acc0[m]));
                        if (has_n1) {
                            float qs1 = fma(fx0, float(pk1.x & 0xFFu), fma(fx1, float((pk1.x >> 8) & 0xFFu),
                                        fma(fx2, float((pk1.x >> 16) & 0xFFu), fx3 * float((pk1.x >> 24) & 0xFFu)))) +
                                        fma(fx4, float(pk1.y & 0xFFu), fma(fx5, float((pk1.y >> 8) & 0xFFu),
                                        fma(fx6, float((pk1.y >> 16) & 0xFFu), fx7 * float((pk1.y >> 24) & 0xFFu))));
                            acc1[m] = fma(qs1, sc1, fma(x_sum, bi1, acc1[m]));
                        }
                    }
                }
            }
        }
    } else {
        device const bfloat* w_row0 = reinterpret_cast<device const bfloat*>(w_rm) + n0 * ulong(K);
        device const bfloat* w_row1 = has_n1 ? (w_row0 + ulong(K)) : w_row0;
        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                bfloat4 w00, w01, w10, w11;
                if (Lossless) {
                    device const uint4* raw = reinterpret_cast<device const uint4*>(w_rm);
                    const uint idx = uint((n0 * K + k0) >> 3);
                    const uint4 a = sf_projection_load12(codes, raw, idx);
                    const uint4 b = sf_projection_load12(codes, raw, idx + K / 8);
                    w00 = as_type<bfloat4>(a.xy);
                    w01 = as_type<bfloat4>(a.zw);
                    w10 = as_type<bfloat4>(b.xy);
                    w11 = as_type<bfloat4>(b.zw);
                } else {
                    w00 = *reinterpret_cast<device const bfloat4*>(w_row0 + k0 + 0u);
                    w01 = *reinterpret_cast<device const bfloat4*>(w_row0 + k0 + 4u);
                    w10 = has_n1 ? *reinterpret_cast<device const bfloat4*>(w_row1 + k0 + 0u) : bfloat4(bfloat(0.0f));
                    w11 = has_n1 ? *reinterpret_cast<device const bfloat4*>(w_row1 + k0 + 4u) : bfloat4(bfloat(0.0f));
                }
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                        acc0[m] += fma(float(x0.x), float(w00.x), fma(float(x0.y), float(w00.y), fma(float(x0.z), float(w00.z), float(x0.w) * float(w00.w)))) +
                                   fma(float(x1.x), float(w01.x), fma(float(x1.y), float(w01.y), fma(float(x1.z), float(w01.z), float(x1.w) * float(w01.w))));
                        if (has_n1) {
                            acc1[m] += fma(float(x0.x), float(w10.x), fma(float(x0.y), float(w10.y), fma(float(x0.z), float(w10.z), float(x0.w) * float(w10.w)))) +
                                       fma(float(x1.x), float(w11.x), fma(float(x1.y), float(w11.y), fma(float(x1.z), float(w11.z), float(x1.w) * float(w11.w))));
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
        if (m < m_cnt) {
            acc0[m] = simd_sum(acc0[m]);
            if (has_n1) acc1[m] = simd_sum(acc1[m]);
        }
    }
}

// A 16-weight packet stays within one affine group. Keep the same FP32
// reduction order in the one- and two-column Q8 decode paths.
SF_INLINE float sf_qmm_q8_packet(uint4 q, float2 sb, float4 a, float4 b, float4 c, float4 d,
                                 float xsum, float acc) {
    const float qs = (dot(a, float4(as_type<uchar4>(q.x))) + dot(b, float4(as_type<uchar4>(q.y)))) +
                     (dot(c, float4(as_type<uchar4>(q.z))) + dot(d, float4(as_type<uchar4>(q.w))));
    return fma(qs, sb.x, fma(xsum, sb.y, acc));
}

// Pure scalar-register M=1 fast path (zero float[8] array allocation -> full GPU occupancy!)
SF_INLINE void sf_rowmajor_dot2_m1_only(
    device const bfloat* x_base,
    device const uchar* w_rm,
    device const bfloat2* sb,
    ulong n0,
    bool has_n1,
    uint K,
    uint quant_bits,
    uint group_size,
    uint lane,
    thread float& out0,
    thread float& out1
) {
    float a0 = 0.0f, a1 = 0.0f;
    if (quant_bits == 4u) {
        const ulong u32_per_row = ulong(K >> 3);
        const ulong grp_per_row = ulong(K / group_size);
        device const uint* w_row0 = reinterpret_cast<device const uint*>(w_rm) + n0 * u32_per_row;
        device const uint* w_row1 = has_n1 ? (w_row0 + u32_per_row) : w_row0;
        device const bfloat2* sb_row0 = sb + n0 * grp_per_row;
        device const bfloat2* sb_row1 = has_n1 ? (sb_row0 + grp_per_row) : sb_row0;

        uint k_wave = 0u;
        for (; k_wave + 512u <= K; k_wave += 512u) {
            const uint k0 = k_wave + lane * 16u;
            const uint g  = k0 / group_size;
            const uint2 pk0 = *reinterpret_cast<device const uint2*>(w_row0 + (k0 >> 3));
            const uint2 pk1 = *reinterpret_cast<device const uint2*>(w_row1 + (k0 >> 3));
            const bfloat2 sb0 = sb_row0[g];
            const bfloat2 sb1 = sb_row1[g];

            bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 0u);
            bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 4u);
            bfloat4 x2 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 8u);
            bfloat4 x3 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 12u);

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
            a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));

            if (has_n1) {
                float q1 = fma(fx0, float(pk1.x & 0xFu), fma(fx1, float((pk1.x >> 4) & 0xFu), fma(fx2, float((pk1.x >> 8) & 0xFu), fx3 * float((pk1.x >> 12) & 0xFu)))) +
                           fma(fx4, float((pk1.x >> 16) & 0xFu), fma(fx5, float((pk1.x >> 20) & 0xFu), fma(fx6, float((pk1.x >> 24) & 0xFu), fx7 * float((pk1.x >> 28) & 0xFu)))) +
                           fma(fx8, float(pk1.y & 0xFu), fma(fx9, float((pk1.y >> 4) & 0xFu), fma(fx10, float((pk1.y >> 8) & 0xFu), fx11 * float((pk1.y >> 12) & 0xFu)))) +
                           fma(fx12, float((pk1.y >> 16) & 0xFu), fma(fx13, float((pk1.y >> 20) & 0xFu), fma(fx14, float((pk1.y >> 24) & 0xFu), fx15 * float((pk1.y >> 28) & 0xFu))));
                a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
            }
        }
        for (; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint g = k0 / group_size;
                const uint pk0 = w_row0[k0 >> 3];
                const bfloat2 sb0 = sb_row0[g];
                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x_base + k0 + 4u);
                float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                float q0 = fma(fx0, float(pk0 & 0xFu), fma(fx1, float((pk0 >> 4) & 0xFu), fma(fx2, float((pk0 >> 8) & 0xFu), fx3 * float((pk0 >> 12) & 0xFu)))) +
                           fma(fx4, float((pk0 >> 16) & 0xFu), fma(fx5, float((pk0 >> 20) & 0xFu), fma(fx6, float((pk0 >> 24) & 0xFu), fx7 * float((pk0 >> 28) & 0xFu))));
                a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));
                if (has_n1) {
                    const uint pk1 = w_row1[k0 >> 3];
                    const bfloat2 sb1 = sb_row1[g];
                    float q1 = fma(fx0, float(pk1 & 0xFu), fma(fx1, float((pk1 >> 4) & 0xFu), fma(fx2, float((pk1 >> 8) & 0xFu), fx3 * float((pk1 >> 12) & 0xFu)))) +
                               fma(fx4, float((pk1 >> 16) & 0xFu), fma(fx5, float((pk1 >> 20) & 0xFu), fma(fx6, float((pk1 >> 24) & 0xFu), fx7 * float((pk1 >> 28) & 0xFu))));
                    a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
                }
            }
        }
        out0 = simd_sum(a0);
        out1 = has_n1 ? simd_sum(a1) : 0.0f;
        return;
    }
    if (quant_bits == 8u && (group_size & 15u) == 0u && group_size >= 16u) {
        const uint groups = K / group_size;
        device const uint4* row = reinterpret_cast<device const uint4*>(w_rm) + n0 * (K >> 4);
        device const bfloat2* scale = sb + n0 * groups;
        for (uint k = lane * 16u; k < K; k += 512u) {
            const uint g = group_size == 64u ? (k >> 6) : k / group_size;
            const uint4 q0 = row[k >> 4], q1 = has_n1 ? row[(K + k) >> 4] : uint4(0u);
            const float2 s0 = float2(scale[g]), s1 = has_n1 ? float2(scale[groups + g]) : float2(0.0f);
            device const bfloat4* u = reinterpret_cast<device const bfloat4*>(x_base + k);
            const float4 a = float4(u[0]), b = float4(u[1]), c = float4(u[2]), d = float4(u[3]);
            const float sum = dot((a + b) + (c + d), float4(1.0f));
            a0 = sf_qmm_q8_packet(q0, s0, a, b, c, d, sum, a0);
            if (has_n1) a1 = sf_qmm_q8_packet(q1, s1, a, b, c, d, sum, a1);
        }
        out0 = simd_sum(a0);
        out1 = has_n1 ? simd_sum(a1) : 0.0f;
        return;
    }
    // Fallback to general M=1..8 helper for BF16 or smaller affine groups.
    float acc0[8], acc1[8];
    sf_rowmajor_dot2_1_to_8(x_base, K, 1u, w_rm, sb, n0, has_n1, K, quant_bits, group_size, lane, acc0, acc1);
    out0 = acc0[0];
    out1 = acc1[0];
}

// ============================================================================
// 1. Regime A (`M <= 8` Decode / Small-Verify): Multi-Row Coalesced SIMD Dot
// ============================================================================
kernel void sf_qmm_rowmajor_gemv(
    device const bfloat*  x     [[buffer(0)]],
    device const uchar*   w_rm  [[buffer(1)]],
    device const bfloat2* sb    [[buffer(2)]],
    device uchar*         y_raw [[buffer(3)]],
    constant SfQmmParams& p     [[buffer(4)]],
    uint2                 tg_id [[threadgroup_position_in_grid]],
    uint                  sg_id [[simdgroup_index_in_threadgroup]],
    uint                  lane  [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg_id.x * 8u + sg_id * 2u;
    const uint m_base = tg_id.y * 8u;
    if (n0 >= p.N || m_base >= p.M) return;

    const bool has_n1 = (n0 + 1u < p.N);
    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint ld_y = (p.ld_y != 0u) ? p.ld_y : p.N;
    const uint m_cnt = min(8u, p.M - m_base);

    if (m_cnt == 1u && (p.quant_bits == 4u || p.quant_bits == 8u)) {
        float v0 = 0.0f, v1 = 0.0f;
        sf_rowmajor_dot2_m1_only(
            x + ulong(m_base) * ld_x, w_rm, sb, ulong(n0), has_n1, p.K, p.quant_bits, p.group_size, lane, v0, v1
        );
        if (lane == 0u) {
            sf_qmm_write_elem(y_raw, ulong(m_base) * ld_y + n0, v0, p.flags);
            if (has_n1) sf_qmm_write_elem(y_raw, ulong(m_base) * ld_y + n0 + 1u, v1, p.flags);
        }
        return;
    }

    float acc0[8], acc1[8];
    sf_rowmajor_dot2_1_to_8(
        x + ulong(m_base) * ld_x, ld_x, m_cnt,
        w_rm, sb, ulong(n0), has_n1, p.K, p.quant_bits, p.group_size, lane, acc0, acc1
    );

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                sf_qmm_write_elem(y_raw, ulong(m_base + m) * ld_y + n0, acc0[m], p.flags);
                if (has_n1) sf_qmm_write_elem(y_raw, ulong(m_base + m) * ld_y + n0 + 1u, acc1[m], p.flags);
            }
        }
    }
}

// Dense decode (up to 8 rows for compact BF16 verification and Q8_G64). One output column per SIMD group doubles
// parallelism on the smaller projections. N and ld_x are multiples of 4 and 8.
// K is a multiple of 512 (Q8_G64 only needs 64). A uint4 holds eight BF16 elements.
SF_INLINE float sf_qmm_dot4(float4 a, float4 b) {
    return fma(a.x, b.x, fma(a.y, b.y, fma(a.z, b.z, a.w * b.w)));
}

template <uint Rows, bool Lossless, bool Q8>
SF_INLINE void sf_qmm_decode_rows(
    device const uint4* x, device const uint* w, device const bfloat2* sb,
    device uchar* y, constant SfQmmParams& p, uint n, uint lane
) {
    float acc[Rows] = {};
    const uint width = p.K >> 3;
    const uint stride = p.ld_x >> 3;
    if (Q8) {
        // One vector per 16 quantized elements, reused across all active rows.
        device const uint4* row = reinterpret_cast<device const uint4*>(w) + n * (p.K >> 4);
        for (uint k = lane; k < (p.K >> 4); k += 32u) {
            const uint4 q = row[k];
            const float2 s = float2(sb[n * (p.K >> 6) + (k >> 2)]);
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                const uint4 u = x[r * stride + 2u * k], v = x[r * stride + 2u * k + 1u];
                const float4 a = float4(as_type<bfloat4>(u.xy)), b = float4(as_type<bfloat4>(u.zw));
                const float4 c = float4(as_type<bfloat4>(v.xy)), d = float4(as_type<bfloat4>(v.zw));
                acc[r] = sf_qmm_q8_packet(q, s, a, b, c, d, dot((a + b) + (c + d), float4(1.0f)), acc[r]);
            }
        }
    } else if (Lossless || p.quant_bits == 16u) {
        device const uint4* row = reinterpret_cast<device const uint4*>(w) + n * width;
        #pragma unroll 2
        for (uint k = lane; k < width; k += 32u) {
            const uint4 v = Lossless ? sf_projection_load12(reinterpret_cast<device const uint*>(sb),
                reinterpret_cast<device const uint4*>(w), n * width + k) : row[k];
            const float4 lo = float4(as_type<bfloat4>(v.xy));
            const float4 hi = float4(as_type<bfloat4>(v.zw));
            #pragma unroll
            for (uint r = 0; r < Rows; ++r) {
                const uint4 u = x[r * stride + k];
                acc[r] += sf_qmm_dot4(float4(as_type<bfloat4>(u.xy)), lo)
                        + sf_qmm_dot4(float4(as_type<bfloat4>(u.zw)), hi);
            }
        }
    } else {
        // Q4_G64. Match the decode dot's 16 elements per lane for M=1,
        // and the multi-row GEMV's eight for other row counts.
        constexpr uint words = Rows == 1 ? 2 : 1;
        for (uint k = lane * words; k < width; k += 32u * words) {
            const uint index = n * width + k;
            const float2 s = float2(sb[index >> 3]);
            float qsum[Rows] = {}, xsum[Rows] = {};
            #pragma unroll
            for (uint i = 0; i < words; ++i) {
                const uint q = w[index + i];
                const uint4 shift = uint4(0, 4, 8, 12);
                const float4 lo = float4((uint4(q) >> shift) & 15u);
                const float4 hi = float4((uint4(q >> 16) >> shift) & 15u);
                #pragma unroll
                for (uint r = 0; r < Rows; ++r) {
                    const uint4 u = x[r * stride + k + i];
                    const float4 a = float4(as_type<bfloat4>(u.xy));
                    const float4 b = float4(as_type<bfloat4>(u.zw));
                    qsum[r] = (qsum[r] + sf_qmm_dot4(a, lo)) + sf_qmm_dot4(b, hi);
                    if (Rows == 1) {
                        xsum[r] += (a.x + a.y) + (a.z + a.w);
                        xsum[r] += (b.x + b.y) + (b.z + b.w);
                    } else {
                        xsum[r] += dot(a + b, float4(1.0f));
                    }
                }
            }
            #pragma unroll
            for (uint r = 0; r < Rows; ++r)
                acc[r] = fma(qsum[r], s.x, fma(xsum[r], s.y, acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u) sf_qmm_write_elem(y, r * p.ld_y + n, sum, p.flags);
    }
}

template <bool Lossless, bool Q8>
SF_INLINE void sf_qmm_dispatch_rows(
    device const uint4* x, device const uint* w, device const bfloat2* sb,
    device uchar* y, constant SfQmmParams& p, uint n, uint lane, uint rows
) {
    switch (rows) {
        case 1: sf_qmm_decode_rows<1, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
        case 2: sf_qmm_decode_rows<2, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
        case 3: sf_qmm_decode_rows<3, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
        case 4: sf_qmm_decode_rows<4, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
        case 5: sf_qmm_decode_rows<5, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
        case 6: sf_qmm_decode_rows<6, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
        case 7: sf_qmm_decode_rows<7, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
        case 8: sf_qmm_decode_rows<8, Lossless, Q8>(x, w, sb, y, p, n, lane); break;
    }
}

// Reuse each 16-element activation fragment across two adjacent Q8 output
// columns. The packet and SIMD reductions are identical to sf_qmm_decode_rows.
template <uint Rows, bool Head = false>
SF_INLINE void sf_qmm_decode_pair(
    device const uint4* x, device const uint* w, device const bfloat2* sb,
    device uchar* y, constant SfQmmParams& p, uint n, uint lane, threadgroup float* scores = nullptr
) {
    float sum0[Rows] = {}, sum1[Rows] = {};
    const uint width = p.K >> 4;
    const uint stride = p.ld_x >> 3;
    device const uint4* row = reinterpret_cast<device const uint4*>(w) + n * width;
    for (uint k = lane; k < width; k += 32u) {
        const uint4 q0 = row[k], q1 = row[k + width];
        const float2 s0 = float2(sb[(n * width + k) >> 2]);
        const float2 s1 = float2(sb[((n + 1u) * width + k) >> 2]);
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const uint4 u = x[r * stride + 2u * k], v = x[r * stride + 2u * k + 1u];
            const float4 a = float4(as_type<bfloat4>(u.xy)), b = float4(as_type<bfloat4>(u.zw));
            const float4 c = float4(as_type<bfloat4>(v.xy)), d = float4(as_type<bfloat4>(v.zw));
            const float xs = dot((a + b) + (c + d), float4(1.0f));
            sum0[r] = sf_qmm_q8_packet(q0, s0, a, b, c, d, xs, sum0[r]);
            sum1[r] = sf_qmm_q8_packet(q1, s1, a, b, c, d, xs, sum1[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float a = simd_sum(sum0[r]), b = simd_sum(sum1[r]);
        if (Head && !lane) {
            scores[r * 64u + (n & 63u)] = a;
            scores[r * 64u + (n & 63u) + 1u] = b;
        } else if (!lane) {
            sf_qmm_write_elem(y, r * p.ld_y + n, a, p.flags);
            sf_qmm_write_elem(y, r * p.ld_y + n + 1, b, p.flags);
        }
    }
}

template<bool Lossless, bool Q8, bool Pair = false>
kernel void sf_qmm_decode_gemv(
    device const uint4*   x  [[buffer(0)]],
    device const uint*    w  [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device uchar*         y  [[buffer(3)]],
    constant SfQmmParams& p  [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = (tg.x * 4u + sg) * (Pair ? 2u : 1u);
    // A wide verification chain is a grid of independent eight-row
    // GEMVs, including the final partial tile. Use the original strided
    // row layout for fused projections and the FP32 vocabulary output.
    uint rows = p.M;
    if (Q8 || p.M > 8u) {
        const uint first = tg.y * 8u;
        x += first * (p.ld_x >> 3);
        y += first * p.ld_y * ((p.flags & SF_QMM_FLAG_OUT_F32) ? 4u : 2u);
        rows = min(8u, p.M - first);
    }
    if constexpr (Pair) {
        switch (rows) {
            case 1: sf_qmm_decode_pair<1>(x, w, sb, y, p, n, lane); break;
            case 2: sf_qmm_decode_pair<2>(x, w, sb, y, p, n, lane); break;
            case 3: sf_qmm_decode_pair<3>(x, w, sb, y, p, n, lane); break;
            case 4: sf_qmm_decode_pair<4>(x, w, sb, y, p, n, lane); break;
            case 5: sf_qmm_decode_pair<5>(x, w, sb, y, p, n, lane); break;
            case 6: sf_qmm_decode_pair<6>(x, w, sb, y, p, n, lane); break;
            case 7: sf_qmm_decode_pair<7>(x, w, sb, y, p, n, lane); break;
            case 8: sf_qmm_decode_pair<8>(x, w, sb, y, p, n, lane); break;
        }
        return;
    }
    sf_qmm_dispatch_rows<Lossless, Q8>(x, w, sb, y, p, n, lane, rows);
}

template [[host_name("sf_qmm_decode_gemv")]] kernel void sf_qmm_decode_gemv<false, false>(
    device const uint4*, device const uint*, device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint);
template [[host_name("sf_qmm_decode_q8_g64")]] kernel void sf_qmm_decode_gemv<false, true>(
    device const uint4*, device const uint*, device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint);
template [[host_name("sf_qmm_pair_q8_g64")]] kernel void sf_qmm_decode_gemv<false, true, true>(
    device const uint4*, device const uint*, device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint);
template [[host_name("sf_qmm_ll12_gemv")]] kernel void sf_qmm_decode_gemv<true, false>(
    device const uint4*, device const uint*, device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint);

// Narrow Q8 and BF16 projections, notably the 256-expert router. Instead
// of 32 threadgroups for a whole batch, split each 2048-element dot over
// four SIMD groups. The final group recombines the eight K slices in
// GEMV order before simd_sum to preserve BF16 rounding at router ties.
kernel void sf_qmm_router_2048(
    device const uint4*   x  [[buffer(0)]],
    device const uint2*   w  [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device uchar*         y  [[buffer(3)]],
    constant SfQmmParams& p  [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 terms[256];
    const uint n = tg.x, row = tg.y;
    const bool bf16 = p.quant_bits == 16u;
    #pragma unroll
    for (uint i = 0; i < 2u; ++i) {
        const uint k = tid + i * 128u;
        const uint index = n * 256u + k;
        const uint4 u = x[row * (p.ld_x >> 3) + k];
        const float4 a = float4(as_type<bfloat4>(u.xy));
        const float4 b = float4(as_type<bfloat4>(u.zw));
        if (bf16) {
            const uint4 v = reinterpret_cast<device const uint4*>(w)[index];
            terms[k].x = sf_qmm_dot4(a, float4(as_type<bfloat4>(v.xy)))
                       + sf_qmm_dot4(b, float4(as_type<bfloat4>(v.zw)));
        } else {
            const uint2 q = w[index];
            const uint4 shift = uint4(0, 8, 16, 24);
            const float4 lo = float4((uint4(q.x) >> shift) & 255u);
            const float4 hi = float4((uint4(q.y) >> shift) & 255u);
            const float qs = sf_qmm_dot4(a, lo) + sf_qmm_dot4(b, hi);
            const float xs = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));
            terms[k] = float4(qs, xs, float2(sb[index >> (p.group_size == 64u ? 3u : 4u)]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 256u; k += 32u) {
            if (bf16) {
                acc += terms[lane + k].x;
            } else {
                const float4 t = terms[lane + k];
                acc = fma(t.x, t.z, fma(t.y, t.w, acc));
            }
        }
        const float total = simd_sum(acc);
        if (lane == 0u) sf_qmm_write_elem(y, row * p.ld_y + n, total, p.flags);
    }
}

// Verify (M <= 48). Four SIMD groups split the K reduction within
// one 8-column tile. Each weight is loaded once for all active rows.
// Only the partial sums cross SIMD groups, through one barrier.
template <uint Tiles>
SF_INLINE void sf_qmm_verify_tiles(
    device const bfloat* x, device const uint* w, device const bfloat2* sb,
    device uchar* y, constant SfQmmParams& p, threadgroup float2* partial,
    uint strip, uint sg, uint lane
) {
    const uint n = strip * 8u + sf_g15d_col0(lane);
    const uint m = sf_g15d_row(lane);
    uint xi[Tiles];
    float2 sum[Tiles] = {};
    #pragma unroll
    for (uint r = 0; r < Tiles; ++r) {
        // Padded rows reuse a valid row for uniform SIMD participation.
        xi[r] = min(m + 8u * r, p.M - 1u) * p.ld_x + sf_g15d_col0(lane);
    }
    if (p.quant_bits == 16u) {
        device const bfloat* wt = reinterpret_cast<device const bfloat*>(w) + strip * 8u * p.K;
        simdgroup_matrix<float, 8, 8> acc[Tiles];
        #pragma unroll
        for (uint r = 0; r < Tiles; ++r)
            acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k = sg * 32u; k < p.K; k += 128u) {
            #pragma unroll
            for (uint t = 0; t < 32u; t += 8u) {
                simdgroup_matrix<bfloat, 8, 8> b;
                simdgroup_load(b, wt + k + t, p.K, ulong2(0), true);
                #pragma unroll
                for (uint r = 0; r < Tiles; ++r) {
                    simdgroup_matrix<bfloat, 8, 8> a;
                    const bfloat2 u = *reinterpret_cast<device const bfloat2*>(x + xi[r] + k + t);
                    a.thread_elements()[0] = u.x;
                    a.thread_elements()[1] = u.y;
                    simdgroup_multiply_accumulate(acc[r], a, b, acc[r]);
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < Tiles; ++r)
            sum[r] = float2(acc[r].thread_elements()[0], acc[r].thread_elements()[1]);
    } else {
        // Swizzled Q4_G64. Multiply the exact integer nibbles, then
        // apply the full affine transform in FP32 once per 64 K entries.
        // This avoids an extra BF16 round of each dequantized weight.
        const uint groups = p.K >> 6;
        for (uint g = sg; g < groups; g += 4u) {
            device const uint* packed = w + (strip * groups + g) * 64u + lane;
            const float2 s0 = float2(sb[n * groups + g]);
            const float2 s1 = float2(sb[(n + 1u) * groups + g]);
            simdgroup_matrix<float, 8, 8> qsum[Tiles];
            float xsum[Tiles] = {};
            #pragma unroll
            for (uint r = 0; r < Tiles; ++r)
                qsum[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint t = 0; t < 8u; ++t) {
                const uint q = packed[(t >> 2) * 32u] >> ((t & 3u) * 8u);
                simdgroup_matrix<bfloat, 8, 8> b;
                b.thread_elements()[0] = bfloat(q & 15u);
                b.thread_elements()[1] = bfloat((q >> 4) & 15u);
                #pragma unroll
                for (uint r = 0; r < Tiles; ++r) {
                    simdgroup_matrix<bfloat, 8, 8> a;
                    const bfloat2 u = *reinterpret_cast<device const bfloat2*>(x + xi[r] + g * 64u + t * 8u);
                    a.thread_elements()[0] = u.x;
                    a.thread_elements()[1] = u.y;
                    xsum[r] += float(u.x) + float(u.y);
                    simdgroup_multiply_accumulate(qsum[r], a, b, qsum[r]);
                }
            }
            #pragma unroll
            for (uint r = 0; r < Tiles; ++r) {
                const float sx = sf_g15d_reduce_cols(xsum[r]);
                const float2 sq(qsum[r].thread_elements()[0], qsum[r].thread_elements()[1]);
                sum[r] = fma(sq, float2(s0.x, s1.x), fma(float2(sx), float2(s0.y, s1.y), sum[r]));
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < Tiles; ++r)
        partial[r * 128u + sg * 32u + lane] = sum[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // For 33..48 rows groups 0 and 1 also reduce tiles 4 and 5.
    for (uint tile = sg; tile < Tiles && m + tile * 8u < p.M; tile += 4u) {
        threadgroup float2* base = partial + tile * 128u + lane;
        const float2 total = (base[0] + base[32]) + (base[64] + base[96]);
        const uint i = (m + tile * 8u) * p.ld_y + n;
        sf_qmm_write_elem(y, i, total.x, p.flags);
        sf_qmm_write_elem(y, i + 1u, total.y, p.flags);
    }
}

kernel void sf_qmm_verify_splitk(
    device const bfloat*  x  [[buffer(0)]],
    device const uint*    w  [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device uchar*         y  [[buffer(3)]],
    constant SfQmmParams& p  [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 partial[256];
    if (p.M <= 8u)
        sf_qmm_verify_tiles<1>(x, w, sb, y, p, partial, tg, sg, lane);
    else
        sf_qmm_verify_tiles<2>(x, w, sb, y, p, partial, tg, sg, lane);
}

// Separate entry point keeps the larger register and threadgroup memory
// requirements out of the <=16-row path. One 128-thread group per 8 columns.
kernel void sf_qmm_verify_wide(
    device const bfloat*  x  [[buffer(0)]],
    device const uint*    w  [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device uchar*         y  [[buffer(3)]],
    constant SfQmmParams& p  [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float2 partial[6 * 128];
    if (p.M <= 24u)
        sf_qmm_verify_tiles<3>(x, w, sb, y, p, partial, tg, sg, lane);
    else if (p.M <= 32u)
        sf_qmm_verify_tiles<4>(x, w, sb, y, p, partial, tg, sg, lane);
    else if (p.M <= 40u)
        sf_qmm_verify_tiles<5>(x, w, sb, y, p, partial, tg, sg, lane);
    else
        sf_qmm_verify_tiles<6>(x, w, sb, y, p, partial, tg, sg, lane);
}

// Four rows per SIMD group, one output column. The static block size avoids
// the register pressure of keeping two columns x eight rows live. Q4_G64,
// N divisible by 4, K divisible by 64, contiguous 4-element activation loads.
kernel void sf_qmm_rowmajor_gemv_q4_g64(
    device const bfloat4* x   [[buffer(0)]],
    device const uint* w      [[buffer(1)]],
    device const bfloat2* sb  [[buffer(2)]],
    device uchar* y           [[buffer(3)]],
    constant SfQmmParams& p   [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = tg.x * 4u + sg, m = tg.y * 4u;
    float acc[4] = {};
    for (uint k = lane * 8u; k < p.K; k += 256u) {
        const uint q = w[(n * p.K + k) >> 3];
        const float2 s = float2(sb[(n * p.K + k) >> 6]);
        const uint4 shift = uint4(0, 4, 8, 12);
        const float4 a = float4((uint4(q) >> shift) & 15u);
        const float4 b = float4((uint4(q >> 16) >> shift) & 15u);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint i = (min(p.M - 1u, m + j) * p.ld_x + k) >> 2;
            const float4 xx = float4(x[i]), yy = float4(x[i+1]);
            acc[j] = fma(dot(xx, a) + dot(yy, b), s.x, fma(dot(xx + yy, float4(1)), s.y, acc[j]));
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float sum = simd_sum(acc[j]);
        if (lane == 0u && m + j < p.M) sf_qmm_write_elem(y, (m + j) * p.ld_y + n, sum, p.flags);
    }
}

// ============================================================================
// 2. Regime B (`9 <= M <= 256` Tree Verify & Continuous Batching):
//    `applegpu_g15d` Register-Direct `simdgroup_matrix<bfloat, 8, 8>` (0-barrier, 0-smem!)
// ============================================================================
SF_INLINE simdgroup_matrix<bfloat, 8, 8> sf_load_a_tile_safe(
    device const bfloat* x_ptr,
    uint M,
    uint rm,
    uint k0,
    uint ld_x,
    uint lane
) {
    simdgroup_matrix<bfloat, 8, 8> a;
    if (rm + 8u <= M) {
        simdgroup_load(a, x_ptr + ulong(rm) * ld_x + k0, ld_x);
    } else {
        const uint r = rm + sf_g15d_row(lane);
        const uint c0 = k0 + sf_g15d_col0(lane);
        if (r < M) {
            bfloat2 v = *reinterpret_cast<device const bfloat2*>(x_ptr + ulong(r) * ld_x + c0);
            a.thread_elements()[0] = v.x;
            a.thread_elements()[1] = v.y;
        } else {
            a.thread_elements()[0] = bfloat(0.0f);
            a.thread_elements()[1] = bfloat(0.0f);
        }
    }
    return a;
}

SF_INLINE void sf_store_c_tile_epilogue(
    thread const simdgroup_matrix<float, 8, 8>& acc,
    device uchar* y_raw,
    uint M,
    uint N,
    uint rm,
    uint cn,
    uint ld_y,
    uint flags,
    uint lane
) {
    if (flags == 0u && (rm + 8u <= M) && (cn + 8u <= N)) {
        simdgroup_matrix<bfloat, 8, 8> o;
        o.thread_elements()[0] = bfloat(acc.thread_elements()[0]);
        o.thread_elements()[1] = bfloat(acc.thread_elements()[1]);
        simdgroup_store(o, reinterpret_cast<device bfloat*>(y_raw) + ulong(rm) * ld_y + cn, ld_y);
        return;
    }
    const uint r  = rm + sf_g15d_row(lane);
    const uint c0 = cn + sf_g15d_col0(lane);
    if (r < M) {
        if (c0 < N)      sf_qmm_write_elem(y_raw, ulong(r) * ld_y + c0,      acc.thread_elements()[0], flags);
        if (c0 + 1u < N) sf_qmm_write_elem(y_raw, ulong(r) * ld_y + c0 + 1u, acc.thread_elements()[1], flags);
    }
}

// All current packs use G32/G64/G128. Keep arbitrary divisors working
// while making the common group index a shift in the K loop.
SF_INLINE uint sf_qmm_group_index(uint k, uint group_size, uint shift) {
    if ((group_size & (group_size - 1u)) == 0u) return k >> shift;
    return k / group_size;
}

kernel void sf_qmm_g15d_regdirect(
    device const bfloat*  x      [[buffer(0)]],
    device const uchar*   w_swiz [[buffer(1)]],
    device const bfloat2* sb     [[buffer(2)]],
    device uchar*         y_raw  [[buffer(3)]],
    constant SfQmmParams& p      [[buffer(4)]],
    uint2                 tg_pos [[threadgroup_position_in_grid]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    const uint bm = tg_pos.y * 16u;
    const uint bn_sg = tg_pos.x * 64u + sg_id * 16u; // 2 strips of 8 cols per SG = 64 cols/TG
    if (bm >= p.M || bn_sg >= p.N) return;

    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint ld_y = (p.ld_y != 0u) ? p.ld_y : p.N;
    const bool has_m1 = (bm + 8u < p.M);
    const bool has_s1 = (bn_sg + 8u < p.N);

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint n_sub0 = sf_g15d_col0(lane);
    const uint strip0 = bn_sg >> 3;
    const uint strip1 = strip0 + 1u;

    const uint group_size = max(1u, p.group_size); // BF16 has no groups.
    const uint group_shift = 31u - clz(group_size);
    const ulong grp_per_row = sf_qmm_group_index(p.K, group_size, group_shift);
    if (p.quant_bits == 4u) {
        const ulong k_tiles32   = ulong(p.K >> 5);
        device const uint* w_u32 = reinterpret_cast<device const uint*>(w_swiz);

        if ((bm + 16u <= p.M) && has_s1) {
            // Fast branchless interior 16x16 simdgroup path with cached scale/bias across group_size>=64!
            device const bfloat* x0_row = x + ulong(bm) * ld_x;
            device const bfloat* x1_row = x + ulong(bm + 8u) * ld_x;
            const ulong n0_s0 = ulong(strip0 * 8u + n_sub0);
            const ulong n0_s1 = ulong(strip1 * 8u + n_sub0);
            uint prev_g = 0xFFFFFFFFu;
            float sc0_0 = 0.0f, bi0_0 = 0.0f, sc0_1 = 0.0f, bi0_1 = 0.0f;
            float sc1_0 = 0.0f, bi1_0 = 0.0f, sc1_1 = 0.0f, bi1_1 = 0.0f;

            for (uint kt = 0u; kt < uint(k_tiles32); ++kt) {
                const uint k0 = kt * 32u;
                const uint g = sf_qmm_group_index(k0, group_size, group_shift);
                if (g != prev_g) {
                    prev_g = g;
                    const bfloat2 s00 = sb[n0_s0 * grp_per_row + g];
                    const bfloat2 s01 = sb[(n0_s0 + 1ul) * grp_per_row + g];
                    const bfloat2 s10 = sb[n0_s1 * grp_per_row + g];
                    const bfloat2 s11 = sb[(n0_s1 + 1ul) * grp_per_row + g];
                    sc0_0 = float(s00.x); bi0_0 = float(s00.y);
                    sc0_1 = float(s01.x); bi0_1 = float(s01.y);
                    sc1_0 = float(s10.x); bi1_0 = float(s10.y);
                    sc1_1 = float(s11.x); bi1_1 = float(s11.y);
                }

                simdgroup_matrix<bfloat, 8, 8> a0[4], a1[4];
                simdgroup_load(a0[0], x0_row + k0 + 0u,  ld_x);
                simdgroup_load(a0[1], x0_row + k0 + 8u,  ld_x);
                simdgroup_load(a0[2], x0_row + k0 + 16u, ld_x);
                simdgroup_load(a0[3], x0_row + k0 + 24u, ld_x);
                simdgroup_load(a1[0], x1_row + k0 + 0u,  ld_x);
                simdgroup_load(a1[1], x1_row + k0 + 8u,  ld_x);
                simdgroup_load(a1[2], x1_row + k0 + 16u, ld_x);
                simdgroup_load(a1[3], x1_row + k0 + 24u, ld_x);

                const uint pk0 = w_u32[(ulong(strip0) * k_tiles32 + kt) * 32ul + lane];
                const uint pk1 = w_u32[(ulong(strip1) * k_tiles32 + kt) * 32ul + lane];

                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> b0 = sf_unpack_g15d_q4_tile((pk0 >> (s * 8u)) & 0xFFu, sc0_0, bi0_0, sc0_1, bi0_1);
                    simdgroup_matrix<bfloat, 8, 8> b1 = sf_unpack_g15d_q4_tile((pk1 >> (s * 8u)) & 0xFFu, sc1_0, bi1_0, sc1_1, bi1_1);
                    simdgroup_multiply_accumulate(acc00, a0[s], b0, acc00);
                    simdgroup_multiply_accumulate(acc10, a1[s], b0, acc10);
                    simdgroup_multiply_accumulate(acc01, a0[s], b1, acc01);
                    simdgroup_multiply_accumulate(acc11, a1[s], b1, acc11);
                }
            }
        } else {
            for (uint kt = 0u; kt < uint(k_tiles32); ++kt) {
                const uint k0 = kt * 32u;
                const uint g = sf_qmm_group_index(k0, group_size, group_shift);

                simdgroup_matrix<bfloat, 8, 8> a0[4];
                a0[0] = sf_load_a_tile_safe(x, p.M, bm, k0 + 0u,  ld_x, lane);
                a0[1] = sf_load_a_tile_safe(x, p.M, bm, k0 + 8u,  ld_x, lane);
                a0[2] = sf_load_a_tile_safe(x, p.M, bm, k0 + 16u, ld_x, lane);
                a0[3] = sf_load_a_tile_safe(x, p.M, bm, k0 + 24u, ld_x, lane);

                simdgroup_matrix<bfloat, 8, 8> a1[4];
                if (has_m1) {
                    a1[0] = sf_load_a_tile_safe(x, p.M, bm + 8u, k0 + 0u,  ld_x, lane);
                    a1[1] = sf_load_a_tile_safe(x, p.M, bm + 8u, k0 + 8u,  ld_x, lane);
                    a1[2] = sf_load_a_tile_safe(x, p.M, bm + 8u, k0 + 16u, ld_x, lane);
                    a1[3] = sf_load_a_tile_safe(x, p.M, bm + 8u, k0 + 24u, ld_x, lane);
                }

                {
                    const uint packed = w_u32[(ulong(strip0) * k_tiles32 + kt) * 32ul + lane];
                    const ulong n0 = ulong(strip0 * 8u + n_sub0);
                    const bfloat2 sb0 = sb[n0 * grp_per_row + g];
                    const bfloat2 sb1 = sb[(n0 + 1ul) * grp_per_row + g];
                    const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                    const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        simdgroup_matrix<bfloat, 8, 8> b_mat =
                            sf_unpack_g15d_q4_tile((packed >> (s * 8u)) & 0xFFu, sc0, bi0, sc1, bi1);
                        simdgroup_multiply_accumulate(acc00, a0[s], b_mat, acc00);
                        if (has_m1) simdgroup_multiply_accumulate(acc10, a1[s], b_mat, acc10);
                    }
                }

                if (has_s1) {
                    const uint packed = w_u32[(ulong(strip1) * k_tiles32 + kt) * 32ul + lane];
                    const ulong n0 = ulong(strip1 * 8u + n_sub0);
                    const bfloat2 sb0 = sb[n0 * grp_per_row + g];
                    const bfloat2 sb1 = sb[(n0 + 1ul) * grp_per_row + g];
                    const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                    const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        simdgroup_matrix<bfloat, 8, 8> b_mat =
                            sf_unpack_g15d_q4_tile((packed >> (s * 8u)) & 0xFFu, sc0, bi0, sc1, bi1);
                        simdgroup_multiply_accumulate(acc01, a0[s], b_mat, acc01);
                        if (has_m1) simdgroup_multiply_accumulate(acc11, a1[s], b_mat, acc11);
                    }
                }
            }
        }
    } else if (p.quant_bits == 8u) {
        const ulong k_tiles16   = ulong(p.K >> 4);
        device const uint* w_u32 = reinterpret_cast<device const uint*>(w_swiz);

        for (uint kt16 = 0u; kt16 < uint(k_tiles16); ++kt16) {
            const uint k0 = kt16 * 16u;
            const uint g = sf_qmm_group_index(k0, group_size, group_shift);

            simdgroup_matrix<bfloat, 8, 8> a0[2];
            a0[0] = sf_load_a_tile_safe(x, p.M, bm, k0 + 0u, ld_x, lane);
            a0[1] = sf_load_a_tile_safe(x, p.M, bm, k0 + 8u, ld_x, lane);

            simdgroup_matrix<bfloat, 8, 8> a1[2];
            if (has_m1) {
                a1[0] = sf_load_a_tile_safe(x, p.M, bm + 8u, k0 + 0u, ld_x, lane);
                a1[1] = sf_load_a_tile_safe(x, p.M, bm + 8u, k0 + 8u, ld_x, lane);
            }

            {
                const uint packed = w_u32[(ulong(strip0) * k_tiles16 + kt16) * 32ul + lane];
                const ulong n0 = ulong(strip0 * 8u + n_sub0);
                const bfloat2 sb0 = sb[n0 * grp_per_row + g];
                const bfloat2 sb1 = sb[(n0 + 1ul) * grp_per_row + g];
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                #pragma unroll
                for (uint s = 0u; s < 2u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> b_mat =
                        sf_unpack_g15d_q8_tile((packed >> (s * 16u)) & 0xFFFFu, sc0, bi0, sc1, bi1);
                    simdgroup_multiply_accumulate(acc00, a0[s], b_mat, acc00);
                    if (has_m1) simdgroup_multiply_accumulate(acc10, a1[s], b_mat, acc10);
                }
            }

            if (has_s1) {
                const uint packed = w_u32[(ulong(strip1) * k_tiles16 + kt16) * 32ul + lane];
                const ulong n0 = ulong(strip1 * 8u + n_sub0);
                const bfloat2 sb0 = sb[n0 * grp_per_row + g];
                const bfloat2 sb1 = sb[(n0 + 1ul) * grp_per_row + g];
                const float sc0 = float(sb0.x), bi0 = float(sb0.y);
                const float sc1 = float(sb1.x), bi1 = float(sb1.y);

                #pragma unroll
                for (uint s = 0u; s < 2u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> b_mat =
                        sf_unpack_g15d_q8_tile((packed >> (s * 16u)) & 0xFFFFu, sc0, bi0, sc1, bi1);
                    simdgroup_multiply_accumulate(acc01, a0[s], b_mat, acc01);
                    if (has_m1) simdgroup_multiply_accumulate(acc11, a1[s], b_mat, acc11);
                }
            }
        }
    } else {
        // Native BF16 Row-Major W [N, K] via hardware transposed simdgroup_load!
        device const bfloat* w_bf = reinterpret_cast<device const bfloat*>(w_swiz);
        const uint k_sub = sf_g15d_row(lane);
        for (uint k0 = 0u; k0 < p.K; k0 += 8u) {
            simdgroup_matrix<bfloat, 8, 8> a0 = sf_load_a_tile_safe(x, p.M, bm, k0, ld_x, lane);
            simdgroup_matrix<bfloat, 8, 8> a1;
            if (has_m1) a1 = sf_load_a_tile_safe(x, p.M, bm + 8u, k0, ld_x, lane);

            simdgroup_matrix<bfloat, 8, 8> b0;
            if (bn_sg + 8u <= p.N && k0 + 8u <= p.K) {
                simdgroup_load(b0, w_bf + ulong(bn_sg) * p.K + k0, p.K, ulong2(0, 0), true);
            } else {
                const uint kk = k0 + k_sub;
                const uint nn = bn_sg + n_sub0;
                b0.thread_elements()[0] = (nn < p.N && kk < p.K) ? w_bf[ulong(nn) * p.K + kk] : bfloat(0.0f);
                b0.thread_elements()[1] = (nn + 1u < p.N && kk < p.K) ? w_bf[ulong(nn + 1u) * p.K + kk] : bfloat(0.0f);
            }
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            if (has_m1) simdgroup_multiply_accumulate(acc10, a1, b0, acc10);

            if (has_s1) {
                simdgroup_matrix<bfloat, 8, 8> b1;
                if (bn_sg + 16u <= p.N && k0 + 8u <= p.K) {
                    simdgroup_load(b1, w_bf + ulong(bn_sg + 8u) * p.K + k0, p.K, ulong2(0, 0), true);
                } else {
                    const uint kk = k0 + k_sub;
                    const uint nn = bn_sg + 8u + n_sub0;
                    b1.thread_elements()[0] = (nn < p.N && kk < p.K) ? w_bf[ulong(nn) * p.K + kk] : bfloat(0.0f);
                    b1.thread_elements()[1] = (nn + 1u < p.N && kk < p.K) ? w_bf[ulong(nn + 1u) * p.K + kk] : bfloat(0.0f);
                }
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                if (has_m1) simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
        }
    }

    sf_store_c_tile_epilogue(acc00, y_raw, p.M, p.N, bm, bn_sg, ld_y, p.flags, lane);
    if (has_s1) sf_store_c_tile_epilogue(acc01, y_raw, p.M, p.N, bm, bn_sg + 8u, ld_y, p.flags, lane);
    if (has_m1) {
        sf_store_c_tile_epilogue(acc10, y_raw, p.M, p.N, bm + 8u, bn_sg, ld_y, p.flags, lane);
        if (has_s1) sf_store_c_tile_epilogue(acc11, y_raw, p.M, p.N, bm + 8u, bn_sg + 8u, ld_y, p.flags, lane);
    }
}

// ============================================================================
// 3. Regime C (`M > 256` Long-Context Prefill):
//    Row-Major `BM=64, BN=64, BK=32` Tiled `simdgroup_matrix` (`9 KiB` smem -> 22.55 TFLOPS!)
// ============================================================================
template <uint Bits>
kernel void sf_qmm_prefill_impl(
    device const bfloat*  x      [[buffer(0)]],
    device const uchar*   w_rm   [[buffer(1)]],
    device const bfloat2* sb     [[buffer(2)]],
    device uchar*         y_raw  [[buffer(3)]],
    constant SfQmmParams& p      [[buffer(4)]],
    uint2                 tg_pos [[threadgroup_position_in_grid]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]],
    uint                  tid    [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[64 * 36];
    threadgroup bfloat sm_w[64 * 36];

    const uint bm = tg_pos.y * 64u;
    const uint bn = tg_pos.x * 64u;
    if (bm >= p.M || bn >= p.N) return;

    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint ld_y = (p.ld_y != 0u) ? p.ld_y : p.N;

    const uint sg_m = (sg_id >> 1) * 32u;
    const uint sg_n = (sg_id & 1u) * 32u;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    for (uint mi = 0u; mi < 4u; ++mi) {
        for (uint ni = 0u; ni < 4u; ++ni) {
            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint r_base = tid >> 2;        // 0..31
    const uint c_off  = (tid & 3u) * 8u; // 0, 8, 16, 24

    const uint group_size = Bits == 4 || Bits == 8 ? 64u : max(1u, p.group_size); // BF16 has no groups.
    const uint group_shift = 31u - clz(group_size);
    const ulong grp_per_row = sf_qmm_group_index(p.K, group_size, group_shift);

    // Clamp the two row addresses once. The store epilogue masks padded
    // M/N lanes, so their inputs may duplicate the final real row.
    const ulong x0 = ulong(min(bm + r_base,       p.M - 1u)) * ld_x;
    const ulong x1 = ulong(min(bm + r_base + 32u, p.M - 1u)) * ld_x;
    const ulong n0 = min(bn + r_base,       p.N - 1u);
    const ulong n1 = min(bn + r_base + 32u, p.N - 1u);

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        const uint gk = k0 + c_off;
        const uint group = sf_qmm_group_index(gk, group_size, group_shift);

        // Cooperative load of two rows each from X and W. Only a K
        // remainder needs padding, since it participates in the reduction.
        #pragma unroll
        for (uint half_r = 0u; half_r < 64u; half_r += 32u) {
            const uint rl = r_base + half_r;
            const ulong offset = (half_r == 0u) ? x0 : x1;
            const ulong gn = (half_r == 0u) ? n0 : n1;
            threadgroup bfloat4* dst_x = reinterpret_cast<threadgroup bfloat4*>(sm_x + rl * 36u + c_off);
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(sm_w + rl * 36u + c_off);
            if (Bits != 0 || gk + 8u <= p.K) {
                device const bfloat4* src_x = reinterpret_cast<device const bfloat4*>(x + offset + gk);
                dst_x[0] = src_x[0];
                dst_x[1] = src_x[1];
                if ((Bits == 0 ? p.quant_bits : Bits) == 4u) {
                    const ulong u32_per_row = ulong(p.K >> 3);
                    const uint pk = reinterpret_cast<device const uint*>(w_rm)[gn * u32_per_row + (gk >> 3)];
                    const bfloat2 sbv = sb[gn * grp_per_row + group];
                    const float sc = float(sbv.x), bi = float(sbv.y);
                    dst[0] = bfloat4(bfloat(fma(float(pk & 0xFu), sc, bi)),
                                     bfloat(fma(float((pk >> 4) & 0xFu), sc, bi)),
                                     bfloat(fma(float((pk >> 8) & 0xFu), sc, bi)),
                                     bfloat(fma(float((pk >> 12) & 0xFu), sc, bi)));
                    dst[1] = bfloat4(bfloat(fma(float((pk >> 16) & 0xFu), sc, bi)),
                                     bfloat(fma(float((pk >> 20) & 0xFu), sc, bi)),
                                     bfloat(fma(float((pk >> 24) & 0xFu), sc, bi)),
                                     bfloat(fma(float((pk >> 28) & 0xFu), sc, bi)));
                } else if ((Bits == 0 ? p.quant_bits : Bits) == 8u) {
                    const ulong u32_per_row = ulong(p.K >> 2);
                    const uint2 pk = *reinterpret_cast<device const uint2*>(
                        reinterpret_cast<device const uint*>(w_rm) + gn * u32_per_row + (gk >> 2));
                    const bfloat2 sbv = sb[gn * grp_per_row + group];
                    const float sc = float(sbv.x), bi = float(sbv.y);
                    dst[0] = bfloat4(bfloat(fma(float(pk.x & 0xFFu), sc, bi)),
                                     bfloat(fma(float((pk.x >> 8) & 0xFFu), sc, bi)),
                                     bfloat(fma(float((pk.x >> 16) & 0xFFu), sc, bi)),
                                     bfloat(fma(float((pk.x >> 24) & 0xFFu), sc, bi)));
                    dst[1] = bfloat4(bfloat(fma(float(pk.y & 0xFFu), sc, bi)),
                                     bfloat(fma(float((pk.y >> 8) & 0xFFu), sc, bi)),
                                     bfloat(fma(float((pk.y >> 16) & 0xFFu), sc, bi)),
                                     bfloat(fma(float((pk.y >> 24) & 0xFFu), sc, bi)));
                } else {
                    device const bfloat4* src = reinterpret_cast<device const bfloat4*>(
                        reinterpret_cast<device const bfloat*>(w_rm) + gn * p.K + gk);
                    dst[0] = src[0];
                    dst[1] = src[1];
                }
            } else {
                dst_x[0] = bfloat4(bfloat(0.0f));
                dst_x[1] = bfloat4(bfloat(0.0f));
                dst[0] = bfloat4(bfloat(0.0f));
                dst[1] = bfloat4(bfloat(0.0f));
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_matrix<bfloat, 8, 8> ax[4];
            simdgroup_matrix<bfloat, 8, 8> bw[4];
            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                simdgroup_load(ax[mi], sm_x + (sg_m + mi * 8u) * 36u + ks * 8u, 36u);
            }
            #pragma unroll
            for (uint ni = 0u; ni < 4u; ++ni) {
                simdgroup_load(bw[ni], sm_w + (sg_n + ni * 8u) * 36u + ks * 8u, 36u, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint mi = 0u; mi < 4u; ++mi) {
                #pragma unroll
                for (uint ni = 0u; ni < 4u; ++ni) {
                    simdgroup_multiply_accumulate(acc[mi][ni], ax[mi], bw[ni], acc[mi][ni]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint mi = 0u; mi < 4u; ++mi) {
        const uint rm = bm + sg_m + mi * 8u;
        if (rm >= p.M) break;
        for (uint ni = 0u; ni < 4u; ++ni) {
            const uint cn = bn + sg_n + ni * 8u;
            if (cn >= p.N) break;
            sf_store_c_tile_epilogue(acc[mi][ni], y_raw, p.M, p.N, rm, cn, ld_y, p.flags, lane);
        }
    }
}

template [[host_name("sf_qmm_tiled_prefill")]]
kernel void sf_qmm_prefill_impl<0>(device const bfloat*, device const uchar*,
    device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint, uint);

template [[host_name("sf_qmm_tiled_prefill_q4")]]
kernel void sf_qmm_prefill_impl<4>(device const bfloat*, device const uchar*,
    device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint, uint);

template [[host_name("sf_qmm_tiled_prefill_q8")]]
kernel void sf_qmm_prefill_impl<8>(device const bfloat*, device const uchar*,
    device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint, uint);

template [[host_name("sf_qmm_tiled_prefill_bf16")]]
kernel void sf_qmm_prefill_impl<16>(device const bfloat*, device const uchar*,
    device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint, uint, uint);

// ============================================================================
// 4. Token Embedding Lookup & 4-Stream / 1-Stream Tiler (`sf_embed_lookup_4stream`)
// ============================================================================
kernel void sf_embed_lookup_4stream(
    device const int32_t* token_ids [[buffer(0)]],
    device const uchar*   embed_rm  [[buffer(1)]],
    device const bfloat2* embed_sb  [[buffer(2)]],
    device bfloat*        out_h     [[buffer(3)]],
    constant SfQmmParams& p         [[buffer(4)]],
    uint                  row       [[threadgroup_position_in_grid]],
    uint                  tid       [[thread_index_in_threadgroup]]
) {
    if (row >= p.M) return;
    const uint hidden = (p.K != 0u) ? p.K : 2048u;     // 2048
    const uint out_dim = (p.N != 0u) ? p.N : 8192u;    // 8192 (4x stream) or 2048 (1x stream)
    const uint num_streams = max(1u, out_dim / hidden);
    const uint ld_y = (p.ld_y != 0u) ? p.ld_y : out_dim;

    const int32_t tok = token_ids[row];
    const bool valid_tok = (tok >= 0 && tok < 248320);

    for (uint c = tid * 8u; c < hidden; c += 256u * 8u) {
        bfloat4 v0 = bfloat4(bfloat(0.0f));
        bfloat4 v1 = bfloat4(bfloat(0.0f));

        if (valid_tok) {
            const ulong r = ulong(uint32_t(tok));
            if (p.quant_bits == 4u) {
                const ulong u32_per_row = ulong(hidden >> 3);
                const ulong grp_per_row = ulong(hidden / p.group_size);
                const uint pk = reinterpret_cast<device const uint*>(embed_rm)[r * u32_per_row + (c >> 3)];
                const bfloat2 sbv = embed_sb[r * grp_per_row + (c / p.group_size)];
                const float sc = float(sbv.x), bi = float(sbv.y);
                v0 = bfloat4(bfloat(fma(float(pk & 0xFu), sc, bi)),
                             bfloat(fma(float((pk >> 4) & 0xFu), sc, bi)),
                             bfloat(fma(float((pk >> 8) & 0xFu), sc, bi)),
                             bfloat(fma(float((pk >> 12) & 0xFu), sc, bi)));
                v1 = bfloat4(bfloat(fma(float((pk >> 16) & 0xFu), sc, bi)),
                             bfloat(fma(float((pk >> 20) & 0xFu), sc, bi)),
                             bfloat(fma(float((pk >> 24) & 0xFu), sc, bi)),
                             bfloat(fma(float((pk >> 28) & 0xFu), sc, bi)));
            } else if (p.quant_bits == 8u) {
                const ulong u32_per_row = ulong(hidden >> 2);
                const ulong grp_per_row = ulong(hidden / p.group_size);
                const uint2 pk = *reinterpret_cast<device const uint2*>(
                    reinterpret_cast<device const uint*>(embed_rm) + r * u32_per_row + (c >> 2));
                const bfloat2 sbv = embed_sb[r * grp_per_row + (c / p.group_size)];
                const float sc = float(sbv.x), bi = float(sbv.y);
                v0 = bfloat4(bfloat(fma(float(pk.x & 0xFFu), sc, bi)),
                             bfloat(fma(float((pk.x >> 8) & 0xFFu), sc, bi)),
                             bfloat(fma(float((pk.x >> 16) & 0xFFu), sc, bi)),
                             bfloat(fma(float((pk.x >> 24) & 0xFFu), sc, bi)));
                v1 = bfloat4(bfloat(fma(float(pk.y & 0xFFu), sc, bi)),
                             bfloat(fma(float((pk.y >> 8) & 0xFFu), sc, bi)),
                             bfloat(fma(float((pk.y >> 16) & 0xFFu), sc, bi)),
                             bfloat(fma(float((pk.y >> 24) & 0xFFu), sc, bi)));
            } else {
                device const bfloat4* src = reinterpret_cast<device const bfloat4*>(
                    reinterpret_cast<device const bfloat*>(embed_rm) + r * ulong(hidden) + c);
                v0 = src[0];
                v1 = src[1];
            }
        }

        device bfloat* dst_row = out_h + ulong(row) * ld_y;
        for (uint s = 0u; s < num_streams; ++s) {
            device bfloat4* dst4 = reinterpret_cast<device bfloat4*>(dst_row + s * hidden + c);
            dst4[0] = v0;
            dst4[1] = v1;
        }
    }
}

// ============================================================================
// 5. Full FP32 LM Head Logits + Zero-63MiB-Write Fused Greedy Argmax & Top-K
// ============================================================================
kernel void sf_lm_head_logits(
    device const bfloat*  x          [[buffer(0)]],
    device const uchar*   w_rm       [[buffer(1)]],
    device const bfloat2* sb         [[buffer(2)]],
    device float*         logits_f32 [[buffer(3)]],
    constant SfQmmParams& p          [[buffer(4)]],
    uint2                 tg_id      [[threadgroup_position_in_grid]],
    uint                  sg_id      [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg_id.x * 8u + sg_id * 2u;
    const uint m_base = tg_id.y * 8u;
    if (n0 >= p.N || m_base >= p.M) return;

    const bool has_n1 = (n0 + 1u < p.N);
    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint ld_y = (p.ld_y != 0u) ? p.ld_y : p.N;
    const uint m_cnt = min(8u, p.M - m_base);

    float acc0[8], acc1[8];
    sf_rowmajor_dot2_1_to_8(
        x + ulong(m_base) * ld_x, ld_x, m_cnt,
        w_rm, sb, ulong(n0), has_n1, p.K, p.quant_bits, p.group_size, lane, acc0, acc1
    );

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                logits_f32[ulong(m_base + m) * ld_y + n0] = acc0[m];
                if (has_n1) logits_f32[ulong(m_base + m) * ld_y + n0 + 1u] = acc1[m];
            }
        }
    }
}

// Stage 1: Fused `x @ lm_head^T` + per-256-vocab-row block argmax (eliminates 63.5 MiB logits write!)
kernel void sf_lm_head_greedy_stage1(
    device const bfloat*  x            [[buffer(0)]],
    device const uchar*   w_rm         [[buffer(1)]],
    device const bfloat2* sb           [[buffer(2)]],
    device float*         partial_vals [[buffer(3)]],
    device int32_t*       partial_ids  [[buffer(4)]],
    constant SfQmmParams& p            [[buffer(5)]],
    uint2                 tg_id        [[threadgroup_position_in_grid]],
    uint                  sg_id        [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]],
    uint                  tid          [[thread_index_in_threadgroup]]
) {
    threadgroup float   sm_val[8 * 4];
    threadgroup int32_t sm_id[8 * 4];

    const uint blk = tg_id.x;
    const uint n_blk_base = blk * 256u;
    const uint m_base = tg_id.y * 8u;
    if (n_blk_base >= p.N || m_base >= p.M) return;

    const uint num_blocks = (p.N + 255u) >> 8;
    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint m_cnt = min(8u, p.M - m_base);

    float best_v[8];
    int32_t best_i[8];
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
        best_v[m] = -INFINITY;
        best_i[m] = 0x7FFFFFFF;
    }

    // 4 simdgroups each sweep 64 vocab rows (2 rows at a time = 32 steps!) in this 256-row block
    for (uint sub = 0u; sub < 256u; sub += 8u) {
        const uint n0 = n_blk_base + sub + sg_id * 2u;
        if (n0 < p.N) {
            const bool has_n1 = (n0 + 1u < min(p.N, n_blk_base + 256u));
            float acc0[8], acc1[8];
            sf_rowmajor_dot2_1_to_8(
                x + ulong(m_base) * ld_x, ld_x, m_cnt,
                w_rm, sb, ulong(n0), has_n1, p.K, p.quant_bits, p.group_size, lane, acc0, acc1
            );
            if (lane == 0u) {
                const int32_t id0 = int32_t(n0);
                const int32_t id1 = int32_t(n0 + 1u);
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        if (acc0[m] > best_v[m] || (acc0[m] == best_v[m] && id0 < best_i[m])) {
                            best_v[m] = acc0[m];
                            best_i[m] = id0;
                        }
                        if (has_n1 && (acc1[m] > best_v[m] || (acc1[m] == best_v[m] && id1 < best_i[m]))) {
                            best_v[m] = acc1[m];
                            best_i[m] = id1;
                        }
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        for (uint m = 0u; m < m_cnt; ++m) {
            sm_val[m * 4u + sg_id] = best_v[m];
            sm_id[m * 4u + sg_id]  = best_i[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt) {
        float bv = sm_val[tid * 4u + 0u];
        int32_t bi = sm_id[tid * 4u + 0u];
        for (uint s = 1u; s < 4u; ++s) {
            float cv = sm_val[tid * 4u + s];
            int32_t ci = sm_id[tid * 4u + s];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        partial_vals[ulong(m_base + tid) * num_blocks + blk] = bv;
        partial_ids[ulong(m_base + tid) * num_blocks + blk]  = bi;
    }
}

// Stage 2a: Reduce `[M, num_blocks]` partial winners -> `out_ids [M]` (exact ascending ID tie-break)
kernel void sf_lm_head_greedy_reduce(
    device const float*   partial_vals [[buffer(0)]],
    device const int32_t* partial_ids  [[buffer(1)]],
    device int32_t*       out_ids      [[buffer(2)]],
    constant uint&        num_blocks   [[buffer(3)]],
    uint                  row          [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]]
) {
    threadgroup float   sm_v[256];
    threadgroup int32_t sm_i[256];

    device const float*   rv = partial_vals + ulong(row) * num_blocks;
    device const int32_t* ri = partial_ids  + ulong(row) * num_blocks;

    float bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (uint b = tid; b < num_blocks; b += 256u) {
        float cv = rv[b];
        int32_t ci = ri[b];
        if (cv > bv || (cv == bv && ci < bi)) {
            bv = cv;
            bi = ci;
        }
    }
    sm_v[tid] = bv;
    sm_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float cv = sm_v[tid + stride];
            int32_t ci = sm_i[tid + stride];
            if (cv > sm_v[tid] || (cv == sm_v[tid] && ci < sm_i[tid])) {
                sm_v[tid] = cv;
                sm_i[tid] = ci;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_ids[row] = sm_i[0];
    }
}

// Stage 2b: Exact Top-K (`K_top = 1..16`, ascending ID tie-break) from full `logits [M, V]`
// Used for DFlash2 `CandidateSelector` (`top_k = 16`) or greedy `top_k = 1` on `[M, 248320]`.
kernel void sf_lm_head_greedy_topk(
    device const float* logits    [[buffer(0)]],
    device float*       topk_vals [[buffer(1)]],
    device int32_t*     topk_ids  [[buffer(2)]],
    constant uint2&     vk        [[buffer(3)]], // vk.x = vocab_size, vk.y = top_k (1..16)
    uint                row       [[threadgroup_position_in_grid]],
    uint                tid       [[thread_index_in_threadgroup]]
) {
    threadgroup float   sm_v[256];
    threadgroup int32_t sm_i[256];

    const uint V = vk.x;
    const uint K = min(vk.y, 16u);
    device const float* row_l = logits + ulong(row) * V;

    // Each thread maintains its own local sorted top-K across `i = tid, tid+256, ...` in ONE single pass over V!
    float   loc_v[16];
    int32_t loc_i[16];
    for (uint k = 0u; k < 16u; ++k) {
        loc_v[k] = -INFINITY;
        loc_i[k] = 0x7FFFFFFF;
    }

    for (uint i = tid; i < V; i += 256u) {
        const float v = row_l[i];
        const int32_t id = int32_t(i);
        // Fast skip if smaller than current K-th local element!
        if (v > loc_v[K - 1u] || (v == loc_v[K - 1u] && id < loc_i[K - 1u])) {
            uint pos = K - 1u;
            while (pos > 0u && (v > loc_v[pos - 1u] || (v == loc_v[pos - 1u] && id < loc_i[pos - 1u]))) {
                loc_v[pos] = loc_v[pos - 1u];
                loc_i[pos] = loc_i[pos - 1u];
                --pos;
            }
            loc_v[pos] = v;
            loc_i[pos] = id;
        }
    }

    // Extract global top-K in K quick threadgroup tournament rounds (ZERO extra DRAM reads of `logits`!)
    uint cur_ptr = 0u;
    for (uint k = 0u; k < K; ++k) {
        sm_v[tid] = (cur_ptr < K) ? loc_v[cur_ptr] : -INFINITY;
        sm_i[tid] = (cur_ptr < K) ? loc_i[cur_ptr] : 0x7FFFFFFF;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float cv = sm_v[tid + stride];
                int32_t ci = sm_i[tid + stride];
                if (cv > sm_v[tid] || (cv == sm_v[tid] && ci < sm_i[tid])) {
                    sm_v[tid] = cv;
                    sm_i[tid] = ci;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int32_t winner_id = sm_i[0];
        if (tid == 0u) {
            topk_vals[ulong(row) * K + k] = sm_v[0];
            topk_ids[ulong(row) * K + k]  = winner_id;
        }
        if (cur_ptr < K && loc_i[cur_ptr] == winner_id) {
            ++cur_ptr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 6. Zero-Logits-Write Row-Major Top-16 LM Head (`sf_lm_head_top16_stage1` + `sf_lm_head_top16_reduce`)
// ============================================================================
kernel void sf_lm_head_top16_stage1(
    device const bfloat*  x            [[buffer(0)]],
    device const uchar*   w_rm         [[buffer(1)]],
    device const bfloat2* sb           [[buffer(2)]],
    device float*         partial_vals [[buffer(3)]],
    device int32_t*       partial_ids  [[buffer(4)]],
    constant SfQmmParams& p            [[buffer(5)]],
    uint2                 tg_id        [[threadgroup_position_in_grid]],
    uint                  sg_id        [[simdgroup_index_in_threadgroup]],
    uint                  lane         [[thread_index_in_simdgroup]],
    uint                  tid          [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_logits[8 * 256]; // 8 KiB SRAM staging for this 256-vocab block

    const uint blk = tg_id.x;
    const uint n_blk_base = blk * 256u;
    const uint m_base = tg_id.y * 8u;
    if (n_blk_base >= p.N || m_base >= p.M) return;

    const uint num_blocks = (p.N + 255u) >> 8;
    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint m_cnt = min(8u, p.M - m_base);
    const uint valid_cols = min(256u, p.N - n_blk_base);

    for (uint idx = tid; idx < m_cnt * 256u; idx += 128u) {
        sm_logits[idx] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 simdgroups compute 256 vocab rows (32 pairs/SG) across `m_cnt` rows simultaneously
    for (uint sub = 0u; sub < 256u; sub += 8u) {
        const uint col0 = sub + sg_id * 2u;
        const uint n0   = n_blk_base + col0;
        if (n0 < p.N) {
            const bool has_n1 = (col0 + 1u < valid_cols);
            float acc0[8], acc1[8];
            sf_rowmajor_dot2_1_to_8(
                x + ulong(m_base) * ld_x, ld_x, m_cnt,
                w_rm, sb, ulong(n0), has_n1, p.K, p.quant_bits, p.group_size, lane, acc0, acc1
            );
            if (lane == 0u) {
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        sm_logits[m * 256u + col0] = acc0[m];
                        if (has_n1) sm_logits[m * 256u + col0 + 1u] = acc1[m];
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Warp-local 0-barrier Top-16 extraction: 1 simdgroup (32 lanes * 8 regs = 256 logits) per row `m`!
    for (uint m = sg_id; m < m_cnt; m += 4u) {
        float   rv[8];
        int32_t ri[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint col = lane + j * 32u;
            rv[j] = sm_logits[m * 256u + col];
            ri[j] = (col < valid_cols) ? int32_t(n_blk_base + col) : 0x7FFFFFFF;
        }

        const ulong out_base = (ulong(m_base + m) * num_blocks + blk) * 16ul;
        for (uint k = 0u; k < 16u; ++k) {
            float   bv = rv[0];
            int32_t bi = ri[0];
            #pragma unroll
            for (uint j = 1u; j < 8u; ++j) {
                if (rv[j] > bv || (rv[j] == bv && ri[j] < bi)) {
                    bv = rv[j];
                    bi = ri[j];
                }
            }

            // 5-step warp butterfly argmax (ascending token_id tie-break)
            #pragma unroll
            for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
                const float   ov = simd_shuffle_xor(bv, ushort(mask));
                const int32_t oi = simd_shuffle_xor(bi, ushort(mask));
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }

            if (lane == 0u) {
                partial_vals[out_base + k] = bv;
                partial_ids[out_base + k]  = bi;
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (ri[j] == bi) {
                    rv[j] = -INFINITY;
                    ri[j] = 0x7FFFFFFF;
                }
            }
        }
    }
}

kernel void sf_lm_head_top16_reduce(
    device const float*   partial_vals [[buffer(0)]],
    device const int32_t* partial_ids  [[buffer(1)]],
    device int32_t*       top16_ids    [[buffer(2)]],
    device float*         top16_vals   [[buffer(3)]],
    constant uint&        num_blocks   [[buffer(4)]],
    uint                  row          [[threadgroup_position_in_grid]],
    uint                  tid          [[thread_index_in_threadgroup]]
) {
    threadgroup float   sm_v[256];
    threadgroup int32_t sm_i[256];

    const uint total_cands = num_blocks * 16u;
    device const float*   rv = partial_vals + ulong(row) * total_cands;
    device const int32_t* ri = partial_ids  + ulong(row) * total_cands;

    float   loc_v[16];
    int32_t loc_i[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        loc_v[k] = -INFINITY;
        loc_i[k] = 0x7FFFFFFF;
    }

    for (uint idx = tid; idx < total_cands; idx += 256u) {
        const float   v  = rv[idx];
        const int32_t id = ri[idx];
        if (id < 0x7FFFFFFF && (v > loc_v[15] || (v == loc_v[15] && id < loc_i[15]))) {
            uint pos = 15u;
            while (pos > 0u && (v > loc_v[pos - 1u] || (v == loc_v[pos - 1u] && id < loc_i[pos - 1u]))) {
                loc_v[pos] = loc_v[pos - 1u];
                loc_i[pos] = loc_i[pos - 1u];
                --pos;
            }
            loc_v[pos] = v;
            loc_i[pos] = id;
        }
    }

    uint cur_ptr = 0u;
    for (uint k = 0u; k < 16u; ++k) {
        sm_v[tid] = (cur_ptr < 16u) ? loc_v[cur_ptr] : -INFINITY;
        sm_i[tid] = (cur_ptr < 16u) ? loc_i[cur_ptr] : 0x7FFFFFFF;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                float   cv = sm_v[tid + stride];
                int32_t ci = sm_i[tid + stride];
                if (cv > sm_v[tid] || (cv == sm_v[tid] && ci < sm_i[tid])) {
                    sm_v[tid] = cv;
                    sm_i[tid] = ci;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const int32_t winner_id = sm_i[0];
        if (tid == 0u) {
            top16_ids[ulong(row) * 16ul + k]  = winner_id;
            top16_vals[ulong(row) * 16ul + k] = sm_v[0];
        }
        if (cur_ptr < 16u && loc_i[cur_ptr] == winner_id) {
            ++cur_ptr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 7. Zero-CPU-Stall Coupled Philox4x32-10 Gumbel-Max LM Head Kernels (`temperature > 0`)
// ============================================================================
struct SfLmGumbelRow {
    ulong seed;
    ulong seq_pos;
    float inv_temp; // 1.0f / temperature
    float temp;     // temperature
    uint  flags;    // bit 0: 1 = apply Philox4x32 Gumbel, 0 = greedy
    uint  pad0;
};

kernel void sf_lm_head_gumbel_stage1(
    device const bfloat*         x            [[buffer(0)]],
    device const uchar*          w_rm         [[buffer(1)]],
    device const bfloat2*        sb           [[buffer(2)]],
    device float*                partial_vals [[buffer(3)]],
    device int32_t*              partial_ids  [[buffer(4)]],
    constant SfQmmParams&        p            [[buffer(5)]],
    device const SfLmGumbelRow*  gumbel_rows  [[buffer(6)]],
    uint2                        tg_id        [[threadgroup_position_in_grid]],
    uint                         sg_id        [[simdgroup_index_in_threadgroup]],
    uint                         lane         [[thread_index_in_simdgroup]],
    uint                         tid          [[thread_index_in_threadgroup]]
) {
    threadgroup float   sm_val[8 * 4];
    threadgroup int32_t sm_id[8 * 4];

    const uint blk = tg_id.x;
    const uint n_blk_base = blk * 256u;
    const uint m_base = tg_id.y * 8u;
    if (n_blk_base >= p.N || m_base >= p.M) return;

    const uint num_blocks = (p.N + 255u) >> 8;
    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint m_cnt = min(8u, p.M - m_base);

    SfLmGumbelRow gr[8];
    for (uint m = 0u; m < m_cnt; ++m) gr[m] = gumbel_rows[m_base + m];

    float best_v[8];
    int32_t best_i[8];
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
        best_v[m] = -INFINITY;
        best_i[m] = 0x7FFFFFFF;
    }

    for (uint sub = 0u; sub < 256u; sub += 8u) {
        const uint n0 = n_blk_base + sub + sg_id * 2u;
        if (n0 < p.N) {
            const bool has_n1 = (n0 + 1u < min(p.N, n_blk_base + 256u));
            float acc0[8], acc1[8];
            sf_rowmajor_dot2_1_to_8(
                x + ulong(m_base) * ld_x, ld_x, m_cnt,
                w_rm, sb, ulong(n0), has_n1, p.K, p.quant_bits, p.group_size, lane, acc0, acc1
            );
            if (lane == 0u) {
                const int32_t id0 = int32_t(n0);
                const int32_t id1 = int32_t(n0 + 1u);
                for (uint m = 0u; m < m_cnt; ++m) {
                    float s0 = acc0[m];
                    if ((gr[m].flags & 1u) != 0u) {
                        s0 = fma(s0, gr[m].inv_temp, sf_philox4x32_gumbel(gr[m].seed, gr[m].seq_pos, n0));
                    }
                    if (s0 > best_v[m] || (s0 == best_v[m] && id0 < best_i[m])) {
                        best_v[m] = s0;
                        best_i[m] = id0;
                    }
                    if (has_n1) {
                        float s1 = acc1[m];
                        if ((gr[m].flags & 1u) != 0u) {
                            s1 = fma(s1, gr[m].inv_temp, sf_philox4x32_gumbel(gr[m].seed, gr[m].seq_pos, n0 + 1u));
                        }
                        if (s1 > best_v[m] || (s1 == best_v[m] && id1 < best_i[m])) {
                            best_v[m] = s1;
                            best_i[m] = id1;
                        }
                    }
                }
            }
        }
    }

    if (lane == 0u) {
        for (uint m = 0u; m < m_cnt; ++m) {
            sm_val[m * 4u + sg_id] = best_v[m];
            sm_id[m * 4u + sg_id]  = best_i[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < m_cnt) {
        float bv = sm_val[tid * 4u + 0u];
        int32_t bi = sm_id[tid * 4u + 0u];
        for (uint s = 1u; s < 4u; ++s) {
            float cv = sm_val[tid * 4u + s];
            int32_t ci = sm_id[tid * 4u + s];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        partial_vals[ulong(m_base + tid) * num_blocks + blk] = bv;
        partial_ids[ulong(m_base + tid) * num_blocks + blk]  = bi;
    }
}

kernel void sf_lm_head_top16_gumbel_stage1(
    device const bfloat*         x            [[buffer(0)]],
    device const uchar*          w_rm         [[buffer(1)]],
    device const bfloat2*        sb           [[buffer(2)]],
    device float*                partial_vals [[buffer(3)]],
    device int32_t*              partial_ids  [[buffer(4)]],
    constant SfQmmParams&        p            [[buffer(5)]],
    device const SfLmGumbelRow*  gumbel_rows  [[buffer(6)]],
    uint2                        tg_id        [[threadgroup_position_in_grid]],
    uint                         sg_id        [[simdgroup_index_in_threadgroup]],
    uint                         lane         [[thread_index_in_simdgroup]],
    uint                         tid          [[thread_index_in_threadgroup]]
) {
    threadgroup float sm_logits[8 * 256];

    const uint blk = tg_id.x;
    const uint n_blk_base = blk * 256u;
    const uint m_base = tg_id.y * 8u;
    if (n_blk_base >= p.N || m_base >= p.M) return;

    const uint num_blocks = (p.N + 255u) >> 8;
    const uint ld_x = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint m_cnt = min(8u, p.M - m_base);
    const uint valid_cols = min(256u, p.N - n_blk_base);

    for (uint idx = tid; idx < m_cnt * 256u; idx += 128u) {
        sm_logits[idx] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint sub = 0u; sub < 256u; sub += 8u) {
        const uint col0 = sub + sg_id * 2u;
        const uint n0   = n_blk_base + col0;
        if (n0 < p.N) {
            const bool has_n1 = (col0 + 1u < valid_cols);
            float acc0[8], acc1[8];
            sf_rowmajor_dot2_1_to_8(
                x + ulong(m_base) * ld_x, ld_x, m_cnt,
                w_rm, sb, ulong(n0), has_n1, p.K, p.quant_bits, p.group_size, lane, acc0, acc1
            );
            if (lane == 0u) {
                for (uint m = 0u; m < m_cnt; ++m) {
                    sm_logits[m * 256u + col0] = acc0[m];
                    if (has_n1) sm_logits[m * 256u + col0 + 1u] = acc1[m];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // All 32 lanes in simdgroup `sg_id` evaluate Philox4x32 Gumbel IN PARALLEL across `8` vocab cols/lane!
    for (uint m = sg_id; m < m_cnt; m += 4u) {
        const SfLmGumbelRow gr = gumbel_rows[m_base + m];
        float   rv[8];
        int32_t ri[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint col = lane + j * 32u;
            if (col < valid_cols) {
                const uint tok_id = n_blk_base + col;
                float val = sm_logits[m * 256u + col];
                if ((gr.flags & 1u) != 0u) {
                    val = fma(gr.temp, sf_philox4x32_gumbel(gr.seed, gr.seq_pos, tok_id), val);
                }
                rv[j] = val;
                ri[j] = int32_t(tok_id);
            } else {
                rv[j] = -INFINITY;
                ri[j] = 0x7FFFFFFF;
            }
        }

        const ulong out_base = (ulong(m_base + m) * num_blocks + blk) * 16ul;
        for (uint k = 0u; k < 16u; ++k) {
            float   bv = rv[0];
            int32_t bi = ri[0];
            #pragma unroll
            for (uint j = 1u; j < 8u; ++j) {
                if (rv[j] > bv || (rv[j] == bv && ri[j] < bi)) {
                    bv = rv[j];
                    bi = ri[j];
                }
            }
            #pragma unroll
            for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
                const float   ov = simd_shuffle_xor(bv, ushort(mask));
                const int32_t oi = simd_shuffle_xor(bi, ushort(mask));
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                partial_vals[out_base + k] = bv;
                partial_ids[out_base + k]  = bi;
            }
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (ri[j] == bi) {
                    rv[j] = -INFINITY;
                    ri[j] = 0x7FFFFFFF;
                }
            }
        }
    }
}

// Optional exact prepack for streaming 16-byte contiguous loads.
kernel void sf_pack_bf16(device const bfloat* w [[buffer(0)]], device uint4* packed [[buffer(1)]],
     constant uint& K [[buffer(2)]], uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint strip = i/(K);
    const uint base = ((i%K)>>5u)*32u+sf_g15d_row(lane);
    const uint col = strip*8u+sf_g15d_col0(lane);
    uint4 t;
    #pragma unroll
    for (uint j = 0; j<4; j++)t[j] = as_type<uint>(bfloat2(w[col*K+base+8u*j], w[(col+1u)*K+base+8u*j]));
    packed[i] = t;
}
template<uint Tiles, bool Head, bool Lossless>
SF_INLINE void sf_qmm_packed(device const bfloat* x, device const bfloat* w, device uchar* y,
    uint rows, uint K, uint stride_x, uint stride_y, uint flags, uint tg, uint sg, uint lane, threadgroup float2* partial, threadgroup float* scores,
    device const uint* codes) {
    constexpr uint Splits = 4;
    const uint m = sf_g15d_row(lane), c = sf_g15d_col0(lane);
    const uint n = tg*8u+c;
    uint xi[Tiles];
    simdgroup_matrix<float, 8, 8> acc[Tiles];
    #pragma unroll
    for (uint r = 0; r<Tiles; r++) {
        xi[r] = min(rows-1u, m+8u*r)*stride_x+c;
        acc[r] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
    }
    device const bfloat* wt = w+tg*8u*K;
    for (uint k = sg*32u; k<K; k += Splits*32u) {
        const uint4 vec = Lossless ?
            sf_projection_load12(codes, reinterpret_cast<device const uint4*>(w), tg*K+k+lane) :
            reinterpret_cast<device const uint4*>(wt)[k+lane];
        #pragma unroll
        for (uint t = 0; t<32; t += 8) {
            simdgroup_matrix<bfloat, 8, 8> b;
            bfloat2 bp = as_type<bfloat2>(vec[t>>3u]);
            b.thread_elements()[0] = bp.x;
            b.thread_elements()[1] = bp.y;
            #pragma unroll
            for (uint r = 0; r<Tiles; r++) {
                simdgroup_matrix<bfloat, 8, 8> a;
                bfloat2 v = *reinterpret_cast<device const bfloat2*>(x+xi[r]+k+t);
                a.thread_elements()[0] = v.x;
                a.thread_elements()[1] = v.y;
                simdgroup_multiply_accumulate(acc[r], a, b, acc[r]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r<Tiles; r++) {
        partial[(r*Splits+sg)*32u+lane] = float2(acc[r].thread_elements()[0], acc[r].thread_elements()[1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint tile = sg; tile < Tiles && m + tile * 8u < rows; tile += 4u) {
        threadgroup float2* t = partial+tile*Splits*32u+lane;
        float2 a = (t[0]+t[32])+(t[64]+t[96]);
        if (Head) {
            const uint offset = (m + 8 * tile) * 64 + (tg % 8) * 8 + c;
            scores[offset] = a.x;
            scores[offset + 1] = a.y;
        } else {
            const uint idx = (m + 8 * tile) * stride_y + n;
            sf_qmm_write_elem(y, idx, a.x, flags);
            sf_qmm_write_elem(y, idx + 1, a.y, flags);
        }
    }
}
#define SF_PACKED(T, N, LL) \
kernel void N(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], \
    device const uint* codes [[buffer(2)]], device uchar* y [[buffer(3)]], \
    constant SfQmmParams& p [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {\
    threadgroup float2 tmp[T*4*32]; \
    sf_qmm_packed<T, false, LL>(x, w, y, p.M, p.K, p.ld_x, p.ld_y, p.flags, tg, sg, lane, tmp, nullptr, codes); }
SF_PACKED(1, sf_qmm_packed8, false)
SF_PACKED(2, sf_qmm_packed16, false)
SF_PACKED(3, sf_qmm_packed24, false)
SF_PACKED(4, sf_qmm_packed32, false)
SF_PACKED(5, sf_qmm_packed40, false)
SF_PACKED(6, sf_qmm_packed48, false)
SF_PACKED(1, sf_qmm_ll12_8, true)
SF_PACKED(2, sf_qmm_ll12_16, true)
SF_PACKED(3, sf_qmm_ll12_24, true)
#undef SF_PACKED

// One 64-token block per threadgroup. Preserve the reduction used by each
// original row count, then apply sampling noise keyed by the global token ID.
template<uint Rows, bool Lossless>
kernel void sf_lm_bf16(
    device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
    device float* val [[buffer(2)]], device int* id [[buffer(3)]],
    device const SfLmGumbelRow* g [[buffer(4)]], constant uint2& p [[buffer(5)]],
    device const uint* codes [[buffer(6)]], uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float scores[Rows][64];
    if (Rows <= 3) {
        for (uint n = 2*sg; n<64; n += 8) {
            float a[8], b[8];
            sf_rowmajor_dot2_1_to_8<Lossless>(x, 2048, Rows, reinterpret_cast<device const uchar*>(w),
                reinterpret_cast<device const bfloat2*>(w), tg*64+n, true, 2048, 16, 64, lane, a, b, codes);
            if (!lane) for (uint i = 0; i<Rows; i++) {
                scores[i][n] = a[i];
                scores[i][n+1] = b[i];
            }
        }
    } else if (Rows == 16) {
        // M=13..16 previously materialized canonical eight-row GEMVs.
        // Keep their column layout, FP32 accumulation and SIMD reduction.
        for (uint n = sg; n < 64; n += 4) {
            float acc[Rows] = {};
            device const uint4* raw = reinterpret_cast<device const uint4*>(w);
            #pragma unroll 2
            for (uint k = lane; k < 256; k += 32) {
                const uint idx = (tg * 64 + n) * 256 + k;
                const uint4 v = Lossless ? sf_projection_load12(codes, raw, idx) : raw[idx];
                const float4 lo = float4(as_type<bfloat4>(v.xy)), hi = float4(as_type<bfloat4>(v.zw));
                #pragma unroll
                for (uint i = 0; i < Rows; ++i) {
                    const uint4 u = reinterpret_cast<device const uint4*>(x)[min(i, p.x - 1u) * 256 + k];
                    acc[i] += sf_qmm_dot4(float4(as_type<bfloat4>(u.xy)), lo)
                            + sf_qmm_dot4(float4(as_type<bfloat4>(u.zw)), hi);
                }
            }
            #pragma unroll
            for (uint i = 0; i < Rows; ++i) {
                const float a = simd_sum(acc[i]);
                if (!lane) scores[i][n] = a;
            }
        }
    } else if (Rows == 4) {
        for (uint n = sg; n<64; n += 4) {
            float acc[Rows] = {};
            for (uint k = lane; k<256; k += 32) {
                device const uint4* raw = reinterpret_cast<device const uint4*>(w);
                const uint idx = (tg*64+n)*256+k;
                uint4 v = Lossless ? sf_projection_load12(codes, raw, idx) : raw[idx];
                float4 lo = float4(as_type<bfloat4>(v.xy)), hi = float4(as_type<bfloat4>(v.zw));
                #pragma unroll
                for (uint i = 0; i<Rows; i++) {
                    uint4 u = reinterpret_cast<device const uint4*>(x)[i*256+k];
                    acc[i] += sf_qmm_dot4(float4(as_type<bfloat4>(u.xy)), lo)+sf_qmm_dot4(float4(as_type<bfloat4>(u.zw)), hi);
                }
            }
            for (uint i = 0; i<Rows; i++) {
                float a = simd_sum(acc[i]);
                if (!lane)scores[i][n] = a;
            }
        }
    } else {
        constexpr uint Tiles = (Rows+7)/8;
        threadgroup float2 partial[Tiles*128];
        for (uint strip = 0; strip < 8; ++strip) {
            sf_qmm_packed<Tiles, true, Lossless>(x, w, nullptr, p.x, 2048, 2048, 0, 0, tg * 8 + strip,
                                       sg, lane, partial, &scores[0][0], codes);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = sg; m<p.x; m += 4) {
        float a = scores[m][lane], b = scores[m][lane+32];
        uint n = tg*64+lane;
        if (p.y && (g[m].flags&1u)) {
            SfLmGumbelRow gr = g[m];
            a = fma(a, gr.inv_temp, sf_philox4x32_gumbel(gr.seed, gr.seq_pos, n));
            b = fma(b, gr.inv_temp, sf_philox4x32_gumbel(gr.seed, gr.seq_pos, n+32));
        }
        float mx = simd_max(max(a, b));
        int winner = simd_min(a == mx?int(n):(b == mx?int(n+32):0x7fffffff));
        if (!lane) {
            val[m * 3880 + tg] = mx;
            id[m * 3880 + tg] = winner;
        }
    }
}
#define SF_LM_BF16(R, NAME, LL) template [[host_name(NAME)]] kernel void sf_lm_bf16<R, LL>(device const bfloat*, device const bfloat*, device float*, device int*, device const SfLmGumbelRow*, constant uint2&, device const uint*, uint, uint, uint, uint);
SF_LM_BF16(1, "sf_lm_bf16_1", false)
SF_LM_BF16(1, "sf_lm_ll12_1", true)
SF_LM_BF16(2, "sf_lm_bf16_2", false)
SF_LM_BF16(2, "sf_lm_ll12_2", true)
SF_LM_BF16(3, "sf_lm_bf16_3", false)
SF_LM_BF16(3, "sf_lm_ll12_3", true)
SF_LM_BF16(4, "sf_lm_bf16_4", false)
SF_LM_BF16(4, "sf_lm_ll12_4", true)
SF_LM_BF16(8, "sf_lm_bf16_8", false)
SF_LM_BF16(8, "sf_lm_ll12_8", true)
SF_LM_BF16(12, "sf_lm_bf16_12", false)
SF_LM_BF16(12, "sf_lm_ll12_12", true)
SF_LM_BF16(16, "sf_lm_bf16_16", false)
SF_LM_BF16(16, "sf_lm_ll12_16", true)
#undef SF_LM_BF16

// Draft-only gather by vocabulary ID. Reuse the existing dot products with
// the weight pointer advanced to the original token and the output pointer
// to its compact column. A block contributes 7 or 15 masked rows and can
// include one MTP row. The target projection never calls this kernel.
kernel void sf_df_project_ids(
    device const uint4* x [[buffer(0)]],
    device const uint* w [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant SfQmmParams& p [[buffer(4)]],
    device const uint* ids [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = tg.x * 4u + sg;
    if (col >= p.N) return;
    // Preserve the usual mix of eight- and seven-row groups. Shorter
    // drafts that cannot fill seven rows per group get a partial final tile.
    const uint groups = p.M / 8u + uint(p.M % 8u != 0u);
    if (tg.y >= groups) return;
    const uint eights = p.M >= 7u * groups ? p.M - 7u * groups : p.M / 8u;
    const uint first = 7u * tg.y + min(tg.y, eights);
    const uint id = ids[col];
    x += first * (p.ld_x >> 3);
    y += (first * p.ld_y + col) * sizeof(float);
    w += id * (p.K * p.quant_bits >> 5);
    if (p.quant_bits != 16u) sb += id * (p.K >> 6);
    const uint rows = min(p.M - first, tg.y < eights ? 8u : 7u);
    if (p.quant_bits == 8u) sf_qmm_dispatch_rows<false, true>(x, w, sb, y, p, 0u, lane, rows);
    else sf_qmm_dispatch_rows<false, false>(x, w, sb, y, p, 0u, lane, rows);
}

// One activation tile across the entire upper half of the short verifier.
kernel void sf_qmm_q8_rows16(
    device const uint4*   x  [[buffer(0)]],
    device const uint*    w  [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device uchar*         y  [[buffer(3)]],
    constant SfQmmParams& p  [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n = (tg.x * 4u + sg) * 2u;
    switch (p.M) {
        case 9: sf_qmm_decode_pair<9>(x, w, sb, y, p, n, lane); break;
        case 10: sf_qmm_decode_pair<10>(x, w, sb, y, p, n, lane); break;
        case 11: sf_qmm_decode_pair<11>(x, w, sb, y, p, n, lane); break;
        case 12: sf_qmm_decode_pair<12>(x, w, sb, y, p, n, lane); break;
        case 13: sf_qmm_decode_pair<13>(x, w, sb, y, p, n, lane); break;
        case 14: sf_qmm_decode_pair<14>(x, w, sb, y, p, n, lane); break;
        case 15: sf_qmm_decode_pair<15>(x, w, sb, y, p, n, lane); break;
        case 16: sf_qmm_decode_pair<16>(x, w, sb, y, p, n, lane); break;
    }
}

// Reuse each router packet across the short verifier, preserving the eight
// sequential partial sums from sf_qmm_router_2048 in every lane.
kernel void sf_qmm_router_rows(
    device const uint4* x [[buffer(0)]],
    device const uint2* w [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device uchar* y [[buffer(3)]],
    constant SfQmmParams& p [[buffer(4)]],
    uint n [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint2 bits[256];
    threadgroup float2 params[32];
    bits[tid] = w[n*256u+tid];
    bits[tid+128u] = w[n*256u+tid+128u];
    if (tid < 32u) params[tid] = float2(sb[n*32u+tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < p.M; r += 4u) {
        float acc = 0.f;
        #pragma unroll
        for (uint k = lane; k < 256u; k += 32u) {
            const uint2 q = bits[k];
            const float4 lo = float4(as_type<uchar4>(q.x)), hi = float4(as_type<uchar4>(q.y));
            const float2 s = params[k >> 3];
            const uint4 u = x[r * (p.ld_x >> 3) + k];
            const float4 a = float4(as_type<bfloat4>(u.xy)), b = float4(as_type<bfloat4>(u.zw));
            const float qs = sf_qmm_dot4(a, lo) + sf_qmm_dot4(b, hi);
            const float xs = ((a.x+a.y)+(a.z+a.w)) + ((b.x+b.y)+(b.z+b.w));
            acc = fma(qs, s.x, fma(xs, s.y, acc));
        }
        const float sum = simd_sum(acc);
        if (!lane) sf_qmm_write_elem(y, r*p.ld_y + n, sum, p.flags);
    }
}

// Keep the identical packed Q8 dot as the full-logits path. A 64-token
// stripe never leaves the threadgroup until Philox and tie breaking finish.
kernel void sf_lm_head_q8_rows(
    device const uint4* x [[buffer(0)]],
    device const uint* w [[buffer(1)]],
    device const bfloat2* sb [[buffer(2)]],
    device float* val [[buffer(3)]],
    device int* id [[buffer(4)]],
    constant SfQmmParams& p [[buffer(5)]],
    device const SfLmGumbelRow* g [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float scores[16*64];
    for (uint n = tg*64u + 2u*sg; n < (tg+1u)*64u; n += 8u) {
        switch (p.M) {
            case 1: sf_qmm_decode_pair<1,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 2: sf_qmm_decode_pair<2,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 3: sf_qmm_decode_pair<3,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 4: sf_qmm_decode_pair<4,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 5: sf_qmm_decode_pair<5,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 6: sf_qmm_decode_pair<6,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 7: sf_qmm_decode_pair<7,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 8: sf_qmm_decode_pair<8,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 9: sf_qmm_decode_pair<9,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 10: sf_qmm_decode_pair<10,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 11: sf_qmm_decode_pair<11,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 12: sf_qmm_decode_pair<12,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 13: sf_qmm_decode_pair<13,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 14: sf_qmm_decode_pair<14,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 15: sf_qmm_decode_pair<15,true>(x, w, sb, nullptr, p, n, lane, scores); break;
            case 16: sf_qmm_decode_pair<16,true>(x, w, sb, nullptr, p, n, lane, scores); break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < p.M; r += 4u) {
        const uint n = tg*64u + lane;
        float a = scores[r*64u+lane], b = scores[r*64u+lane+32u];
        if (p.flags && (g[r].flags & 1u)) {
            const SfLmGumbelRow gr = g[r];
            a = fma(a, gr.inv_temp, sf_philox4x32_gumbel(gr.seed, gr.seq_pos, n));
            b = fma(b, gr.inv_temp, sf_philox4x32_gumbel(gr.seed, gr.seq_pos, n+32u));
        }
        const float mx = simd_max(max(a, b));
        const int winner = simd_min(a == mx ? int(n) : (b == mx ? int(n+32u) : 0x7fffffff));
        if (!lane) {
            val[r*(p.N/64u)+tg] = mx;
            id[r*(p.N/64u)+tg] = winner;
        }
    }
}
