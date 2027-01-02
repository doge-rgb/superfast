// ============================================================================
// src/sf_runtime.mm — Single-CommandBuffer 40-Layer Qwen4-35B-A3B + Layer-1 PLE
//                     + Zero-Sync MoE + Paged QSA + GatedDeltaNet + MTP +
//                     5-Layer DFlash2 Block Runtime Orchestrator
// ============================================================================

#include "sf_runtime.h"
#include "sf_mtp_companion.h"
#ifdef SF_VERIFY_PROBE
#include "bench/m5_verify_trace.hpp"
#endif

#include <arm_neon.h>
#include <mach/mach.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sf {

namespace {

constexpr uint32_t kQmmFlagOutF32 = 0x4u;

struct SfHcWeightMetaHost {
    uint32_t down_bits;
    uint32_t down_gs;
    uint32_t up_bits;
    uint32_t up_gs;
};
static_assert(sizeof(SfHcWeightMetaHost) == 16, "SfHcWeightMetaHost ABI");

struct SfSharedExpertParamsHost {
    uint32_t M;
    uint32_t hidden_size;
    uint32_t inter_size;
    uint32_t scalar_bits;
    uint32_t scalar_gs;
    uint32_t mlp_bits;
    uint32_t mlp_gs;
    uint32_t top_k_routed;
};
static_assert(sizeof(SfSharedExpertParamsHost) == 32, "SfSharedExpertParamsHost ABI");

struct SfLmGumbelRowHost {
    uint64_t seed;
    uint64_t seq_pos;
    float    inv_temp;
    float    temp;
    uint32_t flags; // bit 0: 1 = coupled Philox4x32 Gumbel, 0 = greedy
    uint32_t mtp_quarters; // draft-only mixture weight, in quarters
};
static_assert(sizeof(SfLmGumbelRowHost) == 32, "SfLmGumbelRowHost ABI");

inline bool needs_filtered_cpu_sampling(const sf::spec::SampleParams& sp) noexcept {
    if (!std::isfinite(sp.temperature) || sp.temperature <= 0.0f) return false;
    return (sp.top_p > 0.0f && sp.top_p < 1.0f) ||
           (sp.top_k > 0 && sp.top_k < sf::kVocabSize);
}

// Runtime helpers, including high-M Hyper-Connection and shared expert epilogues.
static const char* kRuntimeHelperMsl = R"MSL(
// Exact BF16-faithful HC low-rank down + optional stream-inject epilogue (`M > 16`)
kernel void sf_rt_hc_down_epilogue(
    const device float*  down_f32 [[buffer(0)]],
    device bfloat*       m_bf16   [[buffer(1)]],
    device float*        inj_f32  [[buffer(2)]],
    constant uint2&      cfg      [[buffer(3)]], // {M, has_inject}
    uint2                tg_pos   [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]]
) {
    const uint m = tg_pos.y;
    if (m >= cfg.x) return;
    if (tid < 256u) {
        m_bf16[ulong(m) * 256ul + tid] = bfloat(sf_silu(0.25f * down_f32[ulong(m) * 256ul + tid]));
    }
    if (cfg.y != 0u && tid < 4u) {
        const ulong idx = ulong(m) * 4ul + tid;
        inj_f32[idx] = float(bfloat(2.0f * sf_sigmoid(0.25f * inj_f32[idx])));
    }
}

// HC 4-stream up-gate + mix epilogue. The draft consumes this same BF16
// attention input, interleaved by tap for the context projection.
kernel void sf_rt_hc_up_epilogue(
    const device bfloat* U        [[buffer(0)]],
    const device float*  up_f32   [[buffer(1)]],
    device bfloat*       mixed    [[buffer(2)]],
    constant SfHcParams& p        [[buffer(3)]],
    device bfloat*       taps     [[buffer(4)]],
    uint2                tg_pos   [[threadgroup_position_in_grid]],
    uint                 tid      [[thread_index_in_threadgroup]]
) {
    const uint d = tg_pos.x * 256u + tid;
    const uint m = tg_pos.y;
    if (d >= 2048u || m >= p.M) return;

    float sum_mixed = 0.0f;
    const ulong base = ulong(m) * 8192ul;
    for (uint s = 0u; s < 4u; ++s) {
        const ulong idx  = base + ulong(s) * 2048ul + d;
        const float g_up = float(bfloat(sf_sigmoid(up_f32[idx])));
        const float u_v  = float(U[idx]);
        sum_mixed = fma(g_up, u_v, sum_mixed);
    }
    const bfloat value = bfloat(0.25f * sum_mixed);
    mixed[ulong(m) * 2048ul + d] = value;
    if (p.capture_slot < 5u)
        taps[(ulong(m) * 5ul + p.capture_slot) * 2048ul + d] = value;
}

// Exact BF16-faithful Shared Expert SwiGLU + scalar sigmoid gate (`M > 16`)
kernel void sf_rt_shared_swiglu_scale(
    const device float*  gu_f32       [[buffer(0)]],
    const device float*  sc_raw_f32   [[buffer(1)]],
    device bfloat*       sh_inter_out [[buffer(2)]],
    device float*        sh_scale_out [[buffer(3)]],
    constant uint2&      cfg          [[buffer(4)]], // {M, inter_size=512}
    uint2                tg_pos       [[threadgroup_position_in_grid]],
    uint                 tid          [[thread_index_in_threadgroup]]
) {
    const uint d = tg_pos.x * 256u + tid;
    const uint m = tg_pos.y;
    const uint inter = cfg.y;
    if (m >= cfg.x || d >= inter) return;

    const ulong gu_base = ulong(m) * ulong(inter * 2u);
    const float gv = float(bfloat(sf_silu(gu_f32[gu_base + d])));
    const float uv = float(bfloat(gu_f32[gu_base + inter + d]));
    sh_inter_out[ulong(m) * ulong(inter) + d] = bfloat(gv * uv);

    if (d == 0u) {
        sh_scale_out[m] = float(bfloat(sf_sigmoid(sc_raw_f32[m])));
    }
}

// Exact deterministic `k = 0..7` routed + gated shared expert combine (`M > 16`)
kernel void sf_rt_shared_routed_combine(
    const device bfloat4* shared_down  [[buffer(0)]],
    const device float*   sh_scale     [[buffer(1)]],
    const device bfloat4* routed       [[buffer(2)]],
    device bfloat4*       out          [[buffer(3)]],
    constant uint2&       panel        [[buffer(4)]],
    uint2                 tid          [[thread_position_in_grid]]
) {
    const uint row = tid.y;
    const uint dst = row * 512u + panel.x / 4u + tid.x;
    const uint pitch = panel.y / 4u;
    float4 total = float4(shared_down[dst]) * sh_scale[row];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k)
        total += float4(routed[(row * 8u + k) * pitch + tid.x]);
    out[dst] = bfloat4(total);
}

// ============================================================================
// Register-only scalar GEMV for single-token decode.
SF_INLINE void sf_rt_qmm_write_elem(device uchar* y_raw, ulong idx, float val, uint flags) {
    if ((flags & 0x1u) != 0u) {
        if ((flags & 0x4u) != 0u) val += reinterpret_cast<device const float*>(y_raw)[idx];
        else                      val += float(reinterpret_cast<device const bfloat*>(y_raw)[idx]);
    }
    if ((flags & 0x2u) != 0u) val = sf_silu(val);
    if ((flags & 0x4u) != 0u) reinterpret_cast<device float*>(y_raw)[idx]  = val;
    else                      reinterpret_cast<device bfloat*>(y_raw)[idx] = bfloat(val);
}

kernel void sf_rt_qmm_rowmajor_m1(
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
    if (n0 >= p.N) return;
    const bool has_n1 = (n0 + 1u < p.N);
    const uint K      = p.K;
    const uint ld_y   = (p.ld_y != 0u) ? p.ld_y : p.N;

    float a0 = 0.0f, a1 = 0.0f;
    if (p.quant_bits == 4u) {
        const uint  gs          = (p.group_size != 0u) ? p.group_size : 64u;
        const ulong u32_per_row = ulong(K >> 3);
        const ulong grp_per_row = ulong(K / gs);
        device const uint*    w_row0  = reinterpret_cast<device const uint*>(w_rm) + ulong(n0) * u32_per_row;
        device const uint*    w_row1  = has_n1 ? (w_row0 + u32_per_row) : w_row0;
        device const bfloat2* sb_row0 = sb + ulong(n0) * grp_per_row;
        device const bfloat2* sb_row1 = has_n1 ? (sb_row0 + grp_per_row) : sb_row0;

        uint k_wave = 0u;
        for (; k_wave + 512u <= K; k_wave += 512u) {
            const uint k0 = k_wave + lane * 16u;
            const uint g  = k0 / gs;
            const uint2 pk0 = *reinterpret_cast<device const uint2*>(w_row0 + (k0 >> 3));
            const uint2 pk1 = *reinterpret_cast<device const uint2*>(w_row1 + (k0 >> 3));
            const bfloat2 sb0 = sb_row0[g];
            const bfloat2 sb1 = sb_row1[g];

            bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x + k0 + 0u);
            bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x + k0 + 4u);
            bfloat4 x2 = *reinterpret_cast<device const bfloat4*>(x + k0 + 8u);
            bfloat4 x3 = *reinterpret_cast<device const bfloat4*>(x + k0 + 12u);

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
                const uint g   = k0 / gs;
                const uint pk0 = w_row0[k0 >> 3];
                const bfloat2 sb0 = sb_row0[g];
                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x + k0 + 4u);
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
    } else if (p.quant_bits == 8u) {
        const uint  gs          = (p.group_size != 0u) ? p.group_size : 64u;
        const ulong u32_per_row = ulong(K >> 2);
        const ulong grp_per_row = ulong(K / gs);
        device const uint*    w_row0  = reinterpret_cast<device const uint*>(w_rm) + ulong(n0) * u32_per_row;
        device const uint*    w_row1  = has_n1 ? (w_row0 + u32_per_row) : w_row0;
        device const bfloat2* sb_row0 = sb + ulong(n0) * grp_per_row;
        device const bfloat2* sb_row1 = has_n1 ? (sb_row0 + grp_per_row) : sb_row0;

        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                const uint  g   = k0 / gs;
                const uint2 pk0 = *reinterpret_cast<device const uint2*>(w_row0 + (k0 >> 2));
                const uint2 pk1 = *reinterpret_cast<device const uint2*>(w_row1 + (k0 >> 2));
                const bfloat2 sb0 = sb_row0[g];
                const bfloat2 sb1 = sb_row1[g];

                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(x + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(x + k0 + 4u);
                float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));

                float q0 = fma(fx0, float(pk0.x & 0xFFu), fma(fx1, float((pk0.x >> 8) & 0xFFu), fma(fx2, float((pk0.x >> 16) & 0xFFu), fx3 * float((pk0.x >> 24) & 0xFFu)))) +
                           fma(fx4, float(pk0.y & 0xFFu), fma(fx5, float((pk0.y >> 8) & 0xFFu), fma(fx6, float((pk0.y >> 16) & 0xFFu), fx7 * float((pk0.y >> 24) & 0xFFu))));
                a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));
                if (has_n1) {
                    float q1 = fma(fx0, float(pk1.x & 0xFFu), fma(fx1, float((pk1.x >> 8) & 0xFFu), fma(fx2, float((pk1.x >> 16) & 0xFFu), fx3 * float((pk1.x >> 24) & 0xFFu)))) +
                               fma(fx4, float(pk1.y & 0xFFu), fma(fx5, float((pk1.y >> 8) & 0xFFu), fma(fx6, float((pk1.y >> 16) & 0xFFu), fx7 * float((pk1.y >> 24) & 0xFFu))));
                    a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
                }
            }
        }
    } else {
        device const bfloat* w_row0 = reinterpret_cast<device const bfloat*>(w_rm) + ulong(n0) * K;
        device const bfloat* w_row1 = has_n1 ? (w_row0 + K) : w_row0;
        for (uint k_wave = 0u; k_wave < K; k_wave += 256u) {
            const uint k0 = k_wave + lane * 8u;
            if (k0 < K) {
                bfloat4 x0  = *reinterpret_cast<device const bfloat4*>(x + k0 + 0u);
                bfloat4 x1  = *reinterpret_cast<device const bfloat4*>(x + k0 + 4u);
                bfloat4 w00 = *reinterpret_cast<device const bfloat4*>(w_row0 + k0 + 0u);
                bfloat4 w01 = *reinterpret_cast<device const bfloat4*>(w_row0 + k0 + 4u);
                a0 += fma(float(x0.x), float(w00.x), fma(float(x0.y), float(w00.y), fma(float(x0.z), float(w00.z), float(x0.w) * float(w00.w)))) +
                      fma(float(x1.x), float(w01.x), fma(float(x1.y), float(w01.y), fma(float(x1.z), float(w01.z), float(x1.w) * float(w01.w))));
                if (has_n1) {
                    bfloat4 w10 = *reinterpret_cast<device const bfloat4*>(w_row1 + k0 + 0u);
                    bfloat4 w11 = *reinterpret_cast<device const bfloat4*>(w_row1 + k0 + 4u);
                    a1 += fma(float(x0.x), float(w10.x), fma(float(x0.y), float(w10.y), fma(float(x0.z), float(w10.z), float(x0.w) * float(w10.w)))) +
                          fma(float(x1.x), float(w11.x), fma(float(x1.y), float(w11.y), fma(float(x1.z), float(w11.z), float(x1.w) * float(w11.w))));
                }
            }
        }
    }

    const float v0 = simd_sum(a0);
    const float v1 = has_n1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        sf_rt_qmm_write_elem(y_raw, n0, v0, p.flags);
        if (has_n1) sf_rt_qmm_write_elem(y_raw, n0 + 1u, v1, p.flags);
        (void)ld_y;
    }
}

SF_INLINE simdgroup_matrix<bfloat, 8, 8> sf_rt_load_a_safe(
    device const bfloat* x_ptr, uint M, uint rm, uint k0, uint ld_x, uint lane
) {
    simdgroup_matrix<bfloat, 8, 8> a;
    if (rm + 8u <= M) {
        simdgroup_load(a, x_ptr + ulong(rm) * ld_x + k0, ld_x);
    } else {
        const uint r  = rm + sf_g15d_row(lane);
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

SF_INLINE void sf_rt_store_c_epilogue(
    thread const simdgroup_matrix<float, 8, 8>& acc,
    device uchar* y_raw, uint M, uint N, uint rm, uint cn, uint ld_y, uint flags, uint lane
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
        if (c0 < N)      sf_rt_qmm_write_elem(y_raw, ulong(r) * ld_y + c0,      acc.thread_elements()[0], flags);
        if (c0 + 1u < N) sf_rt_qmm_write_elem(y_raw, ulong(r) * ld_y + c0 + 1u, acc.thread_elements()[1], flags);
    }
}

// High-occupancy `BN = 32` (`1` strip/SG) FP32-group-scaled `simdgroup_matrix` QMM (`M = 4..9`)
// Zero-Spill Exact FP32-Group-Scaled Indirect MoE Experts (`m_e = 1 .. 4096`)
// Uses per-lane scalar `my_row / my_slot / my_weight` (ZERO thread-stack arrays!)
// and `simdgroup_matrix<bfloat, 8, 8>` across ALL `m_e >= 1` (`128..2560` TGs)!
// ============================================================================
SF_INLINE simdgroup_matrix<bfloat, 8, 8> sf_rt_moe_load_a(
    device const bfloat* x_pool,
    uint ld_x,
    uint my_row,
    bool my_valid,
    uint c0
) {
    simdgroup_matrix<bfloat, 8, 8> a;
    if (my_valid) {
        bfloat2 v = *reinterpret_cast<device const bfloat2*>(x_pool + ulong(my_row) * ld_x + c0);
        a.thread_elements()[0] = v.x;
        a.thread_elements()[1] = v.y;
    } else {
        a.thread_elements()[0] = bfloat(0.0f);
        a.thread_elements()[1] = bfloat(0.0f);
    }
    return a;
}

kernel void sf_rt_moe_up_swiglu_exact(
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
    const uint gate_up_dim = inter * 2u;
    const uint bits        = p.expert_bits & 0xFFu;
    const uint gs          = (p.group_size != 0u) ? p.group_size : 64u;

    const uint d_strip = tg_pos.x * 4u + sg_id;
    const uint d_base  = d_strip * 8u;
    if (d_base >= inter) return;

    const uint m_cnt = min(8u, m_e - bm);

    // Ultra-fast 566 GB/s Contiguous Row-Major `m_cnt == 1` streaming path (`100%` of experts @ M=1, ~85% @ M=2..8!)
    if (m_cnt == 1u && bits == 4u && hidden == 2048u) {
        const uint row0  = csr_row_indices[off0 + bm];
        const uint slot0 = csr_slot_indices[off0 + bm];
        device const bfloat* xp = x + ulong(row0) * 2048ul;
        const ulong u32_per_row = 256ul; // 2048 >> 3
        const ulong grp_per_row = ulong(2048u / gs);
        const ulong e_row_base  = ulong(expert_id) * ulong(gate_up_dim);

        for (uint pair = 0u; pair < 4u; ++pair) {
            const uint d0 = d_base + pair * 2u;
            const ulong gr0 = e_row_base + ulong(d0);
            const ulong ur0 = e_row_base + ulong(inter + d0);
            device const uint* wg0 = reinterpret_cast<device const uint*>(gate_up_rm) + gr0 * u32_per_row;
            device const uint* wg1 = wg0 + u32_per_row;
            device const uint* wu0 = reinterpret_cast<device const uint*>(gate_up_rm) + ur0 * u32_per_row;
            device const uint* wu1 = wu0 + u32_per_row;
            device const bfloat2* sbg0 = gate_up_sb + gr0 * grp_per_row;
            device const bfloat2* sbg1 = sbg0 + grp_per_row;
            device const bfloat2* sbu0 = gate_up_sb + ur0 * grp_per_row;
            device const bfloat2* sbu1 = sbu0 + grp_per_row;

            float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
            #pragma unroll
            for (uint kw = 0u; kw < 4u; ++kw) {
                const uint k0 = kw * 512u + lane * 16u;
                const uint g  = k0 / gs;
                const uint2 pkg0 = *reinterpret_cast<device const uint2*>(wg0 + (k0 >> 3));
                const uint2 pkg1 = *reinterpret_cast<device const uint2*>(wg1 + (k0 >> 3));
                const uint2 pku0 = *reinterpret_cast<device const uint2*>(wu0 + (k0 >> 3));
                const uint2 pku1 = *reinterpret_cast<device const uint2*>(wu1 + (k0 >> 3));
                const bfloat2 sg0 = sbg0[g], sg1 = sbg1[g], su0 = sbu0[g], su1 = sbu1[g];

                bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xp + k0 + 0u);
                bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xp + k0 + 4u);
                bfloat4 x2 = *reinterpret_cast<device const bfloat4*>(xp + k0 + 8u);
                bfloat4 x3 = *reinterpret_cast<device const bfloat4*>(xp + k0 + 12u);
                float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                float fx8 = float(x2.x), fx9 = float(x2.y), fx10 = float(x2.z), fx11 = float(x2.w);
                float fx12 = float(x3.x), fx13 = float(x3.y), fx14 = float(x3.z), fx15 = float(x3.w);
                float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7)) +
                              ((fx8 + fx9) + (fx10 + fx11)) + ((fx12 + fx13) + (fx14 + fx15));

                float qg0 = fma(fx0, float(pkg0.x & 0xFu), fma(fx1, float((pkg0.x >> 4) & 0xFu), fma(fx2, float((pkg0.x >> 8) & 0xFu), fx3 * float((pkg0.x >> 12) & 0xFu)))) +
                            fma(fx4, float((pkg0.x >> 16) & 0xFu), fma(fx5, float((pkg0.x >> 20) & 0xFu), fma(fx6, float((pkg0.x >> 24) & 0xFu), fx7 * float((pkg0.x >> 28) & 0xFu)))) +
                            fma(fx8, float(pkg0.y & 0xFu), fma(fx9, float((pkg0.y >> 4) & 0xFu), fma(fx10, float((pkg0.y >> 8) & 0xFu), fx11 * float((pkg0.y >> 12) & 0xFu)))) +
                            fma(fx12, float((pkg0.y >> 16) & 0xFu), fma(fx13, float((pkg0.y >> 20) & 0xFu), fma(fx14, float((pkg0.y >> 24) & 0xFu), fx15 * float((pkg0.y >> 28) & 0xFu))));
                float qg1 = fma(fx0, float(pkg1.x & 0xFu), fma(fx1, float((pkg1.x >> 4) & 0xFu), fma(fx2, float((pkg1.x >> 8) & 0xFu), fx3 * float((pkg1.x >> 12) & 0xFu)))) +
                            fma(fx4, float((pkg1.x >> 16) & 0xFu), fma(fx5, float((pkg1.x >> 20) & 0xFu), fma(fx6, float((pkg1.x >> 24) & 0xFu), fx7 * float((pkg1.x >> 28) & 0xFu)))) +
                            fma(fx8, float(pkg1.y & 0xFu), fma(fx9, float((pkg1.y >> 4) & 0xFu), fma(fx10, float((pkg1.y >> 8) & 0xFu), fx11 * float((pkg1.y >> 12) & 0xFu)))) +
                            fma(fx12, float((pkg1.y >> 16) & 0xFu), fma(fx13, float((pkg1.y >> 20) & 0xFu), fma(fx14, float((pkg1.y >> 24) & 0xFu), fx15 * float((pkg1.y >> 28) & 0xFu))));
                float qu0 = fma(fx0, float(pku0.x & 0xFu), fma(fx1, float((pku0.x >> 4) & 0xFu), fma(fx2, float((pku0.x >> 8) & 0xFu), fx3 * float((pku0.x >> 12) & 0xFu)))) +
                            fma(fx4, float((pku0.x >> 16) & 0xFu), fma(fx5, float((pku0.x >> 20) & 0xFu), fma(fx6, float((pku0.x >> 24) & 0xFu), fx7 * float((pku0.x >> 28) & 0xFu)))) +
                            fma(fx8, float(pku0.y & 0xFu), fma(fx9, float((pku0.y >> 4) & 0xFu), fma(fx10, float((pku0.y >> 8) & 0xFu), fx11 * float((pku0.y >> 12) & 0xFu)))) +
                            fma(fx12, float((pku0.y >> 16) & 0xFu), fma(fx13, float((pku0.y >> 20) & 0xFu), fma(fx14, float((pku0.y >> 24) & 0xFu), fx15 * float((pku0.y >> 28) & 0xFu))));
                float qu1 = fma(fx0, float(pku1.x & 0xFu), fma(fx1, float((pku1.x >> 4) & 0xFu), fma(fx2, float((pku1.x >> 8) & 0xFu), fx3 * float((pku1.x >> 12) & 0xFu)))) +
                            fma(fx4, float((pku1.x >> 16) & 0xFu), fma(fx5, float((pku1.x >> 20) & 0xFu), fma(fx6, float((pku1.x >> 24) & 0xFu), fx7 * float((pku1.x >> 28) & 0xFu)))) +
                            fma(fx8, float(pku1.y & 0xFu), fma(fx9, float((pku1.y >> 4) & 0xFu), fma(fx10, float((pku1.y >> 8) & 0xFu), fx11 * float((pku1.y >> 12) & 0xFu)))) +
                            fma(fx12, float((pku1.y >> 16) & 0xFu), fma(fx13, float((pku1.y >> 20) & 0xFu), fma(fx14, float((pku1.y >> 24) & 0xFu), fx15 * float((pku1.y >> 28) & 0xFu))));
                ag0 = fma(qg0, float(sg0.x), fma(x_sum, float(sg0.y), ag0));
                ag1 = fma(qg1, float(sg1.x), fma(x_sum, float(sg1.y), ag1));
                au0 = fma(qu0, float(su0.x), fma(x_sum, float(su0.y), au0));
                au1 = fma(qu1, float(su1.x), fma(x_sum, float(su1.y), au1));
            }
            const float g0 = simd_sum(ag0), g1 = simd_sum(ag1);
            const float u0 = simd_sum(au0), u1 = simd_sum(au1);
            if (lane == 0u) {
                inter_out[ulong(slot0) * inter + d0 + 0u] = bfloat(float(bfloat(sf_silu(g0))) * float(bfloat(u0)));
                inter_out[ulong(slot0) * inter + d0 + 1u] = bfloat(float(bfloat(sf_silu(g1))) * float(bfloat(u1)));
            }
        }
        return;
    }

    const uint r_sub    = sf_g15d_row(lane);
    const uint c_sub0   = sf_g15d_col0(lane);
    const bool my_valid = (r_sub < m_cnt);
    const uint my_row   = my_valid ? csr_row_indices[off0 + bm + r_sub] : 0u;
    const uint my_slot  = my_valid ? csr_slot_indices[off0 + bm + r_sub] : 0u;

    simdgroup_matrix<float, 8, 8> acc_g = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc_u = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint  n_strips = gate_up_dim >> 3;
    const uint  g_strip  = d_strip;
    const uint  u_strip  = (inter >> 3) + d_strip;
    const ulong gn0      = ulong(d_base + c_sub0);
    const ulong un0      = ulong(inter + d_base + c_sub0);

    if (bits == 4u) {
        const ulong k_tiles32     = ulong(hidden >> 5);
        const ulong grp_per_row   = ulong(hidden / gs);
        const uint  tiles_per_grp = max(1u, gs >> 5);
        device const uint* g_swiz = reinterpret_cast<device const uint*>(gate_up_swiz) +
                                    (ulong(expert_id) * n_strips + ulong(g_strip)) * k_tiles32 * 32ul;
        device const uint* u_swiz = reinterpret_cast<device const uint*>(gate_up_swiz) +
                                    (ulong(expert_id) * n_strips + ulong(u_strip)) * k_tiles32 * 32ul;
        device const bfloat2* e_sb   = gate_up_sb + ulong(expert_id) * gate_up_dim * grp_per_row;
        device const bfloat*  my_x_p = x + ulong(my_row) * hidden + c_sub0;

        if (gs == 64u) {
            for (ulong g = 0ul; g < grp_per_row; ++g) {
                simdgroup_matrix<float, 8, 8> gg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> gu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                float xsum = 0.0f;
                const uint pk_g0 = g_swiz[(g * 2ul + 0ul) * 32ul + lane];
                const uint pk_u0 = u_swiz[(g * 2ul + 0ul) * 32ul + lane];
                const uint pk_g1 = g_swiz[(g * 2ul + 1ul) * 32ul + lane];
                const uint pk_u1 = u_swiz[(g * 2ul + 1ul) * 32ul + lane];

                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax;
                    if (my_valid) {
                        bfloat2 v = *reinterpret_cast<device const bfloat2*>(my_x_p + uint(g) * 64u + s * 8u);
                        ax.thread_elements()[0] = v.x; ax.thread_elements()[1] = v.y;
                    } else {
                        ax.thread_elements()[0] = bfloat(0.0f); ax.thread_elements()[1] = bfloat(0.0f);
                    }
                    xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);
                    const uint b_g = (pk_g0 >> (s * 8u)) & 0xFFu;
                    const uint b_u = (pk_u0 >> (s * 8u)) & 0xFFu;
                    simdgroup_matrix<bfloat, 8, 8> bg, bu;
                    bg.thread_elements()[0] = bfloat(b_g & 0xFu); bg.thread_elements()[1] = bfloat((b_g >> 4) & 0xFu);
                    bu.thread_elements()[0] = bfloat(b_u & 0xFu); bu.thread_elements()[1] = bfloat((b_u >> 4) & 0xFu);
                    simdgroup_multiply_accumulate(gg, ax, bg, gg);
                    simdgroup_multiply_accumulate(gu, ax, bu, gu);
                }
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax;
                    if (my_valid) {
                        bfloat2 v = *reinterpret_cast<device const bfloat2*>(my_x_p + uint(g) * 64u + 32u + s * 8u);
                        ax.thread_elements()[0] = v.x; ax.thread_elements()[1] = v.y;
                    } else {
                        ax.thread_elements()[0] = bfloat(0.0f); ax.thread_elements()[1] = bfloat(0.0f);
                    }
                    xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);
                    const uint b_g = (pk_g1 >> (s * 8u)) & 0xFFu;
                    const uint b_u = (pk_u1 >> (s * 8u)) & 0xFFu;
                    simdgroup_matrix<bfloat, 8, 8> bg, bu;
                    bg.thread_elements()[0] = bfloat(b_g & 0xFu); bg.thread_elements()[1] = bfloat((b_g >> 4) & 0xFu);
                    bu.thread_elements()[0] = bfloat(b_u & 0xFu); bu.thread_elements()[1] = bfloat((b_u >> 4) & 0xFu);
                    simdgroup_multiply_accumulate(gg, ax, bg, gg);
                    simdgroup_multiply_accumulate(gu, ax, bu, gu);
                }

                xsum = sf_g15d_reduce_cols(xsum);
                const bfloat2 gsb0 = e_sb[gn0 * grp_per_row + g], gsb1 = e_sb[(gn0 + 1ul) * grp_per_row + g];
                const bfloat2 usb0 = e_sb[un0 * grp_per_row + g], usb1 = e_sb[(un0 + 1ul) * grp_per_row + g];
                acc_g.thread_elements()[0] = fma(gg.thread_elements()[0], float(gsb0.x), fma(xsum, float(gsb0.y), acc_g.thread_elements()[0]));
                acc_g.thread_elements()[1] = fma(gg.thread_elements()[1], float(gsb1.x), fma(xsum, float(gsb1.y), acc_g.thread_elements()[1]));
                acc_u.thread_elements()[0] = fma(gu.thread_elements()[0], float(usb0.x), fma(xsum, float(usb0.y), acc_u.thread_elements()[0]));
                acc_u.thread_elements()[1] = fma(gu.thread_elements()[1], float(usb1.x), fma(xsum, float(usb1.y), acc_u.thread_elements()[1]));
            }
        } else {
            for (ulong g = 0ul; g < grp_per_row; ++g) {
                simdgroup_matrix<float, 8, 8> gg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                simdgroup_matrix<float, 8, 8> gu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                float xsum = 0.0f;
                for (uint st = 0u; st < tiles_per_grp; ++st) {
                    const uint kt   = uint(g) * tiles_per_grp + st;
                    const uint k0   = kt * 32u;
                    const uint pk_g = g_swiz[ulong(kt) * 32ul + lane];
                    const uint pk_u = u_swiz[ulong(kt) * 32ul + lane];
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        simdgroup_matrix<bfloat, 8, 8> ax = sf_rt_moe_load_a(x, hidden, my_row, my_valid, k0 + s * 8u + c_sub0);
                        xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);
                        const uint b_g = (pk_g >> (s * 8u)) & 0xFFu;
                        const uint b_u = (pk_u >> (s * 8u)) & 0xFFu;
                        simdgroup_matrix<bfloat, 8, 8> bg, bu;
                        bg.thread_elements()[0] = bfloat(b_g & 0xFu); bg.thread_elements()[1] = bfloat((b_g >> 4) & 0xFu);
                        bu.thread_elements()[0] = bfloat(b_u & 0xFu); bu.thread_elements()[1] = bfloat((b_u >> 4) & 0xFu);
                        simdgroup_multiply_accumulate(gg, ax, bg, gg);
                        simdgroup_multiply_accumulate(gu, ax, bu, gu);
                    }
                }
                xsum = sf_g15d_reduce_cols(xsum);
                const bfloat2 gsb0 = e_sb[gn0 * grp_per_row + g], gsb1 = e_sb[(gn0 + 1ul) * grp_per_row + g];
                const bfloat2 usb0 = e_sb[un0 * grp_per_row + g], usb1 = e_sb[(un0 + 1ul) * grp_per_row + g];
                acc_g.thread_elements()[0] = fma(gg.thread_elements()[0], float(gsb0.x), fma(xsum, float(gsb0.y), acc_g.thread_elements()[0]));
                acc_g.thread_elements()[1] = fma(gg.thread_elements()[1], float(gsb1.x), fma(xsum, float(gsb1.y), acc_g.thread_elements()[1]));
                acc_u.thread_elements()[0] = fma(gu.thread_elements()[0], float(usb0.x), fma(xsum, float(usb0.y), acc_u.thread_elements()[0]));
                acc_u.thread_elements()[1] = fma(gu.thread_elements()[1], float(usb1.x), fma(xsum, float(usb1.y), acc_u.thread_elements()[1]));
            }
        }
    } else if (bits == 8u) {
        const ulong k_tiles16       = ulong(hidden >> 4);
        const ulong grp_per_row     = ulong(hidden / gs);
        const uint  tiles16_per_grp = max(1u, gs >> 4);
        device const uint* e_swiz = reinterpret_cast<device const uint*>(gate_up_swiz) +
                                    ulong(expert_id) * n_strips * k_tiles16 * 32ul;
        device const bfloat2* e_sb = gate_up_sb + ulong(expert_id) * gate_up_dim * grp_per_row;

        for (ulong g = 0ul; g < grp_per_row; ++g) {
            simdgroup_matrix<float, 8, 8> gg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_matrix<float, 8, 8> gu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float xsum = 0.0f;

            for (uint st = 0u; st < tiles16_per_grp; ++st) {
                const uint kt16 = uint(g) * tiles16_per_grp + st;
                const uint k0   = kt16 * 16u;
                const uint pk_g = e_swiz[(ulong(g_strip) * k_tiles16 + ulong(kt16)) * 32ul + lane];
                const uint pk_u = e_swiz[(ulong(u_strip) * k_tiles16 + ulong(kt16)) * 32ul + lane];

                #pragma unroll
                for (uint s = 0u; s < 2u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax = sf_rt_moe_load_a(x, hidden, my_row, my_valid, k0 + s * 8u + c_sub0);
                    xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);

                    const uint hwg = (pk_g >> (s * 16u)) & 0xFFFFu;
                    const uint hwu = (pk_u >> (s * 16u)) & 0xFFFFu;
                    simdgroup_matrix<bfloat, 8, 8> bg, bu;
                    bg.thread_elements()[0] = bfloat(hwg & 0xFFu);
                    bg.thread_elements()[1] = bfloat((hwg >> 8) & 0xFFu);
                    bu.thread_elements()[0] = bfloat(hwu & 0xFFu);
                    bu.thread_elements()[1] = bfloat((hwu >> 8) & 0xFFu);
                    simdgroup_multiply_accumulate(gg, ax, bg, gg);
                    simdgroup_multiply_accumulate(gu, ax, bu, gu);
                }
            }

            xsum = sf_g15d_reduce_cols(xsum);
            const bfloat2 gsb0 = e_sb[gn0 * grp_per_row + g], gsb1 = e_sb[(gn0 + 1ul) * grp_per_row + g];
            const bfloat2 usb0 = e_sb[un0 * grp_per_row + g], usb1 = e_sb[(un0 + 1ul) * grp_per_row + g];
            acc_g.thread_elements()[0] = fma(gg.thread_elements()[0], float(gsb0.x), fma(xsum, float(gsb0.y), acc_g.thread_elements()[0]));
            acc_g.thread_elements()[1] = fma(gg.thread_elements()[1], float(gsb1.x), fma(xsum, float(gsb1.y), acc_g.thread_elements()[1]));
            acc_u.thread_elements()[0] = fma(gu.thread_elements()[0], float(usb0.x), fma(xsum, float(usb0.y), acc_u.thread_elements()[0]));
            acc_u.thread_elements()[1] = fma(gu.thread_elements()[1], float(usb1.x), fma(xsum, float(usb1.y), acc_u.thread_elements()[1]));
        }
    } else {
        device const bfloat* e_bf = reinterpret_cast<device const bfloat*>(gate_up_rm) +
                                    ulong(expert_id) * gate_up_dim * hidden;
        for (uint k0 = 0u; k0 < hidden; k0 += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ax = sf_rt_moe_load_a(x, hidden, my_row, my_valid, k0 + c_sub0);
            simdgroup_matrix<bfloat, 8, 8> bg, bu;
            simdgroup_load(bg, e_bf + ulong(d_base) * hidden + k0, hidden, ulong2(0, 0), true);
            simdgroup_load(bu, e_bf + ulong(inter + d_base) * hidden + k0, hidden, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_g, ax, bg, acc_g);
            simdgroup_multiply_accumulate(acc_u, ax, bu, acc_u);
        }
    }

    if (my_valid) {
        const float g0 = float(bfloat(sf_silu(acc_g.thread_elements()[0])));
        const float g1 = float(bfloat(sf_silu(acc_g.thread_elements()[1])));
        const float u0 = float(bfloat(acc_u.thread_elements()[0]));
        const float u1 = float(bfloat(acc_u.thread_elements()[1]));
        device bfloat* dst = inter_out + ulong(my_slot) * inter + d_base + c_sub0;
        dst[0] = bfloat(g0 * u0);
        dst[1] = bfloat(g1 * u1);
    }
}

kernel void sf_rt_moe_down_accum_exact(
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
    const uint gs        = (p.group_size != 0u) ? p.group_size : 64u;

    const uint n_strip = tg_pos.x * 4u + sg_id;
    const uint n_base  = n_strip * 8u;
    if (n_base >= hidden) return;

    const uint m_cnt = min(8u, m_e - bm);

    // Ultra-fast Register-Resident `K = 512` (`16` floats/lane, ZERO K-loop!) Contiguous Row-Major `m_cnt == 1` path!
    if (m_cnt == 1u && bits == 4u && inter == 512u) {
        const uint  slot0 = csr_slot_indices[off0 + bm];
        const float w0    = csr_weights[off0 + bm];
        const uint  k_lo  = lane * 8u;
        const uint  k_hi  = 256u + lane * 8u;
        device const bfloat* xp = inter_in + ulong(slot0) * 512ul;
        bfloat4 xl0 = *reinterpret_cast<device const bfloat4*>(xp + k_lo + 0u);
        bfloat4 xl1 = *reinterpret_cast<device const bfloat4*>(xp + k_lo + 4u);
        bfloat4 xh0 = *reinterpret_cast<device const bfloat4*>(xp + k_hi + 0u);
        bfloat4 xh1 = *reinterpret_cast<device const bfloat4*>(xp + k_hi + 4u);

        const float fl0 = float(xl0.x), fl1 = float(xl0.y), fl2 = float(xl0.z), fl3 = float(xl0.w);
        const float fl4 = float(xl1.x), fl5 = float(xl1.y), fl6 = float(xl1.z), fl7 = float(xl1.w);
        const float fh0 = float(xh0.x), fh1 = float(xh0.y), fh2 = float(xh0.z), fh3 = float(xh0.w);
        const float fh4 = float(xh1.x), fh5 = float(xh1.y), fh6 = float(xh1.z), fh7 = float(xh1.w);
        const float sum_lo = ((fl0 + fl1) + (fl2 + fl3)) + ((fl4 + fl5) + (fl6 + fl7));
        const float sum_hi = ((fh0 + fh1) + (fh2 + fh3)) + ((fh4 + fh5) + (fh6 + fh7));

        const ulong grp_per_row = ulong(512u / gs);
        const ulong base_row    = ulong(expert_id) * hidden + ulong(n_base);
        const uint  g_lo        = k_lo / gs;
        const uint  g_hi        = k_hi / gs;

        #pragma unroll
        for (uint sub = 0u; sub < 8u; ++sub) {
            const ulong r_idx = base_row + sub;
            device const uint*    wr  = reinterpret_cast<device const uint*>(down_rm) + r_idx * 64ul;
            device const bfloat2* sbr = down_sb + r_idx * grp_per_row;
            const uint pk_lo = wr[lane];
            const uint pk_hi = wr[32u + lane];
            const bfloat2 sb_lo = sbr[g_lo];
            const bfloat2 sb_hi = sbr[g_hi];

            float ql = fma(fl0, float(pk_lo & 0xFu), fma(fl1, float((pk_lo >> 4) & 0xFu), fma(fl2, float((pk_lo >> 8) & 0xFu), fl3 * float((pk_lo >> 12) & 0xFu)))) +
                       fma(fl4, float((pk_lo >> 16) & 0xFu), fma(fl5, float((pk_lo >> 20) & 0xFu), fma(fl6, float((pk_lo >> 24) & 0xFu), fl7 * float((pk_lo >> 28) & 0xFu))));
            float qh = fma(fh0, float(pk_hi & 0xFu), fma(fh1, float((pk_hi >> 4) & 0xFu), fma(fh2, float((pk_hi >> 8) & 0xFu), fh3 * float((pk_hi >> 12) & 0xFu)))) +
                       fma(fh4, float((pk_hi >> 16) & 0xFu), fma(fh5, float((pk_hi >> 20) & 0xFu), fma(fh6, float((pk_hi >> 24) & 0xFu), fh7 * float((pk_hi >> 28) & 0xFu))));
            const float dot = simd_sum(fma(ql, float(sb_lo.x), sum_lo * float(sb_lo.y)) +
                                       fma(qh, float(sb_hi.x), sum_hi * float(sb_hi.y)));
            if (lane == 0u) {
                routed_slots_out[ulong(slot0) * hidden + n_base + sub] = bfloat(float(bfloat(dot)) * w0);
            }
        }
        return;
    }

    const uint  r_sub     = sf_g15d_row(lane);
    const uint  c_sub0    = sf_g15d_col0(lane);
    const bool  my_valid  = (r_sub < m_cnt);
    const uint  my_slot   = my_valid ? csr_slot_indices[off0 + bm + r_sub] : 0u;
    const float my_weight = my_valid ? csr_weights[off0 + bm + r_sub]      : 0.0f;

    simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const uint  n_strips = hidden >> 3;
    const ulong nn0      = ulong(n_base + c_sub0);

    if (bits == 4u) {
        const ulong k_tiles32     = ulong(inter >> 5);
        const ulong grp_per_row   = ulong(inter / gs);
        const uint  tiles_per_grp = max(1u, gs >> 5);
        device const uint* d_swiz = reinterpret_cast<device const uint*>(down_swiz) +
                                    (ulong(expert_id) * n_strips + ulong(n_strip)) * k_tiles32 * 32ul;
        device const bfloat2* e_sb  = down_sb + ulong(expert_id) * hidden * grp_per_row;
        device const bfloat*  my_in = inter_in + ulong(my_slot) * inter + c_sub0;

        if (gs == 64u) {
            for (ulong g = 0ul; g < grp_per_row; ++g) {
                simdgroup_matrix<float, 8, 8> gd = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                float xsum = 0.0f;
                const uint pk0 = d_swiz[(g * 2ul + 0ul) * 32ul + lane];
                const uint pk1 = d_swiz[(g * 2ul + 1ul) * 32ul + lane];

                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax;
                    if (my_valid) {
                        bfloat2 v = *reinterpret_cast<device const bfloat2*>(my_in + uint(g) * 64u + s * 8u);
                        ax.thread_elements()[0] = v.x; ax.thread_elements()[1] = v.y;
                    } else {
                        ax.thread_elements()[0] = bfloat(0.0f); ax.thread_elements()[1] = bfloat(0.0f);
                    }
                    xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);
                    const uint bs = (pk0 >> (s * 8u)) & 0xFFu;
                    simdgroup_matrix<bfloat, 8, 8> bd;
                    bd.thread_elements()[0] = bfloat(bs & 0xFu); bd.thread_elements()[1] = bfloat((bs >> 4) & 0xFu);
                    simdgroup_multiply_accumulate(gd, ax, bd, gd);
                }
                #pragma unroll
                for (uint s = 0u; s < 4u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax;
                    if (my_valid) {
                        bfloat2 v = *reinterpret_cast<device const bfloat2*>(my_in + uint(g) * 64u + 32u + s * 8u);
                        ax.thread_elements()[0] = v.x; ax.thread_elements()[1] = v.y;
                    } else {
                        ax.thread_elements()[0] = bfloat(0.0f); ax.thread_elements()[1] = bfloat(0.0f);
                    }
                    xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);
                    const uint bs = (pk1 >> (s * 8u)) & 0xFFu;
                    simdgroup_matrix<bfloat, 8, 8> bd;
                    bd.thread_elements()[0] = bfloat(bs & 0xFu); bd.thread_elements()[1] = bfloat((bs >> 4) & 0xFu);
                    simdgroup_multiply_accumulate(gd, ax, bd, gd);
                }

                xsum = sf_g15d_reduce_cols(xsum);
                const bfloat2 sb0 = e_sb[nn0 * grp_per_row + g], sb1 = e_sb[(nn0 + 1ul) * grp_per_row + g];
                acc.thread_elements()[0] = fma(gd.thread_elements()[0], float(sb0.x), fma(xsum, float(sb0.y), acc.thread_elements()[0]));
                acc.thread_elements()[1] = fma(gd.thread_elements()[1], float(sb1.x), fma(xsum, float(sb1.y), acc.thread_elements()[1]));
            }
        } else {
            for (ulong g = 0ul; g < grp_per_row; ++g) {
                simdgroup_matrix<float, 8, 8> gd = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                float xsum = 0.0f;
                for (uint st = 0u; st < tiles_per_grp; ++st) {
                    const uint kt = uint(g) * tiles_per_grp + st;
                    const uint pk = d_swiz[ulong(kt) * 32ul + lane];
                    #pragma unroll
                    for (uint s = 0u; s < 4u; ++s) {
                        simdgroup_matrix<bfloat, 8, 8> ax = sf_rt_moe_load_a(inter_in, inter, my_slot, my_valid, kt * 32u + s * 8u + c_sub0);
                        xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);
                        const uint bs = (pk >> (s * 8u)) & 0xFFu;
                        simdgroup_matrix<bfloat, 8, 8> bd;
                        bd.thread_elements()[0] = bfloat(bs & 0xFu); bd.thread_elements()[1] = bfloat((bs >> 4) & 0xFu);
                        simdgroup_multiply_accumulate(gd, ax, bd, gd);
                    }
                }
                xsum = sf_g15d_reduce_cols(xsum);
                const bfloat2 sb0 = e_sb[nn0 * grp_per_row + g], sb1 = e_sb[(nn0 + 1ul) * grp_per_row + g];
                acc.thread_elements()[0] = fma(gd.thread_elements()[0], float(sb0.x), fma(xsum, float(sb0.y), acc.thread_elements()[0]));
                acc.thread_elements()[1] = fma(gd.thread_elements()[1], float(sb1.x), fma(xsum, float(sb1.y), acc.thread_elements()[1]));
            }
        }
    } else if (bits == 8u) {
        const ulong k_tiles16       = ulong(inter >> 4);
        const ulong grp_per_row     = ulong(inter / gs);
        const uint  tiles16_per_grp = max(1u, gs >> 4);
        device const uint* e_swiz = reinterpret_cast<device const uint*>(down_swiz) +
                                    ulong(expert_id) * n_strips * k_tiles16 * 32ul;
        device const bfloat2* e_sb = down_sb + ulong(expert_id) * hidden * grp_per_row;

        for (ulong g = 0ul; g < grp_per_row; ++g) {
            simdgroup_matrix<float, 8, 8> gd = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float xsum = 0.0f;

            for (uint st = 0u; st < tiles16_per_grp; ++st) {
                const uint kt16 = uint(g) * tiles16_per_grp + st;
                const uint k0   = kt16 * 16u;
                const uint pk   = e_swiz[(ulong(n_strip) * k_tiles16 + ulong(kt16)) * 32ul + lane];

                #pragma unroll
                for (uint s = 0u; s < 2u; ++s) {
                    simdgroup_matrix<bfloat, 8, 8> ax = sf_rt_moe_load_a(inter_in, inter, my_slot, my_valid, k0 + s * 8u + c_sub0);
                    xsum += float(ax.thread_elements()[0]) + float(ax.thread_elements()[1]);

                    const uint hw = (pk >> (s * 16u)) & 0xFFFFu;
                    simdgroup_matrix<bfloat, 8, 8> bd;
                    bd.thread_elements()[0] = bfloat(hw & 0xFFu);
                    bd.thread_elements()[1] = bfloat((hw >> 8) & 0xFFu);
                    simdgroup_multiply_accumulate(gd, ax, bd, gd);
                }
            }

            xsum = sf_g15d_reduce_cols(xsum);
            const bfloat2 sb0 = e_sb[nn0 * grp_per_row + g], sb1 = e_sb[(nn0 + 1ul) * grp_per_row + g];
            acc.thread_elements()[0] = fma(gd.thread_elements()[0], float(sb0.x), fma(xsum, float(sb0.y), acc.thread_elements()[0]));
            acc.thread_elements()[1] = fma(gd.thread_elements()[1], float(sb1.x), fma(xsum, float(sb1.y), acc.thread_elements()[1]));
        }
    } else {
        device const bfloat* e_bf = reinterpret_cast<device const bfloat*>(down_rm) +
                                    ulong(expert_id) * hidden * inter;
        for (uint k0 = 0u; k0 < inter; k0 += 8u) {
            simdgroup_matrix<bfloat, 8, 8> ax = sf_rt_moe_load_a(inter_in, inter, my_slot, my_valid, k0 + c_sub0);
            simdgroup_matrix<bfloat, 8, 8> bd;
            simdgroup_load(bd, e_bf + ulong(n_base) * inter + k0, inter, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc, ax, bd, acc);
        }
    }

    if (my_valid) {
        device bfloat* dst = routed_slots_out + ulong(my_slot) * hidden + n_base + c_sub0;
        dst[0] = bfloat(float(bfloat(acc.thread_elements()[0])) * my_weight);
        dst[1] = bfloat(float(bfloat(acc.thread_elements()[1])) * my_weight);
    }
}

// ============================================================================
// Zero-Spill `#pragma unroll` Multi-Row (1..8) HC & Shared Expert Kernels
// Eliminates `for (m < m_cnt)` runtime indexing of `float acc[8]` so all 8 row
// accumulators stay 100% in registers across all 80 M3 Ultra GPU cores!
// ============================================================================
struct SfRtHcWeightMeta {
    uint down_bits;
    uint down_gs;
    uint up_bits;
    uint up_gs;
};

struct SfRtSharedExpertParams {
    uint M;
    uint hidden_size;
    uint inter_size;
    uint scalar_bits;
    uint scalar_gs;
    uint mlp_bits;
    uint mlp_gs;
    uint top_k_routed;
};

SF_INLINE void sf_rt_dot_rows_unrolled(
    device const bfloat* x_base,
    uint ld_x,
    uint m_cnt,
    bool bf16_deq,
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
            const float q0 = float(pk & 0xFu),         q1 = float((pk >> 4) & 0xFu),
                        q2 = float((pk >> 8) & 0xFu),  q3 = float((pk >> 12) & 0xFu),
                        q4 = float((pk >> 16) & 0xFu), q5 = float((pk >> 20) & 0xFu),
                        q6 = float((pk >> 24) & 0xFu), q7 = float((pk >> 28) & 0xFu);
            if (bf16_deq) {
                const float w0 = float(bfloat(fma(q0, sc, bi))), w1 = float(bfloat(fma(q1, sc, bi))),
                            w2 = float(bfloat(fma(q2, sc, bi))), w3 = float(bfloat(fma(q3, sc, bi))),
                            w4 = float(bfloat(fma(q4, sc, bi))), w5 = float(bfloat(fma(q5, sc, bi))),
                            w6 = float(bfloat(fma(q6, sc, bi))), w7 = float(bfloat(fma(q7, sc, bi)));
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                        acc[m] += fma(float(x0.x), w0, fma(float(x0.y), w1, fma(float(x0.z), w2, float(x0.w) * w3))) +
                                  fma(float(x1.x), w4, fma(float(x1.y), w5, fma(float(x1.z), w6, float(x1.w) * w7)));
                    }
                }
            } else {
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                        float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                        float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                        float q_sum = fma(fx0, q0, fma(fx1, q1, fma(fx2, q2, fx3 * q3))) +
                                      fma(fx4, q4, fma(fx5, q5, fma(fx6, q6, fx7 * q7)));
                        float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                        acc[m] = fma(q_sum, sc, fma(x_sum, bi, acc[m]));
                    }
                }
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
            const float q0 = float(pk.x & 0xFFu),         q1 = float((pk.x >> 8) & 0xFFu),
                        q2 = float((pk.x >> 16) & 0xFFu), q3 = float((pk.x >> 24) & 0xFFu),
                        q4 = float(pk.y & 0xFFu),         q5 = float((pk.y >> 8) & 0xFFu),
                        q6 = float((pk.y >> 16) & 0xFFu), q7 = float((pk.y >> 24) & 0xFFu);
            if (bf16_deq) {
                const float w0 = float(bfloat(fma(q0, sc, bi))), w1 = float(bfloat(fma(q1, sc, bi))),
                            w2 = float(bfloat(fma(q2, sc, bi))), w3 = float(bfloat(fma(q3, sc, bi))),
                            w4 = float(bfloat(fma(q4, sc, bi))), w5 = float(bfloat(fma(q5, sc, bi))),
                            w6 = float(bfloat(fma(q6, sc, bi))), w7 = float(bfloat(fma(q7, sc, bi)));
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                        acc[m] += fma(float(x0.x), w0, fma(float(x0.y), w1, fma(float(x0.z), w2, float(x0.w) * w3))) +
                                  fma(float(x1.x), w4, fma(float(x1.y), w5, fma(float(x1.z), w6, float(x1.w) * w7)));
                    }
                }
            } else {
                #pragma unroll
                for (uint m = 0u; m < 8u; ++m) {
                    if (m < m_cnt) {
                        device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                        float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
                        float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
                        float q_sum = fma(fx0, q0, fma(fx1, q1, fma(fx2, q2, fx3 * q3))) +
                                      fma(fx4, q4, fma(fx5, q5, fma(fx6, q6, fx7 * q7)));
                        float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
                        acc[m] = fma(q_sum, sc, fma(x_sum, bi, acc[m]));
                    }
                }
            }
        }
    } else {
        device const bfloat* w_row = reinterpret_cast<device const bfloat*>(w_rm) + w_row_idx * ulong(K);
        for (uint k0 = lane * 8u; k0 < K; k0 += 256u) {
            bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 0u);
            bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(w_row + k0 + 4u);
            float fw0 = float(w0.x), fw1 = float(w0.y), fw2 = float(w0.z), fw3 = float(w0.w);
            float fw4 = float(w1.x), fw5 = float(w1.y), fw6 = float(w1.z), fw7 = float(w1.w);
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    device const bfloat* xm = x_base + ulong(m) * ld_x + k0;
                    bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(xm + 0u);
                    bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(xm + 4u);
                    acc[m] += fma(float(x0.x), fw0, fma(float(x0.y), fw1, fma(float(x0.z), fw2, float(x0.w) * fw3))) +
                              fma(float(x1.x), fw4, fma(float(x1.y), fw5, fma(float(x1.z), fw6, float(x1.w) * fw7)));
                }
            }
        }
    }
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
        if (m < m_cnt) acc[m] = simd_sum(acc[m]);
    }
}

// Single-Dispatch M=1 Fused `hc_norm_8192` + `W_down [256, 8192]` + `W_inj [4, 8192]` (`Grid = (33, 1, 1)`)
kernel void sf_rt_hc_norm_down_m1(
    device const bfloat*        H       [[buffer(0)]],
    device const bfloat*        norm_w  [[buffer(1)]],
    device bfloat*              U_out   [[buffer(2)]],
    device const uchar*         w_down  [[buffer(3)]],
    device const bfloat2*       sb_down [[buffer(4)]],
    device const uchar*         w_inj   [[buffer(5)]],
    device const bfloat2*       sb_inj  [[buffer(6)]],
    device bfloat*              m_out   [[buffer(7)]],
    device float*               inj_out [[buffer(8)]],
    constant SfHcParams&        p       [[buffer(9)]],
    constant SfRtHcWeightMeta&  wm      [[buffer(10)]],
    uint2                       tg_id   [[threadgroup_position_in_grid]],
    uint                        sg_id   [[simdgroup_index_in_threadgroup]],
    uint                        lane    [[thread_index_in_simdgroup]]
) {
    // The packed final readout runs independent copies of the
    // single-row reduction, one per slot along grid.y.
    H += tg_id.y * 8192u;
    U_out += tg_id.y * 8192u;
    m_out += tg_id.y * 256u;
    threadgroup float sm_inv_rms[4];

    // Phase 1: SIMD-group `sg_id` (0..3) computes exact `inv_rms` for stream `sg_id` (`2048` elems, 0 cross-SG barriers!)
    const uint s_base = sg_id * 2048u;
    float sq = 0.0f;
    for (uint off = lane * 8u; off < 2048u; off += 256u) {
        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(H + s_base + off + 0u);
        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(H + s_base + off + 4u);
        float fx0 = float(x0.x), fx1 = float(x0.y), fx2 = float(x0.z), fx3 = float(x0.w);
        float fx4 = float(x1.x), fx5 = float(x1.y), fx6 = float(x1.z), fx7 = float(x1.w);
        sq += fma(fx0, fx0, fma(fx1, fx1, fma(fx2, fx2, fx3 * fx3))) +
              fma(fx4, fx4, fma(fx5, fx5, fma(fx6, fx6, fx7 * fx7)));
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm_inv_rms[sg_id] = rsqrt(sq * (1.0f / 2048.0f) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // TGs 0..7 materialize `U_out [1, 8192]` once for `hc_up` (`8 * 128 * 8 = 8192` elems)
    if (tg_id.x < 8u) {
        const uint tid   = sg_id * 32u + lane;
        const uint off   = (tg_id.x * 128u + tid) * 8u;
        const float invr = sm_inv_rms[off >> 11];
        bfloat4 x0 = *reinterpret_cast<device const bfloat4*>(H + off + 0u);
        bfloat4 x1 = *reinterpret_cast<device const bfloat4*>(H + off + 4u);
        bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 0u);
        bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 4u);
        device bfloat4* u_dst = reinterpret_cast<device bfloat4*>(U_out + off);
        u_dst[0] = bfloat4(sf_apply_rmsnorm_zero_centered(x0.x, w0.x, invr),
                           sf_apply_rmsnorm_zero_centered(x0.y, w0.y, invr),
                           sf_apply_rmsnorm_zero_centered(x0.z, w0.z, invr),
                           sf_apply_rmsnorm_zero_centered(x0.w, w0.w, invr));
        u_dst[1] = bfloat4(sf_apply_rmsnorm_zero_centered(x1.x, w1.x, invr),
                           sf_apply_rmsnorm_zero_centered(x1.y, w1.y, invr),
                           sf_apply_rmsnorm_zero_centered(x1.z, w1.z, invr),
                           sf_apply_rmsnorm_zero_centered(x1.w, w1.w, invr));
    }

    // Phase 2: TGs 0..31 compute 2 rows/SG of `W_down [256, 8192]`; TG 32 computes `W_inj [4, 8192]`!
    const bool is_down = (tg_id.x < 32u);
    if (!is_down && (tg_id.x != 32u || p.has_inject == 0u)) return;

    const uint  r0      = is_down ? (tg_id.x * 8u + sg_id * 2u) : sg_id;
    const bool  has_r1  = is_down;
    device const uchar*   w_mat  = is_down ? w_down  : w_inj;
    device const bfloat2* sb_mat = is_down ? sb_down : sb_inj;

    float a0 = 0.0f, a1 = 0.0f;
    if (wm.down_bits == 4u) {
        const uint  gs          = (wm.down_gs != 0u) ? wm.down_gs : 64u;
        const ulong u32_per_row = 1024ul; // 8192 >> 3
        const ulong grp_per_row = ulong(8192u / gs);
        device const uint*    wr0 = reinterpret_cast<device const uint*>(w_mat) + ulong(r0) * u32_per_row;
        device const uint*    wr1 = has_r1 ? (wr0 + u32_per_row) : wr0;
        device const bfloat2* sr0 = sb_mat + ulong(r0) * grp_per_row;
        device const bfloat2* sr1 = has_r1 ? (sr0 + grp_per_row) : sr0;

        for (uint k_wave = 0u; k_wave < 8192u; k_wave += 512u) {
            const uint  k0   = k_wave + lane * 16u;
            const float invr = sm_inv_rms[k0 >> 11];
            const uint  g    = k0 / gs;
            const uint2 pk0  = *reinterpret_cast<device const uint2*>(wr0 + (k0 >> 3));
            const uint2 pk1  = *reinterpret_cast<device const uint2*>(wr1 + (k0 >> 3));
            const bfloat2 sb0 = sr0[g];
            const bfloat2 sb1 = sr1[g];

            bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H + k0 + 0u);
            bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H + k0 + 4u);
            bfloat4 h2 = *reinterpret_cast<device const bfloat4*>(H + k0 + 8u);
            bfloat4 h3 = *reinterpret_cast<device const bfloat4*>(H + k0 + 12u);
            bfloat4 n0 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 0u);
            bfloat4 n1 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 4u);
            bfloat4 n2 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 8u);
            bfloat4 n3 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 12u);

            float fx0  = float(sf_apply_rmsnorm_zero_centered(h0.x, n0.x, invr));
            float fx1  = float(sf_apply_rmsnorm_zero_centered(h0.y, n0.y, invr));
            float fx2  = float(sf_apply_rmsnorm_zero_centered(h0.z, n0.z, invr));
            float fx3  = float(sf_apply_rmsnorm_zero_centered(h0.w, n0.w, invr));
            float fx4  = float(sf_apply_rmsnorm_zero_centered(h1.x, n1.x, invr));
            float fx5  = float(sf_apply_rmsnorm_zero_centered(h1.y, n1.y, invr));
            float fx6  = float(sf_apply_rmsnorm_zero_centered(h1.z, n1.z, invr));
            float fx7  = float(sf_apply_rmsnorm_zero_centered(h1.w, n1.w, invr));
            float fx8  = float(sf_apply_rmsnorm_zero_centered(h2.x, n2.x, invr));
            float fx9  = float(sf_apply_rmsnorm_zero_centered(h2.y, n2.y, invr));
            float fx10 = float(sf_apply_rmsnorm_zero_centered(h2.z, n2.z, invr));
            float fx11 = float(sf_apply_rmsnorm_zero_centered(h2.w, n2.w, invr));
            float fx12 = float(sf_apply_rmsnorm_zero_centered(h3.x, n3.x, invr));
            float fx13 = float(sf_apply_rmsnorm_zero_centered(h3.y, n3.y, invr));
            float fx14 = float(sf_apply_rmsnorm_zero_centered(h3.z, n3.z, invr));
            float fx15 = float(sf_apply_rmsnorm_zero_centered(h3.w, n3.w, invr));

            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7)) +
                          ((fx8 + fx9) + (fx10 + fx11)) + ((fx12 + fx13) + (fx14 + fx15));
            float q0 = fma(fx0, float(pk0.x & 0xFu), fma(fx1, float((pk0.x >> 4) & 0xFu), fma(fx2, float((pk0.x >> 8) & 0xFu), fx3 * float((pk0.x >> 12) & 0xFu)))) +
                       fma(fx4, float((pk0.x >> 16) & 0xFu), fma(fx5, float((pk0.x >> 20) & 0xFu), fma(fx6, float((pk0.x >> 24) & 0xFu), fx7 * float((pk0.x >> 28) & 0xFu)))) +
                       fma(fx8, float(pk0.y & 0xFu), fma(fx9, float((pk0.y >> 4) & 0xFu), fma(fx10, float((pk0.y >> 8) & 0xFu), fx11 * float((pk0.y >> 12) & 0xFu)))) +
                       fma(fx12, float((pk0.y >> 16) & 0xFu), fma(fx13, float((pk0.y >> 20) & 0xFu), fma(fx14, float((pk0.y >> 24) & 0xFu), fx15 * float((pk0.y >> 28) & 0xFu))));
            a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));
            if (has_r1) {
                float q1 = fma(fx0, float(pk1.x & 0xFu), fma(fx1, float((pk1.x >> 4) & 0xFu), fma(fx2, float((pk1.x >> 8) & 0xFu), fx3 * float((pk1.x >> 12) & 0xFu)))) +
                           fma(fx4, float((pk1.x >> 16) & 0xFu), fma(fx5, float((pk1.x >> 20) & 0xFu), fma(fx6, float((pk1.x >> 24) & 0xFu), fx7 * float((pk1.x >> 28) & 0xFu)))) +
                           fma(fx8, float(pk1.y & 0xFu), fma(fx9, float((pk1.y >> 4) & 0xFu), fma(fx10, float((pk1.y >> 8) & 0xFu), fx11 * float((pk1.y >> 12) & 0xFu)))) +
                           fma(fx12, float((pk1.y >> 16) & 0xFu), fma(fx13, float((pk1.y >> 20) & 0xFu), fma(fx14, float((pk1.y >> 24) & 0xFu), fx15 * float((pk1.y >> 28) & 0xFu))));
                a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
            }
        }
    } else if (wm.down_bits == 8u) {
        const uint  gs          = (wm.down_gs != 0u) ? wm.down_gs : 64u;
        const ulong u32_per_row = 2048ul;
        const ulong grp_per_row = ulong(8192u / gs);
        device const uint*    wr0 = reinterpret_cast<device const uint*>(w_mat) + ulong(r0) * u32_per_row;
        device const uint*    wr1 = has_r1 ? (wr0 + u32_per_row) : wr0;
        device const bfloat2* sr0 = sb_mat + ulong(r0) * grp_per_row;
        device const bfloat2* sr1 = has_r1 ? (sr0 + grp_per_row) : sr0;

        for (uint k0 = lane * 8u; k0 < 8192u; k0 += 256u) {
            const float invr = sm_inv_rms[k0 >> 11];
            const uint  g    = k0 / gs;
            const uint2 pk0  = *reinterpret_cast<device const uint2*>(wr0 + (k0 >> 2));
            const uint2 pk1  = *reinterpret_cast<device const uint2*>(wr1 + (k0 >> 2));
            const bfloat2 sb0 = sr0[g];
            const bfloat2 sb1 = sr1[g];
            bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H + k0 + 0u);
            bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H + k0 + 4u);
            bfloat4 n0 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 0u);
            bfloat4 n1 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 4u);
            float fx0 = float(sf_apply_rmsnorm_zero_centered(h0.x, n0.x, invr));
            float fx1 = float(sf_apply_rmsnorm_zero_centered(h0.y, n0.y, invr));
            float fx2 = float(sf_apply_rmsnorm_zero_centered(h0.z, n0.z, invr));
            float fx3 = float(sf_apply_rmsnorm_zero_centered(h0.w, n0.w, invr));
            float fx4 = float(sf_apply_rmsnorm_zero_centered(h1.x, n1.x, invr));
            float fx5 = float(sf_apply_rmsnorm_zero_centered(h1.y, n1.y, invr));
            float fx6 = float(sf_apply_rmsnorm_zero_centered(h1.z, n1.z, invr));
            float fx7 = float(sf_apply_rmsnorm_zero_centered(h1.w, n1.w, invr));
            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
            float q0 = fma(fx0, float(pk0.x & 0xFFu), fma(fx1, float((pk0.x >> 8) & 0xFFu), fma(fx2, float((pk0.x >> 16) & 0xFFu), fx3 * float((pk0.x >> 24) & 0xFFu)))) +
                       fma(fx4, float(pk0.y & 0xFFu), fma(fx5, float((pk0.y >> 8) & 0xFFu), fma(fx6, float((pk0.y >> 16) & 0xFFu), fx7 * float((pk0.y >> 24) & 0xFFu))));
            a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));
            if (has_r1) {
                float q1 = fma(fx0, float(pk1.x & 0xFFu), fma(fx1, float((pk1.x >> 8) & 0xFFu), fma(fx2, float((pk1.x >> 16) & 0xFFu), fx3 * float((pk1.x >> 24) & 0xFFu)))) +
                           fma(fx4, float(pk1.y & 0xFFu), fma(fx5, float((pk1.y >> 8) & 0xFFu), fma(fx6, float((pk1.y >> 16) & 0xFFu), fx7 * float((pk1.y >> 24) & 0xFFu))));
                a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
            }
        }
    } else {
        device const bfloat* wr0 = reinterpret_cast<device const bfloat*>(w_mat) + ulong(r0) * 8192ul;
        device const bfloat* wr1 = has_r1 ? (wr0 + 8192ul) : wr0;
        for (uint k0 = lane * 8u; k0 < 8192u; k0 += 256u) {
            const float invr = sm_inv_rms[k0 >> 11];
            bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H + k0 + 0u);
            bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H + k0 + 4u);
            bfloat4 n0 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 0u);
            bfloat4 n1 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 4u);
            float fx0 = float(sf_apply_rmsnorm_zero_centered(h0.x, n0.x, invr));
            float fx1 = float(sf_apply_rmsnorm_zero_centered(h0.y, n0.y, invr));
            float fx2 = float(sf_apply_rmsnorm_zero_centered(h0.z, n0.z, invr));
            float fx3 = float(sf_apply_rmsnorm_zero_centered(h0.w, n0.w, invr));
            float fx4 = float(sf_apply_rmsnorm_zero_centered(h1.x, n1.x, invr));
            float fx5 = float(sf_apply_rmsnorm_zero_centered(h1.y, n1.y, invr));
            float fx6 = float(sf_apply_rmsnorm_zero_centered(h1.z, n1.z, invr));
            float fx7 = float(sf_apply_rmsnorm_zero_centered(h1.w, n1.w, invr));
            bfloat4 w00 = *reinterpret_cast<device const bfloat4*>(wr0 + k0 + 0u);
            bfloat4 w01 = *reinterpret_cast<device const bfloat4*>(wr0 + k0 + 4u);
            a0 += fma(fx0, float(w00.x), fma(fx1, float(w00.y), fma(fx2, float(w00.z), fx3 * float(w00.w)))) +
                  fma(fx4, float(w01.x), fma(fx5, float(w01.y), fma(fx6, float(w01.z), fx7 * float(w01.w))));
            if (has_r1) {
                bfloat4 w10 = *reinterpret_cast<device const bfloat4*>(wr1 + k0 + 0u);
                bfloat4 w11 = *reinterpret_cast<device const bfloat4*>(wr1 + k0 + 4u);
                a1 += fma(fx0, float(w10.x), fma(fx1, float(w10.y), fma(fx2, float(w10.z), fx3 * float(w10.w)))) +
                      fma(fx4, float(w11.x), fma(fx5, float(w11.y), fma(fx6, float(w11.z), fx7 * float(w11.w))));
            }
        }
    }

    const float v0 = simd_sum(a0);
    const float v1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        if (is_down) {
            m_out[r0]      = bfloat(sf_silu(0.25f * v0));
            m_out[r0 + 1u] = bfloat(sf_silu(0.25f * v1));
        } else {
            inj_out[r0] = float(bfloat(2.0f * sf_sigmoid(0.25f * v0)));
        }
    }
}

// Register-resident K = 256. Each tg.y handles an independent row, including compact verify up to M=8.
kernel void sf_rt_hc_up_m1_to_3(
    device const bfloat*        U         [[buffer(0)]],
    device const bfloat*        m_in      [[buffer(1)]],
    device const uchar*         w_up      [[buffer(2)]],
    device const bfloat2*       sb_up     [[buffer(3)]],
    device bfloat*              mixed_out [[buffer(4)]],
    constant SfHcParams&        p         [[buffer(5)]],
    constant SfRtHcWeightMeta&  wm        [[buffer(6)]],
    device bfloat*              taps      [[buffer(7)]],
    uint2                       tg_id     [[threadgroup_position_in_grid]],
    uint                        sg_id     [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]]
) {
    const uint d0  = tg_id.x * 8u + sg_id * 2u;
    const uint row = tg_id.y;
    if (d0 >= 2048u || row >= p.M) return;

    const uint k0 = lane * 8u;
    device const bfloat* mp = m_in + ulong(row) * 256ul + k0;
    bfloat4 m0 = *reinterpret_cast<device const bfloat4*>(mp + 0u);
    bfloat4 m1 = *reinterpret_cast<device const bfloat4*>(mp + 4u);
    const float fx0 = float(m0.x), fx1 = float(m0.y), fx2 = float(m0.z), fx3 = float(m0.w);
    const float fx4 = float(m1.x), fx5 = float(m1.y), fx6 = float(m1.z), fx7 = float(m1.w);
    const float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));

    float mix0 = 0.0f, mix1 = 0.0f;
    if (wm.up_bits == 4u) {
        const uint  gs          = (wm.up_gs != 0u) ? wm.up_gs : 64u;
        const ulong grp_per_row = ulong(256u / gs);
        const uint  g           = k0 / gs;
        const uint  w_col       = lane; // k0 >> 3 (32 uint32_t per row of K=256!)
        device const uint* w_u32 = reinterpret_cast<device const uint*>(w_up);

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const ulong r_a = ulong(s * 2048u + d0);
            const ulong r_b = r_a + 1ul;
            const uint  pk0 = w_u32[r_a * 32ul + w_col];
            const uint  pk1 = w_u32[r_b * 32ul + w_col];
            const bfloat2 sb0 = sb_up[r_a * grp_per_row + g];
            const bfloat2 sb1 = sb_up[r_b * grp_per_row + g];

            float q0 = fma(fx0, float(pk0 & 0xFu), fma(fx1, float((pk0 >> 4) & 0xFu), fma(fx2, float((pk0 >> 8) & 0xFu), fx3 * float((pk0 >> 12) & 0xFu)))) +
                       fma(fx4, float((pk0 >> 16) & 0xFu), fma(fx5, float((pk0 >> 20) & 0xFu), fma(fx6, float((pk0 >> 24) & 0xFu), fx7 * float((pk0 >> 28) & 0xFu))));
            float q1 = fma(fx0, float(pk1 & 0xFu), fma(fx1, float((pk1 >> 4) & 0xFu), fma(fx2, float((pk1 >> 8) & 0xFu), fx3 * float((pk1 >> 12) & 0xFu)))) +
                       fma(fx4, float((pk1 >> 16) & 0xFu), fma(fx5, float((pk1 >> 20) & 0xFu), fma(fx6, float((pk1 >> 24) & 0xFu), fx7 * float((pk1 >> 28) & 0xFu))));
            const float dot0 = simd_sum(fma(q0, float(sb0.x), x_sum * float(sb0.y)));
            const float dot1 = simd_sum(fma(q1, float(sb1.x), x_sum * float(sb1.y)));
            if (lane == 0u) {
                mix0 = fma(float(bfloat(sf_sigmoid(dot0))), float(U[ulong(row) * 8192ul + r_a]), mix0);
                mix1 = fma(float(bfloat(sf_sigmoid(dot1))), float(U[ulong(row) * 8192ul + r_b]), mix1);
            }
        }
    } else if (wm.up_bits == 8u) {
        const uint  gs          = (wm.up_gs != 0u) ? wm.up_gs : 64u;
        const ulong grp_per_row = ulong(256u / gs);
        const uint  g           = k0 / gs;
        device const uint* w_u32 = reinterpret_cast<device const uint*>(w_up);

        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const ulong r_a = ulong(s * 2048u + d0);
            const ulong r_b = r_a + 1ul;
            const uint2 pk0 = *reinterpret_cast<device const uint2*>(w_u32 + r_a * 64ul + (k0 >> 2));
            const uint2 pk1 = *reinterpret_cast<device const uint2*>(w_u32 + r_b * 64ul + (k0 >> 2));
            const bfloat2 sb0 = sb_up[r_a * grp_per_row + g];
            const bfloat2 sb1 = sb_up[r_b * grp_per_row + g];

            float q0 = fma(fx0, float(pk0.x & 0xFFu), fma(fx1, float((pk0.x >> 8) & 0xFFu), fma(fx2, float((pk0.x >> 16) & 0xFFu), fx3 * float((pk0.x >> 24) & 0xFFu)))) +
                       fma(fx4, float(pk0.y & 0xFFu), fma(fx5, float((pk0.y >> 8) & 0xFFu), fma(fx6, float((pk0.y >> 16) & 0xFFu), fx7 * float((pk0.y >> 24) & 0xFFu))));
            float q1 = fma(fx0, float(pk1.x & 0xFFu), fma(fx1, float((pk1.x >> 8) & 0xFFu), fma(fx2, float((pk1.x >> 16) & 0xFFu), fx3 * float((pk1.x >> 24) & 0xFFu)))) +
                       fma(fx4, float(pk1.y & 0xFFu), fma(fx5, float((pk1.y >> 8) & 0xFFu), fma(fx6, float((pk1.y >> 16) & 0xFFu), fx7 * float((pk1.y >> 24) & 0xFFu))));
            const float dot0 = simd_sum(fma(q0, float(sb0.x), x_sum * float(sb0.y)));
            const float dot1 = simd_sum(fma(q1, float(sb1.x), x_sum * float(sb1.y)));
            if (lane == 0u) {
                mix0 = fma(float(bfloat(sf_sigmoid(dot0))), float(U[ulong(row) * 8192ul + r_a]), mix0);
                mix1 = fma(float(bfloat(sf_sigmoid(dot1))), float(U[ulong(row) * 8192ul + r_b]), mix1);
            }
        }
    } else {
        device const bfloat* w_bf = reinterpret_cast<device const bfloat*>(w_up);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const ulong r_a = ulong(s * 2048u + d0);
            const ulong r_b = r_a + 1ul;
            bfloat4 w00 = *reinterpret_cast<device const bfloat4*>(w_bf + r_a * 256ul + k0 + 0u);
            bfloat4 w01 = *reinterpret_cast<device const bfloat4*>(w_bf + r_a * 256ul + k0 + 4u);
            bfloat4 w10 = *reinterpret_cast<device const bfloat4*>(w_bf + r_b * 256ul + k0 + 0u);
            bfloat4 w11 = *reinterpret_cast<device const bfloat4*>(w_bf + r_b * 256ul + k0 + 4u);
            const float dot0 = simd_sum(fma(fx0, float(w00.x), fma(fx1, float(w00.y), fma(fx2, float(w00.z), fx3 * float(w00.w)))) +
                                        fma(fx4, float(w01.x), fma(fx5, float(w01.y), fma(fx6, float(w01.z), fx7 * float(w01.w)))));
            const float dot1 = simd_sum(fma(fx0, float(w10.x), fma(fx1, float(w10.y), fma(fx2, float(w10.z), fx3 * float(w10.w)))) +
                                        fma(fx4, float(w11.x), fma(fx5, float(w11.y), fma(fx6, float(w11.z), fx7 * float(w11.w)))));
            if (lane == 0u) {
                mix0 = fma(float(bfloat(sf_sigmoid(dot0))), float(U[ulong(row) * 8192ul + r_a]), mix0);
                mix1 = fma(float(bfloat(sf_sigmoid(dot1))), float(U[ulong(row) * 8192ul + r_b]), mix1);
            }
        }
    }

    if (lane == 0u) {
        const bfloat a = bfloat(0.25f * mix0);
        const bfloat b = bfloat(0.25f * mix1);
        mixed_out[ulong(row) * 2048ul + d0]      = a;
        mixed_out[ulong(row) * 2048ul + d0 + 1u] = b;
        if (p.capture_slot < 5u) {
            const ulong base = (ulong(row) * 5ul + p.capture_slot) * 2048ul + d0;
            taps[base] = a;
            taps[base + 1ul] = b;
        }
    }
}

// Two BF16 verify rows use the same weights. Preserve the single-row
// lane partition, dot reduction and BF16 gate rounding for each stream.
SF_INLINE float sf_rt_hc_dot8(float4 x, float4 y, float4 a, float4 b) {
    return simd_sum(fma(x.x, a.x, fma(x.y, a.y, fma(x.z, a.z, x.w * a.w))) +
                    fma(y.x, b.x, fma(y.y, b.y, fma(y.z, b.z, y.w * b.w))));
}

kernel void sf_rt_hc_up_pair_bf16(
    device const bfloat* U         [[buffer(0)]],
    device const bfloat4* m       [[buffer(1)]],
    device const bfloat4* w       [[buffer(2)]],
    device bfloat* mixed_out      [[buffer(4)]],
    constant SfHcParams& p        [[buffer(5)]],
    device bfloat* taps           [[buffer(7)]],
    uint2 tg                      [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    const uint d = tg.x * 8u + sg * 2u;
    const uint first = tg.y * 2u;
    if (d >= 2048u || first >= p.M) return;
    const uint k = lane * 2u; // two bfloat4 loads per lane
    float4 lo[2], hi[2];
    float2 mix[2] = {};
    #pragma unroll
    for (uint j = 0; j < 2u; ++j) {
        const uint offset = min(first + j, p.M - 1u) * 64u + k;
        lo[j] = float4(m[offset]);
        hi[j] = float4(m[offset + 1u]);
    }

    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const uint r = s * 2048u + d;
        const uint base = r * 64u + k;
        const float4 a = float4(w[base]), b = float4(w[base + 1u]);
        const float4 c = float4(w[base + 64u]), e = float4(w[base + 65u]);
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            const float g0 = sf_rt_hc_dot8(lo[j], hi[j], a, b);
            const float g1 = sf_rt_hc_dot8(lo[j], hi[j], c, e);
            if (lane == 0u && first + j < p.M) {
                const uint off = (first + j) * 8192u + r;
                mix[j].x = fma(float(bfloat(sf_sigmoid(g0))), float(U[off]), mix[j].x);
                mix[j].y = fma(float(bfloat(sf_sigmoid(g1))), float(U[off + 1u]), mix[j].y);
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint j = 0; j < 2u; ++j) {
            const uint row = first + j;
            if (row < p.M) {
                const bfloat a = bfloat(0.25f * mix[j].x);
                const bfloat b = bfloat(0.25f * mix[j].y);
                mixed_out[row * 2048u + d] = a;
                mixed_out[row * 2048u + d + 1u] = b;
                if (p.capture_slot < 5u) {
                    const uint base = (row * 5u + p.capture_slot) * 2048u + d;
                    taps[base] = a;
                    taps[base + 1u] = b;
                }
            }
        }
    }
}

// Single-Dispatch Fused Warp-Shuffle Router Top-8 Softmax + Deterministic CSR (`M <= 32`)
kernel void sf_rt_moe_topk_csr(
    device const float*   router_logits    [[buffer(0)]],
    device uint32_t*      active_experts   [[buffer(1)]],
    device uint32_t*      expert_offsets   [[buffer(2)]],
    device uint32_t*      csr_row_indices  [[buffer(3)]],
    device uint32_t*      csr_slot_indices [[buffer(4)]],
    device float*         csr_weights      [[buffer(5)]],
    device uint32_t*      indirect_args    [[buffer(6)]],
    constant SfMoeParams& p                [[buffer(7)]],
    uint                  tid              [[thread_index_in_threadgroup]],
    uint                  sg_id            [[simdgroup_index_in_threadgroup]],
    uint                  lane             [[thread_index_in_simdgroup]]
) {
    threadgroup float       sm_sg_v[8];
    threadgroup uint        sm_sg_i[8];
    threadgroup float       sm_win_p[8];
    threadgroup uint        tg_ids[32 * 8];
    threadgroup float       tg_w[32 * 8];
    threadgroup atomic_uint sm_cnt[256];
    threadgroup uint        sm_off[256];

    atomic_store_explicit(&sm_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint M = p.M;
    const uint K = min(p.top_k, 8u);

    for (uint row = 0u; row < M; ++row) {
        const float r = (tid < 256u) ? float(bfloat(router_logits[ulong(row) * 256ul + tid])) : -INFINITY;
        const float sg_mx = simd_max(r);
        if (lane == 0u) sm_sg_v[sg_id] = sg_mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float max_r = max(max(max(sm_sg_v[0], sm_sg_v[1]), max(sm_sg_v[2], sm_sg_v[3])),
                                max(max(sm_sg_v[4], sm_sg_v[5]), max(sm_sg_v[6], sm_sg_v[7])));
        const float ex = (tid < 256u) ? exp(r - max_r) : 0.0f;
        const float sg_sm = simd_sum(ex);
        if (lane == 0u) sm_sg_v[sg_id] = sg_sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float sum_ex = (sm_sg_v[0] + sm_sg_v[1]) + (sm_sg_v[2] + sm_sg_v[3]) +
                             (sm_sg_v[4] + sm_sg_v[5]) + (sm_sg_v[6] + sm_sg_v[7]);
        float my_prob = (tid < 256u) ? float(bfloat(ex / max(sum_ex, 1e-20f))) : -INFINITY;

        for (uint k = 0u; k < K; ++k) {
            float bv = my_prob;
            uint  bi = tid;
            #pragma unroll
            for (uint mask = 16u; mask > 0u; mask >>= 1u) {
                const float ov = simd_shuffle_xor(bv, mask);
                const uint  oi = simd_shuffle_xor(bi, mask);
                if (ov > bv || (ov == bv && oi > bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0u) { sm_sg_v[sg_id] = bv; sm_sg_i[sg_id] = bi; }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float win_v = sm_sg_v[0];
            uint  win_i = sm_sg_i[0];
            #pragma unroll
            for (uint s = 1u; s < 8u; ++s) {
                const float sv = sm_sg_v[s];
                const uint  si = sm_sg_i[s];
                if (sv > win_v || (sv == win_v && si > win_i)) { win_v = sv; win_i = si; }
            }
            if (tid == 0u) {
                tg_ids[row * K + k] = win_i;
                sm_win_p[k]         = win_v;
                atomic_fetch_add_explicit(&sm_cnt[win_i], 1u, memory_order_relaxed);
            }
            if (tid == win_i) my_prob = -1.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid < K) {
            float sum_top = 0.0f;
            for (uint j = 0u; j < K; ++j) sum_top += sm_win_p[j];
            const float denom = float(bfloat(max(sum_top, 1e-20f)));
            tg_w[row * K + tid] = float(bfloat(sm_win_p[tid] / denom));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint n_act = 0u, cur_off = 0u, max_b = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            const uint c = atomic_load_explicit(&sm_cnt[e], memory_order_relaxed);
            if (c > 0u) {
                active_experts[n_act] = e;
                expert_offsets[n_act] = cur_off;
                sm_off[e] = cur_off;
                cur_off += c;
                if (c > max_b) max_b = c;
                ++n_act;
            } else {
                sm_off[e] = 0xFFFFFFFFu;
            }
        }
        expert_offsets[n_act] = cur_off;
        const uint m_tiles = (max_b + 7u) >> 3;
        const uint up_x    = (p.inter_size + 31u) >> 5;
        const uint down_x  = (p.hidden_size + 31u) >> 5;
        indirect_args[0] = (n_act > 0u) ? up_x    : 0u;
        indirect_args[1] = (n_act > 0u) ? m_tiles : 0u;
        indirect_args[2] = n_act;
        indirect_args[3] = n_act;
        indirect_args[4] = (n_act > 0u) ? down_x  : 0u;
        indirect_args[5] = (n_act > 0u) ? m_tiles : 0u;
        indirect_args[6] = n_act;
        indirect_args[7] = max_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sm_off[tid] != 0xFFFFFFFFu) {
        uint dst = sm_off[tid];
        const uint total_assign = M * K;
        for (uint idx = 0u; idx < total_assign; ++idx) {
            if (tg_ids[idx] == tid) {
                csr_row_indices[dst]  = idx / K;
                csr_slot_indices[dst] = idx;
                csr_weights[dst]      = tg_w[idx];
                ++dst;
            }
        }
    }
}

// Register-Resident `K = 512` (`16` floats/lane, ZERO K-loop!) Shared Down + 8-Slot Combine (`M = 1..3`)
kernel void sf_rt_sh_down_m1_to_3(
    device const bfloat*             sh_inter     [[buffer(0)]],
    device const float*              sh_scale     [[buffer(1)]],
    device const uchar*              sh_down_rm   [[buffer(2)]],
    device const bfloat2*            sh_down_sb   [[buffer(3)]],
    device const bfloat*             routed_slots [[buffer(4)]],
    device bfloat*                   moe_out      [[buffer(5)]],
    constant SfRtSharedExpertParams& sp           [[buffer(6)]],
    uint2                            tg_id        [[threadgroup_position_in_grid]],
    uint                             sg_id        [[simdgroup_index_in_threadgroup]],
    uint                             lane         [[thread_index_in_simdgroup]]
) {
    const uint n0  = tg_id.x * 16u + sg_id * 4u;
    const uint row = tg_id.y;
    if (n0 >= 2048u || row >= sp.M) return;

    const uint k_lo = lane * 8u;
    const uint k_hi = 256u + lane * 8u;
    device const bfloat* xp = sh_inter + ulong(row) * 512ul;
    bfloat4 xl0 = *reinterpret_cast<device const bfloat4*>(xp + k_lo + 0u);
    bfloat4 xl1 = *reinterpret_cast<device const bfloat4*>(xp + k_lo + 4u);
    bfloat4 xh0 = *reinterpret_cast<device const bfloat4*>(xp + k_hi + 0u);
    bfloat4 xh1 = *reinterpret_cast<device const bfloat4*>(xp + k_hi + 4u);

    const float fl0 = float(xl0.x), fl1 = float(xl0.y), fl2 = float(xl0.z), fl3 = float(xl0.w);
    const float fl4 = float(xl1.x), fl5 = float(xl1.y), fl6 = float(xl1.z), fl7 = float(xl1.w);
    const float fh0 = float(xh0.x), fh1 = float(xh0.y), fh2 = float(xh0.z), fh3 = float(xh0.w);
    const float fh4 = float(xh1.x), fh5 = float(xh1.y), fh6 = float(xh1.z), fh7 = float(xh1.w);
    const float sum_lo = ((fl0 + fl1) + (fl2 + fl3)) + ((fl4 + fl5) + (fl6 + fl7));
    const float sum_hi = ((fh0 + fh1) + (fh2 + fh3)) + ((fh4 + fh5) + (fh6 + fh7));
    const float sc_row = sh_scale[row];

    #pragma unroll
    for (uint sub = 0u; sub < 4u; ++sub) {
        const uint n = n0 + sub;
        float acc = 0.0f;
        if (sp.mlp_bits == 4u) {
            const uint  gs          = (sp.mlp_gs != 0u) ? sp.mlp_gs : 64u;
            const ulong grp_per_row = ulong(512u / gs);
            device const uint*    wr  = reinterpret_cast<device const uint*>(sh_down_rm) + ulong(n) * 64ul;
            device const bfloat2* sbr = sh_down_sb + ulong(n) * grp_per_row;
            const uint pk_lo = wr[lane];
            const uint pk_hi = wr[32u + lane];
            const bfloat2 sb_lo = sbr[k_lo / gs];
            const bfloat2 sb_hi = sbr[k_hi / gs];

            float ql = fma(fl0, float(pk_lo & 0xFu), fma(fl1, float((pk_lo >> 4) & 0xFu), fma(fl2, float((pk_lo >> 8) & 0xFu), fl3 * float((pk_lo >> 12) & 0xFu)))) +
                       fma(fl4, float((pk_lo >> 16) & 0xFu), fma(fl5, float((pk_lo >> 20) & 0xFu), fma(fl6, float((pk_lo >> 24) & 0xFu), fl7 * float((pk_lo >> 28) & 0xFu))));
            float qh = fma(fh0, float(pk_hi & 0xFu), fma(fh1, float((pk_hi >> 4) & 0xFu), fma(fh2, float((pk_hi >> 8) & 0xFu), fh3 * float((pk_hi >> 12) & 0xFu)))) +
                       fma(fh4, float((pk_hi >> 16) & 0xFu), fma(fh5, float((pk_hi >> 20) & 0xFu), fma(fh6, float((pk_hi >> 24) & 0xFu), fh7 * float((pk_hi >> 28) & 0xFu))));
            acc = simd_sum(fma(ql, float(sb_lo.x), sum_lo * float(sb_lo.y)) +
                           fma(qh, float(sb_hi.x), sum_hi * float(sb_hi.y)));
        } else if (sp.mlp_bits == 8u) {
            const uint  gs          = (sp.mlp_gs != 0u) ? sp.mlp_gs : 64u;
            const ulong grp_per_row = ulong(512u / gs);
            device const uint*    wr  = reinterpret_cast<device const uint*>(sh_down_rm) + ulong(n) * 128ul;
            device const bfloat2* sbr = sh_down_sb + ulong(n) * grp_per_row;
            const uint2 pkl = *reinterpret_cast<device const uint2*>(wr + (k_lo >> 2));
            const uint2 pkh = *reinterpret_cast<device const uint2*>(wr + (k_hi >> 2));
            const bfloat2 sbl = sbr[k_lo / gs];
            const bfloat2 sbh = sbr[k_hi / gs];
            float ql = fma(fl0, float(pkl.x & 0xFFu), fma(fl1, float((pkl.x >> 8) & 0xFFu), fma(fl2, float((pkl.x >> 16) & 0xFFu), fl3 * float((pkl.x >> 24) & 0xFFu)))) +
                       fma(fl4, float(pkl.y & 0xFFu), fma(fl5, float((pkl.y >> 8) & 0xFFu), fma(fl6, float((pkl.y >> 16) & 0xFFu), fl7 * float((pkl.y >> 24) & 0xFFu))));
            float qh = fma(fh0, float(pkh.x & 0xFFu), fma(fh1, float((pkh.x >> 8) & 0xFFu), fma(fh2, float((pkh.x >> 16) & 0xFFu), fh3 * float((pkh.x >> 24) & 0xFFu)))) +
                       fma(fh4, float(pkh.y & 0xFFu), fma(fh5, float((pkh.y >> 8) & 0xFFu), fma(fh6, float((pkh.y >> 16) & 0xFFu), fh7 * float((pkh.y >> 24) & 0xFFu))));
            acc = simd_sum(fma(ql, float(sbl.x), sum_lo * float(sbl.y)) +
                           fma(qh, float(sbh.x), sum_hi * float(sbh.y)));
        } else {
            device const bfloat* wr = reinterpret_cast<device const bfloat*>(sh_down_rm) + ulong(n) * 512ul;
            bfloat4 wl0 = *reinterpret_cast<device const bfloat4*>(wr + k_lo + 0u);
            bfloat4 wl1 = *reinterpret_cast<device const bfloat4*>(wr + k_lo + 4u);
            bfloat4 wh0 = *reinterpret_cast<device const bfloat4*>(wr + k_hi + 0u);
            bfloat4 wh1 = *reinterpret_cast<device const bfloat4*>(wr + k_hi + 4u);
            acc = simd_sum(fma(fl0, float(wl0.x), fma(fl1, float(wl0.y), fma(fl2, float(wl0.z), fl3 * float(wl0.w)))) +
                           fma(fl4, float(wl1.x), fma(fl5, float(wl1.y), fma(fl6, float(wl1.z), fl7 * float(wl1.w)))) +
                           fma(fh0, float(wh0.x), fma(fh1, float(wh0.y), fma(fh2, float(wh0.z), fh3 * float(wh0.w)))) +
                           fma(fh4, float(wh1.x), fma(fh5, float(wh1.y), fma(fh6, float(wh1.z), fh7 * float(wh1.w)))));
        }
        if (lane == 0u) {
            float total = float(bfloat(acc)) * sc_row;
            for (uint k = 0u; k < sp.top_k_routed; ++k) {
                total += float(routed_slots[(ulong(row) * sp.top_k_routed + k) * 2048ul + n]);
            }
            moe_out[ulong(row) * 2048ul + n] = bfloat(total);
        }
    }
}

// 80-Core Parallel Two-Stage Exact Top-16 Extractor (`[N_rows, 248320]` -> `[N_rows, 16]`, ascending ID tie-break)
kernel void sf_rt_dflash_top16_s1(
    device const float* logits_in   [[buffer(0)]],
    device int32_t*     s1_ids_out  [[buffer(1)]],
    device float*       s1_vals_out [[buffer(2)]],
    constant uint2&     cfg         [[buffer(3)]], // {N_rows, vocab_size=248320}
    uint2               tg_pos      [[threadgroup_position_in_grid]],
    uint                tid         [[thread_index_in_threadgroup]],
    uint                sg_id       [[simdgroup_index_in_threadgroup]],
    uint                lane        [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_chunk[4096];
    threadgroup float sm_sg_v[8];
    threadgroup uint  sm_sg_i[8];

    const uint chunk = tg_pos.x; // 0..63
    const uint row   = tg_pos.y; // 0..N_rows-1
    if (chunk >= 64u || row >= cfg.x) return;

    const uint V       = cfg.y;
    const uint c_size  = (V + 63u) >> 6; // 3880 for V=248320
    const uint v_start = chunk * c_size;
    const uint v_count = (v_start < V) ? min(c_size, V - v_start) : 0u;

    device const float* row_ptr = logits_in + ulong(row) * ulong(V) + ulong(v_start);
    for (uint i = tid; i < v_count; i += 256u) {
        sm_chunk[i] = row_ptr[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong out_base = ulong(row) * 1024ul + ulong(chunk) * 16ul;
    for (uint k = 0u; k < 16u; ++k) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint i = tid; i < v_count; i += 256u) {
            const float cv = sm_chunk[i];
            if (cv > bv || (cv == bv && i < bi)) { bv = cv; bi = i; }
        }
        #pragma unroll
        for (uint mask = 16u; mask > 0u; mask >>= 1u) {
            const float ov = simd_shuffle_xor(bv, mask);
            const uint  oi = simd_shuffle_xor(bi, mask);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { sm_sg_v[sg_id] = bv; sm_sg_i[sg_id] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float wv = sm_sg_v[0];
            uint  wi = sm_sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                const float sv = sm_sg_v[s];
                const uint  si = sm_sg_i[s];
                if (sv > wv || (sv == wv && si < wi)) { wv = sv; wi = si; }
            }
            if (wi < v_count) {
                s1_ids_out[out_base + k]  = int32_t(v_start + wi);
                s1_vals_out[out_base + k] = wv;
                sm_chunk[wi]              = -INFINITY;
            } else {
                s1_ids_out[out_base + k]  = 0;
                s1_vals_out[out_base + k] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sf_rt_dflash_top16_s2(
    device const int32_t* s1_ids_in      [[buffer(0)]],
    device const float*   s1_vals_in     [[buffer(1)]],
    device int32_t*       top16_ids_out  [[buffer(2)]],
    device float*         top16_vals_out [[buffer(3)]],
    constant uint&        N_rows         [[buffer(4)]],
    uint                  row            [[threadgroup_position_in_grid]],
    uint                  tid            [[thread_index_in_threadgroup]],
    uint                  sg_id          [[simdgroup_index_in_threadgroup]],
    uint                  lane           [[thread_index_in_simdgroup]]
) {
    threadgroup float   sm_v[1024];
    threadgroup int32_t sm_i[1024];
    threadgroup float   sm_sg_v[8];
    threadgroup int32_t sm_sg_i[8];
    threadgroup uint    sm_sg_p[8];

    if (row >= N_rows) return;
    const ulong in_base = ulong(row) * 1024ul;
    for (uint i = tid; i < 1024u; i += 256u) {
        sm_v[i] = s1_vals_in[in_base + i];
        sm_i[i] = s1_ids_in[in_base + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong out_base = ulong(row) * 16ul;
    for (uint k = 0u; k < 16u; ++k) {
        float   bv = -INFINITY;
        int32_t bi = 0x7FFFFFFF;
        uint    bp = 0xFFFFFFFFu;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint    idx = tid + j * 256u;
            const float   cv  = sm_v[idx];
            const int32_t ci  = sm_i[idx];
            if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; bp = idx; }
        }
        #pragma unroll
        for (uint mask = 16u; mask > 0u; mask >>= 1u) {
            const float   ov = simd_shuffle_xor(bv, mask);
            const int32_t oi = simd_shuffle_xor(bi, mask);
            const uint    op = simd_shuffle_xor(bp, mask);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
        }
        if (lane == 0u) { sm_sg_v[sg_id] = bv; sm_sg_i[sg_id] = bi; sm_sg_p[sg_id] = bp; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float   wv = sm_sg_v[0];
            int32_t wi = sm_sg_i[0];
            uint    wp = sm_sg_p[0];
            for (uint s = 1u; s < 8u; ++s) {
                const float   sv = sm_sg_v[s];
                const int32_t si = sm_sg_i[s];
                if (sv > wv || (sv == wv && si < wi)) { wv = sv; wi = si; wp = sm_sg_p[s]; }
            }
            top16_ids_out[out_base + k]  = wi;
            top16_vals_out[out_base + k] = wv;
            if (wp < 1024u) sm_v[wp] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sf_rt_hc_down_fast(
    device const bfloat*        U       [[buffer(0)]],
    device const uchar*         w_down  [[buffer(1)]],
    device const bfloat2*       sb_down [[buffer(2)]],
    device const uchar*         w_inj   [[buffer(3)]],
    device const bfloat2*       sb_inj  [[buffer(4)]],
    device bfloat*              m_out   [[buffer(5)]],
    device float*               inj_out [[buffer(6)]],
    constant SfHcParams&        p       [[buffer(7)]],
    constant SfRtHcWeightMeta&  wm      [[buffer(8)]],
    uint2                       tg_id   [[threadgroup_position_in_grid]],
    uint                        sg_id   [[simdgroup_index_in_threadgroup]],
    uint                        lane    [[thread_index_in_simdgroup]]
) {
    const uint m_base = tg_id.y * 8u;
    if (m_base >= p.M) return;
    const uint m_cnt    = min(8u, p.M - m_base);
    const bool bf16_deq = false;
    device const bfloat* u_base = U + ulong(m_base) * 8192ul;

    if (tg_id.x < 64u) {
        const uint r = tg_id.x * 4u + sg_id;
        float acc[8];
        sf_rt_dot_rows_unrolled(u_base, 8192u, m_cnt, bf16_deq, w_down, sb_down, ulong(r), 8192u, wm.down_bits, wm.down_gs, lane, acc);
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                if (m < m_cnt) m_out[ulong(m_base + m) * 256ul + r] = bfloat(sf_silu(0.25f * acc[m]));
            }
        }
    } else if (tg_id.x == 64u && p.has_inject != 0u) {
        const uint s = sg_id;
        float acc[8];
        sf_rt_dot_rows_unrolled(u_base, 8192u, m_cnt, bf16_deq, w_inj, sb_inj, ulong(s), 8192u, wm.down_bits, wm.down_gs, lane, acc);
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                if (m < m_cnt) inj_out[ulong(m_base + m) * 4ul + s] = float(bfloat(2.0f * sf_sigmoid(0.25f * acc[m])));
            }
        }
    }
}

kernel void sf_rt_hc_up_fast(
    device const bfloat*        U         [[buffer(0)]],
    device const bfloat*        m_in      [[buffer(1)]],
    device const uchar*         w_up      [[buffer(2)]],
    device const bfloat2*       sb_up     [[buffer(3)]],
    device bfloat*              mixed_out [[buffer(4)]],
    device bfloat*              tap_out   [[buffer(5)]],
    constant SfHcParams&        p         [[buffer(6)]],
    constant SfRtHcWeightMeta&  wm        [[buffer(7)]],
    uint2                       tg_id     [[threadgroup_position_in_grid]],
    uint                        sg_id     [[simdgroup_index_in_threadgroup]],
    uint                        lane      [[thread_index_in_simdgroup]]
) {
    const uint d      = tg_id.x * 4u + sg_id;
    const uint m_base = tg_id.y * 8u;
    if (d >= 2048u || m_base >= p.M) return;

    const uint m_cnt    = min(8u, p.M - m_base);
    const bool bf16_deq = false;
    device const bfloat* m_ptr = m_in + ulong(m_base) * 256ul;

    float sum_mixed[8];
    #pragma unroll
    for (uint m = 0u; m < 8u; ++m) sum_mixed[m] = 0.0f;

    for (uint s = 0u; s < 4u; ++s) {
        float dot_s[8];
        sf_rt_dot_rows_unrolled(m_ptr, 256u, m_cnt, bf16_deq, w_up, sb_up, ulong(s * 2048u + d), 256u, wm.up_bits, wm.up_gs, lane, dot_s);
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const float g_up  = float(bfloat(sf_sigmoid(dot_s[m])));
                    const float u_val = float(U[ulong(m_base + m) * 8192ul + s * 2048u + d]);
                    sum_mixed[m] = fma(g_up, u_val, sum_mixed[m]);
                }
            }
        }
    }

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const bfloat out_v = bfloat(0.25f * sum_mixed[m]);
                mixed_out[ulong(m_base + m) * 2048ul + d] = out_v;
                if (p.capture_slot < 5u) {
                    tap_out[(ulong(m_base + m) * 5ul + p.capture_slot) * 2048ul + d] = out_v;
                }
            }
        }
    }
}

kernel void sf_rt_sh_up_fast(
    device const bfloat*             x             [[buffer(0)]],
    device const uchar*              sh_gate_up_rm [[buffer(1)]],
    device const bfloat2*            sh_gate_up_sb [[buffer(2)]],
    device const uchar*              sh_scalar_rm  [[buffer(3)]],
    device const bfloat2*            sh_scalar_sb  [[buffer(4)]],
    device bfloat*                   sh_inter_out  [[buffer(5)]],
    device float*                    sh_scale_out  [[buffer(6)]],
    constant SfRtSharedExpertParams& sp            [[buffer(7)]],
    uint2                            tg_id         [[threadgroup_position_in_grid]],
    uint                             sg_id         [[simdgroup_index_in_threadgroup]],
    uint                             lane          [[thread_index_in_simdgroup]]
) {
    const uint m_base = tg_id.y * 8u;
    if (m_base >= sp.M) return;

    const uint hidden   = (sp.hidden_size != 0u) ? sp.hidden_size : 2048u;
    const uint inter    = (sp.inter_size != 0u) ? sp.inter_size : 512u;
    const uint m_cnt    = min(8u, sp.M - m_base);
    const bool bf16_deq = false;
    device const bfloat* x_base = x + ulong(m_base) * hidden;

    const uint num_inter_tgs = (inter + 3u) >> 2;
    if (tg_id.x < num_inter_tgs) {
        const uint d = tg_id.x * 4u + sg_id;
        if (d >= inter) return;
        float g_acc[8], u_acc[8];
        sf_rt_dot_rows_unrolled(x_base, hidden, m_cnt, bf16_deq, sh_gate_up_rm, sh_gate_up_sb, ulong(d),         hidden, sp.mlp_bits, sp.mlp_gs, lane, g_acc);
        sf_rt_dot_rows_unrolled(x_base, hidden, m_cnt, bf16_deq, sh_gate_up_rm, sh_gate_up_sb, ulong(inter + d), hidden, sp.mlp_bits, sp.mlp_gs, lane, u_acc);
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                if (m < m_cnt) {
                    const float gv = float(bfloat(sf_silu(g_acc[m])));
                    const float uv = float(bfloat(u_acc[m]));
                    sh_inter_out[ulong(m_base + m) * inter + d] = bfloat(gv * uv);
                }
            }
        }
    } else if (tg_id.x == num_inter_tgs && sg_id == 0u) {
        float s_acc[8];
        sf_rt_dot_rows_unrolled(x_base, hidden, m_cnt, bf16_deq, sh_scalar_rm, sh_scalar_sb, 0ul, hidden, sp.scalar_bits, sp.scalar_gs, lane, s_acc);
        if (lane == 0u) {
            #pragma unroll
            for (uint m = 0u; m < 8u; ++m) {
                if (m < m_cnt) sh_scale_out[m_base + m] = float(bfloat(sf_sigmoid(s_acc[m])));
            }
        }
    }
}

kernel void sf_rt_sh_down_fast(
    device const bfloat*             sh_inter     [[buffer(0)]],
    device const float*              sh_scale     [[buffer(1)]],
    device const uchar*              sh_down_rm   [[buffer(2)]],
    device const bfloat2*            sh_down_sb   [[buffer(3)]],
    device const bfloat*             routed_slots [[buffer(4)]],
    device bfloat*                   moe_out      [[buffer(5)]],
    constant SfRtSharedExpertParams& sp           [[buffer(6)]],
    uint2                            tg_id        [[threadgroup_position_in_grid]],
    uint                             sg_id        [[simdgroup_index_in_threadgroup]],
    uint                             lane         [[thread_index_in_simdgroup]]
) {
    const uint hidden   = (sp.hidden_size != 0u) ? sp.hidden_size : 2048u;
    const uint inter    = (sp.inter_size != 0u) ? sp.inter_size : 512u;
    const uint n        = tg_id.x * 4u + sg_id;
    const uint m_base   = tg_id.y * 8u;
    if (n >= hidden || m_base >= sp.M) return;

    const uint m_cnt    = min(8u, sp.M - m_base);
    const bool bf16_deq = false;
    float d_acc[8];
    sf_rt_dot_rows_unrolled(sh_inter + ulong(m_base) * inter, inter, m_cnt, bf16_deq, sh_down_rm, sh_down_sb, ulong(n), inter, sp.mlp_bits, sp.mlp_gs, lane, d_acc);

    if (lane == 0u) {
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            if (m < m_cnt) {
                const uint gm = m_base + m;
                float total = float(bfloat(d_acc[m])) * sh_scale[gm];
                for (uint k = 0u; k < sp.top_k_routed; ++k) {
                    total += float(routed_slots[(ulong(gm) * sp.top_k_routed + k) * hidden + n]);
                }
                moe_out[ulong(gm) * hidden + n] = bfloat(total);
            }
        }
    }
}

// ============================================================================
// Phase 3 Fast-Path Helper Kernels:
//   1. `sf_rt_hc_inject_norm_down_m1`: Fuses post-branch `hc_inject_add`
//      with next sublayer's `hc_norm_8192 + W_down + W_inj` via race-free ping-pong
//      `H_in -> H_out` & `prev_inj -> next_inj` (`-78` dispatches/token @ M=1!)
//   2. `sf_rt_moe_topk_parallel`: 0-barrier warp-shuffle Top-8 softmax (`8` rows/TG)
//   3. `sf_rt_moe_build_csr_fast`: `O(M*8 / 256)` parallel atomic-cursor CSR builder
// ============================================================================
struct SfRtHcFusedM1Params {
    uint  next_has_inject;
    uint  reserved;
    float eps;
    uint  pad0;
};

// Four SIMD groups each normalize one stream. The register-resident residual
// feeds both the output and one or two projected rows. Only the stream sums need
// to cross a threadgroup barrier.
template <uint Bits>
kernel void sf_hc_inject_down_split(
    device const bfloat4* h_in      [[buffer(0)]],
    device const bfloat4* branch    [[buffer(1)]],
    device const float*   prev_inj  [[buffer(2)]],
    device bfloat4*       h_out     [[buffer(3)]],
    device const bfloat4* norm      [[buffer(5)]],
    device bfloat4*       u_out     [[buffer(6)]],
    device const uint*    w_down    [[buffer(7)]],
    device const bfloat2* sb_down   [[buffer(8)]],
    device const uint*    w_inj     [[buffer(9)]],
    device const bfloat2* sb_inj    [[buffer(10)]],
    device bfloat*        m_out     [[buffer(11)]],
    device float*         inj_out   [[buffer(12)]],
    constant SfRtHcFusedM1Params& fp [[buffer(13)]],
    uint group [[threadgroup_position_in_grid]],
    uint stream [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint rows = Bits == 8 ? 1 : 2;
    threadgroup float partials[4][rows];
    const uint first = group * rows;
    const bool down = first < 256u;
    const uint row = down ? first : first - 256u;
    device const uint* weights = (down ? w_down : w_inj) + row * (8192u * Bits / 32u);
    device const bfloat2* scales = (down ? sb_down : sb_inj) + row * 128u;
    const float alpha = prev_inj[stream];
    bfloat4 h[16];
    float sq = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = (k * 32u + lane) * 2u;
        const uint i = stream * 512u + d;
        const bfloat4 a = bfloat4(fma(float4(branch[d]), float4(alpha), float4(h_in[i])));
        const bfloat4 b = bfloat4(fma(float4(branch[d+1]), float4(alpha), float4(h_in[i+1])));
        h[2*k] = a;
        h[2*k+1] = b;
        sq += dot(float4(a), float4(a)) + dot(float4(b), float4(b));
    }
    const float inv = rsqrt(simd_sum(sq) * (1.0f / 2048.0f) + fp.eps);
    float acc[rows] = {};
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint d = (k * 32u + lane) * 2u;
        const uint i = stream * 512u + d;
        const bfloat4 a = bfloat4(float4(h[2*k]) * inv * (1.0f + float4(norm[i])));
        const bfloat4 b = bfloat4(float4(h[2*k+1]) * inv * (1.0f + float4(norm[i+1])));
        if (group == k) {
            h_out[i] = h[2*k];
            h_out[i+1] = h[2*k+1];
            u_out[i] = a;
            u_out[i+1] = b;
        }
        const float4 x = float4(a), y = float4(b);
        const float sum = dot(x+y, float4(1.0f));
        #pragma unroll
        for (uint r = 0u; r < rows; ++r) {
            if (Bits == 16) {
                const device bfloat4* w = reinterpret_cast<device const bfloat4*>(weights) + r * 2048u + i;
                acc[r] += dot(x, float4(w[0])) + dot(y, float4(w[1]));
                continue;
            }
            const float2 sb = float2(scales[r * 128u + (i >> 4)]);
            float4 qx, qy;
            if (Bits == 8) {
                const uint2 q = reinterpret_cast<device const uint2*>(weights)[r * 1024u + (i >> 1)];
                qx = float4(as_type<uchar4>(q.x));
                qy = float4(as_type<uchar4>(q.y));
            } else {
                const uint q = weights[r * 1024u + (i >> 1)];
                const uint4 shift = uint4(0,4,8,12);
                qx = float4((uint4(q) >> shift) & 15u);
                qy = float4((uint4(q >> 16) >> shift) & 15u);
            }
            acc[r] = fma(dot(x, qx) + dot(y, qy), sb.x, fma(sum, sb.y, acc[r]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < rows; ++r) {
        const float v = simd_sum(acc[r]);
        if (lane == 0u) partials[stream][r] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stream == 0u && lane < rows) {
        const float v = 0.25f * ((partials[0][lane] + partials[1][lane]) +
                                 (partials[2][lane] + partials[3][lane]));
        if (down) m_out[row + lane] = bfloat(sf_silu(v));
        else inj_out[row + lane] = float(bfloat(2.0f * sf_sigmoid(v)));
    }
}

template [[host_name("sf_hc_inject_down_bf16")]]
kernel void sf_hc_inject_down_split<16>(
    device const bfloat4*, device const bfloat4*, device const float*, device bfloat4*,
    device const bfloat4*, device bfloat4*, device const uint*, device const bfloat2*,
    device const uint*, device const bfloat2*, device bfloat*, device float*,
    constant SfRtHcFusedM1Params&, uint, uint, uint);
template [[host_name("sf_hc_inject_down_q4")]]
kernel void sf_hc_inject_down_split<4>(
    device const bfloat4*, device const bfloat4*, device const float*, device bfloat4*,
    device const bfloat4*, device bfloat4*, device const uint*, device const bfloat2*,
    device const uint*, device const bfloat2*, device bfloat*, device float*,
    constant SfRtHcFusedM1Params&, uint, uint, uint);
template [[host_name("sf_hc_inject_down_q8")]]
kernel void sf_hc_inject_down_split<8>(
    device const bfloat4*, device const bfloat4*, device const float*, device bfloat4*,
    device const bfloat4*, device bfloat4*, device const uint*, device const bfloat2*,
    device const uint*, device const bfloat2*, device bfloat*, device float*,
    constant SfRtHcFusedM1Params&, uint, uint, uint);

kernel void sf_rt_hc_inject_norm_down_m1(
    device const bfloat*           H_in      [[buffer(0)]],
    device const bfloat*           branch_in [[buffer(1)]],
    device const float*            prev_inj  [[buffer(2)]],
    device bfloat*                 H_out     [[buffer(3)]],
    device const bfloat*           norm_w    [[buffer(5)]],
    device bfloat*                 U_out     [[buffer(6)]],
    device const uchar*            w_down    [[buffer(7)]],
    device const bfloat2*          sb_down   [[buffer(8)]],
    device const uchar*            w_inj     [[buffer(9)]],
    device const bfloat2*          sb_inj    [[buffer(10)]],
    device bfloat*                 m_out     [[buffer(11)]],
    device float*                  inj_out   [[buffer(12)]],
    constant SfRtHcFusedM1Params&  fp        [[buffer(13)]],
    constant SfRtHcWeightMeta&     wm        [[buffer(14)]],
    uint2                          tg_id     [[threadgroup_position_in_grid]],
    uint                           sg_id     [[simdgroup_index_in_threadgroup]],
    uint                           lane      [[thread_index_in_simdgroup]]
) {
    threadgroup float sm_inv_rms[4];

    const float alpha_s = prev_inj[sg_id];
    const uint  s_base  = sg_id * 2048u;
    float sq = 0.0f;
    for (uint off = lane * 8u; off < 2048u; off += 256u) {
        bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H_in + s_base + off + 0u);
        bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H_in + s_base + off + 4u);
        bfloat4 b0 = *reinterpret_cast<device const bfloat4*>(branch_in + off + 0u);
        bfloat4 b1 = *reinterpret_cast<device const bfloat4*>(branch_in + off + 4u);
        float fx0 = float(bfloat(fma(float(b0.x), alpha_s, float(h0.x))));
        float fx1 = float(bfloat(fma(float(b0.y), alpha_s, float(h0.y))));
        float fx2 = float(bfloat(fma(float(b0.z), alpha_s, float(h0.z))));
        float fx3 = float(bfloat(fma(float(b0.w), alpha_s, float(h0.w))));
        float fx4 = float(bfloat(fma(float(b1.x), alpha_s, float(h1.x))));
        float fx5 = float(bfloat(fma(float(b1.y), alpha_s, float(h1.y))));
        float fx6 = float(bfloat(fma(float(b1.z), alpha_s, float(h1.z))));
        float fx7 = float(bfloat(fma(float(b1.w), alpha_s, float(h1.w))));
        sq += fma(fx0, fx0, fma(fx1, fx1, fma(fx2, fx2, fx3 * fx3))) +
              fma(fx4, fx4, fma(fx5, fx5, fma(fx6, fx6, fx7 * fx7)));
    }
    sq = simd_sum(sq);
    if (lane == 0u) sm_inv_rms[sg_id] = rsqrt(sq * (1.0f / 2048.0f) + fp.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // TGs 0..7 materialize `H_out [1, 8192]` & `U_out [1, 8192]`.
    if (tg_id.x < 8u) {
        const uint  tid  = sg_id * 32u + lane;
        const uint  off  = (tg_id.x * 128u + tid) * 8u;
        const uint  s_id = off >> 11;
        const uint  d    = off & 2047u;
        const float alp  = prev_inj[s_id];
        const float invr = sm_inv_rms[s_id];

        bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H_in + off + 0u);
        bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H_in + off + 4u);
        bfloat4 b0 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 0u);
        bfloat4 b1 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 4u);
        bfloat4 w0 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 0u);
        bfloat4 w1 = *reinterpret_cast<device const bfloat4*>(norm_w + off + 4u);

        bfloat4 nh0 = bfloat4(bfloat(fma(float(b0.x), alp, float(h0.x))),
                              bfloat(fma(float(b0.y), alp, float(h0.y))),
                              bfloat(fma(float(b0.z), alp, float(h0.z))),
                              bfloat(fma(float(b0.w), alp, float(h0.w))));
        bfloat4 nh1 = bfloat4(bfloat(fma(float(b1.x), alp, float(h1.x))),
                              bfloat(fma(float(b1.y), alp, float(h1.y))),
                              bfloat(fma(float(b1.z), alp, float(h1.z))),
                              bfloat(fma(float(b1.w), alp, float(h1.w))));

        device bfloat4* h_dst = reinterpret_cast<device bfloat4*>(H_out + off);
        h_dst[0] = nh0;
        h_dst[1] = nh1;

        device bfloat4* u_dst = reinterpret_cast<device bfloat4*>(U_out + off);
        u_dst[0] = bfloat4(sf_apply_rmsnorm_zero_centered(nh0.x, w0.x, invr),
                           sf_apply_rmsnorm_zero_centered(nh0.y, w0.y, invr),
                           sf_apply_rmsnorm_zero_centered(nh0.z, w0.z, invr),
                           sf_apply_rmsnorm_zero_centered(nh0.w, w0.w, invr));
        u_dst[1] = bfloat4(sf_apply_rmsnorm_zero_centered(nh1.x, w1.x, invr),
                           sf_apply_rmsnorm_zero_centered(nh1.y, w1.y, invr),
                           sf_apply_rmsnorm_zero_centered(nh1.z, w1.z, invr),
                           sf_apply_rmsnorm_zero_centered(nh1.w, w1.w, invr));
    }

    const bool is_down = (tg_id.x < 32u);
    if (!is_down && (tg_id.x != 32u || fp.next_has_inject == 0u)) return;

    const uint  r0      = is_down ? (tg_id.x * 8u + sg_id * 2u) : sg_id;
    const bool  has_r1  = is_down;
    device const uchar*   w_mat  = is_down ? w_down  : w_inj;
    device const bfloat2* sb_mat = is_down ? sb_down : sb_inj;

    float a0 = 0.0f, a1 = 0.0f;
    if (wm.down_bits == 4u) {
        const uint  gs          = (wm.down_gs != 0u) ? wm.down_gs : 64u;
        const ulong u32_per_row = 1024ul;
        const ulong grp_per_row = ulong(8192u / gs);
        device const uint*    wr0 = reinterpret_cast<device const uint*>(w_mat) + ulong(r0) * u32_per_row;
        device const uint*    wr1 = has_r1 ? (wr0 + u32_per_row) : wr0;
        device const bfloat2* sr0 = sb_mat + ulong(r0) * grp_per_row;
        device const bfloat2* sr1 = has_r1 ? (sr0 + grp_per_row) : sr0;

        for (uint k_wave = 0u; k_wave < 8192u; k_wave += 512u) {
            const uint  k0   = k_wave + lane * 16u;
            const uint  s_id = k0 >> 11;
            const uint  d    = k0 & 2047u;
            const float alp  = prev_inj[s_id];
            const float invr = sm_inv_rms[s_id];
            const uint  g    = k0 / gs;
            const uint2 pk0  = *reinterpret_cast<device const uint2*>(wr0 + (k0 >> 3));
            const uint2 pk1  = *reinterpret_cast<device const uint2*>(wr1 + (k0 >> 3));
            const bfloat2 sb0 = sr0[g];
            const bfloat2 sb1 = sr1[g];

            bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 0u);
            bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 4u);
            bfloat4 h2 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 8u);
            bfloat4 h3 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 12u);
            bfloat4 b0 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 0u);
            bfloat4 b1 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 4u);
            bfloat4 b2 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 8u);
            bfloat4 b3 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 12u);
            bfloat4 n0 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 0u);
            bfloat4 n1 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 4u);
            bfloat4 n2 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 8u);
            bfloat4 n3 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 12u);

            float fx0  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.x), alp, float(h0.x))), n0.x, invr));
            float fx1  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.y), alp, float(h0.y))), n0.y, invr));
            float fx2  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.z), alp, float(h0.z))), n0.z, invr));
            float fx3  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.w), alp, float(h0.w))), n0.w, invr));
            float fx4  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.x), alp, float(h1.x))), n1.x, invr));
            float fx5  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.y), alp, float(h1.y))), n1.y, invr));
            float fx6  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.z), alp, float(h1.z))), n1.z, invr));
            float fx7  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.w), alp, float(h1.w))), n1.w, invr));
            float fx8  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b2.x), alp, float(h2.x))), n2.x, invr));
            float fx9  = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b2.y), alp, float(h2.y))), n2.y, invr));
            float fx10 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b2.z), alp, float(h2.z))), n2.z, invr));
            float fx11 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b2.w), alp, float(h2.w))), n2.w, invr));
            float fx12 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b3.x), alp, float(h3.x))), n3.x, invr));
            float fx13 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b3.y), alp, float(h3.y))), n3.y, invr));
            float fx14 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b3.z), alp, float(h3.z))), n3.z, invr));
            float fx15 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b3.w), alp, float(h3.w))), n3.w, invr));

            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7)) +
                          ((fx8 + fx9) + (fx10 + fx11)) + ((fx12 + fx13) + (fx14 + fx15));
            float q0 = fma(fx0, float(pk0.x & 0xFu), fma(fx1, float((pk0.x >> 4) & 0xFu), fma(fx2, float((pk0.x >> 8) & 0xFu), fx3 * float((pk0.x >> 12) & 0xFu)))) +
                       fma(fx4, float((pk0.x >> 16) & 0xFu), fma(fx5, float((pk0.x >> 20) & 0xFu), fma(fx6, float((pk0.x >> 24) & 0xFu), fx7 * float((pk0.x >> 28) & 0xFu)))) +
                       fma(fx8, float(pk0.y & 0xFu), fma(fx9, float((pk0.y >> 4) & 0xFu), fma(fx10, float((pk0.y >> 8) & 0xFu), fx11 * float((pk0.y >> 12) & 0xFu)))) +
                       fma(fx12, float((pk0.y >> 16) & 0xFu), fma(fx13, float((pk0.y >> 20) & 0xFu), fma(fx14, float((pk0.y >> 24) & 0xFu), fx15 * float((pk0.y >> 28) & 0xFu))));
            a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));
            if (has_r1) {
                float q1 = fma(fx0, float(pk1.x & 0xFu), fma(fx1, float((pk1.x >> 4) & 0xFu), fma(fx2, float((pk1.x >> 8) & 0xFu), fx3 * float((pk1.x >> 12) & 0xFu)))) +
                           fma(fx4, float((pk1.x >> 16) & 0xFu), fma(fx5, float((pk1.x >> 20) & 0xFu), fma(fx6, float((pk1.x >> 24) & 0xFu), fx7 * float((pk1.x >> 28) & 0xFu)))) +
                           fma(fx8, float(pk1.y & 0xFu), fma(fx9, float((pk1.y >> 4) & 0xFu), fma(fx10, float((pk1.y >> 8) & 0xFu), fx11 * float((pk1.y >> 12) & 0xFu)))) +
                           fma(fx12, float((pk1.y >> 16) & 0xFu), fma(fx13, float((pk1.y >> 20) & 0xFu), fma(fx14, float((pk1.y >> 24) & 0xFu), fx15 * float((pk1.y >> 28) & 0xFu))));
                a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
            }
        }
    } else if (wm.down_bits == 8u) {
        const uint  gs          = (wm.down_gs != 0u) ? wm.down_gs : 64u;
        const ulong u32_per_row = 2048ul;
        const ulong grp_per_row = ulong(8192u / gs);
        device const uint*    wr0 = reinterpret_cast<device const uint*>(w_mat) + ulong(r0) * u32_per_row;
        device const uint*    wr1 = has_r1 ? (wr0 + u32_per_row) : wr0;
        device const bfloat2* sr0 = sb_mat + ulong(r0) * grp_per_row;
        device const bfloat2* sr1 = has_r1 ? (sr0 + grp_per_row) : sr0;

        for (uint k0 = lane * 8u; k0 < 8192u; k0 += 256u) {
            const uint  s_id = k0 >> 11;
            const uint  d    = k0 & 2047u;
            const float alp  = prev_inj[s_id];
            const float invr = sm_inv_rms[s_id];
            const uint  g    = k0 / gs;
            const uint2 pk0  = *reinterpret_cast<device const uint2*>(wr0 + (k0 >> 2));
            const uint2 pk1  = *reinterpret_cast<device const uint2*>(wr1 + (k0 >> 2));
            const bfloat2 sb0 = sr0[g];
            const bfloat2 sb1 = sr1[g];
            bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 0u);
            bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 4u);
            bfloat4 b0 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 0u);
            bfloat4 b1 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 4u);
            bfloat4 n0 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 0u);
            bfloat4 n1 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 4u);
            float fx0 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.x), alp, float(h0.x))), n0.x, invr));
            float fx1 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.y), alp, float(h0.y))), n0.y, invr));
            float fx2 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.z), alp, float(h0.z))), n0.z, invr));
            float fx3 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.w), alp, float(h0.w))), n0.w, invr));
            float fx4 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.x), alp, float(h1.x))), n1.x, invr));
            float fx5 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.y), alp, float(h1.y))), n1.y, invr));
            float fx6 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.z), alp, float(h1.z))), n1.z, invr));
            float fx7 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.w), alp, float(h1.w))), n1.w, invr));
            float x_sum = ((fx0 + fx1) + (fx2 + fx3)) + ((fx4 + fx5) + (fx6 + fx7));
            float q0 = fma(fx0, float(pk0.x & 0xFFu), fma(fx1, float((pk0.x >> 8) & 0xFFu), fma(fx2, float((pk0.x >> 16) & 0xFFu), fx3 * float((pk0.x >> 24) & 0xFFu)))) +
                       fma(fx4, float(pk0.y & 0xFFu), fma(fx5, float((pk0.y >> 8) & 0xFFu), fma(fx6, float((pk0.y >> 16) & 0xFFu), fx7 * float((pk0.y >> 24) & 0xFFu))));
            a0 = fma(q0, float(sb0.x), fma(x_sum, float(sb0.y), a0));
            if (has_r1) {
                float q1 = fma(fx0, float(pk1.x & 0xFFu), fma(fx1, float((pk1.x >> 8) & 0xFFu), fma(fx2, float((pk1.x >> 16) & 0xFFu), fx3 * float((pk1.x >> 24) & 0xFFu)))) +
                           fma(fx4, float(pk1.y & 0xFFu), fma(fx5, float((pk1.y >> 8) & 0xFFu), fma(fx6, float((pk1.y >> 16) & 0xFFu), fx7 * float((pk1.y >> 24) & 0xFFu))));
                a1 = fma(q1, float(sb1.x), fma(x_sum, float(sb1.y), a1));
            }
        }
    } else {
        device const bfloat* wr0 = reinterpret_cast<device const bfloat*>(w_mat) + ulong(r0) * 8192ul;
        device const bfloat* wr1 = has_r1 ? (wr0 + 8192ul) : wr0;
        for (uint k0 = lane * 8u; k0 < 8192u; k0 += 256u) {
            const uint  s_id = k0 >> 11;
            const uint  d    = k0 & 2047u;
            const float alp  = prev_inj[s_id];
            const float invr = sm_inv_rms[s_id];
            bfloat4 h0 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 0u);
            bfloat4 h1 = *reinterpret_cast<device const bfloat4*>(H_in + k0 + 4u);
            bfloat4 b0 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 0u);
            bfloat4 b1 = *reinterpret_cast<device const bfloat4*>(branch_in + d + 4u);
            bfloat4 n0 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 0u);
            bfloat4 n1 = *reinterpret_cast<device const bfloat4*>(norm_w + k0 + 4u);
            float fx0 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.x), alp, float(h0.x))), n0.x, invr));
            float fx1 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.y), alp, float(h0.y))), n0.y, invr));
            float fx2 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.z), alp, float(h0.z))), n0.z, invr));
            float fx3 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b0.w), alp, float(h0.w))), n0.w, invr));
            float fx4 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.x), alp, float(h1.x))), n1.x, invr));
            float fx5 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.y), alp, float(h1.y))), n1.y, invr));
            float fx6 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.z), alp, float(h1.z))), n1.z, invr));
            float fx7 = float(sf_apply_rmsnorm_zero_centered(bfloat(fma(float(b1.w), alp, float(h1.w))), n1.w, invr));
            bfloat4 w00 = *reinterpret_cast<device const bfloat4*>(wr0 + k0 + 0u);
            bfloat4 w01 = *reinterpret_cast<device const bfloat4*>(wr0 + k0 + 4u);
            a0 += fma(fx0, float(w00.x), fma(fx1, float(w00.y), fma(fx2, float(w00.z), fx3 * float(w00.w)))) +
                  fma(fx4, float(w01.x), fma(fx5, float(w01.y), fma(fx6, float(w01.z), fx7 * float(w01.w))));
            if (has_r1) {
                bfloat4 w10 = *reinterpret_cast<device const bfloat4*>(wr1 + k0 + 0u);
                bfloat4 w11 = *reinterpret_cast<device const bfloat4*>(wr1 + k0 + 4u);
                a1 += fma(fx0, float(w10.x), fma(fx1, float(w10.y), fma(fx2, float(w10.z), fx3 * float(w10.w)))) +
                      fma(fx4, float(w11.x), fma(fx5, float(w11.y), fma(fx6, float(w11.z), fx7 * float(w11.w))));
            }
        }
    }

    const float v0 = simd_sum(a0);
    const float v1 = has_r1 ? simd_sum(a1) : 0.0f;
    if (lane == 0u) {
        if (is_down) {
            m_out[r0]      = bfloat(sf_silu(0.25f * v0));
            m_out[r0 + 1u] = bfloat(sf_silu(0.25f * v1));
        } else {
            inj_out[r0] = float(bfloat(2.0f * sf_sigmoid(0.25f * v0)));
        }
    }
}

// 0-Barrier Warp-Shuffle Parallel Router Top-8 Softmax (`Grid = ((M + 7)/8, 1, 1), TG = (256, 1, 1)`)
kernel void sf_rt_moe_topk_parallel(
    device const float*   router_logits [[buffer(0)]],
    device uint32_t*      topk_ids      [[buffer(1)]],
    device float*         topk_weights  [[buffer(2)]],
    constant SfMoeParams& p             [[buffer(3)]],
    uint                  tg_x          [[threadgroup_position_in_grid]],
    uint                  sg_id         [[simdgroup_index_in_threadgroup]],
    uint                  lane          [[thread_index_in_simdgroup]]
) {
    const uint row = tg_x * 8u + sg_id;
    if (row >= p.M) return;

    const uint K = min(p.top_k, 8u);
    device const float* rl = router_logits + ulong(row) * 256ul;

    float rv[8];
    float loc_mx = -INFINITY;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const float v = float(bfloat(rl[lane + j * 32u]));
        rv[j]  = v;
        loc_mx = max(loc_mx, v);
    }
    const float max_r = simd_max(loc_mx);

    float loc_sm = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        rv[j]   = exp(rv[j] - max_r);
        loc_sm += rv[j];
    }
    const float inv_sum = 1.0f / max(simd_sum(loc_sm), 1e-20f);
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        rv[j] = float(bfloat(rv[j] * inv_sum));
    }

    uint  win_id[8];
    float win_p[8];
    float sum_top = 0.0f;

    for (uint k = 0u; k < K; ++k) {
        float bv = rv[0];
        uint  bi = lane;
        #pragma unroll
        for (uint j = 1u; j < 8u; ++j) {
            const uint ei = lane + j * 32u;
            if (rv[j] > bv || (rv[j] == bv && ei > bi)) {
                bv = rv[j];
                bi = ei;
            }
        }
        #pragma unroll
        for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
            const float ov = simd_shuffle_xor(bv, ushort(mask));
            const uint  oi = simd_shuffle_xor(bi, ushort(mask));
            if (ov > bv || (ov == bv && oi > bi)) {
                bv = ov;
                bi = oi;
            }
        }
        win_id[k] = bi;
        win_p[k]  = bv;
        sum_top  += bv;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if ((lane + j * 32u) == bi) rv[j] = -1.0f;
        }
    }

    const float denom = float(bfloat(max(sum_top, 1e-20f)));
    if (lane < K) {
        topk_ids[ulong(row) * K + lane]     = win_id[lane];
        topk_weights[ulong(row) * K + lane] = float(bfloat(win_p[lane] / denom));
    }
}

// Deterministic `O(M*8)` SRAM-Tiled CSR Builder (`0` atomic scatter race, `< 20 us` @ M=4096!)
kernel void sf_rt_moe_build_csr_fast(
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
    threadgroup uint        sm_tile_ids[256];
    threadgroup float       sm_tile_w[256];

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

    if (tid == 0u) {
        uint n_act = 0u, cur_off = 0u, max_b = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            const uint c = atomic_load_explicit(&sm_cnt[e], memory_order_relaxed);
            if (c > 0u) {
                active_experts[n_act] = e;
                expert_offsets[n_act] = cur_off;
                sm_off[e] = cur_off;
                cur_off += c;
                if (c > max_b) max_b = c;
                ++n_act;
            } else {
                sm_off[e] = 0xFFFFFFFFu;
            }
        }
        expert_offsets[n_act] = cur_off;

        const uint m_tiles = (max_b + 7u) >> 3;
        const uint up_x    = (p.inter_size + 31u) >> 5;
        const uint down_x  = (p.hidden_size + 31u) >> 5;

        indirect_args[0] = (n_act > 0u) ? up_x    : 0u;
        indirect_args[1] = (n_act > 0u) ? m_tiles : 0u;
        indirect_args[2] = n_act;
        indirect_args[3] = n_act;
        indirect_args[4] = (n_act > 0u) ? down_x  : 0u;
        indirect_args[5] = (n_act > 0u) ? m_tiles : 0u;
        indirect_args[6] = n_act;
        indirect_args[7] = max_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dst = sm_off[tid];
    const bool active = (dst != 0xFFFFFFFFu);
    for (uint base = 0u; base < total_assign; base += 256u) {
        const uint cnt = min(256u, total_assign - base);
        if (tid < cnt) {
            sm_tile_ids[tid] = topk_ids[base + tid];
            sm_tile_w[tid]   = topk_weights[base + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint j = 0u; j < cnt; ++j) {
                if (sm_tile_ids[j] == tid) {
                    const uint g_idx = base + j;
                    csr_row_indices[dst]  = g_idx / K;
                    csr_slot_indices[dst] = g_idx;
                    csr_weights[dst]      = sm_tile_w[j];
                    ++dst;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Layer 1 PLE projects a single 2048-wide value into all four streams.
// Preserve the FP32 affine scale and bias until after each 64-wide dot.
// Rounding these weights to BF16 before the dot changes downstream routing.
kernel void sf_rt_ple_value_q4(
    device const bfloat*  x      [[buffer(0)]],
    device const uchar*   w_swiz [[buffer(1)]],
    device const bfloat2* sb     [[buffer(2)]],
    device uchar*         y_raw  [[buffer(3)]],
    constant SfQmmParams& p      [[buffer(4)]],
    uint2                 tg_pos [[threadgroup_position_in_grid]],
    uint                  sg_id  [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    const uint bm    = tg_pos.y * 16u;
    const uint bn_sg = tg_pos.x * 64u + sg_id * 16u;
    if (bm >= p.M || bn_sg >= p.N) return;

    const uint  ld_x   = (p.ld_x != 0u) ? p.ld_x : p.K;
    const uint  ld_y   = (p.ld_y != 0u) ? p.ld_y : p.N;
    const bool  has_m1 = (bm + 8u < p.M);
    const bool  full16 = (bm + 16u <= p.M);
    constexpr bool has_s1 = true;
    const uint  strip0 = bn_sg >> 3;
    const uint  strip1 = strip0 + 1u;
    const ulong n0_s0  = ulong(strip0 * 8u + sf_g15d_col0(lane));
    const ulong n0_s1  = ulong(strip1 * 8u + sf_g15d_col0(lane));

    simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const ulong grp_per_row = 32ul;
    device const uint* w0_u32 = reinterpret_cast<device const uint*>(w_swiz) + ulong(strip0) * 2048ul;
    device const uint* w1_u32 = w0_u32 + 2048ul;
    for (ulong g = 0ul; g < grp_per_row; ++g) {
        simdgroup_matrix<float, 8, 8> g00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> g01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> g10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> g11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float xsum0 = 0.0f, xsum1 = 0.0f;

        const uint pk0_a = w0_u32[(g * 2ul + 0ul) * 32ul + lane];
        const uint pk0_b = w0_u32[(g * 2ul + 1ul) * 32ul + lane];
        const uint pk1_a = has_s1 ? w1_u32[(g * 2ul + 0ul) * 32ul + lane] : 0u;
        const uint pk1_b = has_s1 ? w1_u32[(g * 2ul + 1ul) * 32ul + lane] : 0u;

        #pragma unroll
        for (uint half_k = 0u; half_k < 2u; ++half_k) {
            const uint pk0 = (half_k == 0u) ? pk0_a : pk0_b;
            const uint pk1 = (half_k == 0u) ? pk1_a : pk1_b;
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                const uint k_off = uint(g) * 64u + half_k * 32u + s * 8u;
                simdgroup_matrix<bfloat, 8, 8> a0, a1;
                if (full16) {
                    simdgroup_load(a0, x + ulong(bm) * ld_x + k_off, ld_x);
                    simdgroup_load(a1, x + ulong(bm + 8u) * ld_x + k_off, ld_x);
                    xsum0 += float(a0.thread_elements()[0]) + float(a0.thread_elements()[1]);
                    xsum1 += float(a1.thread_elements()[0]) + float(a1.thread_elements()[1]);
                } else {
                    a0 = sf_rt_load_a_safe(x, p.M, bm, k_off, ld_x, lane);
                    xsum0 += float(a0.thread_elements()[0]) + float(a0.thread_elements()[1]);
                    if (has_m1) {
                        a1 = sf_rt_load_a_safe(x, p.M, bm + 8u, k_off, ld_x, lane);
                        xsum1 += float(a1.thread_elements()[0]) + float(a1.thread_elements()[1]);
                    }
                }
                const uint bs0 = (pk0 >> (s * 8u)) & 0xFFu;
                simdgroup_matrix<bfloat, 8, 8> b0;
                b0.thread_elements()[0] = bfloat(bs0 & 0xFu);
                b0.thread_elements()[1] = bfloat((bs0 >> 4) & 0xFu);
                simdgroup_multiply_accumulate(g00, a0, b0, g00);
                if (has_m1) simdgroup_multiply_accumulate(g10, a1, b0, g10);

                if (has_s1) {
                    const uint bs1 = (pk1 >> (s * 8u)) & 0xFFu;
                    simdgroup_matrix<bfloat, 8, 8> b1;
                    b1.thread_elements()[0] = bfloat(bs1 & 0xFu);
                    b1.thread_elements()[1] = bfloat((bs1 >> 4) & 0xFu);
                    simdgroup_multiply_accumulate(g01, a0, b1, g01);
                    if (has_m1) simdgroup_multiply_accumulate(g11, a1, b1, g11);
                }
            }
        }

        xsum0 = sf_g15d_reduce_cols(xsum0);
        if (has_m1) xsum1 = sf_g15d_reduce_cols(xsum1);

        const bfloat2 s00 = sb[n0_s0 * grp_per_row + g];
        const bfloat2 s01 = sb[(n0_s0 + 1ul) * grp_per_row + g];
        acc00.thread_elements()[0] = fma(g00.thread_elements()[0], float(s00.x), fma(xsum0, float(s00.y), acc00.thread_elements()[0]));
        acc00.thread_elements()[1] = fma(g00.thread_elements()[1], float(s01.x), fma(xsum0, float(s01.y), acc00.thread_elements()[1]));
        if (has_m1) {
            acc10.thread_elements()[0] = fma(g10.thread_elements()[0], float(s00.x), fma(xsum1, float(s00.y), acc10.thread_elements()[0]));
            acc10.thread_elements()[1] = fma(g10.thread_elements()[1], float(s01.x), fma(xsum1, float(s01.y), acc10.thread_elements()[1]));
        }
        if (has_s1) {
            const bfloat2 s10 = sb[n0_s1 * grp_per_row + g];
            const bfloat2 s11 = sb[(n0_s1 + 1ul) * grp_per_row + g];
            acc01.thread_elements()[0] = fma(g01.thread_elements()[0], float(s10.x), fma(xsum0, float(s10.y), acc01.thread_elements()[0]));
            acc01.thread_elements()[1] = fma(g01.thread_elements()[1], float(s11.x), fma(xsum0, float(s11.y), acc01.thread_elements()[1]));
            if (has_m1) {
                acc11.thread_elements()[0] = fma(g11.thread_elements()[0], float(s10.x), fma(xsum1, float(s10.y), acc11.thread_elements()[0]));
                acc11.thread_elements()[1] = fma(g11.thread_elements()[1], float(s11.x), fma(xsum1, float(s11.y), acc11.thread_elements()[1]));
            }
        }
    }
    sf_rt_store_c_epilogue(acc00, y_raw, p.M, p.N, bm, bn_sg, ld_y, p.flags, lane);
    if (has_s1) sf_rt_store_c_epilogue(acc01, y_raw, p.M, p.N, bm, bn_sg + 8u, ld_y, p.flags, lane);
    if (has_m1) {
        sf_rt_store_c_epilogue(acc10, y_raw, p.M, p.N, bm + 8u, bn_sg, ld_y, p.flags, lane);
        if (has_s1) sf_rt_store_c_epilogue(acc11, y_raw, p.M, p.N, bm + 8u, bn_sg + 8u, ld_y, p.flags, lane);
    }
}

// Compact one descriptor per active expert tile, never the product of
// the busiest expert's tile count and the number of active experts.
// Integer scatter order cannot change the result. The down kernel writes
// each slot exactly once, then the final combine reads in top-k order.
kernel void sf_rt_moe_build_csr_tiled32(
    device const uint*    topk_ids      [[buffer(0)]],
    device uint4*         tiles         [[buffer(2)]],
    device uint*          slots         [[buffer(5)]],
    device uint*          indirect_args [[buffer(7)]],
    constant SfMoeParams& p             [[buffer(8)]],
    constant uint&        panel_cols    [[buffer(9)]],
    uint                  tid           [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cursor[256];
    threadgroup atomic_uint rows_allocated;
    threadgroup atomic_uint tiles_allocated;
    if (tid == 0u) {
        atomic_store_explicit(&rows_allocated, 0u, memory_order_relaxed);
        atomic_store_explicit(&tiles_allocated, 0u, memory_order_relaxed);
    }
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total = p.M * 8u;
    for (uint i = tid; i < total; i += 256u)
        atomic_fetch_add_explicit(&cursor[topk_ids[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile_m = (p.M < 512u) ? 8u : 32u;
    const uint count = atomic_load_explicit(&cursor[tid], memory_order_relaxed);
    if (count > 0u) {
        const uint n = (count + tile_m - 1u) / tile_m;
        const uint base = atomic_fetch_add_explicit(&rows_allocated, count, memory_order_relaxed);
        const uint first = atomic_fetch_add_explicit(&tiles_allocated, n, memory_order_relaxed);
        atomic_store_explicit(&cursor[tid], base, memory_order_relaxed);
        for (uint t = 0; t < n; ++t) {
            const uint offset = t * tile_m;
            tiles[first + t] = uint4(tid, base + offset, min(tile_m, count - offset), 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint n = atomic_load_explicit(&tiles_allocated, memory_order_relaxed);
        indirect_args[0] = (tile_m == 8u) ? 16u : 8u;
        indirect_args[1] = n;
        indirect_args[2] = 1u;
        indirect_args[4] = panel_cols / ((tile_m == 8u) ? 64u : 128u);
        indirect_args[5] = n;
        indirect_args[6] = 1u;
    }
    for (uint i = tid; i < total; i += 256u) {
        const uint dst = atomic_fetch_add_explicit(&cursor[topk_ids[i]], 1u, memory_order_relaxed);
        slots[dst] = i;
    }
}

constexpr uint sf_rt_moe_nb(uint rows) { return rows == 8u ? 2u : 4u; }

// UP shares gathered X between gate and value, writing SwiGLU directly in
// CSR order. DOWN reads contiguous CSR panels and restores slot order on
// store. M=8 uses register gathers. M=32 shares X among four SIMD groups.
template<bool Up, bool Q4, uint Rows, bool LL12 = false, uint RowBits = 0>
SF_INLINE void sf_rt_moe_tile(
    device const bfloat* x,
    device const bfloat* bf,
    device const uint* sw,
    device const bfloat2* sb,
    device const uint* slots,
    device const float* weights,
    device bfloat* output,
    threadgroup bfloat* sm_x,
    uint4 tile, uint tile_x, uint sg, uint lane, uint tid, uint2 panel,
    threadgroup bfloat* sm_w_sg = nullptr
) {
    constexpr uint K = Up ? 2048u : 512u;
    constexpr uint N = Up ? 1024u : 2048u;
    constexpr uint MB = Rows / 8u;
    constexpr uint NB = sf_rt_moe_nb(Rows);
    constexpr uint Width = Up ? NB / 2u : NB;
    constexpr uint Groups = K / 64u;
    const uint column = (tile_x * 4u + sg) * Width * 8u;
    const uint row = sf_g15d_row(lane);
    const uint col = sf_g15d_col0(lane);
    const uint expert = tile.x;
    const uint base = tile.y;
    const uint count = tile.z;

    // Mask only the final store. Duplicate the last valid row for a tail.
    const uint r = (Rows == 8u) ? row : (tid >> 2);
    const uint csr = base + min(r, count - 1u);
    const uint input_row = Up ? (slots[csr] >> 3u) : csr;
    const uint k_lane = (Rows == 8u) ? col : ((tid & 3u) * 8u);
    device const bfloat* xi = x + input_row * K + k_lane;

    simdgroup_matrix<float, 8, 8> acc[MB][NB];
    #pragma unroll
    for (uint i = 0; i < MB; ++i) {
        #pragma unroll
        for (uint j = 0; j < NB; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint wn[NB];
    #pragma unroll
    for (uint j = 0; j < NB; ++j) {
        const uint offset = (Up && j >= Width) ? (512u + (j - Width) * 8u) : j * 8u;
        wn[j] = expert * N + panel.x + column + offset;
    }
    for (uint kt = 0; kt < K / 32u; ++kt) {
        const uint k0 = kt * 32u;
        if (Rows == 32u) {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(sm_x + r * 36u + k_lane);
            device const bfloat4* src = reinterpret_cast<device const bfloat4*>(xi + k0);
            dst[0] = src[0];
            dst[1] = src[1];
        }

        // Disjoint strips let each SIMD group stage every weight tile before
        // publishing them together. Rows=32 shares both barriers with X.
        if (RowBits != 0u) {
            const uint wr = lane >> 2u, v = lane & 3u;
            #pragma unroll
            for (uint j = 0; j < NB; ++j) {
                const uint idx = (((wn[j] + wr) * K + k0) >> 3u) + v;
                // Odd rows are 8-byte aligned, so store two bfloat4 vectors.
                threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(
                    sm_w_sg + (j * 8u + wr) * 36u + v * 8u);
                if (RowBits == 8u) {
                    // 8 contiguous bytes per lane, all in one affine group.
                    // Convert in FP32 and round once at the BF16 MMA boundary.
                    const uint2 q = reinterpret_cast<device const uint2*>(bf)[idx];
                    const float2 s = float2(sb[idx >> 3u]);
                    dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), float4(s.x), float4(s.y)));
                    dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), float4(s.x), float4(s.y)));
                } else {
                    const uint4 decoded = sf_moe_ll12(reinterpret_cast<device const uchar*>(bf),
                        reinterpret_cast<device const uchar*>(sb), idx);
                    dst[0] = as_type<bfloat4>(decoded.xy);
                    dst[1] = as_type<bfloat4>(decoded.zw);
                }
            }
        }
        if (Rows == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
        else if (RowBits != 0u) simdgroup_barrier(mem_flags::mem_threadgroup);

        uint4 decoded[NB];
        if (LL12) {
            #pragma unroll
            for (uint j = 0; j < NB; ++j)
                decoded[j] = sf_moe_ll12(reinterpret_cast<device const uchar*>(bf),
                    reinterpret_cast<device const uchar*>(sb), (wn[j] >> 3u) * K + k0 + lane);
        }
        uint packed[NB];
        bfloat2 sb0[NB], sb1[NB];
        if (Q4) {
            #pragma unroll
            for (uint j = 0; j < NB; ++j) {
                packed[j] = sw[(wn[j] >> 3u) * K + k0 + lane];
                const uint idx = (wn[j] + col) * Groups + (kt >> 1u);
                sb0[j] = sb[idx];
                sb1[j] = sb[idx + Groups];
            }
        }

        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            simdgroup_matrix<bfloat, 8, 8> a[MB], b[NB];
            #pragma unroll
            for (uint i = 0; i < MB; ++i) {
                if (Rows == 8u) {
                    const bfloat2 v = *reinterpret_cast<device const bfloat2*>(xi + k0 + s * 8u);
                    a[i].thread_elements()[0] = v.x;
                    a[i].thread_elements()[1] = v.y;
                } else {
                    simdgroup_load(a[i], sm_x + i * 8u * 36u + s * 8u, 36u);
                }
            }
            #pragma unroll
            for (uint j = 0; j < NB; ++j) {
                if (Q4) {
                    b[j] = sf_unpack_g15d_q4_tile((packed[j] >> (s * 8u)) & 0xFFu,
                        float(sb0[j].x), float(sb0[j].y), float(sb1[j].x), float(sb1[j].y));
                } else if (RowBits != 0u) {
                    simdgroup_load(b[j], sm_w_sg + j * 8u * 36u + s * 8u, 36u, ulong2(0, 0), true);
                } else if (LL12) {
                    const bfloat2 pair = as_type<bfloat2>(decoded[j][s]);
                    b[j].thread_elements()[0] = pair.x;
                    b[j].thread_elements()[1] = pair.y;
                } else {
                    simdgroup_load(b[j], bf + wn[j] * K + k0 + s * 8u, K, ulong2(0,0), true);
                }
            }
            #pragma unroll
            for (uint i = 0; i < MB; ++i) {
                #pragma unroll
                for (uint j = 0; j < NB; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
        if (Rows == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
        else if (RowBits != 0u) simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < MB; ++i) {
        const uint rel = i * 8u + row;
        if (rel < count) {
            const uint dst = Up ? (base + rel) : slots[base + rel];
            const float weight = Up ? 1.0f : weights[dst];
            const uint pitch = panel.y;
            #pragma unroll
            for (uint j = 0; j < Width; ++j) {
                bfloat2 out;
                #pragma unroll
                for (uint t = 0; t < 2u; ++t) {
                    const float v = acc[i][j].thread_elements()[t];
                    if (Up) {
                        const float u = acc[i][j + NB/2u].thread_elements()[t];
                        out[t] = bfloat(float(bfloat(sf_silu(v))) * float(bfloat(u)));
                    } else {
                        out[t] = bfloat(float(bfloat(v)) * weight);
                    }
                }
                *reinterpret_cast<device bfloat2*>(output + dst * pitch + column + j * 8u + col) = out;
            }
        }
    }
}

kernel void sf_rt_moe_up_tiled8(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint*    sw         [[buffer(2)]],
    device const bfloat2* sb         [[buffer(3)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    constant SfMoeParams& p          [[buffer(9)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[1];
    const uint4 tile = tiles[tg.y];
    if ((p.expert_bits & 0xffu) == 4u) {
        sf_rt_moe_tile<true,true,8>(x, bf, sw, sb, slots, nullptr, out, sm_x, tile, tg.x, sg, lane, tid, uint2(0u, 512u));
    } else {
        sf_rt_moe_tile<true,false,8>(x, bf, sw, sb, slots, nullptr, out, sm_x, tile, tg.x, sg, lane, tid, uint2(0u, 512u));
    }
}

// RowBits 8/12 stage row-major Q8/LL12. Zero keeps the legacy wide LL12
// register layout, with no threadgroup allocation for weights.
template<uint Rows, uint RowBits>
kernel void sf_rt_moe_up_compact_impl(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint*    sw         [[buffer(2)]],
    device const bfloat2* sb         [[buffer(3)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    constant SfMoeParams& p          [[buffer(9)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[Rows == 32u ? 32 * 36 : 1];
    constexpr uint WeightStride = RowBits ? sf_rt_moe_nb(Rows) * 8u * 36u : 0u;
    threadgroup bfloat sm_w[RowBits ? 4u * WeightStride : 1u];
    const uint4 tile = tiles[tg.y];
    sf_rt_moe_tile<true,false,Rows,RowBits == 0u,RowBits>(x, bf, sw, sb, slots, nullptr, out, sm_x,
        tile, tg.x, sg, lane, tid, uint2(0u, 512u), sm_w + sg * WeightStride);
}

#define SF_COMPACT_UP(NAME, ROWS, BITS) template [[host_name(NAME)]] \
kernel void sf_rt_moe_up_compact_impl<ROWS, BITS>(device const bfloat*, device const bfloat*, \
    device const uint*, device const bfloat2*, device const uint4*, device const uint*, \
    device bfloat*, constant SfMoeParams&, uint2, uint, uint, uint);
SF_COMPACT_UP("sf_rt_moe_up_ll12", 8, 0)
SF_COMPACT_UP("sf_rt_moe_up_row_ll12_8", 8, 12)
SF_COMPACT_UP("sf_rt_moe_up_row_ll12_32", 32, 12)
SF_COMPACT_UP("sf_rt_moe_up_row_q8_8", 8, 8)
SF_COMPACT_UP("sf_rt_moe_up_row_q8_32", 32, 8)
#undef SF_COMPACT_UP

kernel void sf_rt_moe_up_tiled32(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint*    sw         [[buffer(2)]],
    device const bfloat2* sb         [[buffer(3)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    constant SfMoeParams& p          [[buffer(9)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[32 * 36];
    const uint4 tile = tiles[tg.y];
    if ((p.expert_bits & 0xffu) == 4u) {
        sf_rt_moe_tile<true,true,32>(x, bf, sw, sb, slots, nullptr, out, sm_x, tile, tg.x, sg, lane, tid, uint2(0u, 512u));
    } else {
        sf_rt_moe_tile<true,false,32>(x, bf, sw, sb, slots, nullptr, out, sm_x, tile, tg.x, sg, lane, tid, uint2(0u, 512u));
    }
}

kernel void sf_rt_moe_down_tiled8(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint*    sw         [[buffer(2)]],
    device const bfloat2* sb         [[buffer(3)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(6)]],
    device const float*   weights    [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    constant SfMoeParams& p          [[buffer(9)]],
    constant uint2&       panel      [[buffer(10)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[1];
    const uint4 tile = tiles[tg.y];
    if ((p.expert_bits & 0xffu) == 4u) {
        sf_rt_moe_tile<false,true,8>(x, bf, sw, sb, slots, weights, out, sm_x, tile, tg.x, sg, lane, tid, panel);
    } else {
        sf_rt_moe_tile<false,false,8>(x, bf, sw, sb, slots, weights, out, sm_x, tile, tg.x, sg, lane, tid, panel);
    }
}

template<uint Rows, uint RowBits>
kernel void sf_rt_moe_down_compact_impl(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint*    sw         [[buffer(2)]],
    device const bfloat2* sb         [[buffer(3)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(6)]],
    device const float*   weights    [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    constant SfMoeParams& p          [[buffer(9)]],
    constant uint2&       panel      [[buffer(10)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[Rows == 32u ? 32 * 36 : 1];
    constexpr uint WeightStride = RowBits ? sf_rt_moe_nb(Rows) * 8u * 36u : 0u;
    threadgroup bfloat sm_w[RowBits ? 4u * WeightStride : 1u];
    const uint4 tile = tiles[tg.y];
    sf_rt_moe_tile<false,false,Rows,RowBits == 0u,RowBits>(x, bf, sw, sb, slots, weights, out, sm_x,
        tile, tg.x, sg, lane, tid, panel, sm_w + sg * WeightStride);
}

#define SF_COMPACT_DOWN(NAME, ROWS, BITS) template [[host_name(NAME)]] \
kernel void sf_rt_moe_down_compact_impl<ROWS, BITS>(device const bfloat*, device const bfloat*, \
    device const uint*, device const bfloat2*, device const uint4*, device const uint*, \
    device const float*, device bfloat*, constant SfMoeParams&, constant uint2&, uint2, uint, uint, uint);
SF_COMPACT_DOWN("sf_rt_moe_down_ll12", 8, 0)
SF_COMPACT_DOWN("sf_rt_moe_down_row_ll12_8", 8, 12)
SF_COMPACT_DOWN("sf_rt_moe_down_row_ll12_32", 32, 12)
SF_COMPACT_DOWN("sf_rt_moe_down_row_q8_8", 8, 8)
SF_COMPACT_DOWN("sf_rt_moe_down_row_q8_32", 32, 8)
#undef SF_COMPACT_DOWN

kernel void sf_rt_moe_down_tiled32(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint*    sw         [[buffer(2)]],
    device const bfloat2* sb         [[buffer(3)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(6)]],
    device const float*   weights    [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    constant SfMoeParams& p          [[buffer(9)]],
    constant uint2&       panel      [[buffer(10)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[32 * 36];
    const uint4 tile = tiles[tg.y];
    if ((p.expert_bits & 0xffu) == 4u) {
        sf_rt_moe_tile<false,true,32>(x, bf, sw, sb, slots, weights, out, sm_x, tile, tg.x, sg, lane, tid, panel);
    } else {
        sf_rt_moe_tile<false,false,32>(x, bf, sw, sb, slots, weights, out, sm_x, tile, tg.x, sg, lane, tid, panel);
    }
}

// Deterministic In-Encoder GPU Compute Slot Zeroing (`0` Blit-vs-Compute DMA overlap race!)
kernel void sf_rt_zero_slot_state(
    device float4*        gdn_state [[buffer(0)]],
    device uint4*         gdn_conv  [[buffer(1)]],
    device uint4*         ple_conv  [[buffer(2)]],
    constant int32_t*     slot_ids  [[buffer(3)]],
    constant uint4&       cfg       [[buffer(4)]], // {gdn_s_f4, gdn_c_u4, ple_c_u4, num_slots}
    uint2                 tg_pos    [[threadgroup_position_in_grid]],
    uint                  tid       [[thread_index_in_threadgroup]]
) {
    if (tg_pos.y >= cfg.w) return;
    const uint sid  = uint(slot_ids[tg_pos.y]);
    const uint gtid = tg_pos.x * 256u + tid;
    const uint step = 2048u * 256u;

    device float4* gs = gdn_state + ulong(sid) * ulong(cfg.x);
    for (uint i = gtid; i < cfg.x; i += step) {
        gs[i] = float4(0.0f);
    }
    device uint4* gc = gdn_conv + ulong(sid) * ulong(cfg.y);
    for (uint i = gtid; i < cfg.y; i += step) {
        gc[i] = uint4(0u);
    }
    device uint4* pc = ple_conv + ulong(sid) * ulong(cfg.z);
    for (uint i = gtid; i < cfg.z; i += step) {
        pc[i] = uint4(0u);
    }
}

struct SfRtLmGumbelRow {
    ulong seed;
    ulong seq_pos;
    float inv_temp;
    float temp;
    uint  flags;
    uint  pad0;
};

// Argmax / coupled Philox4x32 Gumbel-Max reducer after the LM head projection.
kernel void sf_rt_logits_argmax_gumbel(
    device const float*           logits_f32  [[buffer(0)]],
    device const SfRtLmGumbelRow* gumbel_rows [[buffer(1)]],
    device float*                 partial_vals [[buffer(2)]],
    device int32_t*               partial_ids  [[buffer(3)]],
    constant uint2&               cfg          [[buffer(4)]], // {vocab_size, use_gumbel}
    uint2                         tg           [[threadgroup_position_in_grid]],
    uint2                         grid         [[threadgroups_per_grid]],
    uint                          sg_id       [[simdgroup_index_in_threadgroup]],
    uint                          lane        [[thread_index_in_simdgroup]],
    uint                          tid         [[thread_index_in_threadgroup]]
) {
    threadgroup float   sm_v[8];
    threadgroup int32_t sm_i[8];

    const uint V = cfg.x, row = tg.y;
    const SfRtLmGumbelRow gr = (cfg.y != 0u) ? gumbel_rows[row] : SfRtLmGumbelRow{0ul, 0ul, 0.0f, 0.0f, 0u, 0u};
    const bool apply_g = (cfg.y != 0u) && ((gr.flags & 1u) != 0u);
    device const float* rlog = logits_f32 + ulong(row) * ulong(V);

    float   bv = -INFINITY;
    int32_t bi = 0x7FFFFFFF;
    for (uint col = tg.x * 256u + tid; col < V; col += 256u * grid.x) {
        float v = rlog[col];
        if (apply_g) {
            v = fma(v, gr.inv_temp, sf_philox4x32_gumbel(gr.seed, gr.seq_pos, col));
        }
        const int32_t id = int32_t(col);
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }

    #pragma unroll
    for (uint mask = 16u; mask >= 1u; mask >>= 1u) {
        const float   ov = simd_shuffle_xor(bv, ushort(mask));
        const int32_t oi = simd_shuffle_xor(bi, ushort(mask));
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
        sm_v[sg_id] = bv;
        sm_i[sg_id] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float   wv = sm_v[0];
        int32_t wi = sm_i[0];
        #pragma unroll
        for (uint s = 1u; s < 8u; ++s) {
            if (sm_v[s] > wv || (sm_v[s] == wv && sm_i[s] < wi)) {
                wv = sm_v[s];
                wi = sm_i[s];
            }
        }
        const uint partial = row * grid.x + tg.x;
        partial_ids[partial] = wi;
        partial_vals[partial] = wv;
    }
}

)MSL";

struct SfRtGdnConvCfgHost {
    uint32_t slot_id;
    uint32_t layer_ord;
    uint32_t L;
    uint32_t ld_qkv;
};

SfWeightTensor view_to_weight(const sf::pack::SfTensorView& tv) {
    SfWeightTensor w;
    if (!tv.valid()) return w;
    id<MTLBuffer> mb = tv.metal_buffer();
    w.data = SfBufferSlice{
        mb,
        tv.data_offset,
        tv.data_nbytes,
        const_cast<uint8_t*>(tv.host_data),
        tv.gpu_data_addr
    };
    if (tv.has_sb()) {
        w.sb = SfBufferSlice{
            mb,
            tv.sb_offset,
            tv.sb_nbytes,
            const_cast<uint8_t*>(tv.host_sb),
            tv.gpu_sb_addr
        };
    }
    if (tv.bias_nbytes != 0ULL && tv.host_bias != nullptr) {
        w.bias = SfBufferSlice{
            mb,
            tv.bias_offset,
            tv.bias_nbytes,
            const_cast<uint8_t*>(tv.host_bias),
            tv.gpu_bias_addr
        };
    }
    if (tv.has_swizzle()) {
        w.swizzled = SfBufferSlice{
            mb,
            tv.swizzled_offset,
            tv.swizzled_nbytes,
            const_cast<uint8_t*>(tv.host_swizzled),
            tv.gpu_swizzled_addr
        };
    }
    w.dtype      = tv.dtype;
    w.flags      = tv.flags;
    if (w.flags & pack::SF_TENSOR_FLAG_LL12_ROW) {
        w.ll12_moe = w.data;
        w.ll12_moe_side = w.sb;
        w.data = {};
        w.sb = {};
    }
    w.group_size = tv.group_size;
    w.quant_bits = tv.quant_bits;
    w.ndim       = tv.ndim;
    for (int i = 0; i < 4; ++i) w.shape[i] = tv.shape[i];
    return w;
}

// Fast ARM NEON round-to-nearest-even FP32 -> BF16 compression (~500 GB/s on M3 Ultra CPU)
void neon_f32_to_bf16_serial(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
    const uint32x4_t bias_base = vdupq_n_u32(0x7FFFu);
    const uint32x4_t one_mask  = vdupq_n_u32(1u);
    for (; i + 8 <= n; i += 8) {
        uint32x4_t u0 = vreinterpretq_u32_f32(vld1q_f32(src + i));
        uint32x4_t u1 = vreinterpretq_u32_f32(vld1q_f32(src + i + 4));
        uint32x4_t r0 = vaddq_u32(u0, vaddq_u32(bias_base, vandq_u32(vshrq_n_u32(u0, 16), one_mask)));
        uint32x4_t r1 = vaddq_u32(u1, vaddq_u32(bias_base, vandq_u32(vshrq_n_u32(u1, 16), one_mask)));
        uint16x4_t b0 = vmovn_u32(vshrq_n_u32(r0, 16));
        uint16x4_t b1 = vmovn_u32(vshrq_n_u32(r1, 16));
        vst1q_u16(dst + i, vcombine_u16(b0, b1));
    }
    for (; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, sizeof(uint32_t));
        if ((u & 0x7F800000u) != 0x7F800000u) {
            u += 0x7FFFu + ((u >> 16) & 1u);
        }
        dst[i] = static_cast<uint16_t>(u >> 16);
    }
}

void neon_f32_to_bf16(const float* src, uint16_t* dst, size_t n) noexcept {
    if (n >= 262144u) {
        constexpr size_t kWorkers = 8u;
        const size_t chunk = ((n + kWorkers - 1u) / kWorkers + 7u) & ~size_t(7u);
        dispatch_apply(kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
            const size_t beg = t * chunk;
            if (beg < n) {
                neon_f32_to_bf16_serial(src + beg, dst + beg, std::min(chunk, n - beg));
            }
        });
        return;
    }
    neon_f32_to_bf16_serial(src, dst, n);
}

void neon_bf16_to_f32_serial(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint16x8_t b  = vld1q_u16(src + i);
        uint32x4_t u0 = vshll_n_u16(vget_low_u16(b), 16);
        uint32x4_t u1 = vshll_n_u16(vget_high_u16(b), 16);
        vst1q_f32(dst + i,     vreinterpretq_f32_u32(u0));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(u1));
    }
    for (; i < n; ++i) {
        uint32_t u = static_cast<uint32_t>(src[i]) << 16;
        std::memcpy(dst + i, &u, sizeof(float));
    }
}

void neon_bf16_to_f32(const uint16_t* src, float* dst, size_t n) noexcept {
    if (n >= 262144u) {
        constexpr size_t kWorkers = 8u;
        const size_t chunk = ((n + kWorkers - 1u) / kWorkers + 7u) & ~size_t(7u);
        dispatch_apply(kWorkers, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
            const size_t beg = t * chunk;
            if (beg < n) {
                neon_bf16_to_f32_serial(src + beg, dst + beg, std::min(chunk, n - beg));
            }
        });
        return;
    }
    neon_bf16_to_f32_serial(src, dst, n);
}

inline void bind_buf(
    id<MTLComputeCommandEncoder> enc,
    const SfBufferSlice& s,
    const SfBufferSlice& fallback_dummy,
    NSUInteger idx
) {
    if (s.valid()) {
        [enc setBuffer:s.buffer offset:static_cast<NSUInteger>(s.offset) atIndex:idx];
    } else {
        [enc setBuffer:fallback_dummy.buffer offset:static_cast<NSUInteger>(fallback_dummy.offset) atIndex:idx];
    }
}

} // namespace

// Pre-resolved PSO handle table (zero hash-map lookups in the 40-layer hot loop!)
struct SfRuntime::PipelineCache {
    using PsoRef = __unsafe_unretained id<MTLComputePipelineState>;
    SfRuntimeStats* stats = nullptr;
    bool scalar_order = false;
    bool m5 = false;

    SfBufferSlice dummy_buf;

    // `kernels/sf_qmm.metal` + runtime QMM PSOs
    PsoRef qmm_decode_gemv         = nil;
    PsoRef qmm_verify_splitk       = nil;
    PsoRef qmm_verify_wide         = nil;
    bool   single_bf16             = false;
    PsoRef ll12_gemv = nil, ll12_packed[3] = {}, lm_ll12[7] = {};
    PsoRef bf16_packed[6]          = {};
    bool   wide_verify             = false;
    bool   vector_verify           = false; // single-slot verify with the anchor's reduction order
    PsoRef moe_down_parallel9      = nil;
    PsoRef qmm_router_2048         = nil;
    PsoRef qmm_rowmajor_m1        = nil;
    PsoRef qmm_rowmajor_q4_g64    = nil;
    PsoRef mpp_q8[3] = {}, mpp_bf16[3] = {};
    PsoRef qmm_pair_q8_g64        = nil;
    PsoRef qmm_q8_rows16 = nil, qmm_router_rows = nil, lm_q8_rows = nil;
    PsoRef hc_mix_q8[3] = {}, mpp_hc_up[2][2] = {};
    PsoRef qmm_decode_q8_g64      = nil;
    PsoRef qmm_rowmajor           = nil;
    PsoRef ple_value_q4          = nil;
    PsoRef qmm_regdirect_64       = nil;
    PsoRef qmm_tiled_prefill_q4 = nil, qmm_tiled_prefill_bf16 = nil;
    PsoRef qmm_tiled_prefill_q8  = nil;
    PsoRef qmm_tiled_prefill      = nil;
    PsoRef embed_lookup_4s        = nil;
    PsoRef lm_head_logits         = nil;
    PsoRef lm_bf16[7] = {};
    PsoRef lm_greedy_stage1       = nil;
    PsoRef lm_gumbel_stage1       = nil;
    PsoRef lm_greedy_reduce       = nil;
    PsoRef lm_greedy_topk         = nil;
    PsoRef lm_top16_stage1        = nil;
    PsoRef lm_top16_gumbel_stage1 = nil;
    PsoRef lm_top16_reduce        = nil;

    // `kernels/sf_hc_ple.metal` + runtime HC PSOs
    PsoRef mpp_hc_split[2] = {}, mpp_hc_reduce = nil;
    PsoRef hc_reg_down[2] = {}, hc_reg_up[2][2] = {};
    bool hc_reg = false;
    PsoRef hc_norm_8192           = nil;
    PsoRef hc_norm_down_m1        = nil;
    PsoRef hc_inject_norm_down_m1 = nil;
    PsoRef hc_inject_down_bf16   = nil;
    PsoRef hc_inject_down_q4     = nil;
    PsoRef hc_inject_down_q8     = nil;
    PsoRef hc_down_split_q8      = nil;
    PsoRef hc_down_split   = nil;
    PsoRef hc_inject_norm = nil;
    PsoRef hc_mix8 = nil, hc_mix16 = nil, hc_mix24 = nil;
    PsoRef hc_down_silu_inj       = nil;
    PsoRef hc_up_m1_to_3          = nil;
    PsoRef hc_up_pair_bf16        = nil;
    PsoRef hc_up_gate_mix         = nil;
    PsoRef hc_mix_and_inject      = nil;
    PsoRef hc_inject_add          = nil;
    PsoRef ple_gather             = nil;
    PsoRef ple_gate_norm          = nil;
    PsoRef ple_dilated_conv       = nil;
    PsoRef ple_commit             = nil;
    PsoRef prefill_gather_last    = nil;

    // `kernels/sf_moe.metal` + runtime MoE PSOs
    bool moe_m5_short = false, moe_m5_wide = false;
    PsoRef moe_m5_route_short = nil, moe_m5_buckets = nil, moe_m5_combine = nil;
    PsoRef moe_m5_buckets_packed = nil;
    PsoRef moe_m5_vec[3][2] = {};    // format, up/down
    PsoRef moe_m5_mat[3][4][2] = {}; // format, tile rows, up/down
    PsoRef moe_router_topk_only   = nil;
    PsoRef moe_ll12_up_select       = nil;
    PsoRef moe_ll12_down_parallel9  = nil;
    PsoRef moe_group_up_ll12        = nil;
    PsoRef moe_group_down_ll12      = nil;
    PsoRef rt_moe_up_ll12           = nil;
    PsoRef rt_moe_down_ll12         = nil;
    PsoRef rt_moe_up_row_ll12[2]   = {};
    PsoRef rt_moe_down_row_ll12[2] = {};
    PsoRef moe_q8_up_select        = nil;
    PsoRef moe_q8_down_parallel9   = nil;
    PsoRef rt_moe_up_row_q8[2]     = {};
    PsoRef rt_moe_down_row_q8[2]   = {};
    PsoRef moe_group_small        = nil;
    PsoRef moe_group_q8           = nil;
    PsoRef moe_group_up_q8        = nil;
    PsoRef moe_group_down_q8      = nil;
    PsoRef moe_group_up_bf16      = nil;
    PsoRef moe_group_down_bf16    = nil;
    PsoRef moe_q4_up_select       = nil;
    PsoRef moe_q4_down_all9       = nil;
    PsoRef moe_direct_up_all9     = nil;
    PsoRef moe_direct_down_all9   = nil;
    PsoRef moe_router_csr         = nil;
    PsoRef moe_topk_csr_fused     = nil;
    PsoRef rt_moe_topk_parallel     = nil;
    PsoRef moe_bf16_up_select       = nil;
    PsoRef rt_moe_build_csr_fast    = nil;
    PsoRef rt_moe_build_csr_tiled32 = nil;
    PsoRef rt_moe_up_tiled8        = nil;
    PsoRef rt_moe_up_tiled32        = nil;
    PsoRef rt_moe_down_tiled8      = nil;
    PsoRef rt_moe_down_tiled32      = nil;
    PsoRef moe_router_topk          = nil;
    PsoRef moe_build_csr          = nil;
    PsoRef moe_up_swiglu          = nil;
    PsoRef moe_down_accum         = nil;
    PsoRef moe_up_swiglu_rm       = nil;
    PsoRef moe_down_accum_rm      = nil;
    PsoRef moe_sh_up_swiglu       = nil;
    PsoRef moe_sh_down_m1_to_3    = nil;
    PsoRef moe_shared_expert      = nil;

    // `kernels/sf_gdn.metal` + runtime helper PSOs
    PsoRef gdn_prep               = nil;
    PsoRef gdn_decode_inplace     = nil;
    PsoRef gdn_verify_step        = nil;
    PsoRef rt_gdn_verify_fast     = nil;
    PsoRef gdn_commit             = nil;
    PsoRef gdn_prefill_chunk      = nil;
    PsoRef gdn_verify_chains      = nil;
    PsoRef gdn_verify_paths       = nil;
    PsoRef gdn_prefill_norm       = nil;
    PsoRef rt_gdn_conv_contig     = nil;
    PsoRef rt_hc_down_epilogue    = nil;
    PsoRef rt_hc_up_epilogue      = nil;
    PsoRef rt_sh_swiglu_scale     = nil;
    PsoRef rt_sh_routed_combine   = nil;
    PsoRef rt_zero_slot_state     = nil;
    PsoRef rt_logits_argmax_gumbel = nil;

    // `kernels/sf_qsa_attn.metal`
    PsoRef qsa_prep_kv_idx      = nil;
    PsoRef qsa_mpp_score        = nil;
    PsoRef qsa_score_slots = nil, qsa_rank_slots = nil;
    PsoRef qsa_rank_prefill     = nil;
    PsoRef qsa_mpp_prefill      = nil;
    PsoRef qsa_select_blocks    = nil;
    PsoRef qsa_attn_decode      = nil;
    PsoRef qsa_attn_split_red   = nil;
    PsoRef qsa_attn_prefill     = nil;
    PsoRef qsa_commit_tree      = nil;

    // `kernels/sf_dflash2_head.metal`
    PsoRef mtp_input_fuse       = nil;
    PsoRef mtp_combine          = nil;
    PsoRef dflash_ctx_write     = nil;
    PsoRef dflash_ctx_kv_write  = nil;
    PsoRef dflash_rmsnorm       = nil;
    PsoRef dflash_conv_prep     = nil;
    PsoRef dflash_conv_fin      = nil;
    PsoRef dflash_attn_blk8     = nil;
    PsoRef dflash_swiglu        = nil;
    PsoRef df_append5 = nil, df_gate8 = nil;
    SfBufferSlice df_kv, df_norm;
    PsoRef dflash_extract_top16 = nil;
    PsoRef rt_dflash_top16_s1   = nil;
    PsoRef rt_dflash_top16_s2   = nil;
    PsoRef df_top32 = nil, df_edges32 = nil;
    PsoRef dflash_cand_sel      = nil;
    PsoRef df_project_ids = nil, df_project_q4 = nil, df_restore_ids = nil;
};

bool SfRuntime::m5_enabled() const noexcept { return pso_cache_->m5; }

bool SfRuntime::supports_packed_prefill() const noexcept {
    const auto& head = weights_.lm_head;
    const auto& up = weights_.layers[0].moe.experts_gate_up;
    return m5_enabled() && pso_cache_->moe_m5_wide &&
           ((is_full_bf16() && has_ll12_verify()) ||
            (head.quant_bits == 8u && head.group_size == 64u && up.quant_bits == 8u && up.group_size == 64u));
}

static void read_mtp_proposal(int32_t id, SfSlotDraftProposal& draft) {
    draft.clear();
    if (id < 0 || id >= kVocabSize) return;
    draft.valid = true;
    draft.source = spec::kDraftMtp;
    draft.primary_chain = {id};
    draft.survival_probs[0] = 0.78f;
}

static void read_proposal(const SfScratchArena& sc, SfSlotDraftProposal& draft,
                          uint32_t b, uint32_t D, uint32_t K, bool tree) {
    const auto* ids = sc.dflash_top16_ids.as<int32_t>() + b * D * K;
    if (std::any_of(ids, ids + D * K, [](int32_t id) { return id < 0 || id >= kVocabSize; })) {
        draft = {};
        return;
    }
    draft.valid = true;
    draft.source = spec::kDraftDFlash2;
    const auto* prob = sc.dflash_sel_scores.as<float>() + b * D * K * K;
    int rank = 0;
    float survival = 1.f;
    for (uint32_t p = 0; p < D; ++p) {
        const float* q = prob + p * K * K + rank * K;
        rank = int(std::max_element(q, q + K) - q);
        draft.primary_chain.push_back(ids[p * K + rank]);
        draft.survival_probs[p] = (survival *= q[rank]);
    }
    if (!tree) return;

    // Expected accepted length is the sum of prefix masses. A child
    // cannot exceed its parent, so best-first expansion is optimal
    // for every node budget under the estimated conditionals.
    struct Edge { int parent; uint32_t depth, rank; float mass; };
    auto lower = [](const Edge& a, const Edge& b) { return a.mass < b.mass; };
    std::vector<Edge> heap;
    heap.reserve(K * 16);
    Edge node{0, 0, 0, 1.f};
    for (int i = 0; i < 15; ++i) {
        if (node.depth < D) {
            const auto* q = prob + node.depth * K * K + node.rank * K;
            for (unsigned r = 0; r < K; ++r) {
                heap.push_back({i, node.depth + 1, r, node.mass * q[r]});
                std::push_heap(heap.begin(), heap.end(), lower);
            }
        }
        std::pop_heap(heap.begin(), heap.end(), lower);
        node = heap.back();
        heap.pop_back();
        draft.ranked.push_back({node.parent, ids[(node.depth - 1) * K + node.rank], node.mass});
    }
}

struct SfRuntime::DraftPrefix {
    id<MTLCommandBuffer> cb;
};

// Renew the residency request without submitting GPU work. A zero deadline
// parks the worker indefinitely. Only a transition out of idle needs a lock.
class ResidencyKeepAlive {
    using Clock = std::chrono::steady_clock;
    const int64_t grace_ms_;
    std::atomic<int64_t> deadline_{0};
    std::mutex mutex_;
    std::condition_variable wake_;
    bool stop_ = false;
    std::thread worker_;

    static int64_t now_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count();
    }

    static bool has_headroom() noexcept {
        vm_statistics64_data_t vm{};
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        const auto host = mach_host_self();
        const auto rc = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
        mach_port_deallocate(mach_task_self(), host);
        return rc == KERN_SUCCESS && (uint64_t(vm.free_count) + vm.inactive_count) * vm_page_size >= (2ULL << 30);
    }

public:
    ResidencyKeepAlive(id<MTLResidencySet> set, int seconds) : grace_ms_(seconds * 1000), worker_([this, set] {
        std::unique_lock lock(mutex_);
        while (!stop_) {
            wake_.wait(lock, [this] { return stop_ || deadline_.load() != 0; });
            if (stop_ || wake_.wait_for(lock, std::chrono::milliseconds(850), [this] { return stop_; })) return;
            auto expires = deadline_.load();
            if (now_ms() >= expires) {
                // A simultaneous touch must not be lost when we go to sleep.
                deadline_.compare_exchange_strong(expires, 0);
                continue;
            }
            lock.unlock();
            if (has_headroom()) {
                @autoreleasepool { [set requestResidency]; }
            }
            lock.lock();
        }
    }) {}

    void touch() {
        if (deadline_.exchange(now_ms() + grace_ms_) == 0) {
            std::lock_guard lock(mutex_);
            wake_.notify_one();
        }
    }

    ~ResidencyKeepAlive() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_one();
        worker_.join();
    }
};

// The command buffer retains no resource references. Its inputs stay in the
// runtime arena until the event is observed. Four control records rotate, but
// the shared scratch permits only one outstanding producer on this queue.
struct SfRuntime::Pending {
    std::unique_ptr<ResidencyKeepAlive> residency;
    void touch_residency() { if (residency) residency->touch(); }
    SfBufferSlice prime_ids, prime_meta;
    struct alignas(128) Control {
        id<MTLCommandBuffer> cb = nil;
        uint64_t ticket = 0;
        uint32_t depth = 0, width = 0;
        bool tree = false;
        std::chrono::steady_clock::time_point submitted;
    } banks[4];
    unsigned current = 0;
    Control& active() { return banks[current]; }
    void launch(SfMetalContext& ctx, id<MTLCommandBuffer> cb,
                uint32_t depth = 0, uint32_t width = 0, bool tree = false) {
        current = (current + 1) % 4;
        auto& c = active();
        c.cb = cb;
        c.depth = depth;
        c.width = width;
        c.tree = tree;
        c.submitted = std::chrono::steady_clock::now();
        c.ticket = ctx.commit_and_signal(cb);
    }
};

bool SfRuntime::has_tail() const noexcept { return pending_->active().ticket != 0; }

bool SfRuntime::finish_tail(SfSlotDraftProposal* draft, double* ms, std::string* error) {
    auto& c = pending_->active();
    if (!c.ticket) return true;
    const bool ok = ctx_.wait_ticket(c.ticket, c.cb, nullptr, error);
    if (ms) {
        const double gpu = c.cb.GPUEndTime - c.cb.GPUStartTime;
        *ms = gpu > 0 ? 1000. * gpu : std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - c.submitted).count();
    }
    c.ticket = 0;
    c.cb = nil;
    if (ok && c.depth && draft) read_proposal(ctx_.scratch(), *draft, 0, c.depth, c.width, c.tree);
    return ok;
}

// Materialize proposal-only overlays on the same device as the target. Each
// source remains valid in the mapped pack. In particular the head argument is
// a copy of the target view and is never the verifier's own tensor.
static bool prepare_m5_draft(SfMetalContext& ctx, const SfBufferSlice& dummy, SfDFlashWeights& df,
                             SfWeightTensor& head, bool enabled, std::string* err) {
    auto fail = [&](const char* text) {
        if (err) *err = text;
        return false;
    };
    const char* head_env = std::getenv("SF_DFLASH_HEAD_BITS");
    const char* linear_env = std::getenv("SF_DFLASH_LINEAR_BITS");
    if (head_env && std::strcmp(head_env, "0") && std::strcmp(head_env, "4"))
        return fail("SF_DFLASH_HEAD_BITS must be 0 (native) or 4");
    if (linear_env && std::strcmp(linear_env, "4") && std::strcmp(linear_env, "8") && std::strcmp(linear_env, "16"))
        return fail("SF_DFLASH_LINEAR_BITS must be 4, 8 or 16");
    const bool q4_head = head_env ? *head_env == '4' : enabled;
    const uint32_t bits = linear_env ? std::atoi(linear_env) : (enabled ? 4 : 16);

    struct Job {
        SfBufferSlice src, src_sb;
        SfWeightTensor* dst;
        uint32_t input_bits;
    };
    std::vector<Job> jobs;
    auto convert = [&](SfWeightTensor& t, uint32_t target_bits) {
        if (!t.valid() || t.quant_bits <= target_bits) return true;
        // Only BF16 or group-64 affine inputs have a supported converter.
        if (t.quant_bits != 16 && !(t.quant_bits == 8 && t.group_size == 64 && t.sb.valid()))
            return true;
        const uint64_t elements = t.shape[0] * t.shape[1];
        if (t.ndim != 2 || !elements || t.shape[0] % 8 || t.shape[1] % 64 ||
            elements % 1024 || elements > UINT32_MAX || t.data.nbytes < elements * t.quant_bits / 8 ||
            (t.quant_bits == 8 && t.sb.nbytes < elements / 16)) return false;
        jobs.push_back({t.data, t.sb, &t, t.quant_bits});
        t.data = ctx.alloc_buffer(elements * target_bits / 8, false, "draft codes");
        t.sb = ctx.alloc_buffer(elements / 16, false, "draft scales");
        t.bias = {};
        t.swizzled = {};
        t.group_size = 64;
        t.flags = pack::SF_TENSOR_FLAG_INTERLEAVED_SB;
        t.quant_bits = target_bits;
        t.dtype = target_bits == 4 ? pack::SF_DTYPE_Q4_AFFINE : pack::SF_DTYPE_Q8_AFFINE;
        if (target_bits == 4) {
            t.swizzled = ctx.alloc_buffer(elements / 2, false, "draft split-K Q4");
            t.flags |= pack::SF_TENSOR_FLAG_HAS_SWIZZLE;
            if (!t.has_swizzle()) return false;
        }
        return t.data.valid() && t.sb.valid();
    };
    if (q4_head && !convert(head, 4)) return fail("Cannot allocate Q4 draft head");
    // Context append keeps the original K/V aliases and its packed BF16
    // fast path. Only the block's fused QKV view gets a new backing buffer.
    if (!convert(df.fc, bits) || !convert(df.cand_hproj, bits))
        return fail("Cannot allocate DFlash2 context or candidate projection");
    for (auto& layer : df.layers) {
        if (!convert(layer.o_proj, bits) || !convert(layer.mlp_down, bits) ||
            !(layer.qkv_fused.valid() ? convert(layer.qkv_fused, bits) : convert(layer.q_proj, bits)) ||
            !(layer.mlp_gate_up.valid() ? convert(layer.mlp_gate_up, bits)
                : convert(layer.mlp_gate, bits) && convert(layer.mlp_up, bits)))
            return fail("Cannot allocate DFlash2 block projections");
    }
    if (jobs.empty()) return ctx.commit_residency(err);
    auto quant = ctx.get_pso("sf_df_quant_affine");
    auto swizzle = ctx.get_pso("sf_df_swizzle");
    if (!quant || !swizzle || quant.threadExecutionWidth != 32u)
        return fail("Missing DFlash2 affine conversion pipeline");
    if (!ctx.commit_residency(err)) return false;
    auto cb = ctx.new_command_buffer();
    auto enc = [cb computeCommandEncoder];
    if (!enc) return fail("Cannot encode DFlash2 affine conversion");
    for (const auto& j : jobs) {
        const auto& t = *j.dst;
        const uint32_t K = t.shape[1];
        const uint64_t elements = t.shape[0] * K;
        const uint32_t cfg[] = {j.input_bits, t.quant_bits};
        [enc setComputePipelineState:quant];
        bind_buf(enc, j.src, dummy, 0);
        bind_buf(enc, j.src_sb, dummy, 1);
        bind_buf(enc, t.data, dummy, 2);
        bind_buf(enc, t.sb, dummy, 3);
        [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(elements / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (t.has_swizzle()) {
            [enc setComputePipelineState:swizzle];
            bind_buf(enc, t.data, dummy, 0);
            bind_buf(enc, t.swizzled, dummy, 1);
            [enc setBytes:&K length:sizeof(K) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(elements / 1024, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
    [enc endEncoding];
    if (!ctx.submit_and_wait(cb, nullptr, err)) return false;
    // The shared event may signal before the command buffer finishes
    // retiring its unretained source references. This is an init-only wait.
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted || fail("Draft conversion failed");
}

// Only the standalone pack can be retired. The block uses fused QKV and
// gate/up when present, but long context appends still read the original
// K/V subviews. The two BF16 candidate codebooks are live at every width.
static bool compact_m5_draft(SfMetalContext& ctx, SfDFlashWeights& df, id<MTLBuffer> source) {
    if (df.fc.data.buffer == source) return false; // native or already quantized
    std::vector<SfBufferSlice*> live;
    uint64_t bytes = 0;
    auto collect = [&](SfWeightTensor& w) {
        for (auto* s : {&w.data, &w.sb, &w.bias, &w.swizzled, &w.ll12_moe, &w.ll12_moe_side}) {
            if (s->buffer != source) continue;
            live.push_back(s);
            bytes += pack::align_up_u64(s->nbytes, kTensorAlignBytes);
        }
    };
    for (auto* w : {&df.fc, &df.hidden_norm, &df.final_norm, &df.cand_hproj,
                    &df.cand_pred_cb, &df.cand_succ_cb}) collect(*w);
    for (auto& l : df.layers) {
        for (auto* w : {&l.in_norm, &l.attn_conv_base, &l.attn_conv_proj, &l.qkv_fused,
                        &l.k_proj, &l.v_proj, &l.o_proj, &l.q_norm, &l.k_norm, &l.post_norm,
                        &l.mlp_conv_base, &l.mlp_conv_proj, &l.mlp_gate_up, &l.mlp_down}) collect(*w);
        if (!l.qkv_fused.valid()) collect(l.q_proj);
        if (!l.mlp_gate_up.valid()) { collect(l.mlp_gate); collect(l.mlp_up); }
    }
    if (!bytes || bytes >= source.length) return false;
    auto slab = ctx.alloc_buffer(bytes, true, "DFlash residual weights");
    if (!slab.valid()) return false;
    uint64_t offset = 0;
    for (auto* s : live) {
        auto dst = slab.subslice(offset, s->nbytes);
        std::memcpy(dst.host_ptr, s->host_ptr, s->nbytes);
        *s = dst;
        offset += pack::align_up_u64(s->nbytes, kTensorAlignBytes);
    }
    for (auto& l : df.layers) {
        if (l.qkv_fused.valid()) l.q_proj = {};
        if (l.mlp_gate_up.valid()) l.mlp_gate = l.mlp_up = {};
    }
    if (std::getenv("SF_M5_DIAGNOSTICS"))
        std::fprintf(stderr, "[superfast] draft_pack_bytes=%llu draft_retained_bytes=%llu\n",
                     (unsigned long long)source.length, (unsigned long long)bytes);
    return true;
}

SfRuntime::SfRuntime() : pending_(std::make_unique<Pending>()), pso_cache_(std::make_unique<PipelineCache>()) {}
SfRuntime::~SfRuntime() { finish_tail(nullptr, nullptr, nullptr); }

bool SfRuntime::init(const SfContextConfig& cfg, const std::string& model_path,
                     const std::string& draft_model_path, bool quantize_drafter_q4,
                     std::string* out_err) {
    if (!init_impl(cfg, model_path, draft_model_path, quantize_drafter_q4, out_err)) return false;
    if (!m5_enabled()) return true;

    // Fault in the target and exercise the wide and narrow PSOs before the
    // engine admits its first request. Pool page 0 is still unowned here.
    @autoreleasepool {
        const auto start = std::chrono::steady_clock::now();
        const auto saved = stats_;
        state::SfSlotState slot;
        slot.active = true;
        slot.slot_id = 0;
        slot.spec_mode = weights_.dflash.loaded ? SF_SPEC_DFLASH2_TREE : SF_SPEC_NONE;
        slot.prompt_len = std::min(32u, ctx_.scratch().max_m);
        slot.tokens.assign(slot.prompt_len, 233);
        slot.page_table.push_back(0);
        ctx_.mark_slot_needs_zero(0);
        SfPrefillResult p;
        if (!run_prefill_chunk(slot, slot.tokens.data(), slot.prompt_len, {}, true, false, &p, out_err))
            return false;
        for (unsigned rows : {1u, 16u}) {
            if (rows > ctx_.scratch().max_verify_m) continue;
            SfSlotVerifyTask t;
            t.slot = &slot;
            t.plan.init_root(p.greedy_token, slot.committed_len, slot.ple_hist.prev1, slot.ple_hist.prev2);
            for (unsigned i = 1; i < rows; ++i)
                t.plan.add_child(i - 1, 400 + i, spec::kDraftDFlash2);
            SfBatchVerifyOutput v;
            if (!run_verify_forward({t}, &v, out_err)) return false;
        }
        ctx_.mark_slot_needs_zero(0);
        auto reset = ctx_.new_command_buffer();
        if (!ctx_.encode_pending_slot_zeros(reset, &slot.slot_id, 1) ||
            !ctx_.submit_and_wait(reset, nullptr, out_err)) return false;
        stats_ = saved;
        const char* grace = std::getenv("SF_M5_STARTUP_RESIDENCY_SECONDS");
        const int seconds = grace ? int(std::clamp(std::strtol(grace, nullptr, 10), 0L, 600L)) : 120;
        if (seconds && ctx_.residency_set()) {
            try {
                pending_->residency = std::make_unique<ResidencyKeepAlive>(ctx_.residency_set(), seconds);
                pending_->touch_residency();
            } catch (const std::system_error&) {
                // Renewal is optional. The queue still requests residency on use.
            }
        }
        if (std::getenv("SF_M5_DIAGNOSTICS")) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            std::fprintf(stderr, "[superfast] archive_hit=%d prewarm_ms=%.2f\n",
                         int(ctx_.binary_archive_hit()), std::chrono::duration<double, std::milli>(elapsed).count());
        }
        return true;
    }
}

bool SfRuntime::init_impl(
    const SfContextConfig& ctx_cfg,
    const std::string& model_path,
    const std::string& draft_model_path,
    bool quantize_drafter_q4,
    std::string* out_err
) {
    stats_ = {};
    pso_cache_->stats = &stats_;
    if (!ctx_.init_device(ctx_cfg, out_err, kRuntimeHelperMsl, model_path)) {
        return false;
    }

    pso_cache_->m5 = ctx_.config().enable_mpp;
    pso_cache_->scalar_order = !pso_cache_->m5;

    pso_cache_->dummy_buf = ctx_.alloc_buffer(256ULL, /*shared=*/true, "sf_dummy_zero_buf");
    if (!pso_cache_->dummy_buf.valid()) {
        if (out_err) *out_err = "Failed to allocate dummy Metal buffer";
        return false;
    }
    std::memset(pso_cache_->dummy_buf.host_ptr, 0, 256);

    sf::pack::SfLoadOptions lopts{};
    lopts.verify_table_sha256  = true;
    lopts.verify_tensor_sha256 = false;
    lopts.prewarm_pages        = true;
    lopts.allow_autopack       = true;
    lopts.quantize_drafter_q4  = quantize_drafter_q4;
    lopts.draft_model_path     = draft_model_path.empty() ? nullptr : draft_model_path.c_str();

    if (!loader_.open(model_path.c_str(), ctx_.device(), lopts, out_err)) {
        return false;
    }

    if (!draft_model_path.empty() && !loader_.has_dflash2()) {
        if (!loader_.attach_draft(draft_model_path.c_str(), lopts, out_err)) {
            return false;
        }
    }

    // Optional heads determine the page stride, even when the initial request
    // mode is "none". Per-request mode overrides can use any loaded head.
    const char* companion = std::getenv("SF_MTP_COMPANION");
    if (pso_cache_->m5 && companion && *companion && std::strcmp(companion, "0") &&
        !loader_.has_mtp() && loader_.header().default_quant_bits == 8u && loader_.has_dflash2()) {
        if (!std::strcmp(companion, "1")) companion = "models/qwen4-bf16-ll12.sfpack";
        companion_ = std::make_unique<SfMtpCompanion>();
        const auto* q8 = std::getenv("SF_MTP_Q8");
        if (!companion_->load(ctx_, companion, q8 && !std::strcmp(q8, "1"), out_err)) return false;
    }
    if (!ctx_.init_pools(loader_.has_mtp() || has_companion(), ctx_cfg.enable_dflash2 || loader_.has_dflash2(), out_err))
        return false;

    const bool compact = loader_.header().version == pack::kSfPackVersionV2;
    uint64_t mapped = loader_.metal_buffer().length;
    if (companion_) mapped += companion_->buffer.length;
    if (loader_.draft_metal_buffer() != loader_.metal_buffer()) mapped += loader_.draft_metal_buffer().length;
    auto account = [&]() {
        const auto& sb = ctx_.state_buffers();
        stats_.kv_pool_bytes = sb.qsa_k.nbytes + sb.qsa_v.nbytes + sb.qsa_idx_blk.nbytes + sb.qsa_idx_raw.nbytes;
        stats_.scratch_bytes = ctx_.scratch().total_bytes;
        stats_.metal_allocated_bytes = mapped + ctx_.total_allocated_bytes();
        stats_.metal_current_allocated_bytes = ctx_.device().currentAllocatedSize;
        if ((compact || loader_.header().default_quant_bits == 8u) &&
            std::max(stats_.metal_allocated_bytes, stats_.metal_current_allocated_bytes)
                            + (8ULL << 30) > ctx_.device().recommendedMaxWorkingSetSize) {
            if (out_err) *out_err = "Model exceeds Metal working set with 8 GiB reserve. Reduce --kv-pool-tokens";
            return false;
        }
        return true;
    };
    if (!account()) return false;

    if (loader_.metal_buffer() != nil) {
        if (!ctx_.register_external_buffer(loader_.metal_buffer(), out_err)) return false;
    }
    // M5 binds the pack directly for the one-time conversion. Only register
    // it for the queue lifetime when conversion leaves live references.
    if (!pso_cache_->m5 && loader_.draft_metal_buffer() != nil && loader_.draft_metal_buffer() != loader_.metal_buffer()) {
        if (!ctx_.register_external_buffer(loader_.draft_metal_buffer(), out_err)) return false;
    }

    if (!bind_all_weights(out_err)) {
        return false;
    }

    if (!compile_runtime_helper_kernels(out_err)) {
        return false;
    }

    if (pso_cache_->m5 && weights_.mtp.loaded && weights_.dflash.loaded) {
        // CPU staging for the anchor must not replace metadata still needed
        // by the prompt's MTP encoder on the same unsubmitted command buffer.
        auto& sc = ctx_.scratch();
        pending_->prime_ids = ctx_.alloc_buffer(sc.max_m * sizeof(int32_t), true, "mtp prompt ids");
        pending_->prime_meta = ctx_.alloc_buffer(sc.max_m * sizeof(SfTokenRowMeta), true, "mtp prompt rows");
        if (!pending_->prime_ids.valid() || !pending_->prime_meta.valid()) {
            if (out_err) *out_err = "Failed to allocate MTP prompt metadata";
            return false;
        }
    }
    if (!prepare_bf16_projections(out_err)) return false;
    ll12_verify_ = false;
    if (!prepare_bf16_lossless(out_err)) return false;
    if (compact && !ll12_verify_) {
        if (out_err) *out_err = "SFPACK02 requires LL12 and all shared/dense overlays. Check memory and SF_DISABLE_LL12";
        return false;
    }
    if (!account()) return false;
    draft_head_ = weights_.lm_head;
    draft_head_.ll12 = {};
    draft_head_.ll12_packed = {};
    draft_head_.packed_bf16 = {};
    if (pso_cache_->m5 && weights_.dflash.loaded) {
        @autoreleasepool {
            if (!prepare_m5_draft(ctx_, pso_cache_->dummy_buf, weights_.dflash, draft_head_,
                                  quantize_drafter_q4, out_err)) return false;
            id<MTLBuffer> draft = loader_.draft_metal_buffer();
            if (draft && draft != loader_.metal_buffer()) {
                if (compact_m5_draft(ctx_, weights_.dflash, draft)) {
                    mapped -= draft.length;
                    loader_.release_attached_draft_gpu();
                } else if (!ctx_.register_external_buffer(draft, out_err)) return false;
            }
        }
        return ctx_.commit_residency(out_err) && account();
    }
    if (!quantize_drafter_q4 || !weights_.dflash.loaded || draft_head_.quant_bits != 16u)
        return ctx_.commit_residency(out_err);

    constexpr uint64_t elements = uint64_t(kVocabSize) * kDFlashHiddenSize;
    auto quant = ctx_.get_pso("sf_df_quant");
    auto swizzle = ctx_.get_pso("sf_df_swizzle");
    auto& head = draft_head_;
    head.data = ctx_.alloc_buffer(elements / 2, false, "draft_head_q4");
    head.sb = ctx_.alloc_buffer(elements / 16, false, "draft_head_scales");
    head.swizzled = ctx_.alloc_buffer(elements / 2, false, "draft_head_swizzled");
    if (!quant || !swizzle || !head.valid() || !head.sb.valid() || !head.has_swizzle()) {
        if (out_err) *out_err = "Could not initialize Q4 draft head";
        return false;
    }
    if (!account()) return false;
    head.dtype = pack::SF_DTYPE_Q4_AFFINE;
    head.quant_bits = 4;
    head.group_size = 64;
    if (!ctx_.commit_residency(out_err)) return false;
    auto cb = ctx_.new_command_buffer();
    auto enc = [cb computeCommandEncoder];
    const auto& dummy = pso_cache_->dummy_buf;
    [enc setComputePipelineState:quant];
    bind_buf(enc, weights_.lm_head.data, dummy, 0);
    bind_buf(enc, head.sb, dummy, 1);
    bind_buf(enc, head.data, dummy, 2);
    [enc dispatchThreadgroups:MTLSizeMake(elements / 2 / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc setComputePipelineState:swizzle];
    bind_buf(enc, head.data, dummy, 0);
    bind_buf(enc, head.swizzled, dummy, 1);
    constexpr uint32_t K = kDFlashHiddenSize;
    [enc setBytes:&K length:sizeof(K) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(elements / 8 / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return ctx_.submit_and_wait(cb, nullptr, out_err);
}

// Optional read-only 16-byte layout for the exact four-way verify reduction.
// Keep canonical storage for prefill, small GEMV and low-memory devices.
bool SfRuntime::prepare_bf16_projections(std::string* out_err) {
    if (!is_full_bf16() || weights_.lm_head.quant_bits != 16u) return true;
    std::vector<SfWeightTensor*> projections = {&weights_.lm_head};
    // M5 dense projections read canonical tensors in both the vector and
    // MPP paths. Only the head still uses the split-K packed layout.
    if (!pso_cache_->m5) {
        for (auto& l : weights_.layers) {
            projections.push_back(l.is_full_attn ? &l.qsa.fused_qkv_idx : &l.gdn.fused_in_proj);
            projections.push_back(l.is_full_attn ? &l.qsa.o_proj : &l.gdn.out_proj);
        }
    }
    uint64_t bytes = 0;
    for (auto* w : projections) {
        if (!w->valid() || w->quant_bits != 16u || w->ndim != 2u ||
            w->shape[0] % 8 || w->shape[1] % 128) return true;
        bytes += w->shape[0] * w->shape[1] * 2;
    }
    auto device = ctx_.device();
    constexpr uint64_t reserve = 8ULL << 30; // leave room for the draft head and other clients
    if (bytes > device.maxBufferLength ||
        device.currentAllocatedSize + bytes + reserve > device.recommendedMaxWorkingSetSize) return true;
    auto pack = ctx_.get_pso("sf_pack_bf16");
    if (!pack) return true;
    auto slab = ctx_.alloc_buffer(bytes, false, "verify_bf16_projections");
    if (!slab.valid()) return true;
    if (!ctx_.commit_residency(out_err)) return false;
    auto cb = ctx_.new_command_buffer();
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pack];
    uint64_t offset = 0;
    for (auto* w : projections) {
        const uint32_t k = w->shape[1];
        const uint64_t len = w->shape[0] * k * 2;
        w->packed_bf16 = slab.subslice(offset, len);
        offset += len;
        bind_buf(enc, w->data, pso_cache_->dummy_buf, 0);
        bind_buf(enc, w->packed_bf16, pso_cache_->dummy_buf, 1);
        [enc setBytes:&k length:sizeof(k) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(len / 2048, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [enc endEncoding];
    return ctx_.submit_and_wait(cb, nullptr, out_err);
}

// Read-only lossless overlays. Dense escape vectors read the original layout.
// MoE has a bounded escape list per tensor, with a complete raw fallback.
bool SfRuntime::prepare_bf16_lossless(std::string* out_err) {
    if (!is_full_bf16() || weights_.lm_head.quant_bits != 16u ||
        std::getenv("SF_DISABLE_LL12")) return true;
    struct Job {
        const SfBufferSlice* raw;
        SfBufferSlice* codes;
        SfBufferSlice* side;
        uint64_t bytes;
        uint32_t pitch;
    };
    std::vector<Job> jobs;
    auto submit = [&](const char* kernel, const char* label) -> bool {
        if (jobs.empty()) return true;
        uint64_t bytes = 0;
        for (const auto& j : jobs) bytes += j.bytes * 3 / 4 + (j.side ? j.bytes / 64 : 0);
        auto device = ctx_.device();
        constexpr uint64_t reserve = 8ULL << 30;
        if (bytes > device.maxBufferLength ||
            device.currentAllocatedSize + bytes + reserve > device.recommendedMaxWorkingSetSize) return true;
        // In addition to Metal's per-process budget, avoid displacing live users.
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        vm_statistics64_data_t vm{};
        auto host = mach_host_self();
        auto status = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
        mach_port_deallocate(mach_task_self(), host);
        if (status != KERN_SUCCESS ||
            (uint64_t(vm.free_count) + vm.inactive_count) * vm_page_size < bytes + reserve) return true;
        auto pso = ctx_.get_pso(kernel);
        if (!pso) return true;
        auto cursors = ctx_.alloc_buffer(jobs.size() * 256, true, "ll12_cursors");
        if (!cursors.valid()) return true;
        std::memset(cursors.host_ptr, 0, cursors.nbytes);
        auto slab = ctx_.alloc_buffer(bytes, false, label);
        if (!slab.valid()) return true;
        stats_.ll12_resident_bytes += slab.nbytes;
        if (!ctx_.commit_residency(out_err)) return false;
        auto cb = ctx_.new_command_buffer();
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        uint64_t offset = 0;
        for (size_t i = 0; i < jobs.size(); ++i) {
            auto& j = jobs[i];
            *j.codes = slab.subslice(offset, j.bytes * 3 / 4);
            offset += j.codes->nbytes;
            bind_buf(enc, *j.raw, pso_cache_->dummy_buf, 0);
            bind_buf(enc, *j.codes, pso_cache_->dummy_buf, 1);
            if (j.side) {
                *j.side = slab.subslice(offset, j.bytes / 64);
                offset += j.side->nbytes;
                bind_buf(enc, *j.side, pso_cache_->dummy_buf, 2);
                bind_buf(enc, cursors.subslice(i * 256, 256), pso_cache_->dummy_buf, 3);
                const uint32_t cfg[] = {j.pitch, uint32_t(j.side->nbytes / 16)};
                [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
            }
            [enc dispatchThreadgroups:MTLSizeMake(j.bytes / 2048, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        if (!ctx_.submit_and_wait(cb, nullptr, out_err)) return false;
        for (size_t i = 0; i < jobs.size(); ++i) {
            const auto& j = jobs[i];
            if (!j.side) continue;
            // One 32-bit offset per 256 weights plus one ushort per escape.
            uint32_t used = reinterpret_cast<const uint32_t*>(cursors.host_ptr)[i * 64];
            if (j.bytes / 128 + 2ULL * used > j.side->nbytes) {
                *j.codes = {};
                *j.side = {};
            }
        }
        return true;
    };

    auto dense = [&](SfWeightTensor& w, bool split) {
        if (!w.valid() || w.quant_bits != 16u || w.ndim != 2u ||
            w.shape[0] % 8 || w.shape[1] % 512) return;
        const uint64_t n = w.shape[0] * w.shape[1] * 2;
        jobs.push_back({&w.data, &w.ll12, nullptr, n, 0});
        if (split && w.packed_bf16.valid())
            jobs.push_back({&w.packed_bf16, &w.ll12_packed, nullptr, n, 0});
    };
    dense(weights_.lm_head, true);
    for (auto& l : weights_.layers) {
        dense(l.is_full_attn ? l.qsa.fused_qkv_idx : l.gdn.fused_in_proj, true);
        dense(l.is_full_attn ? l.qsa.o_proj : l.gdn.out_proj, false);
    }
    auto& mtp = weights_.mtp;
    if (mtp.loaded) {
        dense(mtp.fc_emb, false);
        dense(mtp.fc_hid, false);
        dense(mtp.layer.qsa.fused_qkv_idx, false);
        dense(mtp.layer.qsa.o_proj, false);
    }
    if (!submit("sf_projection_pack12", "ll12_projections")) return false;

    // The transposed expert layout is profitable only on wider batches.
    // Allocate it last so a smaller machine can still use the direct path.
    for (bool wide : {false, true}) {
        jobs.clear();
        auto expert = [&](SfWeightTensor& w) {
            if (w.flags & pack::SF_TENSOR_FLAG_LL12_ROW) {
                if (!wide) {
                    const uint64_t bytes = w.ll12_moe.nbytes + w.ll12_moe_side.nbytes;
                    stats_.ll12_routed_bytes += bytes;
                    stats_.ll12_resident_bytes += bytes;
                }
                return;
            }
            if (!w.valid() || w.quant_bits != 16u || (w.ndim != 2u && w.ndim != 3u)) return;
            uint64_t n = w.shape[0] * w.shape[1] * 2 * (w.ndim == 3u ? w.shape[2] : 1);
            if (n % 16384 || n > (1ULL << 31)) return;
            jobs.push_back({&w.data, wide ? &w.ll12_moe_wide : &w.ll12_moe,
                wide ? &w.ll12_moe_wide_side : &w.ll12_moe_side, n,
                wide ? uint32_t(w.shape[w.ndim - 1]) : 0u});
        };
        for (auto& l : weights_.layers) {
            expert(l.moe.experts_gate_up);
            expert(l.moe.experts_down);
            if (!wide) {
                expert(l.moe.shared_gate_up);
                expert(l.moe.shared_down);
            }
        }
        if (!submit("sf_pack_moe_ll12", wide ? "ll12_moe_wide" : "ll12_moe")) return false;
    }
    // SFPACK02 has a single routed layout for all batch sizes. Legacy packs
    // may use the raw planner if an optional overlay did not fit.
    const bool compact = loader_.header().version == pack::kSfPackVersionV2;
    ll12_verify_ = weights_.lm_head.ll12.valid() && weights_.lm_head.ll12_packed.valid();
    for (const auto& l : weights_.layers) {
        const auto& moe = l.moe;
        const auto& in = l.is_full_attn ? l.qsa.fused_qkv_idx : l.gdn.fused_in_proj;
        ll12_verify_ &= in.ll12.valid() && (pso_cache_->m5 || in.ll12_packed.valid()) &&
            moe.experts_gate_up.ll12_moe.valid() && moe.experts_down.ll12_moe.valid() &&
            moe.shared_gate_up.ll12_moe.valid() && moe.shared_down.ll12_moe.valid() &&
            moe.experts_gate_up.ll12_moe_side.valid() && moe.experts_down.ll12_moe_side.valid() &&
            moe.shared_gate_up.ll12_moe_side.valid() && moe.shared_down.ll12_moe_side.valid() &&
            (compact || (moe.experts_gate_up.ll12_moe_wide.valid() && moe.experts_down.ll12_moe_wide.valid()));
    }
    return true;
}

bool SfRuntime::bind_all_weights(std::string* out_err) {
    using namespace sf::pack;

    auto lookup = [&](int32_t layer, SfTensorRole role) -> const SfTensorView& {
        if (layer == 40 && companion_ && size_t(role) < companion_->views.size())
            return companion_->views[role];
        return loader_.get(layer, role);
    };
    auto req = [&](int32_t layer_idx, SfTensorRole role, const char* desc_label, bool* ok) -> SfWeightTensor {
        SfWeightTensor w = view_to_weight(lookup(layer_idx, role));
        if (!w.valid() && *ok) {
            *ok = false;
            if (out_err) {
                *out_err = "Missing required tensor '" + std::string(desc_label) +
                           "' at layer " + std::to_string(layer_idx);
            }
        }
        return w;
    };
    auto opt = [&](int32_t layer_idx, SfTensorRole role) -> SfWeightTensor {
        return view_to_weight(lookup(layer_idx, role));
    };

    bool ok = true;

    weights_.embed_tokens  = req(-1, SF_ROLE_EMBED_TOKENS,      "embed_tokens",      &ok);
    weights_.final_hc.norm = req(-1, SF_ROLE_FINAL_HC_NORM,     "final_hc.norm",     &ok);
    weights_.final_hc.down = req(-1, SF_ROLE_FINAL_HC_MIX_DOWN, "final_hc.mix_down", &ok);
    weights_.final_hc.up   = req(-1, SF_ROLE_FINAL_HC_MIX_UP,   "final_hc.mix_up",   &ok);
    weights_.lm_head       = req(-1, SF_ROLE_LM_HEAD,           "lm_head",           &ok);

    // Layer-1 PLE
    const auto& ple = loader_.get(1, SF_ROLE_PLE_SHARD);
    if (ple.flags & SF_TENSOR_FLAG_EXTERNAL_PLE) {
        if (!ple_host_.open(ple.host_data, ple.data_nbytes, out_err)) return false;
        weights_.ple.shard.flags = ple.flags;
    } else {
        weights_.ple.shard = req(1, SF_ROLE_PLE_SHARD, "ple.shard", &ok);
    }
    weights_.ple.key_proj   = req(1, SF_ROLE_PLE_KEY_PROJ,   "ple.key_proj",   &ok);
    weights_.ple.val_proj   = req(1, SF_ROLE_PLE_VAL_PROJ,   "ple.val_proj",   &ok);
    weights_.ple.norm_key   = req(1, SF_ROLE_PLE_NORM_KEY,   "ple.norm_key",   &ok);
    weights_.ple.norm_query = req(1, SF_ROLE_PLE_NORM_QUERY, "ple.norm_query", &ok);
    weights_.ple.norm_conv  = req(1, SF_ROLE_PLE_NORM_CONV,  "ple.norm_conv",  &ok);
    weights_.ple.conv1d     = req(1, SF_ROLE_PLE_CONV1D,     "ple.conv1d",     &ok);

    auto bind_layer_common = [&](int32_t l_idx, SfLayerWeights& lw, bool is_full, int32_t q_ord, int32_t g_ord) {
        lw.layer_idx      = l_idx;
        lw.is_full_attn   = is_full;
        lw.qsa_ord        = q_ord;
        lw.gdn_ord        = g_ord;
        lw.dflash_tap_ord = (l_idx < kNumLayers) ? dflash_tap_ordinal(l_idx) : -1;

        lw.attn_hc.norm = req(l_idx, SF_ROLE_ATTN_HC_NORM, "attn_hc.norm", &ok);
        lw.attn_hc.down = req(l_idx, SF_ROLE_ATTN_HC_DOWN, "attn_hc.down", &ok);
        lw.attn_hc.up   = req(l_idx, SF_ROLE_ATTN_HC_UP,   "attn_hc.up",   &ok);
        lw.attn_hc.inj  = req(l_idx, SF_ROLE_ATTN_HC_INJ,  "attn_hc.inj",  &ok);

        lw.mlp_hc.norm  = req(l_idx, SF_ROLE_MLP_HC_NORM,  "mlp_hc.norm",  &ok);
        lw.mlp_hc.down  = req(l_idx, SF_ROLE_MLP_HC_DOWN,  "mlp_hc.down",  &ok);
        lw.mlp_hc.up    = req(l_idx, SF_ROLE_MLP_HC_UP,    "mlp_hc.up",    &ok);
        lw.mlp_hc.inj   = req(l_idx, SF_ROLE_MLP_HC_INJ,   "mlp_hc.inj",   &ok);

        if (is_full) {
            lw.qsa.fused_qkv_idx = opt(l_idx, SF_ROLE_QSA_FUSED_QKV_IDX);
            lw.qsa.q_proj        = opt(l_idx, SF_ROLE_QSA_Q_PROJ);
            lw.qsa.k_proj        = opt(l_idx, SF_ROLE_QSA_K_PROJ);
            lw.qsa.v_proj        = opt(l_idx, SF_ROLE_QSA_V_PROJ);
            lw.qsa.idx_qk_proj   = opt(l_idx, SF_ROLE_QSA_IDX_QK_PROJ);
            if (!lw.qsa.fused_qkv_idx.valid() &&
                (!lw.qsa.q_proj.valid() || !lw.qsa.k_proj.valid() || !lw.qsa.v_proj.valid() || !lw.qsa.idx_qk_proj.valid())) {
                if (ok) {
                    ok = false;
                    if (out_err) *out_err = "Missing QSA QKV/Indexer projections at layer " + std::to_string(l_idx);
                }
            }
            lw.qsa.o_proj     = req(l_idx, SF_ROLE_QSA_O_PROJ,     "qsa.o_proj",     &ok);
            lw.qsa.q_norm     = req(l_idx, SF_ROLE_QSA_Q_NORM,     "qsa.q_norm",     &ok);
            lw.qsa.k_norm     = req(l_idx, SF_ROLE_QSA_K_NORM,     "qsa.k_norm",     &ok);
            lw.qsa.idx_q_norm = req(l_idx, SF_ROLE_QSA_IDX_Q_NORM, "qsa.idx_q_norm", &ok);
            lw.qsa.idx_k_norm = req(l_idx, SF_ROLE_QSA_IDX_K_NORM, "qsa.idx_k_norm", &ok);
        } else {
            lw.gdn.fused_in_proj = opt(l_idx, SF_ROLE_GDN_FUSED_IN_PROJ);
            lw.gdn.in_proj_qkv   = opt(l_idx, SF_ROLE_GDN_IN_PROJ_QKV);
            lw.gdn.in_proj_z     = opt(l_idx, SF_ROLE_GDN_IN_PROJ_Z);
            lw.gdn.in_proj_b     = opt(l_idx, SF_ROLE_GDN_IN_PROJ_B);
            lw.gdn.in_proj_a     = opt(l_idx, SF_ROLE_GDN_IN_PROJ_A);
            if (!lw.gdn.fused_in_proj.valid() &&
                (!lw.gdn.in_proj_qkv.valid() || !lw.gdn.in_proj_z.valid() ||
                 !lw.gdn.in_proj_b.valid() || !lw.gdn.in_proj_a.valid())) {
                if (ok) {
                    ok = false;
                    if (out_err) *out_err = "Missing GDN input projections at layer " + std::to_string(l_idx);
                }
            }
            lw.gdn.conv1d   = req(l_idx, SF_ROLE_GDN_CONV1D,   "gdn.conv1d",   &ok);
            lw.gdn.a_log    = req(l_idx, SF_ROLE_GDN_A_LOG,    "gdn.A_log",    &ok);
            lw.gdn.dt_bias  = req(l_idx, SF_ROLE_GDN_DT_BIAS,  "gdn.dt_bias",  &ok);
            lw.gdn.norm     = req(l_idx, SF_ROLE_GDN_NORM,     "gdn.norm",     &ok);
            lw.gdn.out_proj = req(l_idx, SF_ROLE_GDN_OUT_PROJ, "gdn.out_proj", &ok);
        }

        lw.moe.router_gate        = req(l_idx, SF_ROLE_MOE_ROUTER_GATE,          "moe.router_gate", &ok);
        lw.moe.experts_gate_up    = opt(l_idx, SF_ROLE_MOE_EXPERTS_GATE_UP);
        lw.moe.experts_gate       = opt(l_idx, SF_ROLE_MOE_EXPERTS_GATE);
        lw.moe.experts_up         = opt(l_idx, SF_ROLE_MOE_EXPERTS_UP);
        lw.moe.experts_down       = req(l_idx, SF_ROLE_MOE_EXPERTS_DOWN,         "moe.experts_down", &ok);
        lw.moe.shared_gate_scalar = req(l_idx, SF_ROLE_SHARED_EXPERT_GATE_SCALAR,"moe.shared_gate", &ok);
        lw.moe.shared_gate_up     = opt(l_idx, SF_ROLE_SHARED_EXPERT_GATE_UP);
        lw.moe.shared_gate        = opt(l_idx, SF_ROLE_SHARED_EXPERT_GATE);
        lw.moe.shared_up          = opt(l_idx, SF_ROLE_SHARED_EXPERT_UP);
        lw.moe.shared_down        = req(l_idx, SF_ROLE_SHARED_EXPERT_DOWN,       "moe.shared_down", &ok);

        if (!lw.moe.experts_gate_up.valid() || !lw.moe.shared_gate_up.valid()) {
            if (ok) {
                ok = false;
                if (out_err) *out_err = "Expected fused MoE gate_up weights at layer " + std::to_string(l_idx);
            }
        }
    };

    for (int l = 0; l < kNumLayers; ++l) {
        bind_layer_common(
            l,
            weights_.layers[static_cast<size_t>(l)],
            is_full_attn_layer(l),
            full_attn_ordinal(l),
            linear_attn_ordinal(l)
        );
    }

    if (loader_.has_mtp() || has_companion()) {
        weights_.mtp.pre_norm_emb  = req(40, SF_ROLE_MTP_PRE_NORM_EMB,  "mtp.pre_norm_emb",  &ok);
        weights_.mtp.pre_norm_hid  = req(40, SF_ROLE_MTP_PRE_NORM_HID,  "mtp.pre_norm_hid",  &ok);
        weights_.mtp.fc_emb        = req(40, SF_ROLE_MTP_FC_EMB,        "mtp.fc_emb",        &ok);
        weights_.mtp.fc_hid        = req(40, SF_ROLE_MTP_FC_HID,        "mtp.fc_hid",        &ok);
        weights_.mtp.final_hc.norm = req(40, SF_ROLE_MTP_FINAL_HC_NORM, "mtp.final_hc.norm", &ok);
        weights_.mtp.final_hc.down = req(40, SF_ROLE_MTP_FINAL_HC_DOWN, "mtp.final_hc.down", &ok);
        weights_.mtp.final_hc.up   = req(40, SF_ROLE_MTP_FINAL_HC_UP,   "mtp.final_hc.up",   &ok);
        bind_layer_common(40, weights_.mtp.layer, /*is_full=*/true, kMtpVirtualQsaOrdinal, -1);
        weights_.mtp.loaded = ok;
    }

    if (loader_.has_dflash2()) {
        weights_.dflash.fc           = req(-1, SF_ROLE_DFLASH_FC,           "dflash.fc",           &ok);
        weights_.dflash.hidden_norm  = req(-1, SF_ROLE_DFLASH_HIDDEN_NORM,  "dflash.hidden_norm",  &ok);
        weights_.dflash.final_norm   = req(-1, SF_ROLE_DFLASH_FINAL_NORM,   "dflash.final_norm",   &ok);
        weights_.dflash.cand_hproj   = req(-1, SF_ROLE_DFLASH_CAND_HPROJ,   "dflash.cand_hproj",   &ok);
        weights_.dflash.cand_pred_cb = req(-1, SF_ROLE_DFLASH_CAND_PRED_CB, "dflash.cand_pred_cb", &ok);
        weights_.dflash.cand_succ_cb = req(-1, SF_ROLE_DFLASH_CAND_SUCC_CB, "dflash.cand_succ_cb", &ok);

        for (int dl = 0; dl < kDFlashNumLayers; ++dl) {
            auto& df = weights_.dflash.layers[static_cast<size_t>(dl)];
            df.in_norm        = req(dl, SF_ROLE_DFLASH_IN_NORM,        "dflash.in_norm",        &ok);
            df.attn_conv_base = req(dl, SF_ROLE_DFLASH_ATTN_CONV_BASE, "dflash.attn_conv_base", &ok);
            df.attn_conv_proj = req(dl, SF_ROLE_DFLASH_ATTN_CONV_PROJ, "dflash.attn_conv_proj", &ok);
            df.qkv_fused      = opt(dl, SF_ROLE_DFLASH_QKV_FUSED);
            df.q_proj         = opt(dl, SF_ROLE_DFLASH_Q_PROJ);
            df.k_proj         = opt(dl, SF_ROLE_DFLASH_K_PROJ);
            df.v_proj         = opt(dl, SF_ROLE_DFLASH_V_PROJ);
            df.o_proj         = req(dl, SF_ROLE_DFLASH_O_PROJ,         "dflash.o_proj",         &ok);
            df.q_norm         = req(dl, SF_ROLE_DFLASH_Q_NORM,         "dflash.q_norm",         &ok);
            df.k_norm         = req(dl, SF_ROLE_DFLASH_K_NORM,         "dflash.k_norm",         &ok);
            df.post_norm      = req(dl, SF_ROLE_DFLASH_POST_NORM,      "dflash.post_norm",      &ok);
            df.mlp_conv_base  = req(dl, SF_ROLE_DFLASH_MLP_CONV_BASE,  "dflash.mlp_conv_base",  &ok);
            df.mlp_conv_proj  = req(dl, SF_ROLE_DFLASH_MLP_CONV_PROJ,  "dflash.mlp_conv_proj",  &ok);
            df.mlp_gate_up    = opt(dl, SF_ROLE_DFLASH_MLP_GATE_UP);
            df.mlp_gate       = opt(dl, SF_ROLE_DFLASH_MLP_GATE);
            df.mlp_up         = opt(dl, SF_ROLE_DFLASH_MLP_UP);
            df.mlp_down       = req(dl, SF_ROLE_DFLASH_MLP_DOWN,       "dflash.mlp_down",       &ok);
            if (!df.qkv_fused.valid() && (!df.q_proj.valid() || !df.k_proj.valid() || !df.v_proj.valid())) {
                if (ok) {
                    ok = false;
                    if (out_err) *out_err = "Missing DFlash2 QKV projections at layer " + std::to_string(dl);
                }
            }
            if (!df.mlp_gate_up.valid() && (!df.mlp_gate.valid() || !df.mlp_up.valid())) {
                if (ok) {
                    ok = false;
                    if (out_err) *out_err = "Missing DFlash2 MLP gate/up at layer " + std::to_string(dl);
                }
            }
        }
        weights_.dflash.loaded = ok;
    }

    return ok;
}

bool SfRuntime::compile_runtime_helper_kernels(std::string* out_err) {
    // Standalone kernel fixtures may initialize the context without the runtime.
    if (!ctx_.get_pso("sf_rt_moe_topk_parallel") &&
        !ctx_.compile_inline_msl("sf_runtime_helpers.metal", kRuntimeHelperMsl, /*prepend_sf_common=*/true, out_err)) {
        return false;
    }

    auto& pc = *pso_cache_;
    auto fetch = [&](const char* name, bool required) -> id<MTLComputePipelineState> {
        id<MTLComputePipelineState> pso = ctx_.get_pso(name);
        if (pso == nil && required && out_err && out_err->empty()) {
            *out_err = "Required Metal kernel PSO missing: " + std::string(name);
        }
        return pso;
    };

    if (is_full_bf16() && weights_.lm_head.quant_bits == 16u) {
        constexpr const char* names[] = {"sf_lm_bf16_1", "sf_lm_bf16_2", "sf_lm_bf16_3",
                                         "sf_lm_bf16_4", "sf_lm_bf16_8", "sf_lm_bf16_12", "sf_lm_bf16_16"};
        for (unsigned i = 0; i < 7; ++i) pc.lm_bf16[i] = fetch(names[i], true);
        constexpr const char* ll12_names[] = {"sf_lm_ll12_1", "sf_lm_ll12_2", "sf_lm_ll12_3",
                                               "sf_lm_ll12_4", "sf_lm_ll12_8", "sf_lm_ll12_12", "sf_lm_ll12_16"};
        for (unsigned i = 0; i < 7; ++i) pc.lm_ll12[i] = fetch(ll12_names[i], true);
        pc.ll12_gemv = fetch("sf_qmm_ll12_gemv", true);
        pc.ll12_packed[0] = fetch("sf_qmm_ll12_8", true);
        pc.ll12_packed[1] = fetch("sf_qmm_ll12_16", true);
        pc.ll12_packed[2] = fetch("sf_qmm_ll12_24", true);
        pc.bf16_packed[0] = fetch("sf_qmm_packed8", true);
        pc.bf16_packed[1] = fetch("sf_qmm_packed16", true);
        pc.bf16_packed[2] = fetch("sf_qmm_packed24", true);
        pc.bf16_packed[3] = fetch("sf_qmm_packed32", true);
        pc.bf16_packed[4] = fetch("sf_qmm_packed40", true);
        pc.bf16_packed[5] = fetch("sf_qmm_packed48", true);
    }
    pc.qmm_decode_gemv         = fetch("sf_qmm_decode_gemv", true);
    pc.qmm_verify_splitk       = fetch("sf_qmm_verify_splitk", true);
    pc.qmm_verify_wide         = fetch("sf_qmm_verify_wide", true);
    pc.moe_down_parallel9      = fetch("sf_moe_down_parallel9", true);
    pc.qmm_router_2048         = fetch("sf_qmm_router_2048", true);
    pc.qmm_rowmajor_m1        = fetch("sf_rt_qmm_rowmajor_m1",        true);
    pc.qmm_rowmajor_q4_g64    = fetch("sf_qmm_rowmajor_gemv_q4_g64", true);
    if (pc.m5) {
        constexpr const char* q8[] = {"sf_mpp_q8_16", "sf_mpp_q8_32", "sf_mpp_q8_64"};
        constexpr const char* bf[] = {"sf_mpp_bf16_16", "sf_mpp_bf16_32", "sf_mpp_bf16_64"};
        for (unsigned i = 0; i < 3; ++i) {
            pc.mpp_q8[i] = fetch(q8[i], true);
            pc.mpp_bf16[i] = fetch(bf[i], true);
        }
        pc.qmm_pair_q8_g64 = fetch("sf_qmm_pair_q8_g64", true);
        pc.qmm_q8_rows16 = fetch("sf_qmm_q8_rows16", true);
        pc.qmm_router_rows = fetch("sf_qmm_router_rows", true);
        pc.lm_q8_rows = fetch("sf_lm_head_q8_rows", true);
        pc.hc_up_pair_bf16 = fetch("sf_rt_hc_up_pair_bf16", true);
        pc.hc_mix_q8[0] = fetch("sf_hc_mix_q8_4", true);
        pc.hc_mix_q8[1] = fetch("sf_hc_mix_q8_8", true);
        pc.hc_mix_q8[2] = fetch("sf_hc_mix_q8_16", true);
        pc.mpp_hc_up[0][0] = fetch("sf_mpp_hc_up_bf16_16", true);
        pc.mpp_hc_up[0][1] = fetch("sf_mpp_hc_up_bf16_64", true);
        pc.mpp_hc_up[1][0] = fetch("sf_mpp_hc_up_q8_16", true);
        pc.mpp_hc_up[1][1] = fetch("sf_mpp_hc_up_q8_64", true);
    }
    pc.qmm_decode_q8_g64      = fetch("sf_qmm_decode_q8_g64", true);
    pc.qmm_rowmajor           = fetch("sf_qmm_rowmajor_gemv",         true);
    pc.ple_value_q4           = fetch("sf_rt_ple_value_q4",           true);
    pc.qmm_regdirect_64       = fetch("sf_qmm_g15d_regdirect",        true);
    pc.qmm_tiled_prefill_q4   = fetch("sf_qmm_tiled_prefill_q4", true);
    pc.qmm_tiled_prefill_q8   = fetch("sf_qmm_tiled_prefill_q8", true);
    pc.qmm_tiled_prefill_bf16 = fetch("sf_qmm_tiled_prefill_bf16", true);
    pc.qmm_tiled_prefill      = fetch("sf_qmm_tiled_prefill",         true);
    pc.embed_lookup_4s        = fetch("sf_embed_lookup_4stream",      true);
    pc.lm_head_logits         = fetch("sf_lm_head_logits",            true);
    pc.lm_greedy_stage1       = fetch("sf_lm_head_greedy_stage1",     true);
    pc.lm_gumbel_stage1       = fetch("sf_lm_head_gumbel_stage1",     true);
    pc.lm_greedy_reduce       = fetch("sf_lm_head_greedy_reduce",     true);
    pc.lm_greedy_topk         = fetch("sf_lm_head_greedy_topk",       true);
    pc.lm_top16_stage1        = fetch("sf_lm_head_top16_stage1",      true);
    pc.lm_top16_gumbel_stage1 = fetch("sf_lm_head_top16_gumbel_stage1", true);
    pc.lm_top16_reduce        = fetch("sf_lm_head_top16_reduce",      true);

    if (pc.m5) {
        pc.hc_reg_down[0] = fetch("sf_hc_reg_down_bf16", true);
        pc.hc_reg_down[1] = fetch("sf_hc_reg_down_q8", true);
        pc.hc_reg_up[0][0] = fetch("sf_hc_reg_up_bf16_1", true);
        pc.hc_reg_up[0][1] = fetch("sf_hc_reg_up_bf16_4", true);
        pc.hc_reg_up[1][0] = fetch("sf_hc_reg_up_q8_1", true);
        pc.hc_reg_up[1][1] = fetch("sf_hc_reg_up_q8_4", true);
        const char* hc_reg = std::getenv("SF_HC_REG");
        // Retain the two-dispatch variant for A/B tests. Repeated RMS work
        // was slower than the three-dispatch path on the 40-core M5 Max.
        pc.hc_reg = hc_reg && !std::strcmp(hc_reg, "1");
        pc.mpp_hc_split[0] = fetch("sf_mpp_hc_split_bf16", true);
        pc.mpp_hc_split[1] = fetch("sf_mpp_hc_split_q8", true);
        pc.mpp_hc_reduce = fetch("sf_mpp_hc_reduce", true);
    }
    pc.hc_norm_8192           = fetch("sf_hc_norm_8192",              true);
    pc.hc_norm_down_m1        = fetch("sf_rt_hc_norm_down_m1",        true);
    pc.hc_inject_norm_down_m1 = fetch("sf_rt_hc_inject_norm_down_m1", true);
    pc.hc_inject_down_bf16    = fetch("sf_hc_inject_down_bf16", true);
    pc.hc_inject_down_q4      = fetch("sf_hc_inject_down_q4", true);
    pc.hc_inject_down_q8      = fetch("sf_hc_inject_down_q8", true);
    pc.hc_down_split_q8       = fetch("sf_hc_down_split_q8", true);
    pc.hc_down_split   = fetch("sf_hc_down_split",      true);
    pc.hc_mix8        = fetch("sf_hc_mix8", true);
    pc.hc_mix16       = fetch("sf_hc_mix16", true);
    pc.hc_mix24       = fetch("sf_hc_mix24", true);
    pc.hc_inject_norm = fetch("sf_hc_inject_norm", true);
    pc.hc_down_silu_inj       = fetch("sf_rt_hc_down_fast",           true);
    pc.hc_up_m1_to_3          = fetch("sf_rt_hc_up_m1_to_3",          true);
    pc.hc_up_gate_mix         = fetch("sf_rt_hc_up_fast",             true);
    pc.hc_mix_and_inject      = fetch("sf_hc_mix_and_inject",         true);
    pc.hc_inject_add          = fetch("sf_hc_inject_add",             true);
    pc.ple_gather             = fetch("sf_ple_gather",                true);
    pc.ple_gate_norm          = fetch("sf_ple_gate_norm",             true);
    pc.ple_dilated_conv       = fetch("sf_ple_dilated_conv_add",      true);
    pc.ple_commit             = fetch("sf_ple_commit",                true);
    if (pc.m5) pc.prefill_gather_last = fetch("sf_prefill_gather_last", true);

    if (pc.m5) {
        auto enabled = [](const char* key) {
            const char* v = std::getenv(key);
            return v && !std::strcmp(v, "1");
        };
        pc.moe_m5_short = !enabled("SF_M5_MOE_DIRECT");
        pc.moe_m5_wide = !enabled("SF_M5_MOE_LEGACY_WIDE");
        pc.moe_m5_route_short = fetch("sf_moe_m5_route_short", true);
        pc.moe_m5_buckets_packed = fetch("sf_moe_m5_buckets_packed", true);
        pc.moe_m5_buckets = fetch("sf_moe_m5_buckets", true);
        pc.moe_m5_combine = fetch("sf_moe_m5_combine", true);
        constexpr const char* formats[] = {"q8", "ll12", "bf16"};
        for (unsigned kind = 0; kind < 3; ++kind) {
            for (unsigned stage = 0; stage < 2; ++stage) {
                const auto name = std::string(stage ? "down_" : "up_") + formats[kind];
                pc.moe_m5_vec[kind][stage] = fetch(("sf_moe_m5_vec_" + name).c_str(), true);
                for (unsigned i = 0; i < 4; ++i) {
                    const auto key = "sf_moe_m5_mat_" + name + "_" + std::to_string(8u << i);
                    pc.moe_m5_mat[kind][i][stage] = fetch(key.c_str(), true);
                }
            }
        }
    }
    pc.moe_router_topk_only   = fetch("sf_moe_router_topk_only",      true);
    pc.moe_ll12_up_select       = fetch("sf_moe_ll12_up_select", true);
    pc.moe_ll12_down_parallel9  = fetch("sf_moe_ll12_down_parallel9", true);
    pc.moe_group_up_ll12        = fetch("sf_moe_group_up_ll12", true);
    pc.moe_group_down_ll12      = fetch("sf_moe_group_down_ll12", true);
    pc.rt_moe_up_ll12           = fetch("sf_rt_moe_up_ll12", true);
    pc.rt_moe_down_ll12         = fetch("sf_rt_moe_down_ll12", true);
    pc.rt_moe_up_row_ll12[0]   = fetch("sf_rt_moe_up_row_ll12_8", true);
    pc.rt_moe_up_row_ll12[1]   = fetch("sf_rt_moe_up_row_ll12_32", true);
    pc.rt_moe_down_row_ll12[0] = fetch("sf_rt_moe_down_row_ll12_8", true);
    pc.rt_moe_down_row_ll12[1] = fetch("sf_rt_moe_down_row_ll12_32", true);
    pc.moe_q8_up_select       = fetch("sf_moe_q8_up_select", true);
    pc.moe_q8_down_parallel9  = fetch("sf_moe_q8_down_parallel9", true);
    pc.rt_moe_up_row_q8[0]    = fetch("sf_rt_moe_up_row_q8_8", true);
    pc.rt_moe_up_row_q8[1]    = fetch("sf_rt_moe_up_row_q8_32", true);
    pc.rt_moe_down_row_q8[0]  = fetch("sf_rt_moe_down_row_q8_8", true);
    pc.rt_moe_down_row_q8[1]  = fetch("sf_rt_moe_down_row_q8_32", true);
    pc.moe_group_small        = fetch("sf_moe_group_small", true);
    pc.moe_group_q8           = fetch("sf_moe_group_q8", true);
    pc.moe_group_up_q8        = fetch("sf_moe_group_up_q8", true);
    pc.moe_group_down_q8      = fetch("sf_moe_group_down_q8", true);
    pc.moe_group_up_bf16      = fetch("sf_moe_group_up_bf16", true);
    pc.moe_group_down_bf16    = fetch("sf_moe_group_down_bf16", true);
    pc.moe_q4_up_select       = fetch("sf_moe_q4_up_select",          true);
    pc.moe_q4_down_all9       = fetch("sf_moe_q4_down_all9",          true);
    pc.moe_direct_up_all9     = fetch("sf_moe_direct_up_all9",        true);
    pc.moe_direct_down_all9   = fetch("sf_moe_direct_down_all9",      true);
    pc.moe_router_csr         = fetch("sf_moe_router_csr",            true);
    pc.moe_topk_csr_fused     = fetch("sf_rt_moe_topk_csr",           true);
    pc.rt_moe_topk_parallel     = fetch("sf_rt_moe_topk_parallel",      true);
    pc.moe_bf16_up_select       = fetch("sf_moe_bf16_up_select",         true);
    pc.rt_moe_build_csr_fast    = fetch("sf_rt_moe_build_csr_fast",     true);
    pc.rt_moe_build_csr_tiled32 = fetch("sf_rt_moe_build_csr_tiled32",  true);
    pc.rt_moe_up_tiled8        = fetch("sf_rt_moe_up_tiled8",         true);
    pc.rt_moe_up_tiled32        = fetch("sf_rt_moe_up_tiled32",         true);
    pc.rt_moe_down_tiled8      = fetch("sf_rt_moe_down_tiled8",       true);
    pc.rt_moe_down_tiled32      = fetch("sf_rt_moe_down_tiled32",       true);
    pc.moe_router_topk          = fetch("sf_moe_router_topk_softmax",   true);
    pc.moe_build_csr            = fetch("sf_moe_build_csr",             true);
    pc.moe_up_swiglu            = fetch("sf_rt_moe_up_swiglu_exact",    true);
    pc.moe_down_accum           = fetch("sf_rt_moe_down_accum_exact",   true);
    pc.moe_up_swiglu_rm         = fetch("sf_moe_experts_up_swiglu",      true);
    pc.moe_down_accum_rm        = fetch("sf_moe_experts_down_accum",     true);
    pc.moe_sh_up_swiglu       = fetch("sf_rt_sh_up_fast",             true);
    pc.moe_sh_down_m1_to_3    = fetch("sf_rt_sh_down_m1_to_3",        true);
    pc.moe_shared_expert      = fetch("sf_rt_sh_down_fast",           true);

    pc.gdn_prep               = fetch("sf_gdn_prep",                true);
    pc.gdn_decode_inplace     = fetch("sf_gdn_decode_inplace",     true);
    pc.gdn_verify_step        = fetch("sf_gdn_verify_step",         true);
    pc.rt_gdn_verify_fast     = fetch("sf_rt_gdn_verify_fast",      true);
    pc.gdn_commit             = fetch("sf_gdn_commit",              true);
    pc.gdn_prefill_chunk      = fetch("sf_gdn_prefill_chunk",       true);
    pc.gdn_verify_chains      = fetch("sf_gdn_verify_chains",       true);
    pc.gdn_verify_paths       = fetch("sf_gdn_verify_paths",        true);
    pc.gdn_prefill_norm       = fetch("sf_gdn_prefill_norm",        true);
    pc.rt_gdn_conv_contig     = fetch("sf_rt_gdn_conv_contig",      true);
    pc.rt_hc_down_epilogue    = fetch("sf_rt_hc_down_epilogue",     true);
    pc.rt_hc_up_epilogue      = fetch("sf_rt_hc_up_epilogue",       true);
    pc.rt_sh_swiglu_scale     = fetch("sf_rt_shared_swiglu_scale",  true);
    pc.rt_sh_routed_combine   = fetch("sf_rt_shared_routed_combine",true);
    pc.rt_zero_slot_state     = fetch("sf_rt_zero_slot_state",      true);
    pc.rt_logits_argmax_gumbel = fetch("sf_rt_logits_argmax_gumbel",true);

    pc.qsa_prep_kv_idx      = fetch("sf_qsa_prep_kv_idx",         true);
    if (pc.m5) {
        pc.qsa_mpp_score = fetch("sf_qsa_mpp_score", true);
        pc.qsa_rank_prefill = fetch("sf_qsa_rank_prefill", true);
        pc.qsa_score_slots = fetch("sf_qsa_score_slots", true);
        pc.qsa_rank_slots = fetch("sf_qsa_rank_slots", true);
        // Eight heads share one KV slice. The narrow QK/PV matrices can
        // underfill MPP, independently of the much larger index projection.
        const char* mpp_attn = std::getenv("SF_MPP_ATTN");
        if (mpp_attn && !std::strcmp(mpp_attn, "1"))
            pc.qsa_mpp_prefill = fetch("sf_qsa_mpp_prefill", true);
    }
    pc.qsa_select_blocks    = fetch("sf_qsa_select_blocks",       true);
    pc.qsa_attn_decode      = fetch("sf_qsa_attn_decode_tree",    true);
    pc.qsa_attn_split_red   = fetch("sf_qsa_attn_split_reduce",   true);
    pc.qsa_attn_prefill     = fetch("sf_qsa_attn_prefill",        true);
    pc.qsa_commit_tree      = fetch("sf_qsa_commit_tree",         true);

    pc.mtp_input_fuse       = fetch("sf_mtp_input_fuse",          weights_.mtp.loaded);
    pc.mtp_combine          = fetch("sf_mtp_combine_streams",     weights_.mtp.loaded);
    pc.dflash_ctx_write     = fetch("sf_dflash_ctx_write",        weights_.dflash.loaded);
    pc.dflash_ctx_kv_write  = fetch("sf_dflash_ctx_kv_write",     weights_.dflash.loaded);
    pc.dflash_rmsnorm       = fetch("sf_dflash_rmsnorm",          weights_.dflash.loaded);
    pc.dflash_conv_prep     = fetch("sf_dflash_dyn_conv_prepare", weights_.dflash.loaded);
    pc.dflash_conv_fin      = fetch("sf_dflash_dyn_conv_finish",  weights_.dflash.loaded);
    pc.dflash_attn_blk8     = fetch("sf_dflash_attn_block8",      weights_.dflash.loaded);
    pc.dflash_swiglu        = fetch("sf_dflash_swiglu",           weights_.dflash.loaded);
    if (pc.m5 && weights_.dflash.loaded && !std::getenv("SF_DF_UNFUSED")) {
        pc.df_gate8 = fetch("sf_df_gate8", true);
        const auto& layers = weights_.dflash.layers;
        const bool packable = std::all_of(layers.begin(), layers.end(), [](const auto& w) {
            return w.k_proj.quant_bits == 16 && w.v_proj.quant_bits == 16 &&
                   w.k_proj.data.nbytes == 256*2048*2 && w.v_proj.data.nbytes == 256*2048*2 &&
                   w.k_norm.data.nbytes == 128*2 && w.k_proj.data.host_ptr &&
                   w.v_proj.data.host_ptr && w.k_norm.data.host_ptr;
        });
        if (packable) {
            constexpr size_t plane = 256 * 2048 * 2;
            pc.df_kv = ctx_.alloc_buffer(2 * plane * layers.size(), true, "DFlash layer KV");
            pc.df_norm = ctx_.alloc_buffer(256 * layers.size(), true, "DFlash layer K norm");
            if (pc.df_kv.valid() && pc.df_norm.valid()) {
                for (size_t i = 0; i < layers.size(); ++i) {
                    auto* dst = pc.df_kv.as<uint8_t>() + i * 2 * plane;
                    std::memcpy(dst, layers[i].k_proj.data.host_ptr, plane);
                    std::memcpy(dst + plane, layers[i].v_proj.data.host_ptr, plane);
                    std::memcpy(pc.df_norm.as<uint8_t>() + i * 256, layers[i].k_norm.data.host_ptr, 256);
                }
                pc.df_append5 = fetch("sf_df_append5", true);
            }
        }
    }
    pc.dflash_extract_top16 = fetch("sf_dflash_extract_top16",    weights_.dflash.loaded);
    pc.rt_dflash_top16_s1   = fetch("sf_rt_dflash_top16_s1",      weights_.dflash.loaded);
    pc.rt_dflash_top16_s2   = fetch("sf_rt_dflash_top16_s2",      weights_.dflash.loaded);
    if (weights_.dflash.loaded && (has_companion() || (is_full_bf16() && weights_.lm_head.quant_bits == 16u))) {
        pc.df_top32 = fetch("sf_df_top32", true);
        pc.df_edges32 = fetch("sf_df_edges32", true);
    }
    pc.dflash_cand_sel      = fetch("sf_df_edges",              weights_.dflash.loaded);
    if (pc.m5 && weights_.dflash.loaded && !std::getenv("SF_DFLASH_FULL_HEAD")) {
        const char* cfg = std::getenv("SF_DFLASH_BPE_ROWS");
        if (!cfg || !*cfg || !std::strcmp(cfg, "81920") || !std::strcmp(cfg, "65536")) {
            draft_static_rows_ = cfg && !std::strcmp(cfg, "65536") ? 65536 : spec::DraftVocabulary::kDefaultRows;
            pc.df_project_ids = fetch("sf_df_project_ids", true);
            pc.df_project_q4 = fetch("sf_df_project_q4", true);
            pc.df_restore_ids = fetch("sf_df_restore_ids", true);
            if (!pc.df_project_ids || !pc.df_project_q4 || !pc.df_restore_ids) return false;
            const uint64_t capacity = draft_static_rows_ + spec::DraftVocabulary::kDynamicRows;
            draft_ids_ = ctx_.alloc_buffer(2 * capacity * sizeof(int32_t), true, "draft_vocab_ids");
            // A failed optional allocation leaves the ordinary head active.
        }
    }

    auto fits = [](id<MTLComputePipelineState> pso, NSUInteger n) {
        return pso && pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= n;
    };
    if (!fits(pc.moe_ll12_up_select, 128) || !fits(pc.moe_ll12_down_parallel9, 288) ||
        !fits(pc.moe_group_up_ll12, 128) || !fits(pc.moe_group_down_ll12, 128) ||
        !fits(pc.rt_moe_up_row_ll12[0], 128) || !fits(pc.rt_moe_up_row_ll12[1], 128) ||
        !fits(pc.rt_moe_down_row_ll12[0], 128) || !fits(pc.rt_moe_down_row_ll12[1], 128) ||
        (pc.m5 && !fits(pc.hc_up_pair_bf16, 128)) ||
        !fits(pc.moe_q8_up_select, 128) || !fits(pc.moe_q8_down_parallel9, 288) ||
        !fits(pc.rt_moe_up_row_q8[0], 128) || !fits(pc.rt_moe_up_row_q8[1], 128) ||
        !fits(pc.rt_moe_down_row_q8[0], 128) || !fits(pc.rt_moe_down_row_q8[1], 128) ||
        !fits(pc.moe_group_small, 512) || !fits(pc.qsa_select_blocks, 512) ||
        (pc.m5 && (!fits(pc.qsa_score_slots, 128) || !fits(pc.qsa_rank_slots, 512))) ||
        !fits(pc.moe_group_q8, 512) || !fits(pc.moe_group_up_q8, 128) || !fits(pc.moe_group_down_q8, 128) ||
        (weights_.dflash.loaded && (!fits(pc.dflash_extract_top16, 1024) ||
          !fits(pc.dflash_cand_sel, 512) || (pc.df_edges32 && !fits(pc.df_edges32, 512))))) {
        if (out_err && out_err->empty()) *out_err = "Unsupported SIMD width or Metal pipeline threadgroup limit";
        return false;
    }
    return (out_err == nullptr || out_err->empty());
}

// ============================================================================
// Radix Prefix Cache Recurrent State Snapshot & Restore (NEON + DFlash2 Sidecar)
// ============================================================================

std::shared_ptr<sf::state::SfRecurrentSnapshot> SfRuntime::capture_recurrent_snapshot(
    const sf::state::SfSlotState& slot,
    bool compress_gdn_bf16,
    const uint16_t* last_x_mixed
) {
    const auto& sb  = ctx_.state_buffers();
    const auto& lay = sb.layout;
    if (slot.slot_id < 0 || static_cast<uint32_t>(slot.slot_id) >= lay.max_slots) {
        return nullptr;
    }

    const size_t sid = static_cast<size_t>(slot.slot_id);
    auto snap = std::make_shared<sf::state::SfRecurrentSnapshot>();
    snap->seq_len     = slot.committed_len;
    snap->gdn_is_bf16 = compress_gdn_bf16;
    snap->ple_hist    = slot.ple_hist;
    snap->last_h8192  = slot.last_h8192;
    snap->hybrid_mtp_ready = slot.hybrid_mtp_len >= 0 && slot.hybrid_mtp_len >= slot.committed_len - 1;
    if (last_x_mixed) {
        snap->last_x_mixed_2048.assign(last_x_mixed, last_x_mixed + kHiddenSize);
    }

    const size_t gdn_elems = static_cast<size_t>(lay.gdn_state_f32_bytes_per_slot() / sizeof(float));
    float* gdn_src         = reinterpret_cast<float*>(
        sb.gdn_state.as<uint8_t>() + sid * lay.gdn_state_f32_bytes_per_slot()
    );
    if (compress_gdn_bf16) {
        snap->gdn_state.allocate(gdn_elems * sizeof(uint16_t));
        uint16_t* snap_bf16 = reinterpret_cast<uint16_t*>(snap->gdn_state.data());
        neon_f32_to_bf16(gdn_src, snap_bf16, gdn_elems);
        // Quantize active slot GDN state to the exact checkpointed BF16 lattice so cold
        // post-checkpoint decode and warm Radix checkpoint restore are 100.000% bit-identical!
        neon_bf16_to_f32(snap_bf16, gdn_src, gdn_elems);
    } else {
        snap->gdn_state.allocate(gdn_elems * sizeof(float));
        constexpr size_t parts = 15;
        auto* dst = snap->gdn_state.data();
        dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            const size_t first = i * gdn_elems / parts;
            const size_t count = (i + 1) * gdn_elems / parts - first;
            std::memcpy(dst + first * sizeof(float), gdn_src + first, count * sizeof(float));
        });
    }

    const size_t gdn_conv_u16 = static_cast<size_t>(lay.gdn_conv_bytes_per_slot() / sizeof(uint16_t));
    snap->gdn_conv.resize(gdn_conv_u16);
    std::memcpy(
        snap->gdn_conv.data(),
        sb.gdn_conv.as<uint8_t>() + sid * lay.gdn_conv_bytes_per_slot(),
        static_cast<size_t>(lay.gdn_conv_bytes_per_slot())
    );

    const size_t ple_conv_u16 = static_cast<size_t>(lay.ple_conv_bytes_per_slot() / sizeof(uint16_t));
    snap->ple_conv.resize(ple_conv_u16);
    std::memcpy(
        snap->ple_conv.data(),
        sb.ple_conv.as<uint8_t>() + sid * lay.ple_conv_bytes_per_slot(),
        static_cast<size_t>(lay.ple_conv_bytes_per_slot())
    );

    const int32_t df_len = weights_.dflash.loaded
                               ? std::max<int32_t>(0, sb.dflash_ctx_len.as<int32_t>()[sid])
                               : 0;
    if (df_len > 0 && df_len == slot.committed_len) {
        auto& sc = *snap;
        sc.ctx_len = df_len;
        const uint32_t active_rows = static_cast<uint32_t>(std::min<int32_t>(df_len, kDFlashSlidingWindow));
        sc.ring_rows_saved = active_rows;
        const size_t row_kv_u16   = static_cast<size_t>(kDFlashNumKvHeads) * kDFlashHeadDim; // 256
        const size_t layer_kv_u16 = static_cast<size_t>(kDFlashSlidingWindow) * row_kv_u16;
        const size_t slot_kv_u16  = static_cast<size_t>(kDFlashNumLayers) * layer_kv_u16;
        const size_t save_layer   = static_cast<size_t>(active_rows) * row_kv_u16;

        sc.ctx_k.resize(static_cast<size_t>(kDFlashNumLayers) * save_layer);
        sc.ctx_v.resize(static_cast<size_t>(kDFlashNumLayers) * save_layer);
        const uint16_t* k_slot = sb.dflash_ctx_k.as<uint16_t>() + sid * slot_kv_u16;
        const uint16_t* v_slot = sb.dflash_ctx_v.as<uint16_t>() + sid * slot_kv_u16;
        for (int dl = 0; dl < kDFlashNumLayers; ++dl) {
            std::memcpy(sc.ctx_k.data() + static_cast<size_t>(dl) * save_layer,
                        k_slot + static_cast<size_t>(dl) * layer_kv_u16,
                        save_layer * sizeof(uint16_t));
            std::memcpy(sc.ctx_v.data() + static_cast<size_t>(dl) * save_layer,
                        v_slot + static_cast<size_t>(dl) * layer_kv_u16,
                        save_layer * sizeof(uint16_t));
        }
    }
    return snap;
}

bool SfRuntime::valid_recurrent_snapshot(const state::SfRecurrentSnapshot& sc) const {
    const auto& lay = ctx_.state_buffers().layout;
    if (sc.seq_len < 0 || sc.ctx_len < 0 || (sc.ctx_len && sc.ctx_len != sc.seq_len) ||
        sc.ring_rows_saved != uint32_t(std::min<int32_t>(sc.ctx_len, kDFlashSlidingWindow))) return false;
    const size_t kv = size_t(sc.ring_rows_saved) * kDFlashNumLayers * kDFlashNumKvHeads * kDFlashHeadDim;
    const size_t bytes = lay.gdn_state_f32_bytes_per_slot() / (sc.gdn_is_bf16 ? 2 : 1);
    return sc.gdn_state.size() == bytes &&
           sc.gdn_conv.size() == lay.gdn_conv_bytes_per_slot() / sizeof(uint16_t) &&
           sc.ple_conv.size() == lay.ple_conv_bytes_per_slot() / sizeof(uint16_t) &&
           sc.ctx_k.size() == kv && sc.ctx_v.size() == kv &&
           (sc.last_h8192.empty() || sc.last_h8192.size() == kHcHiddenSize) &&
           (sc.last_x_mixed_2048.empty() || sc.last_x_mixed_2048.size() == kHiddenSize);
}

bool SfRuntime::restore_recurrent_snapshot(
    sf::state::SfSlotState& slot,
    const std::shared_ptr<const sf::state::SfRecurrentSnapshot>& snap
) {
    if (!snap || snap->seq_len != slot.committed_len || !valid_recurrent_snapshot(*snap))
        return false;
    auto& sb        = ctx_.state_buffers();
    const auto& lay = sb.layout;
    if (slot.slot_id < 0 || static_cast<uint32_t>(slot.slot_id) >= lay.max_slots) return false;

    const size_t sid = static_cast<size_t>(slot.slot_id);
    // Complete any throwing allocation before cancelling the deferred wipe.
    slot.last_h8192 = snap->last_h8192;
    ctx_.clear_slot_zero_pending(slot.slot_id);
    slot.ple_hist    = snap->ple_hist;
    slot.dflash_valid_from = snap->ctx_len == snap->seq_len
        ? std::max(0, snap->seq_len - kDFlashMaxContextRing) : snap->seq_len;
    slot.hybrid_mtp_len = slot.hybrid_mtp_len >= 0 && snap->can_resume_mtp(slot.committed_len)
        ? snap->seq_len - 1 : -1;

    const size_t gdn_elems = static_cast<size_t>(lay.gdn_state_f32_bytes_per_slot() / sizeof(float));
    float* gdn_dst = reinterpret_cast<float*>(
        sb.gdn_state.as<uint8_t>() + sid * lay.gdn_state_f32_bytes_per_slot()
    );
    const auto& sc = *snap;
    const size_t stride = size_t(kDFlashSlidingWindow) * kDFlashNumKvHeads * kDFlashHeadDim;
    const size_t saved = size_t(sc.ring_rows_saved) * kDFlashNumKvHeads * kDFlashHeadDim;
    const bool ring = weights_.dflash.loaded && sc.ctx_len > 0;
    if (weights_.dflash.loaded) sb.dflash_ctx_len.as<int32_t>()[sid] = std::max(0, sc.ctx_len);

    // A partial ring still uses a full layer stride in the destination.
    const size_t conv_bytes = lay.gdn_conv_bytes_per_slot();
    const size_t ple_bytes = lay.ple_conv_bytes_per_slot();
    auto copy_aux = [&](size_t i) {
        if (i == 0) {
            std::memcpy(sb.gdn_conv.as<uint8_t>() + sid * conv_bytes, sc.gdn_conv.data(), conv_bytes);
            std::memcpy(sb.ple_conv.as<uint8_t>() + sid * ple_bytes, sc.ple_conv.data(), ple_bytes);
        } else {
            const size_t layer = i - 1;
            const size_t dst = (sid * kDFlashNumLayers + layer) * stride;
            std::memcpy(sb.dflash_ctx_k.as<uint16_t>() + dst, sc.ctx_k.data() + layer * saved, saved * sizeof(uint16_t));
            std::memcpy(sb.dflash_ctx_v.as<uint16_t>() + dst, sc.ctx_v.data() + layer * saved, saved * sizeof(uint16_t));
        }
    };
    const size_t aux_count = 1 + (ring ? kDFlashNumLayers : 0);
    if (!sc.gdn_is_bf16) {
        // Two GDN layers per task. Join state, convolution and KV copies
        // before the next prefill can submit a command using this slot.
        constexpr size_t parts = 15;
        const auto* src = sc.gdn_state.data();
        dispatch_apply(parts + aux_count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
            if (i < parts) {
                const size_t first = i * gdn_elems / parts;
                const size_t count = (i + 1) * gdn_elems / parts - first;
                std::memcpy(gdn_dst + first, src + first * sizeof(float), count * sizeof(float));
            } else {
                copy_aux(i - parts);
            }
        });
    } else {
        neon_bf16_to_f32(reinterpret_cast<const uint16_t*>(sc.gdn_state.data()), gdn_dst, gdn_elems);
        for (size_t i = 0; i < aux_count; ++i) copy_aux(i);
    }
    return true;
}

// ============================================================================
// GPU Dispatch Building Blocks (Single-Encoder Zero-CPU-Sync Pipeline)
// ============================================================================

// Serial encoders (small verify batches, draft/commit and MTP) order dispatches.
static inline void buffer_barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType == MTLDispatchTypeConcurrent)
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

template <typename PC>
static void encode_embed_lookup_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfBufferSlice& tok_slice,
    const SfWeightTensor& embed_w,
    const SfBufferSlice& out_slice,
    uint32_t M,
    uint32_t out_dim
) {
    SfQmmParams p{
        M,
        static_cast<uint32_t>(kHiddenSize),
        out_dim,
        embed_w.group_size,
        embed_w.quant_bits,
        0u,
        static_cast<uint32_t>(kHiddenSize),
        out_dim
    };
    [enc setComputePipelineState:pc.embed_lookup_4s];
    bind_buf(enc, tok_slice,    pc.dummy_buf, 0);
    bind_buf(enc, embed_w.data, pc.dummy_buf, 1);
    bind_buf(enc, embed_w.sb,   pc.dummy_buf, 2);
    bind_buf(enc, out_slice,    pc.dummy_buf, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// sf_moe_group_q8 uses a 32-bit membership mask and byte-sized top-8 slot IDs.
static constexpr uint32_t kQ8GroupMax = 32u;

template <typename PC>
static void encode_qmm_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfBufferSlice& x_slice,
    const SfWeightTensor& w,
    const SfBufferSlice& y_slice,
    uint32_t M,
    uint32_t flags = 0u,
    uint32_t ld_x  = 0u,
    uint32_t ld_y  = 0u
) {
    const uint32_t N = static_cast<uint32_t>((w.ndim == 3u) ? w.shape[1] : w.shape[0]);
    const uint32_t K = static_cast<uint32_t>((w.ndim == 3u) ? w.shape[2] : w.shape[1]);
    SfQmmParams p{
        M,
        K,
        N,
        w.group_size,
        w.quant_bits,
        flags,
        (ld_x != 0u) ? ld_x : K,
        (ld_y != 0u) ? ld_y : N
    };

    // Dense LL12 overlays retain the original BF16 tensor as their escape
    // source. Use it directly for bulk products. Keep the verifier's anchor
    // order through 16 rows, even for a long prefix with a short final tile.
    const bool mpp_q8 = w.quant_bits == 8u && w.group_size == 64u;
    if (pc.m5 && M > 16u && (mpp_q8 || w.quant_bits == 16u) &&
        K == p.ld_x && K % 64u == 0u && N % 32u == 0u && (flags & ~kQmmFlagOutF32) == 0u) {
        const bool large = M >= 64u && N % 64u == 0u && (N >= 4096u || M >= 256u);
        const unsigned shape = large ? 2u : (M >= 32u ? 1u : 0u);
        const uint32_t tm = 16u << shape, tn = large ? 64u : 32u;
        [enc setComputePipelineState:mpp_q8 ? pc.mpp_q8[shape] : pc.mpp_bf16[shape]];
        bind_buf(enc, x_slice, pc.dummy_buf, 0);
        bind_buf(enc, w.data, pc.dummy_buf, 1);
        bind_buf(enc, w.sb, pc.dummy_buf, 2);
        bind_buf(enc, y_slice, pc.dummy_buf, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N / tn, (M + tm - 1u) / tm, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // Keep the per-row reduction independent of small speculative widths.
    // The grouped Metal path projects the shared LL12 expert separately.
    // Match the fused short-row dot order even outside single-slot verify.
    const bool scalar_shared = pc.scalar_order && M <= 12u && w.ll12_moe.valid();
    const bool vector_batch = (pc.vector_verify || scalar_shared) && w.quant_bits == 16u && K % 512u == 0u &&
                              N % 4u == 0u && p.ld_x % 8u == 0u;
    if (!vector_batch && pc.single_bf16 && M >= 5u && M <= 48u && w.packed_bf16.valid()) {
        const bool ll12 = M <= 24u && w.ll12_packed.valid();
        [enc setComputePipelineState:ll12 ? pc.ll12_packed[(M - 1) / 8] : pc.bf16_packed[(M - 1) / 8]];
        if (ll12) bind_buf(enc, w.ll12_packed, pc.dummy_buf, 2);
        bind_buf(enc, x_slice, pc.dummy_buf, 0);
        bind_buf(enc, w.packed_bf16, pc.dummy_buf, 1);
        bind_buf(enc, y_slice, pc.dummy_buf, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // The g15d kernel consumes swizzled Q4/Q8 and canonical BF16. Small
    // projections (HC injection and the shared gate) have no swizzled tiles.
    const bool can_mma = (K % 32u) == 0u && (N % 8u) == 0u;
    // 64x64 tiles underfill the device when projecting down to 256 columns.
    const bool narrow = N == 256u && (M <= 768u || (K == 8192u && w.quant_bits == 4u));
    const bool aligned = (p.ld_x % 8u) == 0u;
    const bool q4 = w.quant_bits == 4u && w.group_size == 64u;
    const bool q8 = w.quant_bits == 8u && w.group_size == 64u;
    // A 4096 -> 2048 output projection has only 32 column tiles. Keep
    // vector dots longer here than on the wide input and vocabulary heads.
    const bool q8_vector = q8 && aligned && N % 4u == 0u &&
        (M <= kQmmRowMajorMaxDecodeM || pc.vector_verify ||
         (K == 4096u && N == 2048u && M <= 48u) || (K == 2048u && N >= 8192u && M <= 12u) ||
         (M <= kQ8GroupMax && ((K == 2048u && N == 1024u) || (K == 512u && N == 2048u))));
    const bool use_regdirect = !pc.vector_verify && !q8_vector && M > kQmmRowMajorMaxDecodeM &&
                               (M <= kQmmRegDirectMaxM || narrow) && can_mma &&
                               (w.has_swizzle() || w.quant_bits == 16u);
    // Q4 packs have Q8 routers. Retain the FP32 affine router on wider
    // verification batches. BF16 routers use split-K above 16 rows.
    const bool wide = pc.wide_verify && M > 16u && M <= 48u;
    const bool router = (M <= 16u || (q8 && M <= kQ8GroupMax) || ((wide || pc.vector_verify) && w.quant_bits == 8u)) &&
        K == 2048u && N <= 512u && aligned &&
        (w.quant_bits == 16u || (w.quant_bits == 8u && (w.group_size == 64u || w.group_size == 128u)));
    const bool split_k = (M >= 5u || (M == 4u && K == 256u)) && (M <= 16u || wide) && aligned && can_mma &&
        (w.quant_bits == 16u || (q4 && K % 64u == 0u && w.has_swizzle()));
    MTLSize grid;
    // The 4096-wide output projections prefer raw BF16 at one row.
    const bool ll12 = w.ll12.valid() && (M <= 4u || vector_batch) && (M > 1u || K == 2048u);
    const bool rows_router = router && pc.m5 && q8 && N == 256u && M >= 2u && M <= 16u;
    if (rows_router) {
        [enc setComputePipelineState:pc.qmm_router_rows];
        grid = MTLSizeMake(N, 1, 1);
    } else if (router) {
        [enc setComputePipelineState:pc.qmm_router_2048];
        grid = MTLSizeMake(N, M, 1);
    } else if (q8_vector) {
        const bool pair = pc.m5 && M >= 2u && M <= 16u && N >= 2048u && N % 8u == 0u;
        const bool rows16 = pair && M > 8u;
        [enc setComputePipelineState:rows16 ? pc.qmm_q8_rows16 :
            (pair ? pc.qmm_pair_q8_g64 : pc.qmm_decode_q8_g64)];
        grid = MTLSizeMake(N / (pair ? 8u : 4u), rows16 ? 1u : (M + 7u) / 8u, 1);
    } else if ((M <= 4u || vector_batch) && aligned && K % 512u == 0u && N % 4u == 0u &&
               ((q4 && M <= 2u) || w.quant_bits == 16u)) {
        [enc setComputePipelineState:ll12 ? pc.ll12_gemv : pc.qmm_decode_gemv];
        grid = MTLSizeMake(N / 4u, (M + 7u) / 8u, 1);
    } else if (split_k) {
        [enc setComputePipelineState:wide ? pc.qmm_verify_wide : pc.qmm_verify_splitk];
        grid = MTLSizeMake(N / 8u, 1, 1);
    } else if (M == 1u && p.ld_x == K) {
        [enc setComputePipelineState:q8 ? pc.qmm_rowmajor : pc.qmm_rowmajor_m1];
        grid = MTLSizeMake((N + 7u) / 8u, 1, 1);
    } else if (!use_regdirect && M > (q8 ? kQmmRowMajorMaxDecodeM : kQmmRegDirectMaxM) &&
               N >= 16u && (K % 32u) == 0u) {
        [enc setComputePipelineState:q8 ? pc.qmm_tiled_prefill_q8 : q4 ? pc.qmm_tiled_prefill_q4 :
            (w.quant_bits == 16u ? pc.qmm_tiled_prefill_bf16 : pc.qmm_tiled_prefill)];
        grid = MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1);
    } else if (use_regdirect) {
        [enc setComputePipelineState:pc.qmm_regdirect_64];
        grid = MTLSizeMake((N + 63u) / 64u, (M + 15u) / 16u, 1);
    } else if (M <= kQmmRowMajorMaxDecodeM && w.quant_bits == 4u && w.group_size == 64u &&
               (N % 4u) == 0u && (p.ld_x % 4u) == 0u && N < kVocabSize) {
        [enc setComputePipelineState:pc.qmm_rowmajor_q4_g64];
        grid = MTLSizeMake(N / 4u, (M + 3u) / 4u, 1);
    } else {
        [enc setComputePipelineState:pc.qmm_rowmajor];
        grid = MTLSizeMake((N + 7u) / 8u, (M + 7u) / 8u, 1);
    }
    const auto& matrix = (!router && (split_k || use_regdirect) && w.quant_bits != 16u) ? w.swizzled : w.data;
    bind_buf(enc, x_slice, pc.dummy_buf, 0);
    bind_buf(enc, matrix,  pc.dummy_buf, 1);
    bind_buf(enc, ll12 && aligned ? w.ll12 : w.sb, pc.dummy_buf, 2);
    bind_buf(enc, y_slice, pc.dummy_buf, 3);
    [enc setBytes:&p length:sizeof(p) atIndex:4];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

// Qwen4 MoE tap i is the next attention mix, after the residual write,
// group norm and learned HC gates. The older Exp variant used a stream mean.
// Q8 HC down has only four column tiles, and the separate injection
// would have just one. Split across all 260 columns on short batches.
static constexpr uint32_t kQ8HcSplitMax = 64u;
template <typename PC, uint32_t Q8SplitMax = kQ8HcSplitMax>
static void encode_hc_pre_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfBufferSlice& H_slice,
    const SfHcWeights& hc_w,
    const SfBufferSlice& mixed_out,
    const SfBufferSlice& inj_out,
    uint32_t M,
    bool has_inject,
    uint32_t capture_slot = 0xFFFFFFFFu,
    bool fuse_hc = false,
    bool fuse_prev = false,
    uint32_t packed_short_rows = UINT32_MAX
) {
    SfHcParams hp{M, has_inject ? 1u : 0u, kRmsNormEps, capture_slot};
    SfHcWeightMetaHost wm{
        hc_w.down.quant_bits,
        hc_w.down.group_size,
        hc_w.up.quant_bits,
        hc_w.up.group_size
    };

    const bool q8 = wm.down_bits == 8u && wm.down_gs == 64u;
    if (pc.hc_reg && fuse_hc && M <= 16u && wm.up_bits == wm.down_bits &&
        ((q8 && wm.up_gs == 64u) || wm.down_bits == 16u)) {
        // The same injection buffer is both input and output. Do not modify
        // either it or the residual until all down projections have finished.
        hp.has_inject |= fuse_prev ? 2u : 0u;
        [enc setComputePipelineState:pc.hc_reg_down[q8]];
        bind_buf(enc, H_slice,           pc.dummy_buf, 0);
        bind_buf(enc, sc.branch_out,    pc.dummy_buf, 1);
        bind_buf(enc, sc.hc_inj_w,      pc.dummy_buf, 2);
        bind_buf(enc, hc_w.norm.data,   pc.dummy_buf, 3);
        bind_buf(enc, hc_w.down.data,   pc.dummy_buf, 4);
        bind_buf(enc, hc_w.down.sb,     pc.dummy_buf, 5);
        bind_buf(enc, hc_w.inj.data,    pc.dummy_buf, 6);
        bind_buf(enc, hc_w.inj.sb,      pc.dummy_buf, 7);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 8);
        [enc setBytes:&hp length:sizeof(hp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(has_inject ? 65u : 64u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        buffer_barrier(enc);
        [enc setComputePipelineState:pc.hc_reg_up[q8][M > 1u]];
        bind_buf(enc, H_slice,           pc.dummy_buf, 0);
        bind_buf(enc, sc.branch_out,    pc.dummy_buf, 1);
        bind_buf(enc, inj_out,          pc.dummy_buf, 2);
        bind_buf(enc, hc_w.norm.data,   pc.dummy_buf, 3);
        bind_buf(enc, hc_w.up.data,     pc.dummy_buf, 4);
        bind_buf(enc, hc_w.up.sb,       pc.dummy_buf, 5);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 6);
        bind_buf(enc, mixed_out,        pc.dummy_buf, 7);
        bind_buf(enc, sc.dflash_taps,   pc.dummy_buf, 8);
        [enc setBytes:&hp length:sizeof(hp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(512u, (M + 3u)/4u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    const bool split_down = q8 ? (M <= Q8SplitMax || pc.vector_verify) :
        ((wm.down_bits == 4u && wm.down_gs == 64u) || wm.down_bits == 16u) && M <= kQmmRegDirectMaxM;
    const bool wide_mpp = pc.m5 && M > 16u && (q8 || wm.down_bits == 16u);
    const bool tiled_down = wide_mpp || (!split_down && (q8 || M >= 48u));
    const bool packed_readout = !has_inject && packed_short_rows != UINT32_MAX;
    if ((M == 1u || packed_readout) && !fuse_hc && !q8) {
        // Single-token decode fast path: 2 dispatches total (fused `norm + down + inj`, then register-resident `K=256` `up + mix`)!
        [enc setComputePipelineState:pc.hc_norm_down_m1];
        bind_buf(enc, H_slice,          pc.dummy_buf, 0);
        bind_buf(enc, hc_w.norm.data,   pc.dummy_buf, 1);
        bind_buf(enc, sc.H_alt,         pc.dummy_buf, 2);
        bind_buf(enc, hc_w.down.data,   pc.dummy_buf, 3);
        bind_buf(enc, hc_w.down.sb,     pc.dummy_buf, 4);
        bind_buf(enc, hc_w.inj.data,    pc.dummy_buf, 5);
        bind_buf(enc, hc_w.inj.sb,      pc.dummy_buf, 6);
        bind_buf(enc, sc.hc_lowrank_tmp,pc.dummy_buf, 7);
        bind_buf(enc, inj_out,          pc.dummy_buf, 8);
        [enc setBytes:&hp length:sizeof(hp) atIndex:9];
        [enc setBytes:&wm length:sizeof(wm) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(has_inject ? 33u : 32u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        // 1. 0-centered `group_size=2048` RMSNorm `H [M, 8192] -> U [M, 8192]` (`sc.H_alt`)
        [enc setComputePipelineState:fuse_prev ? pc.hc_inject_norm : pc.hc_norm_8192];
        if (fuse_prev) {
            bind_buf(enc, sc.branch_out, pc.dummy_buf, 4);
            bind_buf(enc, sc.hc_inj_w, pc.dummy_buf, 5);
        }
        bind_buf(enc, H_slice,        pc.dummy_buf, 0);
        bind_buf(enc, hc_w.norm.data, pc.dummy_buf, 1);
        bind_buf(enc, sc.H_alt,       pc.dummy_buf, 2);
        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        buffer_barrier(enc);

        if (wide_mpp && has_inject && (M <= 256u || packed_short_rows != UINT32_MAX) &&
            hc_w.inj.quant_bits == wm.down_bits && (!q8 || hc_w.inj.group_size == 64u)) {
            // At most 16*260 floats per token in idle MoE scratch (capacity
            // 8192). Both projections are fully reduced before activation.
            // Sorted packed rows split at the 64-token boundary. Preserve
            // the exact serial K partition for each span, even above 256 total.
            auto project = [&](uint32_t first, uint32_t rows, uint32_t parts) {
                auto slice = [&](const SfBufferSlice& src, uint64_t stride) {
                    return src.subslice(first * stride, rows * stride);
                };
                const uint32_t cfg[2] = {rows, parts};
                [enc setComputePipelineState:pc.mpp_hc_split[q8]];
                bind_buf(enc, slice(sc.H_alt, 16384), pc.dummy_buf, 0);
                bind_buf(enc, hc_w.down.data,  pc.dummy_buf, 1);
                bind_buf(enc, hc_w.down.sb,    pc.dummy_buf, 2);
                bind_buf(enc, hc_w.inj.data,   pc.dummy_buf, 3);
                bind_buf(enc, hc_w.inj.sb,     pc.dummy_buf, 4);
                bind_buf(enc, sc.moe_down_tmp, pc.dummy_buf, 5);
                [enc setBytes:cfg length:sizeof(cfg) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(17, (rows + 15u) / 16u, parts)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                buffer_barrier(enc);
                [enc setComputePipelineState:pc.mpp_hc_reduce];
                bind_buf(enc, sc.moe_down_tmp, pc.dummy_buf, 0);
                bind_buf(enc, slice(sc.attn_mid, 512), pc.dummy_buf, 1);
                bind_buf(enc, slice(inj_out, 16), pc.dummy_buf, 2);
                [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            };
            if (packed_short_rows == UINT32_MAX) {
                project(0, M, M <= 64u ? 16u : (M <= 128u ? 8u : 4u));
            } else {
                if (packed_short_rows) project(0, packed_short_rows, 16u);
                if (packed_short_rows < M) {
                    buffer_barrier(enc);
                    project(packed_short_rows, M - packed_short_rows, 8u);
                }
            }
        } else if (tiled_down) {
            // Large batches use tiled QMM for both W_down and W_up.
            encode_qmm_impl(enc, pc, sc.H_alt, hc_w.down, sc.hc_lowrank_tmp, M, kQmmFlagOutF32);
            if (has_inject) {
                encode_qmm_impl(enc, pc, sc.H_alt, hc_w.inj, inj_out, M, kQmmFlagOutF32);
            }
            buffer_barrier(enc);
            uint32_t down_cfg[2] = {M, has_inject ? 1u : 0u};
            [enc setComputePipelineState:pc.rt_hc_down_epilogue];
            bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 0);
            bind_buf(enc, sc.attn_mid,       pc.dummy_buf, 1); // m_bf16 [M, 256]
            bind_buf(enc, inj_out,           pc.dummy_buf, 2);
            [enc setBytes:down_cfg length:sizeof(down_cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Small batches use a fused down + injection, then the regular up dispatch.
            [enc setComputePipelineState:q8 ? pc.hc_down_split_q8 :
                (split_down ? pc.hc_down_split : pc.hc_down_silu_inj)];
            bind_buf(enc, sc.H_alt,          pc.dummy_buf, 0);
            bind_buf(enc, hc_w.down.data,    pc.dummy_buf, 1);
            bind_buf(enc, hc_w.down.sb,      pc.dummy_buf, 2);
            bind_buf(enc, hc_w.inj.data,     pc.dummy_buf, 3);
            bind_buf(enc, hc_w.inj.sb,       pc.dummy_buf, 4);
            bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 5);
            bind_buf(enc, inj_out,           pc.dummy_buf, 6);
            [enc setBytes:&hp length:sizeof(hp) atIndex:7];
            [enc setBytes:&wm length:sizeof(wm) atIndex:8];
            const MTLSize grid = split_down
                ? MTLSizeMake(has_inject ? 260u : 256u, (M + 3u) / 4u, 1)
                : MTLSizeMake(has_inject ? 65u : 64u, (M + 7u) / 8u, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    buffer_barrier(enc);
    const bool up_q8 = wm.up_bits == 8u && wm.up_gs == 64u;
    const bool narrow_mix = pc.m5 && up_q8 && !tiled_down && M >= 2u && M <= 16u;
    if (narrow_mix || (wide_mpp && (up_q8 || wm.up_bits == 16u))) {
        const uint32_t tm = M >= 64u ? 64u : 16u;
        [enc setComputePipelineState:narrow_mix ? pc.hc_mix_q8[M <= 4u ? 0 : (M <= 8u ? 1 : 2)] :
            pc.mpp_hc_up[up_q8][tm == 64u]];
        bind_buf(enc, sc.H_alt, pc.dummy_buf, 0);
        bind_buf(enc, narrow_mix ? sc.hc_lowrank_tmp : sc.attn_mid, pc.dummy_buf, 1);
        bind_buf(enc, hc_w.up.data, pc.dummy_buf, 2);
        bind_buf(enc, hc_w.up.sb, pc.dummy_buf, 3);
        bind_buf(enc, mixed_out, pc.dummy_buf, 4);
        bind_buf(enc, sc.dflash_taps, pc.dummy_buf, 5);
        [enc setBytes:&hp length:sizeof(hp) atIndex:6];
        const auto grid = narrow_mix ? MTLSizeMake(2048u, 1, 1) : MTLSizeMake(256u, (M + tm - 1u)/tm, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (fuse_hc && wm.up_bits == 16u && !tiled_down && !pc.vector_verify && M >= 4u && M <= 24u) {
        const uint32_t threads = M > 16u ? 512u : 128u;
        [enc setComputePipelineState:M <= 8u ? pc.hc_mix8 : (M <= 16u ? pc.hc_mix16 : pc.hc_mix24)];
        bind_buf(enc, sc.H_alt, pc.dummy_buf, 0);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 1);
        bind_buf(enc, hc_w.up.data, pc.dummy_buf, 2);
        bind_buf(enc, mixed_out, pc.dummy_buf, 4);
        bind_buf(enc, sc.dflash_taps, pc.dummy_buf, 5);
        [enc setBytes:&hp length:sizeof(hp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    } else if (packed_readout || M <= 3u || (pc.vector_verify && !wide_mpp)) {
        const bool pair = pc.m5 && pc.vector_verify && pc.single_bf16 &&
                          wm.up_bits == 16u && M >= 2u && M <= 16u;
        [enc setComputePipelineState:pair ? pc.hc_up_pair_bf16 : pc.hc_up_m1_to_3];
        bind_buf(enc, sc.H_alt,          pc.dummy_buf, 0);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 1);
        bind_buf(enc, hc_w.up.data,      pc.dummy_buf, 2);
        bind_buf(enc, hc_w.up.sb,        pc.dummy_buf, 3);
        bind_buf(enc, mixed_out,         pc.dummy_buf, 4);
        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        [enc setBytes:&wm length:sizeof(wm) atIndex:6];
        bind_buf(enc, sc.dflash_taps,    pc.dummy_buf, 7);
        [enc dispatchThreadgroups:MTLSizeMake(256, pair ? (M + 1u) / 2u : M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_qmm_impl(enc, pc, tiled_down ? sc.attn_mid : sc.hc_lowrank_tmp, hc_w.up, sc.moe_down_tmp, M, kQmmFlagOutF32);
        buffer_barrier(enc);
        [enc setComputePipelineState:pc.rt_hc_up_epilogue];
        bind_buf(enc, sc.H_alt,        pc.dummy_buf, 0);
        bind_buf(enc, sc.moe_down_tmp, pc.dummy_buf, 1);
        bind_buf(enc, mixed_out,       pc.dummy_buf, 2);
        [enc setBytes:&hp length:sizeof(hp) atIndex:3];
        bind_buf(enc, sc.dflash_taps,  pc.dummy_buf, 4);
        [enc dispatchThreadgroups:MTLSizeMake(8, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

template <typename PC>
static void encode_hc_post_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfBufferSlice& H_slice,
    const SfBufferSlice& branch_slice,
    const SfBufferSlice& inj_slice,
    const SfBufferSlice& tap_slice,
    uint32_t M,
    uint32_t capture_slot = 0xFFFFFFFFu
) {
    SfHcParams hp{M, 1u, kRmsNormEps, capture_slot};
    [enc setComputePipelineState:pc.hc_inject_add];
    bind_buf(enc, H_slice,      pc.dummy_buf, 0);
    bind_buf(enc, branch_slice, pc.dummy_buf, 1);
    bind_buf(enc, inj_slice,    pc.dummy_buf, 2);
    bind_buf(enc, tap_slice,    pc.dummy_buf, 3);
    [enc setBytes:&hp length:sizeof(hp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(8, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// M == 1 fused `hc_inject_add` + next sublayer's `hc_norm + W_down + W_inj` + `W_up + mix` (optional DFlash2 capture)
// Reduces 2 dispatches (`hc_inject` + `hc_norm_down`) -> 1 dispatch (`-78` dispatches/token @ M=1!)
template <typename PC>
static void encode_hc_fused_step_m1(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfBufferSlice& H_in,
    const SfBufferSlice& branch_in,
    const SfBufferSlice& prev_inj,
    const SfBufferSlice& H_out,
    const SfBufferSlice& tap_slice,
    uint32_t prev_capture_slot,
    const SfHcWeights& next_hc_w,
    const SfBufferSlice& next_mixed_out,
    const SfBufferSlice& next_inj_out,
    bool next_has_inject
) {
    struct FusedCfg {
        uint32_t next_has_inject;
        uint32_t reserved;
        float    eps;
        uint32_t pad0;
    } fp{next_has_inject ? 1u : 0u, 0u, kRmsNormEps, 0u};

    SfHcWeightMetaHost wm{
        next_hc_w.down.quant_bits,
        next_hc_w.down.group_size,
        next_hc_w.up.quant_bits,
        next_hc_w.up.group_size
    };

    const bool q8 = wm.down_bits == 8u && wm.down_gs == 64u;
    const bool split_streams = q8 || (wm.down_bits == 4u && wm.down_gs == 64u) || wm.down_bits == 16u;
    [enc setComputePipelineState:wm.down_bits == 16u ? pc.hc_inject_down_bf16 :
        q8 ? pc.hc_inject_down_q8 : (split_streams ? pc.hc_inject_down_q4 : pc.hc_inject_norm_down_m1)];
    bind_buf(enc, H_in,                pc.dummy_buf, 0);
    bind_buf(enc, branch_in,           pc.dummy_buf, 1);
    bind_buf(enc, prev_inj,            pc.dummy_buf, 2);
    bind_buf(enc, H_out,               pc.dummy_buf, 3);
    bind_buf(enc, next_hc_w.norm.data, pc.dummy_buf, 5);
    bind_buf(enc, sc.H_alt,            pc.dummy_buf, 6);
    bind_buf(enc, next_hc_w.down.data, pc.dummy_buf, 7);
    bind_buf(enc, next_hc_w.down.sb,   pc.dummy_buf, 8);
    bind_buf(enc, next_hc_w.inj.data,  pc.dummy_buf, 9);
    bind_buf(enc, next_hc_w.inj.sb,    pc.dummy_buf, 10);
    bind_buf(enc, sc.hc_lowrank_tmp,   pc.dummy_buf, 11);
    bind_buf(enc, next_inj_out,        pc.dummy_buf, 12);
    [enc setBytes:&fp length:sizeof(fp) atIndex:13];
    [enc setBytes:&wm length:sizeof(wm) atIndex:14];
    const uint32_t cols_per_group = q8 ? 1u : (split_streams ? 2u : 8u);
    const uint32_t groups = ((next_has_inject ? 260u : 256u) + cols_per_group - 1u) / cols_per_group;
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    buffer_barrier(enc);
    SfHcParams hp{1u, next_has_inject ? 1u : 0u, kRmsNormEps, prev_capture_slot};
    [enc setComputePipelineState:pc.hc_up_m1_to_3];
    bind_buf(enc, sc.H_alt,          pc.dummy_buf, 0);
    bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 1);
    bind_buf(enc, next_hc_w.up.data, pc.dummy_buf, 2);
    bind_buf(enc, next_hc_w.up.sb,   pc.dummy_buf, 3);
    bind_buf(enc, next_mixed_out,    pc.dummy_buf, 4);
    [enc setBytes:&hp length:sizeof(hp) atIndex:5];
    [enc setBytes:&wm length:sizeof(wm) atIndex:6];
    bind_buf(enc, tap_slice,         pc.dummy_buf, 7);
    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

template <typename PC>
static void encode_ple_layer1_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfGpuStateBuffers& sb,
    const SfPleWeights& ple_w,
    const SfBufferSlice& H_slice,
    const SfBufferSlice& tok_slice,
    const SfBufferSlice& meta_slice,
    uint32_t M,
    bool is_prefill_chunk,
    int32_t prefill_slot_id,
    bool inplace = false
) {
    // In-place batches have exactly one row per slot, so a channel can
    // read and advance its own PLE history without another dispatch.
    const uint32_t pad0 = is_prefill_chunk ? (1u | (static_cast<uint32_t>(prefill_slot_id) << 1))
                                           : (inplace ? 0x80000000u : 0u);
    SfPleParams pp{M, sf_ple_shard_format(ple_w.shard.quant_bits, ple_w.shard.group_size),
                   kRmsNormEps, pad0};

    const bool host = (ple_w.shard.flags & pack::SF_TENSOR_FLAG_EXTERNAL_PLE) != 0;
    if (!host) {
        [enc setComputePipelineState:pc.ple_gather];
        bind_buf(enc, tok_slice,          pc.dummy_buf, 0);
        bind_buf(enc, meta_slice,         pc.dummy_buf, 1);
        bind_buf(enc, ple_w.shard.data,   pc.dummy_buf, 2);
        bind_buf(enc, ple_w.shard.sb,     pc.dummy_buf, 3);
        bind_buf(enc, sc.ple_multipliers, pc.dummy_buf, 4);
        bind_buf(enc, sc.ple_vocab_sizes, pc.dummy_buf, 5);
        bind_buf(enc, sc.ple_offsets,     pc.dummy_buf, 6);
        bind_buf(enc, sc.x_mixed,         pc.dummy_buf, 7);
        [enc setBytes:&pp length:sizeof(pp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        buffer_barrier(enc);
    }
    const auto& input = host ? sc.ple_input_bf16 : sc.x_mixed;
    encode_qmm_impl(enc, pc, input, ple_w.key_proj, sc.ple_tmp_8192, M);
    const auto& value = ple_w.val_proj;
    if (M > kQmmRowMajorMaxDecodeM && M <= kQmmRegDirectMaxM && value.has_swizzle() &&
        value.quant_bits == 4u && value.group_size == 64u) {
        SfQmmParams vp{M, kHiddenSize, kHiddenSize, 64u, 4u, 0u, kHiddenSize, kHiddenSize};
        [enc setComputePipelineState:pc.ple_value_q4];
        bind_buf(enc, input,     pc.dummy_buf, 0);
        bind_buf(enc, value.swizzled, pc.dummy_buf, 1);
        bind_buf(enc, value.sb,       pc.dummy_buf, 2);
        bind_buf(enc, sc.branch_out,  pc.dummy_buf, 3);
        [enc setBytes:&vp length:sizeof(vp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kHiddenSize / 64u, (M + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_qmm_impl(enc, pc, input, value, sc.branch_out, M);
    }

    buffer_barrier(enc);
    [enc setComputePipelineState:pc.ple_gate_norm];
    bind_buf(enc, sc.ple_tmp_8192,       pc.dummy_buf, 0);
    bind_buf(enc, sc.branch_out,         pc.dummy_buf, 1);
    bind_buf(enc, H_slice,               pc.dummy_buf, 2);
    bind_buf(enc, ple_w.norm_key.data,   pc.dummy_buf, 3);
    bind_buf(enc, ple_w.norm_query.data, pc.dummy_buf, 4);
    bind_buf(enc, ple_w.norm_conv.data,  pc.dummy_buf, 5);
    bind_buf(enc, sc.H_alt,              pc.dummy_buf, 6);
    bind_buf(enc, sc.ple_tmp2_8192,      pc.dummy_buf, 7);
    [enc setBytes:&pp length:sizeof(pp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    buffer_barrier(enc);
    [enc setComputePipelineState:pc.ple_dilated_conv];
    bind_buf(enc, H_slice,           pc.dummy_buf, 0);
    bind_buf(enc, sc.H_alt,          pc.dummy_buf, 1);
    bind_buf(enc, sc.ple_tmp2_8192,  pc.dummy_buf, 2);
    bind_buf(enc, ple_w.conv1d.data, pc.dummy_buf, 3);
    bind_buf(enc, sb.ple_conv,       pc.dummy_buf, 4);
    bind_buf(enc, meta_slice,        pc.dummy_buf, 5);
    [enc setBytes:&pp length:sizeof(pp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(32, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (is_prefill_chunk && prefill_slot_id >= 0) {
        uint32_t commit_cfg[4] = {static_cast<uint32_t>(prefill_slot_id), M, M, 1u};
        buffer_barrier(enc);
        [enc setComputePipelineState:pc.ple_commit];
        bind_buf(enc, sb.ple_conv,      pc.dummy_buf, 0);
        bind_buf(enc, sc.ple_tmp2_8192, pc.dummy_buf, 1);
        bind_buf(enc, pc.dummy_buf,     pc.dummy_buf, 2);
        [enc setBytes:commit_cfg length:sizeof(commit_cfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
}

template <typename PC>
static void encode_gdn_layer_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfGpuStateBuffers& sb,
    const SfGdnWeights& gdn_w,
    int32_t gdn_ord,
    const SfBufferSlice& x_in,
    const SfBufferSlice& meta_slice,
    const SfBufferSlice& active_slots_slice,
    const SfBufferSlice& out_2048,
    uint32_t M,
    uint32_t num_seqs,
    bool is_prefill_chunk,
    int32_t prefill_slot_id,
    bool in_place_mode0,
    bool use_fast_gdn_24 = false,
    bool verify_chains = false
) {
    // Select per-GDN-layer verify buffers when `mode == 1` (speculative verify) so `sf_gdn_commit`
    // has all 30 layers' `k_norm`, `v_prep`, `g`, `beta`, `qkv_raw` preserved without recompute!
    const bool keep_for_commit = (!is_prefill_chunk && !in_place_mode0);
    const uint64_t ord_u64 = static_cast<uint64_t>(gdn_ord);
    const uint64_t vm      = static_cast<uint64_t>(sc.max_verify_m);

    SfBufferSlice qkv_slab = keep_for_commit
        ? sc.gdn_verify_qkv.subslice(ord_u64 * vm * kGdnFusedInDim * 2ULL, vm * kGdnFusedInDim * 2ULL)
        : sc.proj_qkv;
    SfBufferSlice k_buf = keep_for_commit
        ? sc.gdn_verify_k.subslice(ord_u64 * vm * kGdnKeyDim * 2ULL, vm * kGdnKeyDim * 2ULL)
        : sc.gdn_k_norm;
    SfBufferSlice v_buf = keep_for_commit
        ? sc.gdn_verify_v.subslice(ord_u64 * vm * kGdnValDim * 2ULL, vm * kGdnValDim * 2ULL)
        : sc.gdn_v_prep;
    SfBufferSlice g_buf = keep_for_commit
        ? sc.gdn_verify_g.subslice(ord_u64 * vm * kGdnValHeads * sizeof(float), vm * kGdnValHeads * sizeof(float))
        : sc.gdn_g_f32;
    SfBufferSlice b_buf = keep_for_commit
        ? sc.gdn_verify_beta.subslice(ord_u64 * vm * kGdnValHeads * sizeof(float), vm * kGdnValHeads * sizeof(float))
        : sc.gdn_beta_f32;

    SfBufferSlice qkv_s, z_s, b_in_s, a_in_s;
    uint32_t ld_qkv = 0u, ld_z = 0u, ld_ba = 0u;

    if (gdn_w.fused_in_proj.valid()) {
        encode_qmm_impl(enc, pc, x_in, gdn_w.fused_in_proj, qkv_slab, M);
        ld_qkv = static_cast<uint32_t>(kGdnFusedInDim); // 12352
        ld_z   = static_cast<uint32_t>(kGdnFusedInDim);
        ld_ba  = static_cast<uint32_t>(kGdnFusedInDim);
        qkv_s  = qkv_slab;
        z_s    = qkv_slab.subslice(8192ULL  * 2ULL, qkv_slab.nbytes - 8192ULL  * 2ULL);
        b_in_s = qkv_slab.subslice(12288ULL * 2ULL, qkv_slab.nbytes - 12288ULL * 2ULL);
        a_in_s = qkv_slab.subslice(12320ULL * 2ULL, qkv_slab.nbytes - 12320ULL * 2ULL);
    } else {
        const uint64_t qkv_nb = uint64_t(M) * 8192ULL * 2ULL;
        const uint64_t z_nb   = uint64_t(M) * 4096ULL * 2ULL;
        const uint64_t ba_nb  = sf::pack::align_up_u64(uint64_t(M) * 32ULL * 2ULL, 64ULL);
        qkv_s  = qkv_slab.subslice(0ULL, qkv_nb);
        z_s    = qkv_slab.subslice(qkv_nb, z_nb);
        b_in_s = qkv_slab.subslice(qkv_nb + z_nb, ba_nb);
        a_in_s = qkv_slab.subslice(qkv_nb + z_nb + ba_nb, ba_nb);
        encode_qmm_impl(enc, pc, x_in, gdn_w.in_proj_qkv, qkv_s,  M);
        encode_qmm_impl(enc, pc, x_in, gdn_w.in_proj_z,   z_s,    M);
        encode_qmm_impl(enc, pc, x_in, gdn_w.in_proj_b,   b_in_s, M);
        encode_qmm_impl(enc, pc, x_in, gdn_w.in_proj_a,   a_in_s, M);
    }

    // Use `mode = 1` in `sf_gdn_prep` for prefill chunks (`parent_row = m - 1`) so conv reads are
    // 100% race-free across all threadgroups AND support `ld_ba = 12352`, then update `gdn_conv`!
    const uint32_t prep_mode = (!is_prefill_chunk && in_place_mode0) ? 0u : 1u;
    SfGdnParams gp_prep{
        M,
        num_seqs,
        static_cast<uint32_t>(gdn_ord),
        prep_mode,
        kRmsNormEps,
        ld_qkv,
        ld_z,
        ld_ba
    };

    buffer_barrier(enc);
    [enc setComputePipelineState:pc.gdn_prep];
    bind_buf(enc, qkv_s,             pc.dummy_buf, 0);
    bind_buf(enc, b_in_s,            pc.dummy_buf, 1);
    bind_buf(enc, a_in_s,            pc.dummy_buf, 2);
    bind_buf(enc, gdn_w.conv1d.data, pc.dummy_buf, 3);
    bind_buf(enc, gdn_w.a_log.data,  pc.dummy_buf, 4);
    bind_buf(enc, gdn_w.dt_bias.data,pc.dummy_buf, 5);
    bind_buf(enc, meta_slice,        pc.dummy_buf, 6);
    bind_buf(enc, sb.gdn_conv,       pc.dummy_buf, 7);
    bind_buf(enc, sc.gdn_q_norm,     pc.dummy_buf, 8);
    bind_buf(enc, k_buf,             pc.dummy_buf, 9);
    bind_buf(enc, v_buf,             pc.dummy_buf, 10);
    bind_buf(enc, g_buf,             pc.dummy_buf, 11);
    bind_buf(enc, b_buf,             pc.dummy_buf, 12);
    [enc setBytes:&gp_prep length:sizeof(gp_prep) atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(64, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    buffer_barrier(enc);
    SfBufferSlice gdn_mid_4096 = sc.attn_mid.subslice(0ULL, uint64_t(M) * kGdnValDim * 2ULL);

    const bool single_prefill = is_prefill_chunk && num_seqs == 1u;
    if (is_prefill_chunk) {
        // Prep has finished reading all three historical rows. Move each
        // span's raw tail into its own slot before reusing the projection.
        const auto* spans = sc.commit_local_rows.as<uint32_t>();
        [enc setComputePipelineState:pc.rt_gdn_conv_contig];
        bind_buf(enc, sb.gdn_conv, pc.dummy_buf, 1);
        for (uint32_t i = 0; i < num_seqs; ++i) {
            const auto slot = single_prefill ? uint32_t(prefill_slot_id) : spans[i * 4];
            const uint32_t first = single_prefill ? 0u : spans[i * 4 + 1];
            const uint32_t rows = single_prefill ? M : spans[i * 4 + 2];
            const uint64_t stride = (ld_qkv ? ld_qkv : 8192u) * sizeof(uint16_t);
            SfRtGdnConvCfgHost ccfg{slot, uint32_t(gdn_ord), rows, ld_qkv};
            bind_buf(enc, qkv_s.subslice(first * stride, rows * stride), pc.dummy_buf, 0);
            [enc setBytes:&ccfg length:sizeof(ccfg) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Linear proposals can reuse the tiled recurrence without overwriting
    // persistent state. Branches need ancestor-specific deltas.
    // A single-row verify also has a valid span. Commit its state directly
    // using the same key partitions and RMS reduction as speculative chains.
    const bool write_chain = pc.vector_verify && in_place_mode0;
    // Replay each ancestor path in the same order as a contiguous chain,
    // including branches belonging to a later slot in a packed batch.
    const bool paths = (pc.vector_verify || (pc.m5 && pc.wide_verify)) &&
                       !is_prefill_chunk && !verify_chains && !in_place_mode0;
    if (is_prefill_chunk || verify_chains || write_chain || paths) {
        SfGdnParams gp_pf{
            M,
            num_seqs,
            static_cast<uint32_t>(gdn_ord),
            (is_prefill_chunk || write_chain) ? 3u : 1u,
            kRmsNormEps,
            ld_qkv,
            ld_z,
            single_prefill ? static_cast<uint32_t>(prefill_slot_id) : 0u
        };
        [enc setComputePipelineState:single_prefill ? pc.gdn_prefill_chunk :
            (paths ? pc.gdn_verify_paths : pc.gdn_verify_chains)];
        if (!single_prefill) bind_buf(enc, paths ? meta_slice : sc.commit_local_rows, pc.dummy_buf, 5);
        bind_buf(enc, sc.gdn_q_norm,   pc.dummy_buf, 0);
        bind_buf(enc, k_buf,           pc.dummy_buf, 1);
        bind_buf(enc, v_buf,           pc.dummy_buf, 2);
        bind_buf(enc, g_buf,           pc.dummy_buf, 3);
        bind_buf(enc, b_buf,           pc.dummy_buf, 4);
        bind_buf(enc, sb.gdn_state,    pc.dummy_buf, 7);
        // The routed output buffer is idle here and holds 8192 floats per token.
        bind_buf(enc, sc.moe_down_tmp, pc.dummy_buf, 8);
        [enc setBytes:&gp_pf length:sizeof(gp_pf) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(32, 4, paths ? M : num_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        buffer_barrier(enc);
        [enc setComputePipelineState:pc.gdn_prefill_norm];
        bind_buf(enc, sc.moe_down_tmp, pc.dummy_buf, 0);
        bind_buf(enc, z_s,             pc.dummy_buf, 5);
        bind_buf(enc, gdn_w.norm.data, pc.dummy_buf, 6);
        bind_buf(enc, gdn_mid_4096,    pc.dummy_buf, 8);
        [enc setBytes:&gp_pf length:sizeof(gp_pf) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        SfGdnParams gp_ver{
            M,
            num_seqs,
            static_cast<uint32_t>(gdn_ord),
            in_place_mode0 ? 0u : 1u,
            kRmsNormEps,
            ld_qkv,
            ld_z,
            ld_ba
        };
        [enc setComputePipelineState:in_place_mode0 ? pc.gdn_decode_inplace :
                                      (use_fast_gdn_24 ? pc.rt_gdn_verify_fast : pc.gdn_verify_step)];
        bind_buf(enc, sc.gdn_q_norm,      pc.dummy_buf, 0);
        bind_buf(enc, k_buf,              pc.dummy_buf, 1);
        bind_buf(enc, v_buf,              pc.dummy_buf, 2);
        bind_buf(enc, g_buf,              pc.dummy_buf, 3);
        bind_buf(enc, b_buf,              pc.dummy_buf, 4);
        bind_buf(enc, z_s,                pc.dummy_buf, 5);
        bind_buf(enc, gdn_w.norm.data,    pc.dummy_buf, 6);
        bind_buf(enc, meta_slice,         pc.dummy_buf, 7);
        const bool use_spans = !in_place_mode0 && use_fast_gdn_24;
        bind_buf(enc, use_spans ? sc.commit_local_rows : active_slots_slice, pc.dummy_buf, 8);
        bind_buf(enc, sb.gdn_state,       pc.dummy_buf, 9);
        bind_buf(enc, gdn_mid_4096,       pc.dummy_buf, 10);
        [enc setBytes:&gp_ver length:sizeof(gp_ver) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(32, num_seqs, 1) threadsPerThreadgroup:MTLSizeMake(in_place_mode0 ? 512 : 256, 1, 1)];
    }

    buffer_barrier(enc);
    encode_qmm_impl(enc, pc, gdn_mid_4096, gdn_w.out_proj, out_2048, M);
}

template <typename PC>
static void encode_qsa_layer_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfGpuStateBuffers& sb,
    const SfQsaWeights& qsa_w,
    int32_t qsa_ord,
    const SfBufferSlice& x_in,
    const SfBufferSlice& meta_slice,
    const SfBufferSlice& out_2048,
    uint32_t M,
    int32_t max_seq_pos,
    bool is_prefill_chunk,
    bool cache_only = false,
    uint32_t max_slot_rows = 1u
) {
    SfBufferSlice qg_s, k_s, v_s, idx_s;
    uint32_t fused_ld = 0u;

    if (qsa_w.fused_qkv_idx.valid()) {
        encode_qmm_impl(enc, pc, x_in, qsa_w.fused_qkv_idx, sc.proj_qkv, M);
        fused_ld = static_cast<uint32_t>(kQsaFusedInDim); // 9856
        qg_s     = sc.proj_qkv;
        k_s      = sc.proj_qkv.subslice(8192ULL * 2ULL, sc.proj_qkv.nbytes - 8192ULL * 2ULL);
        v_s      = sc.proj_qkv.subslice(8704ULL * 2ULL, sc.proj_qkv.nbytes - 8704ULL * 2ULL);
        idx_s    = sc.proj_qkv.subslice(9216ULL * 2ULL, sc.proj_qkv.nbytes - 9216ULL * 2ULL);
    } else {
        qg_s  = sc.proj_qkv;
        k_s   = sc.qsa_k_tmp;
        v_s   = sc.qsa_v_tmp;
        idx_s = sc.qsa_idx_tmp;
        encode_qmm_impl(enc, pc, x_in, qsa_w.q_proj,      qg_s,  M);
        encode_qmm_impl(enc, pc, x_in, qsa_w.k_proj,      k_s,   M);
        encode_qmm_impl(enc, pc, x_in, qsa_w.v_proj,      v_s,   M);
        encode_qmm_impl(enc, pc, x_in, qsa_w.idx_qk_proj, idx_s, M);
    }

    SfBufferSlice q_out_s  = sc.attn_mid.subslice(0ULL, uint64_t(M) * kQsaOutDim * 2ULL);
    SfBufferSlice qg_out_s = sc.attn_mid.subslice(uint64_t(sc.max_m) * kQsaOutDim * 2ULL, uint64_t(M) * kQsaOutDim * 2ULL);

    SfQsaParams qp{
        M,
        static_cast<uint32_t>(qsa_ord),
        kKvPageTokens,
        static_cast<uint32_t>(kQsaTopKBlocks),
        kQsaAttnScale,
        kQsaIdxScale,
        kRopeTheta,
        kRmsNormEps
    };
    uint32_t pool_cfg_prep[4] = {sb.layout.qsa_layers, sb.layout.max_pages_per_slot, fused_ld, 0u};

    buffer_barrier(enc);
    [enc setComputePipelineState:pc.qsa_prep_kv_idx];
    bind_buf(enc, qg_s,                 pc.dummy_buf, 0);
    bind_buf(enc, k_s,                  pc.dummy_buf, 1);
    bind_buf(enc, v_s,                  pc.dummy_buf, 2);
    bind_buf(enc, idx_s,                pc.dummy_buf, 3);
    bind_buf(enc, qsa_w.q_norm.data,    pc.dummy_buf, 4);
    bind_buf(enc, qsa_w.k_norm.data,    pc.dummy_buf, 5);
    bind_buf(enc, qsa_w.idx_q_norm.data,pc.dummy_buf, 6);
    bind_buf(enc, qsa_w.idx_k_norm.data,pc.dummy_buf, 7);
    bind_buf(enc, meta_slice,           pc.dummy_buf, 8);
    bind_buf(enc, sb.page_table,        pc.dummy_buf, 9);
    bind_buf(enc, q_out_s,              pc.dummy_buf, 10);
    bind_buf(enc, qg_out_s,             pc.dummy_buf, 11);
    bind_buf(enc, sc.qsa_q_idx,         pc.dummy_buf, 12);
    bind_buf(enc, sb.qsa_k,             pc.dummy_buf, 13);
    bind_buf(enc, sb.qsa_v,             pc.dummy_buf, 14);
    bind_buf(enc, sb.qsa_idx_raw,       pc.dummy_buf, 15);
    bind_buf(enc, sb.qsa_idx_blk,       pc.dummy_buf, 16);
    [enc setBytes:&qp length:sizeof(qp) atIndex:17];
    [enc setBytes:pool_cfg_prep length:sizeof(pool_cfg_prep) atIndex:18];
    [enc dispatchThreadgroups:MTLSizeMake(23, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // A one-layer MTP prefill has no downstream layer to consume attention.
    if (cache_only) return;
    // `query_end = seq_pos + 1`: when `seq_pos >= 2051`, `completed_blks = (seq_pos + 1) / 4 >= 513 > 512`!
    buffer_barrier(enc);
    const bool need_sparse = (max_seq_pos >= static_cast<int32_t>(kQsaDenseBypassMaxTokens));
    const uint32_t blocks = (static_cast<uint32_t>(max_seq_pos) + 1u) / 4u;
    static_assert(kKvPageTokens == 64 && kQsaTopKBlocks == 512 && kQsaCompressRatio == 4);
    // Long single-slot chains have enough independent rows to hide index
    // reads in the serial selector. Wider batches of short runs still benefit.
    const bool slot_scores = need_sparse && pc.m5 && pc.wide_verify && !is_prefill_chunk &&
        M <= 48u && max_slot_rows <= 40u &&
        sc.qsa_block_scores.nbytes >= uint64_t(M) * blocks * sizeof(float);
    const bool bulk_scores = need_sparse && pc.m5 && is_prefill_chunk && M > 16u &&
        sc.qsa_block_scores.nbytes >= 8ull * blocks * sizeof(float);
    if (slot_scores || bulk_scores) {
        // Reuse the existing index scratch in row strips. Its capacity is
        // max_verify_m × max_idx_blocks, independent of the prefill chunk.
        const uint32_t strip = slot_scores ? M : static_cast<uint32_t>(std::min<uint64_t>(
            M, (sc.qsa_block_scores.nbytes / (sizeof(float) * uint64_t(blocks))) & ~uint64_t{7}));
        for (uint32_t first = 0; first < M; first += strip) {
            const uint32_t rows = std::min(strip, M - first);
            const uint32_t cfg[4] = {sb.layout.qsa_layers, sb.layout.max_pages_per_slot, blocks, first};
            [enc setComputePipelineState:slot_scores ? pc.qsa_score_slots : pc.qsa_mpp_score];
            bind_buf(enc, sc.qsa_q_idx, pc.dummy_buf, 0);
            bind_buf(enc, sb.qsa_idx_blk, pc.dummy_buf, 1);
            bind_buf(enc, meta_slice, pc.dummy_buf, 2);
            bind_buf(enc, sb.page_table, pc.dummy_buf, 3);
            bind_buf(enc, sc.qsa_block_scores, pc.dummy_buf, 4);
            [enc setBytes:&qp length:sizeof(qp) atIndex:5];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((blocks + 31u)/32u, slot_scores ? rows : (rows + 7u)/8u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            buffer_barrier(enc);
            [enc setComputePipelineState:slot_scores ? pc.qsa_rank_slots : pc.qsa_rank_prefill];
            bind_buf(enc, sc.qsa_block_scores, pc.dummy_buf, 0);
            bind_buf(enc, meta_slice, pc.dummy_buf, 1);
            bind_buf(enc, sc.qsa_sel_blocks, pc.dummy_buf, 2);
            [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            buffer_barrier(enc);
        }
    } else if (need_sparse) {
        uint32_t pool_cfg_sel[4] = {sb.layout.qsa_layers, sb.layout.max_pages_per_slot, 0u, 2u};
        [enc setComputePipelineState:pc.qsa_select_blocks];
        bind_buf(enc, sc.qsa_q_idx,      pc.dummy_buf, 0);
        bind_buf(enc, sb.qsa_idx_blk,    pc.dummy_buf, 1);
        bind_buf(enc, meta_slice,        pc.dummy_buf, 2);
        bind_buf(enc, sb.page_table,     pc.dummy_buf, 3);
        bind_buf(enc, sc.qsa_sel_blocks, pc.dummy_buf, 4);
        [enc setBytes:&qp length:sizeof(qp) atIndex:5];
        [enc setBytes:pool_cfg_sel length:sizeof(pool_cfg_sel) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        buffer_barrier(enc);
    }

    SfBufferSlice sdpa_out = sc.gdn_conv_out.subslice(0ULL, uint64_t(M) * kQsaOutDim * 2ULL);

    // Small prompts have too few query tiles for the four-row attention grid.
    // Keep the decode path and its FP32 probabilities for short dense prefixes.
    if (is_prefill_chunk && M >= 32u && max_seq_pos >= 128) {
        uint32_t pool_cfg_pf[4] = {sb.layout.qsa_layers, sb.layout.max_pages_per_slot, 1u, need_sparse ? 2u : 0u};
        const bool mpp_attn = pc.qsa_mpp_prefill != nil;
        [enc setComputePipelineState:mpp_attn ? pc.qsa_mpp_prefill : pc.qsa_attn_prefill];
        bind_buf(enc, q_out_s,           pc.dummy_buf, 0);
        bind_buf(enc, qg_out_s,          pc.dummy_buf, 1);
        bind_buf(enc, sb.qsa_k,          pc.dummy_buf, 2);
        bind_buf(enc, sb.qsa_v,          pc.dummy_buf, 3);
        bind_buf(enc, meta_slice,        pc.dummy_buf, 4);
        bind_buf(enc, sb.page_table,     pc.dummy_buf, 5);
        bind_buf(enc, need_sparse ? sc.qsa_sel_blocks : pc.dummy_buf, pc.dummy_buf, 6);
        bind_buf(enc, sdpa_out,          pc.dummy_buf, 7);
        [enc setBytes:&qp length:sizeof(qp) atIndex:8];
        [enc setBytes:pool_cfg_pf length:sizeof(pool_cfg_pf) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2, mpp_attn ? M : (M + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const uint32_t eff_attended = static_cast<uint32_t>(std::min<int32_t>(max_seq_pos + 1, 2052));
        uint32_t num_splits = 1u;
        if ((M <= 16u || pc.vector_verify) && eff_attended >= 512u) {
            num_splits = (eff_attended >= 1536u) ? 8u : 4u;
        }
        uint32_t pool_cfg_dec[4] = {sb.layout.qsa_layers, sb.layout.max_pages_per_slot, num_splits, need_sparse ? 2u : 0u};
        if (pc.m5 && !is_prefill_chunk && M <= 16u) pool_cfg_dec[3] |= 4u;
        [enc setComputePipelineState:pc.qsa_attn_decode];
        bind_buf(enc, q_out_s,           pc.dummy_buf, 0);
        bind_buf(enc, qg_out_s,          pc.dummy_buf, 1);
        bind_buf(enc, sb.qsa_k,          pc.dummy_buf, 2);
        bind_buf(enc, sb.qsa_v,          pc.dummy_buf, 3);
        bind_buf(enc, meta_slice,        pc.dummy_buf, 4);
        bind_buf(enc, sb.page_table,     pc.dummy_buf, 5);
        bind_buf(enc, need_sparse ? sc.qsa_sel_blocks : pc.dummy_buf, pc.dummy_buf, 6);
        bind_buf(enc, sdpa_out,          pc.dummy_buf, 7);
        bind_buf(enc, sc.qsa_split_kv,   pc.dummy_buf, 8);
        bind_buf(enc, sc.qsa_split_lse,  pc.dummy_buf, 9);
        [enc setBytes:&qp length:sizeof(qp) atIndex:10];
        [enc setBytes:pool_cfg_dec length:sizeof(pool_cfg_dec) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(2, M, num_splits) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        if (num_splits > 1u) {
            buffer_barrier(enc);
            [enc setComputePipelineState:pc.qsa_attn_split_red];
            bind_buf(enc, sc.qsa_split_kv,  pc.dummy_buf, 0);
            bind_buf(enc, sc.qsa_split_lse, pc.dummy_buf, 1);
            bind_buf(enc, qg_out_s,         pc.dummy_buf, 2);
            bind_buf(enc, sdpa_out,         pc.dummy_buf, 3);
            [enc setBytes:&qp length:sizeof(qp) atIndex:4];
            [enc setBytes:pool_cfg_dec length:sizeof(pool_cfg_dec) atIndex:5];
            bind_buf(enc, meta_slice, pc.dummy_buf, 6);
            [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    buffer_barrier(enc);
    encode_qmm_impl(enc, pc, sdpa_out, qsa_w.o_proj, out_2048, M);
}

// The short path has five fixed dispatches. The router and both projections
// can use different expert counts each step without rebuilding command grids.
// Wide prefill shares the vector kernels for cold experts, with a second CSR
// worklist of larger groups for BF16 MPP. Both paths scatter to rank slots.
template <typename PC>
static void encode_moe_m5_impl(
    id<MTLComputeCommandEncoder> enc, const PC& pc, const SfScratchArena& sc,
    const SfBufferSlice& x, const SfMoeWeights& w, const SfBufferSlice& out,
    const SfMoeParams& router, const SfSharedExpertParamsHost& sp,
    bool ll12, bool q8, SfRuntimeStats* stats, uint32_t packed_count, uint32_t first_span
) {
    const uint32_t M = sp.M;
    const bool wide = M > 16u;
    const uint32_t kind = q8 ? 0u : ll12 ? 1u : 2u;
    // The short router owns 512 slots (8 per row). Fuse shared projections
    // into the vector grid for verification and the tensor grid for prefill.
    const bool fused = M <= 64u && !packed_count;
    const uint32_t shape = packed_count ? 1u : M <= 24u ? 0u : M < 512u ? 1u : M < 1536u ? 2u : 3u;
    // An expert should fill more than half a small tensor tile. Moving
    // 5..8-row experts to a 16-row MPP tile caused sampled root drift on
    // both packs even with shared fusion disabled. Keep the vector order
    // through eight rows on those tiles and the larger prefill tiles.
    const uint32_t threshold = !wide ? 17u : shape == 0u ? 5u : 9u;
    const uint32_t cfg[] = {M, 8u << shape, threshold, packed_count};
    // Gate and up are fused. Their unused intermediate holds two worklists.
    const auto& groups = sc.moe_gate_up_mid;
    const auto& slots = sc.moe_csr_expert_ids;
    const auto& args = sc.moe_indirect_args;
    const auto& scale = sc.hc_lowrank_tmp;
    if (stats && !q8) {
        if (ll12) {
            stats->ll12_group_dispatches += 2u;
            if (wide) stats->ll12_tiled_dispatches += 2u;
        } else stats->bf16_fallback_dispatches += wide ? 4u : 2u;
    }

    encode_qmm_impl(enc, pc, x, w.router_gate, sc.moe_router_logits, M, kQmmFlagOutF32);
    if (!fused && !packed_count) {
        encode_qmm_impl(enc, pc, x, w.shared_gate_up, sc.proj_qkv, M, kQmmFlagOutF32);
        encode_qmm_impl(enc, pc, x, w.shared_gate_scalar, sc.shared_gate_scalar, M, kQmmFlagOutF32);
    }
    buffer_barrier(enc);

    [enc setComputePipelineState:fused ? pc.moe_m5_route_short : pc.rt_moe_topk_parallel];
    bind_buf(enc, sc.moe_router_logits, pc.dummy_buf, 0);
    bind_buf(enc, sc.moe_topk_ids, pc.dummy_buf, 1);
    bind_buf(enc, sc.moe_topk_weights, pc.dummy_buf, 2);
    [enc setBytes:&router length:sizeof(router) atIndex:3];
    if (fused) {
        bind_buf(enc, groups, pc.dummy_buf, 4);
        bind_buf(enc, slots, pc.dummy_buf, 5);
        bind_buf(enc, args, pc.dummy_buf, 6);
        [enc setBytes:cfg length:sizeof(cfg) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (!packed_count) {
            const uint32_t shared_cfg[] = {M, static_cast<uint32_t>(kSharedInterSize)};
            [enc setComputePipelineState:pc.rt_sh_swiglu_scale];
            bind_buf(enc, sc.proj_qkv, pc.dummy_buf, 0);
            bind_buf(enc, sc.shared_gate_scalar, pc.dummy_buf, 1);
            bind_buf(enc, sc.shared_swiglu_mid, pc.dummy_buf, 2);
            bind_buf(enc, scale, pc.dummy_buf, 3);
            [enc setBytes:shared_cfg length:sizeof(shared_cfg) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        buffer_barrier(enc);
        [enc setComputePipelineState:packed_count ? pc.moe_m5_buckets_packed : pc.moe_m5_buckets];
        bind_buf(enc, sc.moe_topk_ids, pc.dummy_buf, 0);
        bind_buf(enc, groups, pc.dummy_buf, 1);
        bind_buf(enc, slots, pc.dummy_buf, 2);
        bind_buf(enc, args, pc.dummy_buf, 3);
        [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
        if (packed_count) {
            constexpr size_t span_bytes = 4 * sizeof(uint32_t);
            bind_buf(enc, sc.commit_local_rows.subslice(first_span * span_bytes, packed_count * span_bytes),
                     pc.dummy_buf, 5);
        }
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        if (!packed_count) encode_qmm_impl(enc, pc, sc.shared_swiglu_mid, w.shared_down, sc.proj_qkv, M);
    }

    auto project = [&](bool up) {
        buffer_barrier(enc);
        const auto& routed_w = up ? w.experts_gate_up : w.experts_down;
        const auto& shared_w = up ? w.shared_gate_up : w.shared_down;
        const uint32_t stage = up ? 0u : 1u;
        const MTLSize threads = MTLSizeMake(128, 1, 1);
        [enc setComputePipelineState:pc.moe_m5_vec[kind][stage]];
        bind_buf(enc, up ? x : sc.moe_swiglu_mid, pc.dummy_buf, 0);
        bind_buf(enc, ll12 ? routed_w.ll12_moe : routed_w.data, pc.dummy_buf, 1);
        bind_buf(enc, ll12 ? routed_w.ll12_moe_side : routed_w.sb, pc.dummy_buf, 2);
        bind_buf(enc, groups, pc.dummy_buf, 3);
        bind_buf(enc, slots, pc.dummy_buf, 4);
        bind_buf(enc, sc.moe_topk_weights, pc.dummy_buf, 5);
        bind_buf(enc, up ? sc.moe_swiglu_mid : sc.moe_down_tmp, pc.dummy_buf, 6);
        bind_buf(enc, up ? x : sc.shared_swiglu_mid, pc.dummy_buf, 7);
        bind_buf(enc, ll12 ? shared_w.ll12_moe : shared_w.data, pc.dummy_buf, 8);
        bind_buf(enc, ll12 ? shared_w.ll12_moe_side : shared_w.sb, pc.dummy_buf, 9);
        bind_buf(enc, up ? sc.shared_swiglu_mid : sc.proj_qkv, pc.dummy_buf, 10);
        bind_buf(enc, w.shared_gate_scalar.data, pc.dummy_buf, 11);
        bind_buf(enc, w.shared_gate_scalar.sb, pc.dummy_buf, 12);
        bind_buf(enc, scale, pc.dummy_buf, 13);
        [enc setBytes:&sp length:sizeof(sp) atIndex:14];
        [enc dispatchThreadgroupsWithIndirectBuffer:args.buffer
            indirectBufferOffset:args.offset + stage * 16u threadsPerThreadgroup:threads];
        if (!wide) return;
        // Sparse and dense experts own disjoint slots. Preserve bindings
        // 0..10 across this PSO change and synchronize only at the next stage.
        [enc setComputePipelineState:pc.moe_m5_mat[kind][shape][stage]];
        [enc dispatchThreadgroupsWithIndirectBuffer:args.buffer
            indirectBufferOffset:args.offset + (stage + 2u) * 16u threadsPerThreadgroup:threads];
    };
    project(true);
    project(false);
    buffer_barrier(enc);
    [enc setComputePipelineState:pc.moe_m5_combine];
    bind_buf(enc, sc.proj_qkv, pc.dummy_buf, 0);
    bind_buf(enc, scale, pc.dummy_buf, 1);
    bind_buf(enc, sc.moe_down_tmp, pc.dummy_buf, 2);
    bind_buf(enc, out, pc.dummy_buf, 3);
    [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

template <typename PC, uint32_t Q8GroupMax = kQ8GroupMax>
static void encode_moe_layer_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfBufferSlice& x_slice,
    const SfMoeWeights& moe_w,
    const SfBufferSlice& out_slice,
    uint32_t M,
    bool target_layer = true,
    uint32_t packed_count = 0, uint32_t first_span = 0
) {
    // The loader validates the two compact matrices and the runtime prepares
    // exact shared-expert overlays before first dispatch. Compact experts do
    // not have a raw fallback, even on prefill tails or multi-slot batches.
    const auto& up = moe_w.experts_gate_up;
    const auto& down = moe_w.experts_down;
    const bool row_ll12 = (up.flags & pack::SF_TENSOR_FLAG_LL12_ROW) != 0;
    const auto q8_g64 = [](const SfWeightTensor& w) { return w.quant_bits == 8u && w.group_size == 64u; };
    const bool q8_experts = q8_g64(up) && q8_g64(down);
    auto* stats = target_layer ? pc.stats : nullptr;
    const auto exp_bits = [](const SfWeightTensor& w) {
        return w.quant_bits | (w.has_swizzle() ? 0x80000000u : 0u);
    };
    SfMoeParams mp_router{
        M,
        static_cast<uint32_t>(kMoeNumExperts),
        static_cast<uint32_t>(kMoeTopK),
        static_cast<uint32_t>(kHiddenSize),
        static_cast<uint32_t>(kMoeInterSize),
        moe_w.router_gate.group_size,
        moe_w.router_gate.quant_bits,
        exp_bits(up)
    };
    SfMoeParams mp_exp = mp_router;
    mp_exp.group_size = up.group_size;
    // Up and down can have different affine layouts and swizzle availability.
    SfMoeParams mp_down = mp_router;
    mp_down.group_size = down.group_size;
    mp_down.expert_bits = exp_bits(down);

    SfSharedExpertParamsHost sp{
        M,
        static_cast<uint32_t>(kHiddenSize),
        static_cast<uint32_t>(kSharedInterSize),
        moe_w.shared_gate_scalar.quant_bits,
        moe_w.shared_gate_scalar.group_size,
        moe_w.shared_gate_up.quant_bits,
        moe_w.shared_gate_up.group_size,
        static_cast<uint32_t>(kMoeTopK)
    };
    SfSharedExpertParamsHost sp_down = sp;
    sp_down.mlp_bits = moe_w.shared_down.quant_bits;
    sp_down.mlp_gs = moe_w.shared_down.group_size;

    // For small batches avoid both indirect launches and the 8-way
    // intermediate write by reducing the experts in registers.
    const bool q8_decode = q8_experts && q8_g64(moe_w.shared_gate_up) && q8_g64(moe_w.shared_down);
    const bool bf16 = up.quant_bits == 16u && down.quant_bits == 16u &&
        moe_w.shared_gate_up.quant_bits == 16u && moe_w.shared_down.quant_bits == 16u;
    // Fused direct Q8 avoids the CSR launch cost for the narrowest trees.
    const uint32_t grouped_min = q8_decode ? 8u : 2u;
    if (target_layer && M >= grouped_min && (M <= 16u ? pc.moe_m5_short : pc.moe_m5_wide) &&
        (q8_decode || bf16)) {
        encode_moe_m5_impl(enc, pc, sc, x_slice, moe_w, out_slice, mp_router, sp,
                           row_ll12, q8_decode, stats, packed_count, first_span);
        return;
    }
    // Classic Metal uses the grouped LL12 kernels even for short batches.
    // Reserve the compact direct route for the direct backend.
    const bool short_direct = M <= 12u && (!row_ll12 || pc.m5);
    if (short_direct || (pc.vector_verify && (q8_decode || (pc.m5 && row_ll12 && M <= 16u)))) {
        // One threadgroup per token underutilizes the GPU at M = 1.
        static const bool split_router = getenv("SF_FUSED_ROUTER") == nullptr;
        // Instead fold top-k into up, retaining the parallel router GEMV.
        const bool q4_decode = split_router &&
            moe_w.experts_gate_up.quant_bits == 4u && moe_w.experts_gate_up.group_size == 64u &&
            moe_w.experts_down.quant_bits == 4u && moe_w.experts_down.group_size == 64u &&
            moe_w.shared_gate_up.quant_bits == 4u && moe_w.shared_gate_up.group_size == 64u &&
            moe_w.shared_down.quant_bits == 4u && moe_w.shared_down.group_size == 64u;
        // A short hybrid draft can use the fused BF16 router for its last MTP row.
        const bool bf16_select = row_ll12 || (pc.single_bf16 && split_router &&
            moe_w.experts_gate_up.quant_bits == 16u && moe_w.shared_gate_up.quant_bits == 16u);
        // The six-row heuristic applies only to optional v1 overlays.
        const bool ll12 = row_ll12 || (bf16_select && M <= 6u &&
            moe_w.experts_gate_up.ll12_moe.valid() && moe_w.experts_gate_up.ll12_moe_side.valid() &&
            moe_w.experts_down.ll12_moe.valid() && moe_w.experts_down.ll12_moe_side.valid() &&
            moe_w.shared_gate_up.ll12_moe.valid() && moe_w.shared_gate_up.ll12_moe_side.valid() &&
            moe_w.shared_down.ll12_moe.valid() && moe_w.shared_down.ll12_moe_side.valid());
        if (stats && moe_w.experts_gate_up.quant_bits == 16u) {
            if (ll12) stats->ll12_direct_dispatches += 2;
            else stats->bf16_fallback_dispatches += 2;
        }
        const bool select_in_up = q4_decode || q8_decode || bf16_select;
        if (select_in_up) {
            encode_qmm_impl(enc, pc, x_slice, moe_w.router_gate, sc.moe_router_logits, M, kQmmFlagOutF32);
        } else if (split_router) {
            encode_qmm_impl(enc, pc, x_slice, moe_w.router_gate, sc.moe_router_logits, M, kQmmFlagOutF32);
            buffer_barrier(enc);
            [enc setComputePipelineState:pc.rt_moe_topk_parallel];
            bind_buf(enc, sc.moe_router_logits, pc.dummy_buf, 0);
            bind_buf(enc, sc.moe_topk_ids,      pc.dummy_buf, 1);
            bind_buf(enc, sc.moe_topk_weights,  pc.dummy_buf, 2);
            [enc setBytes:&mp_router length:sizeof(mp_router) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc setComputePipelineState:pc.moe_router_topk_only];
            bind_buf(enc, x_slice,                pc.dummy_buf, 0);
            bind_buf(enc, moe_w.router_gate.data, pc.dummy_buf, 1);
            bind_buf(enc, moe_w.router_gate.sb,   pc.dummy_buf, 2);
            bind_buf(enc, sc.moe_topk_ids,        pc.dummy_buf, 3);
            bind_buf(enc, sc.moe_topk_weights,    pc.dummy_buf, 4);
            [enc setBytes:&mp_router length:sizeof(mp_router) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        buffer_barrier(enc);
        [enc setComputePipelineState:ll12 ? pc.moe_ll12_up_select :
            bf16_select ? pc.moe_bf16_up_select :
            q8_decode ? pc.moe_q8_up_select :
            (q4_decode ? pc.moe_q4_up_select : pc.moe_direct_up_all9)];
        bind_buf(enc, x_slice,                         pc.dummy_buf, 0);
        bind_buf(enc, ll12 ? moe_w.experts_gate_up.ll12_moe : moe_w.experts_gate_up.data,      pc.dummy_buf, 1);
        bind_buf(enc, ll12 ? moe_w.experts_gate_up.ll12_moe_side : moe_w.experts_gate_up.sb,        pc.dummy_buf, 2);
        bind_buf(enc, sc.moe_topk_ids,                 pc.dummy_buf, 3);
        bind_buf(enc, ll12 ? moe_w.shared_gate_up.ll12_moe : moe_w.shared_gate_up.data,       pc.dummy_buf, 4);
        bind_buf(enc, ll12 ? moe_w.shared_gate_up.ll12_moe_side : moe_w.shared_gate_up.sb,         pc.dummy_buf, 5);
        bind_buf(enc, moe_w.shared_gate_scalar.data,   pc.dummy_buf, 6);
        bind_buf(enc, moe_w.shared_gate_scalar.sb,     pc.dummy_buf, 7);
        bind_buf(enc, sc.moe_swiglu_mid,               pc.dummy_buf, 8);
        bind_buf(enc, sc.shared_swiglu_mid,            pc.dummy_buf, 9);
        bind_buf(enc, sc.shared_gate_scalar,           pc.dummy_buf, 10);
        [enc setBytes:&mp_exp length:sizeof(mp_exp) atIndex:11];
        [enc setBytes:&sp length:sizeof(sp) atIndex:12];
        if (select_in_up) {
            bind_buf(enc, sc.moe_router_logits, pc.dummy_buf, 13);
            bind_buf(enc, sc.moe_topk_weights, pc.dummy_buf, 14);
        }
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(kMoeInterSize) + 7u) / 8u, M * 9u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        buffer_barrier(enc);
        const bool parallel_down = q8_decode || (q4_decode && M == 1u) ||
            (moe_w.experts_down.quant_bits == 16u && moe_w.shared_down.quant_bits == 16u);
        [enc setComputePipelineState:ll12 ? pc.moe_ll12_down_parallel9 :
            q8_decode ? pc.moe_q8_down_parallel9 :
            parallel_down ? pc.moe_down_parallel9 :
            (q4_decode ? pc.moe_q4_down_all9 : pc.moe_direct_down_all9)];
        bind_buf(enc, sc.moe_swiglu_mid,       pc.dummy_buf, 0);
        bind_buf(enc, sc.shared_swiglu_mid,    pc.dummy_buf, 1);
        bind_buf(enc, sc.shared_gate_scalar,   pc.dummy_buf, 2);
        bind_buf(enc, sc.moe_topk_ids,         pc.dummy_buf, 3);
        bind_buf(enc, sc.moe_topk_weights,     pc.dummy_buf, 4);
        bind_buf(enc, ll12 ? moe_w.experts_down.ll12_moe : moe_w.experts_down.data, pc.dummy_buf, 5);
        bind_buf(enc, ll12 ? moe_w.experts_down.ll12_moe_side : moe_w.experts_down.sb,   pc.dummy_buf, 6);
        bind_buf(enc, ll12 ? moe_w.shared_down.ll12_moe : moe_w.shared_down.data,  pc.dummy_buf, 7);
        bind_buf(enc, ll12 ? moe_w.shared_down.ll12_moe_side : moe_w.shared_down.sb,    pc.dummy_buf, 8);
        bind_buf(enc, out_slice,               pc.dummy_buf, 9);
        [enc setBytes:&mp_down length:sizeof(mp_down) atIndex:10];
        [enc setBytes:&sp_down length:sizeof(sp_down) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(parallel_down ? 1024u : 256u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(parallel_down ? 288u : 128u, 1, 1)];
        return;
    }

    const bool q4_tiles = up.quant_bits == 4u && down.quant_bits == 4u &&
                          up.group_size == 64u && down.group_size == 64u &&
                          up.has_swizzle() && down.has_swizzle();
    const bool bf16_tiles = up.quant_bits == 16u && down.quant_bits == 16u;

    // At M=13..32 most Q8 experts have only one or two assignments.
    // Group by expert and share register loads instead of padding to BM=8.
    const bool row_q8 = q8_experts && !(up.has_swizzle() && down.has_swizzle());
    static_assert(Q8GroupMax <= 32u);
    const bool group_q8 = q8_decode && M <= Q8GroupMax;
    const bool grouped = group_q8 || (bf16_tiles && M < 16u);
    const bool use_tiled_moe = q4_tiles || row_q8 || (M >= 16u && bf16_tiles);
    const bool multi_shared = grouped || use_tiled_moe || M >= 16u;
    // At most 8*M descriptors plus a count. Gate + up are fused and leave
    // their [8*M,1024] arena slice free for the compact tile list.
    const auto& tile_ids = use_tiled_moe ? sc.moe_gate_up_mid : sc.moe_csr_active_ids;
    const auto& slot_weights = use_tiled_moe ? sc.moe_topk_weights : sc.moe_csr_row_weights;

    encode_qmm_impl(enc, pc, x_slice, moe_w.router_gate, sc.moe_router_logits, M, kQmmFlagOutF32);

    // Overlap the independent shared path with routing. The barriers
    // cover the producer/consumer pairs of both branches.
    if (multi_shared) {
        encode_qmm_impl(enc, pc, x_slice, moe_w.shared_gate_up,     sc.proj_qkv,           M, kQmmFlagOutF32);
        encode_qmm_impl(enc, pc, x_slice, moe_w.shared_gate_scalar, sc.shared_gate_scalar, M, kQmmFlagOutF32);
    } else {
        [enc setComputePipelineState:pc.moe_sh_up_swiglu];
        bind_buf(enc, x_slice,                       pc.dummy_buf, 0);
        bind_buf(enc, moe_w.shared_gate_up.data,     pc.dummy_buf, 1);
        bind_buf(enc, moe_w.shared_gate_up.sb,       pc.dummy_buf, 2);
        bind_buf(enc, moe_w.shared_gate_scalar.data, pc.dummy_buf, 3);
        bind_buf(enc, moe_w.shared_gate_scalar.sb,   pc.dummy_buf, 4);
        bind_buf(enc, sc.shared_swiglu_mid,          pc.dummy_buf, 5);
        bind_buf(enc, sc.shared_gate_scalar,         pc.dummy_buf, 6);
        [enc setBytes:&sp length:sizeof(sp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(129, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    buffer_barrier(enc);
    [enc setComputePipelineState:group_q8 ? pc.moe_group_q8 :
        grouped ? pc.moe_group_small : pc.rt_moe_topk_parallel];
    bind_buf(enc, sc.moe_router_logits, pc.dummy_buf, 0);
    bind_buf(enc, sc.moe_topk_ids,      pc.dummy_buf, 1);
    bind_buf(enc, sc.moe_topk_weights,  pc.dummy_buf, 2);
    [enc setBytes:&mp_router length:sizeof(mp_router) atIndex:3];
    if (grouped) {
        bind_buf(enc, sc.moe_gate_up_mid, pc.dummy_buf, 4);
        bind_buf(enc, sc.moe_indirect_args, pc.dummy_buf, 5);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (multi_shared) {
        uint32_t sw_cfg[2] = {M, static_cast<uint32_t>(kSharedInterSize)};
        [enc setComputePipelineState:pc.rt_sh_swiglu_scale];
        bind_buf(enc, sc.proj_qkv,           pc.dummy_buf, 0);
        bind_buf(enc, sc.shared_gate_scalar, pc.dummy_buf, 1);
        bind_buf(enc, sc.shared_swiglu_mid,  pc.dummy_buf, 2);
        bind_buf(enc, sc.hc_lowrank_tmp,     pc.dummy_buf, 3); // sh_scale [M] float
        [enc setBytes:sw_cfg length:sizeof(sw_cfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(kSharedInterSize) + 255u) / 256u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    buffer_barrier(enc);
    auto combine = [&](const uint32_t* panel) {
        [enc setComputePipelineState:pc.rt_sh_routed_combine];
        bind_buf(enc, sc.proj_qkv,       pc.dummy_buf, 0);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 1);
        bind_buf(enc, sc.moe_down_tmp,   pc.dummy_buf, 2);
        bind_buf(enc, out_slice,         pc.dummy_buf, 3);
        [enc setBytes:panel length:2 * sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(panel[1] / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    if (grouped) {
        // Q8 and compact BF16 always use the router's exact group count.
        // The two indirect grids occupy 16 bytes each.
        auto project = [&](bool is_up) {
            const auto& w = is_up ? up : down;
            const bool ll12 = row_ll12 || (pc.single_bf16 && w.ll12_moe.valid() && w.ll12_moe_side.valid());
            if (stats && bf16_tiles) {
                if (ll12) ++stats->ll12_group_dispatches;
                else ++stats->bf16_fallback_dispatches;
            }
            [enc setComputePipelineState:group_q8 ? (is_up ? pc.moe_group_up_q8 : pc.moe_group_down_q8)
                                              : ll12 ? (is_up ? pc.moe_group_up_ll12 : pc.moe_group_down_ll12)
                                              : (is_up ? pc.moe_group_up_bf16 : pc.moe_group_down_bf16)];
            bind_buf(enc, is_up ? x_slice : sc.moe_swiglu_mid, pc.dummy_buf, 0);
            bind_buf(enc, ll12 ? w.ll12_moe : w.data, pc.dummy_buf, 1);
            if (ll12) bind_buf(enc, w.ll12_moe_side, pc.dummy_buf, 5);
            if (group_q8) bind_buf(enc, w.sb, pc.dummy_buf, 5);
            bind_buf(enc, sc.moe_gate_up_mid, pc.dummy_buf, 2);
            bind_buf(enc, is_up ? sc.moe_swiglu_mid : sc.moe_down_tmp, pc.dummy_buf, 3);
            if (!is_up) bind_buf(enc, sc.moe_topk_weights, pc.dummy_buf, 4);
            if (group_q8 || row_ll12 || pc.single_bf16) {
                [enc dispatchThreadgroupsWithIndirectBuffer:sc.moe_indirect_args.buffer
                    indirectBufferOffset:sc.moe_indirect_args.offset + (is_up ? 0u : 16u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(is_up ? 64u : 256u, 8u * M, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };
        project(true);
        encode_qmm_impl(enc, pc, sc.shared_swiglu_mid, moe_w.shared_down, sc.proj_qkv, M);
        buffer_barrier(enc);
        project(false);
        buffer_barrier(enc);
        const uint32_t panel[2] = {0u, 2048u};
        combine(panel);
        return;
    }

    [enc setComputePipelineState:use_tiled_moe ? pc.rt_moe_build_csr_tiled32 : pc.rt_moe_build_csr_fast];
    bind_buf(enc, sc.moe_topk_ids,        pc.dummy_buf, 0);
    bind_buf(enc, sc.moe_topk_weights,    pc.dummy_buf, 1);
    bind_buf(enc, tile_ids,               pc.dummy_buf, 2);
    bind_buf(enc, sc.moe_csr_offsets,     pc.dummy_buf, 3);
    bind_buf(enc, sc.moe_csr_row_indices, pc.dummy_buf, 4);
    bind_buf(enc, sc.moe_csr_expert_ids,  pc.dummy_buf, 5);
    bind_buf(enc, sc.moe_csr_row_weights, pc.dummy_buf, 6);
    bind_buf(enc, sc.moe_indirect_args,   pc.dummy_buf, 7);
    [enc setBytes:&mp_router length:sizeof(mp_router) atIndex:8];
    // Limit live routed output to 32 MiB at M=4096. Consume each panel
    // before recycling it, retaining deterministic FP32 summation order.
    const uint32_t panel_cols = (use_tiled_moe && M >= 2048u) ? 512u : 2048u;
    if (use_tiled_moe) [enc setBytes:&panel_cols length:sizeof(panel_cols) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (multi_shared) {
        encode_qmm_impl(enc, pc, sc.shared_swiglu_mid, moe_w.shared_down, sc.proj_qkv, M);
    }

    buffer_barrier(enc);
    const bool ll12_wide = !row_ll12 && pc.single_bf16 && bf16_tiles && M >= 16u && M <= 48u &&
        up.ll12_moe_wide.valid() && up.ll12_moe_wide_side.valid() &&
        down.ll12_moe_wide.valid() && down.ll12_moe_wide_side.valid();
    // CSR descriptors and grid sizes use the same crossover in sf_rt_moe_build_csr_tiled32.
    const unsigned tile_index = M >= 512u ? 1u : 0u;
    if (stats && bf16_tiles) {
        const uint32_t dispatches = 1u + 2048u / panel_cols;
        if (row_ll12 || ll12_wide) stats->ll12_tiled_dispatches += dispatches;
        else stats->bf16_fallback_dispatches += dispatches;
    }
    auto bind_expert = [&](const SfWeightTensor& w) {
        bind_buf(enc, row_ll12 ? w.ll12_moe : ll12_wide ? w.ll12_moe_wide : w.data, pc.dummy_buf, 1);
        bind_buf(enc, w.has_swizzle() ? w.swizzled : (row_ll12 ? pc.dummy_buf : w.data), pc.dummy_buf, 2);
        bind_buf(enc, row_ll12 ? w.ll12_moe_side : ll12_wide ? w.ll12_moe_wide_side : w.sb, pc.dummy_buf, 3);
    };
    // The exact affine CSR kernels read packed strips, even for short
    // groups. Use the row-major CSR kernels for other unswizzled layouts.
    [enc setComputePipelineState:row_ll12 ? pc.rt_moe_up_row_ll12[tile_index] :
        row_q8 ? pc.rt_moe_up_row_q8[tile_index] :
        ll12_wide ? pc.rt_moe_up_ll12 :
        use_tiled_moe ? (M < 512u ? pc.rt_moe_up_tiled8 : pc.rt_moe_up_tiled32) :
        up.has_swizzle() ? pc.moe_up_swiglu : pc.moe_up_swiglu_rm];
    bind_buf(enc, x_slice, pc.dummy_buf, 0);
    bind_expert(up);
    bind_buf(enc, tile_ids,                   pc.dummy_buf, 4);
    bind_buf(enc, sc.moe_csr_offsets,         pc.dummy_buf, 5);
    bind_buf(enc, sc.moe_csr_row_indices,     pc.dummy_buf, 6);
    bind_buf(enc, sc.moe_csr_expert_ids,      pc.dummy_buf, 7);
    bind_buf(enc, sc.moe_swiglu_mid,          pc.dummy_buf, 8);
    [enc setBytes:&mp_exp length:sizeof(mp_exp) atIndex:9];
    [enc dispatchThreadgroupsWithIndirectBuffer:sc.moe_indirect_args.buffer
                           indirectBufferOffset:static_cast<NSUInteger>(sc.moe_indirect_args.offset + 0ULL)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    for (uint32_t base_col = 0; base_col < 2048u; base_col += panel_cols) {
        buffer_barrier(enc);
        [enc setComputePipelineState:row_ll12 ? pc.rt_moe_down_row_ll12[tile_index] :
            row_q8 ? pc.rt_moe_down_row_q8[tile_index] :
            ll12_wide ? pc.rt_moe_down_ll12 :
            use_tiled_moe ? (M < 512u ? pc.rt_moe_down_tiled8 : pc.rt_moe_down_tiled32) :
            down.has_swizzle() ? pc.moe_down_accum : pc.moe_down_accum_rm];
        bind_buf(enc, sc.moe_swiglu_mid,       pc.dummy_buf, 0);
        bind_expert(down);
        bind_buf(enc, tile_ids,                pc.dummy_buf, 4);
        bind_buf(enc, sc.moe_csr_offsets,      pc.dummy_buf, 5);
        bind_buf(enc, sc.moe_csr_expert_ids,   pc.dummy_buf, 6);
        bind_buf(enc, slot_weights,            pc.dummy_buf, 7);
        bind_buf(enc, sc.moe_down_tmp,         pc.dummy_buf, 8);
        [enc setBytes:&mp_down length:sizeof(mp_down) atIndex:9];
        uint32_t panel[2] = {base_col, panel_cols};
        if (use_tiled_moe) [enc setBytes:panel length:sizeof(panel) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc.moe_indirect_args.buffer
                               indirectBufferOffset:static_cast<NSUInteger>(sc.moe_indirect_args.offset + 16ULL)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        buffer_barrier(enc);
        if (multi_shared) {
            combine(panel);
        } else {
            [enc setComputePipelineState:pc.moe_shared_expert];
            bind_buf(enc, sc.shared_swiglu_mid,   pc.dummy_buf, 0);
            bind_buf(enc, sc.shared_gate_scalar,  pc.dummy_buf, 1);
            bind_buf(enc, moe_w.shared_down.data, pc.dummy_buf, 2);
            bind_buf(enc, moe_w.shared_down.sb,   pc.dummy_buf, 3);
            bind_buf(enc, sc.moe_down_tmp,        pc.dummy_buf, 4);
            bind_buf(enc, out_slice,              pc.dummy_buf, 5);
            [enc setBytes:&sp_down length:sizeof(sp_down) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(512, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }
}

template <typename PC>
static void encode_slot_zeros_compute_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfGpuStateBuffers& sb,
    SfMetalContext& ctx,
    const int32_t* slot_ids,
    size_t count
) {
    int32_t zero_slots[kMaxSlots];
    const size_t n_zero = ctx.pop_pending_slot_zeros(slot_ids, count, zero_slots);
    if (n_zero == 0u) return;

    const auto& lay = sb.layout;
    uint32_t cfg[4] = {
        static_cast<uint32_t>(lay.gdn_state_f32_bytes_per_slot() / 16ULL),
        static_cast<uint32_t>(lay.gdn_conv_bytes_per_slot() / 16ULL),
        static_cast<uint32_t>(lay.ple_conv_bytes_per_slot() / 16ULL),
        static_cast<uint32_t>(n_zero)
    };
    [enc setComputePipelineState:pc.rt_zero_slot_state];
    bind_buf(enc, sb.gdn_state, pc.dummy_buf, 0);
    bind_buf(enc, sb.gdn_conv,  pc.dummy_buf, 1);
    bind_buf(enc, sb.ple_conv,  pc.dummy_buf, 2);
    [enc setBytes:zero_slots length:n_zero * sizeof(int32_t) atIndex:3];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(2048, n_zero, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

template <typename PC>
static void encode_lm_head_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfBufferSlice& x_slice,
    const SfWeightTensor& lm_w,
    uint32_t M,
    bool need_full_logits,
    bool need_top16,
    bool use_gpu_gumbel = false,
    bool packed_prefill = false
) {
    // Both materialized logits and the zero-logits outputs use max_verify_m.
    if (!M || M > sc.max_verify_m) return;
    buffer_barrier(enc);
    if (need_full_logits || need_top16) {
        encode_qmm_impl(enc, pc, x_slice, lm_w, sc.logits_f32, M, kQmmFlagOutF32);
        if (need_top16) {
            buffer_barrier(enc);
            uint32_t vk[2] = {static_cast<uint32_t>(kVocabSize), 16u};
            [enc setComputePipelineState:pc.lm_greedy_topk];
            bind_buf(enc, sc.logits_f32,     pc.dummy_buf, 0);
            bind_buf(enc, sc.top16_out_vals, pc.dummy_buf, 1);
            bind_buf(enc, sc.top16_out_ids,  pc.dummy_buf, 2);
            [enc setBytes:vk length:sizeof(vk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        return;
    }

    uint32_t num_blocks;
    constexpr uint32_t blocks = kVocabSize / 64;
    static_assert(kVocabSize % 64 == 0);
    if (pc.m5 && M <= 16u && lm_w.quant_bits == 8u && lm_w.group_size == 64u &&
        uint64_t(blocks) * M * sizeof(float) <= sc.greedy_stage1_vals.nbytes) {
        num_blocks = blocks;
        const auto K = static_cast<uint32_t>(lm_w.shape[1]);
        const SfQmmParams lp{M, K, kVocabSize, 64u, 8u, use_gpu_gumbel ? 1u : 0u, K, kVocabSize};
        [enc setComputePipelineState:pc.lm_q8_rows];
        bind_buf(enc, x_slice, pc.dummy_buf, 0);
        bind_buf(enc, lm_w.data, pc.dummy_buf, 1);
        bind_buf(enc, lm_w.sb, pc.dummy_buf, 2);
        bind_buf(enc, sc.greedy_stage1_vals, pc.dummy_buf, 3);
        bind_buf(enc, sc.greedy_Stage1_ids, pc.dummy_buf, 4);
        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
        bind_buf(enc, sc.lm_gumbel_rows, pc.dummy_buf, 6);
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (pc.single_bf16 && (M <= 12u || (pc.m5 && pc.vector_verify && M <= 16u)) &&
        (M <= 4u || M > 12u || lm_w.packed_bf16.valid()) &&
        uint64_t(blocks) * M * sizeof(float) <= sc.greedy_stage1_vals.nbytes) {
        num_blocks = blocks;
        const unsigned index = M <= 4u ? M - 1u : (M <= 8u ? 4u : (M <= 12u ? 5u : 6u));
        const bool canonical = M <= 4u || M > 12u;
        const auto& codes = canonical ? lm_w.ll12 : lm_w.ll12_packed;
        [enc setComputePipelineState:codes.valid() ? pc.lm_ll12[index] : pc.lm_bf16[index]];
        if (codes.valid()) bind_buf(enc, codes, pc.dummy_buf, 6);
        bind_buf(enc, x_slice, pc.dummy_buf, 0);
        bind_buf(enc, canonical ? lm_w.data : lm_w.packed_bf16, pc.dummy_buf, 1);
        bind_buf(enc, sc.greedy_stage1_vals, pc.dummy_buf, 2);
        bind_buf(enc, sc.greedy_Stage1_ids, pc.dummy_buf, 3);
        bind_buf(enc, sc.lm_gumbel_rows, pc.dummy_buf, 4);
        const uint32_t params[] = {M, use_gpu_gumbel ? 1u : 0u};
        [enc setBytes:params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if ((M <= 3u || packed_prefill) && !(lm_w.quant_bits == 8u && lm_w.group_size == 64u)) {
        num_blocks = (static_cast<uint32_t>(kVocabSize) + 255u) / 256u;
        SfQmmParams lp{
            M,
            static_cast<uint32_t>(kHiddenSize),
            static_cast<uint32_t>(kVocabSize),
            lm_w.group_size,
            lm_w.quant_bits,
            0u,
            static_cast<uint32_t>(kHiddenSize),
            static_cast<uint32_t>(kVocabSize)
        };
        [enc setComputePipelineState:use_gpu_gumbel ? pc.lm_gumbel_stage1 : pc.lm_greedy_stage1];
        bind_buf(enc, x_slice,               pc.dummy_buf, 0);
        bind_buf(enc, lm_w.data,             pc.dummy_buf, 1);
        bind_buf(enc, lm_w.sb,               pc.dummy_buf, 2);
        bind_buf(enc, sc.greedy_stage1_vals, pc.dummy_buf, 3);
        bind_buf(enc, sc.greedy_Stage1_ids,  pc.dummy_buf, 4);
        [enc setBytes:&lp length:sizeof(lp) atIndex:5];
        if (use_gpu_gumbel) {
            bind_buf(enc, sc.lm_gumbel_rows, pc.dummy_buf, 6);
        }
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, (M + 7u) / 8u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        // Wider batches and legacy formats use the materialized projection
        // followed by a separate block reduction.
        encode_qmm_impl(enc, pc, x_slice, lm_w, sc.logits_f32, M, kQmmFlagOutF32);
        buffer_barrier(enc);
        uint32_t ag_cfg[2] = {static_cast<uint32_t>(kVocabSize), use_gpu_gumbel ? 1u : 0u};
        num_blocks = std::clamp(2048u / M, 32u, 256u);
        [enc setComputePipelineState:pc.rt_logits_argmax_gumbel];
        bind_buf(enc, sc.logits_f32,         pc.dummy_buf, 0);
        bind_buf(enc, sc.lm_gumbel_rows,     pc.dummy_buf, 1);
        bind_buf(enc, sc.greedy_stage1_vals, pc.dummy_buf, 2);
        bind_buf(enc, sc.greedy_Stage1_ids,  pc.dummy_buf, 3);
        [enc setBytes:ag_cfg length:sizeof(ag_cfg) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    buffer_barrier(enc);
    [enc setComputePipelineState:pc.lm_greedy_reduce];
    bind_buf(enc, sc.greedy_stage1_vals, pc.dummy_buf, 0);
    bind_buf(enc, sc.greedy_Stage1_ids,  pc.dummy_buf, 1);
    bind_buf(enc, sc.greedy_out_ids,     pc.dummy_buf, 2);
    [enc setBytes:&num_blocks length:sizeof(num_blocks) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

template <typename PC>
static void encode_dflash_ctx_append_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfGpuStateBuffers& sb,
    const SfDFlashWeights& df_w,
    const SfBufferSlice& taps_in,
    const SfBufferSlice& slot_ids_in,
    const SfBufferSlice& seq_pos_in,
    uint32_t N_ctx
) {
    if (N_ctx == 0u || !df_w.loaded) return;

    // 1. Project 5 concatenated taps `[N_ctx, 10240]` -> `fc_out [N_ctx, 2048]`
    encode_qmm_impl(enc, pc, taps_in, df_w.fc, sc.dflash_fc_out, N_ctx);

    // Only K/V persist. Both projection paths consume the normalized scratch rows.
    uint32_t ctx_cfg[2] = {N_ctx, 0u};
    float eps = kRmsNormEps;
    buffer_barrier(enc);
    [enc setComputePipelineState:pc.dflash_ctx_write];
    bind_buf(enc, sc.dflash_fc_out,     pc.dummy_buf, 0);
    bind_buf(enc, df_w.hidden_norm.data,pc.dummy_buf, 1);
    bind_buf(enc, slot_ids_in,          pc.dummy_buf, 2);
    bind_buf(enc, seq_pos_in,           pc.dummy_buf, 3);
    bind_buf(enc, sc.dflash_h_ctx_new,  pc.dummy_buf, 4);
    bind_buf(enc, pc.dummy_buf,         pc.dummy_buf, 5);
    [enc setBytes:ctx_cfg length:sizeof(ctx_cfg) atIndex:6];
    [enc setBytes:&eps length:sizeof(eps) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(N_ctx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    if (pc.df_append5 && N_ctx <= 16u) {
        buffer_barrier(enc);
        [enc setComputePipelineState:pc.df_append5];
        bind_buf(enc, sc.dflash_h_ctx_new, pc.dummy_buf, 0);
        bind_buf(enc, pc.df_kv, pc.dummy_buf, 1);
        bind_buf(enc, pc.df_norm, pc.dummy_buf, 2);
        bind_buf(enc, slot_ids_in, pc.dummy_buf, 3);
        bind_buf(enc, seq_pos_in, pc.dummy_buf, 4);
        bind_buf(enc, sb.dflash_ctx_k, pc.dummy_buf, 5);
        bind_buf(enc, sb.dflash_ctx_v, pc.dummy_buf, 6);
        const float cfg[] = {kRmsNormEps, kRopeTheta};
        [enc setBytes:cfg length:sizeof(cfg) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(2, N_ctx, kDFlashNumLayers)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    // 3. Project & cache 5-layer context K, V `[N_ctx, 2, 128]` into `ctx_k_pool / ctx_v_pool`
    constexpr float kDFlashAttnScale = 0.08838834764831845f; // 1 / sqrt(128)
    for (int dl = 0; dl < kDFlashNumLayers; ++dl) {
        buffer_barrier(enc);
        const auto& lw = df_w.layers[static_cast<size_t>(dl)];
        SfBufferSlice k_in_s, v_in_s;
        uint32_t ld_kv = 256u;
        if (lw.k_proj.valid() && lw.v_proj.valid()) {
            encode_qmm_impl(enc, pc, sc.dflash_h_ctx_new, lw.k_proj, sc.dflash_ctx_k_tmp, N_ctx);
            encode_qmm_impl(enc, pc, sc.dflash_h_ctx_new, lw.v_proj, sc.dflash_ctx_v_tmp, N_ctx);
            k_in_s = sc.dflash_ctx_k_tmp;
            v_in_s = sc.dflash_ctx_v_tmp;
            ld_kv  = 256u;
        } else {
            encode_qmm_impl(enc, pc, sc.dflash_h_ctx_new, lw.qkv_fused, sc.proj_qkv, N_ctx);
            k_in_s = sc.proj_qkv.subslice(2048ULL * 2ULL, sc.proj_qkv.nbytes - 2048ULL * 2ULL);
            v_in_s = sc.proj_qkv.subslice(2304ULL * 2ULL, sc.proj_qkv.nbytes - 2304ULL * 2ULL);
            ld_kv  = 2560u;
        }

        SfDFlashParams dfp{
            1u,
            static_cast<uint32_t>(kDFlashBlockSize),
            static_cast<uint32_t>(dl),
            static_cast<uint32_t>(kDFlashCandidateTopK),
            kDFlashAttnScale,
            kRopeTheta,
            kRmsNormEps,
            0.0f
        };
        uint32_t kv_cfg[2] = {N_ctx, ld_kv};
        buffer_barrier(enc);
        [enc setComputePipelineState:pc.dflash_ctx_kv_write];
        bind_buf(enc, k_in_s,         pc.dummy_buf, 0);
        bind_buf(enc, v_in_s,         pc.dummy_buf, 1);
        bind_buf(enc, lw.k_norm.data, pc.dummy_buf, 2);
        bind_buf(enc, slot_ids_in,    pc.dummy_buf, 3);
        bind_buf(enc, seq_pos_in,     pc.dummy_buf, 4);
        bind_buf(enc, sb.dflash_ctx_k,pc.dummy_buf, 5);
        bind_buf(enc, sb.dflash_ctx_v,pc.dummy_buf, 6);
        [enc setBytes:&dfp length:sizeof(dfp) atIndex:7];
        [enc setBytes:kv_cfg length:sizeof(kv_cfg) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(2, N_ctx, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

// Serial prefill and standalone MTP run all stages. A short hybrid draft
// can pair individual stages with independent work in the last DFlash layer.
enum class MtpStage {
    All, Embed, Normalize, Project, Combine, AttentionIn, Attention, AttentionOut,
    ExpertsIn, Experts, ExpertsOut, Readout
};

template <typename PC>
static void encode_mtp_forward_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfGpuStateBuffers& sb,
    const SfModelWeights& mw,
    const SfBufferSlice& h39_in,        // [M, 8192] BF16
    const SfBufferSlice& next_tok_ids,  // [M] int32_t
    const SfBufferSlice& meta_slice,    // [M] SfTokenRowMeta
    uint32_t M,
    int32_t max_seq_pos,
    bool is_prefill_chunk,
    bool compute_last_row_greedy,
    const SfBufferSlice* draft_root = nullptr,
    MtpStage stage = MtpStage::All
) {
    if (M == 0u || !mw.mtp.loaded) return;

    const auto& ml = mw.mtp.layer;
    const bool cache_only = !draft_root && !compute_last_row_greedy;
    constexpr uint64_t row_bytes = kHcHiddenSize * sizeof(uint16_t);
    auto last = sc.ple_tmp_8192.subslice((M - 1u) * row_bytes, row_bytes);
    if (stage == MtpStage::All || stage == MtpStage::Embed) {
        // 1. Embed `next_tok_ids [M]` -> `sc.x_mixed [M, 2048]` (1-stream)
        encode_embed_lookup_impl(enc, pc, next_tok_ids, mw.embed_tokens, sc.x_mixed, M, static_cast<uint32_t>(kHiddenSize));
    }
    if (stage == MtpStage::All || stage == MtpStage::Normalize) {
        // 2. `sf_mtp_input_fuse`: 0-centered `pre_norm_emb [2048]` + full-8192 `pre_norm_hid [8192]`
        float eps = kRmsNormEps;
        [enc setComputePipelineState:pc.mtp_input_fuse];
        bind_buf(enc, sc.x_mixed,               pc.dummy_buf, 0);
        bind_buf(enc, h39_in,                   pc.dummy_buf, 1);
        bind_buf(enc, mw.mtp.pre_norm_emb.data, pc.dummy_buf, 2);
        bind_buf(enc, mw.mtp.pre_norm_hid.data, pc.dummy_buf, 3);
        bind_buf(enc, sc.branch_out,            pc.dummy_buf, 4); // normed_emb [M, 2048]
        bind_buf(enc, sc.ple_tmp_8192,          pc.dummy_buf, 5); // normed_hid [M, 8192] = [4*M, 2048]
        [enc setBytes:&M length:sizeof(M) atIndex:6];
        [enc setBytes:&eps length:sizeof(eps) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (stage == MtpStage::All || stage == MtpStage::Project) {
        // 3. `fc_emb(normed_emb) [M, 2048]` -> `sc.x_mixed`; `fc_hid(normed_hid) [4*M, 2048]` -> `sc.H_alt`
        encode_qmm_impl(enc, pc, sc.branch_out,   mw.mtp.fc_emb, sc.x_mixed, M);
        encode_qmm_impl(enc, pc, sc.ple_tmp_8192, mw.mtp.fc_hid, sc.H_alt,   4u * M);
    }
    if (stage == MtpStage::All || stage == MtpStage::Combine) {
        // 4. Combine `(proj_emb[:, None, :] + proj_hid.reshape(M, 4, 2048))` -> `sc.ple_tmp_8192 [M, 8192]`
        [enc setComputePipelineState:pc.mtp_combine];
        bind_buf(enc, sc.x_mixed,      pc.dummy_buf, 0);
        bind_buf(enc, sc.H_alt,        pc.dummy_buf, 1);
        bind_buf(enc, sc.ple_tmp_8192, pc.dummy_buf, 2);
        [enc setBytes:&M length:sizeof(M) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M * 2048u + 255u) / 256u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
    if (stage == MtpStage::All || stage == MtpStage::AttentionIn) {
        // 5. Run `mtp.layers.0` (QSA `qsa_ord = 10` + 256-expert MoE) on `sc.ple_tmp_8192`
        encode_hc_pre_impl(enc, pc, sc, sc.ple_tmp_8192, ml.attn_hc, sc.x_mixed, sc.hc_inj_w, M, true);
    }
    if (stage == MtpStage::All || stage == MtpStage::Attention) {
        encode_qsa_layer_impl(enc, pc, sc, sb, ml.qsa, ml.qsa_ord, sc.x_mixed, meta_slice,
                              sc.branch_out, M, max_seq_pos, is_prefill_chunk, cache_only);
    }
    if (cache_only) return;
    if (stage == MtpStage::All || stage == MtpStage::AttentionOut) {
        encode_hc_post_impl(enc, pc, sc.ple_tmp_8192, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, M, 0xFFFFFFFFu);
    }
    if (stage == MtpStage::All || stage == MtpStage::ExpertsIn) {
        // Earlier rows were needed only to populate QSA. Only the newest row
        // needs its MoE and final mixer. The hybrid shares DFlash's projection.
        encode_hc_pre_impl(enc, pc, sc, last, ml.mlp_hc, sc.x_mixed, sc.hc_inj_w, 1u, true);
    }
    if (stage == MtpStage::All || stage == MtpStage::Experts) {
        encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, ml.moe, sc.branch_out, 1u, /*target_layer=*/false);
    }
    if (stage == MtpStage::All || stage == MtpStage::ExpertsOut) {
        encode_hc_post_impl(enc, pc, last, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, 1u, 0xFFFFFFFFu);
    }
    if (stage == MtpStage::All || stage == MtpStage::Readout) {
        encode_hc_pre_impl(enc, pc, sc, last, mw.mtp.final_hc, draft_root ? *draft_root : sc.x_mixed,
                           pc.dummy_buf, 1u, false);
        if (compute_last_row_greedy)
            encode_lm_head_impl(enc, pc, sc, sc.x_mixed, mw.lm_head, 1u, false, false);
    }
}

// ============================================================================
// 1. Chunked Target Prefill Pass (`run_prefill_chunk`)
// ============================================================================

// Both cold prefill and full Radix hits sample the output of position L-1.
// Filtering uses full logits. Unfiltered requests share the GPU sampler.
static bool prepare_prompt_sampling(
    const SfScratchArena& sc, const spec::SampleParams& sp, int32_t length
) {
    if (!(sp.temperature > 0.0f) || needs_filtered_cpu_sampling(sp)) return false;
    sc.lm_gumbel_rows.as<SfLmGumbelRowHost>()[0] = SfLmGumbelRowHost{
        sp.seed, static_cast<uint64_t>(length - 1), 1.0f / sp.temperature, sp.temperature, 1u, 0u
    };
    return true;
}

static int32_t prompt_winner(
    const SfScratchArena& sc, const spec::SampleParams& sp, int32_t length
) {
    return needs_filtered_cpu_sampling(sp)
        ? spec::sample_token_exact(sc.logits_f32.as<float>(), kVocabSize, length - 1, sp)
        : sc.greedy_out_ids.as<int32_t>()[0];
}

bool SfRuntime::sample_cached_prompt(
    const state::SfRecurrentSnapshot& snap, const spec::SampleParams& params,
    SfPrefillResult& result, std::string* out_err
) {
    @autoreleasepool {
        if (snap.seq_len <= 0 || snap.last_x_mixed_2048.size() != kHiddenSize) return false;
        pending_->touch_residency();
        auto& sc = ctx_.scratch();
        std::memcpy(sc.x_mixed.host_ptr, snap.last_x_mixed_2048.data(), kHiddenSize * sizeof(uint16_t));
        const bool gumbel = prepare_prompt_sampling(sc, params, snap.seq_len);
        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) {
            if (out_err) *out_err = "Could not encode cached prompt readout";
            return false;
        }
        encode_lm_head_impl(enc, *pso_cache_, sc, sc.x_mixed, weights_.lm_head, 1u,
                            needs_filtered_cpu_sampling(params), false, gumbel);
        [enc endEncoding];
        if (!ctx_.submit_and_wait(cb, &result.gpu_ms, out_err)) return false;
        result.greedy_token = prompt_winner(sc, params, snap.seq_len);
        return result.greedy_token >= 0 && result.greedy_token < kVocabSize;
    }
}

void SfRuntime::prefetch_prompt(const state::SfSlotState& slot) {
    pending_->touch_residency();
    if (!ple_host_.active() || slot.prefill_cursor >= slot.prompt_len) return;
    const int end = slot.prompt_split > slot.prefill_cursor ? slot.prompt_split : slot.prompt_len;
    const auto count = std::min<uint32_t>(end - slot.prefill_cursor, ctx_.config().prefill_chunk_size);
    ple_host_.prefetch(slot.tokens.data() + slot.prefill_cursor, count, slot.ple_hist.prev1, slot.ple_hist.prev2, slot.slot_id);
}

bool SfRuntime::run_prefill_batch(
    const std::vector<state::SfSlotState*>& slots,
    const std::vector<std::pair<int32_t, int32_t>>& cow_copies,
    std::vector<SfPrefillResult>* results, std::string* out_err
) {
    @autoreleasepool {
        pending_->touch_residency();
        auto& sc = ctx_.scratch();
        auto& sb = ctx_.state_buffers();
        const auto& pc = *pso_cache_;
        auto fail = [&](const char* why) {
            if (out_err) *out_err = why;
            return false;
        };
        const uint32_t count = uint32_t(slots.size());
        if (!results || !supports_packed_prefill() || count < 2 || count > 16 || count > sc.max_verify_m)
            return fail("Invalid packed prefill size");

        auto* ids = sc.token_ids.as<int32_t>();
        auto* meta = sc.row_meta.as<SfTokenRowMeta>();
        auto* active = sc.commit_slot_ids.as<int32_t>();
        auto* spans = sc.commit_local_rows.as<uint32_t>();
        auto* sampling = sc.lm_gumbel_rows.as<SfLmGumbelRowHost>();
        uint32_t M = 0, short_rows = 0, prev = 0;
        uint32_t first_shared = count, end_shared = count;
        int32_t max_pos = 0;
        bool capture = false, gumbel = false;
        uint32_t filtered = 0;
        std::array<state::SfPleHistory, 16> histories;
        for (uint32_t i = 0; i < count; ++i) {
            const auto& sl = *slots[i];
            const uint32_t n = uint32_t(sl.prompt_len - sl.prefill_cursor);
            if (n <= 16 || n < prev || sl.prompt_len > 128 || n > 128 || sl.committed_len != sl.prefill_cursor ||
                sl.hybrid_mtp_len >= 0 || sl.spec_mode == SF_SPEC_MTP || M + n > sc.max_m)
                return fail("Ineligible packed prefill span");
            prev = n;
            if (n <= 64) {
                short_rows += n;
                if (n >= 25) {
                    first_shared = std::min(first_shared, i);
                    end_shared = i + 1;
                }
            }
            max_pos = std::max(max_pos, sl.prompt_len - 1);
            ctx_.sync_slot_page_table(sl.slot_id, sl.page_table.data(), sl.page_table.size());
            active[i] = sl.slot_id;
            spans[4*i] = uint32_t(sl.slot_id);
            spans[4*i + 1] = M;
            spans[4*i + 2] = n;
            spans[4*i + 3] = 1;
            capture |= sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE ||
                       (!(sl.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE) && ctx_.config().enable_dflash2);
            const auto& sp = sl.sample_params;
            const bool cpu = needs_filtered_cpu_sampling(sp);
            const bool noisy = !cpu && sp.temperature > 0;
            filtered += cpu;
            gumbel |= noisy;
            sampling[i] = {sp.seed, uint64_t(sl.prompt_len - 1), noisy ? 1.f / sp.temperature : 0.f,
                           sp.temperature, noisy ? 1u : 0u, 0u};
            auto& hist = histories[i];
            hist = sl.ple_hist;
            for (uint32_t j = 0; j < n; ++j, ++M) {
                const int32_t pos = sl.committed_len + int32_t(j);
                ids[M] = sl.tokens[pos];
                meta[M] = {sl.slot_id, pos, j ? int32_t(M - 1) : -1, hist.prev1, hist.prev2, 0u, 0u, 7u};
                hist.push(ids[M]);
                sc.dflash_ctx_slots.as<int32_t>()[M] = sl.slot_id;
                sc.dflash_ctx_pos.as<int32_t>()[M] = pos;
            }
        }
        if (end_shared - first_shared < 2) first_shared = count;
        capture &= weights_.dflash.loaded;
        auto cb = ctx_.new_command_buffer();
        if (!cb || (!cow_copies.empty() && !ctx_.encode_cow_kv_page_copies(cb, cow_copies)))
            return fail("Failed to encode packed prefill page copies");
        auto enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) return fail("Failed to create packed prefill encoder");
        auto work = ple_host_.start(ids, meta, M, sc.ple_input_bf16.as<uint16_t>(), false);
        encode_slot_zeros_compute_impl(enc, pc, sb, ctx_, active, count);
        encode_embed_lookup_impl(enc, pc, sc.token_ids, weights_.embed_tokens, sc.H_main, M, kHcHiddenSize);

        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = weights_.layers[l];
            if (l == kPleLayerIdx) {
                // Parent links terminate at each root. Commit only after all
                // dilated reads of the old nine-row tails have completed.
                buffer_barrier(enc);
                encode_ple_layer1_impl(enc, pc, sc, sb, weights_.ple, sc.H_main, sc.token_ids,
                                       sc.row_meta, M, false, -1);
                buffer_barrier(enc);
                [enc setComputePipelineState:pc.ple_commit];
                bind_buf(enc, sb.ple_conv, pc.dummy_buf, 0);
                bind_buf(enc, pc.dummy_buf, pc.dummy_buf, 2);
                for (uint32_t i = 0; i < count; ++i) {
                    const auto* span = spans + i*4;
                    const uint32_t cfg[] = {span[0], span[2], span[2], 1u};
                    constexpr uint64_t stride = kHcHiddenSize * sizeof(uint16_t);
                    bind_buf(enc, sc.ple_tmp2_8192.subslice(span[1]*stride, span[2]*stride), pc.dummy_buf, 1);
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }
            buffer_barrier(enc);
            const uint32_t tap = capture ? uint32_t(dflash_tap_ordinal(l - 1)) : UINT32_MAX;
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.attn_hc, sc.x_mixed, sc.hc_inj_w, M,
                               true, tap, true, l > kPleLayerIdx, short_rows);
            buffer_barrier(enc);
            if (lw.is_full_attn) {
                encode_qsa_layer_impl(enc, pc, sc, sb, lw.qsa, lw.qsa_ord, sc.x_mixed, sc.row_meta,
                                      sc.branch_out, M, max_pos, true);
            } else {
                encode_gdn_layer_impl(enc, pc, sc, sb, lw.gdn, lw.gdn_ord, sc.x_mixed, sc.row_meta,
                                      sc.commit_slot_ids, sc.branch_out, M, count, true, -1, false);
            }
            buffer_barrier(enc);
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.mlp_hc, sc.x_mixed, sc.hc_inj_w, M,
                               true, UINT32_MAX, true, true, short_rows);
            // Sorted spans of 25..64 rows all use fused shared experts
            // and 16-row tiles. The packed router keeps per-span thresholds.
            for (uint32_t i = 0; i < count;) {
                const bool shared = i == first_shared;
                const uint32_t end = shared ? end_shared : i + 1;
                const uint32_t row = spans[4*i + 1];
                const uint32_t rows = shared ? short_rows - row : spans[4*i + 2];
                constexpr uint64_t stride = kHiddenSize * sizeof(uint16_t);
                buffer_barrier(enc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed.subslice(row*stride, rows*stride),
                    lw.moe, sc.branch_out.subslice(row*stride, rows*stride), rows, true,
                    shared ? end - i : 0, i);
                i = end;
            }
            if (l + 1 == kPleLayerIdx || l + 1 == kNumLayers) {
                buffer_barrier(enc);
                encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, M);
            }
        }

        if (capture) {
            buffer_barrier(enc);
            encode_dflash_ctx_append_impl(enc, pc, sc, sb, weights_.dflash, sc.dflash_taps,
                                          sc.dflash_ctx_slots, sc.dflash_ctx_pos, M);
        }
        buffer_barrier(enc);
        [enc setComputePipelineState:pc.prefill_gather_last];
        bind_buf(enc, sc.H_main, pc.dummy_buf, 0);
        bind_buf(enc, sc.commit_local_rows, pc.dummy_buf, 1);
        bind_buf(enc, sc.ple_tmp2_8192, pc.dummy_buf, 2);
        [enc dispatchThreadgroups:MTLSizeMake(4, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        buffer_barrier(enc);
        encode_hc_pre_impl(enc, pc, sc, sc.ple_tmp2_8192, weights_.final_hc, sc.x_mixed,
                           pc.dummy_buf, count, false, UINT32_MAX, false, false, short_rows);
        if (filtered < count)
            encode_lm_head_impl(enc, pc, sc, sc.x_mixed, weights_.lm_head, count, false, false, gumbel, true);
        if (filtered) {
            // Only filtered draws need materialized logits. Use the serial
            // projection for those rows without changing the greedy/Gumbel path.
            buffer_barrier(enc);
            constexpr uint64_t xs = kHiddenSize * sizeof(uint16_t), ys = kVocabSize * sizeof(float);
            for (uint32_t i = 0; i < count; ++i) {
                if (needs_filtered_cpu_sampling(slots[i]->sample_params))
                    encode_qmm_impl(enc, pc, sc.x_mixed.subslice(i*xs, xs), weights_.lm_head,
                                    sc.logits_f32.subslice(i*ys, ys), 1u, kQmmFlagOutF32);
            }
        }
        [enc endEncoding];
        if (ple_host_.active()) {
            const auto before = std::chrono::steady_clock::now();
            stats_.ple_host_gather_us += work.finish();
            stats_.ple_wait_before_commit_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - before).count();
            stats_.ple_rows += M;
        }
        double gpu = 0;
        if (!ctx_.submit_and_wait(cb, &gpu, out_err)) return false;
        results->resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto& sl = *slots[i];
            auto& result = (*results)[i];
            result.gpu_ms = i == 0 ? gpu : 0;
            const auto* h = sc.ple_tmp2_8192.as<uint16_t>() + i * kHcHiddenSize;
            sl.last_h8192.assign(h, h + kHcHiddenSize);
            std::copy_n(sc.x_mixed.as<uint16_t>() + i * kHiddenSize, kHiddenSize, result.last_x_mixed_2048.data());
            result.greedy_token = needs_filtered_cpu_sampling(sl.sample_params)
                ? spec::sample_token_exact(sc.logits_f32.as<float>() + i*kVocabSize, kVocabSize,
                                           sl.prompt_len - 1, sl.sample_params)
                : sc.greedy_out_ids.as<int32_t>()[i];
            sl.ple_hist = histories[i];
            sl.committed_len = sl.prompt_len;
            if (weights_.dflash.loaded) {
                if (!capture) sl.dflash_valid_from = sl.prompt_len;
                sb.dflash_ctx_len.as<int32_t>()[sl.slot_id] = sl.dflash_valid_from == 0 ? sl.prompt_len : 0;
            }
        }
        return true;
    }
}

bool SfRuntime::run_prefill_chunk(
    sf::state::SfSlotState& slot,
    const int32_t* chunk_tokens,
    int32_t chunk_len,
    const std::vector<std::pair<int32_t, int32_t>>& cow_copies,
    bool compute_last_logits,
    bool need_full_logits,
    SfPrefillResult* out_res,
    std::string* out_err,
    bool queue_tail,
    bool initial_draft
) {
    @autoreleasepool {
        pending_->touch_residency();
        if (!chunk_tokens || chunk_len <= 0) {
            if (out_err) *out_err = "Invalid prefill chunk length";
            return false;
        }
        auto& sc = ctx_.scratch();
        auto& sb = ctx_.state_buffers();
        const auto& pc = *pso_cache_;

        if (static_cast<uint32_t>(chunk_len) > sc.max_m) {
            if (out_err) *out_err = "Prefill chunk exceeds allocated scratch max_m";
            return false;
        }

        const uint32_t M         = static_cast<uint32_t>(chunk_len);
        const int32_t  start_pos = slot.committed_len;
        const int32_t  end_pos   = start_pos + chunk_len; // exclusive

        // Sync slot page table to unified memory before encoding
        ctx_.sync_slot_page_table(slot.slot_id, slot.page_table.data(), slot.page_table.size());

        // Populate `token_ids [0..M-1]` and `row_meta [0..M-1]`, advancing a working copy of `ple_hist`
        int32_t* tok_dst         = sc.token_ids.as<int32_t>();
        SfTokenRowMeta* meta_dst = sc.row_meta.as<SfTokenRowMeta>();
        sf::state::SfPleHistory cur_ple = slot.ple_hist;

        for (uint32_t i = 0; i < M; ++i) {
            const int32_t t = chunk_tokens[i];
            tok_dst[i] = t;
            meta_dst[i].slot_id      = slot.slot_id;
            meta_dst[i].seq_pos      = start_pos + static_cast<int32_t>(i);
            meta_dst[i].parent_row   = (i == 0u) ? -1 : static_cast<int32_t>(i - 1u);
            meta_dst[i].tok_prev1    = cur_ple.prev1;
            meta_dst[i].tok_prev2    = cur_ple.prev2;
            meta_dst[i].tree_mask_lo = 0u;
            meta_dst[i].tree_mask_hi = 0u;
            meta_dst[i].flags        = 0x7u;
            cur_ple.push(t);
        }
        sc.commit_slot_ids.as<int32_t>()[0] = slot.slot_id;
        auto ple_work = ple_host_.start(tok_dst, meta_dst, M, sc.ple_input_bf16.as<uint16_t>(), true, slot.slot_id);

        // Determine if any tokens in this chunk fall inside DFlash2's sliding-2048 tail of the prompt
        const bool capture_df = weights_.dflash.loaded &&
                                (slot.spec_mode == SF_SPEC_DFLASH2 ||
                                 slot.spec_mode == SF_SPEC_DFLASH2_TREE ||
                                 ((slot.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE) == 0u && ctx_.config().enable_dflash2));
        // Keep enough history for both the final prompt and the preceding
        // document checkpoint. Earlier chunks may have no draft KV at all.
        const bool cacheable = !(slot.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE);
        const int32_t first_snapshot = cacheable && slot.prompt_split > 0
            ? slot.prompt_split : slot.prompt_len;
        const int32_t df_tail_min_pos = std::max<int32_t>(0, first_snapshot - kDFlashMaxContextRing);
        int32_t df_keep_first = chunk_len;
        if (capture_df && end_pos > df_tail_min_pos) {
            df_keep_first = std::max<int32_t>(0, df_tail_min_pos - start_pos);
        }
        const uint32_t df_n_ctx = (capture_df && df_keep_first < chunk_len)
                                      ? static_cast<uint32_t>(chunk_len - df_keep_first)
                                      : 0u;
        if (df_n_ctx > 0u) {
            int32_t* cslots = sc.dflash_ctx_slots.as<int32_t>();
            int32_t* cpos   = sc.dflash_ctx_pos.as<int32_t>();
            for (uint32_t j = 0; j < df_n_ctx; ++j) {
                cslots[j] = slot.slot_id;
                cpos[j]   = start_pos + df_keep_first + static_cast<int32_t>(j);
            }
        }

        const bool use_gpu_gumbel = compute_last_logits && prepare_prompt_sampling(sc, slot.sample_params, end_pos);
        const bool real_full_logits = compute_last_logits && need_full_logits && !use_gpu_gumbel;

        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        if (cb == nil) {
            if (out_err) *out_err = "Failed to allocate Metal CommandBuffer";
            return false;
        }

        // Optional Copy-on-Write partial tail page clone before compute encoder starts
        if (!cow_copies.empty()) {
            if (!ctx_.encode_cow_kv_page_copies(cb, cow_copies)) {
                if (out_err) *out_err = "Failed to encode CoW KV page copies";
                return false;
            }
        }

        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            if (out_err) *out_err = "Failed to create Metal ComputeCommandEncoder";
            return false;
        }

        encode_slot_zeros_compute_impl(enc, pc, sb, ctx_, &slot.slot_id, 1u);

        // 1. 4-stream tiled embedding lookup -> `H_main [M, 8192]`
        encode_embed_lookup_impl(enc, pc, sc.token_ids, weights_.embed_tokens, sc.H_main, M, static_cast<uint32_t>(kHcHiddenSize));

        // 2. 40 Backbone Decoder Layers (`0 .. 39`)
        id<MTLCommandBuffer> first_layer = nil;
        const bool use_single_m1_fast = (M == 1u);
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = weights_.layers[static_cast<size_t>(l)];

            if (l == kPleLayerIdx) {
                // Start independent GPU work while cold external PLE pages fault
                // in. The rest of the model is encoded during the same interval.
                if (pc.m5 && ple_work.task.valid() &&
                    ple_work.task.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
                    [enc endEncoding];
                    first_layer = cb;
                    cb = ctx_.new_command_buffer();
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    if (!enc) {
                        if (out_err) *out_err = "Could not encode PLE continuation";
                        return false;
                    }
                    [first_layer commit];
                }
                buffer_barrier(enc);
                encode_ple_layer1_impl(
                    enc, pc, sc, sb, weights_.ple, sc.H_main, sc.token_ids, sc.row_meta,
                    M, /*is_prefill_chunk=*/true, slot.slot_id
                );
            }

            // Fold injection into the next HC norm except at the PLE
            // boundary and final readout, which consume materialized H.
            const bool fuse_hc = pc.m5;
            buffer_barrier(enc);
            const uint32_t attn_tap = df_n_ctx > 0u
                ? static_cast<uint32_t>(dflash_tap_ordinal(l - 1)) : 0xFFFFFFFFu;
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.attn_hc, sc.x_mixed, sc.hc_inj_w, M, true, attn_tap,
                               fuse_hc, fuse_hc && l > kPleLayerIdx);
            if (lw.is_full_attn) {
                buffer_barrier(enc);
                encode_qsa_layer_impl(
                    enc, pc, sc, sb, lw.qsa, lw.qsa_ord, sc.x_mixed, sc.row_meta, sc.branch_out,
                    M, end_pos - 1, /*is_prefill_chunk=*/!use_single_m1_fast
                );
            } else {
                buffer_barrier(enc);
                encode_gdn_layer_impl(
                    enc, pc, sc, sb, lw.gdn, lw.gdn_ord, sc.x_mixed, sc.row_meta, sc.commit_slot_ids, sc.branch_out,
                    M, /*num_seqs=*/1u, /*is_prefill_chunk=*/!use_single_m1_fast, slot.slot_id,
                    /*in_place_mode0=*/use_single_m1_fast
                );
            }
            if (!fuse_hc) {
                buffer_barrier(enc);
                encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, M, 0xFFFFFFFFu);
            }

            // Sparse MoE + Shared Expert Sublayer
            buffer_barrier(enc);
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.mlp_hc, sc.x_mixed, sc.hc_inj_w, M, true,
                               0xFFFFFFFFu, fuse_hc, fuse_hc);
            buffer_barrier(enc);
            encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw.moe, sc.branch_out, M);
            if (!fuse_hc || l + 1 == kPleLayerIdx || l + 1 == kNumLayers) {
                buffer_barrier(enc);
                encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, M);
            }
        }

        // 3. Project & write DFlash2 sliding-2048 context KV for prompt tail tokens
        const bool defer = queue_tail && compute_last_logits && pc.m5;
        id<MTLCommandBuffer> tail = nil;
        if (df_n_ctx > 0u) {
            SfBufferSlice taps_tail = sc.dflash_taps.subslice(
                static_cast<uint64_t>(df_keep_first) * kDFlashTapConcatDim * 2ULL,
                static_cast<uint64_t>(df_n_ctx) * kDFlashTapConcatDim * 2ULL
            );
            if (defer) tail = ctx_.new_command_buffer();
            auto append = defer ? [tail computeCommandEncoder] : enc;
            if (!append) {
                if (out_err) *out_err = "Cannot allocate context append encoder";
                [enc endEncoding];
                [first_layer waitUntilCompleted];
                return false;
            }
            buffer_barrier(append);
            encode_dflash_ctx_append_impl(
                append, pc, sc, sb, weights_.dflash,
                taps_tail, sc.dflash_ctx_slots, sc.dflash_ctx_pos, df_n_ctx
            );
            if (defer) [append endEncoding];
        }

        // 4. Final Readout Mixer + LM Head on ONLY the final token `M - 1` (`M_out = 1`)
        if (compute_last_logits) {
            SfBufferSlice last_h = sc.H_main.subslice(uint64_t(M - 1u) * kHcHiddenSize * 2ULL, kHcHiddenSize * 2ULL);
            buffer_barrier(enc);
            encode_hc_pre_impl(enc, pc, sc, last_h, weights_.final_hc, sc.x_mixed, pc.dummy_buf, 1u, false);
            encode_lm_head_impl(
                enc, pc, sc, sc.x_mixed, weights_.lm_head, 1u,
                /*need_full_logits=*/real_full_logits,
                /*need_top16=*/false,
                /*use_gpu_gumbel=*/use_gpu_gumbel
            );
        }

        [enc endEncoding];

        uint64_t ple_ticket = 0;
        if (ple_host_.active()) {
            const auto before = std::chrono::steady_clock::now();
            stats_.ple_host_gather_us += ple_work.finish();
            stats_.ple_wait_before_commit_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - before).count();
            stats_.ple_rows += M;
            if (ple_work.prefetched) stats_.ple_prefetched_rows += M;
            if (pc.m5 && M >= 256u) {
                // The GPU reads the gathered rows, never the file mappings.
                // Overlap the VM walk with compute before faulting in the next chunk.
                ple_ticket = ctx_.commit_and_signal(cb);
                ple_host_.release_cold_pages();
            }
            // Snapshot the next chunk, overlapping random file reads with this GPU pass.
            if (end_pos < slot.prompt_len && size_t(slot.prompt_len) <= slot.tokens.size()) {
                // Match the engine's document-checkpoint split. Reading past
                // that split would fetch the final suffix twice.
                const int32_t next_end = slot.prompt_split > end_pos ? slot.prompt_split : slot.prompt_len;
                const auto next = std::min<uint32_t>(next_end - end_pos, ctx_.config().prefill_chunk_size);
                ple_host_.prefetch(slot.tokens.data() + end_pos, next, cur_ple.prev1, cur_ple.prev2, slot.slot_id);
            }
        }
        double gpu_ms = 0.0;
        const bool complete = ple_ticket ? ctx_.wait_ticket(ple_ticket, cb, &gpu_ms, out_err)
                                         : ctx_.submit_and_wait(cb, &gpu_ms, out_err);
        if (!complete) return false;

        if (first_layer) {
            if (first_layer.status == MTLCommandBufferStatusError) {
                if (out_err) *out_err = "Layer zero command failed before PLE";
                return false;
            }
            gpu_ms += std::max(0., first_layer.GPUEndTime - first_layer.GPUStartTime) * 1000.;
        }

        // MTP priming reuses x_mixed and logits scratch.
        if (compute_last_logits && out_res) {
            std::memcpy(out_res->last_x_mixed_2048.data(), sc.x_mixed.host_ptr, kHiddenSize * sizeof(uint16_t));
            out_res->greedy_token = prompt_winner(sc, slot.sample_params, end_pos);
        }

        // Save old `last_h8192` if MTP cache priming needs `(H[start_pos-1], chunk_tokens[0])`,
        // then record new `last_h8192 = H_main[M - 1]`!
        std::vector<uint16_t> prev_h8192 = std::move(slot.last_h8192);
        slot.last_h8192.resize(kHcHiddenSize);
        std::memcpy(
            slot.last_h8192.data(),
            sc.H_main.as<uint16_t>() + static_cast<size_t>(M - 1u) * kHcHiddenSize,
            kHcHiddenSize * sizeof(uint16_t)
        );

        // Standalone and hybrid MTP share the same prefix invariant.
        if (start_pos == 0 && slot.spec_mode == SF_SPEC_MTP) slot.hybrid_mtp_len = 0;
        if (slot.hybrid_mtp_len != std::max(0, start_pos - 1) ||
            (start_pos && prev_h8192.size() != kHcHiddenSize)) slot.hybrid_mtp_len = -1;
        if (weights_.mtp.loaded && slot.hybrid_mtp_len >= 0) {
            const bool has_bridge = (start_pos > 0 && prev_h8192.size() == kHcHiddenSize);
            const uint32_t mtp_m  = (has_bridge ? 1u : 0u) + ((M > 1u) ? (M - 1u) : 0u);
            if (mtp_m > 0u && mtp_m <= sc.max_m) {
                // Stage `[prev_h8192, H_main[0..M-2]]` into `sc.ple_tmp2_8192` (free after prefill!)
                uint16_t* h_mtp_in   = sc.ple_tmp2_8192.as<uint16_t>();
                const auto& prime_ids = tail && initial_draft ? pending_->prime_ids : sc.next_token_ids;
                const auto& prime_meta = tail && initial_draft ? pending_->prime_meta : sc.row_meta;
                int32_t* nxt_ids = prime_ids.as<int32_t>();
                SfTokenRowMeta* mmeta = prime_meta.as<SfTokenRowMeta>();

                uint32_t cursor = 0u;
                if (has_bridge) {
                    std::memcpy(h_mtp_in, prev_h8192.data(), kHcHiddenSize * sizeof(uint16_t));
                    nxt_ids[0] = chunk_tokens[0];
                    mmeta[0]   = SfTokenRowMeta{slot.slot_id, start_pos - 1, -1, 0, 0, 0u, 0u, 0x1u};
                    cursor     = 1u;
                }
                if (M > 1u) {
                    std::memcpy(
                        h_mtp_in + static_cast<size_t>(cursor) * kHcHiddenSize,
                        sc.H_main.as<uint16_t>(),
                        static_cast<size_t>(M - 1u) * kHcHiddenSize * sizeof(uint16_t)
                    );
                    for (uint32_t i = 0; i < M - 1u; ++i) {
                        nxt_ids[cursor + i] = chunk_tokens[i + 1u];
                        mmeta[cursor + i]   = SfTokenRowMeta{
                            slot.slot_id,
                            start_pos + static_cast<int32_t>(i),
                            (cursor + i == 0u) ? -1 : static_cast<int32_t>(cursor + i - 1u),
                            0, 0, 0u, 0u, 0x1u
                        };
                    }
                }

                id<MTLCommandBuffer> mcb = tail ?: ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> menc = [mcb computeCommandEncoder];
                if (!menc) {
                    if (out_err) *out_err = "Cannot allocate MTP prefill encoder";
                    return false;
                }
                encode_mtp_forward_impl(
                    menc, pc, sc, sb, weights_,
                    sc.ple_tmp2_8192, prime_ids, prime_meta,
                    mtp_m, start_pos + static_cast<int32_t>(M) - 2,
                    /*is_prefill_chunk=*/(mtp_m >= 32u),
                    /*compute_last_row_greedy=*/false
                );
                [menc endEncoding];
                double mtp_ms = 0.0;
                if (defer) tail = mcb;
                else if (!ctx_.submit_and_wait(mcb, &mtp_ms, out_err)) return false;
                gpu_ms += mtp_ms;
                if (slot.hybrid_mtp_len >= 0) slot.hybrid_mtp_len = end_pos - 1;
            }
        }

        // No subsequent operation may reuse taps, metadata or the arena
        // until finish_tail(). A snapshot is published only after retirement.

        // Advance committed sequence state
        slot.committed_len = end_pos;
        slot.ple_hist      = cur_ple;
        if (weights_.dflash.loaded) {
            if (df_keep_first > 0) slot.dflash_valid_from = start_pos + df_keep_first;
            const bool ready = slot.dflash_valid_from <= std::max(0, end_pos - kDFlashMaxContextRing);
            sb.dflash_ctx_len.as<int32_t>()[static_cast<size_t>(slot.slot_id)] = ready ? end_pos : 0;
        }

        if (tail && initial_draft && out_res && uint32_t(out_res->greedy_token) < kVocabSize &&
            ((slot.req_flags & SF_REQ_FLAG_IGNORE_EOS) || !is_eos_token(out_res->greedy_token)) &&
            (slot.spec_mode == SF_SPEC_DFLASH2 || slot.spec_mode == SF_SPEC_DFLASH2_TREE)) {
            SfSlotCommitTask ct;
            ct.slot = &slot;
            ct.next_anchor = out_res->greedy_token;
            ct.already_committed_in_verify = true;
            ct.run_drafter = true;
            ct.draft_mode = slot.spec_mode;
            const DraftPrefix prefix{tail};
            if (!commit_and_draft_impl({ct}, nullptr, nullptr, out_err, true, &prefix)) return false;
        } else if (tail) {
            pending_->launch(ctx_, tail);
        }
        if (out_res) out_res->gpu_ms = gpu_ms;
        return true;
    }
}

// ============================================================================
// 2. Single-CommandBuffer Batched Decode / Speculative Tree-Verify Pass
// ============================================================================

bool SfRuntime::run_verify_forward(
    const std::vector<SfSlotVerifyTask>& tasks,
    SfBatchVerifyOutput* out_batch,
    std::string* out_err
) {
    @autoreleasepool {
        if (tasks.empty() || tasks.size() > ctx_.config().max_slots || !out_batch) {
            if (out_err) *out_err = "Invalid verify task batch";
            return false;
        }
        pending_->touch_residency();

        auto& sc = ctx_.scratch();
        auto& sb = ctx_.state_buffers();
        // Scope the wider projections to target verification. Prefill tails,
        // MTP and DFlash continue to use the original dispatch table.
        auto pc = *pso_cache_;
        pc.wide_verify = true;

        int32_t*          tok_dst     = sc.token_ids.as<int32_t>();
        SfTokenRowMeta*   meta_dst    = sc.row_meta.as<SfTokenRowMeta>();
        int32_t*          act_slots   = sc.commit_slot_ids.as<int32_t>();
        SfLmGumbelRowHost* gumbel_dst = sc.lm_gumbel_rows.as<SfLmGumbelRowHost>();

        uint32_t total_M             = 0u;
        uint32_t max_slot_m          = 0u;
        int32_t  max_seq_pos         = 0;
        uint32_t filtered_rows = 0;
        const auto filtered = [](const SfSlotVerifyTask& task) {
            return task.need_full_logits && needs_filtered_cpu_sampling(task.slot->sample_params);
        };
        bool     any_gpu_gumbel      = false;
        bool     all_inplace_mode0   = true;
        bool     any_dflash_active   = false;
        bool     all_chains = true;
        // Commit runs after verify completes, so its row scratch is free for
        // contiguous GDN spans {physical slot, first row, count, is linear}.
        auto* gdn_spans = sc.commit_local_rows.as<uint32_t>();
        std::vector<std::pair<int32_t, int32_t>> all_cows;

        const uint32_t num_seqs = static_cast<uint32_t>(tasks.size());
        for (uint32_t si = 0; si < num_seqs; ++si) {
            const auto& t = tasks[si];
            if (!t.slot || t.slot->slot_id < 0 || uint32_t(t.slot->slot_id) >= sb.layout.max_slots ||
                t.plan.nodes.empty() || t.plan.nodes.size() > kMaxTreeVerifyRows ||
                t.plan.nodes.size() > sc.max_verify_m - total_M) {
                if (out_err) *out_err = "Invalid verify slot or row count";
                return false;
            }
            sf::state::SfSlotState& sl = *t.slot;
            ctx_.sync_slot_page_table(sl.slot_id, sl.page_table.data(), sl.page_table.size());

            act_slots[si] = sl.slot_id;
            const bool slot_filtered = filtered(t);
            const bool slot_gumbel   = (sl.sample_params.temperature > 0.0f) && !slot_filtered;
            if (slot_gumbel)        any_gpu_gumbel      = true;
            if (!t.in_place_single) all_inplace_mode0   = false;
            if (weights_.dflash.loaded &&
                (sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE)) {
                any_dflash_active = true;
            }
            for (const auto& cp : t.cow_copies) all_cows.push_back(cp);

            const uint32_t m_slot  = static_cast<uint32_t>(t.plan.nodes.size());
            const uint32_t row_off = total_M;
            max_slot_m = std::max(max_slot_m, m_slot);
            if (slot_filtered) filtered_rows += m_slot;

            const float inv_t = slot_gumbel ? (1.0f / sl.sample_params.temperature) : 0.0f;
            const float cur_t = slot_gumbel ? sl.sample_params.temperature : 0.0f;

            bool linear = true;
            for (uint32_t ni = 0; ni < m_slot; ++ni) {
                const auto& nd = t.plan.nodes[ni];
                if (nd.token_id < 0 || nd.token_id >= kVocabSize ||
                    (ni == 0 ? nd.parent != -1 : uint32_t(nd.parent) >= ni)) {
                    if (out_err) *out_err = "Invalid verify token or parent";
                    return false;
                }
                if (nd.parent != static_cast<int32_t>(ni) - 1) linear = false;
                const uint32_t r = row_off + ni;
                int32_t p1 = 0, p2 = 0;
                t.plan.ple_history_for_node(static_cast<int32_t>(ni), p1, p2);
                const int32_t spos = t.plan.base_pos + nd.depth;

                tok_dst[r]               = nd.token_id;
                meta_dst[r].slot_id      = sl.slot_id;
                meta_dst[r].seq_pos      = spos;
                meta_dst[r].parent_row   = (nd.parent >= 0) ? static_cast<int32_t>(row_off + static_cast<uint32_t>(nd.parent)) : -1;
                meta_dst[r].tok_prev1    = p1;
                meta_dst[r].tok_prev2    = p2;
                meta_dst[r].tree_mask_lo = static_cast<uint32_t>(nd.anc_mask & 0xFFFFFFFFULL);
                meta_dst[r].tree_mask_hi = static_cast<uint32_t>(nd.anc_mask >> 32);
                meta_dst[r].flags        = 0x7u;
                max_seq_pos              = std::max(max_seq_pos, spos);

                gumbel_dst[r] = SfLmGumbelRowHost{
                    sl.sample_params.seed,
                    static_cast<uint64_t>(spos),
                    inv_t,
                    cur_t,
                    slot_gumbel ? 1u : 0u,
                    0u
                };
            }
            gdn_spans[si * 4u]     = static_cast<uint32_t>(sl.slot_id);
            gdn_spans[si * 4u + 1] = row_off;
            gdn_spans[si * 4u + 2] = m_slot;
            gdn_spans[si * 4u + 3] = linear;
            all_chains &= linear;
            total_M += m_slot;
        }
        auto ple_work = ple_host_.start(tok_dst, meta_dst, total_M, sc.ple_input_bf16.as<uint16_t>(), false);

        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
        if (cb == nil) {
            if (out_err) *out_err = "Failed to allocate Metal CommandBuffer";
            return false;
        }

        if (!all_cows.empty()) {
            if (!ctx_.encode_cow_kv_page_copies(cb, all_cows)) {
                if (out_err) *out_err = "Failed to encode CoW KV page copies";
                return false;
            }
        }

        // Small batches have few independent dispatches. Above 12 rows the
        // shared expert path can overlap routing on a concurrent encoder.
        id<MTLComputeCommandEncoder> enc = total_M <= 12u
            ? [cb computeCommandEncoder]
            : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            if (out_err) *out_err = "Failed to create Metal ComputeCommandEncoder";
            return false;
        }

        encode_slot_zeros_compute_impl(enc, pc, sb, ctx_, act_slots, num_seqs);

        // 1. 4-Stream Tiled Embedding Lookup -> `H_main [total_M, 8192]`
        encode_embed_lookup_impl(enc, pc, sc.token_ids, weights_.embed_tokens, sc.H_main, total_M, static_cast<uint32_t>(kHcHiddenSize));

#ifdef SF_VERIFY_PROBE
        probe::VerifyTrace trace(enc, sc, total_M, tasks[0].plan.base_pos);
#endif
        // Carry the residual into the next norm except across PLE, which reads H_main.
        // The compact target uses the same HC reductions on the root of a
        // proposal as on an isolated token, including the first layer.
        const bool compact = stats_.ll12_routed_bytes != 0;
        // M5 keeps the anchor reduction through M=16. Longer linear chains
        // use the wide target pass for all winners, including the root.
        const auto& experts = weights_.layers[0].moe.experts_gate_up;
        const bool narrow_batch = pc.m5 && total_M <= 16u;
        pc.single_bf16 = (tasks.size() == 1 || narrow_batch) && is_full_bf16() &&
                         weights_.lm_head.quant_bits == 16u;
        const bool q8_verify = (tasks.size() == 1 || narrow_batch) &&
            (pc.m5 ? total_M <= 16u : (total_M <= 32u || all_chains)) &&
            weights_.lm_head.quant_bits == 8u && weights_.lm_head.group_size == 64u &&
            experts.quant_bits == 8u && experts.group_size == 64u;
        pc.vector_verify = q8_verify || (compact && pc.single_bf16 && total_M <= (pc.m5 ? 16u : 8u));
        const bool fuse_hc = q8_verify || (pc.single_bf16 && (compact || total_M >= 2u) && total_M <= 48u);
        // 2. 40 Backbone Layers (`0 .. 39`) in ONE Single ComputeCommandEncoder!
        if (total_M == 1u && !fuse_hc) {
            // Ultra-tight `M == 1` fused HC + 3-static-dispatch Zero-Indirect MoE loop (`-78` HC dispatches + `-80` indirect stalls!)
            const SfBufferSlice H_a   = sc.H_main.subslice(0ULL, kHcHiddenSize * 2ULL);
            const SfBufferSlice H_b   = sc.ple_tmp_8192.subslice(0ULL, kHcHiddenSize * 2ULL);
            const SfBufferSlice inj_a = sc.hc_inj_w.subslice(0ULL, 64ULL);
            const SfBufferSlice inj_b = sc.hc_inj_w.subslice(256ULL, 64ULL);

            // Layer 0: keep in-place on `H_a` (`sc.H_main`) so `sc.ple_tmp_8192` is free for Layer-1 PLE!
            {
                const auto& lw0 = weights_.layers[0];
                buffer_barrier(enc);
                encode_hc_pre_impl(enc, pc, sc, H_a, lw0.attn_hc, sc.x_mixed, inj_a, 1u, true);
                if (lw0.is_full_attn) {
                    buffer_barrier(enc);
                    encode_qsa_layer_impl(enc, pc, sc, sb, lw0.qsa, lw0.qsa_ord, sc.x_mixed, sc.row_meta, sc.branch_out, 1u, max_seq_pos, false);
                } else {
                    buffer_barrier(enc);
                    encode_gdn_layer_impl(enc, pc, sc, sb, lw0.gdn, lw0.gdn_ord, sc.x_mixed, sc.row_meta, sc.commit_slot_ids, sc.branch_out, 1u, num_seqs, false, -1, all_inplace_mode0, true);
                }
#ifdef SF_VERIFY_PROBE
                trace.stage(0, lw0.gdn_ord, true, inj_a);
#endif
                buffer_barrier(enc);
                encode_hc_post_impl(enc, pc, H_a, sc.branch_out, inj_a, pc.dummy_buf, 1u, 0xFFFFFFFFu);

                buffer_barrier(enc);
                encode_hc_pre_impl(enc, pc, sc, H_a, lw0.mlp_hc, sc.x_mixed, inj_a, 1u, true);
                buffer_barrier(enc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw0.moe, sc.branch_out, 1u);
#ifdef SF_VERIFY_PROBE
                trace.stage(0, lw0.gdn_ord, false, inj_a);
#endif
                buffer_barrier(enc);
                encode_hc_post_impl(enc, pc, H_a, sc.branch_out, inj_a, pc.dummy_buf, 1u, 0xFFFFFFFFu);
            }

            // Layer 1 PLE on `H_a` (`sc.H_main`)
            buffer_barrier(enc);
            encode_ple_layer1_impl(enc, pc, sc, sb, weights_.ple, H_a, sc.token_ids, sc.row_meta, 1u, /*is_prefill_chunk=*/false, -1, all_inplace_mode0);

            // Layers 1..39: 78 even-parity ping-pong `encode_hc_fused_step_m1` transitions landing back in `H_a` + `final_hc`!
            buffer_barrier(enc);
            encode_hc_pre_impl(enc, pc, sc, H_a, weights_.layers[1].attn_hc, sc.x_mixed, inj_a, 1u, true);
            for (int l = 1; l < kNumLayers; ++l) {
                const auto& lw = weights_.layers[static_cast<size_t>(l)];
                if (lw.is_full_attn) {
                    buffer_barrier(enc);
                    encode_qsa_layer_impl(enc, pc, sc, sb, lw.qsa, lw.qsa_ord, sc.x_mixed, sc.row_meta, sc.branch_out, 1u, max_seq_pos, false);
                } else {
                    buffer_barrier(enc);
                    encode_gdn_layer_impl(enc, pc, sc, sb, lw.gdn, lw.gdn_ord, sc.x_mixed, sc.row_meta, sc.commit_slot_ids, sc.branch_out, 1u, num_seqs, false, -1, all_inplace_mode0, true);
                }

#ifdef SF_VERIFY_PROBE
                trace.stage(l, lw.gdn_ord, true, inj_a);
#endif
                // Fuse Attn `hc_inject` (`H_a -> H_b`) + MLP `hc_pre` (`inj_b`)
                buffer_barrier(enc);
                encode_hc_fused_step_m1(
                    enc, pc, sc, H_a, sc.branch_out, inj_a, H_b,
                    pc.dummy_buf, 0xFFFFFFFFu,
                    lw.mlp_hc, sc.x_mixed, inj_b, /*next_has_inject=*/true
                );

                buffer_barrier(enc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw.moe, sc.branch_out, 1u);

#ifdef SF_VERIFY_PROBE
                trace.stage(l, lw.gdn_ord, false, inj_b);
#endif
                const uint32_t tap_slot = (any_dflash_active && lw.dflash_tap_ord >= 0)
                                              ? static_cast<uint32_t>(lw.dflash_tap_ord)
                                              : 0xFFFFFFFFu;
                if (l + 1 < kNumLayers) {
                    // Fuse MLP `hc_inject` (`H_b -> H_a`) + next layer's Attn `hc_pre` (`inj_a`)
                    buffer_barrier(enc);
                    encode_hc_fused_step_m1(
                        enc, pc, sc, H_b, sc.branch_out, inj_b, H_a,
                        (tap_slot < 5u) ? sc.dflash_taps : pc.dummy_buf, tap_slot,
                        weights_.layers[static_cast<size_t>(l + 1)].attn_hc, sc.x_mixed, inj_a, /*next_has_inject=*/true
                    );
                } else {
                    // Layer 39: Fuse MLP `hc_inject` (`H_b -> H_a = sc.H_main`) + `final_hc` (`next_has_inject = false`)!
                    buffer_barrier(enc);
                    encode_hc_fused_step_m1(
                        enc, pc, sc, H_b, sc.branch_out, inj_b, H_a,
                        (tap_slot < 5u) ? sc.dflash_taps : pc.dummy_buf, tap_slot,
                        weights_.final_hc, sc.x_mixed, pc.dummy_buf, /*next_has_inject=*/false
                    );
                }
            }
        } else {
            for (int l = 0; l < kNumLayers; ++l) {
                const auto& lw = weights_.layers[static_cast<size_t>(l)];

                if (l == kPleLayerIdx) {
                    buffer_barrier(enc);
                    encode_ple_layer1_impl(
                        enc, pc, sc, sb, weights_.ple, sc.H_main, sc.token_ids, sc.row_meta,
                        total_M, /*is_prefill_chunk=*/false, -1, all_inplace_mode0
                    );
                }

                // Attention Sublayer
                buffer_barrier(enc);
                const uint32_t attn_tap = any_dflash_active
                    ? static_cast<uint32_t>(dflash_tap_ordinal(l - 1)) : 0xFFFFFFFFu;
                encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.attn_hc, sc.x_mixed, sc.hc_inj_w, total_M, true, attn_tap, fuse_hc, fuse_hc && l > kPleLayerIdx);
                if (lw.is_full_attn) {
                    buffer_barrier(enc);
                    encode_qsa_layer_impl(
                        enc, pc, sc, sb, lw.qsa, lw.qsa_ord, sc.x_mixed, sc.row_meta, sc.branch_out,
                        total_M, max_seq_pos, /*is_prefill_chunk=*/false, /*cache_only=*/false, max_slot_m
                    );
                } else {
                    buffer_barrier(enc);
                    encode_gdn_layer_impl(
                        enc, pc, sc, sb, lw.gdn, lw.gdn_ord, sc.x_mixed, sc.row_meta, sc.commit_slot_ids, sc.branch_out,
                        total_M, num_seqs, /*is_prefill_chunk=*/false, -1,
                        /*in_place_mode0=*/all_inplace_mode0,
                        /*use_fast_gdn_24=*/(max_slot_m <= 24u),
                        all_chains && !all_inplace_mode0
                    );
                }
#ifdef SF_VERIFY_PROBE
                trace.stage(l, lw.gdn_ord, true, sc.hc_inj_w);
#endif
                if (!fuse_hc) {
                    buffer_barrier(enc);
                    encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, total_M, 0xFFFFFFFFu);
                }

                // MoE + Shared Expert Sublayer
                buffer_barrier(enc);
                encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.mlp_hc, sc.x_mixed, sc.hc_inj_w, total_M, true, 0xFFFFFFFFu, fuse_hc, fuse_hc);
                buffer_barrier(enc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw.moe, sc.branch_out, total_M);
#ifdef SF_VERIFY_PROBE
                trace.stage(l, lw.gdn_ord, false, sc.hc_inj_w);
#endif
                if (!fuse_hc || l + 1 == kPleLayerIdx) {
                    buffer_barrier(enc);
                    encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, total_M);
                }
            }

            // Final readout for this path, including compact single-row verify.
            buffer_barrier(enc);
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, weights_.final_hc, sc.x_mixed, pc.dummy_buf, total_M, false, 0xFFFFFFFFu, fuse_hc, fuse_hc);
        }

        // If `all_inplace_mode0 == true` AND DFlash2 context ring should stay synced:
        if (all_inplace_mode0 && any_dflash_active) {
            int32_t* cslots = sc.dflash_ctx_slots.as<int32_t>();
            int32_t* cpos   = sc.dflash_ctx_pos.as<int32_t>();
            for (uint32_t si = 0; si < num_seqs; ++si) {
                cslots[si] = tasks[si].slot->slot_id;
                cpos[si]   = tasks[si].plan.base_pos;
            }
            buffer_barrier(enc);
            encode_dflash_ctx_append_impl(
                enc, pc, sc, sb, weights_.dflash,
                sc.dflash_taps, sc.dflash_ctx_slots, sc.dflash_ctx_pos, num_seqs
            );
        }

        // Preserve the canonical batch width for greedy and Gumbel rows.
        // Only filtered spans consume CPU logits, at their original row offsets.
        const bool all_filtered = filtered_rows == total_M;
        encode_lm_head_impl(enc, pc, sc, sc.x_mixed, weights_.lm_head, total_M,
                            all_filtered, false, any_gpu_gumbel);
        if (filtered_rows && !all_filtered) {
            buffer_barrier(enc);
            constexpr uint64_t xs = kHiddenSize * sizeof(uint16_t), ys = kVocabSize * sizeof(float);
            for (uint32_t si = 0; si < num_seqs; ++si) {
                if (!filtered(tasks[si])) continue;
                const uint32_t row = gdn_spans[si * 4 + 1], n = gdn_spans[si * 4 + 2];
                encode_qmm_impl(enc, pc, sc.x_mixed.subslice(row * xs, n * xs), weights_.lm_head,
                                sc.logits_f32.subslice(row * ys, n * ys), n, kQmmFlagOutF32);
            }
        }

        [enc endEncoding];

        if (ple_host_.active()) {
            const auto before = std::chrono::steady_clock::now();
            stats_.ple_host_gather_us += ple_work.finish();
            stats_.ple_wait_before_commit_us += std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - before).count();
            stats_.ple_rows += total_M;
        }
        double gpu_ms = 0.0;
        if (!ctx_.submit_and_wait(cb, &gpu_ms, out_err)) {
            return false;
        }

#ifdef SF_VERIFY_PROBE
        trace.report();
#endif
        stats_.max_verify_slots = std::max<uint64_t>(stats_.max_verify_slots, tasks.size());
        stats_.max_verify_rows = std::max<uint64_t>(stats_.max_verify_rows, total_M);
        out_batch->verify_gpu_ms = gpu_ms;
        out_batch->target_winners.assign(num_seqs, {});
        out_batch->target_alt_winners.assign(num_seqs, {});

        uint32_t r_cur = 0u;
        for (uint32_t si = 0; si < num_seqs; ++si) {
            const auto& t = tasks[si];
            sf::state::SfSlotState& sl = *t.slot;
            const uint32_t m_slot = static_cast<uint32_t>(t.plan.nodes.size());
            auto& win_vec = out_batch->target_winners[si];
            auto& alt_vec = out_batch->target_alt_winners[si];
            win_vec.resize(m_slot);
            alt_vec.assign(m_slot, -1);

            const bool fast_zero_logits = !filtered(t);
            if (fast_zero_logits) {
                const int32_t* g_ids = sc.greedy_out_ids.as<int32_t>() + r_cur;
                for (uint32_t ni = 0; ni < m_slot; ++ni) {
                    win_vec[ni] = g_ids[ni];
                }
            } else {
                const float* base_logits = sc.logits_f32.as<float>() + static_cast<size_t>(r_cur) * static_cast<size_t>(kVocabSize);
                if (m_slot >= 4u) {
                    int32_t* win_dst = win_vec.data();
                    const auto* nodes_ptr = t.plan.nodes.data();
                    const int32_t bpos = t.plan.base_pos;
                    const auto sp = sl.sample_params;
                    dispatch_apply(m_slot, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t ni) {
                        const float* row_l = base_logits + ni * static_cast<size_t>(kVocabSize);
                        const uint64_t spos = static_cast<uint64_t>(bpos + nodes_ptr[ni].depth);
                        win_dst[ni] = sf::spec::sample_token_exact(row_l, kVocabSize, spos, sp);
                    });
                } else {
                    for (uint32_t ni = 0; ni < m_slot; ++ni) {
                        const float* row_logits = base_logits + static_cast<size_t>(ni) * static_cast<size_t>(kVocabSize);
                        const uint64_t seq_pos  = static_cast<uint64_t>(t.plan.base_pos + t.plan.nodes[ni].depth);
                        win_vec[ni] = sf::spec::sample_token_exact(row_logits, kVocabSize, seq_pos, sl.sample_params);
                    }
                }
            }

#ifdef SF_VERIFY_PROBE
            // Standalone diagnostic only. Observe the actual accepted path and
            // native greedy scores before the draft pass reuses this scratch.
            if (pc.single_bf16 && fast_zero_logits && !any_gpu_gumbel) {
                extern void observe_verify(const spec::SpecTreePlan&, const std::vector<int32_t>&,
                                           const SfScratchArena&, const SfWeightTensor&);
                observe_verify(t.plan, win_vec, sc, weights_.lm_head);
            }
#endif
            if (all_inplace_mode0) {
                // `in_place_single` already committed GDN S, GDN conv, PLE conv, QSA KV & DFlash2 ctx!
                sl.last_h8192.resize(kHcHiddenSize);
                std::memcpy(
                    sl.last_h8192.data(),
                    sc.H_main.as<uint16_t>() + static_cast<size_t>(r_cur) * kHcHiddenSize,
                    kHcHiddenSize * sizeof(uint16_t)
                );
                sl.committed_len += 1;
                sl.ple_hist.push(t.plan.nodes[0].token_id);
                // Mixed verify batches can append a tap for a non-DFlash
                // slot after a gap. Do not advertise its ring as resumable.
                if (any_dflash_active &&
                    (sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE)) {
                    sb.dflash_ctx_len.as<int32_t>()[static_cast<size_t>(sl.slot_id)] = sl.committed_len;
                }
            }

            r_cur += m_slot;
        }

        return true;
    }
}

// ============================================================================
// 3. Post-Verify Accepted-Path Commit + Batched 5-Layer DFlash2 / 1-Layer MTP
// ============================================================================

static uint32_t stage_mtp_rows(const SfSlotCommitTask& ct, const SfScratchArena& sc) {
    const auto& sl = *ct.slot;
    // The pending PLE commit still reads ple_tmp2_8192 when this CPU copy runs.
    uint16_t*       h_mtp_in = sc.mtp_commit_h.as<uint16_t>();
    int32_t*        nxt_ids  = sc.next_token_ids.as<int32_t>();
    SfTokenRowMeta* mmeta    = sc.row_meta.as<SfTokenRowMeta>();
    uint32_t        mtp_m    = 0u;

    if (!ct.already_committed_in_verify && ct.plan && !ct.accepted_rows.empty()) {
        // Commit has advanced the slot. Gather only rows on the accepted path.
        const uint32_t k_acc    = static_cast<uint32_t>(ct.accepted_rows.size());
        const int32_t  base_pos = sl.committed_len - static_cast<int32_t>(k_acc);
        for (uint32_t s = 0; s < k_acc; ++s) {
            const int32_t loc_r  = ct.accepted_rows[s];
            const int32_t glob_r = static_cast<int32_t>(ct.batch_row_off) + loc_r;
            std::memcpy(
                h_mtp_in + static_cast<size_t>(s) * kHcHiddenSize,
                sc.H_main.as<uint16_t>() + static_cast<size_t>(glob_r) * kHcHiddenSize,
                kHcHiddenSize * sizeof(uint16_t)
            );
            nxt_ids[s] = (s + 1u < k_acc)
                             ? ct.plan->nodes[static_cast<size_t>(ct.accepted_rows[s + 1u])].token_id
                             : ct.next_anchor;
            mmeta[s] = SfTokenRowMeta{
                sl.slot_id,
                base_pos + static_cast<int32_t>(s),
                (s == 0u) ? -1 : static_cast<int32_t>(s - 1u),
                0, 0, 0u, 0u, 0x1u
            };
        }
        mtp_m = k_acc;
    } else if (sl.last_h8192.size() == kHcHiddenSize && sl.committed_len > 0) {
        // First prompt anchor or an in-place single-token verify.
        std::memcpy(h_mtp_in, sl.last_h8192.data(), kHcHiddenSize * sizeof(uint16_t));
        nxt_ids[0] = ct.next_anchor;
        mmeta[0]   = SfTokenRowMeta{sl.slot_id, sl.committed_len - 1, -1, 0, 0, 0u, 0u, 0x1u};
        mtp_m      = 1u;
    }
    return mtp_m;
}

bool SfRuntime::commit_and_draft_batch(
    const std::vector<SfSlotCommitTask>& commits,
    std::vector<SfSlotDraftProposal>* out_drafts,
    double* out_gpu_ms,
    std::string* out_err,
    bool queue_tail
) {
    return commit_and_draft_impl(commits, out_drafts, out_gpu_ms, out_err, queue_tail, nullptr);
}

bool SfRuntime::commit_and_draft_impl(
    const std::vector<SfSlotCommitTask>& commits, std::vector<SfSlotDraftProposal>* out_drafts,
    double* out_gpu_ms, std::string* out_err, bool queue_tail, const DraftPrefix* prefix
) {
    @autoreleasepool {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        if (out_drafts) out_drafts->assign(commits.size(), SfSlotDraftProposal{});
        if (commits.empty()) return true;
        pending_->touch_residency();

        auto& sc = ctx_.scratch();
        auto& sb = ctx_.state_buffers();
        const auto& pc = *pso_cache_;

        // Classify work needed across `commits`
        std::vector<size_t> state_commit_indices;
        std::vector<size_t> dflash_draft_indices;
        std::vector<size_t> mtp_draft_indices;
        bool any_qsa_branch_taken = false;

        for (size_t i = 0; i < commits.size(); ++i) {
            const auto& ct = commits[i];
            if (!ct.already_committed_in_verify && !ct.accepted_rows.empty()) {
                state_commit_indices.push_back(i);
                for (size_t s = 0; s < ct.accepted_rows.size(); ++s) {
                    if (ct.accepted_rows[s] != static_cast<int32_t>(s)) {
                        any_qsa_branch_taken = true;
                    }
                }
            }
            if (ct.run_drafter) {
                if ((ct.draft_mode == SF_SPEC_DFLASH2 || ct.draft_mode == SF_SPEC_DFLASH2_TREE) && weights_.dflash.loaded) {
                    dflash_draft_indices.push_back(i);
                } else if (ct.draft_mode == SF_SPEC_MTP && weights_.mtp.loaded) {
                    mtp_draft_indices.push_back(i);
                }
            }
        }

        // Fast zero-dispatch exit for pure `SF_SPEC_NONE` single-token decode!
        if (state_commit_indices.empty() && dflash_draft_indices.empty() && mtp_draft_indices.empty()) {
            return true;
        }

        // Prepare commit routing tables & compact accepted DFlash2 tap rows in unified memory
        const uint32_t num_commit_seqs = static_cast<uint32_t>(state_commit_indices.size());
        int32_t* cm_slots  = sc.commit_slot_ids.as<int32_t>();
        int32_t* cm_cnts   = sc.commit_counts.as<int32_t>();
        int32_t* cm_bpos   = sc.commit_base_pos.as<int32_t>();
        int32_t* cm_lrows  = sc.commit_local_rows.as<int32_t>();
        int32_t* cm_grows  = sc.commit_global_rows.as<int32_t>();

        uint32_t df_ctx_append_cnt = 0u;
        int32_t* df_cslots         = sc.dflash_ctx_slots.as<int32_t>();
        int32_t* df_cpos           = sc.dflash_ctx_pos.as<int32_t>();
        uint16_t* taps_compact_dst = sc.dflash_taps_compact.as<uint16_t>();
        const uint16_t* taps_src   = sc.dflash_taps.as<uint16_t>();

        for (uint32_t idx = 0; idx < num_commit_seqs; ++idx) {
            const auto& ct = commits[state_commit_indices[idx]];
            sf::state::SfSlotState& sl = *ct.slot;
            const uint32_t k_acc = static_cast<uint32_t>(ct.accepted_rows.size());

            cm_slots[idx] = sl.slot_id;
            cm_cnts[idx]  = static_cast<int32_t>(k_acc);
            cm_bpos[idx]  = sl.committed_len;

            const bool slot_uses_df = weights_.dflash.loaded &&
                                      (sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE);

            for (uint32_t s = 0; s < k_acc; ++s) {
                const int32_t loc_r  = ct.accepted_rows[s];
                const int32_t glob_r = static_cast<int32_t>(ct.batch_row_off) + loc_r;
                cm_lrows[idx * 64u + s] = loc_r;
                cm_grows[idx * 64u + s] = glob_r;

                if (slot_uses_df && df_ctx_append_cnt < sc.max_verify_m) {
                    df_cslots[df_ctx_append_cnt] = sl.slot_id;
                    df_cpos[df_ctx_append_cnt]   = sl.committed_len + static_cast<int32_t>(s);
                    std::memcpy(
                        taps_compact_dst + static_cast<size_t>(df_ctx_append_cnt) * kDFlashTapConcatDim,
                        taps_src         + static_cast<size_t>(glob_r) * kDFlashTapConcatDim,
                        kDFlashTapConcatDim * sizeof(uint16_t)
                    );
                    ++df_ctx_append_cnt;
                }
            }
        }

        id<MTLCommandBuffer> cb = prefix ? prefix->cb : ctx_.new_command_buffer();
        if (cb == nil) {
            if (out_err) *out_err = "Failed to allocate Commit/Draft CommandBuffer";
            return false;
        }
        for (const auto& ct : commits) {
            if (ct.anchor_cow.empty()) continue;
            const auto& sl = *ct.slot;
            ctx_.sync_slot_page_table(sl.slot_id, sl.page_table.data(), sl.page_table.size());
            if (!ctx_.encode_cow_kv_page_copies(cb, ct.anchor_cow)) {
                if (out_err) *out_err = "Failed to copy the MTP anchor page";
                return false;
            }
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            if (out_err) *out_err = "Failed to create Commit/Draft ComputeCommandEncoder";
            return false;
        }

        // --------------------------------------------------------------------
        // A. Commit Accepted Speculative Path (`GDN S` + `GDN conv` + `PLE conv` + `QSA branch KV` + `DFlash2 ctx`)
        // --------------------------------------------------------------------
        if (num_commit_seqs > 0u) {
            // The layer slabs are independent. Commit all 30 in one grid,
            // including packs that mix fused and separate input projections.
            static_assert(kNumLinearAttnLayers <= 31);
            uint32_t unfused = 0;
            for (int l = 0; l < kNumLayers; ++l) {
                const auto& lw = weights_.layers[static_cast<size_t>(l)];
                if (!lw.is_full_attn && !lw.gdn.fused_in_proj.valid())
                    unfused |= 1u << lw.gdn_ord;
            }
            SfGdnParams gp_cm{sc.max_verify_m, num_commit_seqs, 0u, 2u, kRmsNormEps,
                              kGdnFusedInDim, 64u, 0x80000000u | unfused};
            [enc setComputePipelineState:pc.gdn_commit];
            bind_buf(enc, sc.gdn_verify_k,       pc.dummy_buf, 0);
            bind_buf(enc, sc.gdn_verify_v,       pc.dummy_buf, 1);
            bind_buf(enc, sc.gdn_verify_g,       pc.dummy_buf, 2);
            bind_buf(enc, sc.gdn_verify_beta,    pc.dummy_buf, 3);
            bind_buf(enc, sc.gdn_verify_qkv,     pc.dummy_buf, 4);
            bind_buf(enc, sc.commit_slot_ids,    pc.dummy_buf, 5);
            bind_buf(enc, sc.commit_global_rows, pc.dummy_buf, 6);
            bind_buf(enc, sc.commit_counts,      pc.dummy_buf, 7);
            bind_buf(enc, sb.gdn_state,          pc.dummy_buf, 8);
            bind_buf(enc, sb.gdn_conv,           pc.dummy_buf, 9);
            [enc setBytes:&gp_cm length:sizeof(gp_cm) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(129, num_commit_seqs, kNumLinearAttnLayers)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2. Layer-1 `sf_ple_commit` (updates 9-token dilated conv ring along accepted global rows)
            for (uint32_t idx = 0; idx < num_commit_seqs; ++idx) {
                const uint32_t sid   = static_cast<uint32_t>(cm_slots[idx]);
                const uint32_t k_acc = static_cast<uint32_t>(cm_cnts[idx]);
                uint32_t commit_cfg[4] = {sid, k_acc, sc.max_verify_m, 0u};
                SfBufferSlice row_idx_slice = sc.commit_global_rows.subslice(uint64_t(idx) * 64ULL * sizeof(int32_t), 64ULL * sizeof(int32_t));
                [enc setComputePipelineState:pc.ple_commit];
                bind_buf(enc, sb.ple_conv,      pc.dummy_buf, 0);
                bind_buf(enc, sc.ple_tmp2_8192, pc.dummy_buf, 1);
                bind_buf(enc, row_idx_slice,    pc.dummy_buf, 2);
                [enc setBytes:commit_cfg length:sizeof(commit_cfg) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 3. 10-layer `sf_qsa_commit_tree` ONLY when a secondary branch (`loc_r != s`) won!
            if (any_qsa_branch_taken) {
                uint32_t pool_cfg_cm[4] = {sb.layout.qsa_layers, sb.layout.max_pages_per_slot, 64u, 0u};
                for (int l = 0; l < kNumLayers; ++l) {
                    const auto& lw = weights_.layers[static_cast<size_t>(l)];
                    if (!lw.is_full_attn) continue;
                    SfQsaParams qp{
                        num_commit_seqs,
                        static_cast<uint32_t>(lw.qsa_ord),
                        kKvPageTokens,
                        static_cast<uint32_t>(kQsaTopKBlocks),
                        kQsaAttnScale,
                        kQsaIdxScale,
                        kRopeTheta,
                        kRmsNormEps
                    };
                    [enc setComputePipelineState:pc.qsa_commit_tree];
                    bind_buf(enc, sc.commit_slot_ids,   pc.dummy_buf, 0);
                    bind_buf(enc, sc.commit_base_pos,   pc.dummy_buf, 1);
                    bind_buf(enc, sc.commit_local_rows, pc.dummy_buf, 2);
                    bind_buf(enc, sc.commit_counts,     pc.dummy_buf, 3);
                    bind_buf(enc, sb.page_table,        pc.dummy_buf, 4);
                    bind_buf(enc, lw.qsa.idx_k_norm.data, pc.dummy_buf, 5);
                    bind_buf(enc, sb.qsa_k,             pc.dummy_buf, 6);
                    bind_buf(enc, sb.qsa_v,             pc.dummy_buf, 7);
                    bind_buf(enc, sb.qsa_idx_raw,       pc.dummy_buf, 8);
                    bind_buf(enc, sb.qsa_idx_blk,       pc.dummy_buf, 9);
                    [enc setBytes:&qp length:sizeof(qp) atIndex:10];
                    [enc setBytes:pool_cfg_cm length:sizeof(pool_cfg_cm) atIndex:11];
                    [enc dispatchThreadgroups:MTLSizeMake(num_commit_seqs, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            // 4. Advance CPU `slot.committed_len`, `slot.ple_hist`, `slot.last_h8192` & append DFlash2 context!
            for (uint32_t idx = 0; idx < num_commit_seqs; ++idx) {
                const auto& ct = commits[state_commit_indices[idx]];
                sf::state::SfSlotState& sl = *ct.slot;
                const uint32_t k_acc = static_cast<uint32_t>(ct.accepted_rows.size());
                if (ct.plan) {
                    for (int32_t lr : ct.accepted_rows) {
                        sl.ple_hist.push(ct.plan->nodes[static_cast<size_t>(lr)].token_id);
                    }
                }
                const int32_t last_glob_r = static_cast<int32_t>(ct.batch_row_off) + ct.accepted_rows.back();
                sl.last_h8192.resize(kHcHiddenSize);
                std::memcpy(
                    sl.last_h8192.data(),
                    sc.H_main.as<uint16_t>() + static_cast<size_t>(last_glob_r) * kHcHiddenSize,
                    kHcHiddenSize * sizeof(uint16_t)
                );
                sl.committed_len += static_cast<int32_t>(k_acc);
                if (weights_.dflash.loaded &&
                    (sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE)) {
                    sb.dflash_ctx_len.as<int32_t>()[static_cast<size_t>(sl.slot_id)] = sl.committed_len;
                }
            }

            if (df_ctx_append_cnt > 0u) {
                encode_dflash_ctx_append_impl(
                    enc, pc, sc, sb, weights_.dflash,
                    sc.dflash_taps_compact, sc.dflash_ctx_slots, sc.dflash_ctx_pos, df_ctx_append_cnt
                );
            }
        }

        // --------------------------------------------------------------------
        // B. Both block sizes fit the 64 * 8 scratch allocation.
        const uint32_t B_df = static_cast<uint32_t>(dflash_draft_indices.size());
        const uint32_t L = B_df <= 2 && std::any_of(dflash_draft_indices.begin(),
            dflash_draft_indices.end(), [&](size_t i) { return commits[i].long_draft; }) ? 16u : 8u;
        const uint32_t D = L - 1;
        // Single-stream BF16 uses up to 15 x 32 x 32 scores. The standard
        // multi-slot buffers hold 448 x 16 x 16. Reuse the inactive logits
        // tail for two alternating pairs of 512-way reduction lists.
        constexpr uint64_t list_bytes = uint64_t((kVocabSize + 511) / 512) * 32 * 15 * sizeof(float);
        // The masked block-8 hybrid adds one MTP row to the draft projection.
        const uint64_t tail = uint64_t(L) * kVocabSize * sizeof(float);
        const bool single = commits.size() == 1 && !commits.front().multi_stream;
        const uint32_t K = single && pc.df_top32 && tail + 4 * list_bytes <= sc.logits_f32.nbytes ? 32u : 16u;
        static_assert(kMaxSlots * kDFlashDraftTokens * kDFlashCandidateTopK * kDFlashCandidateTopK
                      >= 15 * 32 * 32, "DFlash score arena too small");
        if (B_df > 0u) {
            int32_t* df_aslots = sc.dflash_act_slots.as<int32_t>();
            int32_t* df_alens  = sc.dflash_act_lens.as<int32_t>();
            int32_t* df_anch   = sc.dflash_anchors.as<int32_t>();
            int32_t* df_bids   = sc.dflash_blk_ids.as<int32_t>();

            for (uint32_t b = 0; b < B_df; ++b) {
                const auto& ct = commits[dflash_draft_indices[b]];
                df_aslots[b]   = ct.slot->slot_id;
                df_alens[b]    = ct.slot->committed_len;
                df_anch[b]     = ct.next_anchor;
                df_bids[b * L + 0u] = ct.next_anchor;
                for (uint32_t j = 1u; j < L; ++j) {
                    df_bids[b * L + j] = kTokDFlashMask;
                }
            }

            const uint32_t BL = B_df * L;
            const uint32_t draft_rows = B_df * D;
            constexpr float kDFlashAttnScale = 0.08838834764831845f;
            float eps = kRmsNormEps;

            auto* df_gr = sc.lm_gumbel_rows.as<SfLmGumbelRowHost>();
            for (uint32_t b = 0; b < B_df; ++b) {
                const auto& ct = commits[dflash_draft_indices[b]];
                const auto& sp = ct.slot->sample_params;
                const bool use_g = std::isfinite(sp.temperature) && sp.temperature > 0;
                const float inv_t = use_g ? (1.0f / sp.temperature) : 0.0f;
                const float cur_t = use_g ? sp.temperature : 0.0f;
                for (uint32_t p_idx = 0; p_idx < D; ++p_idx) {
                    df_gr[b * D + p_idx] = SfLmGumbelRowHost{
                        sp.seed,
                        static_cast<uint64_t>(ct.slot->committed_len + static_cast<int32_t>(p_idx)),
                        inv_t,
                        cur_t,
                        use_g ? 1u : 0u,
                        0u
                    };
                }
            }

            uint32_t mtp_rows = 0;
            int32_t mtp_pos = 0;
            bool blend = false;
            // Keep the masked block intact. Greedy and long drafts use MTP at
            // row zero. For sampled block-8 drafts, project an eighth row to
            // interpolate both root logits before applying the shared noise.
            if (K == 32u && B_df == 1u && weights_.mtp.loaded) {
                const auto& ct = commits[dflash_draft_indices[0]];
                auto& sl = *ct.slot;
                const int32_t rows = ct.already_committed_in_verify ? 1 : int32_t(ct.accepted_rows.size());
                if (rows > 0 && sl.hybrid_mtp_len >= 0 && sl.hybrid_mtp_len == sl.committed_len - rows &&
                    stage_mtp_rows(ct, sc) == static_cast<uint32_t>(rows)) {
                    blend = D == 7 && df_gr[0].flags != 0;
                    mtp_rows = rows;
                    mtp_pos = sl.committed_len - 1;
                    sl.hybrid_mtp_len = sl.committed_len;
                    df_gr[0].mtp_quarters = blend ? 3u : 4u;
                } else {
                    sl.hybrid_mtp_len = -1;
                }
            }

            auto root = sc.dflash_blk_norm.subslice(blend ? D * kHiddenSize * 2 : 0, kHiddenSize * 2);
            // The context append and MTP share proj_qkv. Wait until it has
            // completed before interleaving independent scratch allocations.
            const bool parallel = mtp_rows > 0 && mtp_rows <= 3 && L == 8;
            auto mtp_pc = pc;
            mtp_pc.single_bf16 = parallel;
            auto mtp_stage = [&](MtpStage stage) {
                encode_mtp_forward_impl(enc, mtp_pc, sc, sb, weights_, sc.mtp_commit_h, sc.next_token_ids,
                                        sc.row_meta, mtp_rows, mtp_pos, false, false, &root, stage);
            };

            // 1. Target `embed_tokens` lookup on `[anchor, MASK x (L-1)]` -> `dflash_blk_h [B*L, 2048]`
            encode_embed_lookup_impl(
                enc, pc, sc.dflash_blk_ids, weights_.embed_tokens, sc.dflash_blk_h,
                BL, static_cast<uint32_t>(kDFlashHiddenSize)
            );

            // 2. 5 `DFlash2DecoderLayer`s with `GroupedDynamicCausalConv` + Sliding-2048 GQA + SwiGLU
            for (int dl = 0; dl < kDFlashNumLayers; ++dl) {
                const auto& df = weights_.dflash.layers[static_cast<size_t>(dl)];
                SfDFlashParams dfp{
                    B_df,
                    L,
                    static_cast<uint32_t>(dl),
                    static_cast<uint32_t>(kDFlashCandidateTopK),
                    kDFlashAttnScale,
                    kRopeTheta,
                    kRmsNormEps,
                    0.0f
                };
                uint32_t norm_cfg[2] = {BL, 0u};

                // --- Attention Sublayer ---
                [enc setComputePipelineState:pc.dflash_rmsnorm];
                bind_buf(enc, sc.dflash_blk_h,    pc.dummy_buf, 0);
                bind_buf(enc, df.in_norm.data,    pc.dummy_buf, 1);
                bind_buf(enc, sc.dflash_blk_norm, pc.dummy_buf, 2);
                [enc setBytes:norm_cfg length:sizeof(norm_cfg) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(BL, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                encode_qmm_impl(enc, pc, sc.dflash_blk_norm, df.attn_conv_proj, sc.dflash_conv_dyn, BL);

                [enc setComputePipelineState:pc.dflash_conv_prep];
                bind_buf(enc, sc.dflash_blk_norm,    pc.dummy_buf, 0);
                bind_buf(enc, sc.dflash_conv_dyn,    pc.dummy_buf, 1);
                bind_buf(enc, df.attn_conv_base.data,pc.dummy_buf, 2);
                bind_buf(enc, sc.dflash_blk_prep,    pc.dummy_buf, 3);
                [enc setBytes:&dfp length:sizeof(dfp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((BL * 2048u + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Each pair has disjoint inputs and outputs. Order consecutive
                // pairs explicitly. Other batches keep the serial encoder.
                const bool pair = parallel && dl == kDFlashNumLayers - 1;
                if (pair) {
                    [enc endEncoding];
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    if (!enc) {
                        if (out_err) *out_err = "Cannot allocate hybrid draft encoder";
                        return false;
                    }
                    mtp_stage(MtpStage::Embed);
                }
                auto next_pair = [&](MtpStage stage) {
                    if (!pair) return;
                    buffer_barrier(enc);
                    mtp_stage(stage);
                };
                SfBufferSlice q_s, k_s, v_s;
                uint32_t qkv_stride = 0u;
                if (df.qkv_fused.valid()) {
                    encode_qmm_impl(enc, pc, sc.dflash_blk_prep, df.qkv_fused, sc.dflash_blk_qkv, BL);
                    qkv_stride = 2560u;
                    q_s = sc.dflash_blk_qkv;
                    k_s = sc.dflash_blk_qkv.subslice(2048ULL * 2ULL, sc.dflash_blk_qkv.nbytes - 2048ULL * 2ULL);
                    v_s = sc.dflash_blk_qkv.subslice(2304ULL * 2ULL, sc.dflash_blk_qkv.nbytes - 2304ULL * 2ULL);
                } else {
                    q_s = sc.dflash_blk_qkv.subslice(0ULL, uint64_t(BL) * 2048ULL * 2ULL);
                    k_s = sc.dflash_ctx_k_tmp;
                    v_s = sc.dflash_ctx_v_tmp;
                    encode_qmm_impl(enc, pc, sc.dflash_blk_prep, df.q_proj, q_s, BL);
                    encode_qmm_impl(enc, pc, sc.dflash_blk_prep, df.k_proj, k_s, BL);
                    encode_qmm_impl(enc, pc, sc.dflash_blk_prep, df.v_proj, v_s, BL);
                }

                next_pair(MtpStage::Normalize);
                [enc setComputePipelineState:pc.dflash_attn_blk8];
                bind_buf(enc, q_s,                 pc.dummy_buf, 0);
                bind_buf(enc, k_s,                 pc.dummy_buf, 1);
                bind_buf(enc, v_s,                 pc.dummy_buf, 2);
                bind_buf(enc, df.q_norm.data,      pc.dummy_buf, 3);
                bind_buf(enc, df.k_norm.data,      pc.dummy_buf, 4);
                bind_buf(enc, sb.dflash_ctx_k,     pc.dummy_buf, 5);
                bind_buf(enc, sb.dflash_ctx_v,     pc.dummy_buf, 6);
                bind_buf(enc, sc.dflash_act_slots, pc.dummy_buf, 7);
                bind_buf(enc, sc.dflash_act_lens,  pc.dummy_buf, 8);
                bind_buf(enc, sc.dflash_blk_norm,  pc.dummy_buf, 9);
                [enc setBytes:&dfp length:sizeof(dfp) atIndex:10];
                [enc setBytes:&qkv_stride length:sizeof(qkv_stride) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(16, L, B_df) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                next_pair(MtpStage::Project);
                encode_qmm_impl(enc, pc, sc.dflash_blk_norm, df.o_proj, sc.dflash_blk_sub, BL);

                next_pair(MtpStage::Combine);
                [enc setComputePipelineState:pc.dflash_conv_fin];
                bind_buf(enc, sc.dflash_blk_sub,     pc.dummy_buf, 0);
                bind_buf(enc, sc.dflash_conv_dyn,    pc.dummy_buf, 1);
                bind_buf(enc, df.attn_conv_base.data,pc.dummy_buf, 2);
                bind_buf(enc, sc.dflash_blk_h,       pc.dummy_buf, 3);
                bind_buf(enc, sc.dflash_blk_h,       pc.dummy_buf, 4);
                [enc setBytes:&dfp length:sizeof(dfp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((BL * 2048u + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // --- MLP Sublayer ---
                next_pair(MtpStage::AttentionIn);
                [enc setComputePipelineState:pc.dflash_rmsnorm];
                bind_buf(enc, sc.dflash_blk_h,    pc.dummy_buf, 0);
                bind_buf(enc, df.post_norm.data,  pc.dummy_buf, 1);
                bind_buf(enc, sc.dflash_blk_norm, pc.dummy_buf, 2);
                [enc setBytes:norm_cfg length:sizeof(norm_cfg) atIndex:3];
                [enc setBytes:&eps length:sizeof(eps) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(BL, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                next_pair(MtpStage::Attention);
                encode_qmm_impl(enc, pc, sc.dflash_blk_norm, df.mlp_conv_proj, sc.dflash_conv_dyn, BL);

                next_pair(MtpStage::AttentionOut);
                [enc setComputePipelineState:pc.dflash_conv_prep];
                bind_buf(enc, sc.dflash_blk_norm,   pc.dummy_buf, 0);
                bind_buf(enc, sc.dflash_conv_dyn,   pc.dummy_buf, 1);
                bind_buf(enc, df.mlp_conv_base.data,pc.dummy_buf, 2);
                bind_buf(enc, sc.dflash_blk_prep,   pc.dummy_buf, 3);
                [enc setBytes:&dfp length:sizeof(dfp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((BL * 2048u + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                next_pair(MtpStage::ExpertsIn);
                if (pc.df_gate8 && df.mlp_gate_up.valid() && df.mlp_gate_up.quant_bits == 16u && BL <= 16u) {
                    [enc setComputePipelineState:pc.df_gate8];
                    bind_buf(enc, sc.dflash_blk_prep, pc.dummy_buf, 0);
                    bind_buf(enc, df.mlp_gate_up.data, pc.dummy_buf, 1);
                    bind_buf(enc, sc.dflash_blk_mlp_mid, pc.dummy_buf, 2);
                    [enc dispatchThreadgroups:MTLSizeMake(1536, BL / 8, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    next_pair(MtpStage::Experts);
                } else {
                    SfBufferSlice gate_s, up_s;
                    uint32_t gu_stride = 0u;
                    if (df.mlp_gate_up.valid()) {
                        encode_qmm_impl(enc, pc, sc.dflash_blk_prep, df.mlp_gate_up, sc.dflash_blk_mlp_gu, BL);
                        gu_stride = 12288u;
                        gate_s = sc.dflash_blk_mlp_gu;
                        up_s   = sc.dflash_blk_mlp_gu.subslice(6144ULL * 2ULL, sc.dflash_blk_mlp_gu.nbytes - 6144ULL * 2ULL);
                    } else {
                        const uint64_t half_nb = uint64_t(BL) * 6144ULL * 2ULL;
                        gate_s = sc.dflash_blk_mlp_gu.subslice(0ULL, half_nb);
                        up_s   = sc.dflash_blk_mlp_gu.subslice(half_nb, half_nb);
                        encode_qmm_impl(enc, pc, sc.dflash_blk_prep, df.mlp_gate, gate_s, BL);
                        encode_qmm_impl(enc, pc, sc.dflash_blk_prep, df.mlp_up,   up_s,   BL);
                    }

                    next_pair(MtpStage::Experts);
                    uint32_t gu_cfg[2] = {BL, gu_stride};
                    [enc setComputePipelineState:pc.dflash_swiglu];
                    bind_buf(enc, gate_s,                pc.dummy_buf, 0);
                    bind_buf(enc, up_s,                  pc.dummy_buf, 1);
                    bind_buf(enc, sc.dflash_blk_mlp_mid, pc.dummy_buf, 2);
                    [enc setBytes:gu_cfg length:sizeof(gu_cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((BL * 6144u + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                next_pair(MtpStage::ExpertsOut);
                encode_qmm_impl(enc, pc, sc.dflash_blk_mlp_mid, df.mlp_down, sc.dflash_blk_sub, BL);

                if (pair) buffer_barrier(enc);
                [enc setComputePipelineState:pc.dflash_conv_fin];
                bind_buf(enc, sc.dflash_blk_sub,    pc.dummy_buf, 0);
                bind_buf(enc, sc.dflash_conv_dyn,   pc.dummy_buf, 1);
                bind_buf(enc, df.mlp_conv_base.data,pc.dummy_buf, 2);
                bind_buf(enc, sc.dflash_blk_h,      pc.dummy_buf, 3);
                bind_buf(enc, sc.dflash_blk_h,      pc.dummy_buf, 4);
                [enc setBytes:&dfp length:sizeof(dfp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((BL * 2048u + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (pair) {
                    [enc endEncoding];
                    enc = [cb computeCommandEncoder];
                    if (!enc) {
                        if (out_err) *out_err = "Cannot allocate draft head encoder";
                        return false;
                    }
                }
            }

            // 3. Normalize, select the best draft candidates and score transitions.
            uint32_t out_norm_cfg[2] = {draft_rows, D};
            [enc setComputePipelineState:pc.dflash_rmsnorm];
            bind_buf(enc, sc.dflash_blk_h,               pc.dummy_buf, 0);
            bind_buf(enc, weights_.dflash.final_norm.data,pc.dummy_buf, 1);
            bind_buf(enc, sc.dflash_blk_norm,            pc.dummy_buf, 2);
            [enc setBytes:out_norm_cfg length:sizeof(out_norm_cfg) atIndex:3];
            [enc setBytes:&eps length:sizeof(eps) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(draft_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Readout and the DFlash final norm both write dflash_blk_norm.
            if (mtp_rows) mtp_stage(parallel ? MtpStage::Readout : MtpStage::All);

            // Consecutive slots with equal vocabulary coverage share a projection.
            // The serial encoder permits reuse of logits after each extraction.
            const bool full_head = std::getenv("SF_DFLASH_FULL_HEAD") != nullptr;
            // Multi-slot draft batches retire synchronously. All participating
            // slots can share one mapping until this command completes.
            // Three sparse BF16 streams lost more on an extra verification
            // step than they saved on the shared head. Keep their prior ranges.
            const bool sparse_triple = B_df == 3 && is_full_bf16() &&
                std::any_of(dflash_draft_indices.begin(), dflash_draft_indices.end(), [&](auto i) {
                    return commits[i].slot->committed_len >= int32_t(kQsaDenseBypassMaxTokens);
                });
            const bool tiered = (single || B_df == 2 || (B_df == 3 && !sparse_triple)) &&
                !full_head && draft_vocab_.enabled() &&
                (draft_head_.quant_bits == 16u || (draft_head_.group_size == 64u &&
                    (draft_head_.quant_bits == 8u || draft_head_.quant_bits == 4u)));
            spec::DraftVocabulary::Selection selection{};
            SfBufferSlice mapping{};
            if (tiered) {
                const auto& sl = *commits[dflash_draft_indices.front()].slot;
                if (B_df > 1) {
                    std::array<spec::DraftVocabulary::History, 3> histories;
                    for (uint32_t b = 0; b < B_df; ++b) {
                        const auto& slot = *commits[dflash_draft_indices[b]].slot;
                        histories[b] = {slot.tokens, slot.emitted_count};
                    }
                    selection = draft_vocab_.project_multi({histories.data(), B_df}, draft_ids_.as<int32_t>());
                } else if (prefix) {
                    // The engine publishes token one after this call. Include
                    // it in the dynamic vocabulary without mutating the slot.
                    const auto n = std::min<size_t>(8191, sl.tokens.size());
                    std::vector<int32_t> history(sl.tokens.end() - n, sl.tokens.end());
                    history.push_back(commits.front().next_anchor);
                    selection = draft_vocab_.project(history, 1, draft_ids_.as<int32_t>());
                } else {
                    selection = draft_vocab_.project(sl.tokens, sl.emitted_count, draft_ids_.as<int32_t>());
                }
                mapping = draft_ids_.subslice(selection.offset * sizeof(int32_t), selection.count * sizeof(int32_t));
            }
            auto compact_slot = [&](uint32_t b) {
                return !full_head && !tiered && spec::draft_head_covers_recent(commits[dflash_draft_indices[b]].slot->tokens);
            };
            for (uint32_t b = 0; b < B_df;) {
                const bool compact = compact_slot(b);
                const uint32_t first_row = b * D;
                do { ++b; } while (b < B_df && compact_slot(b) == compact);
                const uint32_t count = b * D - first_row;
                const uint32_t scored = selection.count ? selection.count :
                    compact ? spec::kDraftHeadRows : uint32_t(kVocabSize);
                constexpr uint64_t bytes = kDFlashHiddenSize * 2;
                const auto input = sc.dflash_blk_norm.subslice(first_row * bytes, (count + blend) * bytes);
                auto project_range = [&](uint32_t first, uint32_t rows, uint32_t col) {
                    SfWeightTensor head = draft_head_;
                    head.shape[0] = rows;
                    for (auto* slice : {&head.data, &head.sb, &head.swizzled}) {
                        if (!slice->valid()) continue;
                        const uint64_t stride = slice->nbytes / kVocabSize;
                        *slice = slice->subslice(stride * first, stride * rows);
                    }
                    const uint64_t offset = uint64_t(col) * sizeof(float);
                    const auto out = sc.logits_f32.subslice(offset, sc.logits_f32.nbytes - offset);
                    encode_qmm_impl(enc, pc, input, head, out, count + blend, kQmmFlagOutF32, 0, scored);
                };
                if (selection.count) {
                    const uint32_t rows = count + blend;
                    SfQmmParams params{rows, kDFlashHiddenSize, scored, draft_head_.group_size,
                        draft_head_.quant_bits, kQmmFlagOutF32, kDFlashHiddenSize, scored};
                    const bool pair = params.quant_bits == 4u && (rows == 7 || rows == 8 || rows == 14 || rows == 15 || rows == 16);
                    [enc setComputePipelineState:pair ? pc.df_project_q4 : pc.df_project_ids];
                    bind_buf(enc, input, pc.dummy_buf, 0);
                    bind_buf(enc, draft_head_.data, pc.dummy_buf, 1);
                    bind_buf(enc, draft_head_.sb, pc.dummy_buf, 2);
                    bind_buf(enc, sc.logits_f32, pc.dummy_buf, 3);
                    [enc setBytes:&params length:sizeof(params) atIndex:4];
                    bind_buf(enc, mapping, pc.dummy_buf, 5);
                    const auto grid = pair ? MTLSizeMake((scored + 7u) / 8u, 1, 1)
                                           : MTLSizeMake((scored + 3u) / 4u, (rows + 7u) / 8u, 1);
                    [enc dispatchThreadgroups:grid
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (compact) {
                    project_range(0, spec::kDraftCommonRows, 0);
                    project_range(spec::kDraftTailStart, kVocabSize - spec::kDraftTailStart, spec::kDraftCommonRows);
                } else project_range(0, scored, 0);
                if (K == 32u) {
                    uint32_t n = scored;
                    for (uint32_t pass = 0; n > K; ++pass) {
                        const uint32_t blocks = (n + 511) / 512;
                        auto tmp = [&](uint32_t which) {
                            return sc.logits_f32.subslice(tail + which * list_bytes, list_bytes);
                        };
                        const uint32_t dst = 2 * (pass & 1u);
                        const uint32_t src = dst ^ 2u;
                        [enc setComputePipelineState:pc.df_top32];
                        bind_buf(enc, pass ? tmp(src) : sc.logits_f32, pc.dummy_buf, 0);
                        bind_buf(enc, pass ? tmp(src + 1) : pc.dummy_buf, pc.dummy_buf, 1);
                        bind_buf(enc, blocks == 1 ? sc.dflash_top16_logits : tmp(dst), pc.dummy_buf, 2);
                        bind_buf(enc, blocks == 1 ? sc.dflash_top16_ids : tmp(dst + 1), pc.dummy_buf, 3);
                        // Source 0 is a merge, 1 is raw logits, 2 includes the extra root.
                        const uint32_t source = pass ? 0u : (blend ? 2u : 1u);
                        const uint32_t cfg[4] = {n, source, compact ? spec::kDraftCommonRows : scored, kVocabSize};
                        [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(blocks, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        n = blocks * K;
                    }
                } else {
                    uint32_t topk_cfg[4] = {count, scored, compact ? spec::kDraftCommonRows : scored, kVocabSize};
                    [enc setComputePipelineState:pc.dflash_extract_top16];
                    bind_buf(enc, sc.logits_f32,          pc.dummy_buf, 0);
                    bind_buf(enc, sc.dflash_top16_ids.subslice(first_row * 64, count * 64),    pc.dummy_buf, 1);
                    bind_buf(enc, sc.dflash_top16_logits.subslice(first_row * 64, count * 64), pc.dummy_buf, 2);
                    [enc setBytes:topk_cfg length:sizeof(topk_cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
                }
            }
            if (selection.count) {
                [enc setComputePipelineState:pc.df_restore_ids];
                bind_buf(enc, sc.dflash_top16_ids, pc.dummy_buf, 0);
                bind_buf(enc, mapping, pc.dummy_buf, 1);
                [enc setBytes:&selection.count length:sizeof(selection.count) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(draft_rows * K, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
            encode_qmm_impl(enc, pc, sc.dflash_blk_norm, weights_.dflash.cand_hproj, sc.dflash_cand_hproj, draft_rows);
            [enc setComputePipelineState:K == 32u ? pc.df_edges32 : pc.dflash_cand_sel];
            bind_buf(enc, sc.dflash_top16_ids,             pc.dummy_buf, 0);
            bind_buf(enc, sc.dflash_top16_logits,          pc.dummy_buf, 1);
            bind_buf(enc, sc.dflash_cand_hproj,            pc.dummy_buf, 2);
            bind_buf(enc, sc.dflash_anchors,               pc.dummy_buf, 3);
            bind_buf(enc, weights_.dflash.cand_pred_cb.data,pc.dummy_buf, 4);
            bind_buf(enc, weights_.dflash.cand_succ_cb.data,pc.dummy_buf, 5);
            bind_buf(enc, sc.lm_gumbel_rows,               pc.dummy_buf, 6);
            bind_buf(enc, sc.dflash_sel_scores,            pc.dummy_buf, 7);
            [enc setBytes:&D length:sizeof(D) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(draft_rows, K, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        }

        [enc endEncoding];

        if (queue_tail && single && mtp_draft_indices.empty() && pc.m5) {
            pending_->launch(ctx_, cb, B_df ? D : 0u, K, commits[0].draft_mode == SF_SPEC_DFLASH2_TREE);
            return true;
        }
        double total_ms = 0.0;
        if (!ctx_.submit_and_wait(cb, &total_ms, out_err)) {
            return false;
        }

        if (out_drafts) {
            for (uint32_t b = 0; b < B_df; ++b) {
                const size_t i = dflash_draft_indices[b];
                read_proposal(sc, (*out_drafts)[i], b, D, K,
                              B_df <= 2 && commits[i].draft_mode == SF_SPEC_DFLASH2_TREE);
            }
        }

        // C. Embedded 1-Layer MTP Drafter (`SF_SPEC_MTP`)
        // --------------------------------------------------------------------
        for (size_t ci : mtp_draft_indices) {
            const auto& ct = commits[ci];
            sf::state::SfSlotState& sl = *ct.slot;
            ctx_.sync_slot_page_table(sl.slot_id, sl.page_table.data(), sl.page_table.size());

            const uint32_t mtp_m = stage_mtp_rows(ct, sc);
            if (mtp_m > 0u) {
                if (sl.hybrid_mtp_len != sl.committed_len - static_cast<int32_t>(mtp_m)) {
                    // Missing rows cannot be synthesized from the final hidden state.
                    sl.hybrid_mtp_len = -1;
                    continue;
                }
                id<MTLCommandBuffer> mcb = ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> menc = [mcb computeCommandEncoder];
                if (!menc) {
                    if (out_err) *out_err = "Cannot allocate MTP decode encoder";
                    return false;
                }
                encode_mtp_forward_impl(
                    menc, pc, sc, sb, weights_,
                    sc.mtp_commit_h, sc.next_token_ids, sc.row_meta,
                    mtp_m, sl.committed_len - 1,
                    /*is_prefill_chunk=*/false,
                    /*compute_last_row_greedy=*/true
                );
                [menc endEncoding];
                double m_ms = 0.0;
                if (!ctx_.submit_and_wait(mcb, &m_ms, out_err)) return false;
                total_ms += m_ms;
                sl.hybrid_mtp_len = sl.committed_len;

                if (out_drafts)
                    read_mtp_proposal(sc.greedy_out_ids.as<int32_t>()[0], (*out_drafts)[ci]);
            }
        }

        if (out_gpu_ms) *out_gpu_ms = total_ms;
        return true;
    }
}

bool SfRuntime::draft_for_slot(
    sf::state::SfSlotState& slot,
    int32_t anchor_token,
    uint32_t draft_mode,
    SfSlotDraftProposal* out_draft,
    double* out_gpu_ms,
    std::string* out_err
) {
    SfSlotCommitTask ct;
    ct.slot                        = &slot;
    ct.plan                        = nullptr;
    ct.batch_row_off               = 0u;
    ct.next_anchor                 = anchor_token;
    ct.already_committed_in_verify = true;
    ct.run_drafter                 = true;
    ct.draft_mode                  = draft_mode;

    std::vector<SfSlotCommitTask> one{ct};
    std::vector<SfSlotDraftProposal> drafts;
    if (!commit_and_draft_batch(one, &drafts, out_gpu_ms, out_err)) {
        return false;
    }
    if (out_draft && !drafts.empty()) {
        *out_draft = std::move(drafts[0]);
    }
    return true;
}

} // namespace sf
