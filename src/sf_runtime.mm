// ============================================================================
// src/sf_runtime.mm — Single-CommandBuffer 40-Layer Qwen4-35B-A3B + Layer-1 PLE
//                     + Zero-Sync MoE + Paged QSA + GatedDeltaNet + MTP +
//                     5-Layer DFlash2 Block Runtime Orchestrator
// ============================================================================

#include "sf_runtime.h"

#include <arm_neon.h>
#include <mach/mach.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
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

inline bool needs_filtered_sampling(const sf::spec::SampleParams& sp) noexcept {
    if (!std::isfinite(sp.temperature) || sp.temperature <= 0.0f) return false;
    return (sp.top_p > 0.0f && sp.top_p < 1.0f) ||
           (sp.top_k > 0 && sp.top_k < sf::kVocabSize);
}

// Race-free contiguous GDN 3-token short conv ring updater + high-M (`M > 16`)
// `simdgroup_matrix` epilogues for 4-stream Hyper-Connections & Shared Expert.
static const char* kRuntimeHelperMsl = R"MSL(
struct SfRtGdnConvCfg {
    uint slot_id;
    uint layer_ord;
    uint L;
    uint ld_qkv;
};

kernel void sf_rt_gdn_conv_contig(
    const device bfloat*   qkv_in        [[buffer(0)]],
    device bfloat*         gdn_conv_pool [[buffer(1)]],
    constant SfRtGdnConvCfg& cfg         [[buffer(2)]],
    uint                   tg_x          [[threadgroup_position_in_grid]],
    uint                   tid           [[thread_index_in_threadgroup]]
) {
    const uint c = tg_x * 256u + tid;
    if (c >= 8192u || cfg.L == 0u) return;

    const ulong cs_base = ((ulong(cfg.slot_id) * 30ul + ulong(cfg.layer_ord)) * 3ul) * 8192ul;
    const ulong ld      = (cfg.ld_qkv > 0u) ? ulong(cfg.ld_qkv) : 8192ul;

    bfloat new_cs[3];
    for (uint s = 0u; s < 3u; ++s) {
        const uint hist_idx = cfg.L + s;
        if (hist_idx < 3u) {
            new_cs[s] = gdn_conv_pool[cs_base + ulong(hist_idx) * 8192ul + ulong(c)];
        } else {
            const uint row = hist_idx - 3u;
            new_cs[s] = qkv_in[ulong(row) * ld + ulong(c)];
        }
    }
    gdn_conv_pool[cs_base + 0ul * 8192ul + ulong(c)] = new_cs[0];
    gdn_conv_pool[cs_base + 1ul * 8192ul + ulong(c)] = new_cs[1];
    gdn_conv_pool[cs_base + 2ul * 8192ul + ulong(c)] = new_cs[2];
}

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

// Register-Resident `K = 256` (`8` floats/lane, ZERO K-loop!) `W_up [8192, 256]` + `mix` (`M = 1..3`)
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
// feeds both the output and two projected rows. Only the stream sums need
// to cross a threadgroup barrier.
template <bool BF16>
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
    constexpr uint rows = 2;
    threadgroup float partials[4][rows];
    const uint first = group * rows;
    const bool down = first < 256u;
    const uint row = down ? first : first - 256u;
    device const uint* weights = (down ? w_down : w_inj) + row * (BF16 ? 4096u : 1024u);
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
            if (BF16) {
                const device bfloat4* w = reinterpret_cast<device const bfloat4*>(weights) + r * 2048u + i;
                acc[r] += dot(x, float4(w[0])) + dot(y, float4(w[1]));
                continue;
            }
            const uint q = weights[r * 1024u + (i >> 1)];
            const float2 sb = float2(scales[r * 128u + (i >> 4)]);
            const uint4 shift = uint4(0,4,8,12);
            const float4 qx = float4((uint4(q) >> shift) & 15u);
            const float4 qy = float4((uint4(q >> 16) >> shift) & 15u);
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
kernel void sf_hc_inject_down_split<true>(
    device const bfloat4*, device const bfloat4*, device const float*, device bfloat4*,
    device const bfloat4*, device bfloat4*, device const uint*, device const bfloat2*,
    device const uint*, device const bfloat2*, device bfloat*, device float*,
    constant SfRtHcFusedM1Params&, uint, uint, uint);
template [[host_name("sf_hc_inject_down_q4")]]
kernel void sf_hc_inject_down_split<false>(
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
    constant uint2&       shape         [[buffer(9)]],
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

    const uint tile_m = shape.y;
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
        indirect_args[4] = shape.x / ((tile_m == 8u) ? 64u : 128u);
        indirect_args[5] = n;
        indirect_args[6] = 1u;
    }
    for (uint i = tid; i < total; i += 256u) {
        const uint dst = atomic_fetch_add_explicit(&cursor[topk_ids[i]], 1u, memory_order_relaxed);
        slots[dst] = i;
    }
}

// UP shares gathered X between gate and value, writing SwiGLU directly in
// CSR order. DOWN reads contiguous CSR panels and restores slot order on
// store. 8/16 rows use register gathers. 32 rows share X across SIMD groups.
template<bool Up, bool Q4, uint Rows, bool LL12 = false, bool Shared = false>
SF_INLINE void sf_rt_moe_tile(
    device const bfloat* x,
    device const bfloat* bf,
    device const uint* sw,
    device const bfloat2* sb,
    device const uint* slots,
    device const float* weights,
    device bfloat* output,
    threadgroup bfloat* sm_x,
    uint4 tile, uint tile_x, uint sg, uint lane, uint tid, uint2 panel
) {
    constexpr uint K = Up ? 2048u : 512u;
    constexpr uint N = Up ? 1024u : 2048u;
    constexpr uint MB = Rows / 8u;
    constexpr uint NB = (Rows == 8u) ? 2u : 4u;
    constexpr uint Width = Up ? NB / 2u : NB;
    constexpr uint Groups = K / 64u;
    const uint column = (tile_x * 4u + sg) * Width * 8u;
    const uint row = sf_g15d_row(lane);
    const uint col = sf_g15d_col0(lane);
    const uint expert = tile.x;
    const uint base = tile.y;
    const uint count = tile.z;

    // Mask only the final store. Duplicate the last valid row for a tail.
    constexpr bool gather = Rows != 32u;
    const uint r = gather ? row : (tid >> 2);
    const uint k_lane = gather ? col : ((tid & 3u) * 8u);
    uint x_index[gather ? MB : 1u];
    #pragma unroll
    for (uint i = 0; i < (gather ? MB : 1u); ++i) {
        const uint csr = base + min(r + 8u * i, count - 1u);
        const uint input_row = Up && !Shared ? (slots[csr] >> 3u) : csr;
        x_index[i] = input_row * K + k_lane;
    }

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
        if (!gather) {
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(sm_x + r * 36u + k_lane);
            device const bfloat4* src = reinterpret_cast<device const bfloat4*>(x + x_index[0] + k0);
            dst[0] = src[0];
            dst[1] = src[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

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
                if (gather) {
                    const bfloat2 v = *reinterpret_cast<device const bfloat2*>(x + x_index[i] + k0 + s * 8u);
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
        if (!gather) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < MB; ++i) {
        const uint rel = i * 8u + row;
        if (rel < count) {
            const uint dst = Up || Shared ? (base + rel) : slots[base + rel];
            const float weight = Up || Shared ? 1.0f : weights[dst];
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

kernel void sf_rt_moe_up_ll12(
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
    sf_rt_moe_tile<true,false,8,true>(x, bf, sw, sb, slots, nullptr, out, sm_x, tile, tg.x, sg, lane, tid, uint2(0u, 512u));
}

kernel void sf_rt_moe_up_tiled16(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[1];
    const uint4 tile = tiles[tg.y];
    sf_rt_moe_tile<true,false,16>(x, bf, nullptr, nullptr, slots, nullptr, out, sm_x, tile, tg.x, sg, lane, tid, uint2(0u, 512u));
}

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

kernel void sf_rt_moe_down_ll12(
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
    sf_rt_moe_tile<false,false,8,true>(x, bf, sw, sb, slots, weights, out, sm_x, tile, tg.x, sg, lane, tid, panel);
}

kernel void sf_rt_moe_down_tiled16(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const uint4*   tiles      [[buffer(4)]],
    device const uint*    slots      [[buffer(6)]],
    device const float*   weights    [[buffer(7)]],
    device bfloat*        out        [[buffer(8)]],
    constant uint2&       panel      [[buffer(10)]],
    uint2                 tg         [[threadgroup_position_in_grid]],
    uint                  sg         [[simdgroup_index_in_threadgroup]],
    uint                  lane       [[thread_index_in_simdgroup]],
    uint                  tid        [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[1];
    const uint4 tile = tiles[tg.y];
    sf_rt_moe_tile<false,false,16>(x, bf, nullptr, nullptr, slots, weights, out, sm_x, tile, tg.x, sg, lane, tid, panel);
}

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

// Tile.w selects the shared expert. Its input/output use dense token
// order, and the combine kernel applies the sigmoid scale once.
template<bool Up, bool LL12>
kernel void sf_rt_moe_shared_tile(
    device const bfloat*  x          [[buffer(0)]],
    device const bfloat*  bf         [[buffer(1)]],
    device const bfloat2* sb         [[buffer(2)]],
    device const uint4*   tiles      [[buffer(3)]],
    device const uint*    slots      [[buffer(4)]],
    device const float*   weights    [[buffer(5)]],
    device bfloat*        out        [[buffer(6)]],
    device const bfloat*  sh_bf      [[buffer(7)]],
    device const bfloat2* sh_sb      [[buffer(8)]],
    device bfloat*        sh_mid     [[buffer(9)]],
    device bfloat*        sh_out     [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat sm_x[1];
    const uint4 tile = tiles[tg.y];
    const uint2 panel = uint2(0u, Up ? 512u : 2048u);
    if (tile.w) {
        sf_rt_moe_tile<Up, false, 8, LL12, true>(Up ? x : sh_mid, sh_bf, nullptr, sh_sb,
            slots, weights, Up ? sh_mid : sh_out, sm_x, tile, tg.x, sg, lane, tid, panel);
    } else {
        sf_rt_moe_tile<Up, false, 8, LL12>(x, bf, nullptr, sb, slots, weights, out,
            sm_x, tile, tg.x, sg, lane, tid, panel);
    }
}

template [[host_name("sf_rt_moe_up_shared_raw")]]
kernel void sf_rt_moe_shared_tile<true, false>(
    device const bfloat*, device const bfloat*, device const bfloat2*, device const uint4*,
    device const uint*, device const float*, device bfloat*, device const bfloat*,
    device const bfloat2*, device bfloat*, device bfloat*, uint2, uint, uint, uint);
template [[host_name("sf_rt_moe_up_shared_ll12")]]
kernel void sf_rt_moe_shared_tile<true, true>(
    device const bfloat*, device const bfloat*, device const bfloat2*, device const uint4*,
    device const uint*, device const float*, device bfloat*, device const bfloat*,
    device const bfloat2*, device bfloat*, device bfloat*, uint2, uint, uint, uint);
template [[host_name("sf_rt_moe_down_shared_raw")]]
kernel void sf_rt_moe_shared_tile<false, false>(
    device const bfloat*, device const bfloat*, device const bfloat2*, device const uint4*,
    device const uint*, device const float*, device bfloat*, device const bfloat*,
    device const bfloat2*, device bfloat*, device bfloat*, uint2, uint, uint, uint);
template [[host_name("sf_rt_moe_down_shared_ll12")]]
kernel void sf_rt_moe_shared_tile<false, true>(
    device const bfloat*, device const bfloat*, device const bfloat2*, device const uint4*,
    device const uint*, device const float*, device bfloat*, device const bfloat*,
    device const bfloat2*, device bfloat*, device bfloat*, uint2, uint, uint, uint);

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

// Fast In-SLC Argmax / Coupled Philox4x32 Gumbel-Max Reducer after `simdgroup_matrix` `lm_head` (`M >= 4`)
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

    SfBufferSlice dummy_buf;

    // `kernels/sf_qmm.metal` + runtime QMM PSOs
    PsoRef qmm_decode_gemv         = nil;
    PsoRef qmm_verify_splitk       = nil;
    PsoRef qmm_verify_wide         = nil;
    uint32_t direct_moe_rows       = 12u;
    bool   fast_bf16               = false;
    PsoRef ll12_gemv = nil, ll12_packed[3] = {}, lm_ll12[6] = {};
    PsoRef bf16_packed_prefill    = nil;
    PsoRef bf16_packed[6]          = {};
    bool   wide_verify             = false;
    PsoRef moe_down_parallel9      = nil;
    PsoRef qmm_router_2048         = nil;
    PsoRef qmm_rowmajor_m1        = nil;
    PsoRef qmm_rowmajor_q4_g64    = nil;
    PsoRef qmm_rowmajor           = nil;
    PsoRef ple_value_q4          = nil;
    PsoRef qmm_regdirect_64       = nil;
    PsoRef qmm_tiled_prefill_q4 = nil, qmm_tiled_prefill_bf16 = nil;
    PsoRef qmm_tiled_prefill      = nil;
    PsoRef embed_lookup_4s        = nil;
    PsoRef lm_head_logits         = nil;
    PsoRef lm_bf16[6] = {};
    PsoRef lm_greedy_stage1       = nil;
    PsoRef lm_gumbel_stage1       = nil;
    PsoRef lm_greedy_reduce       = nil;
    PsoRef lm_topk_reduce         = nil;
    PsoRef lm_greedy_topk         = nil;
    PsoRef lm_top16_stage1        = nil;
    PsoRef lm_top16_gumbel_stage1 = nil;
    PsoRef lm_top16_reduce        = nil;

    // `kernels/sf_hc_ple.metal` + runtime HC PSOs
    PsoRef hc_norm_8192           = nil;
    PsoRef hc_norm_down_m1        = nil;
    PsoRef hc_inject_norm_down_m1 = nil;
    PsoRef hc_inject_down_bf16   = nil;
    PsoRef hc_inject_down_q4     = nil;
    PsoRef hc_split_4x2 = nil;
    PsoRef hc_down_16 = nil;
    PsoRef hc_up_16 = nil;
    PsoRef hc_up_64 = nil;
    PsoRef hc_down_split   = nil;
    PsoRef hc_inject_norm = nil;
    PsoRef hc_mix8 = nil, hc_mix16 = nil, hc_mix24 = nil;
    PsoRef hc_down_silu_inj       = nil;
    PsoRef hc_up_m1_to_3          = nil;
    PsoRef hc_up_gate_mix         = nil;
    PsoRef hc_mix_and_inject      = nil;
    PsoRef hc_inject_add          = nil;
    PsoRef ple_gather             = nil;
    PsoRef ple_gate_norm          = nil;
    PsoRef ple_dilated_conv       = nil;
    PsoRef ple_commit             = nil;

    // `kernels/sf_moe.metal` + runtime MoE PSOs
    PsoRef moe_router_topk_only   = nil;
    PsoRef moe_ll12_up_select       = nil;
    PsoRef moe_ll12_down_parallel9  = nil;
    PsoRef moe_group_up_ll12        = nil;
    PsoRef moe_group_down_ll12      = nil;
    PsoRef rt_moe_up_ll12           = nil;
    PsoRef rt_moe_down_ll12         = nil;
    PsoRef small_route            = nil;
    PsoRef shared_up[2]           = {};
    PsoRef shared_down[2]         = {};
    PsoRef moe_group_small        = nil;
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
    PsoRef rt_moe_up_tiled16        = nil;
    PsoRef rt_moe_up_tiled32        = nil;
    PsoRef rt_moe_down_tiled8      = nil;
    PsoRef rt_moe_down_tiled16      = nil;
    PsoRef rt_moe_down_tiled32      = nil;
    PsoRef moe_router_topk          = nil;
    PsoRef moe_build_csr          = nil;
    PsoRef moe_up_swiglu          = nil;
    PsoRef moe_down_accum         = nil;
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
    PsoRef dflash_extract_top16 = nil;
    PsoRef rt_dflash_top16_s1   = nil;
    PsoRef rt_dflash_top16_s2   = nil;
    PsoRef df_top32 = nil, df_edges32 = nil;
    PsoRef dflash_cand_sel      = nil;
};

SfRuntime::SfRuntime() : pso_cache_(std::make_unique<PipelineCache>()) {}
SfRuntime::~SfRuntime() = default;

bool SfRuntime::init(
    const SfContextConfig& ctx_cfg,
    const std::string& model_path,
    const std::string& draft_model_path,
    bool quantize_drafter_q4,
    std::string* out_err
) {
    if (!ctx_.init(ctx_cfg, out_err)) {
        return false;
    }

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

    if (loader_.metal_buffer() != nil) {
        if (!ctx_.register_external_buffer(loader_.metal_buffer(), out_err)) return false;
    }
    if (loader_.draft_metal_buffer() != nil && loader_.draft_metal_buffer() != loader_.metal_buffer()) {
        if (!ctx_.register_external_buffer(loader_.draft_metal_buffer(), out_err)) return false;
    }

    if (!bind_all_weights(out_err)) {
        return false;
    }

    if (!compile_runtime_helper_kernels(out_err)) {
        return false;
    }

    if (!prepare_bf16_projections(out_err)) return false;
    ll12_verify_ = false;
    if (!prepare_bf16_lossless(out_err)) return false;
    draft_head_ = weights_.lm_head;
    draft_head_.ll12 = {};
    draft_head_.ll12_packed = {};
    draft_head_.packed_bf16 = {};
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
    [enc dispatchThreadgroups:MTLSizeMake(elements / 8 / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    return ctx_.submit_and_wait(cb, nullptr, out_err);
}

// Optional read-only 16-byte layout for the exact four-way verify reduction.
// Keep canonical storage for prefill, small GEMV and low-memory devices.
bool SfRuntime::prepare_bf16_projections(std::string* out_err) {
    if (!is_full_bf16() || weights_.lm_head.quant_bits != 16u) return true;
    std::vector<SfWeightTensor*> projections = {&weights_.lm_head};
    for (auto& l : weights_.layers) {
        projections.push_back(l.is_full_attn ? &l.qsa.fused_qkv_idx : &l.gdn.fused_in_proj);
        projections.push_back(l.is_full_attn ? &l.qsa.o_proj : &l.gdn.out_proj);
    }
    auto& mtp = weights_.mtp;
    if (mtp.loaded && mtp.layer.qsa.fused_qkv_idx.valid()) {
        projections.push_back(&mtp.fc_emb);
        projections.push_back(&mtp.fc_hid);
        projections.push_back(&mtp.layer.qsa.fused_qkv_idx);
        projections.push_back(&mtp.layer.qsa.o_proj);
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
        // For K=4096 the raw split-K layout is faster on M3 Ultra.
        dense(l.is_full_attn ? l.qsa.o_proj : l.gdn.out_proj, false);
    }
    auto& mtp = weights_.mtp;
    if (mtp.loaded) {
        dense(mtp.fc_emb, true);
        dense(mtp.fc_hid, true);
        dense(mtp.layer.qsa.fused_qkv_idx, true);
        dense(mtp.layer.qsa.o_proj, false);
    }
    if (!submit("sf_projection_pack12", "ll12_projections")) return false;

    // The transposed expert layout is profitable only on wider batches.
    // Allocate it last so a smaller machine can still use the direct path.
    for (bool wide : {false, true}) {
        jobs.clear();
        auto expert = [&](SfWeightTensor& w) {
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
            expert(l.moe.shared_gate_up);
            expert(l.moe.shared_down);
        }
        // Only the last MTP row consumes expert weights, even after a long accept.
        if (!wide && mtp.loaded) {
            expert(mtp.layer.moe.experts_gate_up);
            expert(mtp.layer.moe.experts_down);
            expert(mtp.layer.moe.shared_gate_up);
            expert(mtp.layer.moe.shared_down);
        }
        if (!submit("sf_pack_moe_ll12", wide ? "ll12_moe_wide" : "ll12_moe")) return false;
    }
    // Partial overlays are safe, but use the raw planner prior unless all
    // three allocations succeeded and the expert escape lists fit.
    ll12_verify_ = weights_.lm_head.ll12.valid() && weights_.lm_head.ll12_packed.valid();
    for (const auto& l : weights_.layers) {
        const auto& moe = l.moe;
        const auto& in = l.is_full_attn ? l.qsa.fused_qkv_idx : l.gdn.fused_in_proj;
        ll12_verify_ &= in.ll12.valid() && in.ll12_packed.valid() &&
            moe.experts_gate_up.ll12_moe.valid() && moe.experts_down.ll12_moe.valid() &&
            moe.shared_gate_up.ll12_moe.valid() && moe.shared_down.ll12_moe.valid() &&
            moe.experts_gate_up.ll12_moe_wide.valid() && moe.experts_down.ll12_moe_wide.valid() &&
            moe.shared_gate_up.ll12_moe_wide.valid() && moe.shared_down.ll12_moe_wide.valid();
    }
    return true;
}

bool SfRuntime::bind_all_weights(std::string* out_err) {
    using namespace sf::pack;

    auto req = [&](int32_t layer_idx, SfTensorRole role, const char* desc_label, bool* ok) -> SfWeightTensor {
        SfWeightTensor w = view_to_weight(loader_.get(layer_idx, role));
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
        return view_to_weight(loader_.get(layer_idx, role));
    };

    bool ok = true;

    weights_.embed_tokens  = req(-1, SF_ROLE_EMBED_TOKENS,      "embed_tokens",      &ok);
    weights_.final_hc.norm = req(-1, SF_ROLE_FINAL_HC_NORM,     "final_hc.norm",     &ok);
    weights_.final_hc.down = req(-1, SF_ROLE_FINAL_HC_MIX_DOWN, "final_hc.mix_down", &ok);
    weights_.final_hc.up   = req(-1, SF_ROLE_FINAL_HC_MIX_UP,   "final_hc.mix_up",   &ok);
    weights_.lm_head       = req(-1, SF_ROLE_LM_HEAD,           "lm_head",           &ok);

    // Layer-1 PLE
    weights_.ple.shard      = req(1, SF_ROLE_PLE_SHARD,      "ple.shard",      &ok);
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

    if (loader_.has_mtp()) {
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
    if (!ctx_.compile_kernels_dir(ctx_.config().kernels_dir, ctx_.config().binary_archive_path, out_err)) {
        return false;
    }
    if (!ctx_.compile_inline_msl("sf_runtime_helpers.metal", kRuntimeHelperMsl, /*prepend_sf_common=*/true, out_err)) {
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

    pc.fast_bf16 = is_full_bf16() && weights_.lm_head.quant_bits == 16u;
    // Share routed experts across rows once an 8-row MMA tile wins.
    // The raw and LL12 paths use the same split and accumulator order.
    if (pc.fast_bf16) {
        pc.direct_moe_rows = 4u;
        constexpr const char* names[] = {"sf_lm_bf16_1", "sf_lm_bf16_2", "sf_lm_bf16_3",
                                         "sf_lm_bf16_4", "sf_lm_bf16_8", "sf_lm_bf16_12"};
        for (unsigned i = 0; i < 6; ++i) pc.lm_bf16[i] = fetch(names[i], true);
        constexpr const char* ll12_names[] = {"sf_lm_ll12_1", "sf_lm_ll12_2", "sf_lm_ll12_3",
                                               "sf_lm_ll12_4", "sf_lm_ll12_8", "sf_lm_ll12_12"};
        for (unsigned i = 0; i < 6; ++i) pc.lm_ll12[i] = fetch(ll12_names[i], true);
        pc.ll12_gemv = fetch("sf_qmm_ll12_gemv", true);
        pc.ll12_packed[0] = fetch("sf_qmm_ll12_8", true);
        pc.ll12_packed[1] = fetch("sf_qmm_ll12_16", true);
        pc.ll12_packed[2] = fetch("sf_qmm_ll12_24", true);
        pc.bf16_packed_prefill = fetch("sf_qmm_packed_prefill", true);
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
    pc.qmm_rowmajor           = fetch("sf_qmm_rowmajor_gemv",         true);
    pc.ple_value_q4           = fetch("sf_rt_ple_value_q4",           true);
    pc.qmm_regdirect_64       = fetch("sf_qmm_g15d_regdirect",        true);
    pc.qmm_tiled_prefill_q4   = fetch("sf_qmm_tiled_prefill_q4", true);
    pc.qmm_tiled_prefill_bf16 = fetch("sf_qmm_tiled_prefill_bf16", true);
    pc.qmm_tiled_prefill      = fetch("sf_qmm_tiled_prefill",         true);
    pc.embed_lookup_4s        = fetch("sf_embed_lookup_4stream",      true);
    pc.lm_head_logits         = fetch("sf_lm_head_logits",            true);
    pc.lm_greedy_stage1       = fetch("sf_lm_head_greedy_stage1",     true);
    pc.lm_gumbel_stage1       = fetch("sf_lm_head_gumbel_stage1",     true);
    pc.lm_greedy_reduce       = fetch("sf_lm_head_greedy_reduce",     true);
    pc.lm_topk_reduce         = fetch("sf_lm_topk_reduce",            true);
    pc.lm_greedy_topk         = fetch("sf_lm_head_greedy_topk",       true);
    pc.lm_top16_stage1        = fetch("sf_lm_head_top16_stage1",      true);
    pc.lm_top16_gumbel_stage1 = fetch("sf_lm_head_top16_gumbel_stage1", true);
    pc.lm_top16_reduce        = fetch("sf_lm_head_top16_reduce",      true);

    pc.hc_norm_8192           = fetch("sf_hc_norm_8192",              true);
    pc.hc_norm_down_m1        = fetch("sf_rt_hc_norm_down_m1",        true);
    pc.hc_inject_norm_down_m1 = fetch("sf_rt_hc_inject_norm_down_m1", true);
    pc.hc_inject_down_bf16    = fetch("sf_hc_inject_down_bf16", true);
    pc.hc_inject_down_q4      = fetch("sf_hc_inject_down_q4", true);
    if (pc.fast_bf16) {
        pc.hc_split_4x2 = fetch("sf_hc_split_4x2", true);
        pc.hc_down_16 = fetch("sf_hc_down_16", true);
        pc.hc_up_16 = fetch("sf_hc_up_16", true);
        pc.hc_up_64 = fetch("sf_hc_up_64", true);
    }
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

    pc.moe_router_topk_only   = fetch("sf_moe_router_topk_only",      true);
    pc.moe_ll12_up_select       = fetch("sf_moe_ll12_up_select", true);
    pc.moe_ll12_down_parallel9  = fetch("sf_moe_ll12_down_parallel9", true);
    pc.moe_group_up_ll12        = fetch("sf_moe_group_up_ll12", true);
    pc.moe_group_down_ll12      = fetch("sf_moe_group_down_ll12", true);
    pc.rt_moe_up_ll12           = fetch("sf_rt_moe_up_ll12", true);
    pc.rt_moe_down_ll12         = fetch("sf_rt_moe_down_ll12", true);
    pc.moe_group_small        = fetch("sf_moe_group_small", true);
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
    pc.rt_moe_up_tiled16        = fetch("sf_rt_moe_up_tiled16",         true);
    pc.rt_moe_up_tiled32        = fetch("sf_rt_moe_up_tiled32",         true);
    pc.rt_moe_down_tiled8      = fetch("sf_rt_moe_down_tiled8",       true);
    pc.rt_moe_down_tiled16      = fetch("sf_rt_moe_down_tiled16",       true);
    pc.rt_moe_down_tiled32      = fetch("sf_rt_moe_down_tiled32",       true);
    pc.small_route = fetch("sf_moe_tile_small", true);
    pc.shared_up[0] = fetch("sf_rt_moe_up_shared_raw", true);
    pc.shared_up[1] = fetch("sf_rt_moe_up_shared_ll12", true);
    pc.shared_down[0] = fetch("sf_rt_moe_down_shared_raw", true);
    pc.shared_down[1] = fetch("sf_rt_moe_down_shared_ll12", true);
    pc.moe_router_topk          = fetch("sf_moe_router_topk_softmax",   true);
    pc.moe_build_csr            = fetch("sf_moe_build_csr",             true);
    pc.moe_up_swiglu            = fetch("sf_rt_moe_up_swiglu_exact",    true);
    pc.moe_down_accum           = fetch("sf_rt_moe_down_accum_exact",   true);
    pc.moe_sh_up_swiglu       = fetch("sf_rt_sh_up_fast",             true);
    pc.moe_sh_down_m1_to_3    = fetch("sf_rt_sh_down_m1_to_3",        true);
    pc.moe_shared_expert      = fetch("sf_rt_sh_down_fast",           true);

    pc.gdn_prep               = fetch("sf_gdn_prep",                true);
    pc.gdn_decode_inplace     = fetch("sf_gdn_decode_inplace",     true);
    pc.gdn_verify_step        = fetch("sf_gdn_verify_step",         true);
    pc.rt_gdn_verify_fast     = fetch("sf_rt_gdn_verify_fast",      true);
    pc.gdn_commit             = fetch("sf_gdn_commit",              true);
    pc.gdn_prefill_chunk      = fetch("sf_gdn_prefill_chunk",       true);
    pc.gdn_verify_paths       = fetch("sf_gdn_verify_paths",        true);
    pc.gdn_verify_chains      = fetch("sf_gdn_verify_chains",       true);
    pc.gdn_prefill_norm       = fetch("sf_gdn_prefill_norm",        true);
    pc.rt_gdn_conv_contig     = fetch("sf_rt_gdn_conv_contig",      true);
    pc.rt_hc_down_epilogue    = fetch("sf_rt_hc_down_epilogue",     true);
    pc.rt_hc_up_epilogue      = fetch("sf_rt_hc_up_epilogue",       true);
    pc.rt_sh_swiglu_scale     = fetch("sf_rt_shared_swiglu_scale",  true);
    pc.rt_sh_routed_combine   = fetch("sf_rt_shared_routed_combine",true);
    pc.rt_zero_slot_state     = fetch("sf_rt_zero_slot_state",      true);
    pc.rt_logits_argmax_gumbel = fetch("sf_rt_logits_argmax_gumbel",true);

    pc.qsa_prep_kv_idx      = fetch("sf_qsa_prep_kv_idx",         true);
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
    pc.dflash_extract_top16 = fetch("sf_dflash_extract_top16",    weights_.dflash.loaded);
    pc.rt_dflash_top16_s1   = fetch("sf_rt_dflash_top16_s1",      weights_.dflash.loaded);
    pc.rt_dflash_top16_s2   = fetch("sf_rt_dflash_top16_s2",      weights_.dflash.loaded);
    if (weights_.dflash.loaded && is_full_bf16() && weights_.lm_head.quant_bits == 16u) {
        pc.df_top32 = fetch("sf_df_top32", true);
        pc.df_edges32 = fetch("sf_df_edges32", true);
    }
    pc.dflash_cand_sel      = fetch("sf_df_edges",              weights_.dflash.loaded);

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
        snap->gdn_state.resize(gdn_elems * sizeof(uint16_t));
        uint16_t* snap_bf16 = reinterpret_cast<uint16_t*>(snap->gdn_state.data());
        neon_f32_to_bf16(gdn_src, snap_bf16, gdn_elems);
        // Quantize active slot GDN state to the exact checkpointed BF16 lattice so cold
        // post-checkpoint decode and warm Radix checkpoint restore are 100.000% bit-identical!
        neon_bf16_to_f32(snap_bf16, gdn_src, gdn_elems);
    } else {
        snap->gdn_state.resize(gdn_elems * sizeof(float));
        std::memcpy(snap->gdn_state.data(), gdn_src, gdn_elems * sizeof(float));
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

void SfRuntime::restore_recurrent_snapshot(
    sf::state::SfSlotState& slot,
    const std::shared_ptr<const sf::state::SfRecurrentSnapshot>& snap,
    Restore portion
) {
    if (!snap) return;
    auto& sb        = ctx_.state_buffers();
    const auto& lay = sb.layout;
    if (slot.slot_id < 0 || static_cast<uint32_t>(slot.slot_id) >= lay.max_slots) return;

    const size_t sid = static_cast<size_t>(slot.slot_id);
    if (portion != Restore::Draft) {
        ctx_.clear_slot_zero_pending(slot.slot_id);
        slot.ple_hist    = snap->ple_hist;
        const size_t gdn_elems = static_cast<size_t>(lay.gdn_state_f32_bytes_per_slot() / sizeof(float));
        float* gdn_dst = reinterpret_cast<float*>(
            sb.gdn_state.as<uint8_t>() + sid * lay.gdn_state_f32_bytes_per_slot()
        );
        if (snap->gdn_is_bf16 && snap->gdn_state.size() == gdn_elems * sizeof(uint16_t)) {
            neon_bf16_to_f32(reinterpret_cast<const uint16_t*>(snap->gdn_state.data()), gdn_dst, gdn_elems);
        } else if (!snap->gdn_is_bf16 && snap->gdn_state.size() == gdn_elems * sizeof(float)) {
            std::memcpy(gdn_dst, snap->gdn_state.data(), gdn_elems * sizeof(float));
        }

        if (snap->gdn_conv.size() * sizeof(uint16_t) == lay.gdn_conv_bytes_per_slot()) {
            std::memcpy(
                sb.gdn_conv.as<uint8_t>() + sid * lay.gdn_conv_bytes_per_slot(),
                snap->gdn_conv.data(),
                static_cast<size_t>(lay.gdn_conv_bytes_per_slot())
            );
        }
        if (snap->ple_conv.size() * sizeof(uint16_t) == lay.ple_conv_bytes_per_slot()) {
            std::memcpy(
                sb.ple_conv.as<uint8_t>() + sid * lay.ple_conv_bytes_per_slot(),
                snap->ple_conv.data(),
                static_cast<size_t>(lay.ple_conv_bytes_per_slot())
            );
        }
    }
    if (portion == Restore::Target) return;

    slot.dflash_valid_from = snap->ctx_len == snap->seq_len
        ? std::max(0, snap->seq_len - kDFlashMaxContextRing) : snap->seq_len;
    slot.last_h8192  = snap->last_h8192;
    slot.hybrid_mtp_len = slot.hybrid_mtp_len >= 0 && snap->hybrid_mtp_ready ? snap->seq_len - 1 : -1;

    if (weights_.dflash.loaded) {
        if (snap->ctx_len > 0) {
            const auto& sc = *snap;
            sb.dflash_ctx_len.as<int32_t>()[sid] = sc.ctx_len;
            const size_t row_kv_u16   = static_cast<size_t>(kDFlashNumKvHeads) * kDFlashHeadDim;
            const size_t layer_kv_u16 = static_cast<size_t>(kDFlashSlidingWindow) * row_kv_u16;
            const size_t slot_kv_u16  = static_cast<size_t>(kDFlashNumLayers) * layer_kv_u16;
            const size_t save_layer   = static_cast<size_t>(sc.ring_rows_saved) * row_kv_u16;
            if (sc.ring_rows_saved > 0u && sc.ctx_k.size() == static_cast<size_t>(kDFlashNumLayers) * save_layer) {
                uint16_t* k_slot = sb.dflash_ctx_k.as<uint16_t>() + sid * slot_kv_u16;
                uint16_t* v_slot = sb.dflash_ctx_v.as<uint16_t>() + sid * slot_kv_u16;
                for (int dl = 0; dl < kDFlashNumLayers; ++dl) {
                    std::memcpy(k_slot + static_cast<size_t>(dl) * layer_kv_u16,
                                sc.ctx_k.data() + static_cast<size_t>(dl) * save_layer,
                                save_layer * sizeof(uint16_t));
                    std::memcpy(v_slot + static_cast<size_t>(dl) * layer_kv_u16,
                                sc.ctx_v.data() + static_cast<size_t>(dl) * save_layer,
                                save_layer * sizeof(uint16_t));
                }
            }
        } else {
            sb.dflash_ctx_len.as<int32_t>()[sid] = 0;
        }
    }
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

    // Above the split-K crossover, reuse the same packed weights in a
    // single K pass. The canonical tiled kernel covers unaligned shapes
    // and devices without the optional packed projection buffers.
    if (pc.fast_bf16 && M > 1024u && w.packed_bf16.valid() && N % 64u == 0u && p.ld_x % 8u == 0u) {
        [enc setComputePipelineState:pc.bf16_packed_prefill];
        bind_buf(enc, x_slice, pc.dummy_buf, 0);
        bind_buf(enc, w.packed_bf16, pc.dummy_buf, 1);
        bind_buf(enc, y_slice, pc.dummy_buf, 3);
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(N / 64u, (M + 31u) / 32u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    // Keep a single K reduction for short prompt output projections.
    // Splitting those changed downstream acceptance on short requests.
    const bool short_output = !pc.wide_verify && K == 4096u && M > 16u && M <= 256u;
    if (pc.fast_bf16 && !short_output && w.packed_bf16.valid() &&
        M >= 5u && M <= (pc.wide_verify ? 48u : 1024u)) {
        // Adjacent stripes write disjoint rows. Keep the short tail on its
        // smallest packed kernel, including LL12 when the overlay is present.
        constexpr uint32_t stripe = 48u;
        for (uint32_t first = 0; first < M; first += stripe) {
            p.M = std::min(M - first, stripe);
            const unsigned index = (p.M - 1u) / 8u;
            const bool ll12 = p.M <= 24u && w.ll12_packed.valid();
            [enc setComputePipelineState:ll12 ? pc.ll12_packed[index] : pc.bf16_packed[index]];
            if (ll12) bind_buf(enc, w.ll12_packed, pc.dummy_buf, 2);
            const uint64_t xoff = uint64_t(first) * p.ld_x * sizeof(uint16_t);
            const uint64_t yoff = uint64_t(first) * p.ld_y * ((flags & kQmmFlagOutF32) ? sizeof(float) : sizeof(uint16_t));
            bind_buf(enc, x_slice.subslice(xoff, x_slice.nbytes - xoff), pc.dummy_buf, 0);
            bind_buf(enc, w.packed_bf16, pc.dummy_buf, 1);
            bind_buf(enc, y_slice.subslice(yoff, y_slice.nbytes - yoff), pc.dummy_buf, 3);
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(N / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        return;
    }

    // The g15d kernel consumes swizzled Q4/Q8 and canonical BF16. Small
    // projections (HC injection and the shared gate) have no swizzled tiles.
    const bool can_mma = (K % 32u) == 0u && (N % 8u) == 0u;
    // 64x64 tiles underfill the device when projecting down to 256 columns.
    const bool narrow = N == 256u && (M <= 768u || (K == 8192u && w.quant_bits == 4u));
    // BF16 prefill benefits from sharing both operands in a 64x64 tile
    // above the packed split-K crossover, even for medium prompts.
    const bool tiled_bf16 = pc.fast_bf16 && w.quant_bits == 16u && M > 48u;
    const bool use_regdirect = !tiled_bf16 && M > kQmmRowMajorMaxDecodeM && (M <= kQmmRegDirectMaxM || narrow) &&
                               can_mma && (w.has_swizzle() || w.quant_bits == 16u);
    const bool aligned = (p.ld_x % 8u) == 0u;
    const bool q4 = w.quant_bits == 4u && w.group_size == 64u;
    // Q4 packs have Q8 routers. Retain the FP32 affine router on wider
    // verification batches. BF16 routers use split-K above 16 rows.
    const bool wide = pc.wide_verify && M > 16u && M <= 48u;
    const bool router = (M <= 16u || (wide && w.quant_bits == 8u)) &&
        K == 2048u && N <= 512u && aligned &&
        (w.quant_bits == 16u || (w.quant_bits == 8u && (w.group_size == 64u || w.group_size == 128u)));
    const bool split_k = (M >= 5u || (M == 4u && K == 256u)) && (M <= 16u || wide) && aligned && can_mma &&
        (w.quant_bits == 16u || (q4 && K % 64u == 0u && w.has_swizzle()));
    MTLSize grid;
    const bool ll12 = w.ll12.valid() && M <= 4u;
    if (router) {
        [enc setComputePipelineState:pc.qmm_router_2048];
        grid = MTLSizeMake(N, M, 1);
    } else if (M <= 4u && aligned && K % 512u == 0u && N % 4u == 0u &&
               ((q4 && M <= 2u) || w.quant_bits == 16u)) {
        [enc setComputePipelineState:ll12 ? pc.ll12_gemv : pc.qmm_decode_gemv];
        grid = MTLSizeMake(N / 4u, 1, 1);
    } else if (split_k) {
        [enc setComputePipelineState:wide ? pc.qmm_verify_wide : pc.qmm_verify_splitk];
        grid = MTLSizeMake(N / 8u, 1, 1);
    } else if (M == 1u && p.ld_x == K) {
        [enc setComputePipelineState:pc.qmm_rowmajor_m1];
        grid = MTLSizeMake((N + 7u) / 8u, 1, 1);
    } else if (!use_regdirect && (M > kQmmRegDirectMaxM || tiled_bf16) && N >= 16u && (K % 32u) == 0u) {
        [enc setComputePipelineState:q4 ? pc.qmm_tiled_prefill_q4 :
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
template <typename PC>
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
    bool fuse_prev = false
) {
    SfHcParams hp{M, has_inject ? 1u : 0u, kRmsNormEps, capture_slot};
    SfHcWeightMetaHost wm{
        hc_w.down.quant_bits,
        hc_w.down.group_size,
        hc_w.up.quant_bits,
        hc_w.up.group_size
    };

    const bool split_down = ((wm.down_bits == 4u && wm.down_gs == 64u) || wm.down_bits == 16u) &&
                            M <= kQmmRegDirectMaxM;
    const bool bf16_down = pc.fast_bf16 && wm.down_bits == 16u &&
                           (!has_inject || hc_w.inj.quant_bits == 16u);
    const bool tiled_down = !split_down && M >= 48u;
    if (M == 1u) {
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
        [enc dispatchThreadgroups:MTLSizeMake(has_inject ? 33u : 32u, 1, 1)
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

        if (tiled_down && bf16_down) {
            // Narrow output grids need more SIMD groups to keep the GPU busy.
            // The injection gates occupy disjoint groups at the end of the grid.
            const uint32_t tiles = 16u * ((M + 15u) / 16u);
            const uint32_t gates = has_inject ? M * 4u : 0u;
            [enc setComputePipelineState:pc.hc_down_16];
            bind_buf(enc, sc.H_alt,       pc.dummy_buf, 0);
            bind_buf(enc, hc_w.down.data, pc.dummy_buf, 1);
            bind_buf(enc, hc_w.inj.data,  pc.dummy_buf, 2);
            bind_buf(enc, sc.attn_mid,    pc.dummy_buf, 3);
            bind_buf(enc, inj_out,        pc.dummy_buf, 4);
            [enc setBytes:&hp length:sizeof(hp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(tiles + gates, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (tiled_down) {
            // High-M (`M = 48..4096`) `simdgroup_matrix` QMM path for both `W_down` & `W_up`!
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
            const bool bf16_split = split_down && bf16_down && M >= 5u;
            if (bf16_split) {
                [enc setComputePipelineState:pc.hc_split_4x2];
            } else {
                [enc setComputePipelineState:split_down ? pc.hc_down_split : pc.hc_down_silu_inj];
            }
            bind_buf(enc, sc.H_alt,          pc.dummy_buf, 0);
            bind_buf(enc, hc_w.down.data,    pc.dummy_buf, 1);
            bind_buf(enc, hc_w.down.sb,      pc.dummy_buf, 2);
            bind_buf(enc, hc_w.inj.data,     pc.dummy_buf, 3);
            bind_buf(enc, hc_w.inj.sb,       pc.dummy_buf, 4);
            bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 5);
            bind_buf(enc, inj_out,           pc.dummy_buf, 6);
            [enc setBytes:&hp length:sizeof(hp) atIndex:7];
            [enc setBytes:&wm length:sizeof(wm) atIndex:8];
            const uint32_t rows = split_down ? 4u : 8u;
            const uint32_t cols = bf16_split ? 2u : (split_down ? 1u : 4u);
            const MTLSize grid = MTLSizeMake((has_inject ? 260u : 256u) / cols, (M + rows - 1u) / rows, 1);
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    buffer_barrier(enc);
    // Wide verification uses the same four-way K reduction as mix24.
    // A second independent row tile covers the remaining rows.
    if (fuse_hc && M >= 4u && M <= (pc.wide_verify ? 48u : 24u)) {
        const uint32_t threads = M > 16u ? 512u : 128u;
        [enc setComputePipelineState:M <= 8u ? pc.hc_mix8 : (M <= 16u ? pc.hc_mix16 : pc.hc_mix24)];
        bind_buf(enc, sc.H_alt, pc.dummy_buf, 0);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 1);
        bind_buf(enc, hc_w.up.data, pc.dummy_buf, 2);
        bind_buf(enc, mixed_out, pc.dummy_buf, 4);
        bind_buf(enc, sc.dflash_taps, pc.dummy_buf, 5);
        [enc setBytes:&hp length:sizeof(hp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(256, M > 24u ? 2 : 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    } else if (M <= 3u) {
        [enc setComputePipelineState:pc.hc_up_m1_to_3];
        bind_buf(enc, sc.H_alt,          pc.dummy_buf, 0);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 1);
        bind_buf(enc, hc_w.up.data,      pc.dummy_buf, 2);
        bind_buf(enc, hc_w.up.sb,        pc.dummy_buf, 3);
        bind_buf(enc, mixed_out,         pc.dummy_buf, 4);
        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        [enc setBytes:&wm length:sizeof(wm) atIndex:6];
        bind_buf(enc, sc.dflash_taps,    pc.dummy_buf, 7);
        [enc dispatchThreadgroups:MTLSizeMake(256, M, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (pc.fast_bf16 && wm.up_bits == 16u && M >= 25u && !(pc.wide_verify && M <= 48u)) {
        const bool shared = M >= 2048u;
        const uint32_t tiles = shared ? 128u * ((M + 63u) / 64u) : 256u * ((M + 15u) / 16u);
        [enc setComputePipelineState:shared ? pc.hc_up_64 : pc.hc_up_16];
        bind_buf(enc, tiled_down ? sc.attn_mid : sc.hc_lowrank_tmp, pc.dummy_buf, 0);
        bind_buf(enc, hc_w.up.data,   pc.dummy_buf, 1);
        bind_buf(enc, sc.H_alt,       pc.dummy_buf, 2);
        bind_buf(enc, mixed_out,      pc.dummy_buf, 3);
        bind_buf(enc, sc.dflash_taps, pc.dummy_buf, 4);
        [enc setBytes:&hp length:sizeof(hp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(tiles, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(shared ? 128 : 32, 1, 1)];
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

    const bool split_streams = (wm.down_bits == 4u && wm.down_gs == 64u) || wm.down_bits == 16u;
    [enc setComputePipelineState:wm.down_bits == 16u ? pc.hc_inject_down_bf16 :
        (split_streams ? pc.hc_inject_down_q4 : pc.hc_inject_norm_down_m1)];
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
    const uint32_t groups = split_streams ? (next_has_inject ? 130u : 128u) : (next_has_inject ? 33u : 32u);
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
    SfPleParams pp{M, (ple_w.shard.quant_bits == 4u) ? 1u : 0u, kRmsNormEps, pad0};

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
    encode_qmm_impl(enc, pc, sc.x_mixed, ple_w.key_proj, sc.ple_tmp_8192, M);
    const auto& value = ple_w.val_proj;
    if (M > kQmmRowMajorMaxDecodeM && M <= kQmmRegDirectMaxM && value.has_swizzle() &&
        value.quant_bits == 4u && value.group_size == 64u) {
        SfQmmParams vp{M, kHiddenSize, kHiddenSize, 64u, 4u, 0u, kHiddenSize, kHiddenSize};
        [enc setComputePipelineState:pc.ple_value_q4];
        bind_buf(enc, sc.x_mixed,     pc.dummy_buf, 0);
        bind_buf(enc, value.swizzled, pc.dummy_buf, 1);
        bind_buf(enc, value.sb,       pc.dummy_buf, 2);
        bind_buf(enc, sc.branch_out,  pc.dummy_buf, 3);
        [enc setBytes:&vp length:sizeof(vp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(kHiddenSize / 64u, (M + 15u) / 16u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        encode_qmm_impl(enc, pc, sc.x_mixed, value, sc.branch_out, M);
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
    bool verify_chains = false,
    bool verify_paths = false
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

    if (is_prefill_chunk) {
        SfRtGdnConvCfgHost ccfg{
            static_cast<uint32_t>(prefill_slot_id),
            static_cast<uint32_t>(gdn_ord),
            M,
            ld_qkv
        };
        [enc setComputePipelineState:pc.rt_gdn_conv_contig];
        bind_buf(enc, qkv_s,       pc.dummy_buf, 0);
        bind_buf(enc, sb.gdn_conv, pc.dummy_buf, 1);
        [enc setBytes:&ccfg length:sizeof(ccfg) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    }

    // Use the same recurrence for sparse branches and linear proposals.
    // A branch restores its own ancestors before the next update.
    if (is_prefill_chunk || verify_chains || verify_paths) {
        SfGdnParams gp_pf{
            M,
            num_seqs,
            static_cast<uint32_t>(gdn_ord),
            is_prefill_chunk ? 3u : 1u,
            kRmsNormEps,
            ld_qkv,
            ld_z,
            is_prefill_chunk ? static_cast<uint32_t>(prefill_slot_id) : 0u
        };
        [enc setComputePipelineState:is_prefill_chunk ? pc.gdn_prefill_chunk :
                                      verify_paths ? pc.gdn_verify_paths : pc.gdn_verify_chains];
        if (verify_paths) bind_buf(enc, meta_slice, pc.dummy_buf, 6);
        if (!is_prefill_chunk) bind_buf(enc, sc.commit_local_rows, pc.dummy_buf, 5);
        bind_buf(enc, sc.gdn_q_norm,   pc.dummy_buf, 0);
        bind_buf(enc, k_buf,           pc.dummy_buf, 1);
        bind_buf(enc, v_buf,           pc.dummy_buf, 2);
        bind_buf(enc, g_buf,           pc.dummy_buf, 3);
        bind_buf(enc, b_buf,           pc.dummy_buf, 4);
        bind_buf(enc, sb.gdn_state,    pc.dummy_buf, 7);
        // The routed output buffer is idle here and holds 8192 floats per token.
        bind_buf(enc, sc.moe_down_tmp, pc.dummy_buf, 8);
        [enc setBytes:&gp_pf length:sizeof(gp_pf) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(32, 4, num_seqs) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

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
    bool cache_only = false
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
    if (need_sparse) {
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
        [enc setComputePipelineState:pc.qsa_attn_prefill];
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
        [enc dispatchThreadgroups:MTLSizeMake(2, (M + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        const uint32_t eff_attended = static_cast<uint32_t>(std::min<int32_t>(max_seq_pos + 1, 2052));
        uint32_t num_splits = 1u;
        if (M <= 16u && eff_attended >= 512u) {
            num_splits = (eff_attended >= 1536u) ? 8u : 4u;
        }
        uint32_t pool_cfg_dec[4] = {sb.layout.qsa_layers, sb.layout.max_pages_per_slot, num_splits, need_sparse ? 2u : 0u};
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
            [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    buffer_barrier(enc);
    encode_qmm_impl(enc, pc, sdpa_out, qsa_w.o_proj, out_2048, M);
}

template <typename PC>
static void encode_moe_layer_impl(
    id<MTLComputeCommandEncoder> enc,
    const PC& pc,
    const SfScratchArena& sc,
    const SfBufferSlice& x_slice,
    const SfMoeWeights& moe_w,
    const SfBufferSlice& out_slice,
    uint32_t M
) {
    const uint32_t exp_bits = moe_w.experts_gate_up.quant_bits |
                              (moe_w.experts_gate_up.has_swizzle() ? 0x80000000u : 0u);
    SfMoeParams mp_router{
        M,
        static_cast<uint32_t>(kMoeNumExperts),
        static_cast<uint32_t>(kMoeTopK),
        static_cast<uint32_t>(kHiddenSize),
        static_cast<uint32_t>(kMoeInterSize),
        moe_w.router_gate.group_size,
        moe_w.router_gate.quant_bits,
        exp_bits
    };
    SfMoeParams mp_exp = mp_router;
    mp_exp.group_size  = moe_w.experts_gate_up.group_size;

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

    // For small batches avoid both indirect launches and the 8-way
    // intermediate write by reducing the experts in registers.
    if (M <= pc.direct_moe_rows) {
        // One threadgroup per token underutilizes the GPU at M = 1.
        static const bool split_router = getenv("SF_FUSED_ROUTER") == nullptr;
        // Instead fold top-k into up, retaining the parallel router GEMV.
        const bool q4_decode = split_router &&
            moe_w.experts_gate_up.quant_bits == 4u && moe_w.experts_gate_up.group_size == 64u &&
            moe_w.experts_down.quant_bits == 4u && moe_w.experts_down.group_size == 64u &&
            moe_w.shared_gate_up.quant_bits == 4u && moe_w.shared_gate_up.group_size == 64u &&
            moe_w.shared_down.quant_bits == 4u && moe_w.shared_down.group_size == 64u;
        // A short hybrid draft can use the fused BF16 router for its last MTP row.
        const bool bf16_select = pc.fast_bf16 && split_router &&
            moe_w.experts_gate_up.quant_bits == 16u && moe_w.shared_gate_up.quant_bits == 16u;
        const bool ll12 = bf16_select &&
            moe_w.experts_gate_up.ll12_moe.valid() && moe_w.experts_gate_up.ll12_moe_side.valid() &&
            moe_w.experts_down.ll12_moe.valid() && moe_w.experts_down.ll12_moe_side.valid() &&
            moe_w.shared_gate_up.ll12_moe.valid() && moe_w.shared_gate_up.ll12_moe_side.valid() &&
            moe_w.shared_down.ll12_moe.valid() && moe_w.shared_down.ll12_moe_side.valid();
        if (q4_decode || bf16_select) {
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
        if (q4_decode || bf16_select) {
            bind_buf(enc, sc.moe_router_logits, pc.dummy_buf, 13);
            bind_buf(enc, sc.moe_topk_weights, pc.dummy_buf, 14);
        }
        [enc dispatchThreadgroups:MTLSizeMake((static_cast<uint32_t>(kMoeInterSize) + 7u) / 8u, M * 9u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        buffer_barrier(enc);
        const bool parallel_down = (q4_decode && M == 1u) ||
            (moe_w.experts_down.quant_bits == 16u && moe_w.shared_down.quant_bits == 16u);
        [enc setComputePipelineState:ll12 ? pc.moe_ll12_down_parallel9 :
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
        [enc setBytes:&mp_exp length:sizeof(mp_exp) atIndex:10];
        [enc setBytes:&sp length:sizeof(sp) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(parallel_down ? 1024u : 256u, M, 1)
            threadsPerThreadgroup:MTLSizeMake(parallel_down ? 288u : 128u, 1, 1)];
        return;
    }

    const auto& up = moe_w.experts_gate_up;
    const auto& down = moe_w.experts_down;
    const bool q4_tiles = up.quant_bits == 4u && down.quant_bits == 4u &&
                          up.group_size == 64u && down.group_size == 64u &&
                          up.has_swizzle() && down.has_swizzle();
    const bool bf16_tiles = up.quant_bits == 16u && down.quant_bits == 16u;

    // A tile gathers rows by expert so siblings can reuse its weights.
    // Keep grouped GEMV for mixed packs with a BF16 MoE and a quantized head.
    const bool grouped = bf16_tiles && !pc.fast_bf16 && M < 16u;
    const bool use_tiled_moe = q4_tiles || (bf16_tiles && !grouped);
    const bool merged = pc.fast_bf16 && bf16_tiles && M <= 16u &&
                        moe_w.shared_gate_up.quant_bits == 16u && moe_w.shared_down.quant_bits == 16u;
    const bool multi_shared = (grouped && M > 12u) || use_tiled_moe || M >= 16u;
    // At most 8*M routed descriptors and ceil(M/8) shared descriptors.
    // Fusing gate + up leaves their [8*M,1024] slice free for the list.
    const auto& tile_ids = use_tiled_moe ? sc.moe_gate_up_mid : sc.moe_csr_active_ids;
    const auto& slot_weights = use_tiled_moe ? sc.moe_topk_weights : sc.moe_csr_row_weights;

    encode_qmm_impl(enc, pc, x_slice, moe_w.router_gate, sc.moe_router_logits, M, kQmmFlagOutF32);

    // Overlap the independent shared path with routing. The barriers
    // cover the producer/consumer pairs of both branches.
    if (multi_shared) {
        if (!merged)
            encode_qmm_impl(enc, pc, x_slice, moe_w.shared_gate_up, sc.proj_qkv, M, kQmmFlagOutF32);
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
    [enc setComputePipelineState:merged ? pc.small_route : grouped ? pc.moe_group_small : pc.rt_moe_topk_parallel];
    bind_buf(enc, sc.moe_router_logits, pc.dummy_buf, 0);
    bind_buf(enc, sc.moe_topk_ids,      pc.dummy_buf, 1);
    bind_buf(enc, sc.moe_topk_weights,  pc.dummy_buf, 2);
    [enc setBytes:&mp_router length:sizeof(mp_router) atIndex:3];
    if (merged || grouped) {
        if (merged) {
            bind_buf(enc, sc.moe_csr_expert_ids, pc.dummy_buf, 6);
            bind_buf(enc, sc.shared_gate_scalar, pc.dummy_buf, 7);
            bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 8);
        }
        bind_buf(enc, sc.moe_gate_up_mid, pc.dummy_buf, 4);
        bind_buf(enc, sc.moe_indirect_args, pc.dummy_buf, 5);
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((M + 7u) / 8u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    if (multi_shared && !merged) {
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
        if (!multi_shared) {
            [enc setComputePipelineState:pc.moe_shared_expert];
            bind_buf(enc, sc.shared_swiglu_mid,   pc.dummy_buf, 0);
            bind_buf(enc, sc.shared_gate_scalar,  pc.dummy_buf, 1);
            bind_buf(enc, moe_w.shared_down.data, pc.dummy_buf, 2);
            bind_buf(enc, moe_w.shared_down.sb,   pc.dummy_buf, 3);
            bind_buf(enc, sc.moe_down_tmp,        pc.dummy_buf, 4);
            bind_buf(enc, out_slice,              pc.dummy_buf, 5);
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(512, (M + 7u) / 8u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        [enc setComputePipelineState:pc.rt_sh_routed_combine];
        bind_buf(enc, sc.proj_qkv,       pc.dummy_buf, 0);
        bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 1);
        bind_buf(enc, sc.moe_down_tmp,   pc.dummy_buf, 2);
        bind_buf(enc, out_slice,         pc.dummy_buf, 3);
        [enc setBytes:panel length:2 * sizeof(uint32_t) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(panel[1] / 512u, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    };
    if (merged) {
        auto project = [&](bool is_up) {
            const auto& w = is_up ? up : down;
            const auto& shared = is_up ? moe_w.shared_gate_up : moe_w.shared_down;
            const bool ll12 = w.ll12_moe_wide.valid() && w.ll12_moe_wide_side.valid() &&
                shared.ll12_moe_wide.valid() && shared.ll12_moe_wide_side.valid();
            [enc setComputePipelineState:is_up ? pc.shared_up[ll12] : pc.shared_down[ll12]];
            bind_buf(enc, is_up ? x_slice : sc.moe_swiglu_mid, pc.dummy_buf, 0);
            bind_buf(enc, ll12 ? w.ll12_moe_wide : w.data, pc.dummy_buf, 1);
            bind_buf(enc, ll12 ? w.ll12_moe_wide_side : w.sb, pc.dummy_buf, 2);
            bind_buf(enc, tile_ids, pc.dummy_buf, 3);
            bind_buf(enc, sc.moe_csr_expert_ids, pc.dummy_buf, 4);
            bind_buf(enc, sc.moe_topk_weights, pc.dummy_buf, 5);
            bind_buf(enc, is_up ? sc.moe_swiglu_mid : sc.moe_down_tmp, pc.dummy_buf, 6);
            bind_buf(enc, ll12 ? shared.ll12_moe_wide : shared.data, pc.dummy_buf, 7);
            bind_buf(enc, ll12 ? shared.ll12_moe_wide_side : shared.sb, pc.dummy_buf, 8);
            bind_buf(enc, sc.shared_swiglu_mid, pc.dummy_buf, 9);
            bind_buf(enc, sc.proj_qkv, pc.dummy_buf, 10);
            [enc dispatchThreadgroupsWithIndirectBuffer:sc.moe_indirect_args.buffer
                indirectBufferOffset:sc.moe_indirect_args.offset + (is_up ? 0u : 16u)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };
        project(true);
        buffer_barrier(enc);
        project(false);
        buffer_barrier(enc);
        const uint32_t panel[2] = {0u, 2048u};
        combine(panel);
        return;
    }
    if (grouped) {
        // The router writes two 16-byte indirect grids with the exact group count.
        auto project = [&](bool is_up) {
            const auto& w = is_up ? up : down;
            const bool ll12 = pc.fast_bf16 && w.ll12_moe.valid() && w.ll12_moe_side.valid();
            [enc setComputePipelineState:ll12 ? (is_up ? pc.moe_group_up_ll12 : pc.moe_group_down_ll12)
                                              : (is_up ? pc.moe_group_up_bf16 : pc.moe_group_down_bf16)];
            bind_buf(enc, is_up ? x_slice : sc.moe_swiglu_mid, pc.dummy_buf, 0);
            bind_buf(enc, ll12 ? w.ll12_moe : w.data, pc.dummy_buf, 1);
            if (ll12) bind_buf(enc, w.ll12_moe_side, pc.dummy_buf, 5);
            bind_buf(enc, sc.moe_gate_up_mid, pc.dummy_buf, 2);
            bind_buf(enc, is_up ? sc.moe_swiglu_mid : sc.moe_down_tmp, pc.dummy_buf, 3);
            if (!is_up) bind_buf(enc, sc.moe_topk_weights, pc.dummy_buf, 4);
            if (pc.fast_bf16) {
                [enc dispatchThreadgroupsWithIndirectBuffer:sc.moe_indirect_args.buffer
                    indirectBufferOffset:sc.moe_indirect_args.offset + (is_up ? 0u : 16u)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(is_up ? 64u : 256u, 8u * M, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };
        project(true);
        if (multi_shared) encode_qmm_impl(enc, pc, sc.shared_swiglu_mid, moe_w.shared_down, sc.proj_qkv, M);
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
    // Use 16-row register gathers for medium BF16 prefill. Keep the
    // original 8/32-row crossover for Q4 and mixed packs.
    const bool reg16 = pc.fast_bf16 && bf16_tiles && M >= 512u && M <= 2048u;
    const uint32_t shape[2] = {panel_cols, M < 512u ? 8u : reg16 ? 16u : 32u};
    if (use_tiled_moe) [enc setBytes:shape length:sizeof(shape) atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    if (multi_shared) {
        encode_qmm_impl(enc, pc, sc.shared_swiglu_mid, moe_w.shared_down, sc.proj_qkv, M);
    }

    buffer_barrier(enc);
    const bool ll12_wide = pc.fast_bf16 && bf16_tiles && M < 512u &&
        up.ll12_moe_wide.valid() && up.ll12_moe_wide_side.valid() &&
        down.ll12_moe_wide.valid() && down.ll12_moe_wide_side.valid();
    [enc setComputePipelineState:reg16 ? pc.rt_moe_up_tiled16 : ll12_wide ? pc.rt_moe_up_ll12 :
        use_tiled_moe ? (M < 512u ? pc.rt_moe_up_tiled8 : pc.rt_moe_up_tiled32) : pc.moe_up_swiglu];
    bind_buf(enc, x_slice, pc.dummy_buf, 0);
    bind_buf(enc, ll12_wide ? up.ll12_moe_wide : up.data, pc.dummy_buf, 1);
    bind_buf(enc, moe_w.experts_gate_up.has_swizzle() ? moe_w.experts_gate_up.swizzled : moe_w.experts_gate_up.data, pc.dummy_buf, 2);
    bind_buf(enc, ll12_wide ? up.ll12_moe_wide_side : up.sb,   pc.dummy_buf, 3);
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
        [enc setComputePipelineState:reg16 ? pc.rt_moe_down_tiled16 : ll12_wide ? pc.rt_moe_down_ll12 :
            use_tiled_moe ? (M < 512u ? pc.rt_moe_down_tiled8 : pc.rt_moe_down_tiled32) : pc.moe_down_accum];
        bind_buf(enc, sc.moe_swiglu_mid,       pc.dummy_buf, 0);
        bind_buf(enc, ll12_wide ? down.ll12_moe_wide : down.data, pc.dummy_buf, 1);
        bind_buf(enc, moe_w.experts_down.has_swizzle() ? moe_w.experts_down.swizzled : moe_w.experts_down.data, pc.dummy_buf, 2);
        bind_buf(enc, ll12_wide ? down.ll12_moe_wide_side : down.sb,   pc.dummy_buf, 3);
        bind_buf(enc, tile_ids,                pc.dummy_buf, 4);
        bind_buf(enc, sc.moe_csr_offsets,      pc.dummy_buf, 5);
        bind_buf(enc, sc.moe_csr_expert_ids,   pc.dummy_buf, 6);
        bind_buf(enc, slot_weights,            pc.dummy_buf, 7);
        bind_buf(enc, sc.moe_down_tmp,         pc.dummy_buf, 8);
        [enc setBytes:&mp_exp length:sizeof(mp_exp) atIndex:9];
        uint32_t panel[2] = {base_col, panel_cols};
        if (use_tiled_moe) [enc setBytes:panel length:sizeof(panel) atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:sc.moe_indirect_args.buffer
                               indirectBufferOffset:static_cast<NSUInteger>(sc.moe_indirect_args.offset + 16ULL)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        buffer_barrier(enc);
        combine(panel);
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

static uint32_t shortlist_size(const spec::SampleParams& sp) {
    return sp.top_k > 0 && sp.top_k <= 64 && needs_filtered_sampling(sp) ? uint32_t(sp.top_k) : 0;
}

// QSA is finished. Borrow two halves of its split-KV scratch for intermediate
// lists, then return only K pairs per row in the idle argmax workspace.
template <typename PC>
static void encode_shortlist(id<MTLComputeCommandEncoder> enc, const PC& pc,
                             const SfScratchArena& sc, uint32_t rows, uint32_t k) {
    constexpr uint32_t block = 512;
    static_assert(((kVocabSize + block - 1) / block) * 64 * sizeof(spec::TokenLogit)
                  <= 16 * kQsaNumQHeads * kQsaHeadDim * sizeof(float));
    const uint64_t half_bytes = sc.qsa_split_kv.nbytes / 2;
    auto input = sc.qsa_split_kv.subslice(half_bytes, half_bytes);
    auto output = sc.qsa_split_kv.subslice(0, half_bytes);
    [enc setComputePipelineState:pc.lm_topk_reduce];
    bind_buf(enc, sc.logits_f32, pc.dummy_buf, 0);
    uint32_t width = kVocabSize;
    for (;;) {
        const uint32_t groups = (width + block - 1) / block;
        const uint32_t cfg[] = {width, k, width == kVocabSize, 0};
        buffer_barrier(enc);
        bind_buf(enc, input, pc.dummy_buf, 1);
        bind_buf(enc, groups == 1 ? sc.greedy_Stage1_ids : output, pc.dummy_buf, 2);
        [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(groups, rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        if (groups == 1) break;
        width = groups * k;
        std::swap(input, output);
    }
}

static int32_t shortlist_winner(const SfScratchArena& sc, uint32_t row, uint32_t stride,
                                 uint64_t pos, const spec::SampleParams& sp) {
    const auto* pairs = sc.greedy_Stage1_ids.as<spec::TokenLogit>() + row * stride;
    if (sp.temperature <= 0.f) return pairs[0].id; // greedy slot in a mixed batch
    return spec::sample_filtered_exact(sp.top_k, pos, sp, [pairs](int j) { return pairs[j]; });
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
    uint32_t shortlist = 0
) {
    buffer_barrier(enc);
    if (need_full_logits || need_top16 || M > sc.max_verify_m) {
        encode_qmm_impl(enc, pc, x_slice, lm_w, sc.logits_f32, M, kQmmFlagOutF32);
        if (shortlist) encode_shortlist(enc, pc, sc, M, shortlist);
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
    if (pc.fast_bf16 && M <= 12u && (M <= 4u || lm_w.packed_bf16.valid()) &&
        uint64_t(blocks) * M * sizeof(float) <= sc.greedy_stage1_vals.nbytes) {
        num_blocks = blocks;
        const unsigned index = M <= 4u ? M - 1u : (M <= 8u ? 4u : 5u);
        const auto& codes = M <= 4u ? lm_w.ll12 : lm_w.ll12_packed;
        [enc setComputePipelineState:codes.valid() ? pc.lm_ll12[index] : pc.lm_bf16[index]];
        if (codes.valid()) bind_buf(enc, codes, pc.dummy_buf, 6);
        bind_buf(enc, x_slice, pc.dummy_buf, 0);
        bind_buf(enc, M <= 4u ? lm_w.data : lm_w.packed_bf16, pc.dummy_buf, 1);
        bind_buf(enc, sc.greedy_stage1_vals, pc.dummy_buf, 2);
        bind_buf(enc, sc.greedy_Stage1_ids, pc.dummy_buf, 3);
        bind_buf(enc, sc.lm_gumbel_rows, pc.dummy_buf, 4);
        const uint32_t params[] = {M, use_gpu_gumbel ? 1u : 0u};
        [enc setBytes:params length:sizeof(params) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else if (M <= 3u) {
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
        [enc dispatchThreadgroups:MTLSizeMake(num_blocks, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        // Parallelize the vocabulary scan. Even C=4 exposes 1024 threadgroups
        // instead of four groups running 970 consecutive Philox evaluations.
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

    // 2. 1-centered `hidden_norm [2048]` + ring write `h_ctx_ring`
    uint32_t ctx_cfg[2] = {N_ctx, 1u};
    float eps = kRmsNormEps;
    buffer_barrier(enc);
    [enc setComputePipelineState:pc.dflash_ctx_write];
    bind_buf(enc, sc.dflash_fc_out,     pc.dummy_buf, 0);
    bind_buf(enc, df_w.hidden_norm.data,pc.dummy_buf, 1);
    bind_buf(enc, slot_ids_in,          pc.dummy_buf, 2);
    bind_buf(enc, seq_pos_in,           pc.dummy_buf, 3);
    bind_buf(enc, sc.dflash_h_ctx_new,  pc.dummy_buf, 4);
    bind_buf(enc, sb.dflash_ctx_h,      pc.dummy_buf, 5);
    [enc setBytes:ctx_cfg length:sizeof(ctx_cfg) atIndex:6];
    [enc setBytes:&eps length:sizeof(eps) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(N_ctx, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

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
        encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, ml.moe, sc.branch_out, 1u);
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
    if (!(sp.temperature > 0.0f) || needs_filtered_sampling(sp)) return false;
    sc.lm_gumbel_rows.as<SfLmGumbelRowHost>()[0] = SfLmGumbelRowHost{
        sp.seed, static_cast<uint64_t>(length - 1), 1.0f / sp.temperature, sp.temperature, 1u, 0u
    };
    return true;
}

static int32_t prompt_winner(
    const SfScratchArena& sc, const spec::SampleParams& sp, int32_t length
) {
    if (const auto k = shortlist_size(sp)) return shortlist_winner(sc, 0, k, length - 1, sp);
    return needs_filtered_sampling(sp)
        ? spec::sample_token_exact(sc.logits_f32.as<float>(), kVocabSize, length - 1, sp)
        : sc.greedy_out_ids.as<int32_t>()[0];
}

bool SfRuntime::sample_cached_prompt(
    const state::SfRecurrentSnapshot& snap, const spec::SampleParams& params,
    SfPrefillResult& result, std::string* out_err
) {
    @autoreleasepool {
        if (snap.seq_len <= 0 || snap.last_x_mixed_2048.size() != kHiddenSize) return false;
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
                            needs_filtered_sampling(params), false, gumbel, shortlist_size(params));
        [enc endEncoding];
        if (!ctx_.submit_and_wait(cb, &result.gpu_ms, out_err)) return false;
        result.greedy_token = prompt_winner(sc, params, snap.seq_len);
        return result.greedy_token >= 0 && result.greedy_token < kVocabSize;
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
    std::string* out_err
) {
    @autoreleasepool {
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

        // Determine if any tokens in this chunk fall inside DFlash2's sliding-2048 tail of the prompt
        const bool capture_df = weights_.dflash.loaded &&
                                (slot.spec_mode == SF_SPEC_DFLASH2 ||
                                 slot.spec_mode == SF_SPEC_DFLASH2_TREE ||
                                 ((slot.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE) == 0u && ctx_.config().enable_dflash2));
        // Keep enough history for both the final prompt and the preceding
        // document checkpoint. Earlier chunks may have no draft KV at all.
        const bool cacheable = !(slot.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE);
        const int32_t page = kKvPageTokens;
        const int32_t first_snapshot = cacheable && slot.prompt_len >= 128
            ? (slot.prompt_len - 32) / page * page : slot.prompt_len;
        // A single chunk can span the nominal checkpoint when the scheduler
        // skips a document split. Only append rows still visible at its end,
        // otherwise two threadgroups can race on (seq_pos & 2047).
        const int32_t df_tail_min_pos = std::max(0, std::max(first_snapshot, end_pos) - kDFlashMaxContextRing);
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
        const bool real_full_logits = compute_last_logits && !use_gpu_gumbel &&
            (need_full_logits || needs_filtered_sampling(slot.sample_params));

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
        // The PLE layer and the final-token readout consume the updated residual directly.
        const bool fuse_hc = pc.fast_bf16 && M > 1u;
        const bool use_single_m1_fast = (M == 1u);
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = weights_.layers[static_cast<size_t>(l)];

            if (l == kPleLayerIdx) {
                buffer_barrier(enc);
                encode_ple_layer1_impl(
                    enc, pc, sc, sb, weights_.ple, sc.H_main, sc.token_ids, sc.row_meta,
                    M, /*is_prefill_chunk=*/true, slot.slot_id
                );
            }

            // Attention Sublayer
            buffer_barrier(enc);
            const uint32_t attn_tap = df_n_ctx > 0u
                ? static_cast<uint32_t>(dflash_tap_ordinal(l - 1)) : 0xFFFFFFFFu;
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.attn_hc, sc.x_mixed, sc.hc_inj_w, M, true, attn_tap, fuse_hc, fuse_hc && l > kPleLayerIdx);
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
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.mlp_hc, sc.x_mixed, sc.hc_inj_w, M, true, 0xFFFFFFFFu, fuse_hc, fuse_hc);
            buffer_barrier(enc);
            encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw.moe, sc.branch_out, M);
            if (!fuse_hc || l + 1 == kPleLayerIdx || l + 1 == kNumLayers) {
                buffer_barrier(enc);
                encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, M);
            }
        }

        // 3. Project & write DFlash2 sliding-2048 context KV for prompt tail tokens
        if (df_n_ctx > 0u) {
            SfBufferSlice taps_tail = sc.dflash_taps.subslice(
                static_cast<uint64_t>(df_keep_first) * kDFlashTapConcatDim * 2ULL,
                static_cast<uint64_t>(df_n_ctx) * kDFlashTapConcatDim * 2ULL
            );
            buffer_barrier(enc);
            encode_dflash_ctx_append_impl(
                enc, pc, sc, sb, weights_.dflash,
                taps_tail, sc.dflash_ctx_slots, sc.dflash_ctx_pos, df_n_ctx
            );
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
                /*use_gpu_gumbel=*/use_gpu_gumbel, shortlist_size(slot.sample_params)
            );
        }

        [enc endEncoding];

        double gpu_ms = 0.0;
        if (!ctx_.submit_and_wait(cb, &gpu_ms, out_err)) {
            return false;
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

        // Prime only a contiguous MTP prefix. Never guess missing history
        // when a target-only checkpoint was reused for a hybrid request.
        if (slot.hybrid_mtp_len != std::max(0, start_pos - 1) ||
            (start_pos && prev_h8192.size() != kHcHiddenSize)) slot.hybrid_mtp_len = -1;
        if (weights_.mtp.loaded && (slot.spec_mode == SF_SPEC_MTP || slot.hybrid_mtp_len >= 0)) {
            const bool has_bridge = (start_pos > 0 && prev_h8192.size() == kHcHiddenSize);
            const uint32_t mtp_m  = (has_bridge ? 1u : 0u) + ((M > 1u) ? (M - 1u) : 0u);
            if (mtp_m > 0u && mtp_m <= sc.max_m) {
                // MTP reads the final target residuals in place. Only the
                // previous chunk's boundary row needs to be staged.
                const bool direct = is_full_bf16();
                const auto& h_mtp_in = direct ? (has_bridge ? sc.H_with_bridge : sc.H_main) : sc.ple_tmp2_8192;
                int32_t*  nxt_ids    = sc.next_token_ids.as<int32_t>();
                SfTokenRowMeta* mmeta = sc.row_meta.as<SfTokenRowMeta>();

                uint32_t cursor = 0u;
                if (has_bridge) {
                    std::memcpy(h_mtp_in.host_ptr, prev_h8192.data(), kHcHiddenSize * sizeof(uint16_t));
                    nxt_ids[0] = chunk_tokens[0];
                    mmeta[0]   = SfTokenRowMeta{slot.slot_id, start_pos - 1, -1, 0, 0, 0u, 0u, 0x1u};
                    cursor     = 1u;
                }
                if (M > 1u) {
                    if (!direct) std::memcpy(
                        h_mtp_in.as<uint16_t>() + static_cast<size_t>(cursor) * kHcHiddenSize,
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

                id<MTLCommandBuffer> mcb = ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> menc = [mcb computeCommandEncoder];
                encode_mtp_forward_impl(
                    menc, pc, sc, sb, weights_,
                    h_mtp_in, sc.next_token_ids, sc.row_meta,
                    mtp_m, start_pos + static_cast<int32_t>(M) - 2,
                    /*is_prefill_chunk=*/(mtp_m >= 32u),
                    /*compute_last_row_greedy=*/false
                );
                [menc endEncoding];
                double mtp_ms = 0.0;
                if (!ctx_.submit_and_wait(mcb, &mtp_ms, out_err)) return false;
                gpu_ms += mtp_ms;
                if (slot.hybrid_mtp_len >= 0) slot.hybrid_mtp_len = end_pos - 1;
            }
        }

        // Advance committed sequence state
        slot.committed_len = end_pos;
        slot.ple_hist      = cur_ple;
        if (weights_.dflash.loaded) {
            if (df_keep_first > 0) slot.dflash_valid_from = start_pos + df_keep_first;
            const bool ready = slot.dflash_valid_from <= std::max(0, end_pos - kDFlashMaxContextRing);
            sb.dflash_ctx_len.as<int32_t>()[static_cast<size_t>(slot.slot_id)] = ready ? end_pos : 0;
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
        if (tasks.empty() || !out_batch) {
            if (out_err) *out_err = "Empty verify task batch";
            return false;
        }

        auto& sc = ctx_.scratch();
        auto& sb = ctx_.state_buffers();
        // Verification and prefill have different split-K crossovers.
        auto pc = *pso_cache_;
        pc.wide_verify = true;

        int32_t*          tok_dst     = sc.token_ids.as<int32_t>();
        SfTokenRowMeta*   meta_dst    = sc.row_meta.as<SfTokenRowMeta>();
        int32_t*          act_slots   = sc.commit_slot_ids.as<int32_t>();
        SfLmGumbelRowHost* gumbel_dst = sc.lm_gumbel_rows.as<SfLmGumbelRowHost>();

        uint32_t total_M             = 0u;
        uint32_t max_slot_m          = 0u;
        int32_t  max_seq_pos         = 0;
        bool     any_filtered_logits = false;
        uint32_t shortlist           = 0;
        bool     any_gpu_gumbel      = false;
        bool     all_inplace_mode0   = true;
        bool     any_dflash_active   = false;
        bool     all_chains = tasks.size() <= 2u;
        // Commit runs after verify completes, so its row scratch is free for
        // contiguous GDN spans {physical slot, first row, count, is linear}.
        auto* gdn_spans = sc.commit_local_rows.as<uint32_t>();
        std::vector<std::pair<int32_t, int32_t>> all_cows;

        const uint32_t num_seqs = static_cast<uint32_t>(tasks.size());
        for (uint32_t si = 0; si < num_seqs; ++si) {
            const auto& t = tasks[si];
            sf::state::SfSlotState& sl = *t.slot;
            ctx_.sync_slot_page_table(sl.slot_id, sl.page_table.data(), sl.page_table.size());

            act_slots[si] = sl.slot_id;
            const bool slot_filtered = needs_filtered_sampling(sl.sample_params);
            const bool slot_gumbel   = (sl.sample_params.temperature > 0.0f) && !slot_filtered;
            if (slot_filtered) {
                any_filtered_logits = true;
                // One shared stride. Each sequence samples only its own K entries.
                shortlist = std::max(shortlist, shortlist_size(sl.sample_params));
            }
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
            if (total_M + m_slot > sc.max_verify_m) {
                if (out_err) *out_err = "Batch verify rows exceed scratch.max_verify_m";
                return false;
            }

            const float inv_t = slot_gumbel ? (1.0f / sl.sample_params.temperature) : 0.0f;
            const float cur_t = slot_gumbel ? sl.sample_params.temperature : 0.0f;

            bool linear = true;
            for (uint32_t ni = 0; ni < m_slot; ++ni) {
                const auto& nd = t.plan.nodes[ni];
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

        // Unrelated roots reuse fewer experts than siblings in a tree.
        // Direct BF16 dispatch wins through eight rows for in-place batches.
        // Keep the four-row crossover for speculative verification.
        if (pc.fast_bf16 && all_inplace_mode0 && max_slot_m == 1u)
            pc.direct_moe_rows = 8u;

        // The tiled path overlaps independent shared and routed projections.
        id<MTLComputeCommandEncoder> enc = total_M <= pc.direct_moe_rows
            ? [cb computeCommandEncoder]
            : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (enc == nil) {
            if (out_err) *out_err = "Failed to create Metal ComputeCommandEncoder";
            return false;
        }

        encode_slot_zeros_compute_impl(enc, pc, sb, ctx_, act_slots, num_seqs);

        // 1. 4-Stream Tiled Embedding Lookup -> `H_main [total_M, 8192]`
        encode_embed_lookup_impl(enc, pc, sc.token_ids, weights_.embed_tokens, sc.H_main, total_M, static_cast<uint32_t>(kHcHiddenSize));

        // Carry the residual into the next norm except across PLE, which reads H_main.
        const bool fuse_hc = pc.fast_bf16 && total_M >= 2u && total_M <= 48u;
        // 2. 40 Backbone Layers (`0 .. 39`) in ONE Single ComputeCommandEncoder!
        if (total_M == 1u) {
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
                buffer_barrier(enc);
                encode_hc_post_impl(enc, pc, H_a, sc.branch_out, inj_a, pc.dummy_buf, 1u, 0xFFFFFFFFu);

                buffer_barrier(enc);
                encode_hc_pre_impl(enc, pc, sc, H_a, lw0.mlp_hc, sc.x_mixed, inj_a, 1u, true);
                buffer_barrier(enc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw0.moe, sc.branch_out, 1u);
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

                // Fuse Attn `hc_inject` (`H_a -> H_b`) + MLP `hc_pre` (`inj_b`)
                buffer_barrier(enc);
                encode_hc_fused_step_m1(
                    enc, pc, sc, H_a, sc.branch_out, inj_a, H_b,
                    pc.dummy_buf, 0xFFFFFFFFu,
                    lw.mlp_hc, sc.x_mixed, inj_b, /*next_has_inject=*/true
                );

                buffer_barrier(enc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw.moe, sc.branch_out, 1u);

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
                        total_M, max_seq_pos, /*is_prefill_chunk=*/false
                    );
                } else {
                    buffer_barrier(enc);
                    encode_gdn_layer_impl(
                        enc, pc, sc, sb, lw.gdn, lw.gdn_ord, sc.x_mixed, sc.row_meta, sc.commit_slot_ids, sc.branch_out,
                        total_M, num_seqs, /*is_prefill_chunk=*/false, -1,
                        /*in_place_mode0=*/all_inplace_mode0,
                        /*use_fast_gdn_24=*/(max_slot_m <= 24u),
                        all_chains && !all_inplace_mode0,
                        !all_chains && !all_inplace_mode0 && max_seq_pos >= kQsaDenseBypassMaxTokens
                    );
                }
                if (!fuse_hc) {
                    buffer_barrier(enc);
                    encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, total_M, 0xFFFFFFFFu);
                }

                // MoE + Shared Expert Sublayer
                buffer_barrier(enc);
                encode_hc_pre_impl(enc, pc, sc, sc.H_main, lw.mlp_hc, sc.x_mixed, sc.hc_inj_w, total_M, true, 0xFFFFFFFFu, fuse_hc, fuse_hc);
                buffer_barrier(enc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw.moe, sc.branch_out, total_M);
                if (!fuse_hc || l + 1 == kPleLayerIdx) {
                    buffer_barrier(enc);
                    encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, total_M);
                }
            }

            // 3. Final Readout Mixer (`total_M == 1u` already ran `final_hc` fused with Layer 39!)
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

        // 4. LM Head: Zero-Logits-Write GPU Greedy / Coupled Philox4x32 Gumbel-Max (`total_M <= max_verify_m`),
        //    else Full Logits (`top_p < 1.0` or `top_k > 0`)!
        const bool fast_zero_logits = (!any_filtered_logits && total_M <= sc.max_verify_m);
        encode_lm_head_impl(
            enc, pc, sc, sc.x_mixed, weights_.lm_head, total_M,
            /*need_full_logits=*/!fast_zero_logits,
            /*need_top16=*/false,
            /*use_gpu_gumbel=*/(fast_zero_logits && any_gpu_gumbel), shortlist
        );

        [enc endEncoding];

        double gpu_ms = 0.0;
        if (!ctx_.submit_and_wait(cb, &gpu_ms, out_err)) {
            return false;
        }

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

            if (fast_zero_logits) {
                const int32_t* g_ids = sc.greedy_out_ids.as<int32_t>() + r_cur;
                for (uint32_t ni = 0; ni < m_slot; ++ni) {
                    win_vec[ni] = g_ids[ni];
                }
            } else if (shortlist && (sl.sample_params.temperature <= 0.f || shortlist_size(sl.sample_params))) {
                for (uint32_t ni = 0; ni < m_slot; ++ni) {
                    const uint64_t pos = t.plan.base_pos + t.plan.nodes[ni].depth;
                    win_vec[ni] = shortlist_winner(sc, r_cur + ni, shortlist, pos, sl.sample_params);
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
                if (any_dflash_active) {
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

static void read_dflash_draft(const SfScratchArena& sc, uint32_t b, uint32_t D, uint32_t K,
                              bool tree, SfSlotDraftProposal& draft) {
    draft.clear();
    draft.valid = true;
    draft.source = spec::kDraftDFlash2;
    const auto* ids = sc.dflash_top16_ids.as<int32_t>() + b * D * K;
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

bool SfRuntime::finish_draft(SfPendingDraft& pending, SfSlotDraftProposal* out_draft,
                             double* out_gpu_ms, std::string* out_err) {
    @autoreleasepool {
        const auto ticket = std::exchange(pending.ticket, 0);
        id<MTLCommandBuffer> cb = pending.command;
        pending.command = nil;
        if (!ctx_.wait_ticket(ticket, cb, nullptr, out_err)) return false;
        if (out_gpu_ms) {
            const double gpu = cb.GPUEndTime - cb.GPUStartTime;
            // The event can signal before Metal publishes GPU timestamps.
            // Include time spent outside the engine when measuring this fallback.
            *out_gpu_ms = gpu > 0.0 ? gpu * 1000.0 : std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - pending.submitted).count();
        }
        if (pending.positions && out_draft)
            read_dflash_draft(ctx_.scratch(), 0, pending.positions, pending.candidates, pending.tree, *out_draft);
        return true;
    }
}

bool SfRuntime::commit_and_draft_batch(
    const std::vector<SfSlotCommitTask>& commits,
    std::vector<SfSlotDraftProposal>* out_drafts,
    double* out_gpu_ms,
    std::string* out_err,
    SfPendingDraft* pending
) {
    @autoreleasepool {
        if (out_gpu_ms) *out_gpu_ms = 0.0;
        if (out_drafts) out_drafts->assign(commits.size(), SfSlotDraftProposal{});
        if (commits.empty()) return true;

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

        id<MTLCommandBuffer> cb = ctx_.new_command_buffer();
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
            mtp_pc.fast_bf16 = parallel || pc.fast_bf16;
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
            auto compact_slot = [&](uint32_t b) {
                return spec::use_compact_draft_head(commits[dflash_draft_indices[b]].slot->tokens);
            };
            for (uint32_t b = 0; b < B_df;) {
                const bool compact = compact_slot(b);
                const uint32_t first_row = b * D;
                do { ++b; } while (b < B_df && compact_slot(b) == compact);
                const uint32_t count = b * D - first_row;
                const uint32_t scored = compact ? spec::kDraftHeadRows : uint32_t(kVocabSize);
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
                if (compact) {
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

        // Pure MTP mode uses another command buffer below. Only hand off
        // single-stream work that has no remaining host-side dependencies.
        if (pending && single && mtp_draft_indices.empty()) {
            pending->command = cb;
            pending->slot_id = commits.front().slot->slot_id;
            pending->positions = B_df ? D : 0;
            pending->candidates = K;
            pending->tree = commits.front().draft_mode == SF_SPEC_DFLASH2_TREE;
            pending->submitted = std::chrono::steady_clock::now();
            pending->ticket = ctx_.commit_and_signal(cb);
            return pending->ticket != 0;
        }

        double total_ms = 0.0;
        if (!ctx_.submit_and_wait(cb, &total_ms, out_err)) {
            return false;
        }

        if (out_drafts) {
            for (uint32_t b = 0; b < B_df; ++b) {
                const size_t i = dflash_draft_indices[b];
                const bool tree = commits[i].draft_mode == SF_SPEC_DFLASH2_TREE && B_df <= 2;
                read_dflash_draft(sc, b, D, K, tree, (*out_drafts)[i]);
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
                id<MTLCommandBuffer> mcb = ctx_.new_command_buffer();
                id<MTLComputeCommandEncoder> menc = [mcb computeCommandEncoder];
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

                if (out_drafts) {
                    auto& prop = (*out_drafts)[ci];
                    prop.valid           = true;
                    prop.source          = sf::spec::kDraftMtp;
                    prop.primary_chain   = {sc.greedy_out_ids.as<int32_t>()[0]};
                    prop.survival_probs[0] = 0.78f;
                }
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
