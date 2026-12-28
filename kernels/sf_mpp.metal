// Wide Qwen projections. Q8_G64 is reconstructed in the same BF16 operand
// format as tiled prefill. The matmul reduction tree is specific to the GPU.
#include "sf_common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;
using MatrixShape = dextents<int32_t, 2>;

template <int TM, int TN, bool Q8>
kernel void sf_mpp_project(
    device bfloat*            input   [[buffer(0)]],
    device uchar*             weights [[buffer(1)]],
    device const bfloat2*     meta    [[buffer(2)]],
    device uchar*             output  [[buffer(3)]],
    constant SfQmmParams&     p       [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    // Slide the last tile back into the source. Only the non-overlapping
    // rows are stored. Neither input needs a padded tail, even at M=17.
    const uint first = group.y * TM;
    const uint row = min(first, p.M - TM);
    const uint col = group.x * TN;
    const uint K = p.K;
    tensor<device bfloat, MatrixShape, tensor_inline> X(input + row * K, MatrixShape(K, TM));
    constexpr int TK = Q8 ? 64 : static_cast<int>(dynamic_extent);
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false,
        Q8 ? matmul2d_descriptor::mode::multiply_accumulate : matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    threadgroup bfloat stage[Q8 ? TN*64 : 1];
    tensor<threadgroup bfloat, MatrixShape, tensor_inline> B(stage, MatrixShape(64, TN));
    tensor<device bfloat, MatrixShape, tensor_inline> W(
        reinterpret_cast<device bfloat*>(weights) + (Q8 ? 0 : col * K), MatrixShape(K, TN));
    using A = conditional_t<Q8, decltype(X.slice<64, TM>(0, 0)), decltype(X.slice<dynamic_extent, TM>(0, 0))>;
    using R = conditional_t<Q8, decltype(B.slice<64, TN>(0, 0)), decltype(W.slice<dynamic_extent, TN>(0, 0))>;
    auto acc = op.template get_destination_cooperative_tensor<A, R, float>();
    if constexpr (Q8) {
        #pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i)
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        for (uint k = 0; k < K; k += 64u) {
            #pragma unroll
            for (uint j = tid; j < TN*8; j += 128u) {
                const uint n = col + (j >> 3);
                const float2 s = float2(meta[n * (K >> 6) + (k >> 6)]);
                const uint2 bits = reinterpret_cast<device const uint2*>(weights)[
                    ((n * K + k) >> 3) + (j & 7u)];
                auto dst = reinterpret_cast<threadgroup bfloat4*>(stage) + 2*j;
                dst[0] = bfloat4(fma(float4(as_type<uchar4>(bits.x)), float4(s.x), float4(s.y)));
                dst[1] = bfloat4(fma(float4(as_type<uchar4>(bits.y)), float4(s.x), float4(s.y)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto a = X.slice<64, TM>(k, 0);
            auto b = B.slice<64, TN>(0, 0);
            op.run(a, b, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        auto a = X.slice<dynamic_extent, TM>(0, 0);
        auto b = W.slice<dynamic_extent, TN>(0, 0);
        op.run(a, b, acc);
    }
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto pos = acc.get_multidimensional_index(i);
        const uint m = row + pos[1];
        if (m < first) continue;
        const uint at = m * p.ld_y + col + pos[0];
        if (p.flags & 4u) reinterpret_cast<device float*>(output)[at] = acc[i];
        else reinterpret_cast<device bfloat*>(output)[at] = bfloat(acc[i]);
    }
}

#define SF_MPP_PROJECT(M,N,Q,NAME) template [[host_name(NAME)]] kernel void sf_mpp_project<M,N,Q>( \
    device bfloat*, device uchar*, device const bfloat2*, device uchar*, constant SfQmmParams&, uint2, uint);
SF_MPP_PROJECT(16, 32, true,  "sf_mpp_q8_16")
SF_MPP_PROJECT(32, 32, true,  "sf_mpp_q8_32")
SF_MPP_PROJECT(64, 64, true,  "sf_mpp_q8_64")
SF_MPP_PROJECT(16, 32, false, "sf_mpp_bf16_16")
SF_MPP_PROJECT(32, 32, false, "sf_mpp_bf16_32")
SF_MPP_PROJECT(64, 64, false, "sf_mpp_bf16_64")
#undef SF_MPP_PROJECT

// A 36x256 mixer has only eight full 32-column tiles. Split its long
// reduction across independent threadgroups and include the four injection
// columns in the same launch. Partial sums stay FP32 through the epilogue.
template<bool Q8>
kernel void sf_mpp_hc_split(
    device bfloat*           input    [[buffer(0)]],
    device const uchar*      down     [[buffer(1)]],
    device const bfloat2*    down_sb  [[buffer(2)]],
    device const uchar*      inj      [[buffer(3)]],
    device const bfloat2*    inj_sb   [[buffer(4)]],
    device float*            partial  [[buffer(5)]],
    constant uint2&          cfg      [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat tile[16 * 64];
    const uint M = cfg.x;
    const uint first = tg.y * 16u;
    const uint row = min(first, M - 16u);
    const uint col = tg.x * 16u;
    const auto w = col == 256u ? inj : down;
    const auto sb = col == 256u ? inj_sb : down_sb;
    tensor<device bfloat, MatrixShape, tensor_inline> x(input + row*8192u, MatrixShape(8192, 16));
    tensor<threadgroup bfloat, MatrixShape, tensor_inline> b(tile, MatrixShape(64, 16));
    constexpr auto desc = matmul2d_descriptor(16, 16, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.get_destination_cooperative_tensor<decltype(x.slice<64,16>(0,0)), decltype(b), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.f;
    const uint n = col == 256u ? (tid >> 3u) & 3u : col + (tid >> 3u);
    const uint split = 8192u / cfg.y;
    for (uint k = tg.z * split; k < (tg.z+1u)*split; k += 64u) {
        auto a = x.slice<64,16>(k,0);
        const uint offset = n * 1024u + (k >> 3u) + (tid & 7u);
        if constexpr (Q8) {
            const uint2 packed = reinterpret_cast<device const uint2*>(w)[offset];
            const float2 s = float2(sb[offset >> 3u]);
            auto dst = reinterpret_cast<threadgroup bfloat4*>(tile) + 2u * tid;
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(packed.x)), float4(s.x), float4(s.y)));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(packed.y)), float4(s.x), float4(s.y)));
        } else {
            reinterpret_cast<threadgroup uint4*>(tile)[tid] = reinterpret_cast<device const uint4*>(w)[offset];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(a, b, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        auto pos = acc.get_multidimensional_index(i);
        const uint m = row + pos[1], c = col + pos[0];
        if (m >= first && c < 260u) partial[(tg.z * M + m)*260u + c] = acc[i];
    }
}

#define SF_HC_SPLIT(Q, NAME) template [[host_name(NAME)]] kernel void sf_mpp_hc_split<Q>(device bfloat*, \
    device const uchar*, device const bfloat2*, device const uchar*, device const bfloat2*, device float*, \
    constant uint2&, uint3, uint);
SF_HC_SPLIT(true, "sf_mpp_hc_split_q8")
SF_HC_SPLIT(false, "sf_mpp_hc_split_bf16")
#undef SF_HC_SPLIT

kernel void sf_mpp_hc_reduce(
    device const float* partial [[buffer(0)]],
    device bfloat*      rank    [[buffer(1)]],
    device float*       inj     [[buffer(2)]],
    constant uint2&     cfg     [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint row = group.y;
    float v = 0.f, g = 0.f;
    for (uint slice = 0u; slice < cfg.y; ++slice) {
        const uint at = (slice * cfg.x + row) * 260u + tid;
        v += partial[at];
        if (tid < 4u) g += partial[at + 256u];
    }
    rank[row*256u + tid] = bfloat(sf_silu(.25f * v));
    if (tid < 4u) inj[row*4u + tid] = float(bfloat(2.f * sf_sigmoid(.25f * g)));
}

// Interleave four stream panels in the B tile. The four gates for each
// channel are now local to one group and never enter global scratch.
template<int TM, bool Q8>
kernel void sf_mpp_hc_up(
    device const bfloat* u [[buffer(0)]],
    device bfloat* rank [[buffer(1)]],
    device const uchar* w [[buffer(2)]],
    device const bfloat2* sb [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    device bfloat* taps [[buffer(5)]],
    constant SfHcParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint first = tg.y * TM;
    const uint row = min(first, p.M - TM);
    const uint col = tg.x * 8u;
    threadgroup bfloat tile[32*64];
    threadgroup bfloat gates[TM*32];
    tensor<device bfloat, MatrixShape, tensor_inline> x(rank + row*256u, MatrixShape(256, TM));
    tensor<threadgroup bfloat, MatrixShape, tensor_inline> b(tile, MatrixShape(64, 32));
    constexpr auto desc = matmul2d_descriptor(TM, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(x.slice<64,TM>(0,0)), decltype(b), float>();
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0.f;
    for (uint k = 0; k < 256u; k += 64u) {
        #pragma unroll
        for (uint j = tid; j < 256u; j += 128u) {
            const uint n = col + ((j >> 3u) & 7u) + (j >> 6u)*2048u;
            const uint offset = n*32u + (k >> 3u) + (j & 7u);
            if constexpr (Q8) {
                const uint2 q = reinterpret_cast<device const uint2*>(w)[offset];
                const float2 t = float2(sb[offset >> 3]);
                auto dst = reinterpret_cast<threadgroup bfloat4*>(tile) + 2u*j;
                dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), float4(t.x), float4(t.y)));
                dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), float4(t.x), float4(t.y)));
            } else {
                reinterpret_cast<threadgroup uint4*>(tile)[j] = reinterpret_cast<device const uint4*>(w)[offset];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a = x.slice<64,TM>(k,0);
        op.run(a,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto pos = acc.get_multidimensional_index(i);
        gates[pos[1]*32u+pos[0]] = bfloat(sf_sigmoid(acc[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = tid; j < TM*8u; j += 128u) {
        const uint r = row + (j >> 3u), d = col + (j & 7u);
        if (r < first) continue;
        float mix = 0.f;
        #pragma unroll
        for (uint s = 0; s < 4u; ++s)
            mix = fma(float(gates[(j >> 3u)*32u+s*8u+(j & 7u)]), float(u[r*8192u+s*2048u+d]), mix);
        const bfloat v = bfloat(.25f*mix);
        out[r*2048u+d] = v;
        if (p.capture_slot < 5u) taps[(r*5u+p.capture_slot)*2048u+d] = v;
    }
}
#define SF_HC_UP(TM,Q,NAME) template [[host_name(NAME)]] kernel void sf_mpp_hc_up<TM,Q>(device const bfloat*, \
    device bfloat*, device const uchar*, device const bfloat2*, device bfloat*, device bfloat*, \
    constant SfHcParams&, uint2, uint);
SF_HC_UP(16,true,"sf_mpp_hc_up_q8_16")
SF_HC_UP(16,false,"sf_mpp_hc_up_bf16_16")
SF_HC_UP(64,true,"sf_mpp_hc_up_q8_64")
SF_HC_UP(64,false,"sf_mpp_hc_up_bf16_64")
#undef SF_HC_UP
