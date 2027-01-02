#include "sf_common.h"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Partition a top-8 routing into disjoint vector and tensor worklists.
// Each descriptor is {expert, first slot in CSR, rows, reserved}. There
// can be at most 256 vector descriptors and 8*M tensor descriptors.
// The slot array preserves rank for the final shared-first reduction.
kernel void sf_moe_m5_buckets(
    device const uint* ids [[buffer(0)]],
    device uint4* groups [[buffer(1)]],
    device uint* slots [[buffer(2)]],
    device uint4* grids [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]], // M, tensor tile rows, tensor threshold, reserved
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cursor[256];
    threadgroup atomic_uint next_slot, next_vec, next_mat;
    atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    if (!tid) {
        atomic_store_explicit(&next_slot, 0u, memory_order_relaxed);
        atomic_store_explicit(&next_vec, 0u, memory_order_relaxed);
        atomic_store_explicit(&next_mat, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cfg.x * 8u; i += 256u)
        atomic_fetch_add_explicit(&cursor[ids[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint vec = atomic_load_explicit(&next_vec, memory_order_relaxed);
        const uint mat = atomic_load_explicit(&next_mat, memory_order_relaxed);
        // Keep grids legal for empty buckets. Each consumer checks the count.
        groups[0] = uint4(vec, 0u, 0u, 0u);
        groups[257] = uint4(mat, 0u, cfg.x, 0u);
        grids[0] = uint4(64u, max(vec,1u), 1u, 0u);
        grids[1] = uint4(256u, max(vec,1u), 1u, 0u);
        grids[2] = uint4(16u, max(mat,1u), 1u, 0u);
        grids[3] = uint4(32u, max(mat,1u), 1u, 0u);
    }
    for (uint i = tid; i < cfg.x * 8u; i += 256u) {
        const uint dst = atomic_fetch_add_explicit(&cursor[ids[i]], 1u, memory_order_relaxed);
        slots[dst] = i;
    }
}

// A 25..64-token prompt uses vector dots up to eight routes per expert.
// Classify before concatenating prompts, so sharing the projection never
// moves a row to a different reduction. The dispatch has 256 threads.
kernel void sf_moe_m5_buckets_packed(
    device const uint* ids [[buffer(0)]],
    device uint4* groups [[buffer(1)]],
    device uint* slots [[buffer(2)]],
    device uint4* grids [[buffer(3)]],
    constant uint4& cfg [[buffer(4)]], // M, tile rows, threshold, spans
    device const uint4* spans [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cursor[16 * 256];
    threadgroup atomic_uint next_slot, next_vec, next_mat;
    for (uint s = 0; s < cfg.w; ++s)
        atomic_store_explicit(&cursor[s * 256u + tid], 0u, memory_order_relaxed);
    if (!tid) {
        atomic_store_explicit(&next_slot, 0u, memory_order_relaxed);
        atomic_store_explicit(&next_vec, 0u, memory_order_relaxed);
        atomic_store_explicit(&next_mat, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0; s < cfg.w; ++s) {
        const uint4 span = spans[s];
        for (uint j = tid; j < span.z * 8u; j += 256u)
            atomic_fetch_add_explicit(&cursor[s * 256u + ids[(span.y - spans[0].y) * 8u + j]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint vec = 0, mat = 0;
    for (uint s = 0; s < cfg.w; ++s) {
        const uint n = atomic_load_explicit(&cursor[s * 256u + tid], memory_order_relaxed);
        if (n < cfg.z) vec += n;
        else mat += n;
    }
    if (vec + mat) {
        const uint a = atomic_fetch_add_explicit(&next_slot, vec + mat, memory_order_relaxed);
        if (vec) {
            const uint dst = atomic_fetch_add_explicit(&next_vec, 1u, memory_order_relaxed);
            groups[1u + dst] = uint4(tid, a, vec, 0u);
        }
        if (mat) {
            const uint n = (mat + cfg.y - 1u) / cfg.y;
            const uint dst = atomic_fetch_add_explicit(&next_mat, n, memory_order_relaxed);
            for (uint j = 0; j < n; ++j) {
                const uint r = j * cfg.y;
                groups[258u + dst + j] = uint4(tid, a + vec + r, min(mat - r, cfg.y), 0u);
            }
        }
        uint v = a, m = a + vec;
        for (uint s = 0; s < cfg.w; ++s) {
            const uint k = s * 256u + tid;
            const uint n = atomic_load_explicit(&cursor[k], memory_order_relaxed);
            atomic_store_explicit(&cursor[k], n < cfg.z ? v : m, memory_order_relaxed);
            if (n < cfg.z) v += n;
            else m += n;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        const uint nv = atomic_load_explicit(&next_vec, memory_order_relaxed);
        const uint nm = atomic_load_explicit(&next_mat, memory_order_relaxed);
        const uint shared = (cfg.x + cfg.y - 1u) / cfg.y;
        groups[0] = uint4(nv, 0u, shared, 0u);
        groups[257] = uint4(nm, shared, cfg.x, 0u);
        grids[0] = uint4(64u, max(nv, (cfg.x + 255u) / 256u), 1u, 0u);
        grids[1] = uint4(256u, max(nv, 1u), 1u, 0u);
        grids[2] = uint4(16u, nm + shared, 1u, 0u);
        grids[3] = uint4(32u, nm + shared, 1u, 0u);
    }
    for (uint s = 0; s < cfg.w; ++s) {
        const uint4 span = spans[s];
        for (uint j = tid; j < span.z * 8u; j += 256u) {
            const uint i = (span.y - spans[0].y) * 8u + j;
            const uint dst = atomic_fetch_add_explicit(&cursor[s * 256u + ids[i]], 1u, memory_order_relaxed);
            slots[dst] = i;
        }
    }
}

// One group of four SIMD groups computes Rows x 64 outputs. For gate/up
// these are paired 32-column panels. Both inputs are BF16, and the
// accumulator remains in FP32 until the activation/weighting epilogue.
template<bool Up, uint Rows, uint Bits>
kernel void sf_moe_m5_mat(
    device const uint4* routed_x [[buffer(0)]],
    device const uchar* routed_w [[buffer(1)]],
    device const uchar* routed_side [[buffer(2)]],
    device const uint4* groups [[buffer(3)]],
    device const uint* slots [[buffer(4)]],
    device const float* weights [[buffer(5)]],
    device bfloat* routed_y [[buffer(6)]],
    device const uint4* shared_x [[buffer(7)]],
    device const uchar* shared_w [[buffer(8)]],
    device const uchar* shared_side [[buffer(9)]],
    device bfloat* shared_y [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    using namespace mpp::tensor_ops;
    using Ext = dextents<int32_t, 2>;
    constexpr uint K = Up ? 2048u : 512u;
    constexpr uint N = Up ? 1024u : 2048u;
    const uint4 meta = groups[257];
    if (tg.y >= meta.x + meta.y) return;
    const bool shared = tg.y < meta.y;
    const uint4 group = shared ? uint4(0u, tg.y * Rows, min(Rows, meta.z - tg.y * Rows), 0u)
                               : groups[258u + tg.y - meta.y];
    device const uint4* x = shared ? shared_x : routed_x;
    device const uchar* w = shared ? shared_w : routed_w;
    device const uchar* side = shared ? shared_side : routed_side;
    device bfloat* y = shared ? shared_y : routed_y;
    const uint col = tg.x * (Up ? 32u : 64u);

    // Reuse operand storage for the FP32 output tile after the K loop.
    // The 64x64 case requires 16 KiB of threadgroup memory in total.
    threadgroup uint4 data[Rows * 8u + 64u * 8u];
    threadgroup bfloat* buf = reinterpret_cast<threadgroup bfloat*>(data);
    tensor<threadgroup bfloat, Ext, tensor_inline> X(buf, Ext(64, Rows));
    tensor<threadgroup bfloat, Ext, tensor_inline> W(buf + Rows * 64u, Ext(64, 64));
    auto a = X.slice<64,Rows>(0,0);
    auto b = W.slice<64,64>(0,0);
    constexpr auto desc = matmul2d_descriptor(Rows,64,64,false,true,false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto result = op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < result.get_capacity(); ++i)
        if (result.is_valid_element(i)) result[i] = 0.0f;

    // Each set of eight lanes gathers a 64-wide strip from its assigned
    // activation row. Clamp the tail to a real row and mask only stores.
    uint xbase[(Rows + 15u) / 16u];
    #pragma unroll
    for (uint r = 0; r < (Rows + 15u) / 16u; ++r) {
        const uint index = group.y + min(tid / 8u + r * 16u, group.z - 1u);
        const uint slot = shared ? index : slots[index];
        xbase[r] = (Up && !shared ? slot >> 3u : slot) * (K / 8u) + tid % 8u;
    }
    for (uint k = 0; k < K; k += 64u) {
        #pragma unroll
        for (uint r = 0; r < (Rows + 15u) / 16u; ++r)
            if (Rows >= 16u || tid < 64u) data[tid + r * 128u] = x[xbase[r] + k / 8u];
        #pragma unroll
        for (uint j = tid; j < 512u; j += 128u) {
            const uint c = j / 8u;
            const uint n = group.x * N + col + (Up ? c % 32u + (c / 32u) * 512u : c);
            const uint index = n * K + k + (j % 8u) * 8u;
            const uint dst = Rows * 8u + j;
            if (Bits == 12u) {
                data[dst] = sf_moe_ll12(w, side, index / 8u);
            } else if (Bits == 8u) {
                const float2 s = float2(reinterpret_cast<device const bfloat2*>(side)[index / 64u]);
                const uint2 q = reinterpret_cast<device const uint2*>(w)[index / 8u];
                const bfloat4 lo = bfloat4(fma(float4(as_type<uchar4>(q.x)), float4(s.x), float4(s.y)));
                const bfloat4 hi = bfloat4(fma(float4(as_type<uchar4>(q.y)), float4(s.x), float4(s.y)));
                data[dst] = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
            } else {
                data[dst] = reinterpret_cast<device const uint4*>(w)[index / 8u];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(a,b,result);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* tile = reinterpret_cast<threadgroup float*>(data);
    tensor<threadgroup float, Ext, tensor_inline> T(tile, Ext(64, Rows));
    auto out = T.slice<64,Rows>(0,0);
    result.store(out);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint Width = Up ? 32u : 64u;
    for (uint j = tid; j < group.z * Width; j += 128u) {
        const uint slot = shared ? group.y + j / Width : slots[group.y + j / Width];
        const uint c = j % Width;
        const uint i = (j / Width) * 64u + c;
        const bfloat v = Up ? bfloat(float(bfloat(sf_silu(tile[i]))) * float(bfloat(tile[i + 32u])))
                            : shared ? bfloat(tile[i]) : bfloat(float(bfloat(tile[i])) * weights[slot]);
        y[slot * (Up ? 512u : 2048u) + col + c] = v;
    }
}

#define SF_MOE_M5_MAT(Name, Up, Rows, Bits) \
template [[host_name(Name)]] kernel void sf_moe_m5_mat<Up, Rows, Bits>( \
    device const uint4*, device const uchar*, device const uchar*, device const uint4*, \
    device const uint*, device const float*, device bfloat*, device const uint4*, \
    device const uchar*, device const uchar*, device bfloat*, uint2, uint)
#define SF_MOE_M5_PAIR(Format, Bits, Rows) \
    SF_MOE_M5_MAT("sf_moe_m5_mat_up_" Format "_" #Rows, true, Rows, Bits); \
    SF_MOE_M5_MAT("sf_moe_m5_mat_down_" Format "_" #Rows, false, Rows, Bits)
#define SF_MOE_M5_SET(Format, Bits) \
    SF_MOE_M5_PAIR(Format, Bits, 8); \
    SF_MOE_M5_PAIR(Format, Bits, 16); \
    SF_MOE_M5_PAIR(Format, Bits, 32); \
    SF_MOE_M5_PAIR(Format, Bits, 64)
SF_MOE_M5_SET("q8", 8);
SF_MOE_M5_SET("ll12", 12);
SF_MOE_M5_SET("bf16", 16);
#undef SF_MOE_M5_SET
#undef SF_MOE_M5_PAIR
#undef SF_MOE_M5_MAT
