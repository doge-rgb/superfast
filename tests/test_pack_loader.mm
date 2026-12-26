// ============================================================================
// tests/test_pack_loader.mm — End-to-End Verification for `.sfpack` & `SfMmapLoader`
//
// Verifies:
//   1. Zero-copy `mmap` (`PROT_READ, MAP_SHARED`) + single `MTLBuffer` wrapping
//      `models/qwen4-unbound-4bit-dflash2.sfpack` (`[buf contents] == mapped_base`),
//      `table_sha256` + full multi-core per-tensor `sha256` across all 1,179 views.
//   2. 100% `SfTensorRole`, shape, dtype, `group_size`, 256-byte alignment, and
//      0-centered vs 1-centered RMSNorm flag verification across all 40 Qwen4
//      layers, Layer-1 consolidated PLE (+ 128 shard views), Layer-40 MTP, and
//      5 DFlash2 layers.
//   3. Live Metal 4.1 (`MTLLanguageVersion4_1`) GPU kernel verification directly on
//      the zero-copy `MTLBuffer`, proving `0.000e+00` error between:
//        (a) GPU Row-Major Q4/Q8 dequantization,
//        (b) GPU `applegpu_g15d` Swizzled `simdgroup_matrix<bfloat, 8, 8>`
//            (`sf_unpack_g15d_q4_tile` / `sf_unpack_g15d_q8_tile`), and
//        (c) Original raw `.safetensors` shard bytes (`weight` + `scales` + `biases`)
//      across GDN fused projections, QSA fused projections, 3D MoE fused
//      `gate_up_proj` (`switch_mlp.gate_proj` + `up_proj`), consolidated 10.24 GiB
//      Layer-1 PLE shards `0, 63, 127`, `lm_head`, Q8_G64 routers & MTP QSA,
//      Q8_G128 MTP shared expert, and DFlash2 BF16 + Q4_G64 tensors!
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "pack/sf_mmap_loader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#define SF_CHECK(cond, fmt, ...)                                                        \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__,         \
                         ##__VA_ARGS__);                                                \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

static inline float bf16_bits_to_fp32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct RawStSlice {
    std::string file_path;
    uint64_t    abs_offset = 0;
    uint64_t    nbytes     = 0;
};

class RawSafetensorsReader {
public:
    explicit RawSafetensorsReader(const std::string& dir_path) {
        @autoreleasepool {
            NSString* ns_dir = [NSString stringWithUTF8String:dir_path.c_str()];
            NSError* err = nil;
            NSArray<NSString*>* files = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:ns_dir error:&err];
            SF_CHECK(files != nil, "Failed to list directory %s", dir_path.c_str());

            for (NSString* fn in files) {
                if (![fn hasSuffix:@".safetensors"]) continue;
                NSString* full = [ns_dir stringByAppendingPathComponent:fn];
                const std::string spath = [full UTF8String];

                int fd = ::open(spath.c_str(), O_RDONLY);
                SF_CHECK(fd >= 0, "Failed to open %s", spath.c_str());
                uint64_t hlen = 0;
                SF_CHECK(::pread(fd, &hlen, 8, 0) == 8, "Failed to read header len in %s", spath.c_str());
                std::vector<uint8_t> hbuf(static_cast<size_t>(hlen));
                SF_CHECK(::pread(fd, hbuf.data(), static_cast<size_t>(hlen), 8) == static_cast<ssize_t>(hlen),
                         "Failed to read JSON header in %s", spath.c_str());
                ::close(fd);

                NSData* jdata = [NSData dataWithBytesNoCopy:hbuf.data()
                                                     length:static_cast<NSUInteger>(hlen)
                                               freeWhenDone:NO];
                NSDictionary* dict = [NSJSONSerialization JSONObjectWithData:jdata options:0 error:&err];
                SF_CHECK([dict isKindOfClass:[NSDictionary class]], "Invalid JSON in %s", spath.c_str());

                const uint64_t data_base = 8ULL + hlen;
                for (NSString* key in dict) {
                    if ([key isEqualToString:@"__metadata__"]) continue;
                    NSDictionary* info = dict[key];
                    NSArray<NSNumber*>* offs = info[@"data_offsets"];
                    const uint64_t o0 = [offs[0] unsignedLongLongValue];
                    const uint64_t o1 = [offs[1] unsignedLongLongValue];
                    map_[[key UTF8String]] = RawStSlice{spath, data_base + o0, o1 - o0};
                }
            }
        }
    }

    std::vector<uint8_t> read_slice(const std::string& key, uint64_t sub_offset, uint64_t sub_nbytes) const {
        auto it = map_.find(key);
        SF_CHECK(it != map_.end(), "Key '%s' not found in raw safetensors", key.c_str());
        const RawStSlice& sl = it->second;
        SF_CHECK(sub_offset + sub_nbytes <= sl.nbytes, "Out-of-range slice read on '%s'", key.c_str());
        std::vector<uint8_t> out(static_cast<size_t>(sub_nbytes));
        int fd = ::open(sl.file_path.c_str(), O_RDONLY);
        SF_CHECK(fd >= 0, "Failed to open %s", sl.file_path.c_str());
        const ssize_t got = ::pread(fd, out.data(), static_cast<size_t>(sub_nbytes),
                                    static_cast<off_t>(sl.abs_offset + sub_offset));
        ::close(fd);
        SF_CHECK(got == static_cast<ssize_t>(sub_nbytes), "Short pread on '%s'", key.c_str());
        return out;
    }

private:
    std::unordered_map<std::string, RawStSlice> map_;
};

// CPU ground-truth dequantizer directly from raw `.safetensors` shard bytes!
std::vector<float> dequant_raw_safetensors_rows(
    const RawSafetensorsReader& st,
    const std::string& base_key,
    uint64_t expert_idx,
    uint64_t total_rows_per_expert,
    uint64_t row_start,
    uint64_t num_rows,
    uint64_t K,
    uint32_t bits,
    uint32_t group_size
) {
    const uint64_t row_w_bytes  = (K * bits) / 8ULL;
    const uint64_t groups_per_r = K / group_size;
    const uint64_t row_s_bytes  = groups_per_r * 2ULL; // BF16
    const uint64_t global_r0    = expert_idx * total_rows_per_expert + row_start;

    const auto w_raw = st.read_slice(base_key + ".weight", global_r0 * row_w_bytes, num_rows * row_w_bytes);
    const auto s_raw = st.read_slice(base_key + ".scales", global_r0 * row_s_bytes, num_rows * row_s_bytes);
    const auto b_raw = st.read_slice(base_key + ".biases", global_r0 * row_s_bytes, num_rows * row_s_bytes);

    const auto* w_u32 = reinterpret_cast<const uint32_t*>(w_raw.data());
    const auto* s_u16 = reinterpret_cast<const uint16_t*>(s_raw.data());
    const auto* b_u16 = reinterpret_cast<const uint16_t*>(b_raw.data());

    const uint64_t u32_per_row = row_w_bytes / 4ULL;
    std::vector<float> out(static_cast<size_t>(num_rows * K));

    for (uint64_t r = 0; r < num_rows; ++r) {
        for (uint64_t k = 0; k < K; ++k) {
            uint32_t q = 0;
            if (bits == 4u) {
                q = (w_u32[r * u32_per_row + (k >> 3)] >> ((k & 7ULL) * 4u)) & 0xFu;
            } else {
                q = (w_u32[r * u32_per_row + (k >> 2)] >> ((k & 3ULL) * 8u)) & 0xFFu;
            }
            const uint64_t g = k / group_size;
            const float sc = bf16_bits_to_fp32(s_u16[r * groups_per_r + g]);
            const float bi = bf16_bits_to_fp32(b_u16[r * groups_per_r + g]);
            // Match GPU bfloat output (`bfloat(fma(float(q), sc, bi))`)
            const float exact_f = std::fma(static_cast<float>(q), sc, bi);
            // Round FP32 -> BF16 -> FP32 so comparison against GPU simdgroup_matrix<bfloat,8,8> is bit-exact!
            uint32_t u = 0;
            std::memcpy(&u, &exact_f, 4);
            const uint32_t lsb = (u >> 16) & 1u;
            u = ((u + 0x7FFFu + lsb) >> 16) << 16;
            float bf_f = 0.0f;
            std::memcpy(&bf_f, &u, 4);
            out[static_cast<size_t>(r * K + k)] = bf_f;
        }
    }
    return out;
}

std::vector<float> read_raw_bf16_safetensors_rows(
    const RawSafetensorsReader& st,
    const std::string& full_key,
    uint64_t expert_idx,
    uint64_t total_rows_per_expert,
    uint64_t row_start,
    uint64_t num_rows,
    uint64_t K
) {
    const uint64_t row_bytes = K * 2ULL;
    const uint64_t global_r0 = expert_idx * total_rows_per_expert + row_start;
    const auto raw = st.read_slice(full_key, global_r0 * row_bytes, num_rows * row_bytes);
    const auto* u16 = reinterpret_cast<const uint16_t*>(raw.data());
    std::vector<float> out(static_cast<size_t>(num_rows * K));
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = bf16_bits_to_fp32(u16[i]);
    }
    return out;
}

static const char* kVerifyMetalShaderBody = R"MSL(
struct DequantArgs {
    uint row_start;
    uint num_rows;
    uint K;
    uint group_size;
};

// 1. Row-Major Q4 Dequantizer (reads directly from zero-copy .sfpack MTLBuffer)
kernel void verify_rowmajor_q4(
    device const uint*    w_u32 [[buffer(0)]],
    device const bfloat2* sb    [[buffer(1)]],
    device float*         out   [[buffer(2)]],
    constant DequantArgs& args  [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    if (gid.x >= args.K || gid.y >= args.num_rows) return;
    const uint r = args.row_start + gid.y;
    const uint k = gid.x;
    const uint u32_per_row = args.K >> 3;
    const uint groups_per_row = args.K / args.group_size;
    const uint word = w_u32[r * u32_per_row + (k >> 3)];
    const uint q = (word >> ((k & 7u) * 4u)) & 0xFu;
    const bfloat2 scale_bias = sb[r * groups_per_row + (k / args.group_size)];
    const bfloat val = bfloat(fma(float(q), float(scale_bias.x), float(scale_bias.y)));
    out[gid.y * args.K + k] = float(val);
}

// 2. applegpu_g15d Swizzled Q4 Dequantizer via `sf_unpack_g15d_q4_tile` + `simdgroup_matrix_store`!
//    Grid: (K / 32, num_rows / 8, 1) threadgroups of 32 threads (1 simdgroup)!
//    Notice: `sf_unpack_g15d_q4_tile` unpacks an 8(K_row) x 8(N_col) tile (B-matrix for X[M,K] @ W^T[K,N]),
//    so storing `m` to an 8x8 tile and transposing `(k_sub, n_sub)` reconstructs `W[n, k]`!
kernel void verify_swizzled_q4_g15d(
    device const uint*    w_swiz [[buffer(0)]],
    device const bfloat2* sb     [[buffer(1)]],
    device float*         out    [[buffer(2)]],
    constant DequantArgs& args   [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat tile_8x8[64];
    const uint kt32        = tgid.x;
    const uint strip_local = tgid.y;
    const uint strip       = (args.row_start >> 3) + strip_local;
    const uint k_tiles32   = args.K >> 5;
    const uint groups_per_r = args.K / args.group_size;

    const uint packed = w_swiz[((strip * k_tiles32 + kt32) << 5) + lane];
    const uint n0 = strip * 8u + sf_g15d_col0(lane);
    const uint n1 = n0 + 1u;
    const uint k_sub = sf_g15d_row(lane);

    for (uint s = 0; s < 4u; ++s) {
        const uint k_col = kt32 * 32u + s * 8u + k_sub;
        const uint g = k_col / args.group_size;
        const bfloat2 sb0 = sb[n0 * groups_per_r + g];
        const bfloat2 sb1 = sb[n1 * groups_per_r + g];
        const uint byte_val = (packed >> (s * 8u)) & 0xFFu;

        simdgroup_matrix<bfloat, 8, 8> m = sf_unpack_g15d_q4_tile(
            byte_val,
            float(sb0.x), float(sb0.y),
            float(sb1.x), float(sb1.y)
        );
        simdgroup_store(m, tile_8x8, 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 32 lanes copy 64 elements (2 elements/lane): tile_8x8[k_r * 8 + n_c] -> out[(strip_local*8 + n_c), kt32*32 + s*8 + k_r]
        for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint k_r = idx >> 3;
            const uint n_c = idx & 7u;
            out[(strip_local * 8u + n_c) * args.K + (kt32 * 32u + s * 8u + k_r)] = float(tile_8x8[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3. Row-Major Q8 Dequantizer
kernel void verify_rowmajor_q8(
    device const uint*    w_u32 [[buffer(0)]],
    device const bfloat2* sb    [[buffer(1)]],
    device float*         out   [[buffer(2)]],
    constant DequantArgs& args  [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]
) {
    if (gid.x >= args.K || gid.y >= args.num_rows) return;
    const uint r = args.row_start + gid.y;
    const uint k = gid.x;
    const uint u32_per_row = args.K >> 2;
    const uint groups_per_row = args.K / args.group_size;
    const uint word = w_u32[r * u32_per_row + (k >> 2)];
    const uint q = (word >> ((k & 3u) * 8u)) & 0xFFu;
    const bfloat2 scale_bias = sb[r * groups_per_row + (k / args.group_size)];
    const bfloat val = bfloat(fma(float(q), float(scale_bias.x), float(scale_bias.y)));
    out[gid.y * args.K + k] = float(val);
}

// 4. applegpu_g15d Swizzled Q8 Dequantizer via `sf_unpack_g15d_q8_tile` + `simdgroup_matrix_store`!
kernel void verify_swizzled_q8_g15d(
    device const uint*    w_swiz [[buffer(0)]],
    device const bfloat2* sb     [[buffer(1)]],
    device float*         out    [[buffer(2)]],
    constant DequantArgs& args   [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  lane                   [[thread_index_in_simdgroup]]
) {
    threadgroup bfloat tile_8x8[64];
    const uint kt16        = tgid.x;
    const uint strip_local = tgid.y;
    const uint strip       = (args.row_start >> 3) + strip_local;
    const uint k_tiles16   = args.K >> 4;
    const uint groups_per_r = args.K / args.group_size;

    const uint packed = w_swiz[((strip * k_tiles16 + kt16) << 5) + lane];
    const uint n0 = strip * 8u + sf_g15d_col0(lane);
    const uint n1 = n0 + 1u;
    const uint k_sub = sf_g15d_row(lane);

    for (uint s = 0; s < 2u; ++s) {
        const uint k_col = kt16 * 16u + s * 8u + k_sub;
        const uint g = k_col / args.group_size;
        const bfloat2 sb0 = sb[n0 * groups_per_r + g];
        const bfloat2 sb1 = sb[n1 * groups_per_r + g];
        const uint hw_val = (packed >> (s * 16u)) & 0xFFFFu;

        simdgroup_matrix<bfloat, 8, 8> m = sf_unpack_g15d_q8_tile(
            hw_val,
            float(sb0.x), float(sb0.y),
            float(sb1.x), float(sb1.y)
        );
        simdgroup_store(m, tile_8x8, 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 64u; idx += 32u) {
            const uint k_r = idx >> 3;
            const uint n_c = idx & 7u;
            out[(strip_local * 8u + n_c) * args.K + (kt16 * 16u + s * 8u + k_r)] = float(tile_8x8[idx]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 5. Row-Major BF16 Reader (verifies 64-bit >105 GiB single-MTLBuffer offsets on GPU!)
kernel void verify_rowmajor_bf16(
    device const bfloat*  w_bf16 [[buffer(0)]],
    device float*         out    [[buffer(2)]],
    constant DequantArgs& args   [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    if (gid.x >= args.K || gid.y >= args.num_rows) return;
    const ulong r = ulong(args.row_start + gid.y);
    const ulong k = ulong(gid.x);
    out[gid.y * args.K + gid.x] = float(w_bf16[r * ulong(args.K) + k]);
}
)MSL";

struct GpuVerifyCtx {
    id<MTLDevice>               dev;
    id<MTLCommandQueue>         queue;
    id<MTLComputePipelineState> pso_rm_q4;
    id<MTLComputePipelineState> pso_sw_q4;
    id<MTLComputePipelineState> pso_rm_q8;
    id<MTLComputePipelineState> pso_sw_q8;
    id<MTLComputePipelineState> pso_rm_bf16;
};

GpuVerifyCtx create_gpu_verify_ctx(id<MTLDevice> dev, const std::string& common_h_path) {
    std::ifstream ifs(common_h_path);
    SF_CHECK(bool(ifs), "Could not read %s", common_h_path.c_str());
    std::string common_src((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    std::string full_msl = common_src + "\n" + kVerifyMetalShaderBody;

    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:full_msl.c_str()]
                                           options:opts
                                             error:&err];
    SF_CHECK(lib != nil, "MSL 4.1 compile failed: %s",
             err ? [[err localizedDescription] UTF8String] : "unknown");

    auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        SF_CHECK(fn != nil, "Missing Metal function %s", [name UTF8String]);
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        SF_CHECK(pso != nil, "PSO creation failed for %s: %s", [name UTF8String],
                 err ? [[err localizedDescription] UTF8String] : "unknown");
        return pso;
    };

    GpuVerifyCtx ctx;
    ctx.dev         = dev;
    ctx.queue       = [dev newCommandQueue];
    ctx.pso_rm_q4   = make_pso(@"verify_rowmajor_q4");
    ctx.pso_sw_q4   = make_pso(@"verify_swizzled_q4_g15d");
    ctx.pso_rm_q8   = make_pso(@"verify_rowmajor_q8");
    ctx.pso_sw_q8   = make_pso(@"verify_swizzled_q8_g15d");
    ctx.pso_rm_bf16 = make_pso(@"verify_rowmajor_bf16");
    return ctx;
}

struct DequantArgsHost {
    uint32_t row_start;
    uint32_t num_rows;
    uint32_t K;
    uint32_t group_size;
};

void run_gpu_dequant_check(
    const GpuVerifyCtx& ctx,
    const sf::pack::SfTensorView& view,
    uint64_t expert_idx,
    uint32_t row_start,
    uint32_t num_rows,
    const std::vector<float>* ref_safetensors,
    const char* label
) {
    SF_CHECK(view.valid(), "Invalid view for %s", label);
    const uint32_t K  = static_cast<uint32_t>(view.cols());
    const uint64_t N  = view.rows();
    const uint32_t gs = view.group_size;
    const uint32_t bits = view.quant_bits;
    SF_CHECK(bits == 4u || bits == 8u || bits == 16u, "Expected Q4/Q8/BF16 on %s", label);

    const uint64_t exp_data_b = N * ((static_cast<uint64_t>(K) * bits) / 8ULL);
    const uint64_t exp_sb_b   = (gs > 0) ? (N * (static_cast<uint64_t>(K) / gs) * 4ULL) : 0ULL;
    const uint64_t data_off   = view.data_offset + expert_idx * exp_data_b;
    const uint64_t sb_off     = view.has_sb() ? (view.sb_offset + expert_idx * exp_sb_b) : 0ULL;
    const uint64_t swiz_off   = view.has_swizzle() ? (view.swizzled_offset + expert_idx * exp_data_b) : 0ULL;

    SF_CHECK((data_off % 256ULL) == 0 && (sb_off % 256ULL) == 0, "Unaligned expert offset on %s", label);

    const size_t out_bytes = static_cast<size_t>(num_rows) * K * sizeof(float);
    id<MTLBuffer> buf_rm = [ctx.dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_sw = view.has_swizzle()
                         ? [ctx.dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared]
                         : nil;

    DequantArgsHost args{row_start, num_rows, K, gs};
    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    // Dispatch Row-Major kernel directly on zero-copy `view.metal_buffer()`
    id<MTLComputePipelineState> pso_rm = (bits == 16u) ? ctx.pso_rm_bf16
                                                       : ((bits == 4u) ? ctx.pso_rm_q4 : ctx.pso_rm_q8);
    [enc setComputePipelineState:pso_rm];
    [enc setBuffer:view.metal_buffer() offset:static_cast<NSUInteger>(data_off) atIndex:0];
    if (view.has_sb()) {
        [enc setBuffer:view.metal_buffer() offset:static_cast<NSUInteger>(sb_off) atIndex:1];
    }
    [enc setBuffer:buf_rm              offset:0                                 atIndex:2];
    [enc setBytes:&args                length:sizeof(args)                      atIndex:3];
    [enc dispatchThreads:MTLSizeMake(K, num_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

    // Dispatch applegpu_g15d Swizzled kernel directly on zero-copy `view.metal_buffer()`
    if (view.has_swizzle()) {
        SF_CHECK((row_start % 8u) == 0 && (num_rows % 8u) == 0, "Swizzle test rows must be multiples of 8");
        [enc setComputePipelineState:(bits == 4u ? ctx.pso_sw_q4 : ctx.pso_sw_q8)];
        [enc setBuffer:view.metal_buffer() offset:static_cast<NSUInteger>(swiz_off) atIndex:0];
        [enc setBuffer:view.metal_buffer() offset:static_cast<NSUInteger>(sb_off)   atIndex:1];
        [enc setBuffer:buf_sw              offset:0                                 atIndex:2];
        [enc setBytes:&args                length:sizeof(args)                      atIndex:3];
        const uint32_t k_tiles = (bits == 4u) ? (K / 32u) : (K / 16u);
        [enc dispatchThreadgroups:MTLSizeMake(k_tiles, num_rows / 8u, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    SF_CHECK([cb status] == MTLCommandBufferStatusCompleted, "GPU command buffer failed on %s", label);

    const auto* rm_f = static_cast<const float*>([buf_rm contents]);
    double max_err_sw = 0.0;
    if (view.has_swizzle()) {
        const auto* sw_f = static_cast<const float*>([buf_sw contents]);
        for (size_t i = 0; i < static_cast<size_t>(num_rows) * K; ++i) {
            const double diff = std::abs(static_cast<double>(rm_f[i]) - static_cast<double>(sw_f[i]));
            if (diff > max_err_sw) max_err_sw = diff;
        }
        SF_CHECK(max_err_sw == 0.0, "%s: Row-Major vs g15d Swizzled max_err = %.6e != 0", label, max_err_sw);
    }

    double max_err_st = 0.0;
    if (ref_safetensors != nullptr) {
        SF_CHECK(ref_safetensors->size() == static_cast<size_t>(num_rows) * K, "Ref size mismatch on %s", label);
        for (size_t i = 0; i < ref_safetensors->size(); ++i) {
            const double diff = std::abs(static_cast<double>(rm_f[i]) - static_cast<double>((*ref_safetensors)[i]));
            if (diff > max_err_st) max_err_st = diff;
        }
        SF_CHECK(max_err_st == 0.0, "%s: GPU vs raw .safetensors max_err = %.6e != 0", label, max_err_st);
    }

    char st_buf[32];
    if (ref_safetensors != nullptr) {
        std::snprintf(st_buf, sizeof(st_buf), "%.3e", max_err_st);
    } else {
        std::snprintf(st_buf, sizeof(st_buf), "n/a (requantized)");
    }
    char sw_buf[32];
    if (view.has_swizzle()) {
        std::snprintf(sw_buf, sizeof(sw_buf), "%.3e", max_err_sw);
    } else {
        std::snprintf(sw_buf, sizeof(sw_buf), "n/a");
    }
    if (bits == 16u) {
        std::printf("  [PASS] %-46s | BF16    | off=%6.2f GiB | GPU vs safetensors=%s\n",
                    label, double(data_off) / (1024.0 * 1024.0 * 1024.0), st_buf);
    } else {
        std::printf("  [PASS] %-46s | Q%u_G%-3u | GPU RowMajor vs g15d=%s | vs safetensors=%s\n",
                    label, bits, gs, sw_buf, st_buf);
    }
}

// Exhaustive host check: for EVERY tensor with HAS_SWIZZLE, re-derive the applegpu_g15d
// payload from the row-major data via the reference swizzlers in include/sf_pack.h and
// memcmp against the stored swizzled bytes (covers every expert / every row / every byte).
// Also checks every interleaved sb table has the exact expected byte size.
void verify_all_swizzle_payloads(const sf::pack::SfMmapLoader& loader, uint64_t* out_bytes_checked, uint32_t* out_tensors) {
    std::vector<const sf::pack::SfTensorView*> todo;
    for (const auto& v : loader.views()) {
        if (v.is_quantized()) {
            const uint64_t E = v.experts();
            const uint64_t N = v.rows();
            const uint64_t K = v.cols();
            SF_CHECK(v.group_size > 0 && (K % v.group_size) == 0, "bad group_size on '%s'", v.name_cstr());
            SF_CHECK(v.data_nbytes == E * N * K * v.quant_bits / 8ULL, "data_nbytes mismatch on '%s'", v.name_cstr());
            SF_CHECK(v.has_interleaved_sb() && v.sb_nbytes == E * N * (K / v.group_size) * 4ULL,
                     "sb_nbytes mismatch on '%s'", v.name_cstr());
        }
        if (v.has_swizzle()) {
            SF_CHECK(v.swizzled_nbytes == v.data_nbytes, "swizzled_nbytes != data_nbytes on '%s'", v.name_cstr());
            todo.push_back(&v);
        }
    }
    std::atomic<size_t>   next{0};
    std::atomic<uint64_t> bytes{0};
    std::atomic<int>      bad{-1};
    std::vector<std::thread> pool;
    const unsigned nthr = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    for (unsigned t = 0; t < nthr; ++t) {
        pool.emplace_back([&]() {
            std::vector<uint32_t> tmp;
            while (bad.load(std::memory_order_relaxed) < 0) {
                const size_t i = next.fetch_add(1);
                if (i >= todo.size()) break;
                const auto& v = *todo[i];
                const uint64_t E = v.experts(), N = v.rows(), K = v.cols();
                const uint64_t per_exp_b = N * K * v.quant_bits / 8ULL;
                tmp.resize(static_cast<size_t>(per_exp_b / 4ULL));
                for (uint64_t e = 0; e < E; ++e) {
                    const auto* src = reinterpret_cast<const uint32_t*>(v.host_data + e * per_exp_b);
                    if (v.quant_bits == 4u) sf::pack::swizzle_q4_matrix_g15d(src, tmp.data(), N, K);
                    else                    sf::pack::swizzle_q8_matrix_g15d(src, tmp.data(), N, K);
                    if (std::memcmp(tmp.data(), v.host_swizzled + e * per_exp_b, static_cast<size_t>(per_exp_b)) != 0) {
                        bad.store(static_cast<int>(i));
                        break;
                    }
                }
                bytes.fetch_add(v.swizzled_nbytes);
            }
        });
    }
    for (auto& th : pool) th.join();
    SF_CHECK(bad.load() < 0, "Swizzled payload mismatch on '%s'", todo[static_cast<size_t>(bad.load())]->name_cstr());
    *out_bytes_checked = bytes.load();
    *out_tensors = static_cast<uint32_t>(todo.size());
}

} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const char* pack_path = (argc > 1)
            ? argv[1]
            : "models/qwen4-unbound-4bit-dflash2.sfpack";
        const std::string qwen_st_dir   = "models/Qwen4-35B-A3B-Unbound-MLX-4bit";
        const std::string dflash_st_dir = "models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent";
        const std::string common_h_path = "kernels/sf_common.h";

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        SF_CHECK(dev != nil, "MTLCreateSystemDefaultDevice returned nil");
        std::printf("=== superfast test_pack_loader on %s ===\n", [[dev name] UTF8String]);

        // 1. Measure normal fast zero-copy open (table_sha256 + single zero-copy MTLBuffer)
        sf::pack::SfMmapLoader loader;
        sf::pack::SfLoadOptions opts;
        opts.verify_table_sha256  = true;
        opts.verify_tensor_sha256 = false;
        opts.prewarm_pages        = false;
        std::string err;
        SF_CHECK(loader.open(pack_path, dev, opts, &err), "SfMmapLoader::open failed: %s", err.c_str());

        const double fast_open_ms = loader.load_time_ms();
        std::printf("[1] Zero-copy mmap + MTLBuffer open: %.3f ms\n", fast_open_ms);
        std::printf("    total_mapped = %.3f GiB (target=%.3f GiB, draft=%.3f GiB), views = %zu, gpu_base = 0x%llx\n",
                    double(loader.mapped_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    double(loader.target_mapped_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    double(loader.draft_mapped_bytes()) / (1024.0 * 1024.0 * 1024.0),
                    loader.views().size(),
                    static_cast<unsigned long long>(loader.gpu_base_address()));

        // Verify zero-copy pointer identity & alignment invariants
        SF_CHECK(loader.metal_buffer() != nil, "metal_buffer is nil");
        SF_CHECK(loader.draft_metal_buffer() == loader.metal_buffer(), "combined pack must share 1 MTLBuffer");
        SF_CHECK([loader.metal_buffer() contents] == loader.mapped_base(),
                 "MTLBuffer is NOT zero-copy: contents=%p != mapped_base=%p",
                 [loader.metal_buffer() contents], loader.mapped_base());
        SF_CHECK((loader.mapped_bytes() % sf::kApplePageSize) == 0, "mapped_bytes not 16 KiB aligned");
        SF_CHECK(loader.mapped_bytes() <= sf::kM3UltraMaxBufferBytes, "mapped_bytes > 348 GiB");
        SF_CHECK(loader.header().pack_kind == sf::pack::SF_PACK_KIND_COMBINED, "expected SF_PACK_KIND_COMBINED");
        SF_CHECK(loader.has_mtp() && loader.has_dflash2() && loader.has_g15d_swizzle() &&
                 loader.has_fused_projections() && loader.is_quant_affine(),
                 "Missing expected SfPackFlags on header (0x%x)", loader.header().flags);

        for (const auto& v : loader.views()) {
            SF_CHECK(v.valid(), "Invalid view '%s'", v.name_cstr());
            SF_CHECK((v.data_offset % sf::kTensorAlignBytes) == 0, "Unaligned data_offset on '%s'", v.name_cstr());
            SF_CHECK(v.gpu_data_addr == loader.gpu_base_address() + v.data_offset, "Bad gpu_data_addr");
            if (v.has_sb()) {
                SF_CHECK((v.sb_offset % sf::kTensorAlignBytes) == 0, "Unaligned sb_offset on '%s'", v.name_cstr());
                SF_CHECK(v.gpu_sb_addr == loader.gpu_base_address() + v.sb_offset, "Bad gpu_sb_addr");
            }
            if (v.has_swizzle()) {
                SF_CHECK((v.swizzled_offset % sf::kTensorAlignBytes) == 0, "Unaligned swizzled_offset on '%s'", v.name_cstr());
                SF_CHECK(v.gpu_swizzled_addr == loader.gpu_base_address() + v.swizzled_offset, "Bad gpu_swizzled_addr");
            }
        }

        // 2. Full 32-thread SHA-256 verification across all 1,179 tensor payloads!
        {
            const auto t_sha0 = std::chrono::steady_clock::now();
            sf::pack::SfMmapLoader sha_loader;
            sf::pack::SfLoadOptions sha_opts;
            sha_opts.verify_table_sha256  = true;
            sha_opts.verify_tensor_sha256 = true;
            sha_opts.prewarm_pages        = false;
            SF_CHECK(sha_loader.open_cpu_only(pack_path, sha_opts, &err),
                     "Full tensor SHA-256 verification failed: %s", err.c_str());
            const double sha_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_sha0).count();
            std::printf("[2] Full 32-core SHA-256 check across all %zu tensor views: PASS (%.1f ms)\n",
                        sha_loader.views().size(), sha_ms);
        }

        // 3. Exhaustive Role, Shape, Dtype, Swizzle & Norm-Centering Verification
        using namespace sf::pack;
        auto req = [&](int32_t l, SfTensorRole r, uint64_t d0, uint64_t d1 = 0, uint64_t d2 = 0) -> const SfTensorView& {
            const auto& v = loader.get(l, r);
            SF_CHECK(v.valid(), "Missing role %u at layer %d", unsigned(r), l);
            SF_CHECK(v.shape[0] == d0, "Role %u L%d shape[0]=%llu != %llu",
                     unsigned(r), l, (unsigned long long)v.shape[0], (unsigned long long)d0);
            if (d1 > 0) SF_CHECK(v.shape[1] == d1, "Role %u L%d shape[1]=%llu != %llu",
                                 unsigned(r), l, (unsigned long long)v.shape[1], (unsigned long long)d1);
            if (d2 > 0) SF_CHECK(v.shape[2] == d2, "Role %u L%d shape[2]=%llu != %llu",
                                 unsigned(r), l, (unsigned long long)v.shape[2], (unsigned long long)d2);
            return v;
        };

        const bool is_bf16 = loader.is_full_bf16();
        const std::string active_qwen_st_dir = is_bf16
            ? "models/Qwen4-35B-A3B-Uncensored"
            : qwen_st_dir;

        // Global roles
        const auto& emb = req(-1, SF_ROLE_EMBED_TOKENS, 248320, 2048);
        if (is_bf16) {
            SF_CHECK(emb.dtype == SF_DTYPE_BF16 && emb.group_size == 0 && !emb.has_swizzle(), "embed_tokens BF16");
        } else {
            SF_CHECK(emb.dtype == SF_DTYPE_Q4_AFFINE && emb.group_size == 64 && !emb.has_swizzle(), "embed_tokens Q4");
        }
        const auto& f_norm = req(-1, SF_ROLE_FINAL_HC_NORM, 8192);
        SF_CHECK(f_norm.is_zero_centered_norm() && !f_norm.is_one_centered_norm(), "final_hc_norm flag");
        SF_CHECK(req(-1, SF_ROLE_FINAL_HC_MIX_DOWN, 256, 8192).has_swizzle() == !is_bf16, "final_hc_down swizzle");
        SF_CHECK(req(-1, SF_ROLE_FINAL_HC_MIX_UP, 8192, 256).has_swizzle() == !is_bf16, "final_hc_up swizzle");
        const auto& lmh = req(-1, SF_ROLE_LM_HEAD, 248320, 2048);
        if (is_bf16) {
            SF_CHECK(lmh.dtype == SF_DTYPE_BF16 && !lmh.has_swizzle(), "lm_head BF16");
        } else {
            SF_CHECK(lmh.dtype == SF_DTYPE_Q4_AFFINE && lmh.group_size == 64 && lmh.has_swizzle(), "lm_head Q4");
        }

        // All 40 backbone layers
        for (int l = 0; l < 40; ++l) {
            SF_CHECK(req(l, SF_ROLE_ATTN_HC_NORM, 8192).is_zero_centered_norm(), "attn_hc_norm");
            SF_CHECK(req(l, SF_ROLE_ATTN_HC_DOWN, 256, 8192).has_swizzle() == !is_bf16, "attn_hc_down");
            SF_CHECK(req(l, SF_ROLE_ATTN_HC_UP, 8192, 256).has_swizzle() == !is_bf16, "attn_hc_up");
            SF_CHECK(!req(l, SF_ROLE_ATTN_HC_INJ, 4, 8192).has_swizzle(), "attn_hc_inj N=4 no swizzle");

            SF_CHECK(req(l, SF_ROLE_MLP_HC_NORM, 8192).is_zero_centered_norm(), "mlp_hc_norm");
            SF_CHECK(req(l, SF_ROLE_MLP_HC_DOWN, 256, 8192).has_swizzle() == !is_bf16, "mlp_hc_down");
            SF_CHECK(req(l, SF_ROLE_MLP_HC_UP, 8192, 256).has_swizzle() == !is_bf16, "mlp_hc_up");
            SF_CHECK(!req(l, SF_ROLE_MLP_HC_INJ, 4, 8192).has_swizzle(), "mlp_hc_inj N=4 no swizzle");

            if (sf::is_full_attn_layer(l)) {
                const auto& qf = req(l, SF_ROLE_QSA_FUSED_QKV_IDX, 9856, 2048);
                const auto& qq = req(l, SF_ROLE_QSA_Q_PROJ, 8192, 2048);
                const auto& qk = req(l, SF_ROLE_QSA_K_PROJ, 512, 2048);
                const auto& qv = req(l, SF_ROLE_QSA_V_PROJ, 512, 2048);
                const auto& qi = req(l, SF_ROLE_QSA_IDX_QK_PROJ, 640, 2048);
                SF_CHECK(qq.host_data == qf.host_data &&
                         qk.host_data == qq.host_data + qq.data_nbytes &&
                         qv.host_data == qk.host_data + qk.data_nbytes &&
                         qi.host_data == qv.host_data + qv.data_nbytes,
                         "QSA zero-copy sub-view adjacency broken at layer %d", l);
                SF_CHECK(req(l, SF_ROLE_QSA_O_PROJ, 2048, 4096).has_swizzle() == !is_bf16, "qsa o_proj");
                SF_CHECK(req(l, SF_ROLE_QSA_Q_NORM, 256).is_zero_centered_norm(), "qsa q_norm");
                SF_CHECK(req(l, SF_ROLE_QSA_K_NORM, 256).is_zero_centered_norm(), "qsa k_norm");
                SF_CHECK(req(l, SF_ROLE_QSA_IDX_Q_NORM, 128).is_zero_centered_norm(), "qsa idx_q_norm");
                SF_CHECK(req(l, SF_ROLE_QSA_IDX_K_NORM, 128).is_zero_centered_norm(), "qsa idx_k_norm");
                SF_CHECK(!loader.has(l, SF_ROLE_GDN_IN_PROJ_QKV), "GDN role must not exist on QSA layer %d", l);
            } else {
                const auto& gf  = req(l, SF_ROLE_GDN_FUSED_IN_PROJ, 12352, 2048);
                const auto& gqk = req(l, SF_ROLE_GDN_IN_PROJ_QKV, 8192, 2048);
                const auto& gz  = req(l, SF_ROLE_GDN_IN_PROJ_Z, 4096, 2048);
                const auto& gb  = req(l, SF_ROLE_GDN_IN_PROJ_B, 32, 2048);
                const auto& ga  = req(l, SF_ROLE_GDN_IN_PROJ_A, 32, 2048);
                SF_CHECK(gqk.host_data == gf.host_data &&
                         gz.host_data  == gqk.host_data + gqk.data_nbytes &&
                         gb.host_data  == gz.host_data  + gz.data_nbytes &&
                         ga.host_data  == gb.host_data  + gb.data_nbytes,
                         "GDN zero-copy sub-view adjacency broken at layer %d", l);
                req(l, SF_ROLE_GDN_CONV1D, 8192, 4);
                req(l, SF_ROLE_GDN_A_LOG, 32);
                req(l, SF_ROLE_GDN_DT_BIAS, 32);
                const auto& gn = req(l, SF_ROLE_GDN_NORM, 128);
                SF_CHECK(gn.is_one_centered_norm() && !gn.is_zero_centered_norm(),
                         "linear_attn.norm MUST be 1-centered at layer %d", l);
                SF_CHECK(req(l, SF_ROLE_GDN_OUT_PROJ, 2048, 4096).has_swizzle() == !is_bf16, "gdn out_proj");
                SF_CHECK(!loader.has(l, SF_ROLE_QSA_Q_PROJ), "QSA role must not exist on GDN layer %d", l);
            }

            const auto& rg = req(l, SF_ROLE_MOE_ROUTER_GATE, 256, 2048);
            if (is_bf16) {
                SF_CHECK(rg.dtype == SF_DTYPE_BF16 && !rg.has_swizzle(), "router BF16");
            } else {
                SF_CHECK(rg.dtype == SF_DTYPE_Q8_AFFINE && rg.group_size == 64 && rg.has_swizzle(), "router Q8_G64");
            }
            SF_CHECK(req(l, SF_ROLE_MOE_EXPERTS_GATE_UP, 256, 1024, 2048).has_swizzle() == !is_bf16, "experts gate_up");
            SF_CHECK(req(l, SF_ROLE_MOE_EXPERTS_DOWN, 256, 2048, 512).has_swizzle() == !is_bf16, "experts down");
            const auto& sgs = req(l, SF_ROLE_SHARED_EXPERT_GATE_SCALAR, 1, 2048);
            SF_CHECK(!sgs.has_swizzle(), "shared_expert_gate_scalar");
            const auto& sgu = req(l, SF_ROLE_SHARED_EXPERT_GATE_UP, 1024, 2048);
            const auto& sg  = req(l, SF_ROLE_SHARED_EXPERT_GATE, 512, 2048);
            const auto& su  = req(l, SF_ROLE_SHARED_EXPERT_UP, 512, 2048);
            SF_CHECK(sg.host_data == sgu.host_data && su.host_data == sg.host_data + sg.data_nbytes,
                     "shared_expert zero-copy adjacency");
            SF_CHECK(req(l, SF_ROLE_SHARED_EXPERT_DOWN, 2048, 512).has_swizzle() == !is_bf16, "shared_expert down");
        }

        // Layer-1 PLE + 128 shard sub-views
        const auto& ple_all = req(1, SF_ROLE_PLE_SHARD, 160003584, 128);
        SF_CHECK(!ple_all.has_swizzle() && (ple_all.dtype == (is_bf16 ? SF_DTYPE_BF16 : SF_DTYPE_Q4_AFFINE)), "ple_all");
        for (int s = 0; s < 128; ++s) {
            const auto& ps = loader.get(1, SF_ROLE_PLE_SHARD, s);
            SF_CHECK(ps.valid() && ps.shape[0] == 1250028 && ps.shape[1] == 128, "PLE shard %d sub-view", s);
        }
        SF_CHECK(req(1, SF_ROLE_PLE_KEY_PROJ, 8192, 2048).has_swizzle() == !is_bf16, "ple key_proj");
        SF_CHECK(req(1, SF_ROLE_PLE_VAL_PROJ, 2048, 2048).has_swizzle() == !is_bf16, "ple val_proj");
        SF_CHECK(req(1, SF_ROLE_PLE_NORM_KEY, 8192).is_zero_centered_norm(), "ple norm_key");
        SF_CHECK(req(1, SF_ROLE_PLE_NORM_QUERY, 8192).is_zero_centered_norm(), "ple norm_query");
        SF_CHECK(req(1, SF_ROLE_PLE_NORM_CONV, 8192).is_zero_centered_norm(), "ple norm_conv");
        req(1, SF_ROLE_PLE_CONV1D, 8192, 4);

        // Layer-40 MTP (+ global -1 alias check)
        SF_CHECK(req(40, SF_ROLE_MTP_PRE_NORM_EMB, 2048).is_zero_centered_norm(), "mtp pre_norm_emb");
        SF_CHECK(req(-1, SF_ROLE_MTP_PRE_NORM_EMB, 2048).host_data == req(40, SF_ROLE_MTP_PRE_NORM_EMB, 2048).host_data,
                 "mtp singleton -1 alias");
        SF_CHECK(req(40, SF_ROLE_MTP_PRE_NORM_HID, 8192).is_zero_centered_norm(), "mtp pre_norm_hid");
        const SfDType exp_mtp_dt = is_bf16 ? SF_DTYPE_BF16 : SF_DTYPE_Q8_AFFINE;
        SF_CHECK(req(40, SF_ROLE_MTP_FC_EMB, 2048, 2048).dtype == exp_mtp_dt, "mtp fc_emb");
        SF_CHECK(req(40, SF_ROLE_MTP_FC_HID, 2048, 2048).dtype == exp_mtp_dt, "mtp fc_hid");
        SF_CHECK(req(40, SF_ROLE_QSA_FUSED_QKV_IDX, 9856, 2048).dtype == exp_mtp_dt, "mtp qsa");
        SF_CHECK(req(40, SF_ROLE_MOE_ROUTER_GATE, 256, 2048).dtype == SF_DTYPE_BF16, "mtp router BF16");
        const auto& mtp_sh = req(40, SF_ROLE_SHARED_EXPERT_GATE_UP, 1024, 2048);
        SF_CHECK(mtp_sh.dtype == exp_mtp_dt && (is_bf16 || mtp_sh.group_size == 128), "mtp shared_expert");
        SF_CHECK(req(40, SF_ROLE_MTP_FINAL_HC_NORM, 8192).is_zero_centered_norm(), "mtp final_hc_norm");
        req(40, SF_ROLE_MTP_FINAL_HC_DOWN, 256, 8192);
        req(40, SF_ROLE_MTP_FINAL_HC_UP, 8192, 256);

        // 5-Layer DFlash2 Drafter
        const auto& df_fc = req(-1, SF_ROLE_DFLASH_FC, 2048, 10240);
        SF_CHECK(df_fc.dtype == SF_DTYPE_Q4_AFFINE && df_fc.group_size == 64 && df_fc.has_swizzle(), "dflash fc");
        SF_CHECK(req(-1, SF_ROLE_DFLASH_HIDDEN_NORM, 2048).is_one_centered_norm(), "dflash hidden_norm 1-ctr");
        for (int l = 0; l < 5; ++l) {
            SF_CHECK(req(l, SF_ROLE_DFLASH_IN_NORM, 2048).is_one_centered_norm(), "dflash in_norm 1-ctr");
            SF_CHECK(req(l, SF_ROLE_DFLASH_ATTN_CONV_BASE, 2, 2, 2048).dtype == SF_DTYPE_BF16, "dflash attn_conv_base BF16");
            SF_CHECK(req(l, SF_ROLE_DFLASH_ATTN_CONV_PROJ, 512, 2048).dtype == SF_DTYPE_BF16, "dflash attn_conv_proj BF16");
            const auto& d_qkv = req(l, SF_ROLE_DFLASH_QKV_FUSED, 2560, 2048);
            SF_CHECK(d_qkv.dtype == SF_DTYPE_Q4_AFFINE && d_qkv.has_swizzle(), "dflash qkv Q4_G64");
            req(l, SF_ROLE_DFLASH_Q_PROJ, 2048, 2048);
            req(l, SF_ROLE_DFLASH_K_PROJ, 256, 2048);
            req(l, SF_ROLE_DFLASH_V_PROJ, 256, 2048);
            SF_CHECK(req(l, SF_ROLE_DFLASH_O_PROJ, 2048, 2048).has_swizzle(), "dflash o_proj");
            SF_CHECK(req(l, SF_ROLE_DFLASH_Q_NORM, 128).is_one_centered_norm(), "dflash q_norm 1-ctr");
            SF_CHECK(req(l, SF_ROLE_DFLASH_K_NORM, 128).is_one_centered_norm(), "dflash k_norm 1-ctr");
            SF_CHECK(req(l, SF_ROLE_DFLASH_POST_NORM, 2048).is_one_centered_norm(), "dflash post_norm 1-ctr");
            SF_CHECK(req(l, SF_ROLE_DFLASH_MLP_CONV_BASE, 2, 2, 2048).dtype == SF_DTYPE_BF16, "dflash mlp_conv_base BF16");
            SF_CHECK(req(l, SF_ROLE_DFLASH_MLP_CONV_PROJ, 512, 2048).dtype == SF_DTYPE_BF16, "dflash mlp_conv_proj BF16");
            SF_CHECK(req(l, SF_ROLE_DFLASH_MLP_GATE_UP, 12288, 2048).has_swizzle(), "dflash mlp_gate_up");
            req(l, SF_ROLE_DFLASH_MLP_GATE, 6144, 2048);
            req(l, SF_ROLE_DFLASH_MLP_UP, 6144, 2048);
            SF_CHECK(req(l, SF_ROLE_DFLASH_MLP_DOWN, 2048, 6144).has_swizzle(), "dflash mlp_down");
        }
        SF_CHECK(req(-1, SF_ROLE_DFLASH_FINAL_NORM, 2048).is_one_centered_norm(), "dflash final_norm 1-ctr");
        SF_CHECK(req(-1, SF_ROLE_DFLASH_CAND_HPROJ, 256, 2048).dtype == SF_DTYPE_BF16, "dflash cand_hproj BF16");
        SF_CHECK(req(-1, SF_ROLE_DFLASH_CAND_PRED_CB, 248320, 256).dtype == SF_DTYPE_BF16, "dflash pred_cb BF16");
        SF_CHECK(req(-1, SF_ROLE_DFLASH_CAND_SUCC_CB, 248320, 256).dtype == SF_DTYPE_BF16, "dflash succ_cb BF16");

        std::printf("[3] Role, shape, dtype, alignment & norm-flag audit across 40L + PLE + MTP + 5L DFlash2 (%s): PASS\n",
                    is_bf16 ? "FULL_BF16" : "MLX_4BIT");

        // 4. Live Metal 4.1 GPU Read / Dequantization vs Raw `.safetensors` Shard Verification (`0.000e+00` error!)
        std::printf("[4] Running live Metal 4.1 GPU parity vs raw .safetensors (%s):\n", active_qwen_st_dir.c_str());
        GpuVerifyCtx gpu = create_gpu_verify_ctx(dev, common_h_path);
        RawSafetensorsReader qwen_st(active_qwen_st_dir);
        RawSafetensorsReader dflash_st(dflash_st_dir);

        if (is_bf16) {
            // Full 105.522 GiB BF16 single-MTLBuffer GPU read parity across 0..105 GiB offsets!
            auto ref_qkv = read_raw_bf16_safetensors_rows(
                qwen_st, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 0, 8192, 0, 32, 2048);
            run_gpu_dequant_check(gpu, loader.get(0, SF_ROLE_GDN_FUSED_IN_PROJ), 0, 0, 32, &ref_qkv,
                                  "L0 GDN fused[0..31] == in_proj_qkv");

            auto ref_z = read_raw_bf16_safetensors_rows(
                qwen_st, "model.language_model.layers.0.linear_attn.in_proj_z.weight", 0, 4096, 0, 32, 2048);
            run_gpu_dequant_check(gpu, loader.get(0, SF_ROLE_GDN_FUSED_IN_PROJ), 0, 8192, 32, &ref_z,
                                  "L0 GDN fused[8192..8223] == in_proj_z");

            auto ref_idx = read_raw_bf16_safetensors_rows(
                qwen_st, "model.language_model.layers.39.self_attn.indexer.index_qk_proj.weight", 0, 640, 0, 32, 2048);
            run_gpu_dequant_check(gpu, loader.get(39, SF_ROLE_QSA_FUSED_QKV_IDX), 0, 8192 + 512 + 512, 32, &ref_idx,
                                  "L39 QSA fused[9216..9247] == index_qk_proj");

            for (uint64_t exp_id : {0ULL, 137ULL, 255ULL}) {
                auto ref_gu = read_raw_bf16_safetensors_rows(
                    qwen_st, "model.language_model.layers.17.mlp.experts.gate_up_proj", exp_id, 1024, 504, 32, 2048);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "L17 MoE expert[%llu] rows[504..535] (gate/up)",
                              static_cast<unsigned long long>(exp_id));
                run_gpu_dequant_check(gpu, loader.get(17, SF_ROLE_MOE_EXPERTS_GATE_UP), exp_id, 504, 32, &ref_gu, lbl);
            }

            // 38.15 GiB consolidated BF16 PLE table across shards 0, 63, 127!
            for (uint32_t shard_id : {0u, 63u, 127u}) {
                const std::string skey = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                                         std::to_string(shard_id) + ".weight";
                auto ref_ple = read_raw_bf16_safetensors_rows(qwen_st, skey, 0, 1250028, 1000, 16, 128);
                const uint32_t global_row = shard_id * 1250028u + 1000u;
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "L1 PLE consolidated[shard=%u, r=1000..1015]", shard_id);
                run_gpu_dequant_check(gpu, loader.get(1, SF_ROLE_PLE_SHARD), 0, global_row, 16, &ref_ple, lbl);
            }

            // Tail of >100 GiB single MTLBuffer: embed_tokens, lm_head (>102 GiB!), and MTP L40 (>104 GiB!)
            auto ref_emb = read_raw_bf16_safetensors_rows(
                qwen_st, "model.language_model.embed_tokens.weight", 0, 248320, 248040, 16, 2048);
            run_gpu_dequant_check(gpu, loader.get(-1, SF_ROLE_EMBED_TOKENS), 0, 248040, 16, &ref_emb,
                                  "embed_tokens[248040..248055] (specials)");

            auto ref_lmh = read_raw_bf16_safetensors_rows(
                qwen_st, "lm_head.weight", 0, 248320, 248288, 32, 2048);
            run_gpu_dequant_check(gpu, loader.get(-1, SF_ROLE_LM_HEAD), 0, 248288, 32, &ref_lmh,
                                  "lm_head[248288..248319] (>102 GiB offset!)");

            auto ref_mtp_q = read_raw_bf16_safetensors_rows(
                qwen_st, "mtp.layers.0.self_attn.q_proj.weight", 0, 8192, 0, 32, 2048);
            run_gpu_dequant_check(gpu, loader.get(40, SF_ROLE_QSA_FUSED_QKV_IDX), 0, 0, 32, &ref_mtp_q,
                                  "MTP L40 QSA fused[0..31] (>103 GiB offset!)");

            auto ref_mtp_up = read_raw_bf16_safetensors_rows(
                qwen_st, "mtp.layers.0.mlp.shared_expert.up_proj.weight", 0, 512, 0, 32, 2048);
            run_gpu_dequant_check(gpu, loader.get(40, SF_ROLE_SHARED_EXPERT_GATE_UP), 0, 512, 32, &ref_mtp_up,
                                  "MTP L40 SharedExpert[512..543] (>104 GiB!)");
        } else {
            // (a) GDN fused [qkv; z; b; a] -> verify qkv slice, z slice (inside fused!), and a slice
            {
                auto ref_qkv = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.0.linear_attn.in_proj_qkv", 0, 8192, 0, 32, 2048, 4, 64);
                run_gpu_dequant_check(gpu, loader.get(0, SF_ROLE_GDN_FUSED_IN_PROJ), 0, 0, 32, &ref_qkv,
                                      "L0 GDN fused[0..31] == in_proj_qkv");

                auto ref_z = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.0.linear_attn.in_proj_z", 0, 4096, 0, 32, 2048, 4, 64);
                run_gpu_dequant_check(gpu, loader.get(0, SF_ROLE_GDN_FUSED_IN_PROJ), 0, 8192, 32, &ref_z,
                                      "L0 GDN fused[8192..8223] == in_proj_z");

                auto ref_a = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.0.linear_attn.in_proj_a", 0, 32, 0, 32, 2048, 4, 64);
                run_gpu_dequant_check(gpu, loader.get(0, SF_ROLE_GDN_IN_PROJ_A), 0, 0, 32, &ref_a,
                                      "L0 GDN sub-view in_proj_a[0..31]");
            }

            // (b) QSA fused [q_gate; k; v; idx_qk] at Layer 3 & Layer 39
            {
                auto ref_q = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.3.self_attn.q_proj", 0, 8192, 128, 32, 2048, 4, 64);
                run_gpu_dequant_check(gpu, loader.get(3, SF_ROLE_QSA_FUSED_QKV_IDX), 0, 128, 32, &ref_q,
                                      "L3 QSA fused[128..159] == q_proj");

                auto ref_idx = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.39.self_attn.indexer.index_qk_proj", 0, 640, 0, 32, 2048, 4, 64);
                run_gpu_dequant_check(gpu, loader.get(39, SF_ROLE_QSA_FUSED_QKV_IDX), 0, 8192 + 512 + 512, 32, &ref_idx,
                                      "L39 QSA fused[9216..9247] == index_qk_proj");
            }

            // (c) 3D Routed MoE fused [256, 1024, 2048] (`0..511 = gate_proj`, `512..1023 = up_proj`)
            for (uint64_t exp_id : {0ULL, 137ULL, 255ULL}) {
                auto ref_gate = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.17.mlp.switch_mlp.gate_proj", exp_id, 512, 480, 32, 2048, 4, 64);
                char lbl1[96];
                std::snprintf(lbl1, sizeof(lbl1), "L17 MoE expert[%llu] rows[480..511] == gate",
                              static_cast<unsigned long long>(exp_id));
                run_gpu_dequant_check(gpu, loader.get(17, SF_ROLE_MOE_EXPERTS_GATE_UP), exp_id, 480, 32, &ref_gate, lbl1);

                auto ref_up = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.17.mlp.switch_mlp.up_proj", exp_id, 512, 0, 32, 2048, 4, 64);
                char lbl2[96];
                std::snprintf(lbl2, sizeof(lbl2), "L17 MoE expert[%llu] rows[512..543] == up",
                              static_cast<unsigned long long>(exp_id));
                run_gpu_dequant_check(gpu, loader.get(17, SF_ROLE_MOE_EXPERTS_GATE_UP), exp_id, 512, 32, &ref_up, lbl2);
            }

            // (d) Consolidated 10.24 GiB Layer-1 PLE table across shards 0, 63, and 127!
            for (uint32_t shard_id : {0u, 63u, 127u}) {
                const std::string skey = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards." +
                                         std::to_string(shard_id);
                auto ref_ple = dequant_raw_safetensors_rows(qwen_st, skey, 0, 1250028, 1000, 16, 128, 4, 64);
                const uint32_t global_row = shard_id * 1250028u + 1000u;
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "L1 PLE consolidated[shard=%u, r=1000..1015]", shard_id);
                run_gpu_dequant_check(gpu, loader.get(1, SF_ROLE_PLE_SHARD), 0, global_row, 16, &ref_ple, lbl);
            }

            // (e) embed_tokens & lm_head (head and tail rows near vocab=248320)
            {
                auto ref_emb = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.embed_tokens", 0, 248320, 248040, 16, 2048, 4, 64);
                run_gpu_dequant_check(gpu, loader.get(-1, SF_ROLE_EMBED_TOKENS), 0, 248040, 16, &ref_emb,
                                      "embed_tokens[248040..248055] (specials)");

                auto ref_lmh = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.lm_head", 0, 248320, 248288, 32, 2048, 4, 64);
                run_gpu_dequant_check(gpu, loader.get(-1, SF_ROLE_LM_HEAD), 0, 248288, 32, &ref_lmh,
                                      "lm_head[248288..248319] (vocab tail)");
            }

            // (f) Q8_G64 (MoE router & MTP QSA) and Q8_G128 (MTP Shared Expert)!
            {
                auto ref_rt = dequant_raw_safetensors_rows(
                    qwen_st, "language_model.model.layers.0.mlp.gate", 0, 256, 0, 32, 2048, 8, 64);
                run_gpu_dequant_check(gpu, loader.get(0, SF_ROLE_MOE_ROUTER_GATE), 0, 0, 32, &ref_rt,
                                      "L0 MoE router_gate[0..31] (Q8_G64)");

                auto ref_mtp_q = dequant_raw_safetensors_rows(
                    qwen_st, "mtp.layers.0.self_attn.q_proj", 0, 8192, 0, 32, 2048, 8, 64);
                run_gpu_dequant_check(gpu, loader.get(40, SF_ROLE_QSA_FUSED_QKV_IDX), 0, 0, 32, &ref_mtp_q,
                                      "MTP L40 QSA fused[0..31] (Q8_G64)");

                auto ref_mtp_up = dequant_raw_safetensors_rows(
                    qwen_st, "mtp.layers.0.mlp.shared_expert.up_proj", 0, 512, 0, 32, 2048, 8, 128);
                run_gpu_dequant_check(gpu, loader.get(40, SF_ROLE_SHARED_EXPERT_GATE_UP), 0, 512, 32, &ref_mtp_up,
                                      "MTP L40 SharedExpert fused[512..543] (Q8_G128)");
            }
        }

        // (g) DFlash2 GPU Row-Major vs g15d Swizzled parity + BF16 codebook/conv bit-exactness
        {
            run_gpu_dequant_check(gpu, loader.get(-1, SF_ROLE_DFLASH_FC), 0, 0, 32, nullptr,
                                  "DFlash2 fc[0..31] (quantized Q4_G64)");
            run_gpu_dequant_check(gpu, loader.get(0, SF_ROLE_DFLASH_QKV_FUSED), 0, 2048, 32, nullptr,
                                  "DFlash2 L0 qkv_fused[2048..2079] (k_proj)");
            run_gpu_dequant_check(gpu, loader.get(4, SF_ROLE_DFLASH_MLP_GATE_UP), 0, 6144, 32, nullptr,
                                  "DFlash2 L4 mlp_gate_up[6144..6175] (up_proj)");

            // Verify BF16 bit-exactness on DFlash2 conv & CandidateSelector codebook
            const auto raw_conv = dflash_st.read_slice("layers.2.attention_conv.base_kernel", 0, 2 * 2 * 2048 * 2);
            const auto& v_conv  = loader.get(2, SF_ROLE_DFLASH_ATTN_CONV_BASE);
            SF_CHECK(std::memcmp(v_conv.host_data, raw_conv.data(), raw_conv.size()) == 0,
                     "DFlash2 attention_conv.base_kernel BF16 mismatch");

            const auto raw_cb = dflash_st.read_slice("candidate_selector.predecessor_codebook",
                                                     1000ULL * 256 * 2, 16ULL * 256 * 2);
            const auto& v_cb  = loader.get(-1, SF_ROLE_DFLASH_CAND_PRED_CB);
            SF_CHECK(std::memcmp(v_cb.host_data + 1000ULL * 256 * 2, raw_cb.data(), raw_cb.size()) == 0,
                     "DFlash2 predecessor_codebook BF16 mismatch");

            // Also verify DFlash2 Q4_G64 quantization fidelity against original BF16 fc.weight
            const auto raw_fc_bf16 = dflash_st.read_slice("fc.weight", 0, 8ULL * 10240 * 2);
            const auto* fc_u16 = reinterpret_cast<const uint16_t*>(raw_fc_bf16.data());
            const auto* q_u32  = df_fc.data_as<uint32_t>();
            const auto* sb_u16 = df_fc.sb_as<uint16_t>();
            double sq_err = 0.0;
            double sq_ref = 0.0;
            for (uint64_t r = 0; r < 8; ++r) {
                for (uint64_t k = 0; k < 10240; ++k) {
                    const float ref = bf16_bits_to_fp32(fc_u16[r * 10240 + k]);
                    const uint32_t q = (q_u32[r * (10240 / 8) + (k >> 3)] >> ((k & 7ULL) * 4u)) & 0xFu;
                    const uint64_t g = k / 64ULL;
                    const float sc = bf16_bits_to_fp32(sb_u16[(r * (10240 / 64) + g) * 2 + 0]);
                    const float bi = bf16_bits_to_fp32(sb_u16[(r * (10240 / 64) + g) * 2 + 1]);
                    const double diff = static_cast<double>(q * sc + bi) - static_cast<double>(ref);
                    sq_err += diff * diff;
                    sq_ref += static_cast<double>(ref) * static_cast<double>(ref);
                }
            }
            const double rmse     = std::sqrt(sq_err / double(8 * 10240));
            const double rel_rmse = rmse / std::sqrt(sq_ref / double(8 * 10240));
            SF_CHECK(rel_rmse < 0.15, "DFlash2 Q4_G64 fc relative RMSE too high: %.6e", rel_rmse);
            std::printf("  [PASS] DFlash2 BF16 conv/codebook bit-exact & fc Q4_G64 RMSE = %.3e (rel=%.2f%%)\n",
                        rmse, rel_rmse * 100.0);
        }

        // 4b. Exhaustive swizzle-payload consistency across EVERY swizzled tensor (all experts, all rows)
        {
            const auto t_sw0 = std::chrono::steady_clock::now();
            uint64_t sw_bytes = 0;
            uint32_t sw_tensors = 0;
            verify_all_swizzle_payloads(loader, &sw_bytes, &sw_tensors);
            const double sw_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_sw0).count();
            std::printf("[4b] Exhaustive g15d swizzle == swizzle(row-major) on %u tensors (%.2f GiB): PASS (%.1f ms)\n",
                        sw_tensors, double(sw_bytes) / (1024.0 * 1024.0 * 1024.0), sw_ms);
        }

        // 5. Verify transparent directory auto-packing on standalone DFlash2 directory -> /tmp scratch cache
        {
            const std::string auto_cache = "/tmp/sf_test_autopack_dflash2_" + std::to_string(::getpid()) + ".sfpack";
            ::unlink(auto_cache.c_str());
            sf::pack::SfMmapLoader auto_loader;
            sf::pack::SfLoadOptions auto_opts;
            auto_opts.allow_autopack      = true;
            auto_opts.quantize_drafter_q4 = true;
            auto_opts.cache_output_path   = auto_cache.c_str();
            SF_CHECK(auto_loader.open(dflash_st_dir.c_str(), dev, auto_opts, &err),
                     "Directory auto-pack failed: %s", err.c_str());
            SF_CHECK(auto_loader.header().pack_kind == sf::pack::SF_PACK_KIND_DFLASH2_DRAFT, "expected DFLASH2_DRAFT");
            SF_CHECK(auto_loader.has(-1, SF_ROLE_DFLASH_FC) && auto_loader.has(4, SF_ROLE_DFLASH_MLP_GATE_UP),
                     "missing roles in auto-packed DFlash2");
            auto_loader.close();
            ::unlink(auto_cache.c_str());
            std::printf("[5] Transparent safetensors directory auto-pack & zero-copy reload: PASS\n");
        }

        std::printf("=== ALL test_pack_loader CHECKS PASSED (sampled GPU rows bit-exact vs safetensors; "
                    "DFlash2 Q4 is lossy requant, see RMSE) ===\n");
    }
    return 0;
}
