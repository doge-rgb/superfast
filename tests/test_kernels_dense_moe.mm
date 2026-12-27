#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "sf_config.h"
#include "sf_spec.hpp"
#include "sf_pack.h"
#include "sf_common.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// Mirror local struct defs from sf_hc_ple.metal & sf_moe.metal
struct SfHcWeightMetaHost {
    uint32_t down_bits;
    uint32_t down_gs;
    uint32_t up_bits;
    uint32_t up_gs;
};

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

static uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7F800000u) != 0x7F800000u) {
        u += 0x7FFFu + ((u >> 16) & 1u);
    }
    return static_cast<uint16_t>(u >> 16);
}

static float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float bf16_round(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

static float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }
static float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed = 0x123456789ABCDEF0ULL) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        double u = double(next() >> 11) * (1.0 / 9007199254740992.0);
        return lo + float(u) * (hi - lo);
    }
};

struct QuantMatrix {
    uint32_t N = 0, K = 0, bits = 16, gs = 0;
    std::vector<uint32_t> q_rm;
    std::vector<uint32_t> q_swiz;
    std::vector<uint16_t> sb_bf16; // interleaved [N, K/gs, 2]
    std::vector<uint16_t> w_bf16;  // exact dequantized BF16 [N, K]
    std::vector<float>    w_f32;   // exact FP32 w = q * scale + bias [N, K]

    void init(uint32_t n_in, uint32_t k_in, uint32_t bits_in, uint32_t gs_in, SplitMix64& rng, float scale_mag = 0.04f) {
        N = n_in; K = k_in; bits = bits_in; gs = gs_in;
        w_bf16.resize(size_t(N) * K);
        w_f32.resize(size_t(N) * K);

        if (bits == 16) {
            for (size_t i = 0; i < size_t(N) * K; ++i) {
                uint16_t b = f32_to_bf16(rng.uniform(-0.25f, 0.25f));
                w_bf16[i] = b;
                w_f32[i]  = bf16_to_f32(b);
            }
            sb_bf16.assign(4, 0);
            return;
        }

        const uint32_t pack = 32u / bits;
        const uint32_t mask = (bits == 4u) ? 0xFu : 0xFFu;
        const uint32_t u32_per_row = K / pack;
        const uint32_t grp_per_row = K / gs;

        q_rm.assign(size_t(N) * u32_per_row, 0u);
        sb_bf16.resize(size_t(N) * grp_per_row * 2u);

        const float sc_adj = (bits == 4u) ? scale_mag : (scale_mag * 0.0625f);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t g = 0; g < grp_per_row; ++g) {
                uint16_t sc_b = f32_to_bf16(rng.uniform(0.2f * sc_adj, sc_adj));
                uint16_t bi_b = f32_to_bf16(rng.uniform(-0.2f, 0.05f));
                sb_bf16[(size_t(n) * grp_per_row + g) * 2u + 0u] = sc_b;
                sb_bf16[(size_t(n) * grp_per_row + g) * 2u + 1u] = bi_b;
            }
            for (uint32_t k = 0; k < K; ++k) {
                uint32_t q = uint32_t(rng.next()) & mask;
                q_rm[size_t(n) * u32_per_row + (k / pack)] |= (q << ((k % pack) * bits));
                uint32_t g = k / gs;
                float sc = bf16_to_f32(sb_bf16[(size_t(n) * grp_per_row + g) * 2u + 0u]);
                float bi = bf16_to_f32(sb_bf16[(size_t(n) * grp_per_row + g) * 2u + 1u]);
                float wf = std::fma(float(q), sc, bi);
                w_f32[size_t(n) * K + k]  = wf;
                w_bf16[size_t(n) * K + k] = f32_to_bf16(wf);
            }
        }

        if (bits == 4u && sf::pack::can_swizzle_g15d_q4(N, K)) {
            q_swiz.resize(q_rm.size());
            sf::pack::swizzle_q4_matrix_g15d(q_rm.data(), q_swiz.data(), N, K);
        } else if (bits == 8u && sf::pack::can_swizzle_g15d_q8(N, K)) {
            q_swiz.resize(q_rm.size());
            sf::pack::swizzle_q8_matrix_g15d(q_rm.data(), q_swiz.data(), N, K);
        }
    }

    const void* rm_ptr() const { return (bits == 16) ? static_cast<const void*>(w_bf16.data()) : static_cast<const void*>(q_rm.data()); }
    size_t rm_bytes() const { return (bits == 16) ? (w_bf16.size() * 2) : (q_rm.size() * 4); }
    const void* swiz_ptr() const { return (bits == 16) ? static_cast<const void*>(w_bf16.data()) : static_cast<const void*>(q_swiz.data()); }
    size_t swiz_bytes() const { return (bits == 16) ? (w_bf16.size() * 2) : (q_swiz.size() * 4); }
};

static std::string load_metal_with_common(const std::string& common_path, const std::string& shader_path) {
    std::ifstream fc(common_path);
    assert(fc.good());
    std::stringstream ssc;
    ssc << fc.rdbuf();
    const std::string common_src = ssc.str();

    std::ifstream fs(shader_path);
    assert(fs.good());
    std::string line;
    std::stringstream out;
    while (std::getline(fs, line)) {
        if (line.find("#include \"sf_common.h\"") != std::string::npos) {
            out << common_src << "\n";
        } else {
            out << line << "\n";
        }
    }
    return out.str();
}

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        assert(dev != nil);
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        assert(queue != nil);
        std::printf("[Device] %s | Unified=%d | MaxBuf=%.1f GiB\n",
                    dev.name.UTF8String, int(dev.hasUnifiedMemory), double(dev.maxBufferLength) / (1024.0 * 1024.0 * 1024.0));

        const std::string root = "kernels/";
        auto compileLib = [&](const char* fname) -> id<MTLLibrary> {
            std::string src = load_metal_with_common(root + "sf_common.h", root + fname);
            // Call the production decoders directly. Using uint4 preserves
            // NaN payloads and signed zero even under Metal fast math.
            if (std::strcmp(fname, "sf_qmm.metal") == 0) src += R"MSL(
kernel void test_projection_unpack(device const uint* packed [[buffer(0)]],
                                   device const uint4* raw [[buffer(1)]],
                                   device uint4* output [[buffer(2)]],
                                   uint i [[thread_position_in_grid]]) {
    output[i] = sf_projection_load12(packed, raw, i);
}
)MSL";
            if (std::strcmp(fname, "sf_moe.metal") == 0) src += R"MSL(
kernel void test_expert_unpack(device const uchar* packed [[buffer(0)]],
                               device const uchar* side [[buffer(1)]],
                               device uint4* output [[buffer(2)]],
                               uint i [[thread_position_in_grid]]) {
    output[i] = sf_moe_ll12(packed, side, i);
}
)MSL";
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion4_1;
            opts.mathMode = MTLMathModeFast;
            NSError* err = nil;
            double t0 = CFAbsoluteTimeGetCurrent();
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                                   options:opts
                                                     error:&err];
            double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;
            if (!lib) {
                std::fprintf(stderr, "FAILED compiling %s:\n%s\n", fname, err.localizedDescription.UTF8String);
                std::exit(1);
            }
            std::printf("[Compile MSL 4.1] %-18s compiled cleanly in %5.1f ms\n", fname, ms);
            return lib;
        };

        id<MTLLibrary> libQmm = compileLib("sf_qmm.metal");
        id<MTLLibrary> libHc  = compileLib("sf_hc_ple.metal");
        id<MTLLibrary> libMoe = compileLib("sf_moe.metal");

        auto getPSO = [&](id<MTLLibrary> lib, const char* fnName) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:fnName]];
            if (!fn) {
                std::fprintf(stderr, "Missing kernel function: %s\n", fnName);
                std::exit(1);
            }
            NSError* err = nil;
            id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                std::fprintf(stderr, "PSO error %s: %s\n", fnName, err.localizedDescription.UTF8String);
                std::exit(1);
            }
            return pso;
        };

        auto mkBuf = [&](const void* ptr, size_t bytes) -> id<MTLBuffer> {
            size_t sz = std::max<size_t>(bytes, 16u);
            if (ptr) return [dev newBufferWithBytes:ptr length:sz options:MTLResourceStorageModeShared];
            return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        };

        // A readout can have ties across reduction blocks, 0/-0, denormals
        // and non-finite logits. Compare full ordered lists, not just argmax.
        {
            using namespace sf::spec;
            constexpr uint32_t V = sf::kVocabSize, M = 5;
            auto pso = getPSO(libQmm, "sf_lm_topk_reduce");
            auto logits = mkBuf(nullptr, M * V * sizeof(float));
            float* x = static_cast<float*>(logits.contents);
            SplitMix64 bits(0xdec0deULL);
            for (uint32_t i = 0; i < V; ++i) {
                x[i] = float(int(bits.next() % 123456) - 70000) / 5000.f;
                x[V+i] = i % 513 == 0 ? 1.f : -1.f;
                x[2*V+i] = i % 2 ? 0.f : -0.f;
                x[3*V+i] = i % 3 ? NAN : INFINITY;
                x[4*V+i] = -float(i % 7919 + 1);
            }
            x[2*V+V-1] = std::numeric_limits<float>::denorm_min();
            x[4*V-1] = -INFINITY;
            x[5*V-1] = -0.001f;
            auto a = mkBuf(nullptr, M * (V / 512) * 64 * sizeof(TokenLogit));
            auto b = mkBuf(nullptr, a.length);
            for (uint32_t k : {1, 2, 7, 20, 31, 32, 33, 63, 64}) {
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:logits offset:0 atIndex:0];
                uint32_t width = V;
                do {
                    const uint32_t groups = (width + 511) / 512;
                    const uint32_t cfg[] = {width, k, width == V, 0};
                    [enc setBuffer:a offset:0 atIndex:1];
                    [enc setBuffer:b offset:0 atIndex:2];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(groups, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    std::swap(a, b);
                    width = groups * k;
                } while (width > k);
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusCompleted);
                for (uint32_t r = 0; r < M; ++r) {
                    const float* row = x + r * V;
                    const auto* got = static_cast<const TokenLogit*>(a.contents) + r * k;
                    std::vector<int32_t> ids(V);
                    std::iota(ids.begin(), ids.end(), 0);
                    auto safe = [&](int i) { return std::isfinite(row[i]) ? row[i] : -INFINITY; };
                    std::partial_sort(ids.begin(), ids.begin()+k, ids.end(), [&](int i, int j) {
                        return safe(i) == safe(j) ? i < j : safe(i) > safe(j);
                    });
                    for (uint32_t j = 0; j < k; ++j)
                        assert(got[j].id == ids[j] && got[j].logit == safe(ids[j]));
                    for (float p : {0.001f, 0.5f, 0.95f, 1.f}) {
                        SampleParams sp{bits.next(), 0.6f, p, int(k)};
                        uint64_t pos = 1048500 + r;
                        int expected = sample_token_exact(row, V, pos, sp);
                        assert(expected == sample_filtered_exact(k, pos, sp, [got](int j) { return got[j]; }));
                    }
                }
            }
            std::puts("[PASS] GPU top-K lists and coupled top-P Philox match full vocabulary");
        }

        SplitMix64 rng(0x53463431ULL);
        // Exercise every possible BF16 payload and an equal number of
        // randomized in-range words so whole-vector escapes can't mask an
        // incorrect fast path. Also check the expert SIMD tile permutation.
        {
            constexpr uint32_t count = 2 * 65536, k = 2048, vectors = count / 8;
            SplitMix64 bits;
            std::vector<uint16_t> words(count);
            for (uint32_t i = 0; i < count / 2; ++i) {
                words[i] = uint16_t(i);
                const auto sm = bits.next() & 0x807fu;
                words[count / 2 + i] = uint16_t(sm | ((110u + bits.next() % 15) << 7));
            }
            auto raw = mkBuf(words.data(), 2 * count);
            auto packed = mkBuf(nullptr, 12 * vectors);
            auto side = mkBuf(nullptr, 4 * count);
            auto cursor = mkBuf(nullptr, 16);
            auto output = mkBuf(nullptr, 2 * count);
            for (int mode = 0; mode < 3; ++mode) {
                const bool experts = mode != 0;
                const uint32_t cfg[] = {mode == 2 ? k : 0, vectors};
                std::memset(cursor.contents, 0, 16);
                std::memset(output.contents, 0, 2 * count);
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:experts ? getPSO(libMoe, "sf_pack_moe_ll12")
                                                     : getPSO(libQmm, "sf_projection_pack12")];
                [enc setBuffer:raw offset:0 atIndex:0];
                [enc setBuffer:packed offset:0 atIndex:1];
                if (experts) {
                    [enc setBuffer:side offset:0 atIndex:2];
                    [enc setBuffer:cursor offset:0 atIndex:3];
                    [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
                }
                [enc dispatchThreads:MTLSizeMake(vectors, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:experts ? getPSO(libMoe, "test_expert_unpack")
                                                     : getPSO(libQmm, "test_projection_unpack")];
                [enc setBuffer:packed offset:0 atIndex:0];
                [enc setBuffer:experts ? side : raw offset:0 atIndex:1];
                [enc setBuffer:output offset:0 atIndex:2];
                [enc dispatchThreads:MTLSizeMake(vectors, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusCompleted);
                auto decoded = static_cast<const uint16_t*>(output.contents);
                for (uint32_t j = 0; j < count; ++j) {
                    uint32_t src = j;
                    if (mode == 2) {
                        const uint32_t i = j / 8, lane = i % 32;
                        const uint32_t row = (i / k) * 8 + ((lane >> 3) & 1) * 4 + (lane & 1) * 2 + (j & 1);
                        const uint32_t col = (i % k & ~31u) + (lane >> 4) * 4 + ((lane >> 1) & 3) + (j / 2 % 4) * 8;
                        src = row * k + col;
                    }
                    if (decoded[j] != words[src]) {
                        std::fprintf(stderr, "LL12 mode %d word %u got %04x expected %04x\n",
                                     mode, j, decoded[j], words[src]);
                        return 1;
                    }
                }
            }
            std::puts("PASS LL12 projection, direct expert and tiled expert BF16 bit patterns");
        }


        // ====================================================================
        // TEST 1: sf_qmm.metal — All 3 Regimes x {Q4_G32, Q4_G64, Q8_G64, Q8_G128, BF16} + Epilogues
        // ====================================================================
        {
            id<MTLComputePipelineState> psoGemv  = getPSO(libQmm, "sf_qmm_rowmajor_gemv");
            id<MTLComputePipelineState> psoQ4G64 = getPSO(libQmm, "sf_qmm_rowmajor_gemv_q4_g64");
            id<MTLComputePipelineState> psoReg   = getPSO(libQmm, "sf_qmm_g15d_regdirect");
            id<MTLComputePipelineState> psoTile  = getPSO(libQmm, "sf_qmm_tiled_prefill");
            auto psoTileQ4 = getPSO(libQmm, "sf_qmm_tiled_prefill_q4");
            auto psoTileBF16 = getPSO(libQmm, "sf_qmm_tiled_prefill_bf16");
            id<MTLComputePipelineState> psoEmb   = getPSO(libQmm, "sf_embed_lookup_4stream");
            id<MTLComputePipelineState> psoLmLog = getPSO(libQmm, "sf_lm_head_logits");
            id<MTLComputePipelineState> psoLmS1  = getPSO(libQmm, "sf_lm_head_greedy_stage1");
            id<MTLComputePipelineState> psoLmRed = getPSO(libQmm, "sf_lm_head_greedy_reduce");
            id<MTLComputePipelineState> psoLmTop = getPSO(libQmm, "sf_lm_head_greedy_topk");

            struct Mode { uint32_t bits, gs; const char* name; };
            Mode modes[] = {
                {4,  32,  "Q4_G32"},
                {4,  64,  "Q4_G64"},
                {8,  64,  "Q8_G64"},
                {8,  128, "Q8_G128"},
                {16, 0,   "BF16"}
            };

            const uint32_t K = 256, N = 160;
            for (const auto& md : modes) {
                QuantMatrix W;
                W.init(N, K, md.bits, md.gs, rng);
                id<MTLBuffer> bWrm   = mkBuf(W.rm_ptr(), W.rm_bytes());
                id<MTLBuffer> bWswiz = mkBuf(W.swiz_ptr(), W.swiz_bytes());
                id<MTLBuffer> bSB    = mkBuf(W.sb_bf16.data(), W.sb_bf16.size() * 2);

                // Retain the original random sequence for all other fixtures.
                SplitMix64 edge_rng(0x514D4D34ULL);
                uint32_t test_Ms[] = {1, 5, 13, 64, 260, 2, 3, 4, 5, 6, 7, 8, 9, 16, 256, 257};
                unsigned case_index = 0;
                for (uint32_t M : test_Ms) {
                    const bool extra = case_index++ >= 5;
                    auto& input_rng = extra ? edge_rng : rng;
                    std::vector<uint16_t> x_bf(size_t(M) * K);
                    std::vector<uint16_t> y_init(size_t(M) * N);
                    for (size_t i = 0; i < x_bf.size(); ++i) x_bf[i] = f32_to_bf16(input_rng.uniform(-0.5f, 0.5f));
                    for (size_t i = 0; i < y_init.size(); ++i) y_init[i] = f32_to_bf16(input_rng.uniform(-0.2f, 0.2f));

                    const uint32_t flags = (M == 13) ? (0x1u | 0x2u) : 0u; // test ACCUM_Y | APPLY_SILU on non-mult-of-8 M=13!
                    SfQmmParams p{M, K, N, md.gs, md.bits, flags, K, N};

                    id<MTLBuffer> bX = mkBuf(x_bf.data(), x_bf.size() * 2);
                    id<MTLBuffer> bY = mkBuf(y_init.data(), y_init.size() * 2);

                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    if (M <= 8) {
                        const bool specialized = extra && md.bits == 4 && md.gs == 64;
                        const uint32_t tile = specialized ? 4 : 8;
                        [enc setComputePipelineState:specialized ? psoQ4G64 : psoGemv];
                        [enc setBuffer:bX offset:0 atIndex:0];
                        [enc setBuffer:bWrm offset:0 atIndex:1];
                        [enc setBuffer:bSB offset:0 atIndex:2];
                        [enc setBuffer:bY offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(N / tile, (M + tile - 1) / tile, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (M <= 256) {
                        [enc setComputePipelineState:psoReg];
                        [enc setBuffer:bX offset:0 atIndex:0];
                        [enc setBuffer:bWswiz offset:0 atIndex:1];
                        [enc setBuffer:bSB offset:0 atIndex:2];
                        [enc setBuffer:bY offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 15) / 16, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        auto tile = psoTile;
                        if (extra && md.bits == 4 && md.gs == 64) tile = psoTileQ4;
                        if (extra && md.bits == 16) tile = psoTileBF16;
                        [enc setComputePipelineState:tile];
                        [enc setBuffer:bX offset:0 atIndex:0];
                        [enc setBuffer:bWrm offset:0 atIndex:1];
                        [enc setBuffer:bSB offset:0 atIndex:2];
                        [enc setBuffer:bY offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];

                    const uint16_t* gpu_y = static_cast<const uint16_t*>(bY.contents);
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    float max_err = 0.0f;
                    for (uint32_t m = 0; m < M; ++m) {
                        for (uint32_t n = 0; n < N; ++n) {
                            float ref = 0.0f;
                            for (uint32_t k = 0; k < K; ++k) {
                                ref += bf16_to_f32(x_bf[size_t(m) * K + k]) * bf16_to_f32(W.w_bf16[size_t(n) * K + k]);
                            }
                            if (flags & 0x1u) ref += bf16_to_f32(y_init[size_t(m) * N + n]);
                            if (flags & 0x2u) ref = cpu_silu(ref);
                            ref = bf16_round(ref);
                            const float actual = bf16_to_f32(gpu_y[size_t(m) * N + n]);
                            assert(std::isfinite(actual));
                            max_err = std::max(max_err, std::fabs(actual - ref));
                        }
                    }
                    assert(max_err < 2.5e-2f);
                }
            }
            std::printf("[PASS] QMM including Q4_G64 GEMV at M=2..8, register-direct at M=9..256 and tiled tails at M=257,260 across five formats\n");

            // Compare every output bit across the packed prefill crossover.
            // Include padding in the comparison so stray tail stores are visible.
            {
                constexpr uint32_t rows = 1025, k = 2048, n = 128, ldx = k + 8, ldy = n + 8;
                SplitMix64 local_rng(0x5041434bULL);
                std::vector<uint16_t> w(n * k), x(rows * ldx);
                for (auto& v : w) v = f32_to_bf16(local_rng.uniform(-0.25f, 0.25f));
                for (auto& v : x) v = f32_to_bf16(local_rng.uniform(-0.5f, 0.5f));
                auto input = mkBuf(x.data(), x.size() * 2);
                auto raw = mkBuf(w.data(), w.size() * 2);
                auto packed = mkBuf(nullptr, w.size() * 2);
                auto prefill = getPSO(libQmm, "sf_qmm_packed_prefill");
                for (uint32_t flags : {0u, 4u}) {
                    SfQmmParams p{rows, k, n, 0u, 16u, flags, ldx, ldy};
                    const size_t bytes = (rows + 31) * ldy * (flags ? 4u : 2u);
                    auto ref = mkBuf(nullptr, bytes);
                    auto out = mkBuf(nullptr, bytes);
                    std::memset(ref.contents, 0x55, bytes);
                    std::memset(out.contents, 0x55, bytes);
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:getPSO(libQmm, "sf_pack_bf16")];
                    [enc setBuffer:raw offset:0 atIndex:0];
                    [enc setBuffer:packed offset:0 atIndex:1];
                    [enc setBytes:&k length:sizeof(k) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(w.size() / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    for (uint32_t tile : {64u, 32u}) {
                        [enc setComputePipelineState:tile == 64 ? psoTileBF16 : prefill];
                        [enc setBuffer:input offset:0 atIndex:0];
                        [enc setBuffer:tile == 64 ? raw : packed offset:0 atIndex:1];
                        [enc setBuffer:raw offset:0 atIndex:2];
                        [enc setBuffer:tile == 64 ? ref : out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n / 64, (rows + tile - 1) / tile, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    assert(std::memcmp(ref.contents, out.contents, bytes) == 0);
                }
                std::puts("[PASS] Packed prefill matches canonical BF16 and FP32 outputs at M=1025");
            }

            // Small-row projections use FP32 affine weights. Check against
            // the unrounded CPU oracle, including non-contiguous rows.
            {
                SplitMix64 local_rng(0x4445434f4445ULL);
                auto decode = getPSO(libQmm, "sf_qmm_decode_gemv");
                auto verify = getPSO(libQmm, "sf_qmm_verify_splitk");
                auto wide = getPSO(libQmm, "sf_qmm_verify_wide");
                auto router = getPSO(libQmm, "sf_qmm_router_2048");
                float max_wide_error = 0.0f;
                uint32_t checked_router_rows = 0;
                auto check = [&](id<MTLComputePipelineState> pso, const QuantMatrix& w,
                                 uint32_t rows) {
                    const bool split = pso == verify || pso == wide;
                    const uint32_t ldx = w.K + 8u, ldy = w.N + 3u;
                    const uint32_t flags = rows % 2u && pso != router ? 7u : 4u;
                    SfQmmParams params{rows, w.K, w.N, w.gs, w.bits, flags, ldx, ldy};
                    std::vector<uint16_t> x(rows * ldx);
                    for (auto& v : x) v = f32_to_bf16(local_rng.uniform(-0.5f, 0.5f));
                    std::vector<float> y(rows * ldy, 0.25f);
                    auto bx = mkBuf(x.data(), x.size() * sizeof(uint16_t));
                    auto by = mkBuf(y.data(), y.size() * sizeof(float));
                    auto bw = split ? mkBuf(w.swiz_ptr(), w.swiz_bytes())
                                    : mkBuf(w.rm_ptr(), w.rm_bytes());
                    auto bs = w.bits == 16u ? mkBuf(nullptr, 16)
                        : mkBuf(w.sb_bf16.data(), w.sb_bf16.size() * sizeof(uint16_t));
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bx offset:0 atIndex:0];
                    [enc setBuffer:bw offset:0 atIndex:1];
                    [enc setBuffer:bs offset:0 atIndex:2];
                    [enc setBuffer:by offset:0 atIndex:3];
                    [enc setBytes:&params length:sizeof(params) atIndex:4];
                    MTLSize grid = pso == router ? MTLSizeMake(w.N, rows, 1)
                        : MTLSizeMake(w.N / (split ? 8u : 4u), 1, 1);
                    [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    // Compare the BF16 stores with the same rows in the established
                    // <=16-row split-K kernel, including partially filled tiles.
                    id<MTLBuffer> wide_bf = nil, ref_bf = nil;
                    if (pso == wide) {
                        wide_bf = mkBuf(nullptr, rows * ldy * sizeof(uint16_t));
                        ref_bf = mkBuf(nullptr, rows * ldy * sizeof(uint16_t));
                        params.flags = 0u;
                        [enc setBuffer:wide_bf offset:0 atIndex:3];
                        [enc setBytes:&params length:sizeof(params) atIndex:4];
                        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setComputePipelineState:verify];
                        for (uint32_t first = 0; first < rows; first += 16u) {
                            params.M = std::min(16u, rows - first);
                            [enc setBuffer:bx offset:first * ldx * sizeof(uint16_t) atIndex:0];
                            [enc setBuffer:ref_bf offset:first * ldy * sizeof(uint16_t) atIndex:3];
                            [enc setBytes:&params length:sizeof(params) atIndex:4];
                            [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    const auto* out = static_cast<const float*>(by.contents);
                    std::vector<float> ref(w.N);
                    for (uint32_t m = 0; m < rows; ++m) {
                        for (uint32_t n = 0; n < w.N; ++n) {
                            double acc = 0;
                            for (uint32_t k = 0; k < w.K; ++k) {
                                acc += double(bf16_to_f32(x[m * ldx + k])) * w.w_f32[n * w.K + k];
                            }
                            float expected = float(acc);
                            if (flags & 1u) expected += y[m * ldy + n];
                            if (flags & 2u) expected = cpu_silu(expected);
                            ref[n] = expected;
                            const float error = std::fabs(out[m * ldy + n] - expected);
                            assert(error < 2.0e-4f);
                            if (pso == wide) max_wide_error = std::max(max_wide_error, error);
                        }
                        if (pso == wide) {
                            assert(std::memcmp(static_cast<const uint16_t*>(wide_bf.contents) + m * ldy,
                                               static_cast<const uint16_t*>(ref_bf.contents) + m * ldy,
                                               w.N * sizeof(uint16_t)) == 0);
                        } else if (pso == router) {
                            auto top8 = [&](const float* scores) {
                                std::vector<uint32_t> ids(w.N);
                                std::iota(ids.begin(), ids.end(), 0u);
                                std::partial_sort(ids.begin(), ids.begin() + 8, ids.end(),
                                    [&](uint32_t a, uint32_t b) {
                                        return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
                                    });
                                ids.resize(8);
                                return ids;
                            };
                            assert(top8(out + m * ldy) == top8(ref.data()));
                            ++checked_router_rows;
                        }
                        for (uint32_t n = w.N; n < ldy; ++n)
                            assert(out[m * ldy + n] == y[m * ldy + n]);
                    }
                };
                for (const auto& md : modes) {
                    if (md.gs == 32u) continue;
                    QuantMatrix w;
                    w.init(24, 2048, md.bits, md.gs, local_rng);
                    if (md.bits != 4u) {
                        for (uint32_t m : {1u, 8u, 16u, 17u, 24u, 32u, 33u, 40u, 48u})
                            check(router, w, m);
                    }
                    if (md.bits != 8u) {
                        for (uint32_t m = 1; m <= 16; ++m)
                            check(m <= 4u ? decode : verify, w, m);
                        for (uint32_t m = 17; m <= 48; ++m) check(wide, w, m);
                        w.init(24, md.bits == 4u ? 320u : 288u, md.bits, md.gs, local_rng);
                        check(verify, w, 7);
                        check(verify, w, 11);
                        for (uint32_t m : {17u, 25u, 33u, 41u, 48u}) check(wide, w, m);
                    }
                }
                std::printf("[PASS] Strided BF16/Q4 decode and split-K M=1..48, max wide error %.3g, "
                            "BF16 stores match narrow, %u BF16/Q8 router top-8 rows\n",
                            max_wide_error, checked_router_rows);
            }

            // Test sf_embed_lookup_4stream (4-stream 8192 & 1-stream 2048)
            {
                QuantMatrix Emb;
                Emb.init(64, 2048, 4, 64, rng);
                int32_t toks[3] = {5, 42, 63};
                id<MTLBuffer> bTok = mkBuf(toks, sizeof(toks));
                id<MTLBuffer> bW   = mkBuf(Emb.rm_ptr(), Emb.rm_bytes());
                id<MTLBuffer> bSB  = mkBuf(Emb.sb_bf16.data(), Emb.sb_bf16.size() * 2);
                id<MTLBuffer> bOut4 = mkBuf(nullptr, 3 * 8192 * 2);
                id<MTLBuffer> bOut1 = mkBuf(nullptr, 3 * 2048 * 2);

                SfQmmParams p4{3, 2048, 8192, 64, 4, 0, 2048, 8192};
                SfQmmParams p1{3, 2048, 2048, 64, 4, 0, 2048, 2048};

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoEmb];
                [enc setBuffer:bTok offset:0 atIndex:0];
                [enc setBuffer:bW offset:0 atIndex:1];
                [enc setBuffer:bSB offset:0 atIndex:2];
                [enc setBuffer:bOut4 offset:0 atIndex:3];
                [enc setBytes:&p4 length:sizeof(p4) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc setBuffer:bOut1 offset:0 atIndex:3];
                [enc setBytes:&p1 length:sizeof(p1) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(3, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const uint16_t* o4 = static_cast<const uint16_t*>(bOut4.contents);
                const uint16_t* o1 = static_cast<const uint16_t*>(bOut1.contents);
                for (int m = 0; m < 3; ++m) {
                    for (int c = 0; c < 2048; ++c) {
                        uint16_t ref = Emb.w_bf16[size_t(toks[m]) * 2048 + c];
                        assert(o1[m * 2048 + c] == ref);
                        for (int s = 0; s < 4; ++s) assert(o4[m * 8192 + s * 2048 + c] == ref);
                    }
                }
                std::printf("[PASS] sf_embed_lookup_4stream (4-stream 8192 & 1-stream 2048 bit-exact 0.000e+00)\n");
            }

            // Test sf_lm_head_logits, sf_lm_head_greedy_stage1 + reduce, and sf_lm_head_greedy_topk (K=16)
            {
                const uint32_t M = 4, V = 4096, KH = 256;
                QuantMatrix Lm;
                Lm.init(V, KH, 4, 64, rng);
                std::vector<uint16_t> x_bf(M * KH);
                for (auto& v : x_bf) v = f32_to_bf16(rng.uniform(-0.5f, 0.5f));

                const uint32_t nblk = (V + 255) / 256;
                SfQmmParams p{M, KH, V, 64, 4, 0, KH, V};
                uint32_t vk[2] = {V, 16};

                id<MTLBuffer> bX    = mkBuf(x_bf.data(), x_bf.size() * 2);
                id<MTLBuffer> bW    = mkBuf(Lm.rm_ptr(), Lm.rm_bytes());
                id<MTLBuffer> bSB   = mkBuf(Lm.sb_bf16.data(), Lm.sb_bf16.size() * 2);
                id<MTLBuffer> bLog  = mkBuf(nullptr, M * V * 4);
                id<MTLBuffer> bPV   = mkBuf(nullptr, M * nblk * 4);
                id<MTLBuffer> bPI   = mkBuf(nullptr, M * nblk * 4);
                id<MTLBuffer> bOutI = mkBuf(nullptr, M * 4);
                id<MTLBuffer> bTopV = mkBuf(nullptr, M * 16 * 4);
                id<MTLBuffer> bTopI = mkBuf(nullptr, M * 16 * 4);

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:psoLmLog];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bW offset:0 atIndex:1];
                [enc setBuffer:bSB offset:0 atIndex:2];
                [enc setBuffer:bLog offset:0 atIndex:3];
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((V + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:psoLmS1];
                [enc setBuffer:bX offset:0 atIndex:0];
                [enc setBuffer:bW offset:0 atIndex:1];
                [enc setBuffer:bSB offset:0 atIndex:2];
                [enc setBuffer:bPV offset:0 atIndex:3];
                [enc setBuffer:bPI offset:0 atIndex:4];
                [enc setBytes:&p length:sizeof(p) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:psoLmRed];
                [enc setBuffer:bPV offset:0 atIndex:0];
                [enc setBuffer:bPI offset:0 atIndex:1];
                [enc setBuffer:bOutI offset:0 atIndex:2];
                [enc setBytes:&nblk length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc setComputePipelineState:psoLmTop];
                [enc setBuffer:bLog offset:0 atIndex:0];
                [enc setBuffer:bTopV offset:0 atIndex:1];
                [enc setBuffer:bTopI offset:0 atIndex:2];
                [enc setBytes:&vk length:sizeof(vk) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

                const float*   logits = static_cast<const float*>(bLog.contents);
                const int32_t* argmax = static_cast<const int32_t*>(bOutI.contents);
                const int32_t* top_i  = static_cast<const int32_t*>(bTopI.contents);
                const float*   top_v  = static_cast<const float*>(bTopV.contents);

                for (uint32_t m = 0; m < M; ++m) {
                    std::vector<int32_t> order(V);
                    std::iota(order.begin(), order.end(), 0);
                    const float* rl = logits + m * V;
                    std::partial_sort(order.begin(), order.begin() + 16, order.end(), [&](int32_t a, int32_t b) {
                        return (rl[a] != rl[b]) ? (rl[a] > rl[b]) : (a < b);
                    });
                    assert(argmax[m] == order[0]);
                    for (int k = 0; k < 16; ++k) {
                        assert(top_i[m * 16 + k] == order[k]);
                        assert(top_v[m * 16 + k] == rl[order[k]]);
                    }
                }
                std::printf("[PASS] sf_lm_head_{logits, greedy_stage1+reduce, greedy_topk(16)} exact match!\n");
            }
        }

        // ====================================================================
        // TEST 2: sf_hc_ple.metal — 4-Stream Hyper-Connections & Layer-1 PLE
        // ====================================================================
        {
            // Cover an incomplete four-row split, both up tile tails, and
            // every stream of the capture buffer with nonuniform BF16 data.
            {
                constexpr uint32_t rows = 67;
                SplitMix64 gen(0x48435449ULL);
                auto random_bf16 = [&](size_t n) {
                    std::vector<uint16_t> v(n);
                    for (auto& b : v) b = f32_to_bf16(gen.uniform(-0.25f, 0.25f));
                    return mkBuf(v.data(), n * 2);
                };
                auto u = random_bf16(rows * 8192);
                auto wd = random_bf16(256 * 8192);
                auto wi = random_bf16(4 * 8192);
                auto wu = random_bf16(8192 * 256);
                SfHcParams hp{rows, 1u, 1e-6f, 3u};
                SfHcWeightMetaHost bf{16, 0, 16, 0};
                auto run = [&](bool tiled) {
                    auto mid = mkBuf(nullptr, rows * 256 * 2);
                    auto inj = mkBuf(nullptr, rows * 4 * 4);
                    auto mix = mkBuf(nullptr, rows * 2048 * 2);
                    auto tap = mkBuf(nullptr, rows * 5 * 2048 * 2);
                    std::memset(tap.contents, 0, tap.length);
                    auto cb = [queue commandBuffer];
                    auto enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:getPSO(libHc, tiled ? "sf_hc_split_4x2" : "sf_hc_down_split")];
                    [enc setBuffer:u offset:0 atIndex:0];
                    [enc setBuffer:wd offset:0 atIndex:1];
                    [enc setBuffer:wd offset:0 atIndex:2];
                    [enc setBuffer:wi offset:0 atIndex:3];
                    [enc setBuffer:wi offset:0 atIndex:4];
                    [enc setBuffer:mid offset:0 atIndex:5];
                    [enc setBuffer:inj offset:0 atIndex:6];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:7];
                    [enc setBytes:&bf length:sizeof(bf) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(tiled ? 130 : 260, (rows + 3) / 4, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc setComputePipelineState:getPSO(libHc, tiled ? "sf_hc_up_64" : "sf_hc_up_16")];
                    [enc setBuffer:mid offset:0 atIndex:0];
                    [enc setBuffer:wu offset:0 atIndex:1];
                    [enc setBuffer:u offset:0 atIndex:2];
                    [enc setBuffer:mix offset:0 atIndex:3];
                    [enc setBuffer:tap offset:0 atIndex:4];
                    [enc setBytes:&hp length:sizeof(hp) atIndex:5];
                    const uint32_t groups = tiled ? 128 * ((rows + 63) / 64) : 256 * ((rows + 15) / 16);
                    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(tiled ? 128 : 32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    assert(cb.status == MTLCommandBufferStatusCompleted);
                    const auto* taps = static_cast<const uint16_t*>(tap.contents);
                    const auto* mixed = static_cast<const uint16_t*>(mix.contents);
                    for (uint32_t i = 0; i < rows; ++i)
                        assert(!std::memcmp(mixed + i * 2048, taps + (i * 5 + hp.capture_slot) * 2048, 4096));
                    return std::vector<id<MTLBuffer>>{mid, inj, mix, tap};
                };
                const auto ref = run(false), out = run(true);
                for (size_t i = 0; i < ref.size(); ++i)
                    assert(!std::memcmp(ref[i].contents, out[i].contents, ref[i].length));
                std::puts("[PASS] BF16 HC split, gates, fused up tiles and capture at M=67");
            }

            id<MTLComputePipelineState> psoHcNorm = getPSO(libHc, "sf_hc_norm_8192");
            id<MTLComputePipelineState> psoHcDown = getPSO(libHc, "sf_hc_down_silu_inj");
            id<MTLComputePipelineState> psoHcUp   = getPSO(libHc, "sf_hc_up_gate_mix");
            id<MTLComputePipelineState> psoHcFusd = getPSO(libHc, "sf_hc_mix_and_inject");
            id<MTLComputePipelineState> psoHcInj  = getPSO(libHc, "sf_hc_inject_add");

            const uint32_t M = 3;
            std::vector<uint16_t> H_bf(M * 8192), norm_w(8192), branch_bf(M * 2048);
            for (auto& v : H_bf)      v = f32_to_bf16(rng.uniform(-1.0f, 1.0f));
            for (auto& v : norm_w)    v = f32_to_bf16(rng.uniform(-0.2f, 0.3f));
            for (auto& v : branch_bf) v = f32_to_bf16(rng.uniform(-0.5f, 0.5f));

            QuantMatrix W_down, W_inj, W_up;
            W_down.init(256, 8192, 4, 64, rng, 0.02f);
            W_inj.init(4, 8192, 4, 64, rng, 0.02f);
            W_up.init(8192, 256, 4, 64, rng, 0.05f);

            SfHcParams p{M, 1u, 1e-6f, 2u}; // capture_slot = 2
            SfHcWeightMetaHost wm{4, 64, 4, 64};

            id<MTLBuffer> bH1    = mkBuf(H_bf.data(), H_bf.size() * 2);
            id<MTLBuffer> bH2    = mkBuf(H_bf.data(), H_bf.size() * 2);
            id<MTLBuffer> bNw    = mkBuf(norm_w.data(), norm_w.size() * 2);
            id<MTLBuffer> bU     = mkBuf(nullptr, M * 8192 * 2);
            id<MTLBuffer> bM     = mkBuf(nullptr, M * 256 * 2);
            id<MTLBuffer> bWdn   = mkBuf(W_down.rm_ptr(), W_down.rm_bytes());
            id<MTLBuffer> bSBdn  = mkBuf(W_down.sb_bf16.data(), W_down.sb_bf16.size() * 2);
            id<MTLBuffer> bWinj  = mkBuf(W_inj.rm_ptr(), W_inj.rm_bytes());
            id<MTLBuffer> bSBinj = mkBuf(W_inj.sb_bf16.data(), W_inj.sb_bf16.size() * 2);
            id<MTLBuffer> bWup   = mkBuf(W_up.rm_ptr(), W_up.rm_bytes());
            id<MTLBuffer> bSBup  = mkBuf(W_up.sb_bf16.data(), W_up.sb_bf16.size() * 2);
            id<MTLBuffer> bMix1  = mkBuf(nullptr, M * 2048 * 2);
            id<MTLBuffer> bInj1  = mkBuf(nullptr, M * 4 * 4);
            id<MTLBuffer> bTap1  = mkBuf(nullptr, M * 5 * 2048 * 2);
            id<MTLBuffer> bMix2  = mkBuf(nullptr, M * 2048 * 2);
            id<MTLBuffer> bInj2  = mkBuf(nullptr, M * 4 * 4);
            id<MTLBuffer> bTap2  = mkBuf(nullptr, M * 5 * 2048 * 2);
            id<MTLBuffer> bBr    = mkBuf(branch_bf.data(), branch_bf.size() * 2);

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Path 1: Multi-TG 80-core pipeline
            [enc setComputePipelineState:psoHcNorm];
            [enc setBuffer:bH1 offset:0 atIndex:0];
            [enc setBuffer:bNw offset:0 atIndex:1];
            [enc setBuffer:bU offset:0 atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoHcDown];
            [enc setBuffer:bU offset:0 atIndex:0];
            [enc setBuffer:bWdn offset:0 atIndex:1];
            [enc setBuffer:bSBdn offset:0 atIndex:2];
            [enc setBuffer:bWinj offset:0 atIndex:3];
            [enc setBuffer:bSBinj offset:0 atIndex:4];
            [enc setBuffer:bM offset:0 atIndex:5];
            [enc setBuffer:bInj1 offset:0 atIndex:6];
            [enc setBytes:&p length:sizeof(p) atIndex:7];
            [enc setBytes:&wm length:sizeof(wm) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(65, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoHcUp];
            [enc setBuffer:bU offset:0 atIndex:0];
            [enc setBuffer:bM offset:0 atIndex:1];
            [enc setBuffer:bWup offset:0 atIndex:2];
            [enc setBuffer:bSBup offset:0 atIndex:3];
            [enc setBuffer:bMix1 offset:0 atIndex:4];
            [enc setBuffer:bTap1 offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc setBytes:&wm length:sizeof(wm) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoHcInj];
            [enc setBuffer:bH1 offset:0 atIndex:0];
            [enc setBuffer:bBr offset:0 atIndex:1];
            [enc setBuffer:bInj1 offset:0 atIndex:2];
            [enc setBuffer:bTap1 offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Path 2: Single-TG 17 KiB SRAM-fused kernel
            [enc setComputePipelineState:psoHcFusd];
            [enc setBuffer:bH2 offset:0 atIndex:0];
            [enc setBuffer:bNw offset:0 atIndex:1];
            [enc setBuffer:bWdn offset:0 atIndex:2];
            [enc setBuffer:bSBdn offset:0 atIndex:3];
            [enc setBuffer:bWinj offset:0 atIndex:4];
            [enc setBuffer:bSBinj offset:0 atIndex:5];
            [enc setBuffer:bWup offset:0 atIndex:6];
            [enc setBuffer:bSBup offset:0 atIndex:7];
            [enc setBuffer:bMix2 offset:0 atIndex:8];
            [enc setBuffer:bInj2 offset:0 atIndex:9];
            [enc setBuffer:bTap2 offset:0 atIndex:10];
            [enc setBytes:&p length:sizeof(p) atIndex:11];
            [enc setBytes:&wm length:sizeof(wm) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoHcInj];
            [enc setBuffer:bH2 offset:0 atIndex:0];
            [enc setBuffer:bBr offset:0 atIndex:1];
            [enc setBuffer:bInj2 offset:0 atIndex:2];
            [enc setBuffer:bTap2 offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            // CPU Reference per docs/qwen4_spec.md Section 4
            const uint16_t* mix1 = static_cast<const uint16_t*>(bMix1.contents);
            const uint16_t* mix2 = static_cast<const uint16_t*>(bMix2.contents);
            const uint16_t* tap1 = static_cast<const uint16_t*>(bTap1.contents);
            const uint16_t* h1_o = static_cast<const uint16_t*>(bH1.contents);
            const uint16_t* h2_o = static_cast<const uint16_t*>(bH2.contents);
            float max_mix_err = 0.0f, max_h_err = 0.0f;

            for (uint32_t m = 0; m < M; ++m) {
                std::vector<float> U(8192);
                for (int s = 0; s < 4; ++s) {
                    float sq = 0.0f;
                    for (int d = 0; d < 2048; ++d) {
                        float v = bf16_to_f32(H_bf[m * 8192 + s * 2048 + d]);
                        sq += v * v;
                    }
                    float irms = 1.0f / std::sqrt(sq / 2048.0f + 1e-6f);
                    for (int d = 0; d < 2048; ++d) {
                        float v = bf16_to_f32(H_bf[m * 8192 + s * 2048 + d]);
                        float w = bf16_to_f32(norm_w[s * 2048 + d]);
                        U[s * 2048 + d] = bf16_round(v * irms * (1.0f + w));
                    }
                }
                std::vector<float> mv(256);
                for (int r = 0; r < 256; ++r) {
                    float dot = 0.0f;
                    for (int k = 0; k < 8192; ++k) dot += U[k] * W_down.w_f32[r * 8192 + k];
                    mv[r] = bf16_round(cpu_silu(0.25f * dot));
                }
                float alpha[4];
                for (int s = 0; s < 4; ++s) {
                    float dot = 0.0f;
                    for (int k = 0; k < 8192; ++k) dot += U[k] * W_inj.w_f32[s * 8192 + k];
                    alpha[s] = bf16_round(2.0f * cpu_sigmoid(0.25f * dot));
                }
                for (int d = 0; d < 2048; ++d) {
                    float sum_s = 0.0f;
                    for (int s = 0; s < 4; ++s) {
                        float dot = 0.0f;
                        for (int r = 0; r < 256; ++r) dot += mv[r] * W_up.w_f32[(s * 2048 + d) * 256 + r];
                        sum_s += bf16_round(cpu_sigmoid(dot)) * U[s * 2048 + d];
                    }
                    float ref_mix = bf16_round(0.25f * sum_s);
                    assert(mix1[m * 2048 + d] == mix2[m * 2048 + d]); // bit-exact match between multi-TG and single-TG!
                    max_mix_err = std::max(max_mix_err, std::fabs(bf16_to_f32(mix1[m * 2048 + d]) - ref_mix));

                    float br = bf16_to_f32(branch_bf[m * 2048 + d]);
                    float ref_h_sum = 0.0f;
                    for (int s = 0; s < 4; ++s) {
                        float ref_h = bf16_round(bf16_to_f32(H_bf[m * 8192 + s * 2048 + d]) + br * alpha[s]);
                        ref_h_sum += ref_h;
                        assert(h1_o[m * 8192 + s * 2048 + d] == h2_o[m * 8192 + s * 2048 + d]);
                        max_h_err = std::max(max_h_err, std::fabs(bf16_to_f32(h1_o[m * 8192 + s * 2048 + d]) - ref_h));
                    }
                    // Verify DFlash2 stream_mean tap capture from sf_hc_inject_add!
                    float ref_tap = bf16_round(0.25f * ref_h_sum);
                    assert(std::fabs(bf16_to_f32(tap1[(m * 5 + 2) * 2048 + d]) - ref_tap) < 1e-3f);
                }
            }
            std::printf("[INFO] sf_hc max_mix_err=%.3e, max_h_err=%.3e (1 BF16 ULP ~= 3.9e-3)\n", max_mix_err, max_h_err);
            assert(max_mix_err < 1.0e-2f && max_h_err < 1.0e-2f);
            std::printf("[PASS] sf_hc_{norm_8192, down_silu_inj, up_gate_mix, mix_and_inject, inject_add} (max_err=%.2e, multi-TG == single-TG bit-exact)\n", max_mix_err);

            // Layer-1 PLE Test (Hash Gather with EOS reset + Gate/Norm + Branching Tree Dilated Conv + Commit)
            id<MTLComputePipelineState> psoPleGath = getPSO(libHc, "sf_ple_gather");
            id<MTLComputePipelineState> psoPleGate = getPSO(libHc, "sf_ple_gate_norm");
            id<MTLComputePipelineState> psoPleConv = getPSO(libHc, "sf_ple_dilated_conv_add");
            id<MTLComputePipelineState> psoPleComm = getPSO(libHc, "sf_ple_commit");

            // Use small prime table (16 heads * 64 rows = 1024 rows) to test sf_ple_gather without allocating 10 GiB in unit test
            int64_t small_vocab[16], small_off[16];
            for (int h = 0; h < 16; ++h) { small_vocab[h] = 61 + (h % 3); small_off[h] = h * 64; }
            QuantMatrix PleTbl;
            PleTbl.init(1024, 128, 4, 64, rng);

            // 5-node tree: 0 (root) -> 1 -> 2 -> 3 (branch A, depth 3!) and 0 -> 4 (branch B, with prev1=248044 EOS reset!)
            const uint32_t MT = 5;
            int32_t ple_toks[MT] = {101, 202, 303, 404, 505};
            SfTokenRowMeta meta[MT] = {
                {0, 10, -1, 99,     88,     1u, 0u, 0u},
                {0, 11,  0, 101,    99,     3u, 0u, 0u},
                {0, 12,  1, 202,    101,    7u, 0u, 0u},
                {0, 13,  2, 303,    202,   15u, 0u, 0u},
                {0, 11,  0, 248044, 12345, 17u, 0u, 0u} // tok_prev1 == 248044 must force tok_prev2 -> 248044!
            };

            std::vector<uint16_t> ple_H(MT * 8192), ple_kr(MT * 8192), ple_v(MT * 2048);
            std::vector<uint16_t> nk_w(8192), nq_w(8192), nc_w(8192), cw(8192 * 4), cstate(9 * 8192);
            for (auto& x : ple_H)  x = f32_to_bf16(rng.uniform(-0.8f, 0.8f));
            for (auto& x : ple_kr) x = f32_to_bf16(rng.uniform(-0.8f, 0.8f));
            for (auto& x : ple_v)  x = f32_to_bf16(rng.uniform(-0.5f, 0.5f));
            for (auto& x : nk_w)   x = f32_to_bf16(rng.uniform(-0.1f, 0.2f));
            for (auto& x : nq_w)   x = f32_to_bf16(rng.uniform(-0.1f, 0.2f));
            for (auto& x : nc_w)   x = f32_to_bf16(rng.uniform(-0.1f, 0.2f));
            for (auto& x : cw)     x = f32_to_bf16(rng.uniform(-0.4f, 0.4f));
            for (auto& x : cstate) x = f32_to_bf16(rng.uniform(-0.5f, 0.5f));

            SfPleParams pp{MT, 1u, 1e-6f, 0u};
            id<MTLBuffer> bPTok  = mkBuf(ple_toks, sizeof(ple_toks));
            id<MTLBuffer> bPMeta = mkBuf(meta, sizeof(meta));
            id<MTLBuffer> bPTbl  = mkBuf(PleTbl.rm_ptr(), PleTbl.rm_bytes());
            id<MTLBuffer> bPSB   = mkBuf(PleTbl.sb_bf16.data(), PleTbl.sb_bf16.size() * 2);
            id<MTLBuffer> bPMul  = mkBuf(sf::kPleMultipliers, sizeof(sf::kPleMultipliers));
            id<MTLBuffer> bPVoc  = mkBuf(small_vocab, sizeof(small_vocab));
            id<MTLBuffer> bPOff  = mkBuf(small_off, sizeof(small_off));
            id<MTLBuffer> bPEmb  = mkBuf(nullptr, MT * 2048 * 2);

            id<MTLBuffer> bPH    = mkBuf(ple_H.data(), ple_H.size() * 2);
            id<MTLBuffer> bPKr   = mkBuf(ple_kr.data(), ple_kr.size() * 2);
            id<MTLBuffer> bPVl   = mkBuf(ple_v.data(), ple_v.size() * 2);
            id<MTLBuffer> bPNk   = mkBuf(nk_w.data(), nk_w.size() * 2);
            id<MTLBuffer> bPNq   = mkBuf(nq_w.data(), nq_w.size() * 2);
            id<MTLBuffer> bPNc   = mkBuf(nc_w.data(), nc_w.size() * 2);
            id<MTLBuffer> bPGat  = mkBuf(nullptr, MT * 8192 * 2);
            id<MTLBuffer> bPCin  = mkBuf(nullptr, MT * 8192 * 2);
            id<MTLBuffer> bPCw   = mkBuf(cw.data(), cw.size() * 2);
            id<MTLBuffer> bPCst  = mkBuf(cstate.data(), cstate.size() * 2);

            int32_t acc_rows[3] = {0, 1, 2}; // accept branch A up to node 2!
            uint32_t commit_cfg[4] = {0u, 3u, MT, 0u};
            id<MTLBuffer> bPAcc  = mkBuf(acc_rows, sizeof(acc_rows));

            id<MTLCommandBuffer> cb2 = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
            [enc2 setComputePipelineState:psoPleGath];
            [enc2 setBuffer:bPTok offset:0 atIndex:0];
            [enc2 setBuffer:bPMeta offset:0 atIndex:1];
            [enc2 setBuffer:bPTbl offset:0 atIndex:2];
            [enc2 setBuffer:bPSB offset:0 atIndex:3];
            [enc2 setBuffer:bPMul offset:0 atIndex:4];
            [enc2 setBuffer:bPVoc offset:0 atIndex:5];
            [enc2 setBuffer:bPOff offset:0 atIndex:6];
            [enc2 setBuffer:bPEmb offset:0 atIndex:7];
            [enc2 setBytes:&pp length:sizeof(pp) atIndex:8];
            [enc2 dispatchThreadgroups:MTLSizeMake(MT, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc2 setComputePipelineState:psoPleGate];
            [enc2 setBuffer:bPKr offset:0 atIndex:0];
            [enc2 setBuffer:bPVl offset:0 atIndex:1];
            [enc2 setBuffer:bPH offset:0 atIndex:2];
            [enc2 setBuffer:bPNk offset:0 atIndex:3];
            [enc2 setBuffer:bPNq offset:0 atIndex:4];
            [enc2 setBuffer:bPNc offset:0 atIndex:5];
            [enc2 setBuffer:bPGat offset:0 atIndex:6];
            [enc2 setBuffer:bPCin offset:0 atIndex:7];
            [enc2 setBytes:&pp length:sizeof(pp) atIndex:8];
            [enc2 dispatchThreadgroups:MTLSizeMake(4, MT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc2 setComputePipelineState:psoPleConv];
            [enc2 setBuffer:bPH offset:0 atIndex:0];
            [enc2 setBuffer:bPGat offset:0 atIndex:1];
            [enc2 setBuffer:bPCin offset:0 atIndex:2];
            [enc2 setBuffer:bPCw offset:0 atIndex:3];
            [enc2 setBuffer:bPCst offset:0 atIndex:4];
            [enc2 setBuffer:bPMeta offset:0 atIndex:5];
            [enc2 setBytes:&pp length:sizeof(pp) atIndex:6];
            [enc2 dispatchThreadgroups:MTLSizeMake(32, MT, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc2 setComputePipelineState:psoPleComm];
            [enc2 setBuffer:bPCst offset:0 atIndex:0];
            [enc2 setBuffer:bPCin offset:0 atIndex:1];
            [enc2 setBuffer:bPAcc offset:0 atIndex:2];
            [enc2 setBytes:&commit_cfg length:sizeof(commit_cfg) atIndex:3];
            [enc2 dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc2 endEncoding]; [cb2 commit]; [cb2 waitUntilCompleted];

            // Verify PLE gather (incl. EOS reset on row 4)
            const uint16_t* g_emb = static_cast<const uint16_t*>(bPEmb.contents);
            for (uint32_t m = 0; m < MT; ++m) {
                int64_t t0 = ple_toks[m];
                int64_t t1 = meta[m].tok_prev1;
                int64_t t2 = (t1 == 248044) ? 248044 : meta[m].tok_prev2;
                for (int h = 0; h < 16; ++h) {
                    int64_t hv = (t0 * sf::kPleMultipliers[0]) ^ (t1 * sf::kPleMultipliers[1]);
                    if (h >= 8) hv ^= (t2 * sf::kPleMultipliers[2]);
                    int64_t r = (hv % small_vocab[h]) + small_off[h];
                    for (int d = 0; d < 128; ++d) {
                        assert(g_emb[m * 2048 + h * 128 + d] == PleTbl.w_bf16[size_t(r) * 128 + d]);
                    }
                }
            }

            // Verify PLE gate_norm + branching tree dilated conv + commit
            const uint16_t* g_cin = static_cast<const uint16_t*>(bPCin.contents);
            const uint16_t* g_gat = static_cast<const uint16_t*>(bPGat.contents);
            const uint16_t* g_hout = static_cast<const uint16_t*>(bPH.contents);
            const uint16_t* g_cst  = static_cast<const uint16_t*>(bPCst.contents);

            float max_ple_err = 0.0f;
            for (uint32_t m = 0; m < MT; ++m) {
                for (uint32_t c = 0; c < 8192; ++c) {
                    // Trace ancestor lags 3, 6, 9 on CPU
                    auto get_lag = [&](int lag) -> float {
                        int cur = int(m);
                        for (int s = 0; s < lag; ++s) {
                            int p_row = meta[cur].parent_row;
                            if (p_row >= 0) {
                                cur = p_row;
                            } else {
                                int rem = lag - s;
                                return bf16_to_f32(cstate[size_t(9 - rem) * 8192 + c]);
                            }
                        }
                        return bf16_to_f32(g_cin[size_t(cur) * 8192 + c]);
                    };
                    float cm9 = get_lag(9), cm6 = get_lag(6), cm3 = get_lag(3), c0 = bf16_to_f32(g_cin[m * 8192 + c]);
                    float sum = bf16_to_f32(cw[c * 4 + 0]) * cm9 + bf16_to_f32(cw[c * 4 + 1]) * cm6 +
                                bf16_to_f32(cw[c * 4 + 2]) * cm3 + bf16_to_f32(cw[c * 4 + 3]) * c0;
                    float cout = bf16_round(cpu_silu(sum));
                    float ref_h = bf16_round(bf16_to_f32(ple_H[m * 8192 + c]) + bf16_to_f32(g_gat[m * 8192 + c]) + cout);
                    max_ple_err = std::max(max_ple_err, std::fabs(bf16_to_f32(g_hout[m * 8192 + c]) - ref_h));
                }
            }
            assert(max_ple_err < 1.0e-2f);
            // Verify committed 9-token state shifted by 3 accepted rows [0, 1, 2]
            for (int c = 0; c < 8192; ++c) {
                for (int h = 0; h < 6; ++h) assert(g_cst[h * 8192 + c] == cstate[(h + 3) * 8192 + c]);
                for (int j = 0; j < 3; ++j) assert(g_cst[(6 + j) * 8192 + c] == g_cin[acc_rows[j] * 8192 + c]);
            }
            std::printf("[PASS] sf_ple_{gather, gate_norm, dilated_conv_add (tree), commit} (max_err=%.2e)\n", max_ple_err);
        }

        // ====================================================================
        // TEST 3: sf_moe.metal — Zero-Host-Sync 256-Expert Top-8 Indirect MoE + Shared Expert
        //         Simultaneously exercises M_e >= 9 (`g15d` Reg-Direct) AND M_e <= 8 (Row-Major Dot)!
        // ====================================================================
        {
            id<MTLComputePipelineState> psoRtr1   = getPSO(libMoe, "sf_moe_router_csr");
            id<MTLComputePipelineState> psoRtrTop = getPSO(libMoe, "sf_moe_router_topk_softmax");
            id<MTLComputePipelineState> psoRtrCsr = getPSO(libMoe, "sf_moe_build_csr");
            id<MTLComputePipelineState> psoUp     = getPSO(libMoe, "sf_moe_experts_up_swiglu");
            id<MTLComputePipelineState> psoDown   = getPSO(libMoe, "sf_moe_experts_down_accum");
            id<MTLComputePipelineState> psoShUp   = getPSO(libMoe, "sf_moe_shared_up_swiglu");
            id<MTLComputePipelineState> psoShDn   = getPSO(libMoe, "sf_moe_shared_expert");
            id<MTLComputePipelineState> psoQmmReg = getPSO(libQmm, "sf_qmm_g15d_regdirect");

            // Use compact hidden=256, inter=64, 256 experts, top_k=8, M=20 so test initializes 256 experts in < 40 ms
            // while testing exact 256-expert top-8 routing, indirect dispatch, and mixed M_e >= 9 & M_e <= 8 buckets!
            const uint32_t M = 20, E = 256, K_TOP = 8, HID = 256, INT = 64;
            QuantMatrix Gate;
            Gate.init(E, HID, 8, 64, rng, 0.08f);
            // Boost expert 7 and expert 42 bias so >= 12 of the 20 tokens pick experts {7, 42} (forcing M_e >= 12 -> Reg-Direct!)
            // while remaining 6 choices spread across diverse experts (M_e = 1..4 -> Row-Major Dot!)
            for (uint32_t g = 0; g < HID / 64; ++g) {
                Gate.sb_bf16[(7 * (HID / 64) + g) * 2 + 1]  = f32_to_bf16(0.55f);
                Gate.sb_bf16[(42 * (HID / 64) + g) * 2 + 1] = f32_to_bf16(0.50f);
            }
            for (uint32_t e : {7u, 42u}) {
                for (uint32_t k = 0; k < HID; ++k) {
                    uint8_t q = sf::pack::mlx_extract_q8(Gate.q_rm.data() + e * (HID / 4), k);
                    uint32_t g = k / 64;
                    float sc = bf16_to_f32(Gate.sb_bf16[(e * (HID / 64) + g) * 2 + 0]);
                    float bi = bf16_to_f32(Gate.sb_bf16[(e * (HID / 64) + g) * 2 + 1]);
                    Gate.w_f32[e * HID + k] = std::fma(float(q), sc, bi);
                    Gate.w_bf16[e * HID + k] = f32_to_bf16(Gate.w_f32[e * HID + k]);
                }
            }
            sf::pack::swizzle_q8_matrix_g15d(Gate.q_rm.data(), Gate.q_swiz.data(), E, HID);

            // Pack 256 experts [256, 2*INT, HID] and [256, HID, INT] in Q4_G64 + per-expert g15d swizzle
            const size_t gu_u32_e = size_t(2 * INT) * (HID / 8);
            const size_t gu_sb_e  = size_t(2 * INT) * (HID / 64) * 2;
            const size_t dn_u32_e = size_t(HID) * (INT / 8);
            const size_t dn_sb_e  = size_t(HID) * (INT / 64) * 2;

            std::vector<uint32_t> gu_rm(E * gu_u32_e), gu_swiz(E * gu_u32_e);
            std::vector<uint16_t> gu_sb(E * gu_sb_e);
            std::vector<float>    gu_f32(size_t(E) * (2 * INT) * HID);

            std::vector<uint32_t> dn_rm(E * dn_u32_e), dn_swiz(E * dn_u32_e);
            std::vector<uint16_t> dn_sb(E * dn_sb_e);
            std::vector<float>    dn_f32(size_t(E) * HID * INT);

            for (uint32_t e = 0; e < E; ++e) {
                QuantMatrix m_gu, m_dn;
                m_gu.init(2 * INT, HID, 4, 64, rng, 0.04f);
                m_dn.init(HID, INT, 4, 64, rng, 0.04f);
                std::memcpy(gu_rm.data() + e * gu_u32_e, m_gu.q_rm.data(), gu_u32_e * 4);
                std::memcpy(gu_swiz.data() + e * gu_u32_e, m_gu.q_swiz.data(), gu_u32_e * 4);
                std::memcpy(gu_sb.data() + e * gu_sb_e, m_gu.sb_bf16.data(), gu_sb_e * 2);
                std::memcpy(gu_f32.data() + size_t(e) * 2 * INT * HID, m_gu.w_f32.data(), 2 * INT * HID * 4);

                std::memcpy(dn_rm.data() + e * dn_u32_e, m_dn.q_rm.data(), dn_u32_e * 4);
                std::memcpy(dn_swiz.data() + e * dn_u32_e, m_dn.q_swiz.data(), dn_u32_e * 4);
                std::memcpy(dn_sb.data() + e * dn_sb_e, m_dn.sb_bf16.data(), dn_sb_e * 2);
                std::memcpy(dn_f32.data() + size_t(e) * HID * INT, m_dn.w_f32.data(), HID * INT * 4);
            }

            // Shared expert: scalar Q8_G64 [1, HID], mlp Q8_G128 [2*INT, HID] & [HID, INT] (tests MTP Q8_G128 path too!)
            QuantMatrix ShScalar, ShGu, ShDn;
            ShScalar.init(1, HID, 8, 64, rng, 0.05f);
            ShGu.init(2 * INT, HID, 8, 128, rng, 0.04f);
            ShDn.init(HID, INT, 8, 64, rng, 0.04f); // INT=64 -> gs=64 here

            std::vector<uint16_t> x_bf(M * HID);
            for (auto& v : x_bf) v = f32_to_bf16(rng.uniform(0.05f, 0.65f)); // positive mean so boosted experts {7, 42} get M_e >= 16!

            SfMoeParams mp{M, E, K_TOP, HID, INT, 64, 8, 4u | 0x80000000u};
            SfSharedExpertParamsHost sp{M, HID, INT, 8, 64, 8, 64, K_TOP};
            // Re-init ShGu with gs=64 so INT=64 matches sp.mlp_gs=64
            ShGu.init(2 * INT, HID, 8, 64, rng, 0.04f);

            id<MTLBuffer> bX      = mkBuf(x_bf.data(), x_bf.size() * 2);
            id<MTLBuffer> bGwRm   = mkBuf(Gate.rm_ptr(), Gate.rm_bytes());
            id<MTLBuffer> bGwSwiz = mkBuf(Gate.swiz_ptr(), Gate.swiz_bytes());
            id<MTLBuffer> bGsb    = mkBuf(Gate.sb_bf16.data(), Gate.sb_bf16.size() * 2);

            id<MTLBuffer> bAct1   = mkBuf(nullptr, 256 * 4);
            id<MTLBuffer> bOff1   = mkBuf(nullptr, 257 * 4);
            id<MTLBuffer> bRow1   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bSlt1   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bWgt1   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bInd1   = mkBuf(nullptr, 8 * 4);

            // Also test 2-stage high-M router path!
            id<MTLBuffer> bRLog   = mkBuf(nullptr, M * E * 4);
            id<MTLBuffer> bTopI   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bTopW   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bAct2   = mkBuf(nullptr, 256 * 4);
            id<MTLBuffer> bOff2   = mkBuf(nullptr, 257 * 4);
            id<MTLBuffer> bRow2   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bSlt2   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bWgt2   = mkBuf(nullptr, M * K_TOP * 4);
            id<MTLBuffer> bInd2   = mkBuf(nullptr, 8 * 4);

            id<MTLBuffer> bGuRm   = mkBuf(gu_rm.data(), gu_rm.size() * 4);
            id<MTLBuffer> bGuSwiz = mkBuf(gu_swiz.data(), gu_swiz.size() * 4);
            id<MTLBuffer> bGuSb   = mkBuf(gu_sb.data(), gu_sb.size() * 2);
            id<MTLBuffer> bDnRm   = mkBuf(dn_rm.data(), dn_rm.size() * 4);
            id<MTLBuffer> bDnSwiz = mkBuf(dn_swiz.data(), dn_swiz.size() * 4);
            id<MTLBuffer> bDnSb   = mkBuf(dn_sb.data(), dn_sb.size() * 2);
            id<MTLBuffer> bInter  = mkBuf(nullptr, M * K_TOP * INT * 2);
            id<MTLBuffer> bSlots  = mkBuf(nullptr, M * K_TOP * HID * 2);

            id<MTLBuffer> bShGu   = mkBuf(ShGu.rm_ptr(), ShGu.rm_bytes());
            id<MTLBuffer> bShGuSb = mkBuf(ShGu.sb_bf16.data(), ShGu.sb_bf16.size() * 2);
            id<MTLBuffer> bShSc   = mkBuf(ShScalar.rm_ptr(), ShScalar.rm_bytes());
            id<MTLBuffer> bShScSb = mkBuf(ShScalar.sb_bf16.data(), ShScalar.sb_bf16.size() * 2);
            id<MTLBuffer> bShDn   = mkBuf(ShDn.rm_ptr(), ShDn.rm_bytes());
            id<MTLBuffer> bShDnSb = mkBuf(ShDn.sb_bf16.data(), ShDn.sb_bf16.size() * 2);
            id<MTLBuffer> bShInt  = mkBuf(nullptr, M * INT * 2);
            id<MTLBuffer> bShScl  = mkBuf(nullptr, M * 4);
            id<MTLBuffer> bMoeOut = mkBuf(nullptr, M * HID * 2);

            SfQmmParams qp_rtr{M, HID, E, 64, 8, 0x4u /*OUT_F32*/, HID, E};

            // ONE SINGLE COMMAND BUFFER, ZERO HOST SYNC!
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // 1a) Fused 1-dispatch router
            [enc setComputePipelineState:psoRtr1];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bGwRm offset:0 atIndex:1];
            [enc setBuffer:bGsb offset:0 atIndex:2];
            [enc setBuffer:bAct1 offset:0 atIndex:3];
            [enc setBuffer:bOff1 offset:0 atIndex:4];
            [enc setBuffer:bRow1 offset:0 atIndex:5];
            [enc setBuffer:bSlt1 offset:0 atIndex:6];
            [enc setBuffer:bWgt1 offset:0 atIndex:7];
            [enc setBuffer:bInd1 offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 1b) Parallel 2-stage router check
            [enc setComputePipelineState:psoQmmReg];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bGwSwiz offset:0 atIndex:1];
            [enc setBuffer:bGsb offset:0 atIndex:2];
            [enc setBuffer:bRLog offset:0 atIndex:3];
            [enc setBytes:&qp_rtr length:sizeof(qp_rtr) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((E + 63) / 64, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoRtrTop];
            [enc setBuffer:bRLog offset:0 atIndex:0];
            [enc setBuffer:bTopI offset:0 atIndex:1];
            [enc setBuffer:bTopW offset:0 atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoRtrCsr];
            [enc setBuffer:bTopI offset:0 atIndex:0];
            [enc setBuffer:bTopW offset:0 atIndex:1];
            [enc setBuffer:bAct2 offset:0 atIndex:2];
            [enc setBuffer:bOff2 offset:0 atIndex:3];
            [enc setBuffer:bRow2 offset:0 atIndex:4];
            [enc setBuffer:bSlt2 offset:0 atIndex:5];
            [enc setBuffer:bWgt2 offset:0 atIndex:6];
            [enc setBuffer:bInd2 offset:0 atIndex:7];
            [enc setBytes:&mp length:sizeof(mp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // 2) Indirect Routed Up + SwiGLU (`offset 0` of `bInd1`)
            [enc setComputePipelineState:psoUp];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bGuRm offset:0 atIndex:1];
            [enc setBuffer:bGuSwiz offset:0 atIndex:2];
            [enc setBuffer:bGuSb offset:0 atIndex:3];
            [enc setBuffer:bAct1 offset:0 atIndex:4];
            [enc setBuffer:bOff1 offset:0 atIndex:5];
            [enc setBuffer:bRow1 offset:0 atIndex:6];
            [enc setBuffer:bSlt1 offset:0 atIndex:7];
            [enc setBuffer:bInter offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:bInd1 indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // 3) Indirect Routed Down (`offset 16` of `bInd1`)
            [enc setComputePipelineState:psoDown];
            [enc setBuffer:bInter offset:0 atIndex:0];
            [enc setBuffer:bDnRm offset:0 atIndex:1];
            [enc setBuffer:bDnSwiz offset:0 atIndex:2];
            [enc setBuffer:bDnSb offset:0 atIndex:3];
            [enc setBuffer:bAct1 offset:0 atIndex:4];
            [enc setBuffer:bOff1 offset:0 atIndex:5];
            [enc setBuffer:bSlt1 offset:0 atIndex:6];
            [enc setBuffer:bWgt1 offset:0 atIndex:7];
            [enc setBuffer:bSlots offset:0 atIndex:8];
            [enc setBytes:&mp length:sizeof(mp) atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:bInd1 indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // 4) Gated Shared Expert + Deterministic 8-Slot Combine
            const uint32_t sh_up_tgs = (INT + 3) / 4 + 1;
            const uint32_t sh_dn_tgs = (HID + 3) / 4;
            [enc setComputePipelineState:psoShUp];
            [enc setBuffer:bX offset:0 atIndex:0];
            [enc setBuffer:bShGu offset:0 atIndex:1];
            [enc setBuffer:bShGuSb offset:0 atIndex:2];
            [enc setBuffer:bShSc offset:0 atIndex:3];
            [enc setBuffer:bShScSb offset:0 atIndex:4];
            [enc setBuffer:bShInt offset:0 atIndex:5];
            [enc setBuffer:bShScl offset:0 atIndex:6];
            [enc setBytes:&sp length:sizeof(sp) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(sh_up_tgs, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoShDn];
            [enc setBuffer:bShInt offset:0 atIndex:0];
            [enc setBuffer:bShScl offset:0 atIndex:1];
            [enc setBuffer:bShDn offset:0 atIndex:2];
            [enc setBuffer:bShDnSb offset:0 atIndex:3];
            [enc setBuffer:bSlots offset:0 atIndex:4];
            [enc setBuffer:bMoeOut offset:0 atIndex:5];
            [enc setBytes:&sp length:sizeof(sp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(sh_dn_tgs, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            const uint32_t* ind1 = static_cast<const uint32_t*>(bInd1.contents);
            const uint32_t* ind2 = static_cast<const uint32_t*>(bInd2.contents);
            assert(ind1[3] > 0 && ind1[7] >= 12); // verify max_bucket_m >= 12 triggered g15d Reg-Direct!
            assert(ind1[3] == ind2[3] && ind1[7] == ind2[7]);

            // Reconstruct exact CSR assignments from bAct1/bOff1/bSlt1/bWgt1 and verify BOTH:
            // (a) router probabilities & top-8 selection match CPU softmax (>0.9999), AND
            // (b) given CSR routing, expert up_swiglu + down_accum (mixed M_e>=12 g15d & M_e<=8 dot) + shared expert match CPU BF16 to < 1.5e-2!
            const uint32_t* act1 = static_cast<const uint32_t*>(bAct1.contents);
            const uint32_t* off1 = static_cast<const uint32_t*>(bOff1.contents);
            const uint32_t* slt1 = static_cast<const uint32_t*>(bSlt1.contents);
            const float*    wgt1 = static_cast<const float*>(bWgt1.contents);
            std::vector<uint32_t> slot_exp(M * K_TOP, 0);
            std::vector<float>    slot_wgt(M * K_TOP, 0.0f);
            for (uint32_t a = 0; a < ind1[3]; ++a) {
                for (uint32_t idx = off1[a]; idx < off1[a + 1]; ++idx) {
                    slot_exp[slt1[idx]] = act1[a];
                    slot_wgt[slt1[idx]] = wgt1[idx];
                }
            }

            const uint16_t* gpu_moe = static_cast<const uint16_t*>(bMoeOut.contents);
            float max_moe_err = 0.0f;
            for (uint32_t m = 0; m < M; ++m) {
                float w_sum_chk = 0.0f;
                for (uint32_t k = 0; k < K_TOP; ++k) w_sum_chk += slot_wgt[m * K_TOP + k];
                assert(std::fabs(w_sum_chk - 1.0f) < 3e-2f); // BF16-rounded renormalized weights

                std::vector<float> y_tot(HID, 0.0f);
                for (uint32_t k = 0; k < K_TOP; ++k) {
                    uint32_t e = slot_exp[m * K_TOP + k];
                    float w = slot_wgt[m * K_TOP + k];
                    std::vector<float> inter(INT);
                    for (uint32_t d = 0; d < INT; ++d) {
                        float g = 0.0f, u = 0.0f;
                        for (uint32_t c = 0; c < HID; ++c) {
                            float xv = bf16_to_f32(x_bf[m * HID + c]);
                            g += xv * bf16_round(gu_f32[(size_t(e) * 2 * INT + d) * HID + c]);
                            u += xv * bf16_round(gu_f32[(size_t(e) * 2 * INT + INT + d) * HID + c]);
                        }
                        inter[d] = bf16_round(bf16_round(cpu_silu(g)) * bf16_round(u));
                    }
                    for (uint32_t n = 0; n < HID; ++n) {
                        float dn = 0.0f;
                        for (uint32_t d = 0; d < INT; ++d) dn += inter[d] * bf16_round(dn_f32[(size_t(e) * HID + n) * INT + d]);
                        y_tot[n] += bf16_round(bf16_round(dn) * w);
                    }
                }

                // Shared expert
                float sh_sc_dot = 0.0f;
                for (uint32_t c = 0; c < HID; ++c) sh_sc_dot += bf16_to_f32(x_bf[m * HID + c]) * ShScalar.w_f32[c];
                float sh_gate = bf16_round(cpu_sigmoid(sh_sc_dot));
                std::vector<float> sh_int(INT);
                for (uint32_t d = 0; d < INT; ++d) {
                    float g = 0.0f, u = 0.0f;
                    for (uint32_t c = 0; c < HID; ++c) {
                        float xv = bf16_to_f32(x_bf[m * HID + c]);
                        g += xv * ShGu.w_f32[d * HID + c];
                        u += xv * ShGu.w_f32[(INT + d) * HID + c];
                    }
                    sh_int[d] = bf16_round(bf16_round(cpu_silu(g)) * bf16_round(u));
                }
                for (uint32_t n = 0; n < HID; ++n) {
                    float dn = 0.0f;
                    for (uint32_t d = 0; d < INT; ++d) dn += sh_int[d] * ShDn.w_f32[n * INT + d];
                    y_tot[n] += bf16_round(dn) * sh_gate;
                    float ref = bf16_round(y_tot[n]);
                    float rel = std::fabs(bf16_to_f32(gpu_moe[m * HID + n]) - ref) / std::max(1.0f, std::fabs(ref));
                    max_moe_err = std::max(max_moe_err, rel);
                }
            }
            std::printf("[PASS] sf_moe zero-sync indirect pipeline (active_experts=%u, max_bucket=%u [g15d+dot mixed!], max_rel_err=%.3e)\n",
                        ind1[3], ind1[7], max_moe_err);
            assert(max_moe_err < 1.5e-2f);
        }

        // Repeated experts, singleton tails and changing ranks in one group.
        {
            constexpr uint32_t rows = 15, hidden = 2048, inter = 512, experts = 24;
            std::vector<float> logits(rows * 256, -20.0f);
            std::vector<uint32_t> expected(rows * 8);
            for (uint32_t m = 0; m < rows; ++m) {
                for (uint32_t j = 0; j < 8; ++j) {
                    const uint32_t e = j == 0 ? 8 + m : (j + m) % 8;
                    logits[m * 256 + e] = j < 2 ? 8.0f : 8.0f - float(j);
                    expected[m * 8 + j] = e;
                }
            }
            auto scores = mkBuf(logits.data(), 4 * logits.size());
            auto ids = mkBuf(nullptr, rows * 8 * 4);
            auto weights = mkBuf(nullptr, rows * 8 * 4);
            auto groups = mkBuf(nullptr, (1 + rows * 8) * 16);
            auto indirect = mkBuf(nullptr, 2 * 16);
            auto grouper = getPSO(libMoe, "sf_moe_group_small");
            for (uint32_t m : {2u, 4u, 8u, 10u, 11u, 12u, 13u, 14u, 15u}) {
                SfMoeParams mp{m, 256, 8, hidden, inter, 0, 16, 16};
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:grouper];
                [enc setBuffer:scores offset:0 atIndex:0];
                [enc setBuffer:ids offset:0 atIndex:1];
                [enc setBuffer:weights offset:0 atIndex:2];
                [enc setBytes:&mp length:sizeof(mp) atIndex:3];
                [enc setBuffer:groups offset:0 atIndex:4];
                [enc setBuffer:indirect offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusCompleted);
                assert(!std::memcmp(ids.contents, expected.data(), m * 8 * 4));
                const auto* desc = static_cast<const uint32_t*>(groups.contents);
                assert(desc[0] <= m * 8);
                const auto* dims = static_cast<const uint32_t*>(indirect.contents);
                assert(dims[0] == inter / 8 && dims[1] == desc[0] && dims[2] == 1);
                assert(dims[4] == hidden / 8 && dims[5] == desc[0] && dims[6] == 1);
                std::vector<int> seen(m * 8, 0);
                for (uint32_t i = 1; i <= desc[0]; ++i) {
                    const auto* g = desc + 4 * i;
                    assert(g[1] >= 1 && g[1] <= 4);
                    for (uint32_t j = 0; j < g[1]; ++j) {
                        const uint32_t slot = (g[2] >> (8 * j)) & 255;
                        assert(slot < m * 8 && expected[slot] == g[0]);
                        seen[slot]++;
                    }
                }
                assert(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }));
            }
            std::vector<uint16_t> acts(rows * hidden);
            for (uint32_t i = 0; i < acts.size(); ++i)
                acts[i] = f32_to_bf16(float(1 + i % 17u) / 16.0f);
            auto bx = mkBuf(acts.data(), acts.size() * 2);
            auto mid = mkBuf(nullptr, rows * 8 * inter * 2);
            auto out = mkBuf(nullptr, rows * 8 * hidden * 2);
            for (bool up : {true, false}) {
                const uint32_t n = up ? inter * 2 : hidden;
                const uint32_t k = up ? hidden : inter;
                auto w = mkBuf(nullptr, experts * n * k * 2);
                std::memset(w.contents, 0, w.length);
                auto col = [&](uint32_t i) { return (i * 29u + i / n * 17u) % k; };
                for (uint32_t i = 0; i < experts * n; i++)
                    static_cast<uint16_t*>(w.contents)[i * k + col(i)] = f32_to_bf16(1.0f);
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:getPSO(libMoe, up ? "sf_moe_group_up_bf16" : "sf_moe_group_down_bf16")];
                [enc setBuffer:up ? bx : mid offset:0 atIndex:0];
                [enc setBuffer:w offset:0 atIndex:1];
                [enc setBuffer:groups offset:0 atIndex:2];
                [enc setBuffer:up ? mid : out offset:0 atIndex:3];
                if (!up) [enc setBuffer:weights offset:0 atIndex:4];
                [enc dispatchThreadgroupsWithIndirectBuffer:indirect indirectBufferOffset:(up ? 0 : 16)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                assert(cb.status == MTLCommandBufferStatusCompleted);
                const uint32_t width = up ? inter : hidden;
                const auto* vals = static_cast<const uint16_t*>((up ? mid : out).contents);
                for (uint32_t slot = 0; slot < rows * 8; ++slot) {
                    for (uint32_t d = 0; d < width; ++d) {
                        const uint32_t idx = expected[slot] * n + d;
                        auto project = [&](uint32_t i) {
                            return bf16_to_f32(acts[slot / 8 * hidden + col(i)]);
                        };
                        float oracle;
                        if (up) oracle = bf16_round(cpu_silu(project(idx))) * project(idx + inter);
                        else oracle = bf16_to_f32(static_cast<uint16_t*>(mid.contents)[slot * inter + col(idx)])
                                    * static_cast<float*>(weights.contents)[slot];
                        assert(vals[slot * width + d] == f32_to_bf16(oracle));
                    }
                }
            }
            std::printf("[PASS] BF16 grouped routing and all expert output columns exact\n");
        }

        // One-hot BF16 columns produce an exact CPU oracle for every
        // gate/up and down projection, including the shared expert.
        {
            constexpr uint32_t rows = 5, hidden = 2048, inter = 512;
            SfMoeParams mp{rows, 8, 8, hidden, inter, 0, 16, 16};
            SfSharedExpertParamsHost sp{rows, hidden, inter, 16, 0, 16, 0, 8};
            auto matrix = [&](uint32_t n, uint32_t k) {
                auto buf = mkBuf(nullptr, size_t(9) * n * k * 2);
                std::memset(buf.contents, 0, buf.length);
                auto* data = static_cast<uint16_t*>(buf.contents);
                for (uint32_t e = 0; e < 9; ++e) {
                    for (uint32_t j = 0; j < n; ++j) {
                        uint32_t col = (j * 131u + e * 27u) % k;
                        data[(e * n + j) * k + col] = f32_to_bf16(1.0f);
                    }
                }
                return buf;
            };
            auto gate_up = matrix(2 * inter, hidden);
            auto down = matrix(hidden, inter);
            auto zero = mkBuf(nullptr, hidden * 2);
            std::memset(zero.contents, 0, zero.length);
            uint16_t x[rows * hidden];
            uint32_t ids[rows * 8];
            float weights[rows * 8];
            for (uint32_t i = 0; i < rows * hidden; ++i)
                x[i] = f32_to_bf16(float(1u + i % 7u) / 16.0f);
            for (uint32_t i = 0; i < rows * 8; ++i) {
                ids[i] = (i * 5u + i / 8u) % 8u;
                weights[i] = float(i % 8u + 1u) / 32.0f;
            }
            auto bx = mkBuf(x, sizeof(x));
            auto bi = mkBuf(ids, sizeof(ids));
            auto bw = mkBuf(weights, sizeof(weights));
            auto mid = mkBuf(nullptr, rows * 8 * inter * 2);
            auto shared = mkBuf(nullptr, rows * inter * 2);
            auto scale = mkBuf(nullptr, rows * 4);
            auto y = mkBuf(nullptr, rows * hidden * 2);
            auto cb = [queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:getPSO(libMoe, "sf_moe_direct_up_all9")];
            id<MTLBuffer> gu[] = {bx, gate_up, zero, bi, gate_up, zero, zero, zero, mid, shared, scale};
            for (uint32_t i = 0; i < 11; ++i)
                [enc setBuffer:gu[i] offset:(i == 4 ? 8 * 2 * inter * hidden * 2 : 0) atIndex:i];
            [enc setBytes:&mp length:sizeof(mp) atIndex:11];
            [enc setBytes:&sp length:sizeof(sp) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(64, 9 * rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:getPSO(libMoe, "sf_moe_down_parallel9")];
            id<MTLBuffer> dn[] = {mid, shared, scale, bi, bw, down, zero, down, zero, y};
            for (uint32_t i = 0; i < 10; ++i)
                [enc setBuffer:dn[i] offset:(i == 7 ? 8 * hidden * inter * 2 : 0) atIndex:i];
            [enc setBytes:&mp length:sizeof(mp) atIndex:10];
            [enc setBytes:&sp length:sizeof(sp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(1024, rows, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            assert(cb.status == MTLCommandBufferStatusCompleted);
            const auto* got = static_cast<const uint16_t*>(y.contents);
            for (uint32_t m = 0; m < rows; ++m) {
                for (uint32_t n = 0; n < hidden; ++n) {
                    auto value = [&](uint32_t e) {
                        const uint32_t j = (n * 131u + e * 27u) % inter;
                        auto proj = [&](uint32_t d) {
                            return bf16_to_f32(x[m * hidden + (d * 131u + e * 27u) % hidden]);
                        };
                        return bf16_round(bf16_round(cpu_silu(proj(j))) * proj(j + inter));
                    };
                    float expected = value(8) * 0.5f;
                    for (uint32_t slot = m * 8; slot < m * 8 + 8; ++slot)
                        expected += bf16_round(value(ids[slot]) * weights[slot]);
                    assert(got[m * hidden + n] == f32_to_bf16(expected));
                }
            }
            std::printf("[PASS] BF16 direct experts and parallel down, all columns exact\n");

            // Tied logits over the first eight experts yield reverse ID order
            // and exact 1/8 weights. Represent the one-hot matrices in Q4_G64
            // too, so both fused selectors must reproduce the prior BF16 rows.
            std::vector<float> logits(rows * 256, -200.f);
            for (uint32_t m = 0; m < rows; ++m)
                std::fill_n(logits.data() + m * 256, 8, 0.f);
            auto scores = mkBuf(logits.data(), logits.size() * sizeof(float));
            const uint32_t expert_size = 2 * inter * hidden;
            auto packed = mkBuf(nullptr, 9 * expert_size / 2);
            std::memset(packed.contents, 0, packed.length);
            for (uint32_t e = 0; e < 9; ++e) {
                for (uint32_t j = 0; j < 2 * inter; ++j) {
                    const uint32_t col = (j * 131u + e * 27u) % hidden;
                    const uint32_t i = e * expert_size + j * hidden + col;
                    static_cast<uint8_t*>(packed.contents)[i / 2] = 1u << (4u * (i & 1u));
                }
            }
            std::vector<uint32_t> pairs(9 * expert_size / 64, f32_to_bf16(1.f));
            auto sb = mkBuf(pairs.data(), pairs.size() * sizeof(uint32_t));
            for (bool q4 : {false, true}) {
                const uint32_t bits = q4 ? 4 : 16;
                const uint32_t gs = q4 ? 64 : 0;
                SfMoeParams params{rows, 256, 8, hidden, inter, gs, 16, bits};
                SfSharedExpertParamsHost sh{rows, hidden, inter, 16, 0, bits, gs, 8};
                auto w = q4 ? packed : gate_up;
                auto out = mkBuf(nullptr, mid.length);
                auto sh_out = mkBuf(nullptr, shared.length);
                auto sh_scale = mkBuf(nullptr, scale.length);
                auto selected = mkBuf(nullptr, bi.length);
                auto probs = mkBuf(nullptr, bw.length);
                auto cmd = [queue commandBuffer];
                auto ce = [cmd computeCommandEncoder];
                [ce setComputePipelineState:getPSO(libMoe, q4 ? "sf_moe_q4_up_select" : "sf_moe_bf16_up_select")];
                id<MTLBuffer> buf[] = {bx, w, sb, selected, w, sb, zero, zero, out, sh_out, sh_scale};
                for (uint32_t i = 0; i < 11; ++i) {
                    const uint32_t offset = i == 4 ? bits * expert_size : i == 5 ? 8 * expert_size / 64 * 4 : 0;
                    [ce setBuffer:buf[i] offset:offset atIndex:i];
                }
                [ce setBytes:&params length:sizeof(params) atIndex:11];
                [ce setBytes:&sh length:sizeof(sh) atIndex:12];
                [ce setBuffer:scores offset:0 atIndex:13];
                [ce setBuffer:probs offset:0 atIndex:14];
                [ce dispatchThreadgroups:MTLSizeMake(64, 9 * rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [ce endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                assert(cmd.status == MTLCommandBufferStatusCompleted);
                assert(!std::memcmp(shared.contents, sh_out.contents, shared.length));
                assert(!std::memcmp(scale.contents, sh_scale.contents, scale.length));
                for (uint32_t i = 0; i < rows * 8; ++i) {
                    const uint32_t expected = 7 - i % 8;
                    assert(static_cast<const uint32_t*>(selected.contents)[i] == expected);
                    assert(static_cast<const float*>(probs.contents)[i] == 0.125f);
                    auto* base = ids + i / 8 * 8;
                    const auto prior = std::find(base, base + 8, expected);
                    assert(prior != base + 8);
                    assert(!std::memcmp(static_cast<const uint16_t*>(out.contents) + i * inter,
                                        static_cast<const uint16_t*>(mid.contents) + (prior - ids) * inter,
                                        inter * sizeof(uint16_t)));
                }
            }
            std::printf("[PASS] BF16 and Q4 fused expert selection, ties and all columns exact\n");
        }

        // ====================================================================
        // TEST 4: Live M3 Ultra Silicon Microbenchmarks on Full Qwen4-35B-A3B Shapes!
        // ====================================================================
        std::printf("\n=== M3 ULTRA SILICON MICROBENCHMARKS (Cold-DRAM Multi-Layer Qwen4-35B-A3B Shapes) ===\n");
        {
            id<MTLComputePipelineState> psoGemv  = getPSO(libQmm, "sf_qmm_rowmajor_gemv");
            id<MTLComputePipelineState> psoReg   = getPSO(libQmm, "sf_qmm_g15d_regdirect");
            id<MTLComputePipelineState> psoTile  = getPSO(libQmm, "sf_qmm_tiled_prefill");
            id<MTLComputePipelineState> psoLmS1  = getPSO(libQmm, "sf_lm_head_greedy_stage1");
            id<MTLComputePipelineState> psoLmRed = getPSO(libQmm, "sf_lm_head_greedy_reduce");

            // 1) Qwen4 Fused GDN Projection [N=12352, K=2048] Q4_G64 across 30 cold-DRAM layers (>400 MiB > SLC!)
            const uint32_t K = 2048, N = 12352, L = 30;
            const size_t wB = size_t(N) * (K / 2);
            const size_t sbB = size_t(N) * (K / 64) * 4;
            const size_t stride = wB + sbB;
            id<MTLBuffer> wSlab = [dev newBufferWithLength:stride * L options:MTLResourceStorageModeShared];
            std::memset(wSlab.contents, 0x35, stride * L);
            id<MTLBuffer> bX = [dev newBufferWithLength:1024ULL * K * 2 options:MTLResourceStorageModeShared];
            std::memset(bX.contents, 0x3C, 1024ULL * K * 2);
            id<MTLBuffer> bY = [dev newBufferWithLength:1024ULL * N * 2 options:MTLResourceStorageModeShared];

            uint32_t bench_Ms[] = {1, 8, 16, 64, 1024};
            for (uint32_t M : bench_Ms) {
                SfQmmParams p{M, K, N, 64, 4, 0, K, N};
                double best_s = 1e9;
                for (int t = 0; t < 4; ++t) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    id<MTLComputePipelineState> pso = (M <= 8) ? psoGemv : ((M <= 256) ? psoReg : psoTile);
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:bY offset:0 atIndex:3];
                    [enc setBytes:&p length:sizeof(p) atIndex:4];
                    for (uint32_t l = 0; l < L; ++l) {
                        size_t base = size_t(l) * stride;
                        [enc setBuffer:wSlab offset:base atIndex:1];
                        [enc setBuffer:wSlab offset:base + wB atIndex:2];
                        if (M <= 8) {
                            [enc dispatchThreadgroups:MTLSizeMake((N + 7) / 8, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (M <= 256) {
                            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (t > 0) best_s = std::min(best_s, cb.GPUEndTime - cb.GPUStartTime);
                }
                double us = (best_s * 1e6) / L;
                double bw = (double(L) * double(stride) / 1e9) / best_s;
                double tflops = (double(L) * 2.0 * double(M) * K * N / 1e12) / best_s;
                std::printf("  sf_qmm [12352, 2048] Q4_G64 M=%-4u: %7.2f us/layer | Weight BW: %6.1f GB/s | %5.2f TFLOPS (%5.2f us/tok)\n",
                            M, us, bw, tflops, us / M);
            }
            wSlab = nil;

            // 2) Full Qwen4 LM Head [248320, 2048] Q4_G64 Fused Greedy Argmax (`stage1 + reduce`) at M=1 and M=8!
            const uint32_t V = 248320, nblk = V / 256;
            const size_t lmW = size_t(V) * (K / 2), lmSB = size_t(V) * (K / 64) * 4;
            id<MTLBuffer> bLm = [dev newBufferWithLength:(lmW + lmSB) options:MTLResourceStorageModeShared];
            std::memset(bLm.contents, 0x37, lmW + lmSB);
            id<MTLBuffer> bPV = mkBuf(nullptr, 8 * nblk * 4);
            id<MTLBuffer> bPI = mkBuf(nullptr, 8 * nblk * 4);
            id<MTLBuffer> bOI = mkBuf(nullptr, 8 * 4);

            for (uint32_t M : {1u, 8u}) {
                SfQmmParams p{M, K, V, 64, 4, 0, K, V};
                double best_s = 1e9;
                for (int t = 0; t < 5; ++t) {
                    id<MTLCommandBuffer> cb = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoLmS1];
                    [enc setBuffer:bX offset:0 atIndex:0];
                    [enc setBuffer:bLm offset:0 atIndex:1];
                    [enc setBuffer:bLm offset:lmW atIndex:2];
                    [enc setBuffer:bPV offset:0 atIndex:3];
                    [enc setBuffer:bPI offset:0 atIndex:4];
                    [enc setBytes:&p length:sizeof(p) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(nblk, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:psoLmRed];
                    [enc setBuffer:bPV offset:0 atIndex:0];
                    [enc setBuffer:bPI offset:0 atIndex:1];
                    [enc setBuffer:bOI offset:0 atIndex:2];
                    [enc setBytes:&nblk length:4 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    if (t > 0) best_s = std::min(best_s, cb.GPUEndTime - cb.GPUStartTime);
                }
                double us = best_s * 1e6;
                double bw = (double(lmW + lmSB) / 1e9) / best_s;
                std::printf("  sf_lm_head_greedy [248320, 2048] Q4_G64 M=%u: %6.1f us (%5.1f us/tok) | Eff BW: %6.1f GB/s (0 logits DRAM write!)\n",
                            M, us, us / M, bw);
            }
        }

        // ====================================================================
        // TEST 5: Real Qwen4-35B-A3B-Unbound-MLX-4bit Weights vs `layer_trace_4bit.{bin,json}`
        // ====================================================================
        std::printf("\n=== GOLDEN ORACLE VERIFICATION AGAINST `tests/golden/layer_trace_4bit.{bin,json}` ===\n");
        {
            NSString* traceJsonPath = @"tests/golden/layer_trace_4bit.json";
            NSString* traceBinPath  = @"tests/golden/layer_trace_4bit.bin";
            NSData* jData = [NSData dataWithContentsOfFile:traceJsonPath];
            NSData* bData = [NSData dataWithContentsOfFile:traceBinPath];
            assert(jData != nil && bData != nil);
            NSDictionary* rootDict = [NSJSONSerialization JSONObjectWithData:jData options:0 error:nil];
            NSDictionary* tensorsDict = rootDict[@"tensors"];
            const uint8_t* binBase = static_cast<const uint8_t*>(bData.bytes);

            auto getGoldenF32 = [&](NSString* name) -> const float* {
                NSDictionary* td = tensorsDict[name];
                assert(td != nil);
                size_t off = [td[@"offset"] unsignedLongLongValue];
                return reinterpret_cast<const float*>(binBase + off);
            };
            auto getGoldenI32 = [&](NSString* name) -> const int32_t* {
                NSDictionary* td = tensorsDict[name];
                assert(td != nil);
                size_t off = [td[@"offset"] unsignedLongLongValue];
                return reinterpret_cast<const int32_t*>(binBase + off);
            };

            struct MmapShard {
                int fd = -1;
                size_t sz = 0;
                const uint8_t* base = nullptr;
                const uint8_t* data_start = nullptr;
                NSDictionary* hdr = nil;

                void open_shard(const char* path) {
                    fd = ::open(path, O_RDONLY);
                    assert(fd >= 0);
                    struct stat st{};
                    assert(::fstat(fd, &st) == 0);
                    sz = size_t(st.st_size);
                    base = static_cast<const uint8_t*>(::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0));
                    assert(base != MAP_FAILED);
                    uint64_t hdr_len = 0;
                    std::memcpy(&hdr_len, base, 8);
                    NSData* hd = [NSData dataWithBytesNoCopy:(void*)(base + 8) length:hdr_len freeWhenDone:NO];
                    hdr = [NSJSONSerialization JSONObjectWithData:hd options:0 error:nil];
                    assert(hdr != nil);
                    data_start = base + 8 + hdr_len;
                }
                const void* tensor_ptr(NSString* key, size_t* out_bytes = nullptr) const {
                    NSDictionary* info = hdr[key];
                    assert(info != nil);
                    NSArray* offs = info[@"data_offsets"];
                    uint64_t o0 = [offs[0] unsignedLongLongValue];
                    uint64_t o1 = [offs[1] unsignedLongLongValue];
                    if (out_bytes) *out_bytes = size_t(o1 - o0);
                    return data_start + o0;
                }
                std::vector<uint16_t> interleaved_sb(NSString* prefix) const {
                    size_t n_sc = 0, n_bi = 0;
                    const uint16_t* sc = static_cast<const uint16_t*>(tensor_ptr([prefix stringByAppendingString:@".scales"], &n_sc));
                    const uint16_t* bi = static_cast<const uint16_t*>(tensor_ptr([prefix stringByAppendingString:@".biases"], &n_bi));
                    assert(n_sc == n_bi);
                    size_t cnt = n_sc / 2;
                    std::vector<uint16_t> out(cnt * 2);
                    for (size_t i = 0; i < cnt; ++i) {
                        out[2 * i + 0] = sc[i];
                        out[2 * i + 1] = bi[i];
                    }
                    return out;
                }
                ~MmapShard() {
                    if (base && base != MAP_FAILED) ::munmap((void*)base, sz);
                    if (fd >= 0) ::close(fd);
                }
            };

            MmapShard sh1, sh6, sh7;
            sh1.open_shard("models/Qwen4-35B-A3B-Unbound-MLX-4bit/model-00001-of-00007.safetensors");
            sh6.open_shard("models/Qwen4-35B-A3B-Unbound-MLX-4bit/model-00006-of-00007.safetensors");
            sh7.open_shard("models/Qwen4-35B-A3B-Unbound-MLX-4bit/model-00007-of-00007.safetensors");

            const uint32_t M = 38;
            const int32_t* g_toks = getGoldenI32(@"c1_prompt_token_ids");

            // 5.1 Verify sf_embed_lookup_4stream -> c1_embed_out [38, 2048] & c1_H_init_last [8192]
            size_t emb_w_bytes = 0;
            const void* emb_w = sh1.tensor_ptr(@"language_model.model.embed_tokens.weight", &emb_w_bytes);
            auto emb_sb = sh1.interleaved_sb(@"language_model.model.embed_tokens");

            id<MTLBuffer> bTok = mkBuf(g_toks, M * 4);
            id<MTLBuffer> bEmbW = [dev newBufferWithBytesNoCopy:(void*)emb_w length:emb_w_bytes options:MTLResourceStorageModeShared deallocator:nil];
            // Wait: safetensors sub-offsets aren't 16 KiB page-aligned, so copy only the tensors we test (<260 MiB) or page-align!
            bEmbW = mkBuf(emb_w, emb_w_bytes);
            id<MTLBuffer> bEmbSB = mkBuf(emb_sb.data(), emb_sb.size() * 2);
            id<MTLBuffer> bH0 = mkBuf(nullptr, M * 8192 * 2);

            id<MTLComputePipelineState> psoEmb    = getPSO(libQmm, "sf_embed_lookup_4stream");
            id<MTLComputePipelineState> psoHcFusd = getPSO(libHc,  "sf_hc_mix_and_inject");
            id<MTLComputePipelineState> psoLmLog  = getPSO(libQmm, "sf_lm_head_logits");
            id<MTLComputePipelineState> psoLmS1   = getPSO(libQmm, "sf_lm_head_greedy_stage1");
            id<MTLComputePipelineState> psoLmRed  = getPSO(libQmm, "sf_lm_head_greedy_reduce");
            id<MTLComputePipelineState> psoLmTop  = getPSO(libQmm, "sf_lm_head_greedy_topk");

            SfQmmParams pEmb{M, 2048, 8192, 64, 4, 0, 2048, 8192};

            // 5.2 Layer 0 attn_hyper_connection -> c1_L0_attn_hc_mixed [38, 2048] & c1_L0_attn_hc_inj [38, 4]
            size_t nw_b = 0, dn_b = 0, inj_b = 0, up_b = 0;
            const void* l0_nw  = sh1.tensor_ptr(@"language_model.model.layers.0.attn_hyper_connection.hc_norm.weight", &nw_b);
            const void* l0_dn  = sh1.tensor_ptr(@"language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", &dn_b);
            const void* l0_inj = sh1.tensor_ptr(@"language_model.model.layers.0.attn_hyper_connection.block_inject_weight.weight", &inj_b);
            const void* l0_up  = sh1.tensor_ptr(@"language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", &up_b);
            auto l0_dn_sb  = sh1.interleaved_sb(@"language_model.model.layers.0.attn_hyper_connection.input_mix_weight_down");
            auto l0_inj_sb = sh1.interleaved_sb(@"language_model.model.layers.0.attn_hyper_connection.block_inject_weight");
            auto l0_up_sb  = sh1.interleaved_sb(@"language_model.model.layers.0.attn_hyper_connection.input_mix_weight_up");

            id<MTLBuffer> bL0Nw    = mkBuf(l0_nw, nw_b);
            id<MTLBuffer> bL0Dn    = mkBuf(l0_dn, dn_b);
            id<MTLBuffer> bL0DnSB  = mkBuf(l0_dn_sb.data(), l0_dn_sb.size() * 2);
            id<MTLBuffer> bL0Inj   = mkBuf(l0_inj, inj_b);
            id<MTLBuffer> bL0InjSB = mkBuf(l0_inj_sb.data(), l0_inj_sb.size() * 2);
            id<MTLBuffer> bL0Up    = mkBuf(l0_up, up_b);
            id<MTLBuffer> bL0UpSB  = mkBuf(l0_up_sb.data(), l0_up_sb.size() * 2);
            id<MTLBuffer> bL0Mix   = mkBuf(nullptr, M * 2048 * 2);
            id<MTLBuffer> bL0InjO  = mkBuf(nullptr, M * 4 * 4);
            id<MTLBuffer> bDummy   = mkBuf(nullptr, 64);

            SfHcParams hcP0{M, 1u, 1e-6f, 0xFFFFFFFFu};
            SfHcWeightMetaHost hcWM{4, 64, 4, 64};

            // 5.3 Final hyper_connection_mixer + lm_head on `c1_L39_H_out_last [8192]` -> `argmax == 18 ('3')`!
            const float* g_l39_last = getGoldenF32(@"c1_L39_H_out_last");
            std::vector<uint16_t> l39_bf(8192);
            for (int i = 0; i < 8192; ++i) l39_bf[i] = f32_to_bf16(g_l39_last[i]);
            id<MTLBuffer> bL39 = mkBuf(l39_bf.data(), 8192 * 2);

            size_t fnw_b = 0, fdn_b = 0, fup_b = 0, lm_b = 0;
            const void* fnw = sh6.tensor_ptr(@"language_model.model.hyper_connection_mixer.hc_norm.weight", &fnw_b);
            const void* fdn = sh6.tensor_ptr(@"language_model.model.hyper_connection_mixer.input_mix_weight_down.weight", &fdn_b);
            const void* fup = sh6.tensor_ptr(@"language_model.model.hyper_connection_mixer.input_mix_weight_up.weight", &fup_b);
            auto fdn_sb = sh6.interleaved_sb(@"language_model.model.hyper_connection_mixer.input_mix_weight_down");
            auto fup_sb = sh6.interleaved_sb(@"language_model.model.hyper_connection_mixer.input_mix_weight_up");

            const void* lmw = sh7.tensor_ptr(@"language_model.lm_head.weight", &lm_b);
            auto lm_sb = sh7.interleaved_sb(@"language_model.lm_head");

            id<MTLBuffer> bFNw   = mkBuf(fnw, fnw_b);
            id<MTLBuffer> bFDn   = mkBuf(fdn, fdn_b);
            id<MTLBuffer> bFDnSB = mkBuf(fdn_sb.data(), fdn_sb.size() * 2);
            id<MTLBuffer> bFUp   = mkBuf(fup, fup_b);
            id<MTLBuffer> bFUpSB = mkBuf(fup_sb.data(), fup_sb.size() * 2);
            id<MTLBuffer> bFMix  = mkBuf(nullptr, 2048 * 2);
            id<MTLBuffer> bLmW   = mkBuf(lmw, lm_b);
            id<MTLBuffer> bLmSB  = mkBuf(lm_sb.data(), lm_sb.size() * 2);
            id<MTLBuffer> bLmLog = mkBuf(nullptr, 248320 * 4);
            id<MTLBuffer> bPV    = mkBuf(nullptr, 970 * 4);
            id<MTLBuffer> bPI    = mkBuf(nullptr, 970 * 4);
            id<MTLBuffer> bArgId = mkBuf(nullptr, 4);
            id<MTLBuffer> bTop16V = mkBuf(nullptr, 16 * 4);
            id<MTLBuffer> bTop16I = mkBuf(nullptr, 16 * 4);

            SfHcParams hcPF{1u, 0u, 1e-6f, 0xFFFFFFFFu};
            SfQmmParams pLm{1u, 2048u, 248320u, 64u, 4u, 0u, 2048u, 248320u};
            uint32_t nblk970 = 970u;
            uint32_t vk16[2] = {248320u, 16u};

            // 5.4 Layer 0 MoE (256 experts Q4_G64 + Q8_G64 router + shared expert) on `c1_L0_mlp_hc_mixed [38, 2048]`!
            const float* g_mlp_in = getGoldenF32(@"c1_L0_mlp_hc_mixed");
            std::vector<uint16_t> mlp_in_bf(M * 2048);
            for (size_t i = 0; i < mlp_in_bf.size(); ++i) mlp_in_bf[i] = f32_to_bf16(g_mlp_in[i]);
            id<MTLBuffer> bMlpIn = mkBuf(mlp_in_bf.data(), mlp_in_bf.size() * 2);

            size_t rg_b = 0, sw_g_b = 0, sw_u_b = 0, sw_d_b = 0, sh_sc_b = 0, sh_g_b = 0, sh_u_b = 0, sh_d_b = 0;
            const uint32_t* rg_w   = static_cast<const uint32_t*>(sh1.tensor_ptr(@"language_model.model.layers.0.mlp.gate.weight", &rg_b));
            auto rg_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.gate");

            const uint32_t* sw_gw = static_cast<const uint32_t*>(sh1.tensor_ptr(@"language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight", &sw_g_b));
            const uint32_t* sw_uw = static_cast<const uint32_t*>(sh1.tensor_ptr(@"language_model.model.layers.0.mlp.switch_mlp.up_proj.weight", &sw_u_b));
            const uint32_t* sw_dw = static_cast<const uint32_t*>(sh1.tensor_ptr(@"language_model.model.layers.0.mlp.switch_mlp.down_proj.weight", &sw_d_b));
            auto sw_g_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.switch_mlp.gate_proj");
            auto sw_u_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.switch_mlp.up_proj");
            auto sw_d_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.switch_mlp.down_proj");

            // Fuse [256, 512, 2048] gate + up -> [256, 1024, 2048] per expert (just like sf_pack_qwen4.py!)
            const size_t e_u32 = 512 * 256;
            const size_t e_sb  = 512 * 32 * 2;
            std::vector<uint32_t> sw_gu_rm(256 * 2 * e_u32);
            std::vector<uint16_t> sw_gu_sb(256 * 2 * e_sb);
            for (size_t e = 0; e < 256; ++e) {
                std::memcpy(sw_gu_rm.data() + (2 * e + 0) * e_u32, sw_gw + e * e_u32, e_u32 * 4);
                std::memcpy(sw_gu_rm.data() + (2 * e + 1) * e_u32, sw_uw + e * e_u32, e_u32 * 4);
                std::memcpy(sw_gu_sb.data() + (2 * e + 0) * e_sb,  sw_g_sb.data() + e * e_sb, e_sb * 2);
                std::memcpy(sw_gu_sb.data() + (2 * e + 1) * e_sb,  sw_u_sb.data() + e * e_sb, e_sb * 2);
            }

            const void* sh_sc_w = sh1.tensor_ptr(@"language_model.model.layers.0.mlp.shared_expert_gate.weight", &sh_sc_b);
            auto sh_sc_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.shared_expert_gate");
            const uint8_t* sh_gw = static_cast<const uint8_t*>(sh1.tensor_ptr(@"language_model.model.layers.0.mlp.shared_expert.gate_proj.weight", &sh_g_b));
            const uint8_t* sh_uw = static_cast<const uint8_t*>(sh1.tensor_ptr(@"language_model.model.layers.0.mlp.shared_expert.up_proj.weight", &sh_u_b));
            const void*    sh_dw = sh1.tensor_ptr(@"language_model.model.layers.0.mlp.shared_expert.down_proj.weight", &sh_d_b);
            auto sh_g_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.shared_expert.gate_proj");
            auto sh_u_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.shared_expert.up_proj");
            auto sh_d_sb = sh1.interleaved_sb(@"language_model.model.layers.0.mlp.shared_expert.down_proj");

            std::vector<uint8_t>  sh_gu_rm(sh_g_b + sh_u_b);
            std::memcpy(sh_gu_rm.data(), sh_gw, sh_g_b);
            std::memcpy(sh_gu_rm.data() + sh_g_b, sh_uw, sh_u_b);
            std::vector<uint16_t> sh_gu_sb = sh_g_sb;
            sh_gu_sb.insert(sh_gu_sb.end(), sh_u_sb.begin(), sh_u_sb.end());

            id<MTLBuffer> bRgW    = mkBuf(rg_w, rg_b);
            id<MTLBuffer> bRgSB   = mkBuf(rg_sb.data(), rg_sb.size() * 2);
            id<MTLBuffer> bSwGu   = mkBuf(sw_gu_rm.data(), sw_gu_rm.size() * 4);
            id<MTLBuffer> bSwGuSB = mkBuf(sw_gu_sb.data(), sw_gu_sb.size() * 2);
            id<MTLBuffer> bSwDn   = mkBuf(sw_dw, sw_d_b);
            id<MTLBuffer> bSwDnSB = mkBuf(sw_d_sb.data(), sw_d_sb.size() * 2);
            id<MTLBuffer> bShScW  = mkBuf(sh_sc_w, sh_sc_b);
            id<MTLBuffer> bShScSB = mkBuf(sh_sc_sb.data(), sh_sc_sb.size() * 2);
            id<MTLBuffer> bShGuW  = mkBuf(sh_gu_rm.data(), sh_gu_rm.size());
            id<MTLBuffer> bShGuSB = mkBuf(sh_gu_sb.data(), sh_gu_sb.size() * 2);
            id<MTLBuffer> bShDnW  = mkBuf(sh_dw, sh_d_b);
            id<MTLBuffer> bShDnSB = mkBuf(sh_d_sb.data(), sh_d_sb.size() * 2);

            id<MTLBuffer> bMAct   = mkBuf(nullptr, 256 * 4);
            id<MTLBuffer> bMOff   = mkBuf(nullptr, 257 * 4);
            id<MTLBuffer> bMRow   = mkBuf(nullptr, M * 8 * 4);
            id<MTLBuffer> bMSlt   = mkBuf(nullptr, M * 8 * 4);
            id<MTLBuffer> bMWgt   = mkBuf(nullptr, M * 8 * 4);
            id<MTLBuffer> bMInd   = mkBuf(nullptr, 8 * 4);
            id<MTLBuffer> bMInt   = mkBuf(nullptr, M * 8 * 512 * 2);
            id<MTLBuffer> bMSlots = mkBuf(nullptr, M * 8 * 2048 * 2);
            id<MTLBuffer> bMShInt = mkBuf(nullptr, M * 512 * 2);
            id<MTLBuffer> bMShScl = mkBuf(nullptr, M * 4);
            id<MTLBuffer> bMMlpO  = mkBuf(nullptr, M * 2048 * 2);

            SfMoeParams mp0{M, 256, 8, 2048, 512, 64, 8, 4u /*Row-Major fallback without swizzle!*/};
            SfSharedExpertParamsHost sp0{M, 2048, 512, 8, 64, 4, 64, 8};

            id<MTLComputePipelineState> psoRtr1 = getPSO(libMoe, "sf_moe_router_csr");
            id<MTLComputePipelineState> psoUp   = getPSO(libMoe, "sf_moe_experts_up_swiglu");
            id<MTLComputePipelineState> psoDown = getPSO(libMoe, "sf_moe_experts_down_accum");
            id<MTLComputePipelineState> psoShUp = getPSO(libMoe, "sf_moe_shared_up_swiglu");
            id<MTLComputePipelineState> psoShDn = getPSO(libMoe, "sf_moe_shared_expert");

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            // Run embed -> L0 attn_hc -> Final HC mixer -> LM Head -> L0 MoE all in ONE single command buffer!
            [enc setComputePipelineState:psoEmb];
            [enc setBuffer:bTok offset:0 atIndex:0];
            [enc setBuffer:bEmbW offset:0 atIndex:1];
            [enc setBuffer:bEmbSB offset:0 atIndex:2];
            [enc setBuffer:bH0 offset:0 atIndex:3];
            [enc setBytes:&pEmb length:sizeof(pEmb) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoHcFusd];
            [enc setBuffer:bH0 offset:0 atIndex:0];
            [enc setBuffer:bL0Nw offset:0 atIndex:1];
            [enc setBuffer:bL0Dn offset:0 atIndex:2];
            [enc setBuffer:bL0DnSB offset:0 atIndex:3];
            [enc setBuffer:bL0Inj offset:0 atIndex:4];
            [enc setBuffer:bL0InjSB offset:0 atIndex:5];
            [enc setBuffer:bL0Up offset:0 atIndex:6];
            [enc setBuffer:bL0UpSB offset:0 atIndex:7];
            [enc setBuffer:bL0Mix offset:0 atIndex:8];
            [enc setBuffer:bL0InjO offset:0 atIndex:9];
            [enc setBuffer:bDummy offset:0 atIndex:10];
            [enc setBytes:&hcP0 length:sizeof(hcP0) atIndex:11];
            [enc setBytes:&hcWM length:sizeof(hcWM) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoHcFusd];
            [enc setBuffer:bL39 offset:0 atIndex:0];
            [enc setBuffer:bFNw offset:0 atIndex:1];
            [enc setBuffer:bFDn offset:0 atIndex:2];
            [enc setBuffer:bFDnSB offset:0 atIndex:3];
            [enc setBuffer:bDummy offset:0 atIndex:4];
            [enc setBuffer:bDummy offset:0 atIndex:5];
            [enc setBuffer:bFUp offset:0 atIndex:6];
            [enc setBuffer:bFUpSB offset:0 atIndex:7];
            [enc setBuffer:bFMix offset:0 atIndex:8];
            [enc setBuffer:bDummy offset:0 atIndex:9];
            [enc setBuffer:bDummy offset:0 atIndex:10];
            [enc setBytes:&hcPF length:sizeof(hcPF) atIndex:11];
            [enc setBytes:&hcWM length:sizeof(hcWM) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoLmLog];
            [enc setBuffer:bFMix offset:0 atIndex:0];
            [enc setBuffer:bLmW offset:0 atIndex:1];
            [enc setBuffer:bLmSB offset:0 atIndex:2];
            [enc setBuffer:bLmLog offset:0 atIndex:3];
            [enc setBytes:&pLm length:sizeof(pLm) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(248320 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoLmS1];
            [enc setBuffer:bFMix offset:0 atIndex:0];
            [enc setBuffer:bLmW offset:0 atIndex:1];
            [enc setBuffer:bLmSB offset:0 atIndex:2];
            [enc setBuffer:bPV offset:0 atIndex:3];
            [enc setBuffer:bPI offset:0 atIndex:4];
            [enc setBytes:&pLm length:sizeof(pLm) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(970, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoLmRed];
            [enc setBuffer:bPV offset:0 atIndex:0];
            [enc setBuffer:bPI offset:0 atIndex:1];
            [enc setBuffer:bArgId offset:0 atIndex:2];
            [enc setBytes:&nblk970 length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoLmTop];
            [enc setBuffer:bLmLog offset:0 atIndex:0];
            [enc setBuffer:bTop16V offset:0 atIndex:1];
            [enc setBuffer:bTop16I offset:0 atIndex:2];
            [enc setBytes:vk16 length:8 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Layer 0 MoE
            [enc setComputePipelineState:psoRtr1];
            [enc setBuffer:bMlpIn offset:0 atIndex:0];
            [enc setBuffer:bRgW offset:0 atIndex:1];
            [enc setBuffer:bRgSB offset:0 atIndex:2];
            [enc setBuffer:bMAct offset:0 atIndex:3];
            [enc setBuffer:bMOff offset:0 atIndex:4];
            [enc setBuffer:bMRow offset:0 atIndex:5];
            [enc setBuffer:bMSlt offset:0 atIndex:6];
            [enc setBuffer:bMWgt offset:0 atIndex:7];
            [enc setBuffer:bMInd offset:0 atIndex:8];
            [enc setBytes:&mp0 length:sizeof(mp0) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:psoUp];
            [enc setBuffer:bMlpIn offset:0 atIndex:0];
            [enc setBuffer:bSwGu offset:0 atIndex:1];
            [enc setBuffer:bSwGu offset:0 atIndex:2];
            [enc setBuffer:bSwGuSB offset:0 atIndex:3];
            [enc setBuffer:bMAct offset:0 atIndex:4];
            [enc setBuffer:bMOff offset:0 atIndex:5];
            [enc setBuffer:bMRow offset:0 atIndex:6];
            [enc setBuffer:bMSlt offset:0 atIndex:7];
            [enc setBuffer:bMInt offset:0 atIndex:8];
            [enc setBytes:&mp0 length:sizeof(mp0) atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:bMInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoDown];
            [enc setBuffer:bMInt offset:0 atIndex:0];
            [enc setBuffer:bSwDn offset:0 atIndex:1];
            [enc setBuffer:bSwDn offset:0 atIndex:2];
            [enc setBuffer:bSwDnSB offset:0 atIndex:3];
            [enc setBuffer:bMAct offset:0 atIndex:4];
            [enc setBuffer:bMOff offset:0 atIndex:5];
            [enc setBuffer:bMSlt offset:0 atIndex:6];
            [enc setBuffer:bMWgt offset:0 atIndex:7];
            [enc setBuffer:bMSlots offset:0 atIndex:8];
            [enc setBytes:&mp0 length:sizeof(mp0) atIndex:9];
            [enc dispatchThreadgroupsWithIndirectBuffer:bMInd indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoShUp];
            [enc setBuffer:bMlpIn offset:0 atIndex:0];
            [enc setBuffer:bShGuW offset:0 atIndex:1];
            [enc setBuffer:bShGuSB offset:0 atIndex:2];
            [enc setBuffer:bShScW offset:0 atIndex:3];
            [enc setBuffer:bShScSB offset:0 atIndex:4];
            [enc setBuffer:bMShInt offset:0 atIndex:5];
            [enc setBuffer:bMShScl offset:0 atIndex:6];
            [enc setBytes:&sp0 length:sizeof(sp0) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(129, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:psoShDn];
            [enc setBuffer:bMShInt offset:0 atIndex:0];
            [enc setBuffer:bMShScl offset:0 atIndex:1];
            [enc setBuffer:bShDnW offset:0 atIndex:2];
            [enc setBuffer:bShDnSB offset:0 atIndex:3];
            [enc setBuffer:bMSlots offset:0 atIndex:4];
            [enc setBuffer:bMMlpO offset:0 atIndex:5];
            [enc setBytes:&sp0 length:sizeof(sp0) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(512, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];

            // Compare 1: Embed [38, 2048] & H_init_last [8192]
            const float* g_emb = getGoldenF32(@"c1_embed_out");
            const float* g_hinit = getGoldenF32(@"c1_H_init_last");
            const uint16_t* o_h0 = static_cast<const uint16_t*>(bH0.contents);
            float err_emb = 0.0f;
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t c = 0; c < 2048; ++c) {
                    err_emb = std::max(err_emb, std::fabs(bf16_to_f32(o_h0[m * 8192 + c]) - g_emb[m * 2048 + c]));
                }
            }
            for (uint32_t c = 0; c < 8192; ++c) {
                err_emb = std::max(err_emb, std::fabs(bf16_to_f32(o_h0[(M - 1) * 8192 + c]) - g_hinit[c]));
            }
            std::printf("  [Golden 1] sf_embed_lookup_4stream vs c1_embed_out & c1_H_init_last: max_err = %.3e\n", err_emb);
            assert(err_emb == 0.0f);

            // Compare 2: Layer 0 attn_hc_mixed [38, 2048] & attn_hc_inj [38, 4]
            const float* g_l0_mix = getGoldenF32(@"c1_L0_attn_hc_mixed");
            const float* g_l0_inj = getGoldenF32(@"c1_L0_attn_hc_inj");
            const uint16_t* o_l0_mix = static_cast<const uint16_t*>(bL0Mix.contents);
            const float*    o_l0_inj = static_cast<const float*>(bL0InjO.contents);
            double dot_hc = 0, na_hc = 0, nb_hc = 0;
            float max_inj_err = 0.0f;
            for (size_t i = 0; i < M * 2048; ++i) {
                double a = bf16_to_f32(o_l0_mix[i]), b = g_l0_mix[i];
                dot_hc += a * b; na_hc += a * a; nb_hc += b * b;
            }
            for (size_t i = 0; i < M * 4; ++i) {
                max_inj_err = std::max(max_inj_err, std::fabs(o_l0_inj[i] - g_l0_inj[i]));
            }
            double cos_hc = dot_hc / (std::sqrt(na_hc) * std::sqrt(nb_hc));
            std::printf("  [Golden 2] sf_hc_mix_and_inject vs c1_L0_attn_hc_{mixed,inj}: cosine = %.8f | max_inj_err = %.3e\n", cos_hc, max_inj_err);
            assert(cos_hc > 0.99999 && max_inj_err < 1e-2f);

            // Compare 3: Layer 1 PLE 608 N-Gram Hashes (`c1_L1_ple_ngram_ids [38, 16]`)
            const int32_t* g_ple_ids = getGoldenI32(@"c1_L1_ple_ngram_ids");
            int32_t prev1 = 248044, prev2 = 248044;
            for (uint32_t m = 0; m < M; ++m) {
                int32_t t0 = g_toks[m];
                int32_t t1 = prev1;
                int32_t t2 = (t1 == 248044) ? 248044 : prev2;
                for (int h = 0; h < 16; ++h) {
                    int64_t hv = (int64_t(t0) * sf::kPleMultipliers[0]) ^ (int64_t(t1) * sf::kPleMultipliers[1]);
                    if (h >= 8) hv ^= (int64_t(t2) * sf::kPleMultipliers[2]);
                    int64_t r = (hv % sf::kPleVocabSizes[h]) + sf::kPleOffsets[h];
                    assert(int32_t(r) == g_ple_ids[m * 16 + h]);
                }
                if (t0 == 248044) { prev1 = 248044; prev2 = 248044; }
                else { prev2 = prev1; prev1 = t0; }
            }
            std::printf("  [Golden 3] sf_ple_row_index vs c1_L1_ple_ngram_ids: 608/608 exact bit-for-bit match!\n");

            // Compare 4: Layer 0 MoE (`c1_L0_mlp_out`, `c1_L0_moe_routed_out`, `c1_L0_moe_shared_out`, `c1_L0_moe_top8_indices`)
            const float*   g_mlp_out = getGoldenF32(@"c1_L0_mlp_out");
            const float*   g_sh_out  = getGoldenF32(@"c1_L0_moe_shared_out");
            const float*   g_rt_out  = getGoldenF32(@"c1_L0_moe_routed_out");
            const int32_t* g_top8_i  = getGoldenI32(@"c1_L0_moe_top8_indices");
            const float*   g_sh_scl  = getGoldenF32(@"c1_L0_moe_shared_scale");
            const uint16_t* o_mlp    = static_cast<const uint16_t*>(bMMlpO.contents);
            const uint16_t* o_slots  = static_cast<const uint16_t*>(bMSlots.contents);
            const float*    o_scl    = static_cast<const float*>(bMShScl.contents);
            const uint32_t* o_act    = static_cast<const uint32_t*>(bMAct.contents);
            const uint32_t* o_off    = static_cast<const uint32_t*>(bMOff.contents);
            const uint32_t* o_slt    = static_cast<const uint32_t*>(bMSlt.contents);
            const uint32_t  n_act0   = static_cast<const uint32_t*>(bMInd.contents)[3];

            // Reconstruct GPU top8 expert IDs per slot [M*8] from CSR
            std::vector<int32_t> gpu_top8(M * 8, -1);
            for (uint32_t a = 0; a < n_act0; ++a) {
                for (uint32_t p_idx = o_off[a]; p_idx < o_off[a + 1]; ++p_idx) {
                    gpu_top8[o_slt[p_idx]] = int32_t(o_act[a]);
                }
            }
            int exact_top8_pos = 0, exact_top8_set = 0;
            for (uint32_t m_i = 0; m_i < M; ++m_i) {
                for (uint32_t k_i = 0; k_i < 8; ++k_i) {
                    if (gpu_top8[m_i * 8 + k_i] == g_top8_i[m_i * 8 + k_i]) ++exact_top8_pos;
                    for (uint32_t k_j = 0; k_j < 8; ++k_j) {
                        if (gpu_top8[m_i * 8 + k_i] == g_top8_i[m_i * 8 + k_j]) { ++exact_top8_set; break; }
                    }
                }
            }
            std::printf("  [Golden 4 Router] pos_match=%d/304 | SET_match=%d/304 | tok0 gpu=[%d,%d,%d,%d,%d,%d,%d,%d] vs gold=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
                        exact_top8_pos, exact_top8_set,
                        gpu_top8[0], gpu_top8[1], gpu_top8[2], gpu_top8[3], gpu_top8[4], gpu_top8[5], gpu_top8[6], gpu_top8[7],
                        g_top8_i[0], g_top8_i[1], g_top8_i[2], g_top8_i[3], g_top8_i[4], g_top8_i[5], g_top8_i[6], g_top8_i[7]);

            double dot_moe = 0, na_moe = 0, nb_moe = 0;
            double dot_rt = 0, na_rt = 0, nb_rt = 0;
            double dot_sh = 0, na_sh = 0, nb_sh = 0;
            float max_scl_err = 0.0f;
            for (size_t m_i = 0; m_i < M; ++m_i) {
                max_scl_err = std::max(max_scl_err, std::fabs(o_scl[m_i] - g_sh_scl[m_i]));
                for (size_t n_i = 0; n_i < 2048; ++n_i) {
                    double rt = 0.0;
                    for (size_t k_i = 0; k_i < 8; ++k_i) rt += bf16_to_f32(o_slots[(m_i * 8 + k_i) * 2048 + n_i]);
                    double tot = bf16_to_f32(o_mlp[m_i * 2048 + n_i]);
                    double sh  = tot - rt;
                    double grt = g_rt_out[m_i * 2048 + n_i];
                    double gsh = g_sh_out[m_i * 2048 + n_i];
                    double gml = g_mlp_out[m_i * 2048 + n_i];
                    dot_rt += rt * grt; na_rt += rt * rt; nb_rt += grt * grt;
                    dot_sh += sh * gsh; na_sh += sh * sh; nb_sh += gsh * gsh;
                    dot_moe += tot * gml; na_moe += tot * tot; nb_moe += gml * gml;
                }
            }
            double cos_moe = dot_moe / (std::sqrt(na_moe) * std::sqrt(nb_moe));
            double cos_rt  = dot_rt  / (std::sqrt(na_rt)  * std::sqrt(nb_rt));
            double cos_sh  = dot_sh  / (std::sqrt(na_sh)  * std::sqrt(nb_sh));
            std::printf("  [Golden 4] sf_moe vs oMLX L0: top8_set=%d/304 | routed_cos=%.8f | shared_cos=%.8f | mlp_cos=%.8f | scale_err=%.3e\n",
                        exact_top8_set, cos_rt, cos_sh, cos_moe, max_scl_err);
            assert(exact_top8_set == 304);
            assert(cos_moe > 0.99998 && cos_rt > 0.99998 && cos_sh > 0.99998 && max_scl_err < 1e-2f);
            // Also verify the 2-stage high-M router path (`sf_qmm_rowmajor_gemv(OUT_F32)` -> `sf_moe_router_topk_softmax` -> `sf_moe_build_csr`, used by sf_runtime.mm when M > 16!) achieves 304/304 on smoke_math L0!
            {
                id<MTLComputePipelineState> psoQmmRm  = getPSO(libQmm, "sf_qmm_rowmajor_gemv");
                id<MTLComputePipelineState> psoRtrTop = getPSO(libMoe, "sf_moe_router_topk_softmax");
                id<MTLComputePipelineState> psoRtrCsr = getPSO(libMoe, "sf_moe_build_csr");
                id<MTLBuffer> bRLog2 = mkBuf(nullptr, M * 256 * 4);
                id<MTLBuffer> bTopI2 = mkBuf(nullptr, M * 8 * 4);
                id<MTLBuffer> bTopW2 = mkBuf(nullptr, M * 8 * 4);
                id<MTLBuffer> bAct2  = mkBuf(nullptr, 256 * 4);
                id<MTLBuffer> bOff2  = mkBuf(nullptr, 257 * 4);
                id<MTLBuffer> bRow2  = mkBuf(nullptr, M * 8 * 4);
                id<MTLBuffer> bSlt2  = mkBuf(nullptr, M * 8 * 4);
                id<MTLBuffer> bWgt2  = mkBuf(nullptr, M * 8 * 4);
                id<MTLBuffer> bInd2  = mkBuf(nullptr, 8 * 4);

                SfQmmParams qpR{M, 2048, 256, 64, 8, 0x4u /*OUT_F32*/, 2048, 256};
                id<MTLCommandBuffer> cbR = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encR = [cbR computeCommandEncoder];
                [encR setComputePipelineState:psoQmmRm];
                [encR setBuffer:bMlpIn offset:0 atIndex:0];
                [encR setBuffer:bRgW offset:0 atIndex:1];
                [encR setBuffer:bRgSB offset:0 atIndex:2];
                [encR setBuffer:bRLog2 offset:0 atIndex:3];
                [encR setBytes:&qpR length:sizeof(qpR) atIndex:4];
                [encR dispatchThreadgroups:MTLSizeMake(256 / 8, (M + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [encR setComputePipelineState:psoRtrTop];
                [encR setBuffer:bRLog2 offset:0 atIndex:0];
                [encR setBuffer:bTopI2 offset:0 atIndex:1];
                [encR setBuffer:bTopW2 offset:0 atIndex:2];
                [encR setBytes:&mp0 length:sizeof(mp0) atIndex:3];
                [encR dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [encR setComputePipelineState:psoRtrCsr];
                [encR setBuffer:bTopI2 offset:0 atIndex:0];
                [encR setBuffer:bTopW2 offset:0 atIndex:1];
                [encR setBuffer:bAct2 offset:0 atIndex:2];
                [encR setBuffer:bOff2 offset:0 atIndex:3];
                [encR setBuffer:bRow2 offset:0 atIndex:4];
                [encR setBuffer:bSlt2 offset:0 atIndex:5];
                [encR setBuffer:bWgt2 offset:0 atIndex:6];
                [encR setBuffer:bInd2 offset:0 atIndex:7];
                [encR setBytes:&mp0 length:sizeof(mp0) atIndex:8];
                [encR dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [encR endEncoding]; [cbR commit]; [cbR waitUntilCompleted];

                const uint32_t* top2 = static_cast<const uint32_t*>(bTopI2.contents);
                const float*    wgt2 = static_cast<const float*>(bTopW2.contents);
                const float*    g_top8_s = getGoldenF32(@"c1_L0_moe_top8_scores");
                int set2 = 0;
                float max_score_err = 0.0f;
                for (uint32_t m_i = 0; m_i < M; ++m_i) {
                    for (uint32_t k_i = 0; k_i < 8; ++k_i) {
                        for (uint32_t k_j = 0; k_j < 8; ++k_j) {
                            if (int32_t(top2[m_i * 8 + k_i]) == g_top8_i[m_i * 8 + k_j]) {
                                ++set2;
                                max_score_err = std::max(max_score_err, std::fabs(wgt2[m_i * 8 + k_i] - g_top8_s[m_i * 8 + k_j]));
                                break;
                            }
                        }
                    }
                }
                std::printf("  [Golden 4 Split-Router (M>16 path)] SET_match=%d/304 | max_score_err=%.3e\n", set2, max_score_err);
                assert(set2 == 304 && max_score_err < 5e-3f);
            }

            // Compare 5: Final HC Mixer + LM Head (`c1_prefill_final_mixer_out` & `c1_prefill_top16_{ids,logits}`)
            const float*   g_fmix   = getGoldenF32(@"c1_prefill_final_mixer_out");
            const int32_t* g_top16i = getGoldenI32(@"c1_prefill_top16_ids");
            const float*   g_top16v = getGoldenF32(@"c1_prefill_top16_logits");
            const uint16_t* o_fmix  = static_cast<const uint16_t*>(bFMix.contents);
            const int32_t  o_arg    = *static_cast<const int32_t*>(bArgId.contents);
            const int32_t* o_top16i = static_cast<const int32_t*>(bTop16I.contents);
            const float*   o_top16v = static_cast<const float*>(bTop16V.contents);

            double dot_fm = 0, na_fm = 0, nb_fm = 0;
            for (int i = 0; i < 2048; ++i) {
                double a = bf16_to_f32(o_fmix[i]), b = g_fmix[i];
                dot_fm += a * b; na_fm += a * a; nb_fm += b * b;
            }
            double cos_fm = dot_fm / (std::sqrt(na_fm) * std::sqrt(nb_fm));
            std::printf("  [Golden 5] Final HC Mixer + LM Head vs oMLX: mixer_cos = %.8f | greedy_argmax = %d (golden=%d) | top1_logit = %.4f (golden=%.4f)\n",
                        cos_fm, o_arg, g_top16i[0], o_top16v[0], g_top16v[0]);
            assert(cos_fm > 0.99999);
            assert(o_arg == 18 && o_top16i[0] == 18 && o_top16i[1] == g_top16i[1] && o_top16i[2] == g_top16i[2]);
            assert(std::fabs(o_top16v[0] - g_top16v[0]) < 0.25f);

            // ================================================================
            // TEST 6: Phase 3 Fast-Paths — Zero-Indirect Static-Grid MoE (`M=1..8`)
            //         & Zero-Logits-Write Row-Major Top-16 LM Head (`M=1..16`)
            // ================================================================
            std::printf("\n=== PHASE 3 FAST-PATH VERIFICATION & SILICON BENCHMARKS ===\n");

            // 6.1 Verify `sf_lm_head_top16_stage1` + `sf_lm_head_top16_reduce` on real 248,320-vocab `lm_head` (`M=1` golden & `M=7, 12` multi-row!)
            {
                id<MTLComputePipelineState> psoT16S1  = getPSO(libQmm, "sf_lm_head_top16_stage1");
                id<MTLComputePipelineState> psoT16Red = getPSO(libQmm, "sf_lm_head_top16_reduce");

                // (a) Single-row check vs Golden 5 full `sf_lm_head_logits` + `sf_lm_head_greedy_topk` on V=248,320!
                id<MTLBuffer> bP16V = mkBuf(nullptr, 970 * 16 * 4);
                id<MTLBuffer> bP16I = mkBuf(nullptr, 970 * 16 * 4);
                id<MTLBuffer> bO16I = mkBuf(nullptr, 16 * 4);
                id<MTLBuffer> bO16V = mkBuf(nullptr, 16 * 4);

                id<MTLCommandBuffer> cbT = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encT = [cbT computeCommandEncoder];
                [encT setComputePipelineState:psoT16S1];
                [encT setBuffer:bFMix offset:0 atIndex:0];
                [encT setBuffer:bLmW offset:0 atIndex:1];
                [encT setBuffer:bLmSB offset:0 atIndex:2];
                [encT setBuffer:bP16V offset:0 atIndex:3];
                [encT setBuffer:bP16I offset:0 atIndex:4];
                [encT setBytes:&pLm length:sizeof(pLm) atIndex:5];
                [encT dispatchThreadgroups:MTLSizeMake(970, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [encT setComputePipelineState:psoT16Red];
                [encT setBuffer:bP16V offset:0 atIndex:0];
                [encT setBuffer:bP16I offset:0 atIndex:1];
                [encT setBuffer:bO16I offset:0 atIndex:2];
                [encT setBuffer:bO16V offset:0 atIndex:3];
                [encT setBytes:&nblk970 length:4 atIndex:4];
                [encT dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [encT endEncoding]; [cbT commit]; [cbT waitUntilCompleted];

                const int32_t* f16_i = static_cast<const int32_t*>(bO16I.contents);
                const float*   f16_v = static_cast<const float*>(bO16V.contents);
                for (int k = 0; k < 16; ++k) {
                    assert(f16_i[k] == o_top16i[k]);
                    assert(f16_v[k] == o_top16v[k]);
                }

                // (b) Multi-row M=12 (`grid.y = 2`, spans `M=7` DFlash2 & `M=9..16` multi-slot!) vs full `sf_lm_head_logits` + `sf_lm_head_greedy_topk` on real 248,320-vocab `lm_head`!
                const uint32_t M12 = 12;
                SfQmmParams pLm12{M12, 2048u, 248320u, 64u, 4u, 0u, 2048u, 248320u};
                id<MTLBuffer> bLog12  = mkBuf(nullptr, size_t(M12) * 248320 * 4);
                id<MTLBuffer> bRef16V = mkBuf(nullptr, M12 * 16 * 4);
                id<MTLBuffer> bRef16I = mkBuf(nullptr, M12 * 16 * 4);
                id<MTLBuffer> bP12V   = mkBuf(nullptr, size_t(M12) * 970 * 16 * 4);
                id<MTLBuffer> bP12I   = mkBuf(nullptr, size_t(M12) * 970 * 16 * 4);
                id<MTLBuffer> bGot16I = mkBuf(nullptr, M12 * 16 * 4);
                id<MTLBuffer> bGot16V = mkBuf(nullptr, M12 * 16 * 4);

                id<MTLCommandBuffer> cb12 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc12 = [cb12 computeCommandEncoder];
                [enc12 setComputePipelineState:psoLmLog];
                [enc12 setBuffer:bMlpIn offset:0 atIndex:0]; // reuse 12 real [2048] activation rows!
                [enc12 setBuffer:bLmW offset:0 atIndex:1];
                [enc12 setBuffer:bLmSB offset:0 atIndex:2];
                [enc12 setBuffer:bLog12 offset:0 atIndex:3];
                [enc12 setBytes:&pLm12 length:sizeof(pLm12) atIndex:4];
                [enc12 dispatchThreadgroups:MTLSizeMake(248320 / 8, (M12 + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc12 setComputePipelineState:psoLmTop];
                [enc12 setBuffer:bLog12 offset:0 atIndex:0];
                [enc12 setBuffer:bRef16V offset:0 atIndex:1];
                [enc12 setBuffer:bRef16I offset:0 atIndex:2];
                [enc12 setBytes:vk16 length:8 atIndex:3];
                [enc12 dispatchThreadgroups:MTLSizeMake(M12, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [enc12 setComputePipelineState:psoT16S1];
                [enc12 setBuffer:bMlpIn offset:0 atIndex:0];
                [enc12 setBuffer:bLmW offset:0 atIndex:1];
                [enc12 setBuffer:bLmSB offset:0 atIndex:2];
                [enc12 setBuffer:bP12V offset:0 atIndex:3];
                [enc12 setBuffer:bP12I offset:0 atIndex:4];
                [enc12 setBytes:&pLm12 length:sizeof(pLm12) atIndex:5];
                [enc12 dispatchThreadgroups:MTLSizeMake(970, (M12 + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc12 setComputePipelineState:psoT16Red];
                [enc12 setBuffer:bP12V offset:0 atIndex:0];
                [enc12 setBuffer:bP12I offset:0 atIndex:1];
                [enc12 setBuffer:bGot16I offset:0 atIndex:2];
                [enc12 setBuffer:bGot16V offset:0 atIndex:3];
                [enc12 setBytes:&nblk970 length:4 atIndex:4];
                [enc12 dispatchThreadgroups:MTLSizeMake(M12, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc12 endEncoding]; [cb12 commit]; [cb12 waitUntilCompleted];

                const int32_t* r12_i = static_cast<const int32_t*>(bRef16I.contents);
                const float*   r12_v = static_cast<const float*>(bRef16V.contents);
                const int32_t* g12_i = static_cast<const int32_t*>(bGot16I.contents);
                const float*   g12_v = static_cast<const float*>(bGot16V.contents);
                for (uint32_t i = 0; i < M12 * 16; ++i) {
                    assert(g12_i[i] == r12_i[i]);
                    assert(g12_v[i] == r12_v[i]);
                }

                // (c) Benchmark `M = 7` (DFlash2 7 draft positions, Row-Major [248320, 2048], 0 logits DRAM write!) vs full `sf_lm_head_logits + topk`!
                SfQmmParams pLm7{7u, 2048u, 248320u, 64u, 4u, 0u, 2048u, 248320u};
                double best_t16 = 1e9, best_full = 1e9;
                for (int t = 0; t < 5; ++t) {
                    id<MTLCommandBuffer> c1 = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
                    [e1 setComputePipelineState:psoT16S1];
                    [e1 setBuffer:bMlpIn offset:0 atIndex:0];
                    [e1 setBuffer:bLmW offset:0 atIndex:1];
                    [e1 setBuffer:bLmSB offset:0 atIndex:2];
                    [e1 setBuffer:bP12V offset:0 atIndex:3];
                    [e1 setBuffer:bP12I offset:0 atIndex:4];
                    [e1 setBytes:&pLm7 length:sizeof(pLm7) atIndex:5];
                    [e1 dispatchThreadgroups:MTLSizeMake(970, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e1 setComputePipelineState:psoT16Red];
                    [e1 setBuffer:bP12V offset:0 atIndex:0];
                    [e1 setBuffer:bP12I offset:0 atIndex:1];
                    [e1 setBuffer:bGot16I offset:0 atIndex:2];
                    [e1 setBuffer:bGot16V offset:0 atIndex:3];
                    [e1 setBytes:&nblk970 length:4 atIndex:4];
                    [e1 dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
                    if (t > 0) best_t16 = std::min(best_t16, c1.GPUEndTime - c1.GPUStartTime);

                    id<MTLCommandBuffer> c2 = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                    [e2 setComputePipelineState:psoLmLog];
                    [e2 setBuffer:bMlpIn offset:0 atIndex:0];
                    [e2 setBuffer:bLmW offset:0 atIndex:1];
                    [e2 setBuffer:bLmSB offset:0 atIndex:2];
                    [e2 setBuffer:bLog12 offset:0 atIndex:3];
                    [e2 setBytes:&pLm7 length:sizeof(pLm7) atIndex:4];
                    [e2 dispatchThreadgroups:MTLSizeMake(248320 / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e2 setComputePipelineState:psoLmTop];
                    [e2 setBuffer:bLog12 offset:0 atIndex:0];
                    [e2 setBuffer:bRef16V offset:0 atIndex:1];
                    [e2 setBuffer:bRef16I offset:0 atIndex:2];
                    [e2 setBytes:vk16 length:8 atIndex:3];
                    [e2 dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                    if (t > 0) best_full = std::min(best_full, c2.GPUEndTime - c2.GPUStartTime);
                }
                std::printf("  [PASS] sf_lm_head_top16_{stage1,reduce} V=248,320: 192/192 exact IDs & 0.000e+00 logit diff! M=7 DFlash2: %.1f us (vs %.1f us full logits+topk)\n",
                            best_t16 * 1e6, best_full * 1e6);

                // (d) Verify & Benchmark Zero-CPU-Stall Coupled Philox4x32 Gumbel-Max (`sf_lm_head_gumbel_stage1` & `sf_lm_head_top16_gumbel_stage1`) at M=8, temp=1.0!
                struct SfLmGumbelRowHost { uint64_t seed; uint64_t seq_pos; float inv_temp; float temp; uint32_t flags; uint32_t pad0; };
                id<MTLComputePipelineState> psoGumS1  = getPSO(libQmm, "sf_lm_head_gumbel_stage1");
                id<MTLComputePipelineState> psoGumT16 = getPSO(libQmm, "sf_lm_head_top16_gumbel_stage1");
                SfLmGumbelRowHost grows[8];
                for (uint32_t m = 0; m < 8; ++m) grows[m] = {42ULL, 100ULL + m, 1.0f, 1.0f, 1u, 0u};
                id<MTLBuffer> bGR   = mkBuf(grows, sizeof(grows));
                id<MTLBuffer> bGPV  = mkBuf(nullptr, 8 * 970 * 4);
                id<MTLBuffer> bGPI  = mkBuf(nullptr, 8 * 970 * 4);
                id<MTLBuffer> bGOI  = mkBuf(nullptr, 8 * 4);
                SfQmmParams pLm8{8u, 2048u, 248320u, 64u, 4u, 0u, 2048u, 248320u};

                double best_gum = 1e9;
                for (int t = 0; t < 5; ++t) {
                    id<MTLCommandBuffer> cg = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> eg = [cg computeCommandEncoder];
                    [eg setComputePipelineState:psoGumS1];
                    [eg setBuffer:bMlpIn offset:0 atIndex:0];
                    [eg setBuffer:bLmW offset:0 atIndex:1];
                    [eg setBuffer:bLmSB offset:0 atIndex:2];
                    [eg setBuffer:bGPV offset:0 atIndex:3];
                    [eg setBuffer:bGPI offset:0 atIndex:4];
                    [eg setBytes:&pLm8 length:sizeof(pLm8) atIndex:5];
                    [eg setBuffer:bGR offset:0 atIndex:6];
                    [eg dispatchThreadgroups:MTLSizeMake(970, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [eg setComputePipelineState:psoLmRed];
                    [eg setBuffer:bGPV offset:0 atIndex:0];
                    [eg setBuffer:bGPI offset:0 atIndex:1];
                    [eg setBuffer:bGOI offset:0 atIndex:2];
                    [eg setBytes:&nblk970 length:4 atIndex:3];
                    [eg dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [eg endEncoding]; [cg commit]; [cg waitUntilCompleted];
                    if (t > 0) best_gum = std::min(best_gum, cg.GPUEndTime - cg.GPUStartTime);
                }

                // Verify `sf_lm_head_top16_gumbel_stage1` + `sf_lm_head_top16_reduce` has top-1 == `sf_lm_head_gumbel_stage1` across all 8 rows (100% coupled RNG parity!)
                id<MTLCommandBuffer> cg2 = [queue commandBuffer];
                id<MTLComputeCommandEncoder> eg2 = [cg2 computeCommandEncoder];
                [eg2 setComputePipelineState:psoGumT16];
                [eg2 setBuffer:bMlpIn offset:0 atIndex:0];
                [eg2 setBuffer:bLmW offset:0 atIndex:1];
                [eg2 setBuffer:bLmSB offset:0 atIndex:2];
                [eg2 setBuffer:bP12V offset:0 atIndex:3];
                [eg2 setBuffer:bP12I offset:0 atIndex:4];
                [eg2 setBytes:&pLm8 length:sizeof(pLm8) atIndex:5];
                [eg2 setBuffer:bGR offset:0 atIndex:6];
                [eg2 dispatchThreadgroups:MTLSizeMake(970, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [eg2 setComputePipelineState:psoT16Red];
                [eg2 setBuffer:bP12V offset:0 atIndex:0];
                [eg2 setBuffer:bP12I offset:0 atIndex:1];
                [eg2 setBuffer:bGot16I offset:0 atIndex:2];
                [eg2 setBuffer:bGot16V offset:0 atIndex:3];
                [eg2 setBytes:&nblk970 length:4 atIndex:4];
                [eg2 dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [eg2 endEncoding]; [cg2 commit]; [cg2 waitUntilCompleted];

                const int32_t* gum1 = static_cast<const int32_t*>(bGOI.contents);
                const int32_t* gum16 = static_cast<const int32_t*>(bGot16I.contents);
                for (int m = 0; m < 8; ++m) {
                    assert(gum1[m] >= 0 && gum1[m] < 248320);
                    assert(gum1[m] == gum16[m * 16 + 0]); // exact coupled RNG top-1 parity between Target and DFlash2!
                }
                std::printf("  [PASS] sf_lm_head_{gumbel_stage1, top16_gumbel_stage1} coupled RNG parity 8/8! M=8 temp=1.0 GPU Gumbel: %.1f us (vs ~20,000 us CPU loop!)\n",
                            best_gum * 1e6);
            }

            // 6.2 Verify & Benchmark `sf_moe_router_topk_only` + `sf_moe_direct_up_all9` + `sf_moe_direct_down_all9`!
            {
                id<MTLComputePipelineState> psoDirRtr = getPSO(libMoe, "sf_moe_router_topk_only");
                id<MTLComputePipelineState> psoDirUp  = getPSO(libMoe, "sf_moe_direct_up_all9");
                id<MTLComputePipelineState> psoDirDn  = getPSO(libMoe, "sf_moe_direct_down_all9");

                id<MTLBuffer> bDTopI  = mkBuf(nullptr, M * 8 * 4);
                id<MTLBuffer> bDTopW  = mkBuf(nullptr, M * 8 * 4);
                id<MTLBuffer> bDRMid  = mkBuf(nullptr, M * 8 * 512 * 2);
                id<MTLBuffer> bDSMid  = mkBuf(nullptr, M * 512 * 2);
                id<MTLBuffer> bDSScl  = mkBuf(nullptr, M * 4);
                id<MTLBuffer> bDMoeO  = mkBuf(nullptr, M * 2048 * 2);

                id<MTLCommandBuffer> cbD = [queue commandBuffer];
                id<MTLComputeCommandEncoder> encD = [cbD computeCommandEncoder];
                [encD setComputePipelineState:psoDirRtr];
                [encD setBuffer:bMlpIn offset:0 atIndex:0];
                [encD setBuffer:bRgW offset:0 atIndex:1];
                [encD setBuffer:bRgSB offset:0 atIndex:2];
                [encD setBuffer:bDTopI offset:0 atIndex:3];
                [encD setBuffer:bDTopW offset:0 atIndex:4];
                [encD setBytes:&mp0 length:sizeof(mp0) atIndex:5];
                [encD dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                [encD setComputePipelineState:psoDirUp];
                [encD setBuffer:bMlpIn offset:0 atIndex:0];
                [encD setBuffer:bSwGu offset:0 atIndex:1];
                [encD setBuffer:bSwGuSB offset:0 atIndex:2];
                [encD setBuffer:bDTopI offset:0 atIndex:3];
                [encD setBuffer:bShGuW offset:0 atIndex:4];
                [encD setBuffer:bShGuSB offset:0 atIndex:5];
                [encD setBuffer:bShScW offset:0 atIndex:6];
                [encD setBuffer:bShScSB offset:0 atIndex:7];
                [encD setBuffer:bDRMid offset:0 atIndex:8];
                [encD setBuffer:bDSMid offset:0 atIndex:9];
                [encD setBuffer:bDSScl offset:0 atIndex:10];
                [encD setBytes:&mp0 length:sizeof(mp0) atIndex:11];
                [encD setBytes:&sp0 length:sizeof(sp0) atIndex:12];
                [encD dispatchThreadgroups:MTLSizeMake(64, M * 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [encD setComputePipelineState:psoDirDn];
                [encD setBuffer:bDRMid offset:0 atIndex:0];
                [encD setBuffer:bDSMid offset:0 atIndex:1];
                [encD setBuffer:bDSScl offset:0 atIndex:2];
                [encD setBuffer:bDTopI offset:0 atIndex:3];
                [encD setBuffer:bDTopW offset:0 atIndex:4];
                [encD setBuffer:bSwDn offset:0 atIndex:5];
                [encD setBuffer:bSwDnSB offset:0 atIndex:6];
                [encD setBuffer:bShDnW offset:0 atIndex:7];
                [encD setBuffer:bShDnSB offset:0 atIndex:8];
                [encD setBuffer:bDMoeO offset:0 atIndex:9];
                [encD setBytes:&mp0 length:sizeof(mp0) atIndex:10];
                [encD setBytes:&sp0 length:sizeof(sp0) atIndex:11];
                [encD dispatchThreadgroups:MTLSizeMake(256, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                auto parallel = mkBuf(nullptr, M * 2048 * 2);
                [encD setComputePipelineState:getPSO(libMoe, "sf_moe_down_parallel9")];
                [encD setBuffer:parallel offset:0 atIndex:9];
                [encD dispatchThreadgroups:MTLSizeMake(1024, M, 1) threadsPerThreadgroup:MTLSizeMake(288, 1, 1)];
                [encD endEncoding]; [cbD commit]; [cbD waitUntilCompleted];
                assert(cbD.status == MTLCommandBufferStatusCompleted);
                const auto* ref_down = static_cast<const uint16_t*>(bDMoeO.contents);
                const auto* parallel_down = static_cast<const uint16_t*>(parallel.contents);
                for (size_t i = 0; i < M * 2048; ++i) {
                    if (ref_down[i] != parallel_down[i]) {
                        std::fprintf(stderr, "Down projection mismatch at row %zu, column %zu "
                                     "(direct=%04x, parallel=%04x)\n",
                                     i / 2048, i % 2048, ref_down[i], parallel_down[i]);
                        break;
                    }
                }
                assert(std::memcmp(bDMoeO.contents, parallel.contents, M * 2048 * 2) == 0);

                // Verify 304/304 top-8 set match AND output cosine vs oMLX Golden 4 + parity vs CSR+Indirect MoE!
                const uint32_t* d_top = static_cast<const uint32_t*>(bDTopI.contents);
                const uint16_t* d_out = static_cast<const uint16_t*>(bDMoeO.contents);
                int d_set = 0;
                for (uint32_t m_i = 0; m_i < M; ++m_i) {
                    for (uint32_t k_i = 0; k_i < 8; ++k_i) {
                        for (uint32_t k_j = 0; k_j < 8; ++k_j) {
                            if (int32_t(d_top[m_i * 8 + k_i]) == g_top8_i[m_i * 8 + k_j]) { ++d_set; break; }
                        }
                    }
                }
                double dot_dg = 0, na_dg = 0, nb_dg = 0;
                float max_vs_csr = 0.0f;
                for (size_t i = 0; i < M * 2048; ++i) {
                    float dv = bf16_to_f32(d_out[i]);
                    float cv = bf16_to_f32(o_mlp[i]);
                    float gv = g_mlp_out[i];
                    max_vs_csr = std::max(max_vs_csr, std::fabs(dv - cv));
                    dot_dg += double(dv) * double(gv);
                    na_dg  += double(dv) * double(dv);
                    nb_dg  += double(gv) * double(gv);
                }
                double cos_dg = dot_dg / (std::sqrt(na_dg) * std::sqrt(nb_dg));
                std::printf("  [PASS] sf_moe_direct_{router_topk_only, up_all9, down_all9} vs oMLX L0: top8_set=%d/304 | mlp_cos=%.8f | max_diff_vs_indirect=%.3e\n",
                            d_set, cos_dg, max_vs_csr);
                assert(d_set == 304 && cos_dg > 0.99998 && max_vs_csr <= 8e-3f);

                // Benchmark 40 back-to-back MoE layers in 1 CommandBuffer: 3-Dispatch Direct Static vs 5-Dispatch CSR+Indirect at M=1 and M=8!
                for (uint32_t BM : {1u, 8u}) {
                    SfMoeParams mpB{BM, 256, 8, 2048, 512, 64, 8, 4u};
                    SfSharedExpertParamsHost spB{BM, 2048, 512, 8, 64, 4, 64, 8};
                    double best_dir = 1e9, best_ind = 1e9;
                    const int NL = 20;
                    for (int t = 0; t < 4; ++t) {
                        // Direct 3-static-dispatch MoE
                        id<MTLCommandBuffer> c1 = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoder];
                        for (int l = 0; l < NL; ++l) {
                            [e1 setComputePipelineState:psoDirRtr];
                            [e1 setBuffer:bMlpIn offset:0 atIndex:0];
                            [e1 setBuffer:bRgW offset:0 atIndex:1];
                            [e1 setBuffer:bRgSB offset:0 atIndex:2];
                            [e1 setBuffer:bDTopI offset:0 atIndex:3];
                            [e1 setBuffer:bDTopW offset:0 atIndex:4];
                            [e1 setBytes:&mpB length:sizeof(mpB) atIndex:5];
                            [e1 dispatchThreadgroups:MTLSizeMake(BM, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [e1 setComputePipelineState:psoDirUp];
                            [e1 setBuffer:bMlpIn offset:0 atIndex:0];
                            [e1 setBuffer:bSwGu offset:0 atIndex:1];
                            [e1 setBuffer:bSwGuSB offset:0 atIndex:2];
                            [e1 setBuffer:bDTopI offset:0 atIndex:3];
                            [e1 setBuffer:bShGuW offset:0 atIndex:4];
                            [e1 setBuffer:bShGuSB offset:0 atIndex:5];
                            [e1 setBuffer:bShScW offset:0 atIndex:6];
                            [e1 setBuffer:bShScSB offset:0 atIndex:7];
                            [e1 setBuffer:bDRMid offset:0 atIndex:8];
                            [e1 setBuffer:bDSMid offset:0 atIndex:9];
                            [e1 setBuffer:bDSScl offset:0 atIndex:10];
                            [e1 setBytes:&mpB length:sizeof(mpB) atIndex:11];
                            [e1 setBytes:&spB length:sizeof(spB) atIndex:12];
                            [e1 dispatchThreadgroups:MTLSizeMake(64, BM * 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [e1 setComputePipelineState:psoDirDn];
                            [e1 setBuffer:bDRMid offset:0 atIndex:0];
                            [e1 setBuffer:bDSMid offset:0 atIndex:1];
                            [e1 setBuffer:bDSScl offset:0 atIndex:2];
                            [e1 setBuffer:bDTopI offset:0 atIndex:3];
                            [e1 setBuffer:bDTopW offset:0 atIndex:4];
                            [e1 setBuffer:bSwDn offset:0 atIndex:5];
                            [e1 setBuffer:bSwDnSB offset:0 atIndex:6];
                            [e1 setBuffer:bShDnW offset:0 atIndex:7];
                            [e1 setBuffer:bShDnSB offset:0 atIndex:8];
                            [e1 setBuffer:bDMoeO offset:0 atIndex:9];
                            [e1 setBytes:&mpB length:sizeof(mpB) atIndex:10];
                            [e1 setBytes:&spB length:sizeof(spB) atIndex:11];
                            [e1 dispatchThreadgroups:MTLSizeMake(256, BM, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
                        if (t > 0) best_dir = std::min(best_dir, c1.GPUEndTime - c1.GPUStartTime);

                        // Indirect 5-dispatch MoE
                        id<MTLCommandBuffer> c2 = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
                        for (int l = 0; l < NL; ++l) {
                            [e2 setComputePipelineState:psoRtr1];
                            [e2 setBuffer:bMlpIn offset:0 atIndex:0];
                            [e2 setBuffer:bRgW offset:0 atIndex:1];
                            [e2 setBuffer:bRgSB offset:0 atIndex:2];
                            [e2 setBuffer:bMAct offset:0 atIndex:3];
                            [e2 setBuffer:bMOff offset:0 atIndex:4];
                            [e2 setBuffer:bMRow offset:0 atIndex:5];
                            [e2 setBuffer:bMSlt offset:0 atIndex:6];
                            [e2 setBuffer:bMWgt offset:0 atIndex:7];
                            [e2 setBuffer:bMInd offset:0 atIndex:8];
                            [e2 setBytes:&mpB length:sizeof(mpB) atIndex:9];
                            [e2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                            [e2 setComputePipelineState:psoUp];
                            [e2 setBuffer:bMlpIn offset:0 atIndex:0];
                            [e2 setBuffer:bSwGu offset:0 atIndex:1];
                            [e2 setBuffer:bSwGu offset:0 atIndex:2];
                            [e2 setBuffer:bSwGuSB offset:0 atIndex:3];
                            [e2 setBuffer:bMAct offset:0 atIndex:4];
                            [e2 setBuffer:bMOff offset:0 atIndex:5];
                            [e2 setBuffer:bMRow offset:0 atIndex:6];
                            [e2 setBuffer:bMSlt offset:0 atIndex:7];
                            [e2 setBuffer:bMInt offset:0 atIndex:8];
                            [e2 setBytes:&mpB length:sizeof(mpB) atIndex:9];
                            [e2 dispatchThreadgroupsWithIndirectBuffer:bMInd indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [e2 setComputePipelineState:psoDown];
                            [e2 setBuffer:bMInt offset:0 atIndex:0];
                            [e2 setBuffer:bSwDn offset:0 atIndex:1];
                            [e2 setBuffer:bSwDn offset:0 atIndex:2];
                            [e2 setBuffer:bSwDnSB offset:0 atIndex:3];
                            [e2 setBuffer:bMAct offset:0 atIndex:4];
                            [e2 setBuffer:bMOff offset:0 atIndex:5];
                            [e2 setBuffer:bMSlt offset:0 atIndex:6];
                            [e2 setBuffer:bMWgt offset:0 atIndex:7];
                            [e2 setBuffer:bMSlots offset:0 atIndex:8];
                            [e2 setBytes:&mpB length:sizeof(mpB) atIndex:9];
                            [e2 dispatchThreadgroupsWithIndirectBuffer:bMInd indirectBufferOffset:16 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [e2 setComputePipelineState:psoShUp];
                            [e2 setBuffer:bMlpIn offset:0 atIndex:0];
                            [e2 setBuffer:bShGuW offset:0 atIndex:1];
                            [e2 setBuffer:bShGuSB offset:0 atIndex:2];
                            [e2 setBuffer:bShScW offset:0 atIndex:3];
                            [e2 setBuffer:bShScSB offset:0 atIndex:4];
                            [e2 setBuffer:bMShInt offset:0 atIndex:5];
                            [e2 setBuffer:bMShScl offset:0 atIndex:6];
                            [e2 setBytes:&spB length:sizeof(spB) atIndex:7];
                            [e2 dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [e2 setComputePipelineState:psoShDn];
                            [e2 setBuffer:bMShInt offset:0 atIndex:0];
                            [e2 setBuffer:bMShScl offset:0 atIndex:1];
                            [e2 setBuffer:bShDnW offset:0 atIndex:2];
                            [e2 setBuffer:bShDnSB offset:0 atIndex:3];
                            [e2 setBuffer:bMSlots offset:0 atIndex:4];
                            [e2 setBuffer:bMMlpO offset:0 atIndex:5];
                            [e2 setBytes:&spB length:sizeof(spB) atIndex:6];
                            [e2 dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                        if (t > 0) best_ind = std::min(best_ind, c2.GPUEndTime - c2.GPUStartTime);
                    }
                    double dir_us = (best_dir * 1e6) / NL;
                    double ind_us = (best_ind * 1e6) / NL;
                    std::printf("  [Bench MoE 256-exp Top-8 + Shared M=%u] 3-Static Direct: %6.1f us/layer (40L=%.2f ms) vs 5-Indirect: %6.1f us/layer (40L=%.2f ms) -> %.2fx FASTER!\n",
                                BM, dir_us, dir_us * 0.04, ind_us, ind_us * 0.04, ind_us / dir_us);
                }
            }
        }
        std::printf("\nALL DENSE QMM, HYPER-CONNECTION, LAYER-1 PLE & ZERO-SYNC MOE GPU TESTS PASSED 100%%!\n");
    }
    return 0;
}
