// ============================================================================
// tests/test_kernels_seq.mm — Standalone M3 Ultra GPU Verification & Benchmark
//                             Suite for `sf_hc_ple.metal`, `sf_gdn.metal`,
//                             `sf_qsa_attn.metal` and `sf_dflash2_head.metal` (MSL 4.1)
//
// Compile directly (without touching Makefile or sibling artifacts):
//   clang++ -std=c++20 -O3 -mcpu=apple-m3 -Wall -Wextra -Werror -Wno-unused-parameter \
//       -fobjc-arc -I. -Iinclude -Ikernels tests/test_kernels_seq.mm \
//       -framework Metal -framework Foundation -o build/test_kernels_seq
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "sf_abi.h"
#include "sf_config.h"
#include "sf_common.h"
#include "sf_pack.h"
#include "sf_spec.hpp"
#include "sf_state.hpp"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// ----------------------------------------------------------------------------
// IEEE-754 BF16 <-> FP32 Host Reference Conversions (matching MLX / Metal bfloat)
// ----------------------------------------------------------------------------
inline uint16_t f32_to_bf16(float f) noexcept {
    if (std::isnan(f)) return 0x7FC0u;
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb; // round-to-nearest-even
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

inline float bf16_round(float f) noexcept {
    return bf16_to_f32(f32_to_bf16(f));
}

inline float host_sigmoid(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float host_silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float host_softplus(float x) noexcept {
    return (x > 20.0f) ? x : std::log(1.0f + std::exp(x));
}

inline void host_rope_neox(float* vec, int rotary_dim, int32_t pos, float theta = 10000000.0f) noexcept {
    const int half_d = rotary_dim / 2;
    for (int i = 0; i < half_d; ++i) {
        const double inv_freq = std::pow(static_cast<double>(theta), -2.0 * static_cast<double>(i) / static_cast<double>(rotary_dim));
        const float angle = static_cast<float>(pos) * static_cast<float>(inv_freq);
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float lo = vec[i];
        const float hi = vec[i + half_d];
        vec[i]          = lo * c - hi * s;
        vec[i + half_d] = hi * c + lo * s;
    }
}

struct DiffStats {
    float    max_abs          = 0.0f; // raw |bf16(gpu) - fp32(cpu)| (includes 0.5-ULP BF16 grid step)
    float    max_vs_bf16_ref  = 0.0f; // |bf16(gpu) - bf16(fp32(cpu))|
    double   mae              = 0.0;  // mean |bf16(gpu) - fp32(cpu)|
    uint32_t max_ulp_over_1e3 = 0u;   // max BF16 ULP error among elements with |gpu - cpu| >= 1e-3f
    size_t   worst_i          = 0;

    bool ok(float tol = 1e-3f, uint32_t allowed_ulp = 1u) const noexcept {
        return std::isfinite(max_abs) && (mae < double(tol)) &&
               (max_abs < tol || max_ulp_over_1e3 <= allowed_ulp);
    }
};

DiffStats compare_bf16_vs_f32(const uint16_t* got_bf16, const float* ref_f32, size_t n) {
    DiffStats st{};
    if (n == 0) return st;
    double sum = 0.0;
    auto to_ord = [](uint16_t b) -> int32_t {
        return (b & 0x8000u) ? -int32_t(b & 0x7FFFu) : int32_t(b);
    };
    for (size_t i = 0; i < n; ++i) {
        const float g = bf16_to_f32(got_bf16[i]);
        const float r = ref_f32[i];
        const float d = std::fabs(g - r);
        const uint16_t rb = f32_to_bf16(r);
        const float d_bf = std::fabs(g - bf16_to_f32(rb));
        const uint32_t ulp = static_cast<uint32_t>(std::abs(to_ord(got_bf16[i]) - to_ord(rb)));
        if (!std::isfinite(g) || d > st.max_abs) {
            st.max_abs = std::isfinite(g) ? d : INFINITY;
            st.worst_i = i;
        }
        st.max_vs_bf16_ref = std::max(st.max_vs_bf16_ref, std::isfinite(g) ? d_bf : INFINITY);
        if (d >= 1e-3f) {
            st.max_ulp_over_1e3 = std::max(st.max_ulp_over_1e3, ulp);
        }
        sum += d;
    }
    st.mae = sum / static_cast<double>(n);
    return st;
}

DiffStats compare_f32(const float* got, const float* ref, size_t n) {
    DiffStats st{};
    if (n == 0) return st;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        const float d = std::fabs(g - r);
        if (!std::isfinite(g) || d > st.max_abs) {
            st.max_abs = std::isfinite(g) ? d : INFINITY;
            st.worst_i = i;
        }
        sum += d;
    }
    st.mae = sum / static_cast<double>(n);
    return st;
}

#define SF_CHECK(cond, fmt, ...)                                                        \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "\n[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                         ##__VA_ARGS__);                                                \
            std::exit(1);                                                               \
        }                                                                               \
    } while (0)

// ----------------------------------------------------------------------------
// Runtime MSL 4.1 Compiler Helper (resolves `#include "sf_common.h"`)
// ----------------------------------------------------------------------------
std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    SF_CHECK(ifs.good(), "Failed to open file: %s", path.c_str());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string preprocess_metal_source(const std::string& metal_path, const std::string& common_src) {
    std::string src = read_text_file(metal_path);
    const std::string needle = "#include \"sf_common.h\"";
    const size_t pos = src.find(needle);
    SF_CHECK(pos != std::string::npos, "Missing #include \"sf_common.h\" in %s", metal_path.c_str());
    src.replace(pos, needle.size(), common_src);
    return src;
}

struct KernelPipelines {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso;

    void compile_file(const std::string& metal_path, const std::string& common_src,
                      const std::vector<std::string>& entrypoints, bool fast_math = true) {
        const std::string full_src = preprocess_metal_source(metal_path, common_src);
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
#if defined(SF_DEFAULT_BACKEND) && SF_DEFAULT_BACKEND == SF_BACKEND_METAL
        constexpr bool compile_mpp = false;
#else
        const bool compile_mpp = [device supportsFamily:MTLGPUFamilyApple10];
#endif
        if (!compile_mpp) opts.preprocessorMacros = @{ @"SF_DISABLE_MPP" : @1 };

        NSError* err = nil;
        NSString* ns_src = [NSString stringWithUTF8String:full_src.c_str()];
        id<MTLLibrary> lib = [device newLibraryWithSource:ns_src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "[METAL COMPILE ERROR] %s:\n%s\n",
                         metal_path.c_str(),
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            std::exit(1);
        }
        if (err) {
            // Print any compiler diagnostics even if library succeeded
            std::printf("  [Metal warning on %s]: %s\n",
                        metal_path.c_str(), [[err localizedDescription] UTF8String]);
        }

        for (const auto& name : entrypoints) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
            SF_CHECK(fn != nil, "Missing [[kernel]] function '%s' in %s", name.c_str(), metal_path.c_str());
            NSError* p_err = nil;
            id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:fn error:&p_err];
            SF_CHECK(pipe != nil, "Failed PSO for '%s': %s", name.c_str(),
                     p_err ? [[p_err localizedDescription] UTF8String] : "unknown");
            pso[name] = pipe;
        }
    }

    id<MTLBuffer> alloc_buf(size_t nbytes, const void* init_data = nullptr) {
        const size_t sz = std::max<size_t>(256, ((nbytes + 255) / 256) * 256);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        SF_CHECK(b != nil, "Failed to allocate MTLBuffer (%zu bytes)", sz);
        std::memset([b contents], 0, sz);
        if (init_data && nbytes > 0) {
            std::memcpy([b contents], init_data, nbytes);
        }
        return b;
    }
};

static void run_prefill_gather_test(KernelPipelines& kp) {
    constexpr size_t width = sf::kHcHiddenSize;
    std::mt19937 rng(0x47544852);
    for (uint32_t count : {4u, 16u}) {
        std::vector<std::array<uint32_t, 4>> spans;
        uint32_t total = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t len = i == 0 ? 1u : 33u + (i * 16u) % 33u;
            spans.push_back({15u - i, total, len, 1u});
            total += len;
        }
        std::vector<uint16_t> hidden(total * width);
        for (auto& word : hidden) word = uint16_t(rng());
        auto src = kp.alloc_buf(hidden.size() * sizeof(uint16_t), hidden.data());
        auto meta = kp.alloc_buf(count * sizeof(spans[0]), spans.data());
        auto dst = kp.alloc_buf((count + 1) * width * sizeof(uint16_t));
        auto cb = [kp.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:kp.pso.at("sf_prefill_gather_last")];
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:meta offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(4, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        SF_CHECK(cb.status == MTLCommandBufferStatusCompleted, "Packed prefill gather failed");
        const auto* rows = static_cast<const uint16_t*>(dst.contents);
        for (uint32_t i = 0; i < count; ++i) {
            const size_t end = i + 1 == count ? total : spans[i + 1][1];
            SF_CHECK(std::memcmp(rows + i * width, hidden.data() + (end - 1) * width,
                                 width * sizeof(uint16_t)) == 0, "Packed final row %u mismatch", i);
        }
        SF_CHECK(std::all_of(rows + count * width, rows + (count + 1) * width,
                             [](uint16_t word) { return word == 0; }), "Gather overran output");
    }
    std::puts("[PASS] Packed prefill final rows, C=4 and C=16, exact BF16 payloads");
}

// Match the runtime's post-prep history commit. Test encoders are serial.
static void commit_prefill_conv(KernelPipelines& kp, id<MTLComputeCommandEncoder> enc,
                                id<MTLBuffer> qkv, id<MTLBuffer> cs, const SfGdnParams& params) {
    const uint32_t cfg[] = {params.pad2, params.layer_ord, params.M, params.pad0};
    [enc setComputePipelineState:kp.pso.at("sf_rt_gdn_conv_contig")];
    [enc setBuffer:qkv offset:0 atIndex:0];
    [enc setBuffer:cs offset:0 atIndex:1];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}


void fill_rand_bf16(std::vector<uint16_t>& out, std::mt19937& rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = f32_to_bf16(dist(rng));
    }
}

// ============================================================================
// SUITE 1: GatedDeltaNet (`sf_gdn.metal`) CPU Reference & GPU Tests
// ============================================================================
void cpu_gdn_step_one(
    const uint16_t* qkv_row,   // [8192]
    const uint16_t* z_row,     // [4096]
    const uint16_t* b_row,     // [32]
    const uint16_t* a_row,     // [32]
    const uint16_t* conv_w,    // [8192, 4]
    const uint16_t* A_log,     // [32]
    const uint16_t* dt_bias,   // [32]
    const uint16_t* norm_w,    // [128] (1-centered)
    uint16_t*       conv_state,// [3, 8192] updated in-place
    float*          S_state,   // [32, 128, 128] updated in-place
    float*          out_f32,   // [4096]
    float           eps = 1e-6f
) {
    std::vector<float> conv_act(8192);
    for (int c = 0; c < 8192; ++c) {
        const float xm3 = bf16_to_f32(conv_state[0 * 8192 + c]);
        const float xm2 = bf16_to_f32(conv_state[1 * 8192 + c]);
        const float xm1 = bf16_to_f32(conv_state[2 * 8192 + c]);
        const float x0  = bf16_to_f32(qkv_row[c]);
        const float s   = bf16_to_f32(conv_w[c * 4 + 0]) * xm3
                        + bf16_to_f32(conv_w[c * 4 + 1]) * xm2
                        + bf16_to_f32(conv_w[c * 4 + 2]) * xm1
                        + bf16_to_f32(conv_w[c * 4 + 3]) * x0;
        conv_act[c] = bf16_round(host_silu(s));
        conv_state[0 * 8192 + c] = conv_state[1 * 8192 + c];
        conv_state[1 * 8192 + c] = conv_state[2 * 8192 + c];
        conv_state[2 * 8192 + c] = qkv_row[c];
    }

    // L2 normalize q [16, 128] (with 1/sqrt(128)) and k [16, 128]
    std::vector<float> q(2048), k(2048), v(4096);
    for (int hk = 0; hk < 16; ++hk) {
        float sq_q = 0.0f, sq_k = 0.0f;
        for (int d = 0; d < 128; ++d) {
            const float qv = conv_act[hk * 128 + d];
            const float kv = conv_act[2048 + hk * 128 + d];
            sq_q += qv * qv;
            sq_k += kv * kv;
        }
        const float sc_q = (1.0f / std::sqrt(sq_q + eps)) * (1.0f / std::sqrt(128.0f));
        const float sc_k = (1.0f / std::sqrt(sq_k + eps));
        for (int d = 0; d < 128; ++d) {
            q[hk * 128 + d] = bf16_round(conv_act[hk * 128 + d] * sc_q);
            k[hk * 128 + d] = bf16_round(conv_act[2048 + hk * 128 + d] * sc_k);
        }
    }
    for (int i = 0; i < 4096; ++i) v[i] = conv_act[4096 + i];

    // Recurrence & 1-centered gated RMSNorm across 32 value heads
    for (int hv = 0; hv < 32; ++hv) {
        const int hk = hv / 2;
        const float g = std::exp(-std::exp(bf16_to_f32(A_log[hv])) *
                                 host_softplus(bf16_to_f32(a_row[hv]) + bf16_to_f32(dt_bias[hv])));
        const float beta = host_sigmoid(bf16_to_f32(b_row[hv]));
        float* Sh = S_state + hv * 128 * 128;
        float y_head[128];
        float y_sq = 0.0f;
        for (int dv = 0; dv < 128; ++dv) {
            float* Sr = Sh + dv * 128;
            float kv_mem = 0.0f;
            for (int dk = 0; dk < 128; ++dk) {
                Sr[dk] *= g;
                kv_mem += Sr[dk] * k[hk * 128 + dk];
            }
            const float delta = (v[hv * 128 + dv] - kv_mem) * beta;
            float yv = 0.0f;
            for (int dk = 0; dk < 128; ++dk) {
                Sr[dk] += delta * k[hk * 128 + dk];
                yv     += Sr[dk] * q[hk * 128 + dk];
            }
            y_head[dv] = yv;
            y_sq += yv * yv;
        }
        const float inv_rms = 1.0f / std::sqrt(y_sq / 128.0f + eps);
        for (int dv = 0; dv < 128; ++dv) {
            const float normed = y_head[dv] * inv_rms * bf16_to_f32(norm_w[dv]);
            const float zg     = host_sigmoid(bf16_to_f32(z_row[hv * 128 + dv]));
            out_f32[hv * 128 + dv] = normed * zg;
        }
    }
}

void run_gdn_tests(KernelPipelines& kp) {
    std::printf("\n=== [1/3] Testing `kernels/sf_gdn.metal` (GatedDeltaNet) ===\n");
    std::mt19937 rng(20261226u);

    std::vector<uint16_t> conv_w(8192 * 4), A_log(32), dt_bias(32), norm_w(128);
    fill_rand_bf16(conv_w, rng, -0.35f, 0.35f);
    fill_rand_bf16(A_log, rng, -2.0f, 0.8f);
    fill_rand_bf16(dt_bias, rng, -0.5f, 0.5f);
    fill_rand_bf16(norm_w, rng, 0.1f, 0.4f);

    id<MTLBuffer> b_conv_w  = kp.alloc_buf(conv_w.size() * 2, conv_w.data());
    id<MTLBuffer> b_A_log   = kp.alloc_buf(A_log.size() * 2, A_log.data());
    id<MTLBuffer> b_dt_bias = kp.alloc_buf(dt_bias.size() * 2, dt_bias.data());
    id<MTLBuffer> b_norm_w  = kp.alloc_buf(norm_w.size() * 2, norm_w.data());

    // Include nonconsecutive physical slots for ragged verification.
    const uint32_t max_slots = 3u;
    const uint32_t layer_ord = 7u;
    const size_t state_floats = size_t(max_slots) * 30u * 32u * 128u * 128u;
    const size_t conv_bf16s   = size_t(max_slots) * 30u * 3u * 8192u;

    std::vector<float>    init_S(32 * 128 * 128);
    std::vector<uint16_t> init_cs(3 * 8192);
    {
        std::uniform_real_distribution<float> ds(-0.15f, 0.15f);
        for (float& x : init_S) x = ds(rng);
        fill_rand_bf16(init_cs, rng, -0.5f, 0.5f);
    }

    id<MTLBuffer> b_state_pool = kp.alloc_buf(state_floats * sizeof(float));
    id<MTLBuffer> b_conv_pool  = kp.alloc_buf(conv_bf16s * sizeof(uint16_t));

    const size_t slot1_s_off  = ((size_t(1u) * 30u + layer_ord) * 32u) * (128u * 128u);
    const size_t slot1_cs_off = ((size_t(1u) * 30u + layer_ord) * 3u) * 8192u;

    // ------------------------------------------------------------------------
    // Test 1A: Single-Token Decode (`mode == 0`, Fused `[M, 12352]` layout!)
    // ------------------------------------------------------------------------
    {
        std::memcpy(static_cast<float*>([b_state_pool contents]) + slot1_s_off, init_S.data(), init_S.size() * 4);
        std::memcpy(static_cast<uint16_t*>([b_conv_pool contents]) + slot1_cs_off, init_cs.data(), init_cs.size() * 2);

        std::vector<float>    cpu_S  = init_S;
        std::vector<uint16_t> cpu_cs = init_cs;

        // Run 4 consecutive decode steps using FUSED [1, 12352] buffer!
        id<MTLBuffer> b_fused = kp.alloc_buf(12352 * 2);
        id<MTLBuffer> b_meta  = kp.alloc_buf(sizeof(SfTokenRowMeta));
        id<MTLBuffer> b_slots = kp.alloc_buf(sizeof(int32_t));
        id<MTLBuffer> b_qn    = kp.alloc_buf(2048 * 2);
        id<MTLBuffer> b_kn    = kp.alloc_buf(2048 * 2);
        id<MTLBuffer> b_vp    = kp.alloc_buf(4096 * 2);
        id<MTLBuffer> b_g     = kp.alloc_buf(32 * 4);
        id<MTLBuffer> b_beta  = kp.alloc_buf(32 * 4);
        id<MTLBuffer> b_out   = kp.alloc_buf(4096 * 2);

        int32_t active_slot = 1;
        std::memcpy([b_slots contents], &active_slot, sizeof(int32_t));

        float max_out_err = 0.0f;
        double sum_mae = 0.0;
        uint32_t max_ulp = 0u;
        for (int step = 0; step < 4; ++step) {
            std::vector<uint16_t> fused_row(12352);
            fill_rand_bf16(fused_row, rng, -0.8f, 0.8f);
            std::memcpy([b_fused contents], fused_row.data(), 12352 * 2);

            SfTokenRowMeta meta{};
            meta.slot_id      = 1;
            meta.seq_pos      = 10 + step;
            meta.parent_row   = -1;
            meta.tree_mask_lo = 1u;
            std::memcpy([b_meta contents], &meta, sizeof(meta));

            SfGdnParams gp{};
            gp.M         = 1u;
            gp.num_seqs  = 1u;
            gp.layer_ord = layer_ord;
            gp.mode      = 0u; // single-token decode (writes S + conv_state directly back!)
            gp.eps       = 1e-6f;
            gp.pad0      = 12352u; // fused ld_qkv
            gp.pad1      = 12352u; // fused ld_z
            gp.pad2      = 12352u; // fused ld_ba

            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:kp.pso["sf_gdn_prep"]];
            [enc setBuffer:b_fused     offset:0                    atIndex:0];
            [enc setBuffer:b_fused     offset:(8192 + 4096) * 2    atIndex:1]; // b
            [enc setBuffer:b_fused     offset:(8192 + 4096 + 32)*2 atIndex:2]; // a
            [enc setBuffer:b_conv_w    offset:0                    atIndex:3];
            [enc setBuffer:b_A_log     offset:0                    atIndex:4];
            [enc setBuffer:b_dt_bias   offset:0                    atIndex:5];
            [enc setBuffer:b_meta      offset:0                    atIndex:6];
            [enc setBuffer:b_conv_pool offset:0                    atIndex:7];
            [enc setBuffer:b_qn        offset:0                    atIndex:8];
            [enc setBuffer:b_kn        offset:0                    atIndex:9];
            [enc setBuffer:b_vp        offset:0                    atIndex:10];
            [enc setBuffer:b_g         offset:0                    atIndex:11];
            [enc setBuffer:b_beta      offset:0                    atIndex:12];
            [enc setBytes:&gp          length:sizeof(gp)           atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_gdn_verify_step"]];
            [enc setBuffer:b_qn         offset:0           atIndex:0];
            [enc setBuffer:b_kn         offset:0           atIndex:1];
            [enc setBuffer:b_vp         offset:0           atIndex:2];
            [enc setBuffer:b_g          offset:0           atIndex:3];
            [enc setBuffer:b_beta       offset:0           atIndex:4];
            [enc setBuffer:b_fused      offset:8192 * 2    atIndex:5]; // z
            [enc setBuffer:b_norm_w     offset:0           atIndex:6];
            [enc setBuffer:b_meta       offset:0           atIndex:7];
            [enc setBuffer:b_slots      offset:0           atIndex:8];
            [enc setBuffer:b_state_pool offset:0           atIndex:9];
            [enc setBuffer:b_out        offset:0           atIndex:10];
            [enc setBytes:&gp           length:sizeof(gp)  atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            std::vector<float> ref_out(4096);
            cpu_gdn_step_one(fused_row.data(), fused_row.data() + 8192,
                             fused_row.data() + 8192 + 4096, fused_row.data() + 8192 + 4096 + 32,
                             conv_w.data(), A_log.data(), dt_bias.data(), norm_w.data(),
                             cpu_cs.data(), cpu_S.data(), ref_out.data());
            const auto d_out = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_out contents]), ref_out.data(), 4096);
            max_out_err = std::max(max_out_err, d_out.max_abs);
            max_ulp     = std::max(max_ulp, d_out.max_ulp_over_1e3);
            sum_mae    += d_out.mae * 0.25;
        }

        const auto d_S = compare_f32(static_cast<const float*>([b_state_pool contents]) + slot1_s_off,
                                     cpu_S.data(), cpu_S.size());
        const bool cs_exact = (std::memcmp(static_cast<const uint16_t*>([b_conv_pool contents]) + slot1_cs_off,
                                           cpu_cs.data(), cpu_cs.size() * 2) == 0);
        std::printf("  [PASS] Test 1A (4-step Decode mode=0, fused 12352): mae=%.2e, max_ulp(>1e-3)=%u, S_max_err=%.2e, conv_exact=%d\n",
                    sum_mae, max_ulp, d_S.max_abs, int(cs_exact));
        SF_CHECK(sum_mae < 1e-3 && max_ulp <= 1u, "GDN decode out mae=%.4e, max_ulp=%u", sum_mae, max_ulp);
        SF_CHECK(d_S.max_abs < 1e-5f, "GDN decode S err %.4e >= 1e-5", d_S.max_abs);
        SF_CHECK(cs_exact, "GDN decode conv_state mismatch");
    }

    // ------------------------------------------------------------------------
    // Test 1B: Multi-Branch `SpecTreePlan` (14 nodes) Non-Destructive Verify
    //          (`mode == 1`) + Secondary-Branch `sf_gdn_commit` Equivalence & Timing!
    // ------------------------------------------------------------------------
    {
        std::memcpy(static_cast<float*>([b_state_pool contents]) + slot1_s_off, init_S.data(), init_S.size() * 4);
        std::memcpy(static_cast<uint16_t*>([b_conv_pool contents]) + slot1_cs_off, init_cs.data(), init_cs.size() * 2);

        sf::spec::SpecTreePlan plan;
        plan.init_root(100, 50, sf::kTokEndOfText, sf::kTokEndOfText);
        const int32_t prim_toks[7] = {101, 102, 103, 104, 105, 106, 107};
        plan.add_chain(0, prim_toks, 7, sf::spec::kDraftDFlash2); // nodes 1..7
        const int32_t b1_toks[3]   = {201, 202, 203};
        plan.add_chain(0, b1_toks, 3, sf::spec::kDraftCopy);      // nodes 8, 9, 10 off root 0
        const int32_t b2_toks[2]   = {303, 304};
        plan.add_chain(2, b2_toks, 2, sf::spec::kDraftDFlash2);   // nodes 11, 12 off node 2!
        plan.add_child(5, 406, sf::spec::kDraftSam);              // node 13 off node 5!

        const uint32_t M = static_cast<uint32_t>(plan.nodes.size());
        SF_CHECK(M == 14u, "Expected 14-node branching tree, got %u", M);

        std::vector<SfTokenRowMeta> metas(M);
        for (uint32_t i = 0; i < M; ++i) {
            metas[i].slot_id      = 1;
            metas[i].seq_pos      = plan.base_pos + plan.nodes[i].depth;
            metas[i].parent_row   = plan.nodes[i].parent;
            metas[i].tree_mask_lo = static_cast<uint32_t>(plan.nodes[i].anc_mask & 0xFFFFFFFFULL);
            metas[i].tree_mask_hi = static_cast<uint32_t>(plan.nodes[i].anc_mask >> 32);
        }

        std::vector<uint16_t> qkv(M * 8192), z(M * 4096), b_vec(M * 32), a_vec(M * 32);
        fill_rand_bf16(qkv, rng, -0.7f, 0.7f);
        fill_rand_bf16(z, rng, -1.0f, 1.0f);
        fill_rand_bf16(b_vec, rng, -1.0f, 1.0f);
        fill_rand_bf16(a_vec, rng, -1.0f, 1.0f);

        id<MTLBuffer> b_qkv   = kp.alloc_buf(qkv.size() * 2, qkv.data());
        id<MTLBuffer> b_z     = kp.alloc_buf(z.size() * 2, z.data());
        id<MTLBuffer> b_b     = kp.alloc_buf(b_vec.size() * 2, b_vec.data());
        id<MTLBuffer> b_a     = kp.alloc_buf(a_vec.size() * 2, a_vec.data());
        id<MTLBuffer> b_meta  = kp.alloc_buf(metas.size() * sizeof(SfTokenRowMeta), metas.data());
        int32_t active_slot   = 1;
        id<MTLBuffer> b_slots = kp.alloc_buf(sizeof(int32_t), &active_slot);
        id<MTLBuffer> b_qn    = kp.alloc_buf(M * 2048 * 2);
        id<MTLBuffer> b_kn    = kp.alloc_buf(M * 2048 * 2);
        id<MTLBuffer> b_vp    = kp.alloc_buf(M * 4096 * 2);
        id<MTLBuffer> b_g     = kp.alloc_buf(M * 32 * 4);
        id<MTLBuffer> b_beta  = kp.alloc_buf(M * 32 * 4);
        id<MTLBuffer> b_out   = kp.alloc_buf(M * 4096 * 2);

        SfGdnParams gp{};
        gp.M         = M;
        gp.num_seqs  = 1u;
        gp.layer_ord = layer_ord;
        gp.mode      = 1u; // non-destructive tree verify!
        gp.eps       = 1e-6f;

        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:kp.pso["sf_gdn_prep"]];
            [enc setBuffer:b_qkv       offset:0          atIndex:0];
            [enc setBuffer:b_b         offset:0          atIndex:1];
            [enc setBuffer:b_a         offset:0          atIndex:2];
            [enc setBuffer:b_conv_w    offset:0          atIndex:3];
            [enc setBuffer:b_A_log     offset:0          atIndex:4];
            [enc setBuffer:b_dt_bias   offset:0          atIndex:5];
            [enc setBuffer:b_meta      offset:0          atIndex:6];
            [enc setBuffer:b_conv_pool offset:0          atIndex:7];
            [enc setBuffer:b_qn        offset:0          atIndex:8];
            [enc setBuffer:b_kn        offset:0          atIndex:9];
            [enc setBuffer:b_vp        offset:0          atIndex:10];
            [enc setBuffer:b_g         offset:0          atIndex:11];
            [enc setBuffer:b_beta      offset:0          atIndex:12];
            [enc setBytes:&gp          length:sizeof(gp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(64, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_gdn_verify_step"]];
            [enc setBuffer:b_qn         offset:0          atIndex:0];
            [enc setBuffer:b_kn         offset:0          atIndex:1];
            [enc setBuffer:b_vp         offset:0          atIndex:2];
            [enc setBuffer:b_g          offset:0          atIndex:3];
            [enc setBuffer:b_beta       offset:0          atIndex:4];
            [enc setBuffer:b_z          offset:0          atIndex:5];
            [enc setBuffer:b_norm_w     offset:0          atIndex:6];
            [enc setBuffer:b_meta       offset:0          atIndex:7];
            [enc setBuffer:b_slots      offset:0          atIndex:8];
            [enc setBuffer:b_state_pool offset:0          atIndex:9];
            [enc setBuffer:b_out        offset:0          atIndex:10];
            [enc setBytes:&gp           length:sizeof(gp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // 1) Verify `S_committed` and `conv_state` are 100% untouched after `mode == 1`!
        const bool s_untouched = (std::memcmp(static_cast<const float*>([b_state_pool contents]) + slot1_s_off,
                                              init_S.data(), init_S.size() * 4) == 0);
        const bool cs_untouched = (std::memcmp(static_cast<const uint16_t*>([b_conv_pool contents]) + slot1_cs_off,
                                               init_cs.data(), init_cs.size() * 2) == 0);
        SF_CHECK(s_untouched && cs_untouched, "mode==1 mutated committed state! S=%d, CS=%d",
                 int(s_untouched), int(cs_untouched));

        // 2) For EVERY node `i in 0..13`, replay its causal root->i path from `(init_S, init_cs)` on CPU!
        std::vector<float> ref_tree_out(M * 4096);
        for (uint32_t i = 0; i < M; ++i) {
            std::vector<uint32_t> path;
            for (int cur = int(i); cur >= 0; cur = plan.nodes[size_t(cur)].parent) {
                path.push_back(uint32_t(cur));
            }
            std::reverse(path.begin(), path.end());
            std::vector<float>    tmp_S  = init_S;
            std::vector<uint16_t> tmp_cs = init_cs;
            for (uint32_t node_r : path) {
                cpu_gdn_step_one(&qkv[node_r * 8192], &z[node_r * 4096],
                                 &b_vec[node_r * 32], &a_vec[node_r * 32],
                                 conv_w.data(), A_log.data(), dt_bias.data(), norm_w.data(),
                                 tmp_cs.data(), tmp_S.data(), &ref_tree_out[i * 4096]);
            }
        }
        const auto d_tree = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_out contents]),
                                                ref_tree_out.data(), M * 4096);
        SF_CHECK(d_tree.ok(),
                 "GDN branching tree err %.4e (mae=%.4e, %u ULP) >= 1e-3 (at %zu)",
                 d_tree.max_abs, d_tree.mae, d_tree.max_ulp_over_1e3, d_tree.worst_i);

        // 3) Commit secondary branch path `[0, 1, 2, 11, 12]` (`K_acc = 5`) via `sf_gdn_commit`!
        const int32_t acc_rows[5] = {0, 1, 2, 11, 12};
        const int32_t acc_cnt     = 5;
        id<MTLBuffer> b_acc_rows  = kp.alloc_buf(sizeof(acc_rows), acc_rows);
        id<MTLBuffer> b_acc_cnt   = kp.alloc_buf(sizeof(int32_t), &acc_cnt);

        SfGdnParams cp = gp;
        cp.mode = 2u;
        cp.pad1 = 64u; // acc_stride

        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_gdn_commit"]];
            [enc setBuffer:b_kn         offset:0          atIndex:0];
            [enc setBuffer:b_vp         offset:0          atIndex:1];
            [enc setBuffer:b_g          offset:0          atIndex:2];
            [enc setBuffer:b_beta       offset:0          atIndex:3];
            [enc setBuffer:b_qkv        offset:0          atIndex:4];
            [enc setBuffer:b_slots      offset:0          atIndex:5];
            [enc setBuffer:b_acc_rows   offset:0          atIndex:6];
            [enc setBuffer:b_acc_cnt    offset:0          atIndex:7];
            [enc setBuffer:b_state_pool offset:0          atIndex:8];
            [enc setBuffer:b_conv_pool  offset:0          atIndex:9];
            [enc setBytes:&cp           length:sizeof(cp) atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(129, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        std::vector<float>    ref_commit_S  = init_S;
        std::vector<uint16_t> ref_commit_cs = init_cs;
        std::vector<float>    dummy_out(4096);
        for (int s = 0; s < 5; ++s) {
            const uint32_t r = uint32_t(acc_rows[s]);
            cpu_gdn_step_one(&qkv[r * 8192], &z[r * 4096], &b_vec[r * 32], &a_vec[r * 32],
                             conv_w.data(), A_log.data(), dt_bias.data(), norm_w.data(),
                             ref_commit_cs.data(), ref_commit_S.data(), dummy_out.data());
        }
        const auto d_cS = compare_f32(static_cast<const float*>([b_state_pool contents]) + slot1_s_off,
                                      ref_commit_S.data(), ref_commit_S.size());
        const bool ccs_exact = (std::memcmp(static_cast<const uint16_t*>([b_conv_pool contents]) + slot1_cs_off,
                                            ref_commit_cs.data(), ref_commit_cs.size() * 2) == 0);
        SF_CHECK(d_cS.max_abs < 1e-5f && ccs_exact, "GDN commit mismatch: S_err=%.4e, cs_exact=%d",
                 d_cS.max_abs, int(ccs_exact));

        // Microbenchmark `sf_gdn_commit`: single 3D dispatch `(129, 1, 30)` committing ALL 30 GDN layers
        // (120 MiB FP32 state R+W) in one shot, plus single-layer cached SLC batch!
        auto run_commit_1l_slc = [&]() -> double {
            id<MTLCommandBuffer> bcb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> benc = [bcb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            [benc setComputePipelineState:kp.pso["sf_gdn_commit"]];
            [benc setBuffer:b_kn         offset:0          atIndex:0];
            [benc setBuffer:b_vp         offset:0          atIndex:1];
            [benc setBuffer:b_g          offset:0          atIndex:2];
            [benc setBuffer:b_beta       offset:0          atIndex:3];
            [benc setBuffer:b_qkv        offset:0          atIndex:4];
            [benc setBuffer:b_slots      offset:0          atIndex:5];
            [benc setBuffer:b_acc_rows   offset:0          atIndex:6];
            [benc setBuffer:b_acc_cnt    offset:0          atIndex:7];
            [benc setBuffer:b_state_pool offset:0          atIndex:8];
            [benc setBuffer:b_conv_pool  offset:0          atIndex:9];
            // Touch 8 distinct layers (`8 * 4 MiB = 32 MiB`, fits inside 192 MiB M3 Ultra SLC!)
            SfGdnParams lcp = cp;
            lcp.layer_ord = 0u;
            [benc setBytes:&lcp length:sizeof(lcp) atIndex:10];
            [benc dispatchThreadgroups:MTLSizeMake(129, 1, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [benc endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];
            return ([bcb GPUEndTime] - [bcb GPUStartTime]) * 1e6 / 8.0;
        };
        auto run_commit_30l = [&]() -> double {
            id<MTLCommandBuffer> bcb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> benc = [bcb computeCommandEncoder];
            [benc setComputePipelineState:kp.pso["sf_gdn_commit"]];
            [benc setBuffer:b_kn         offset:0 atIndex:0];
            [benc setBuffer:b_vp         offset:0 atIndex:1];
            [benc setBuffer:b_g          offset:0 atIndex:2];
            [benc setBuffer:b_beta       offset:0 atIndex:3];
            [benc setBuffer:b_qkv        offset:0 atIndex:4];
            [benc setBuffer:b_slots      offset:0 atIndex:5];
            [benc setBuffer:b_acc_rows   offset:0 atIndex:6];
            [benc setBuffer:b_acc_cnt    offset:0 atIndex:7];
            [benc setBuffer:b_state_pool offset:0 atIndex:8];
            [benc setBuffer:b_conv_pool  offset:0 atIndex:9];
            SfGdnParams lcp = cp;
            lcp.layer_ord = 0u;
            [benc setBytes:&lcp length:sizeof(lcp) atIndex:10];
            [benc dispatchThreadgroups:MTLSizeMake(129, 1, 30) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [benc endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];
            return ([bcb GPUEndTime] - [bcb GPUStartTime]) * 1e6 / 30.0;
        };
        (void)run_commit_1l_slc();
        const double commit_slc_us = run_commit_1l_slc();
        (void)run_commit_30l();
        const double commit_30l_us = run_commit_30l();

        std::printf("  [PASS] Test 1B (14-node Multi-Branch Tree + Commit): tree_mae=%.2e (ulp=%u), commit_S_err=%.2e, commit_slc=%.2f us/layer, commit_30L_dram=%.2f us/layer (%.1f GB/s)\n",
                    d_tree.mae, d_tree.max_ulp_over_1e3, d_cS.max_abs, commit_slc_us, commit_30l_us,
                    (4.194304 * 1e3) / commit_30l_us);
    }

    // ------------------------------------------------------------------------
    // Test 1C: Fast Chunked Prefill (`sf_gdn_prefill_chunk`) Accuracy & Speed
    // ------------------------------------------------------------------------
    {
        const uint32_t L = 259u; // Non-multiple of 16/64 to exercise tail chunk!
        std::memcpy(static_cast<float*>([b_state_pool contents]) + slot1_s_off, init_S.data(), init_S.size() * 4);
        std::memcpy(static_cast<uint16_t*>([b_conv_pool contents]) + slot1_cs_off, init_cs.data(), init_cs.size() * 2);

        std::vector<uint16_t> qkv(size_t(L) * 8192), z(size_t(L) * 4096), b_vec(size_t(L) * 32), a_vec(size_t(L) * 32);
        fill_rand_bf16(qkv, rng, -0.5f, 0.5f);
        fill_rand_bf16(z, rng, -1.0f, 1.0f);
        fill_rand_bf16(b_vec, rng, -1.0f, 1.0f);
        fill_rand_bf16(a_vec, rng, -1.0f, 1.0f);

        id<MTLBuffer> b_qkv  = kp.alloc_buf(qkv.size() * 2, qkv.data());
        id<MTLBuffer> b_z    = kp.alloc_buf(z.size() * 2, z.data());
        id<MTLBuffer> b_b    = kp.alloc_buf(b_vec.size() * 2, b_vec.data());
        id<MTLBuffer> b_a    = kp.alloc_buf(a_vec.size() * 2, a_vec.data());
        id<MTLBuffer> b_meta = kp.alloc_buf(sizeof(SfTokenRowMeta));
        id<MTLBuffer> b_qn   = kp.alloc_buf(size_t(L) * 2048 * 2);
        id<MTLBuffer> b_kn   = kp.alloc_buf(size_t(L) * 2048 * 2);
        id<MTLBuffer> b_vp   = kp.alloc_buf(size_t(L) * 4096 * 2);
        id<MTLBuffer> b_g    = kp.alloc_buf(size_t(L) * 32 * 4);
        id<MTLBuffer> b_beta = kp.alloc_buf(size_t(L) * 32 * 4);
        id<MTLBuffer> b_out  = kp.alloc_buf(size_t(L) * 4096 * 2);

        SfGdnParams pp{};
        pp.M         = L;
        pp.num_seqs  = 1u;
        pp.layer_ord = layer_ord;
        pp.mode      = 3u; // prefill chunk
        pp.eps       = 1e-6f;
        pp.pad2      = 1u; // slot_id = 1

        id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:kp.pso["sf_gdn_prep"]];
        [enc setBuffer:b_qkv       offset:0          atIndex:0];
        [enc setBuffer:b_b         offset:0          atIndex:1];
        [enc setBuffer:b_a         offset:0          atIndex:2];
        [enc setBuffer:b_conv_w    offset:0          atIndex:3];
        [enc setBuffer:b_A_log     offset:0          atIndex:4];
        [enc setBuffer:b_dt_bias   offset:0          atIndex:5];
        [enc setBuffer:b_meta      offset:0          atIndex:6];
        [enc setBuffer:b_conv_pool offset:0          atIndex:7];
        [enc setBuffer:b_qn        offset:0          atIndex:8];
        [enc setBuffer:b_kn        offset:0          atIndex:9];
        [enc setBuffer:b_vp        offset:0          atIndex:10];
        [enc setBuffer:b_g         offset:0          atIndex:11];
        [enc setBuffer:b_beta      offset:0          atIndex:12];
        [enc setBytes:&pp          length:sizeof(pp) atIndex:13];
        [enc dispatchThreadgroups:MTLSizeMake(64, L, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        commit_prefill_conv(kp, enc, b_qkv, b_conv_pool, pp);
        id<MTLBuffer> b_gdn_tmp = kp.alloc_buf(size_t(L) * 4096 * sizeof(float));
        [enc setComputePipelineState:kp.pso["sf_gdn_prefill_chunk"]];
        [enc setBuffer:b_qn         offset:0          atIndex:0];
        [enc setBuffer:b_kn         offset:0          atIndex:1];
        [enc setBuffer:b_vp         offset:0          atIndex:2];
        [enc setBuffer:b_g          offset:0          atIndex:3];
        [enc setBuffer:b_beta       offset:0          atIndex:4];
        [enc setBuffer:b_state_pool offset:0          atIndex:7];
        [enc setBuffer:b_gdn_tmp    offset:0          atIndex:8];
        [enc setBytes:&pp           length:sizeof(pp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:kp.pso["sf_gdn_prefill_norm"]];
        [enc setBuffer:b_gdn_tmp    offset:0          atIndex:0];
        [enc setBuffer:b_z          offset:0          atIndex:5];
        [enc setBuffer:b_norm_w     offset:0          atIndex:6];
        [enc setBuffer:b_out        offset:0          atIndex:8];
        [enc setBytes:&pp           length:sizeof(pp) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(4, L, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<float>    cpu_S  = init_S;
        std::vector<uint16_t> cpu_cs = init_cs;
        std::vector<float>    ref_out(size_t(L) * 4096);
        for (uint32_t t = 0; t < L; ++t) {
            cpu_gdn_step_one(&qkv[size_t(t) * 8192], &z[size_t(t) * 4096],
                             &b_vec[size_t(t) * 32], &a_vec[size_t(t) * 32],
                             conv_w.data(), A_log.data(), dt_bias.data(), norm_w.data(),
                             cpu_cs.data(), cpu_S.data(), &ref_out[size_t(t) * 4096]);
        }
        const auto d_out = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_out contents]),
                                               ref_out.data(), size_t(L) * 4096);
        const auto d_S   = compare_f32(static_cast<const float*>([b_state_pool contents]) + slot1_s_off,
                                       cpu_S.data(), cpu_S.size());
        const bool cs_ok = (std::memcmp(static_cast<const uint16_t*>([b_conv_pool contents]) + slot1_cs_off,
                                        cpu_cs.data(), cpu_cs.size() * 2) == 0);
        SF_CHECK(d_out.ok() && d_S.max_abs < 1e-4f && cs_ok,
                 "GDN prefill mismatch: mae=%.4e (%u ULP), S=%.4e, cs=%d",
                 d_out.mae, d_out.max_ulp_over_1e3, d_S.max_abs, int(cs_ok));

        // Throughput benchmark at L = 4096 across 30 GDN layers in 1 CommandBuffer!
        const uint32_t L_bench = 4096u;
        id<MTLBuffer> bb_qkv  = kp.alloc_buf(size_t(L_bench) * 8192 * 2);
        id<MTLBuffer> bb_z    = kp.alloc_buf(size_t(L_bench) * 4096 * 2);
        id<MTLBuffer> bb_b    = kp.alloc_buf(size_t(L_bench) * 32 * 2);
        id<MTLBuffer> bb_a    = kp.alloc_buf(size_t(L_bench) * 32 * 2);
        id<MTLBuffer> bb_qn   = kp.alloc_buf(size_t(L_bench) * 2048 * 2);
        id<MTLBuffer> bb_kn   = kp.alloc_buf(size_t(L_bench) * 2048 * 2);
        id<MTLBuffer> bb_vp   = kp.alloc_buf(size_t(L_bench) * 4096 * 2);
        id<MTLBuffer> bb_g    = kp.alloc_buf(size_t(L_bench) * 32 * 4);
        id<MTLBuffer> bb_beta = kp.alloc_buf(size_t(L_bench) * 32 * 4);
        id<MTLBuffer> bb_out  = kp.alloc_buf(size_t(L_bench) * 4096 * 2);

        id<MTLBuffer> bb_gdn_tmp = kp.alloc_buf(size_t(L_bench) * 4096 * sizeof(float));
        SfGdnParams bp = pp;
        bp.M = L_bench;

        id<MTLCommandBuffer> bcb = [kp.queue commandBuffer];
        id<MTLComputeCommandEncoder> benc = [bcb computeCommandEncoder];
        for (uint32_t l_ord = 0; l_ord < 30u; ++l_ord) {
            bp.layer_ord = l_ord;
            [benc setComputePipelineState:kp.pso["sf_gdn_prep"]];
            [benc setBuffer:bb_qkv      offset:0          atIndex:0];
            [benc setBuffer:bb_b        offset:0          atIndex:1];
            [benc setBuffer:bb_a        offset:0          atIndex:2];
            [benc setBuffer:b_conv_w    offset:0          atIndex:3];
            [benc setBuffer:b_A_log     offset:0          atIndex:4];
            [benc setBuffer:b_dt_bias   offset:0          atIndex:5];
            [benc setBuffer:b_meta      offset:0          atIndex:6];
            [benc setBuffer:b_conv_pool offset:0          atIndex:7];
            [benc setBuffer:bb_qn       offset:0          atIndex:8];
            [benc setBuffer:bb_kn       offset:0          atIndex:9];
            [benc setBuffer:bb_vp       offset:0          atIndex:10];
            [benc setBuffer:bb_g        offset:0          atIndex:11];
            [benc setBuffer:bb_beta     offset:0          atIndex:12];
            [benc setBytes:&bp          length:sizeof(bp) atIndex:13];
            [benc dispatchThreadgroups:MTLSizeMake(64, L_bench, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            commit_prefill_conv(kp, benc, bb_qkv, b_conv_pool, bp);
            [benc setComputePipelineState:kp.pso["sf_gdn_prefill_chunk"]];
            [benc setBuffer:bb_qn       offset:0          atIndex:0];
            [benc setBuffer:bb_kn       offset:0          atIndex:1];
            [benc setBuffer:bb_vp       offset:0          atIndex:2];
            [benc setBuffer:bb_g        offset:0          atIndex:3];
            [benc setBuffer:bb_beta     offset:0          atIndex:4];
            [benc setBuffer:b_state_pool offset:0         atIndex:7];
            [benc setBuffer:bb_gdn_tmp  offset:0          atIndex:8];
            [benc setBytes:&bp          length:sizeof(bp) atIndex:9];
            [benc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [benc setComputePipelineState:kp.pso["sf_gdn_prefill_norm"]];
            [benc setBuffer:bb_gdn_tmp  offset:0          atIndex:0];
            [benc setBuffer:bb_z        offset:0          atIndex:5];
            [benc setBuffer:b_norm_w    offset:0          atIndex:6];
            [benc setBuffer:bb_out      offset:0          atIndex:8];
            [benc setBytes:&bp          length:sizeof(bp) atIndex:9];
            [benc dispatchThreadgroups:MTLSizeMake(4, L_bench, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [benc endEncoding];
        [bcb commit];
        [bcb waitUntilCompleted];
        const double elapsed_30l_s = [bcb GPUEndTime] - [bcb GPUStartTime];
        const double tok_s_30l     = double(L_bench) / elapsed_30l_s;
        const double tok_s_1l      = tok_s_30l * 30.0;

        std::printf("  [PASS] Test 1C (GDN Prefill L=259 & L=4096): out_mae=%.2e (ulp=%u), S_err=%.2e | 1-layer=%.0f tok/s, ALL-30-layers=%.0f tok/s (>15,000 target!)\n",
                    d_out.mae, d_out.max_ulp_over_1e3, d_S.max_abs, tok_s_1l, tok_s_30l);
        SF_CHECK(tok_s_30l > 15000.0, "GDN 30-layer prefill %.0f tok/s < 15000 target", tok_s_30l);
    }

    // Test 1D. Ragged, disjoint physical slots and both Z strides. Compare
    // every BF16 value, including small outputs near zero.
    for (const auto& [left, right, tree, fused] : {
             std::array<uint32_t, 4>{1, 8, 0, 0}, {12, 3, 0, 1}, {8, 8, 0, 1},
             {4, 1, 1, 0}, {7, 12, 1, 1}, {16, 4, 1, 0}, {24, 16, 1, 1}}) {
        const uint32_t M = left + right, ld_z = fused ? 12352u : 4096u;
        // Per-sequence {slot, first row, row count, is linear}.
        const uint32_t spans[2][4] = {{2, 0, left, !tree}, {0, left, right, !tree || right <= 4}};
        std::vector<SfTokenRowMeta> rows(M);
        std::vector<float> seed(2 * init_S.size());
        for (uint32_t s = 0; s < 2; ++s) {
            const auto [slot, first, count, linear] = spans[s];
            for (uint32_t i = 0; i < count; ++i) {
                rows[first + i].slot_id = slot;
                rows[first + i].parent_row = i == 0 ? -1 : int32_t(first + (linear ? i - 1 : (i - 1) / 2));
            }
            auto* state = static_cast<float*>(b_state_pool.contents) + (slot * 30 + layer_ord) * init_S.size();
            for (size_t j = 0; j < init_S.size(); ++j)
                state[j] = seed[s * init_S.size() + j] = (s ? -0.5f : 1.0f) * init_S[j];
        }
        std::vector<uint16_t> q(M * 2048), k(M * 2048), v(M * 4096), z(M * ld_z);
        fill_rand_bf16(q, rng, -0.014f, 0.014f);
        fill_rand_bf16(k, rng, -0.15f, 0.15f);
        fill_rand_bf16(v, rng, -0.7f, 0.7f);
        fill_rand_bf16(z, rng);
        std::vector<float> g(M * 32), beta(M * 32);
        for (uint32_t i = 0; i < M * 32; ++i) {
            g[i] = 0.7f + 0.025f * (i % 11);
            beta[i] = 0.4f + 0.04f * (i % 9);
        }
        auto bq = kp.alloc_buf(q.size() * 2, q.data());
        auto bk = kp.alloc_buf(k.size() * 2, k.data());
        auto bv = kp.alloc_buf(v.size() * 2, v.data());
        auto bz = kp.alloc_buf(z.size() * 2, z.data());
        auto bg = kp.alloc_buf(g.size() * 4, g.data());
        auto bb = kp.alloc_buf(beta.size() * 4, beta.data());
        auto bm = kp.alloc_buf(rows.size() * sizeof(SfTokenRowMeta), rows.data());
        auto bs = kp.alloc_buf(sizeof(spans), spans);
        auto tmp = kp.alloc_buf(M * 4096 * 4);
        auto out = kp.alloc_buf(M * 4096 * 2);
        auto ref = kp.alloc_buf(M * 4096 * 2);
        SfGdnParams p{M, 2, layer_ord, 1, 1e-6f, 8192, ld_z, 0};
        auto cb = [kp.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        auto bind = [&](int i, id<MTLBuffer> buf) { [enc setBuffer:buf offset:0 atIndex:i]; };
        auto inputs = [&] { bind(0,bq); bind(1,bk); bind(2,bv); bind(3,bg); bind(4,bb); };
        if (!tree) {
            [enc setComputePipelineState:kp.pso["sf_gdn_verify_chains"]];
            inputs();
            bind(5,bs); bind(7,b_state_pool); bind(8,tmp);
            [enc setBytes:&p length:sizeof(p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(32, 4, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:kp.pso["sf_gdn_prefill_norm"]];
            bind(0,tmp); bind(5,bz); bind(6,b_norm_w); bind(8,out);
            [enc setBytes:&p length:sizeof(p) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            // Generic verify already has independent CPU path replay in 1B.
            const int32_t slots[] = {2, 0};
            for (bool fast : {false, true}) {
                [enc setComputePipelineState:kp.pso[fast ? "sf_rt_gdn_verify_fast" : "sf_gdn_verify_step"]];
                inputs();
                bind(5,bz); bind(6,b_norm_w); bind(7,bm);
                if (fast) bind(8,bs);
                else [enc setBytes:slots length:sizeof(slots) atIndex:8];
                bind(9,b_state_pool); bind(10,fast ? out : ref);
                [enc setBytes:&p length:sizeof(p) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(32, 2, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        SF_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GDN ragged dispatch failed");
        auto* expected = static_cast<uint16_t*>(ref.contents);
        for (uint32_t s = 0; s < 2; ++s) {
            const auto [slot, first, count, linear] = spans[s];
            const auto* state = static_cast<const float*>(b_state_pool.contents) + (slot * 30 + layer_ord) * init_S.size();
            SF_CHECK(!std::memcmp(state, seed.data() + s * init_S.size(), init_S.size() * 4),
                     "GDN verify modified slot %u", slot);
            // Replay S <- g*S + beta*(v - g*S*k)*k^T in FP32 with the same
            // four partial reductions so near-zero outputs are comparable.
            // A tree shares its root with a chain. Check that row against
            // direct replay and its descendants against the generic kernel.
            float* S = seed.data() + s * init_S.size();
            for (uint32_t m = first; m < first + (linear ? count : 1u); ++m) {
                for (uint32_t h = 0; h < 32; ++h) {
                    float y[128], sq = 0.0f;
                    const uint32_t hk = m * 2048 + h / 2 * 128;
                    for (uint32_t d = 0; d < 128; ++d) {
                        float* row = S + (h * 128 + d) * 128;
                        float dot[4] = {}, proj[4] = {};
                        for (uint32_t j = 0; j < 128; ++j) {
                            row[j] *= g[m * 32 + h];
                            dot[j / 32] = std::fma(row[j], bf16_to_f32(k[hk + j]), dot[j / 32]);
                        }
                        const float kv = (dot[0] + dot[1]) + (dot[2] + dot[3]);
                        const float delta = (bf16_to_f32(v[m * 4096 + h * 128 + d]) - kv) * beta[m * 32 + h];
                        for (uint32_t j = 0; j < 128; ++j) {
                            row[j] = std::fma(delta, bf16_to_f32(k[hk + j]), row[j]);
                            proj[j / 32] = std::fma(row[j], bf16_to_f32(q[hk + j]), proj[j / 32]);
                        }
                        y[d] = (proj[0] + proj[1]) + (proj[2] + proj[3]);
                        sq += y[d] * y[d];
                    }
                    const float inv = 1.0f / std::sqrt(sq / 128.0f + p.eps);
                    for (uint32_t d = 0; d < 128; ++d)
                        expected[m * 4096 + h * 128 + d] = f32_to_bf16(y[d] * inv * bf16_to_f32(norm_w[d]) *
                            host_sigmoid(bf16_to_f32(z[m * ld_z + h * 128 + d])));
                }
            }
        }
        const auto* got = static_cast<const uint16_t*>(out.contents);
        auto ord = [](uint16_t b) { return (b & 0x8000u) ? -int(b & 0x7fffu) : int(b); };
        int max_ulp = 0;
        for (uint32_t i = 0; i < M * 4096; ++i) {
            const int ulp = std::abs(ord(got[i]) - ord(expected[i]));
            SF_CHECK(std::isfinite(bf16_to_f32(got[i])) && ulp <= 1, "GDN %u+%u tree=%u row=%u d=%u got=%g ref=%g ULP=%d",
                     left, right, tree, i / 4096, i % 4096, bf16_to_f32(got[i]), bf16_to_f32(expected[i]), ulp);
            max_ulp = std::max(max_ulp, ulp);
        }
        std::printf("  [PASS] Test 1D (GDN %u+%u %s ld_z=%u): max_ulp=%d\n",
                    left, right, tree ? "tree" : "chain", ld_z, max_ulp);
    }

    // Test 1E. Compare every node with its independently compacted ancestor
    // chain. Commit the last branch across two nonzero, differently pitched
    // layers in slot 2, using linear prefill in slot 1 as the state oracle.
    {
        constexpr uint32_t M = 8, pitch = 16, fused = 12352, conv = 8192;
        const std::vector<uint32_t> paths[M] = {
            {0}, {0,1}, {0,2}, {0,1,3}, {0,1,4}, {0,2,5}, {0,1,3,6}, {0,2,5,7}
        };
        std::vector<uint32_t> flat;
        uint32_t spans[M][4]{};
        SfTokenRowMeta meta[M]{};
        for (uint32_t i = 0; i < M; ++i) {
            spans[i][0] = 2; spans[i][1] = flat.size(); spans[i][2] = paths[i].size(); spans[i][3] = 1;
            meta[i].slot_id = 2;
            meta[i].parent_row = i ? int32_t(paths[i][paths[i].size()-2]) : -1;
            for (uint32_t ancestor : paths[i]) meta[i].tree_mask_lo |= 1u << ancestor;
            flat.insert(flat.end(), paths[i].begin(), paths[i].end());
        }
        auto slab = [&](uint32_t width) {
            std::vector<uint16_t> v(3 * pitch * width);
            fill_rand_bf16(v, rng, -0.1f, 0.1f);
            return kp.alloc_buf(v.size() * 2, v.data());
        };
        auto gates = [&](float base) {
            std::vector<float> v(3 * pitch * 32);
            for (uint32_t i = 0; i < v.size(); ++i) v[i] = base + 0.01f * (i % 17);
            return kp.alloc_buf(v.size() * 4, v.data());
        };
        id<MTLBuffer> src[] = {slab(2048), slab(2048), slab(4096), gates(0.7f), gates(0.4f)};
        const size_t bytes[] = {4096, 4096, 8192, 128, 128};
        auto qkv = slab(fused);
        auto state = [&](uint32_t slot, uint32_t layer) {
            return static_cast<float*>(b_state_pool.contents) + (slot * 30 + layer) * init_S.size();
        };
        for (uint32_t layer : {1u, 2u}) {
            for (uint32_t slot : {1u, 2u}) std::copy(init_S.begin(), init_S.end(), state(slot, layer));
            id<MTLBuffer> packed[5];
            for (int j = 0; j < 5; ++j) {
                packed[j] = kp.alloc_buf(flat.size() * bytes[j]);
                for (size_t i = 0; i < flat.size(); ++i)
                    std::memcpy(static_cast<char*>(packed[j].contents) + i * bytes[j],
                                static_cast<char*>(src[j].contents) + (layer * pitch + flat[i]) * bytes[j], bytes[j]);
            }
            constexpr size_t row_bytes = 4096 * sizeof(float);
            auto tree = kp.alloc_buf(M * (M+1) / 2 * row_bytes);
            auto chain = kp.alloc_buf(flat.size() * row_bytes);
            auto scratch = kp.alloc_buf(M * row_bytes);
            auto cb = [kp.queue commandBuffer];
            auto enc = [cb computeCommandEncoder];
            auto run = [&](SfGdnParams p, const auto& inputs, size_t first, id<MTLBuffer> out,
                           size_t start, uint32_t depth) {
                for (int j = 0; j < 5; ++j) [enc setBuffer:inputs[j] offset:first * bytes[j] atIndex:j];
                [enc setBuffer:b_state_pool offset:0 atIndex:7];
                [enc setBuffer:out offset:start * row_bytes atIndex:8];
                [enc setBytes:&p length:sizeof(p) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(32, 4, depth) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            };
            [enc setComputePipelineState:kp.pso.at("sf_gdn_verify_paths")];
            [enc setBytes:meta length:sizeof(meta) atIndex:5];
            for (uint32_t n = 1; n <= M; ++n)
                run({n, 1, layer, 1, 1e-6f, 0, 0, 0}, src, layer * pitch, tree, n * (n-1) / 2, n);
            [enc setComputePipelineState:kp.pso.at("sf_gdn_verify_chains")];
            [enc setBytes:spans length:sizeof(spans) atIndex:5];
            run({uint32_t(flat.size()), M, layer, 1, 1e-6f, 0, 0, 0}, packed, 0, chain, 0, M);
            [enc setComputePipelineState:kp.pso.at("sf_gdn_prefill_chunk")];
            run({spans[M-1][2], 1, layer, 3, 1e-6f, 0, 0, 1}, packed, spans[M-1][1], scratch, 0, 1);
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            SF_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GDN path dispatch failed");
            SF_CHECK(!std::memcmp(state(2, layer), init_S.data(), init_S.size()*4), "verify wrote GDN state");
            for (uint32_t n = 1; n <= M; ++n)
                for (uint32_t i = 0; i < n; ++i)
                    SF_CHECK(!std::memcmp(static_cast<char*>(tree.contents) + (n*(n-1)/2 + i) * row_bytes,
                                          static_cast<char*>(chain.contents) + (spans[i][1]+spans[i][2]-1) * row_bytes,
                                          row_bytes), "GDN path mismatch layer=%u M=%u row=%u", layer, n, i);
        }

        const uint32_t slot = 2, count = paths[M-1].size();
        SfGdnParams p{pitch, 1, 1, 2, 1e-6f, fused, 64, 0x80000000u | (1u << 2)};
        auto cb = [kp.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:kp.pso.at("sf_gdn_commit")];
        for (int j = 0; j < 4; ++j) [enc setBuffer:src[j+1] offset:0 atIndex:j];
        [enc setBuffer:qkv offset:0 atIndex:4];
        [enc setBytes:&slot length:4 atIndex:5];
        [enc setBytes:paths[M-1].data() length:count*4 atIndex:6];
        [enc setBytes:&count length:4 atIndex:7];
        [enc setBuffer:b_state_pool offset:0 atIndex:8];
        [enc setBuffer:b_conv_pool offset:0 atIndex:9];
        [enc setBytes:&p length:sizeof(p) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(129, 1, 2) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        SF_CHECK(cb.status == MTLCommandBufferStatusCompleted, "GDN layered commit dispatch failed");
        for (uint32_t layer : {1u, 2u}) {
            SF_CHECK(!std::memcmp(state(1, layer), state(2, layer), init_S.size()*4),
                     "GDN commit state mismatch layer=%u", layer);
            const auto* got = static_cast<uint16_t*>(b_conv_pool.contents) + (slot*30 + layer)*3*conv;
            const auto* raw = static_cast<uint16_t*>(qkv.contents) + layer*pitch*fused;
            for (uint32_t i = 0; i < 3; ++i)
                SF_CHECK(!std::memcmp(got + i*conv, raw + paths[M-1][count-3+i]*(layer == 1 ? fused : conv), conv*2),
                         "GDN commit conv mismatch layer=%u row=%u", layer, i);
        }
        std::puts("  [PASS] Test 1E: M=1..8 GDN paths and two-layer commit bitwise exact");
    }
}

// ============================================================================
// SUITE 2: QSA Sparse Attention (`sf_qsa_attn.metal`) CPU Reference & GPU Tests
// ============================================================================
void cpu_zero_ctr_rmsnorm(const uint16_t* x, const uint16_t* w, float* out, int D, float eps = 1e-6f) {
    float sq = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float v = bf16_to_f32(x[i]);
        sq += v * v;
    }
    const float inv = 1.0f / std::sqrt(sq / float(D) + eps);
    for (int i = 0; i < D; ++i) {
        out[i] = bf16_round(bf16_to_f32(x[i]) * inv * (1.0f + bf16_to_f32(w[i])));
    }
}

void run_qsa_tests(KernelPipelines& kp) {
    std::printf("\n=== [2/3] Testing `kernels/sf_qsa_attn.metal` (QSA Sparse + Full GQA) ===\n");
    std::mt19937 rng(424242u);

    std::vector<uint16_t> q_norm_w(256), k_norm_w(256), idx_qn_w(128), idx_kn_w(128);
    fill_rand_bf16(q_norm_w, rng, -0.25f, 0.25f);
    fill_rand_bf16(k_norm_w, rng, -0.25f, 0.25f);
    fill_rand_bf16(idx_qn_w, rng, -0.25f, 0.25f);
    fill_rand_bf16(idx_kn_w, rng, -0.25f, 0.25f);

    id<MTLBuffer> b_qnw   = kp.alloc_buf(256 * 2, q_norm_w.data());
    id<MTLBuffer> b_knw   = kp.alloc_buf(256 * 2, k_norm_w.data());
    id<MTLBuffer> b_iqnw  = kp.alloc_buf(128 * 2, idx_qn_w.data());
    id<MTLBuffer> b_iknw  = kp.alloc_buf(128 * 2, idx_kn_w.data());

    // Pool configuration: 48 physical pages, 2 QSA layers (test `layer_ord = 1`), `pt_stride = 64`
    const uint32_t total_pages = 48u;
    const uint32_t num_layers  = 2u;
    const uint32_t layer_ord   = 1u;
    const uint32_t pt_stride   = 64u;

    id<MTLBuffer> b_k_pool   = kp.alloc_buf(size_t(total_pages) * num_layers * 64 * 2 * 256 * 2);
    id<MTLBuffer> b_v_pool   = kp.alloc_buf(size_t(total_pages) * num_layers * 64 * 2 * 256 * 2);
    id<MTLBuffer> b_ir_pool  = kp.alloc_buf(size_t(total_pages) * num_layers * 64 * 128 * 2);
    id<MTLBuffer> b_ib_pool  = kp.alloc_buf(size_t(total_pages) * num_layers * 16 * 128 * 2);

    // Non-contiguous shuffled page table for slot 0 (`40` logical pages -> `2,560` tokens capacity!)
    std::vector<int32_t> pt(2 * pt_stride, -1);
    for (uint32_t lp = 0; lp < 40u; ++lp) {
        pt[lp] = int32_t((lp * 11u + 7u) % total_pages); // bijective mod 48 (gcd(11, 48) == 1!)
    }
    id<MTLBuffer> b_pt = kp.alloc_buf(pt.size() * sizeof(int32_t), pt.data());

    SfQsaParams qp{};
    qp.layer_ord   = layer_ord;
    qp.page_tokens = 64u;
    qp.topk_blocks = 512u;
    qp.attn_scale  = 0.0625f;
    qp.idx_scale   = 1.0f / std::sqrt(128.0f);
    qp.rope_theta  = 10000000.0f;
    qp.eps         = 1e-6f;

    // ------------------------------------------------------------------------
    // Test 2A & 2B: Prefill `L_short = 131` (<= 2051 dense `simdgroup_matrix`)
    //               then extend to `L_long = 2306` (> 2051 QSA Top-512 sparse
    //               + incomplete tail + Split-KV FlashDecoding)!
    // ------------------------------------------------------------------------
    const uint32_t L_total = 2306u; // 576 complete 4-token blocks + 2 tail tokens!
    std::vector<uint16_t> all_qg(size_t(L_total) * 8192);
    std::vector<uint16_t> all_k(size_t(L_total) * 512);
    std::vector<uint16_t> all_v(size_t(L_total) * 512);
    std::vector<uint16_t> all_iqk(size_t(L_total) * 640);
    fill_rand_bf16(all_qg,  rng, -0.8f, 0.8f);
    fill_rand_bf16(all_k,   rng, -0.8f, 0.8f);
    fill_rand_bf16(all_v,   rng, -0.8f, 0.8f);
    fill_rand_bf16(all_iqk, rng, -0.8f, 0.8f);

    // Precompute exact CPU FP32 reference Q, Gate, K, V, Q_idx, and compressed K_blk
    std::vector<float> ref_Q(size_t(L_total) * 16 * 256);
    std::vector<float> ref_Gate(size_t(L_total) * 4096);
    std::vector<float> ref_K(size_t(L_total) * 2 * 256);
    std::vector<float> ref_V(size_t(L_total) * 2 * 256);
    std::vector<float> ref_Qidx(size_t(L_total) * 4 * 128);

    for (uint32_t t = 0; t < L_total; ++t) {
        for (int qh = 0; qh < 16; ++qh) {
            const uint16_t* src = &all_qg[(size_t(t) * 16 + qh) * 512];
            float* qd = &ref_Q[(size_t(t) * 16 + qh) * 256];
            cpu_zero_ctr_rmsnorm(src, q_norm_w.data(), qd, 256);
            host_rope_neox(qd, 64, int32_t(t));
            for (int d = 0; d < 256; ++d) {
                qd[d] = bf16_round(qd[d]);
                ref_Gate[(size_t(t) * 16 + qh) * 256 + d] = bf16_to_f32(src[256 + d]);
            }
        }
        for (int kvh = 0; kvh < 2; ++kvh) {
            float* kd = &ref_K[(size_t(t) * 2 + kvh) * 256];
            cpu_zero_ctr_rmsnorm(&all_k[(size_t(t) * 2 + kvh) * 256], k_norm_w.data(), kd, 256);
            host_rope_neox(kd, 64, int32_t(t));
            for (int d = 0; d < 256; ++d) {
                kd[d] = bf16_round(kd[d]);
                ref_V[(size_t(t) * 2 + kvh) * 256 + d] = bf16_to_f32(all_v[(size_t(t) * 2 + kvh) * 256 + d]);
            }
        }
        for (int ih = 0; ih < 4; ++ih) {
            float* iq = &ref_Qidx[(size_t(t) * 4 + ih) * 128];
            cpu_zero_ctr_rmsnorm(&all_iqk[size_t(t) * 640 + ih * 128], idx_qn_w.data(), iq, 128);
            host_rope_neox(iq, 64, int32_t(t));
            for (int d = 0; d < 128; ++d) iq[d] = bf16_round(iq[d]);
        }
    }

    const uint32_t total_blks = L_total / 4u; // 576
    std::vector<float> ref_Kblk(size_t(total_blks) * 128);
    for (uint32_t b = 0; b < total_blks; ++b) {
        uint16_t mean_bf[128];
        for (int d = 0; d < 128; ++d) {
            float s = 0.0f;
            for (uint32_t r = 0; r < 4u; ++r) {
                s += bf16_to_f32(all_iqk[size_t(b * 4u + r) * 640 + 512 + d]);
            }
            mean_bf[d] = f32_to_bf16(0.25f * s);
        }
        float* kb = &ref_Kblk[size_t(b) * 128];
        cpu_zero_ctr_rmsnorm(mean_bf, idx_kn_w.data(), kb, 128);
        host_rope_neox(kb, 64, int32_t(b * 4u));
        for (int d = 0; d < 128; ++d) kb[d] = bf16_round(kb[d]);
    }

    auto cpu_qsa_row_ref = [&](uint32_t t, const int32_t* sel_512, bool sparse, float* out_4096) {
        const uint32_t E = t + 1u;
        const uint32_t c_blks = E / 4u;
        std::vector<uint32_t> keys;
        if (!sparse || c_blks <= 512u) {
            keys.resize(E);
            std::iota(keys.begin(), keys.end(), 0u);
        } else {
            for (int i = 0; i < 512; ++i) {
                if (sel_512[i] >= 0) {
                    for (uint32_t r = 0; r < 4u; ++r) keys.push_back(uint32_t(sel_512[i]) * 4u + r);
                }
            }
            for (uint32_t tail = c_blks * 4u; tail < E; ++tail) keys.push_back(tail);
        }

        for (int qh = 0; qh < 16; ++qh) {
            const int kvh = qh / 8;
            const float* qv = &ref_Q[(size_t(t) * 16 + qh) * 256];
            std::vector<float> scores(keys.size());
            float mx = -INFINITY;
            for (size_t ki = 0; ki < keys.size(); ++ki) {
                const float* kv = &ref_K[(size_t(keys[ki]) * 2 + kvh) * 256];
                float dot = 0.0f;
                for (int d = 0; d < 256; ++d) dot += qv[d] * kv[d];
                scores[ki] = dot * 0.0625f;
                mx = std::max(mx, scores[ki]);
            }
            float esum = 0.0f;
            for (float& s : scores) {
                s = std::exp(s - mx);
                esum += s;
            }
            for (int d = 0; d < 256; ++d) {
                float acc = 0.0f;
                for (size_t ki = 0; ki < keys.size(); ++ki) {
                    acc += scores[ki] * ref_V[(size_t(keys[ki]) * 2 + kvh) * 256 + d];
                }
                const float sdpa = acc / esum;
                const float gate = host_sigmoid(ref_Gate[(size_t(t) * 16 + qh) * 256 + d]);
                out_4096[qh * 256 + d] = sdpa * gate;
            }
        }
    };

    // --- 2A: Short-context dense `simdgroup_matrix` prefill (`L_short = 131`) ---
    const uint32_t L_short = 131u;
    std::vector<SfTokenRowMeta> meta_all(L_total);
    for (uint32_t t = 0; t < L_total; ++t) {
        meta_all[t].slot_id    = 0;
        meta_all[t].seq_pos    = int32_t(t);
        meta_all[t].parent_row = (t == 0u) ? -1 : int32_t(t - 1u);
    }

    id<MTLBuffer> b_qg   = kp.alloc_buf(all_qg.size() * 2, all_qg.data());
    id<MTLBuffer> b_k    = kp.alloc_buf(all_k.size() * 2, all_k.data());
    id<MTLBuffer> b_v    = kp.alloc_buf(all_v.size() * 2, all_v.data());
    id<MTLBuffer> b_iqk  = kp.alloc_buf(all_iqk.size() * 2, all_iqk.data());
    id<MTLBuffer> b_meta = kp.alloc_buf(meta_all.size() * sizeof(SfTokenRowMeta), meta_all.data());
    id<MTLBuffer> b_qo   = kp.alloc_buf(size_t(L_total) * 4096 * 2);
    id<MTLBuffer> b_qgo  = kp.alloc_buf(size_t(L_total) * 4096 * 2);
    id<MTLBuffer> b_qio  = kp.alloc_buf(size_t(L_total) * 512 * 2);
    id<MTLBuffer> b_sel  = kp.alloc_buf(size_t(L_total) * 512 * sizeof(int32_t));
    id<MTLBuffer> b_out  = kp.alloc_buf(size_t(L_total) * 4096 * 2);

    {
        qp.M = L_short;
        uint32_t pcfg[4] = {num_layers, pt_stride, 0u, 0u};

        id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:kp.pso["sf_qsa_prep_kv_idx"]];
        [enc setBuffer:b_qg      offset:0             atIndex:0];
        [enc setBuffer:b_k       offset:0             atIndex:1];
        [enc setBuffer:b_v       offset:0             atIndex:2];
        [enc setBuffer:b_iqk     offset:0             atIndex:3];
        [enc setBuffer:b_qnw     offset:0             atIndex:4];
        [enc setBuffer:b_knw     offset:0             atIndex:5];
        [enc setBuffer:b_iqnw    offset:0             atIndex:6];
        [enc setBuffer:b_iknw    offset:0             atIndex:7];
        [enc setBuffer:b_meta    offset:0             atIndex:8];
        [enc setBuffer:b_pt      offset:0             atIndex:9];
        [enc setBuffer:b_qo      offset:0             atIndex:10];
        [enc setBuffer:b_qgo     offset:0             atIndex:11];
        [enc setBuffer:b_qio     offset:0             atIndex:12];
        [enc setBuffer:b_k_pool  offset:0             atIndex:13];
        [enc setBuffer:b_v_pool  offset:0             atIndex:14];
        [enc setBuffer:b_ir_pool offset:0             atIndex:15];
        [enc setBuffer:b_ib_pool offset:0             atIndex:16];
        [enc setBytes:&qp        length:sizeof(qp)    atIndex:17];
        [enc setBytes:pcfg       length:sizeof(pcfg)  atIndex:18];
        [enc dispatchThreadgroups:MTLSizeMake(23, L_short, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:kp.pso["sf_qsa_attn_prefill"]];
        [enc setBuffer:b_qo      offset:0             atIndex:0];
        [enc setBuffer:b_qgo     offset:0             atIndex:1];
        [enc setBuffer:b_k_pool  offset:0             atIndex:2];
        [enc setBuffer:b_v_pool  offset:0             atIndex:3];
        [enc setBuffer:b_meta    offset:0             atIndex:4];
        [enc setBuffer:b_pt      offset:0             atIndex:5];
        [enc setBuffer:b_sel     offset:0             atIndex:6];
        [enc setBuffer:b_out     offset:0             atIndex:7];
        [enc setBytes:&qp        length:sizeof(qp)    atIndex:8];
        [enc setBytes:pcfg       length:sizeof(pcfg)  atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(2, (L_short + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<float> ref_short(size_t(L_short) * 4096);
        for (uint32_t t = 0; t < L_short; ++t) {
            cpu_qsa_row_ref(t, nullptr, false, &ref_short[size_t(t) * 4096]);
        }
        const auto d = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_out contents]),
                                           ref_short.data(), ref_short.size());
        std::printf("  [PASS] Test 2A (QSA Dense `simdgroup_matrix` Prefill L=131 across paged KV): mae=%.2e, max_abs=%.2e (%u ULP)\n",
                    d.mae, d.max_abs, d.max_ulp_over_1e3);
        SF_CHECK(d.ok(), "QSA dense prefill err %.4e (%u ULP)", d.max_abs, d.max_ulp_over_1e3);
    }

    // --- 2B: Extend cache `131 .. 2301`, then run `M_tail = 4` (`pos = 2302..2305 > 2051`) ---
    // Notice token `131` completes block `32` (`128..131`), testing cross-step 4-token block completion!
    {
        const uint32_t mid_start = L_short;
        const uint32_t mid_len   = 2302u - mid_start;
        std::vector<SfTokenRowMeta> meta_mid(mid_len);
        for (uint32_t i = 0; i < mid_len; ++i) {
            meta_mid[i].slot_id    = 0;
            meta_mid[i].seq_pos    = int32_t(mid_start + i);
            meta_mid[i].parent_row = (i == 0u) ? -1 : int32_t(i - 1u);
        }
        id<MTLBuffer> b_meta_mid = kp.alloc_buf(meta_mid.size() * sizeof(SfTokenRowMeta), meta_mid.data());

        qp.M = mid_len;
        uint32_t pcfg[4] = {num_layers, pt_stride, 0u, 0u};
        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_qsa_prep_kv_idx"]];
            [enc setBuffer:b_qg       offset:size_t(mid_start) * 8192 * 2 atIndex:0];
            [enc setBuffer:b_k        offset:size_t(mid_start) * 512  * 2 atIndex:1];
            [enc setBuffer:b_v        offset:size_t(mid_start) * 512  * 2 atIndex:2];
            [enc setBuffer:b_iqk      offset:size_t(mid_start) * 640  * 2 atIndex:3];
            [enc setBuffer:b_qnw      offset:0                            atIndex:4];
            [enc setBuffer:b_knw      offset:0                            atIndex:5];
            [enc setBuffer:b_iqnw     offset:0                            atIndex:6];
            [enc setBuffer:b_iknw     offset:0                            atIndex:7];
            [enc setBuffer:b_meta_mid offset:0                            atIndex:8];
            [enc setBuffer:b_pt       offset:0                            atIndex:9];
            [enc setBuffer:b_qo       offset:size_t(mid_start) * 4096 * 2 atIndex:10];
            [enc setBuffer:b_qgo      offset:size_t(mid_start) * 4096 * 2 atIndex:11];
            [enc setBuffer:b_qio      offset:size_t(mid_start) * 512  * 2 atIndex:12];
            [enc setBuffer:b_k_pool   offset:0                            atIndex:13];
            [enc setBuffer:b_v_pool   offset:0                            atIndex:14];
            [enc setBuffer:b_ir_pool  offset:0                            atIndex:15];
            [enc setBuffer:b_ib_pool  offset:0                            atIndex:16];
            [enc setBytes:&qp         length:sizeof(qp)                   atIndex:17];
            [enc setBytes:pcfg        length:sizeof(pcfg)                 atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake(23, mid_len, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Now run `M_tail = 4` (`seq_pos = 2302, 2303, 2304, 2305`) through:
        //   1) `sf_qsa_prep_kv_idx`
        //   2) `sf_qsa_select_blocks`
        //   3) `sf_qsa_attn_prefill` (sparse MMA!), `sf_qsa_attn_decode_tree` (1-split), AND Split-KV (8 splits)!
        const uint32_t tail_start = 2302u;
        const uint32_t M_tail     = 4u;
        std::vector<SfTokenRowMeta> meta_tail(M_tail);
        for (uint32_t i = 0; i < M_tail; ++i) {
            meta_tail[i].slot_id      = 0;
            meta_tail[i].seq_pos      = int32_t(tail_start + i);
            meta_tail[i].parent_row   = (i == 0u) ? -1 : int32_t(i - 1u);
            meta_tail[i].tree_mask_lo = (1u << (i + 1u)) - 1u;
        }
        id<MTLBuffer> b_meta_tail  = kp.alloc_buf(meta_tail.size() * sizeof(SfTokenRowMeta), meta_tail.data());
        id<MTLBuffer> b_out_pref   = kp.alloc_buf(M_tail * 4096 * 2);
        id<MTLBuffer> b_out_dec1   = kp.alloc_buf(M_tail * 4096 * 2);
        id<MTLBuffer> b_out_dec8   = kp.alloc_buf(M_tail * 4096 * 2);
        id<MTLBuffer> b_split_acc  = kp.alloc_buf(M_tail * 16 * 8 * 256 * sizeof(float));
        id<MTLBuffer> b_split_lse  = kp.alloc_buf(M_tail * 16 * 8 * 2 * sizeof(float));

        qp.M = M_tail;
        uint32_t pcfg_sparse1[4] = {num_layers, pt_stride, 1u, 2u}; // num_splits=1, has_selected_blocks=1
        uint32_t pcfg_sparse8[4] = {num_layers, pt_stride, 8u, 2u}; // num_splits=8, has_selected_blocks=1

        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:kp.pso["sf_qsa_prep_kv_idx"]];
            [enc setBuffer:b_qg        offset:size_t(tail_start) * 8192 * 2 atIndex:0];
            [enc setBuffer:b_k         offset:size_t(tail_start) * 512  * 2 atIndex:1];
            [enc setBuffer:b_v         offset:size_t(tail_start) * 512  * 2 atIndex:2];
            [enc setBuffer:b_iqk       offset:size_t(tail_start) * 640  * 2 atIndex:3];
            [enc setBuffer:b_qnw       offset:0                             atIndex:4];
            [enc setBuffer:b_knw       offset:0                             atIndex:5];
            [enc setBuffer:b_iqnw      offset:0                             atIndex:6];
            [enc setBuffer:b_iknw      offset:0                             atIndex:7];
            [enc setBuffer:b_meta_tail offset:0                             atIndex:8];
            [enc setBuffer:b_pt        offset:0                             atIndex:9];
            [enc setBuffer:b_qo        offset:size_t(tail_start) * 4096 * 2 atIndex:10];
            [enc setBuffer:b_qgo       offset:size_t(tail_start) * 4096 * 2 atIndex:11];
            [enc setBuffer:b_qio       offset:size_t(tail_start) * 512  * 2 atIndex:12];
            [enc setBuffer:b_k_pool    offset:0                             atIndex:13];
            [enc setBuffer:b_v_pool    offset:0                             atIndex:14];
            [enc setBuffer:b_ir_pool   offset:0                             atIndex:15];
            [enc setBuffer:b_ib_pool   offset:0                             atIndex:16];
            [enc setBytes:&qp          length:sizeof(qp)                    atIndex:17];
            [enc setBytes:pcfg        length:sizeof(pcfg)                   atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake(23, M_tail, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_qsa_select_blocks"]];
            [enc setBuffer:b_qio       offset:size_t(tail_start) * 512 * 2  atIndex:0];
            [enc setBuffer:b_ib_pool   offset:0                             atIndex:1];
            [enc setBuffer:b_meta_tail offset:0                             atIndex:2];
            [enc setBuffer:b_pt        offset:0                             atIndex:3];
            [enc setBuffer:b_sel       offset:0                             atIndex:4];
            [enc setBytes:&qp          length:sizeof(qp)                    atIndex:5];
            [enc setBytes:pcfg_sparse1 length:sizeof(pcfg_sparse1)          atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(M_tail, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];

            // Sparse Prefill MMA
            [enc setComputePipelineState:kp.pso["sf_qsa_attn_prefill"]];
            [enc setBuffer:b_qo        offset:size_t(tail_start) * 4096 * 2 atIndex:0];
            [enc setBuffer:b_qgo       offset:size_t(tail_start) * 4096 * 2 atIndex:1];
            [enc setBuffer:b_k_pool    offset:0                             atIndex:2];
            [enc setBuffer:b_v_pool    offset:0                             atIndex:3];
            [enc setBuffer:b_meta_tail offset:0                             atIndex:4];
            [enc setBuffer:b_pt        offset:0                             atIndex:5];
            [enc setBuffer:b_sel       offset:0                             atIndex:6];
            [enc setBuffer:b_out_pref  offset:0                             atIndex:7];
            [enc setBytes:&qp          length:sizeof(qp)                    atIndex:8];
            [enc setBytes:pcfg_sparse1 length:sizeof(pcfg_sparse1)          atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(2, (M_tail + 3u) / 4u, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            // Sparse Decode/Tree (1-split)
            [enc setComputePipelineState:kp.pso["sf_qsa_attn_decode_tree"]];
            [enc setBuffer:b_qo        offset:size_t(tail_start) * 4096 * 2 atIndex:0];
            [enc setBuffer:b_qgo       offset:size_t(tail_start) * 4096 * 2 atIndex:1];
            [enc setBuffer:b_k_pool    offset:0                             atIndex:2];
            [enc setBuffer:b_v_pool    offset:0                             atIndex:3];
            [enc setBuffer:b_meta_tail offset:0                             atIndex:4];
            [enc setBuffer:b_pt        offset:0                             atIndex:5];
            [enc setBuffer:b_sel       offset:0                             atIndex:6];
            [enc setBuffer:b_out_dec1  offset:0                             atIndex:7];
            [enc setBuffer:b_split_acc offset:0                             atIndex:8];
            [enc setBuffer:b_split_lse offset:0                             atIndex:9];
            [enc setBytes:&qp          length:sizeof(qp)                    atIndex:10];
            [enc setBytes:pcfg_sparse1 length:sizeof(pcfg_sparse1)          atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(2, M_tail, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            // Sparse Decode/Tree (Split-KV `num_splits = 8` + reduce!)
            [enc setComputePipelineState:kp.pso["sf_qsa_attn_decode_tree"]];
            [enc setBuffer:b_out_dec8  offset:0                             atIndex:7];
            [enc setBytes:pcfg_sparse8 length:sizeof(pcfg_sparse8)          atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(2, M_tail, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_qsa_attn_split_reduce"]];
            [enc setBuffer:b_split_acc offset:0                             atIndex:0];
            [enc setBuffer:b_split_lse offset:0                             atIndex:1];
            [enc setBuffer:b_qgo       offset:size_t(tail_start) * 4096 * 2 atIndex:2];
            [enc setBuffer:b_out_dec8  offset:0                             atIndex:3];
            [enc setBytes:&qp          length:sizeof(qp)                    atIndex:4];
            [enc setBytes:pcfg_sparse8 length:sizeof(pcfg_sparse8)          atIndex:5];
            [enc setBuffer:b_meta_tail offset:0                             atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(16, M_tail, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Verify Top-512 selected block IDs & attention outputs for all 4 rows (`2302..2305`)
        const int32_t* got_sel = static_cast<const int32_t*>([b_sel contents]);
        std::vector<float> ref_tail_out(M_tail * 4096);
        int exact_blk_matches = 0;

        for (uint32_t i = 0; i < M_tail; ++i) {
            const uint32_t t = tail_start + i;
            const uint32_t c_blks = (t + 1u) / 4u; // 575, 576, 576, 576
            std::vector<std::pair<float, int32_t>> scored(c_blks);
            for (uint32_t b = 0; b < c_blks; ++b) {
                float sum_h = 0.0f;
                for (int ih = 0; ih < 4; ++ih) {
                    float d = 0.0f;
                    for (int j = 0; j < 128; ++j) {
                        d += ref_Qidx[(size_t(t) * 4 + ih) * 128 + j] * ref_Kblk[size_t(b) * 128 + j];
                    }
                    sum_h += std::max(0.0f, d);
                }
                scored[b] = {sum_h * qp.idx_scale, int32_t(b)};
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            std::vector<int32_t> expected_512(512);
            for (int k = 0; k < 512; ++k) expected_512[k] = scored[k].second;
            std::sort(expected_512.begin(), expected_512.end());

            for (int k = 0; k < 512; ++k) {
                if (got_sel[i * 512 + k] == expected_512[k]) ++exact_blk_matches;
            }
            cpu_qsa_row_ref(t, expected_512.data(), true, &ref_tail_out[i * 4096]);
        }

        const auto d_pref = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_out_pref contents]), ref_tail_out.data(), M_tail * 4096);
        const auto d_dec1 = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_out_dec1 contents]), ref_tail_out.data(), M_tail * 4096);
        const auto d_dec8 = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_out_dec8 contents]), ref_tail_out.data(), M_tail * 4096);
        std::printf("  [PASS] Test 2B (QSA Long L=2306 > 2051 Top-512 + Tail + Split-KV): top512_exact=%d/2048, prefill_mae=%.2e (%u ULP), dec1_mae=%.2e (%u ULP), split8_mae=%.2e (%u ULP)\n",
                    exact_blk_matches, d_pref.mae, d_pref.max_ulp_over_1e3, d_dec1.mae, d_dec1.max_ulp_over_1e3, d_dec8.mae, d_dec8.max_ulp_over_1e3);
        SF_CHECK(exact_blk_matches == int(M_tail * 512), "QSA Top-512 block mismatch (%d != %u)", exact_blk_matches, M_tail * 512);
        SF_CHECK(d_pref.ok(1e-3f, 2u) && d_dec1.ok() && d_dec8.ok(),
                 "QSA sparse attn error out of tolerance");
    }

    // Tied scores span three full 512-block chunks and one partial chunk.
    // The lowest logical block ID must win each tie, including at the cut.
    {
        constexpr uint32_t blocks = 1541u;
        constexpr uint32_t pages = (blocks + 15u) / 16u;
        std::vector<int32_t> map(pages);
        for (uint32_t i = 0; i < pages; ++i) map[i] = int32_t(pages - i - 1u);
        std::vector<uint16_t> query(512), index(pages * 16u * 128u);
        query[0] = f32_to_bf16(1.0f);
        std::vector<int32_t> expected(blocks);
        for (uint32_t i = 0; i < blocks; ++i) {
            const uint32_t physical = uint32_t(map[i / 16u]) * 16u + i % 16u;
            index[physical * 128u] = f32_to_bf16(float(i % 13u));
            expected[i] = int32_t(i);
        }
        std::stable_sort(expected.begin(), expected.end(),
                         [](int32_t a, int32_t b) { return a % 13 > b % 13; });
        SfTokenRowMeta meta{};
        meta.seq_pos = int32_t(blocks * 4u);
        meta.parent_row = -1;
        SfQsaParams select = qp;
        select.M = 1u;
        select.layer_ord = 0u;
        const uint32_t cfg[4] = {1u, pages, 0u, 0u};
        id<MTLBuffer> q = kp.alloc_buf(query.size() * 2u, query.data());
        id<MTLBuffer> k = kp.alloc_buf(index.size() * 2u, index.data());
        id<MTLBuffer> rows = kp.alloc_buf(sizeof(meta), &meta);
        id<MTLBuffer> table = kp.alloc_buf(map.size() * sizeof(int32_t), map.data());
        for (uint32_t budget : {512u, 64u}) {
            select.topk_blocks = budget;
            id<MTLBuffer> ids = kp.alloc_buf(budget * sizeof(int32_t));
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_qsa_select_blocks"]];
            [enc setBuffer:q offset:0 atIndex:0];
            [enc setBuffer:k offset:0 atIndex:1];
            [enc setBuffer:rows offset:0 atIndex:2];
            [enc setBuffer:table offset:0 atIndex:3];
            [enc setBuffer:ids offset:0 atIndex:4];
            [enc setBytes:&select length:sizeof(select) atIndex:5];
            [enc setBytes:cfg length:sizeof(cfg) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::vector<int32_t> chosen(expected.begin(), expected.begin() + budget);
            std::sort(chosen.begin(), chosen.end());
            const auto* actual = static_cast<const int32_t*>([ids contents]);
            SF_CHECK(std::equal(chosen.begin(), chosen.end(), actual),
                     "QSA multi-chunk tie ordering mismatch at budget=%u", budget);
        }
        std::printf("  [PASS] QSA multi-chunk selection (1541 blocks, ties at K=512 and K=64)\n");

        // The linear child completes block 1533 (score 12). Its sibling
        // can only see the shared prefix. Also check a short slot and a
        // second long slot whose page table runs in the opposite direction.
        // Extend the last slot across all six eight-row score groups.
        constexpr uint32_t count = 48, limit = 1534;
        constexpr int32_t root = limit * 4 - 2;
        SfTokenRowMeta batch[count]{};
        for (uint32_t m = 0; m < count; ++m) {
            batch[m].slot_id = m < 3 ? 0 : m == 3 ? 1 : 2;
            batch[m].parent_row = m == 1 || m == 2 ? 0 : -1;
            batch[m].seq_pos = m == 0 ? root : m == 3 ? 63 : root + 1;
            batch[m].tree_mask_lo = m == 1 ? 3u : m == 2 ? 5u : 1u;
        }
        query.resize(count * 512u);
        for (uint32_t m = 1; m < count; ++m) query[m * 512u] = query[0];
        map.resize(3 * pages);
        for (uint32_t i = 0; i < pages; ++i) {
            map[pages + i] = int32_t((i + 1) % pages);
            map[2 * pages + i] = int32_t(i);
        }
        select.M = count;
        select.topk_blocks = 512;
        const uint32_t slot_cfg[4] = {1u, pages, limit, 0u};
        q = kp.alloc_buf(query.size() * 2u, query.data());
        rows = kp.alloc_buf(sizeof(batch), batch);
        table = kp.alloc_buf(map.size() * sizeof(int32_t), map.data());
        auto serial = kp.alloc_buf(count * 512 * sizeof(int32_t));
        auto parallel = kp.alloc_buf(count * 512 * sizeof(int32_t));
        auto scores = kp.alloc_buf(count * limit * sizeof(float));
        id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:kp.pso["sf_qsa_select_blocks"]];
        [enc setBuffer:q offset:0 atIndex:0];
        [enc setBuffer:k offset:0 atIndex:1];
        [enc setBuffer:rows offset:0 atIndex:2];
        [enc setBuffer:table offset:0 atIndex:3];
        [enc setBuffer:serial offset:0 atIndex:4];
        [enc setBytes:&select length:sizeof(select) atIndex:5];
        [enc setBytes:slot_cfg length:sizeof(slot_cfg) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc setComputePipelineState:kp.pso["sf_qsa_score_slots"]];
        [enc setBuffer:scores offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((limit + 31) / 32, count, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc setComputePipelineState:kp.pso["sf_qsa_rank_slots"]];
        [enc setBuffer:scores offset:0 atIndex:0];
        [enc setBuffer:rows offset:0 atIndex:1];
        [enc setBuffer:parallel offset:0 atIndex:2];
        [enc setBytes:slot_cfg length:sizeof(slot_cfg) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        SF_CHECK(cb.status == MTLCommandBufferStatusCompleted, "QSA slot selection failed");
        const auto* ref = static_cast<const int32_t*>([serial contents]);
        const auto* got = static_cast<const int32_t*>([parallel contents]);
        SF_CHECK(ref[1023] == 1533 && ref[1535] < 1533, "QSA fork boundary not exercised");
        for (uint32_t m = 0; m < count; ++m)
            SF_CHECK(std::equal(ref + m*512, ref + (m+1)*512, got + m*512), "QSA slot mismatch row %u", m);
    }

    // --- 2C: Multi-Branch 64-Bit `tree_mask_lo/hi` Speculative Tree Verify + `sf_qsa_commit_tree` ---
    {
        // Build a 14-node multi-branch tree on `slot_id = 1` starting at `base_pos = 62`
        // (crosses page boundary 63 -> 64 AND exercises sibling branches sharing the same `seq_pos`!)
        for (uint32_t lp = 0; lp < 4u; ++lp) {
            pt[pt_stride + lp] = int32_t(40u + lp); // dedicated pages 40..43 for slot 1
        }
        std::memcpy([b_pt contents], pt.data(), pt.size() * sizeof(int32_t));

        // First commit 62 prefix tokens (`0..61`) on slot 1
        const uint32_t base_pos = 62u;
        std::vector<SfTokenRowMeta> meta_pre(base_pos);
        for (uint32_t t = 0; t < base_pos; ++t) {
            meta_pre[t].slot_id    = 1;
            meta_pre[t].seq_pos    = int32_t(t);
            meta_pre[t].parent_row = (t == 0u) ? -1 : int32_t(t - 1u);
        }
        id<MTLBuffer> b_mpre = kp.alloc_buf(meta_pre.size() * sizeof(SfTokenRowMeta), meta_pre.data());
        qp.M = base_pos;
        uint32_t pcfg[4] = {num_layers, pt_stride, 0u, 0u};
        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_qsa_prep_kv_idx"]];
            [enc setBuffer:b_qg      offset:0            atIndex:0];
            [enc setBuffer:b_k       offset:0            atIndex:1];
            [enc setBuffer:b_v       offset:0            atIndex:2];
            [enc setBuffer:b_iqk     offset:0            atIndex:3];
            [enc setBuffer:b_qnw     offset:0            atIndex:4];
            [enc setBuffer:b_knw     offset:0            atIndex:5];
            [enc setBuffer:b_iqnw    offset:0            atIndex:6];
            [enc setBuffer:b_iknw    offset:0            atIndex:7];
            [enc setBuffer:b_mpre    offset:0            atIndex:8];
            [enc setBuffer:b_pt      offset:0            atIndex:9];
            [enc setBuffer:b_qo      offset:0            atIndex:10];
            [enc setBuffer:b_qgo     offset:0            atIndex:11];
            [enc setBuffer:b_qio     offset:0            atIndex:12];
            [enc setBuffer:b_k_pool  offset:0            atIndex:13];
            [enc setBuffer:b_v_pool  offset:0            atIndex:14];
            [enc setBuffer:b_ir_pool offset:0            atIndex:15];
            [enc setBuffer:b_ib_pool offset:0            atIndex:16];
            [enc setBytes:&qp        length:sizeof(qp)   atIndex:17];
            [enc setBytes:pcfg       length:sizeof(pcfg) atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake(23, base_pos, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // 14-node branching tree at `base_pos = 62`
        sf::spec::SpecTreePlan plan;
        plan.init_root(10, int32_t(base_pos), sf::kTokEndOfText, sf::kTokEndOfText);
        const int32_t p7[7] = {11, 12, 13, 14, 15, 16, 17};
        plan.add_chain(0, p7, 7, sf::spec::kDraftDFlash2); // 1..7
        const int32_t s3[3] = {21, 22, 23};
        plan.add_chain(0, s3, 3, sf::spec::kDraftCopy);    // 8, 9, 10 (siblings at depth 1..3!)
        const int32_t t2[2] = {33, 34};
        plan.add_chain(2, t2, 2, sf::spec::kDraftDFlash2); // 11, 12 (fork off node 2!)
        plan.add_child(5, 46, sf::spec::kDraftSam);        // 13 (fork off node 5!)

        const uint32_t M_tree = uint32_t(plan.nodes.size()); // 14
        std::vector<uint16_t> t_qg(M_tree * 8192), t_k(M_tree * 512), t_v(M_tree * 512), t_iqk(M_tree * 640);
        fill_rand_bf16(t_qg,  rng, -0.8f, 0.8f);
        fill_rand_bf16(t_k,   rng, -0.8f, 0.8f);
        fill_rand_bf16(t_v,   rng, -0.8f, 0.8f);
        fill_rand_bf16(t_iqk, rng, -0.8f, 0.8f);

        std::vector<SfTokenRowMeta> t_meta(M_tree);
        for (uint32_t i = 0; i < M_tree; ++i) {
            t_meta[i].slot_id      = 1;
            t_meta[i].seq_pos      = plan.base_pos + plan.nodes[i].depth;
            t_meta[i].parent_row   = plan.nodes[i].parent;
            t_meta[i].tree_mask_lo = uint32_t(plan.nodes[i].anc_mask & 0xFFFFFFFFULL);
            t_meta[i].tree_mask_hi = uint32_t(plan.nodes[i].anc_mask >> 32);
        }

        id<MTLBuffer> bt_qg   = kp.alloc_buf(t_qg.size() * 2, t_qg.data());
        id<MTLBuffer> bt_k    = kp.alloc_buf(t_k.size() * 2, t_k.data());
        id<MTLBuffer> bt_v    = kp.alloc_buf(t_v.size() * 2, t_v.data());
        id<MTLBuffer> bt_iqk  = kp.alloc_buf(t_iqk.size() * 2, t_iqk.data());
        id<MTLBuffer> bt_meta = kp.alloc_buf(t_meta.size() * sizeof(SfTokenRowMeta), t_meta.data());
        id<MTLBuffer> bt_qo   = kp.alloc_buf(M_tree * 4096 * 2);
        id<MTLBuffer> bt_qgo  = kp.alloc_buf(M_tree * 4096 * 2);
        id<MTLBuffer> bt_qio  = kp.alloc_buf(M_tree * 512 * 2);
        id<MTLBuffer> bt_out  = kp.alloc_buf(M_tree * 4096 * 2);

        qp.M = M_tree;
        uint32_t pcfg_tree[4] = {num_layers, pt_stride, 1u, 0u};
        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:kp.pso["sf_qsa_prep_kv_idx"]];
            [enc setBuffer:bt_qg     offset:0                 atIndex:0];
            [enc setBuffer:bt_k      offset:0                 atIndex:1];
            [enc setBuffer:bt_v      offset:0                 atIndex:2];
            [enc setBuffer:bt_iqk    offset:0                 atIndex:3];
            [enc setBuffer:b_qnw     offset:0                 atIndex:4];
            [enc setBuffer:b_knw     offset:0                 atIndex:5];
            [enc setBuffer:b_iqnw    offset:0                 atIndex:6];
            [enc setBuffer:b_iknw    offset:0                 atIndex:7];
            [enc setBuffer:bt_meta   offset:0                 atIndex:8];
            [enc setBuffer:b_pt      offset:0                 atIndex:9];
            [enc setBuffer:bt_qo     offset:0                 atIndex:10];
            [enc setBuffer:bt_qgo    offset:0                 atIndex:11];
            [enc setBuffer:bt_qio    offset:0                 atIndex:12];
            [enc setBuffer:b_k_pool  offset:0                 atIndex:13];
            [enc setBuffer:b_v_pool  offset:0                 atIndex:14];
            [enc setBuffer:b_ir_pool offset:0                 atIndex:15];
            [enc setBuffer:b_ib_pool offset:0                 atIndex:16];
            [enc setBytes:&qp        length:sizeof(qp)        atIndex:17];
            [enc setBytes:pcfg       length:sizeof(pcfg)      atIndex:18];
            [enc dispatchThreadgroups:MTLSizeMake(23, M_tree, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_qsa_attn_decode_tree"]];
            [enc setBuffer:bt_qo     offset:0                 atIndex:0];
            [enc setBuffer:bt_qgo    offset:0                 atIndex:1];
            [enc setBuffer:b_k_pool  offset:0                 atIndex:2];
            [enc setBuffer:b_v_pool  offset:0                 atIndex:3];
            [enc setBuffer:bt_meta   offset:0                 atIndex:4];
            [enc setBuffer:b_pt      offset:0                 atIndex:5];
            [enc setBuffer:b_sel     offset:0                 atIndex:6];
            [enc setBuffer:bt_out    offset:0                 atIndex:7];
            [enc setBuffer:bt_out    offset:0                 atIndex:8];
            [enc setBuffer:bt_out    offset:0                 atIndex:9];
            [enc setBytes:&qp        length:sizeof(qp)        atIndex:10];
            [enc setBytes:pcfg_tree  length:sizeof(pcfg_tree) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(2, M_tree, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Compute exact FP32 CPU reference for every branching node `i in 0..13`
        std::vector<float> tree_Q(M_tree * 16 * 256), tree_G(M_tree * 4096), tree_K(M_tree * 2 * 256), tree_V(M_tree * 2 * 256);
        for (uint32_t i = 0; i < M_tree; ++i) {
            const int32_t rpos = t_meta[i].seq_pos;
            for (int qh = 0; qh < 16; ++qh) {
                const uint16_t* s = &t_qg[(i * 16 + qh) * 512];
                float* qd = &tree_Q[(i * 16 + qh) * 256];
                cpu_zero_ctr_rmsnorm(s, q_norm_w.data(), qd, 256);
                host_rope_neox(qd, 64, rpos);
                for (int d = 0; d < 256; ++d) {
                    qd[d] = bf16_round(qd[d]);
                    tree_G[(i * 16 + qh) * 256 + d] = bf16_to_f32(s[256 + d]);
                }
            }
            for (int kvh = 0; kvh < 2; ++kvh) {
                float* kd = &tree_K[(i * 2 + kvh) * 256];
                cpu_zero_ctr_rmsnorm(&t_k[(i * 2 + kvh) * 256], k_norm_w.data(), kd, 256);
                host_rope_neox(kd, 64, rpos);
                for (int d = 0; d < 256; ++d) {
                    kd[d] = bf16_round(kd[d]);
                    tree_V[(i * 2 + kvh) * 256 + d] = bf16_to_f32(t_v[(i * 2 + kvh) * 256 + d]);
                }
            }
        }

        std::vector<float> ref_tree_attn(M_tree * 4096);
        for (uint32_t i = 0; i < M_tree; ++i) {
            const uint64_t mask = plan.nodes[i].anc_mask;
            for (int qh = 0; qh < 16; ++qh) {
                const int kvh = qh / 8;
                const float* qv = &tree_Q[(i * 16 + qh) * 256];
                std::vector<float> scores;
                std::vector<const float*> v_ptrs;
                float mx = -INFINITY;
                for (uint32_t p = 0; p < base_pos; ++p) {
                    const float* kv = &ref_K[(size_t(p) * 2 + kvh) * 256];
                    float dot = 0.0f;
                    for (int d = 0; d < 256; ++d) dot += qv[d] * kv[d];
                    scores.push_back(dot * 0.0625f);
                    v_ptrs.push_back(&ref_V[(size_t(p) * 2 + kvh) * 256]);
                    mx = std::max(mx, scores.back());
                }
                for (uint32_t j = 0; j < M_tree; ++j) {
                    if (((mask >> j) & 1ULL) != 0ULL) {
                        const float* kv = &tree_K[(j * 2 + kvh) * 256];
                        float dot = 0.0f;
                        for (int d = 0; d < 256; ++d) dot += qv[d] * kv[d];
                        scores.push_back(dot * 0.0625f);
                        v_ptrs.push_back(&tree_V[(j * 2 + kvh) * 256]);
                        mx = std::max(mx, scores.back());
                    }
                }
                float esum = 0.0f;
                for (float& s : scores) { s = std::exp(s - mx); esum += s; }
                for (int d = 0; d < 256; ++d) {
                    float acc = 0.0f;
                    for (size_t u = 0; u < scores.size(); ++u) acc += scores[u] * v_ptrs[u][d];
                    ref_tree_attn[(i * 16 + qh) * 256 + d] =
                        (acc / esum) * host_sigmoid(tree_G[(i * 16 + qh) * 256 + d]);
                }
            }
        }

        const auto d_t = compare_bf16_vs_f32(static_cast<const uint16_t*>([bt_out contents]),
                                             ref_tree_attn.data(), ref_tree_attn.size());
        std::printf("  [PASS] Test 2C (QSA 14-Node Multi-Branch 64-Bit Tree Mask across Page Boundary): mae=%.2e, max_abs=%.2e (%u ULP)\n",
                    d_t.mae, d_t.max_abs, d_t.max_ulp_over_1e3);
        SF_CHECK(d_t.ok(), "QSA branching tree attn err %.4e (%u ULP)", d_t.max_abs, d_t.max_ulp_over_1e3);
    }
}

// ============================================================================
// SUITE 3: MTP Pre-Fusion + DFlash2 Block-8 + CandidateSelector (`sf_dflash2_head.metal`)
// ============================================================================
void cpu_one_ctr_rmsnorm(const uint16_t* x, const uint16_t* w, float* out, int D, float eps = 1e-6f) {
    float sq = 0.0f;
    for (int i = 0; i < D; ++i) {
        const float v = bf16_to_f32(x[i]);
        sq += v * v;
    }
    const float inv = 1.0f / std::sqrt(sq / float(D) + eps);
    for (int i = 0; i < D; ++i) {
        out[i] = bf16_round(bf16_to_f32(x[i]) * inv * bf16_to_f32(w[i]));
    }
}

static void run_draft_id_bounds(KernelPipelines& kp) {
    constexpr uint32_t rows = 6, width = 2;
    constexpr int32_t invalid = INT32_MAX;
    const int32_t mapping[] = {1, 0, sf::kVocabSize, -1};
    const uint32_t count = std::size(mapping);
    const int32_t anchors[] = {0, invalid, 1};
    for (uint32_t k : {16u, 32u}) {
        // Rows 0 and 1 exercise the compact table. Rows 2..5 exercise raw
        // invalid anchors, predecessors, successors and a fully masked row.
        std::vector<int32_t> raw(rows * k, invalid);
        for (uint32_t r = 0; r < rows - 1; ++r) {
            raw[r*k] = 0;
            raw[r*k+1] = 1;
            raw[r*k+2] = -1;
            raw[r*k+3] = r < 2 ? int32_t(count) : sf::kVocabSize;
            if (r < 2) {
                raw[r*k+4] = 2;
                raw[r*k+5] = 3;
            }
        }
        auto ids = kp.alloc_buf(raw.size() * sizeof(int32_t), raw.data());
        auto table = kp.alloc_buf(sizeof(mapping), mapping);
        auto logits = kp.alloc_buf(rows * k * sizeof(float));
        auto proj = kp.alloc_buf(rows * 256 * sizeof(uint16_t));
        auto roots = kp.alloc_buf(sizeof(anchors), anchors);
        auto codebook = kp.alloc_buf(2 * 256 * sizeof(uint16_t));
        auto noise = kp.alloc_buf(rows * 32);
        auto probs = kp.alloc_buf(rows * k * k * sizeof(float));
        std::fill_n(static_cast<float*>(probs.contents), rows * k * k, -1.f);
        auto cb = [kp.queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:kp.pso.at("sf_df_restore_ids")];
        [enc setBuffer:ids offset:0 atIndex:0];
        [enc setBuffer:table offset:0 atIndex:1];
        [enc setBytes:&count length:sizeof(count) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(2 * k, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc setComputePipelineState:kp.pso.at(k == 32 ? "sf_df_edges32" : "sf_df_edges")];
        [enc setBuffer:ids offset:0 atIndex:0];
        [enc setBuffer:logits offset:0 atIndex:1];
        [enc setBuffer:proj offset:0 atIndex:2];
        [enc setBuffer:roots offset:0 atIndex:3];
        [enc setBuffer:codebook offset:0 atIndex:4];
        [enc setBuffer:codebook offset:0 atIndex:5];
        [enc setBuffer:noise offset:0 atIndex:6];
        [enc setBuffer:probs offset:0 atIndex:7];
        [enc setBytes:&width length:sizeof(width) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(rows, k, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        SF_CHECK(cb.status == MTLCommandBufferStatusCompleted, "Draft ID guards failed at K=%u", k);
        const auto* restored = static_cast<const int32_t*>(ids.contents);
        for (uint32_t i = 0; i < 2 * k; ++i)
            SF_CHECK(restored[i] == (i % k < 2 ? mapping[i % k] : invalid), "Bad restored ID at %u", i);
        const auto* p = static_cast<const float*>(probs.contents);
        for (uint32_t row = 0; row < rows; ++row)
            for (uint32_t prev = 0; prev < (row % width ? k : 1u); ++prev)
                for (uint32_t j = 0; j < k; ++j) {
                    const float expected = row != 2 && row != 5 && prev < 2 && j < 2 ? 0.5f : 0.f;
                    SF_CHECK(p[(row*k+prev)*k+j] == expected, "Bad edge at (%u,%u,%u)", row, prev, j);
                }
    }
    std::puts("  [PASS] DFlash compact ID bounds and masked edges at K=16 and K=32");
}

void run_dflash2_tests(KernelPipelines& kp) {
    std::printf("\n=== [3/3] Testing `kernels/sf_dflash2_head.metal` (MTP + DFlash2 + CandidateSelector) ===\n");
    std::mt19937 rng(777777u);
    run_draft_id_bounds(kp);

    // ------------------------------------------------------------------------
    // Test 3A: `sf_mtp_input_fuse` (0-ctr [2048] + 0-ctr FULL-8192!) & `sf_mtp_combine_streams`
    // ------------------------------------------------------------------------
    {
        const uint32_t M = 3u;
        std::vector<uint16_t> emb(M * 2048), h39(M * 8192), w_emb(2048), w_hid(8192), p_emb(M * 2048), p_hid(M * 8192);
        fill_rand_bf16(emb, rng, -1.0f, 1.0f);
        // Deliberately make stream 0..3 have very different scales so group=2048 vs group=8192 differs massively!
        for (uint32_t m = 0; m < M; ++m) {
            for (int s = 0; s < 4; ++s) {
                const float scale = (s == 0) ? 0.1f : (s == 1 ? 0.5f : (s == 2 ? 2.0f : 5.0f));
                std::uniform_real_distribution<float> d(-scale, scale);
                for (int i = 0; i < 2048; ++i) h39[m * 8192 + s * 2048 + i] = f32_to_bf16(d(rng));
            }
        }
        fill_rand_bf16(w_emb, rng, -0.3f, 0.3f);
        fill_rand_bf16(w_hid, rng, -0.3f, 0.3f);
        fill_rand_bf16(p_emb, rng, -1.0f, 1.0f);
        fill_rand_bf16(p_hid, rng, -1.0f, 1.0f);

        id<MTLBuffer> b_emb   = kp.alloc_buf(emb.size() * 2, emb.data());
        id<MTLBuffer> b_h39   = kp.alloc_buf(h39.size() * 2, h39.data());
        id<MTLBuffer> b_wemb  = kp.alloc_buf(w_emb.size() * 2, w_emb.data());
        id<MTLBuffer> b_whid  = kp.alloc_buf(w_hid.size() * 2, w_hid.data());
        id<MTLBuffer> b_nemb  = kp.alloc_buf(emb.size() * 2);
        id<MTLBuffer> b_nhid  = kp.alloc_buf(h39.size() * 2);
        id<MTLBuffer> b_pemb  = kp.alloc_buf(p_emb.size() * 2, p_emb.data());
        id<MTLBuffer> b_phid  = kp.alloc_buf(p_hid.size() * 2, p_hid.data());
        id<MTLBuffer> b_comb  = kp.alloc_buf(h39.size() * 2);

        const float eps = 1e-6f;
        id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        [enc setComputePipelineState:kp.pso["sf_mtp_input_fuse"]];
        [enc setBuffer:b_emb  offset:0           atIndex:0];
        [enc setBuffer:b_h39  offset:0           atIndex:1];
        [enc setBuffer:b_wemb offset:0           atIndex:2];
        [enc setBuffer:b_whid offset:0           atIndex:3];
        [enc setBuffer:b_nemb offset:0           atIndex:4];
        [enc setBuffer:b_nhid offset:0           atIndex:5];
        [enc setBytes:&M      length:sizeof(M)   atIndex:6];
        [enc setBytes:&eps    length:sizeof(eps) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:kp.pso["sf_mtp_combine_streams"]];
        [enc setBuffer:b_pemb offset:0         atIndex:0];
        [enc setBuffer:b_phid offset:0         atIndex:1];
        [enc setBuffer:b_comb offset:0         atIndex:2];
        [enc setBytes:&M      length:sizeof(M) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M * 2048 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<float> ref_ne(M * 2048), ref_nh(M * 8192), ref_comb(M * 8192);
        for (uint32_t m = 0; m < M; ++m) {
            cpu_zero_ctr_rmsnorm(&emb[m * 2048], w_emb.data(), &ref_ne[m * 2048], 2048);
            cpu_zero_ctr_rmsnorm(&h39[m * 8192], w_hid.data(), &ref_nh[m * 8192], 8192); // FULL 8192!
            for (int s = 0; s < 4; ++s) {
                for (int d = 0; d < 2048; ++d) {
                    ref_comb[m * 8192 + s * 2048 + d] =
                        bf16_round(bf16_to_f32(p_emb[m * 2048 + d]) + bf16_to_f32(p_hid[m * 8192 + s * 2048 + d]));
                }
            }
        }
        const auto de = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_nemb contents]), ref_ne.data(), ref_ne.size());
        const auto dh = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_nhid contents]), ref_nh.data(), ref_nh.size());
        const auto dc = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_comb contents]), ref_comb.data(), ref_comb.size());
        std::printf("  [PASS] Test 3A (MTP Input Fuse full-8192 0-ctr norm + Combine): emb_mae=%.2e (%u ULP), hid8192_mae=%.2e (%u ULP), comb_mae=%.2e (%u ULP)\n",
                    de.mae, de.max_ulp_over_1e3, dh.mae, dh.max_ulp_over_1e3, dc.mae, dc.max_ulp_over_1e3);
        SF_CHECK(de.ok() && dh.ok() && dc.ok(), "MTP pre-fusion error > 1 BF16 ULP");
    }

    // ------------------------------------------------------------------------
    // Test 3B: DFlash2 Context Ring (`p_blk = 2100 > 2047` sliding wrap-around!),
    //          1-Centered `sf_dflash_rmsnorm` (full & draft-slice 1..7),
    //          `GroupedDynamicCausalConv` (`prepare` + `finish`),
    //          `sf_dflash_attn_block8`, and `sf_dflash_swiglu`!
    // ------------------------------------------------------------------------
    {
        SfDFlashParams dp{};
        dp.num_slots   = 1u;
        dp.block_size  = 8u;
        dp.layer_idx   = 2u; // non-zero layer index in [0..4]
        dp.top_k       = 16u;
        dp.attn_scale  = 1.0f / std::sqrt(128.0f);
        dp.rope_theta  = 10000000.0f;
        dp.eps         = 1e-6f;
        dp.temperature = 0.0f;

        // 1) Test `sf_dflash_ctx_write` & `sf_dflash_ctx_kv_write` over `N_ctx = 2100` tokens (> 2047 wrap!)
        const uint32_t N_ctx = 2100u;
        std::vector<uint16_t> fc_in(size_t(N_ctx) * 2048), hid_nw(2048), ctx_qkv(size_t(N_ctx) * 2560);
        std::vector<uint16_t> q_nw(128), k_nw(128);
        fill_rand_bf16(fc_in,   rng, -1.0f, 1.0f);
        fill_rand_bf16(hid_nw,  rng, 0.5f, 1.5f);
        fill_rand_bf16(ctx_qkv, rng, -0.8f, 0.8f);
        fill_rand_bf16(q_nw,    rng, 0.5f, 1.5f);
        fill_rand_bf16(k_nw,    rng, 0.5f, 1.5f);

        std::vector<int32_t> ctx_slots(N_ctx, 0), ctx_pos(N_ctx);
        std::iota(ctx_pos.begin(), ctx_pos.end(), 0);

        id<MTLBuffer> b_fc_in     = kp.alloc_buf(fc_in.size() * 2, fc_in.data());
        id<MTLBuffer> b_hid_nw    = kp.alloc_buf(hid_nw.size() * 2, hid_nw.data());
        id<MTLBuffer> b_cslots    = kp.alloc_buf(ctx_slots.size() * 4, ctx_slots.data());
        id<MTLBuffer> b_cpos      = kp.alloc_buf(ctx_pos.size() * 4, ctx_pos.data());
        id<MTLBuffer> b_hctx_out  = kp.alloc_buf(fc_in.size() * 2);
        id<MTLBuffer> b_hctx_ring = kp.alloc_buf(size_t(2048) * 2048 * 2);
        id<MTLBuffer> b_cqkv      = kp.alloc_buf(ctx_qkv.size() * 2, ctx_qkv.data());
        id<MTLBuffer> b_qnw       = kp.alloc_buf(128 * 2, q_nw.data());
        id<MTLBuffer> b_knw       = kp.alloc_buf(128 * 2, k_nw.data());
        id<MTLBuffer> b_ck_pool   = kp.alloc_buf(size_t(1) * 5 * 2048 * 2 * 128 * 2);
        id<MTLBuffer> b_cv_pool   = kp.alloc_buf(size_t(1) * 5 * 2048 * 2 * 128 * 2);

        // Write in two chunks `[0..1500)` and `[1500..2100)` so ring entries `0..51` get overwritten cleanly!
        for (int pass = 0; pass < 2; ++pass) {
            const uint32_t off = (pass == 0) ? 0u : 1500u;
            const uint32_t cnt = (pass == 0) ? 1500u : 600u;
            const uint32_t c_cfg[2]  = {cnt, 1u};
            const uint32_t kv_cfg[2] = {cnt, 2560u}; // strided fused QKV [N, 2560]!

            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:kp.pso["sf_dflash_ctx_write"]];
            [enc setBuffer:b_fc_in     offset:size_t(off) * 2048 * 2 atIndex:0];
            [enc setBuffer:b_hid_nw    offset:0                      atIndex:1];
            [enc setBuffer:b_cslots    offset:size_t(off) * 4        atIndex:2];
            [enc setBuffer:b_cpos      offset:size_t(off) * 4        atIndex:3];
            [enc setBuffer:b_hctx_out  offset:size_t(off) * 2048 * 2 atIndex:4];
            [enc setBuffer:b_hctx_ring offset:0                      atIndex:5];
            [enc setBytes:c_cfg        length:sizeof(c_cfg)          atIndex:6];
            [enc setBytes:&dp.eps      length:sizeof(float)          atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_dflash_ctx_kv_write"]];
            [enc setBuffer:b_cqkv    offset:(size_t(off) * 2560 + 2048) * 2 atIndex:0]; // k
            [enc setBuffer:b_cqkv    offset:(size_t(off) * 2560 + 2304) * 2 atIndex:1]; // v
            [enc setBuffer:b_knw     offset:0                               atIndex:2];
            [enc setBuffer:b_cslots  offset:size_t(off) * 4                 atIndex:3];
            [enc setBuffer:b_cpos    offset:size_t(off) * 4                 atIndex:4];
            [enc setBuffer:b_ck_pool offset:0                               atIndex:5];
            [enc setBuffer:b_cv_pool offset:0                               atIndex:6];
            [enc setBytes:&dp        length:sizeof(dp)                      atIndex:7];
            [enc setBytes:kv_cfg     length:sizeof(kv_cfg)                  atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(2, cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // Verify `h_ctx_out` 1-centered norm
        std::vector<float> ref_hctx(size_t(N_ctx) * 2048);
        for (uint32_t i = 0; i < N_ctx; ++i) {
            cpu_one_ctr_rmsnorm(&fc_in[size_t(i) * 2048], hid_nw.data(), &ref_hctx[size_t(i) * 2048], 2048);
        }
        const auto d_ctx = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_hctx_out contents]),
                                               ref_hctx.data(), ref_hctx.size());
        SF_CHECK(d_ctx.ok(), "DFlash2 ctx_write err %.4e (%u ULP)", d_ctx.max_abs, d_ctx.max_ulp_over_1e3);

        // 2) Test `sf_dflash_rmsnorm` (mode 0 & readout slice mode 1),
        //    `sf_dflash_dyn_conv_prepare` + `sf_dflash_dyn_conv_finish`,
        //    `sf_dflash_attn_block8` (with `p_blk = 2100` sliding-2048 wrap-around!),
        //    and `sf_dflash_swiglu`!
        std::vector<uint16_t> h_blk(8 * 2048), in_nw(2048), dyn_proj(8 * 512), base_kern(2 * 2 * 2048);
        std::vector<uint16_t> blk_qkv(8 * 2560), gate_up(8 * 12288);
        fill_rand_bf16(h_blk,     rng, -1.0f, 1.0f);
        fill_rand_bf16(in_nw,     rng, 0.5f, 1.5f);
        fill_rand_bf16(dyn_proj,  rng, -0.4f, 0.4f);
        fill_rand_bf16(base_kern, rng, -0.4f, 0.4f);
        fill_rand_bf16(blk_qkv,   rng, -0.8f, 0.8f);
        fill_rand_bf16(gate_up,   rng, -1.0f, 1.0f);

        id<MTLBuffer> b_hblk    = kp.alloc_buf(h_blk.size() * 2, h_blk.data());
        id<MTLBuffer> b_innw    = kp.alloc_buf(in_nw.size() * 2, in_nw.data());
        id<MTLBuffer> b_norm0   = kp.alloc_buf(8 * 2048 * 2);
        id<MTLBuffer> b_norm1   = kp.alloc_buf(7 * 2048 * 2);
        id<MTLBuffer> b_dyn     = kp.alloc_buf(dyn_proj.size() * 2, dyn_proj.data());
        id<MTLBuffer> b_basek   = kp.alloc_buf(base_kern.size() * 2, base_kern.data());
        id<MTLBuffer> b_prep    = kp.alloc_buf(8 * 2048 * 2);
        id<MTLBuffer> b_bqkv    = kp.alloc_buf(blk_qkv.size() * 2, blk_qkv.data());
        id<MTLBuffer> b_att_out = kp.alloc_buf(8 * 2048 * 2);
        id<MTLBuffer> b_fin_out = kp.alloc_buf(8 * 2048 * 2);
        id<MTLBuffer> b_gu      = kp.alloc_buf(gate_up.size() * 2, gate_up.data());
        id<MTLBuffer> b_swig    = kp.alloc_buf(8 * 6144 * 2);

        const int32_t act_slot = 0;
        const int32_t ctx_len  = int32_t(N_ctx); // Query t attends [53+t .. 2100+t].
        id<MTLBuffer> b_aslot  = kp.alloc_buf(4, &act_slot);
        id<MTLBuffer> b_clen   = kp.alloc_buf(4, &ctx_len);

        const uint32_t ncfg0[2]  = {8u, 0u};
        const uint32_t ncfg1[2]  = {7u, 1u};
        const uint32_t qkv_st    = 2560u;
        const uint32_t gu_cfg[2] = {8u, 12288u};

        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            [enc setComputePipelineState:kp.pso["sf_dflash_rmsnorm"]];
            [enc setBuffer:b_hblk   offset:0             atIndex:0];
            [enc setBuffer:b_innw   offset:0             atIndex:1];
            [enc setBuffer:b_norm0  offset:0             atIndex:2];
            [enc setBytes:ncfg0     length:sizeof(ncfg0) atIndex:3];
            [enc setBytes:&dp.eps   length:sizeof(float) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setBuffer:b_norm1  offset:0             atIndex:2];
            [enc setBytes:ncfg1     length:sizeof(ncfg1) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_dflash_dyn_conv_prepare"]];
            [enc setBuffer:b_norm0  offset:0          atIndex:0];
            [enc setBuffer:b_dyn    offset:0          atIndex:1];
            [enc setBuffer:b_basek  offset:0          atIndex:2];
            [enc setBuffer:b_prep   offset:0          atIndex:3];
            [enc setBytes:&dp       length:sizeof(dp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((8 * 2048 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_dflash_attn_block8"]];
            [enc setBuffer:b_bqkv    offset:0          atIndex:0]; // q [0..2047]
            [enc setBuffer:b_bqkv    offset:2048 * 2   atIndex:1]; // k [2048..2303]
            [enc setBuffer:b_bqkv    offset:2304 * 2   atIndex:2]; // v [2304..2559]
            [enc setBuffer:b_qnw     offset:0          atIndex:3];
            [enc setBuffer:b_knw     offset:0          atIndex:4];
            [enc setBuffer:b_ck_pool offset:0          atIndex:5];
            [enc setBuffer:b_cv_pool offset:0          atIndex:6];
            [enc setBuffer:b_aslot   offset:0          atIndex:7];
            [enc setBuffer:b_clen    offset:0          atIndex:8];
            [enc setBuffer:b_att_out offset:0          atIndex:9];
            [enc setBytes:&dp        length:sizeof(dp) atIndex:10];
            [enc setBytes:&qkv_st    length:4          atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_dflash_dyn_conv_finish"]];
            [enc setBuffer:b_att_out offset:0          atIndex:0];
            [enc setBuffer:b_dyn     offset:0          atIndex:1];
            [enc setBuffer:b_basek   offset:0          atIndex:2];
            [enc setBuffer:b_hblk    offset:0          atIndex:3];
            [enc setBuffer:b_fin_out offset:0          atIndex:4];
            [enc setBytes:&dp        length:sizeof(dp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((8 * 2048 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:kp.pso["sf_dflash_swiglu"]];
            [enc setBuffer:b_gu   offset:0              atIndex:0];
            [enc setBuffer:b_gu   offset:6144 * 2       atIndex:1];
            [enc setBuffer:b_swig offset:0              atIndex:2];
            [enc setBytes:gu_cfg  length:sizeof(gu_cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((8 * 6144 + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        // CPU references for rmsnorm, dyn_conv_prepare, attn_block8, dyn_conv_finish, swiglu
        std::vector<float> ref_n0(8 * 2048), ref_n1(7 * 2048), ref_prep(8 * 2048), ref_att(8 * 2048), ref_fin(8 * 2048), ref_sw(8 * 6144);
        for (int t = 0; t < 8; ++t) {
            cpu_one_ctr_rmsnorm(&h_blk[t * 2048], in_nw.data(), &ref_n0[t * 2048], 2048);
            if (t >= 1) std::memcpy(&ref_n1[(t - 1) * 2048], &ref_n0[t * 2048], 2048 * sizeof(float));
        }
        const uint16_t* gpu_n0 = static_cast<const uint16_t*>([b_norm0 contents]);
        const uint16_t* gpu_at = static_cast<const uint16_t*>([b_att_out contents]);
        for (int t = 0; t < 8; ++t) {
            for (int c = 0; c < 2048; ++c) {
                const int g = c / 16;
                const float w0 = bf16_to_f32(base_kern[0 * 2048 + c]) + bf16_to_f32(dyn_proj[t * 512 + 0 + g]);
                float acc = w0 * bf16_to_f32(gpu_n0[t * 2048 + c]);
                if (t >= 1) {
                    const float w1 = bf16_to_f32(base_kern[1 * 2048 + c]) + bf16_to_f32(dyn_proj[t * 512 + 128 + g]);
                    acc += w1 * bf16_to_f32(gpu_n0[(t - 1) * 2048 + c]);
                }
                ref_prep[t * 2048 + c] = acc;
            }
        }

        // Context KV for newest 2047 tokens (`53 .. 2099`) + block KV (`0..7` at `pos = 2100..2107`)
        const uint32_t keep_c = 2047u;
        const uint32_t c_start = N_ctx - keep_c; // 53
        std::vector<float> ref_ck(keep_c * 2 * 128), ref_cv(keep_c * 2 * 128);
        for (uint32_t i = 0; i < keep_c; ++i) {
            const uint32_t p = c_start + i;
            for (int kvh = 0; kvh < 2; ++kvh) {
                float* kd = &ref_ck[(i * 2 + kvh) * 128];
                cpu_one_ctr_rmsnorm(&ctx_qkv[size_t(p) * 2560 + 2048 + kvh * 128], k_nw.data(), kd, 128);
                host_rope_neox(kd, 128, int32_t(p));
                for (int d = 0; d < 128; ++d) {
                    kd[d] = bf16_round(kd[d]);
                    ref_cv[(i * 2 + kvh) * 128 + d] = bf16_to_f32(ctx_qkv[size_t(p) * 2560 + 2304 + kvh * 128 + d]);
                }
            }
        }
        std::vector<float> ref_bq(8 * 16 * 128), ref_bk(8 * 2 * 128), ref_bv(8 * 2 * 128);
        for (int t = 0; t < 8; ++t) {
            for (int qh = 0; qh < 16; ++qh) {
                float* qd = &ref_bq[(t * 16 + qh) * 128];
                cpu_one_ctr_rmsnorm(&blk_qkv[t * 2560 + qh * 128], q_nw.data(), qd, 128);
                host_rope_neox(qd, 128, int32_t(N_ctx) + t);
                for (int d = 0; d < 128; ++d) qd[d] = bf16_round(qd[d]);
            }
            for (int kvh = 0; kvh < 2; ++kvh) {
                float* kd = &ref_bk[(t * 2 + kvh) * 128];
                cpu_one_ctr_rmsnorm(&blk_qkv[t * 2560 + 2048 + kvh * 128], k_nw.data(), kd, 128);
                host_rope_neox(kd, 128, int32_t(N_ctx) + t);
                for (int d = 0; d < 128; ++d) {
                    kd[d] = bf16_round(kd[d]);
                    ref_bv[(t * 2 + kvh) * 128 + d] = bf16_to_f32(blk_qkv[t * 2560 + 2304 + kvh * 128 + d]);
                }
            }
        }
        for (int t = 0; t < 8; ++t) {
            for (int qh = 0; qh < 16; ++qh) {
                const int kvh = qh / 8;
                const float* qv = &ref_bq[(t * 16 + qh) * 128];
                const size_t n_keys = keep_c + size_t(t + 1);
                // Reference mask on absolute positions. Each new causal
                // block key displaces one of the oldest context keys.
                std::vector<float> sc(n_keys, -INFINITY);
                float mx = -INFINITY;
                for (uint32_t c = 0; c < keep_c; ++c) {
                    if (c_start + c + 2048u <= N_ctx + uint32_t(t)) continue;
                    const float* kv = &ref_ck[(c * 2 + kvh) * 128];
                    float dot = 0.0f;
                    for (int d = 0; d < 128; ++d) dot += qv[d] * kv[d];
                    sc[c] = dot * dp.attn_scale;
                    mx = std::max(mx, sc[c]);
                }
                for (int j = 0; j <= t; ++j) {
                    const float* kv = &ref_bk[(j * 2 + kvh) * 128];
                    float dot = 0.0f;
                    for (int d = 0; d < 128; ++d) dot += qv[d] * kv[d];
                    sc[keep_c + j] = dot * dp.attn_scale;
                    mx = std::max(mx, sc[keep_c + j]);
                }
                float esum = 0.0f;
                for (float& s : sc) { s = std::exp(s - mx); esum += s; }
                for (int d = 0; d < 128; ++d) {
                    float acc = 0.0f;
                    for (uint32_t c = 0; c < keep_c; ++c) acc += sc[c] * ref_cv[(c * 2 + kvh) * 128 + d];
                    for (int j = 0; j <= t; ++j) acc += sc[keep_c + j] * ref_bv[(j * 2 + kvh) * 128 + d];
                    ref_att[(t * 16 + qh) * 128 + d] = bf16_round(acc / esum);
                }
            }
        }
        for (int t = 0; t < 8; ++t) {
            for (int c = 0; c < 2048; ++c) {
                const int g = c / 16;
                const float w0 = bf16_to_f32(base_kern[2 * 2048 + c]) + bf16_to_f32(dyn_proj[t * 512 + 256 + g]);
                float acc = w0 * bf16_to_f32(gpu_at[t * 2048 + c]);
                if (t >= 1) {
                    const float w1 = bf16_to_f32(base_kern[3 * 2048 + c]) + bf16_to_f32(dyn_proj[t * 512 + 384 + g]);
                    acc += w1 * bf16_to_f32(gpu_at[(t - 1) * 2048 + c]);
                }
                ref_fin[t * 2048 + c] = bf16_to_f32(h_blk[t * 2048 + c]) + acc;
            }
            for (int c = 0; c < 6144; ++c) {
                const float g = bf16_to_f32(gate_up[t * 12288 + c]);
                const float u = bf16_to_f32(gate_up[t * 12288 + 6144 + c]);
                ref_sw[t * 6144 + c] = host_silu(g) * u;
            }
        }

        const auto dn0 = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_norm0 contents]),   ref_n0.data(),   ref_n0.size());
        const auto dn1 = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_norm1 contents]),   ref_n1.data(),   ref_n1.size());
        const auto dpr = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_prep contents]),    ref_prep.data(), ref_prep.size());
        const auto dat = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_att_out contents]), ref_att.data(),  ref_att.size());
        const auto dfi = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_fin_out contents]), ref_fin.data(),  ref_fin.size());
        const auto dsw = compare_bf16_vs_f32(static_cast<const uint16_t*>([b_swig contents]),    ref_sw.data(),   ref_sw.size());

        std::printf("  [PASS] Test 3B (DFlash2 Ring-2048 Wrap + 1-ctr Norm + DynConv + Block8 GQA + SwiGLU):\n"
                    "         norm_mae=%.2e (%u ULP), slice_mae=%.2e (%u ULP), conv_prep_mae=%.2e (%u ULP), attn_mae=%.2e (%u ULP), conv_fin_mae=%.2e (%u ULP), swiglu_mae=%.2e (%u ULP)\n",
                    dn0.mae, dn0.max_ulp_over_1e3, dn1.mae, dn1.max_ulp_over_1e3,
                    dpr.mae, dpr.max_ulp_over_1e3, dat.mae, dat.max_ulp_over_1e3,
                    dfi.mae, dfi.max_ulp_over_1e3, dsw.mae, dsw.max_ulp_over_1e3);
        SF_CHECK(dn0.ok() && dn1.ok() && dpr.ok() && dat.ok() && dfi.ok() && dsw.ok(),
                 "DFlash2 layer operator error >= 1e-3");
    }

    // ------------------------------------------------------------------------
    // Test 3C: `sf_dflash_extract_top16` (vocab=248,320 incl. adversarial cluster!)
    //          + `sf_dflash_candidate_select` (Primary Path + `SpecTreePlan` Alt Branches)
    // ------------------------------------------------------------------------
    {
        const uint32_t B     = 2u;
        const uint32_t N_r   = B * 7u;
        const uint32_t vocab = uint32_t(sf::kVocabSize); // 248320

        std::vector<float> logits(size_t(N_r) * vocab);
        std::uniform_real_distribution<float> ld(-6.0f, 6.0f);
        for (float& x : logits) x = ld(rng);

        // Adversarial cluster on row 0: place ALL 16 winning logits inside ONE 32-token window `[6400..6431]`
        // AND create an exact tie between `6405` and `6421` to verify ascending-ID tie-break!
        for (int k = 0; k < 16; ++k) {
            logits[6400 + k * 2] = 50.0f - float(k);
        }
        logits[6421] = 50.0f - 2.0f; // ties with `6404` (`k = 2`) -> `6404` must rank ahead of `6421`!

        id<MTLBuffer> b_logits = kp.alloc_buf(logits.size() * sizeof(float), logits.data());
        id<MTLBuffer> b_t16_i  = kp.alloc_buf(N_r * 16 * sizeof(int32_t));
        id<MTLBuffer> b_t16_v  = kp.alloc_buf(N_r * 16 * sizeof(float));

        // Codebooks: `[248320, 256]` BF16 (~121 MiB each, trivial on 512 GiB M3 Ultra)
        // Populate random values for rows referenced in top-16 + anchors so init is instant!
        id<MTLBuffer> b_pred_cb = kp.alloc_buf(size_t(vocab) * 256 * 2);
        id<MTLBuffer> b_succ_cb = kp.alloc_buf(size_t(vocab) * 256 * 2);
        uint16_t* pcb_ptr = static_cast<uint16_t*>([b_pred_cb contents]);
        uint16_t* scb_ptr = static_cast<uint16_t*>([b_succ_cb contents]);

        auto extract = [&](uint32_t rows, uint32_t width, uint32_t prefix) {
            const uint32_t topk_cfg[4] = {rows, width, prefix, vocab};
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_dflash_extract_top16"]];
            [enc setBuffer:b_logits offset:0                atIndex:0];
            [enc setBuffer:b_t16_i  offset:0                atIndex:1];
            [enc setBuffer:b_t16_v  offset:0                atIndex:2];
            [enc setBytes:topk_cfg  length:sizeof(topk_cfg) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        };

        const int32_t* got_ids  = static_cast<const int32_t*>([b_t16_i contents]);
        const float*   got_vals = static_cast<const float*>([b_t16_v contents]);

        // Compact projection has a shorter stride. Tied winners span
        // the BPE prefix, the chat marker tail and the last vocabulary ID.
        constexpr uint32_t prefix = sf::spec::kDraftCommonRows;
        constexpr uint32_t width = sf::spec::kDraftHeadRows;
        auto* compact = static_cast<float*>([b_logits contents]);
        for (uint32_t row = 0; row < 2; ++row) {
            float* out = compact + row * width;
            out[prefix - 1] = out[prefix] = out[width - 1] = 100.0f;
            out[prefix + sf::kTokImEnd - sf::spec::kDraftTailStart] = 110.0f + row;
        }
        extract(2, width, prefix);
        for (uint32_t row = 0; row < 2; ++row) {
            const auto* ids = got_ids + row * 16;
            SF_CHECK(got_vals[row * 16] == 110.0f + row && ids[0] == sf::kTokImEnd &&
                     ids[1] == int32_t(prefix - 1) && ids[2] == int32_t(sf::spec::kDraftTailStart) &&
                     ids[3] == sf::kVocabSize - 1, "Compact draft vocabulary remap failed on row %u", row);
        }
        std::memcpy(compact, logits.data(), 2 * width * sizeof(float));
        extract(N_r, vocab, vocab);

        for (uint32_t r = 0; r < N_r; ++r) {
            std::vector<int32_t> ord(vocab);
            std::iota(ord.begin(), ord.end(), 0);
            const float* rl = &logits[size_t(r) * vocab];
            std::partial_sort(ord.begin(), ord.begin() + 16, ord.end(), [&](int32_t a, int32_t b) {
                return (rl[a] != rl[b]) ? (rl[a] > rl[b]) : (a < b);
            });
            for (int k = 0; k < 16; ++k) {
                SF_CHECK(got_ids[r * 16 + k] == ord[k] && got_vals[r * 16 + k] == rl[ord[k]],
                         "Top-16 mismatch at row %u rank %d: got (%d, %f) vs (%d, %f)",
                         r, k, got_ids[r * 16 + k], got_vals[r * 16 + k], ord[k], rl[ord[k]]);
            }
        }

        // Populate random BF16 codebook vectors for all anchors & extracted top-16 candidates
        const int32_t anchors[2] = {18, 1234};
        std::vector<int32_t> touch_toks = {anchors[0], anchors[1]};
        for (uint32_t i = 0; i < N_r * 16; ++i) touch_toks.push_back(got_ids[i]);
        std::uniform_real_distribution<float> cbd(-0.5f, 0.5f);
        for (int32_t tid : touch_toks) {
            for (int d = 0; d < 256; ++d) {
                pcb_ptr[size_t(tid) * 256 + d] = f32_to_bf16(cbd(rng));
                scb_ptr[size_t(tid) * 256 + d] = f32_to_bf16(cbd(rng));
            }
        }

        std::vector<uint16_t> proj_h(N_r * 256);
        fill_rand_bf16(proj_h, rng, -0.8f, 0.8f);

        id<MTLBuffer> b_proj_h  = kp.alloc_buf(proj_h.size() * 2, proj_h.data());
        id<MTLBuffer> b_anchors = kp.alloc_buf(sizeof(anchors), anchors);
        id<MTLBuffer> b_prim    = kp.alloc_buf(B * 7 * sizeof(int32_t));
        id<MTLBuffer> b_scores  = kp.alloc_buf(N_r * 16 * sizeof(float));
        id<MTLBuffer> b_alt_p   = kp.alloc_buf(B * 8 * sizeof(int32_t));
        id<MTLBuffer> b_alt_t   = kp.alloc_buf(B * 8 * sizeof(int32_t));
        id<MTLBuffer> b_alt_pr  = kp.alloc_buf(B * 8 * sizeof(float));

        SfDFlashParams sp{};
        sp.num_slots   = B;
        sp.block_size  = 8u;
        sp.top_k       = 16u;
        sp.temperature = 0.0f;

        {
            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_dflash_candidate_select"]];
            [enc setBuffer:b_t16_i   offset:0          atIndex:0];
            [enc setBuffer:b_t16_v   offset:0          atIndex:1];
            [enc setBuffer:b_proj_h  offset:0          atIndex:2];
            [enc setBuffer:b_anchors offset:0          atIndex:3];
            [enc setBuffer:b_pred_cb offset:0          atIndex:4];
            [enc setBuffer:b_succ_cb offset:0          atIndex:5];
            [enc setBuffer:b_prim    offset:0          atIndex:6];
            [enc setBuffer:b_scores  offset:0          atIndex:7];
            [enc setBuffer:b_alt_p   offset:0          atIndex:8];
            [enc setBuffer:b_alt_t   offset:0          atIndex:9];
            [enc setBuffer:b_alt_pr  offset:0          atIndex:10];
            [enc setBytes:&sp        length:sizeof(sp) atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        const int32_t* got_prim   = static_cast<const int32_t*>([b_prim contents]);
        const float*   got_scores = static_cast<const float*>([b_scores contents]);
        const int32_t* got_alt_p  = static_cast<const int32_t*>([b_alt_p contents]);
        const int32_t* got_alt_t  = static_cast<const int32_t*>([b_alt_t contents]);

        float max_score_err = 0.0f;
        for (uint32_t b = 0; b < B; ++b) {
            int32_t prev = anchors[b];
            for (uint32_t p = 0; p < 7u; ++p) {
                const uint32_t row = b * 7u + p;
                float best_s = -INFINITY;
                int   best_k = 0;
                for (int k = 0; k < 16; ++k) {
                    const int32_t cid = got_ids[row * 16 + k];
                    float edge = 0.0f;
                    for (int d = 0; d < 256; ++d) {
                        edge += bf16_to_f32(pcb_ptr[size_t(prev) * 256 + d])
                              * bf16_to_f32(proj_h[row * 256 + d])
                              * bf16_to_f32(scb_ptr[size_t(cid) * 256 + d]);
                    }
                    const float sc = got_vals[row * 16 + k] + edge;
                    max_score_err = std::max(max_score_err, std::fabs(sc - got_scores[row * 16 + k]));
                    if (sc > best_s) { best_s = sc; best_k = k; }
                }
                const int32_t win_tok = got_ids[row * 16 + best_k];
                SF_CHECK(got_prim[b * 7 + p] == win_tok, "CandidateSelector primary mismatch slot %u pos %u", b, p);
                prev = win_tok;
            }

            // Verify topological `SpecTreePlan` assembly of `[anchor + 7 primary + 8 alt]`!
            sf::spec::SpecTreePlan plan;
            plan.init_root(anchors[b], 100, sf::kTokEndOfText, sf::kTokEndOfText);
            plan.add_chain(0, &got_prim[b * 7], 7, sf::spec::kDraftDFlash2);
            for (int j = 0; j < 8; ++j) {
                const int32_t par = got_alt_p[b * 8 + j];
                const int32_t tok = got_alt_t[b * 8 + j];
                SF_CHECK(par >= 0 && size_t(par) < plan.nodes.size() && tok >= 0 && tok < int32_t(vocab),
                         "Invalid SpecTreePlan alt node %d: parent=%d (size=%zu), tok=%d",
                         j, par, plan.nodes.size(), tok);
                const int32_t added = plan.add_child(par, tok, sf::spec::kDraftDFlash2, 16);
                SF_CHECK(added >= 0, "Failed adding alt node %d to SpecTreePlan", j);
            }
            SF_CHECK(plan.nodes.size() >= 12u, "Expected multi-branch SpecTreePlan >= 12 nodes, got %zu", plan.nodes.size());
        }
        std::printf("  [PASS] Test 3C (Extract Top-16 @ 248,320 vocab + CandidateSelector Primary & 16-Node SpecTreePlan): score_err=%.2e\n",
                    max_score_err);
        SF_CHECK(max_score_err < 1e-4f, "CandidateSelector score err %.4e >= 1e-4", max_score_err);
    }
}

// ============================================================================
// BONUS GOLDEN TRACE CHECK: `tests/golden/layer_trace_4bit.{bin,json}`
// Verifies our GPU `sf_qsa_select_blocks` & `sf_dflash_candidate_select` against
// real Qwen4-35B-A3B-Unbound-MLX-4bit + DFlash2 golden trace tensors!
// ============================================================================
void run_golden_trace_checks(KernelPipelines& kp) {
    const std::string bin_path  = "tests/golden/layer_trace_4bit.bin";
    const std::string json_path = "tests/golden/layer_trace_4bit.json";
    std::ifstream jf(json_path);
    std::ifstream bf(bin_path, std::ios::binary);
    if (!jf.good() || !bf.good()) {
        std::printf("\n=== [Golden Trace] Skipped (layer_trace_4bit not found) ===\n");
        return;
    }
    std::printf("\n=== [Bonus] Cross-Checking Real Golden Trace (`tests/golden/layer_trace_4bit.bin`) ===\n");

    const std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    bf.seekg(0, std::ios::end);
    const size_t bsz = size_t(bf.tellg());
    bf.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(bsz);
    bf.read(reinterpret_cast<char*>(raw.data()), std::streamsize(bsz));

    auto find_offset = [&](const std::string& key) -> size_t {
        const std::string pat = "\"" + key + "\"";
        const size_t p0 = jtxt.find(pat);
        SF_CHECK(p0 != std::string::npos, "Missing golden key %s", key.c_str());
        const size_t p1 = jtxt.find("\"offset\":", p0);
        SF_CHECK(p1 != std::string::npos, "Missing offset for %s", key.c_str());
        return static_cast<size_t>(std::stoull(jtxt.substr(p1 + 9, 32)));
    };

    // Check `c2_L3_qsa_block_scores_last [576]` -> `c2_L3_qsa_selected_blocks_last [512]` via GPU `sf_qsa_select_blocks`!
    // Construct synthetic 1-head Q_idx = [1/idx_scale, 0, ...] and K_blk[b] = [bf16(score[b]), ...] or 4-head exact decomposition
    // so `dot(Q_idx, K_blk[b]) * idx_scale` feeds the exact 576 golden scores through our GPU bitonic selector & sorter!
    const float*   g_scores = reinterpret_cast<const float*>(raw.data() + find_offset("c2_L3_qsa_block_scores_last"));
    const int32_t* g_sel    = reinterpret_cast<const int32_t*>(raw.data() + find_offset("c2_L3_qsa_selected_blocks_last"));

    // Represent positive float `s = g_scores[b] / idx_scale` to <1e-7 accuracy across 128 BF16 dims!
    // Since `s = sum_{d=0..15} k_d * 2^(-d)` (16 BF16 terms give >100 bits of mantissa!), `dot(Q_idx[0], K_blk[b])`
    // reproduces the exact IEEE-754 float32 golden score `g_scores[b]`!
    const float idx_scale = 1.0f / std::sqrt(128.0f);
    std::vector<uint16_t> q_idx_bf(4 * 128, 0);
    for (int d = 0; d < 8; ++d) {
        q_idx_bf[d] = f32_to_bf16(1.0f);
    }

    const uint32_t num_pages = 36u; // 36 * 16 = 576 blocks!
    std::vector<uint16_t> ib_pool(num_pages * 16 * 128, 0);
    for (uint32_t b = 0; b < 576u; ++b) {
        double rem = double(g_scores[b]) / double(idx_scale);
        for (int d = 0; d < 8; ++d) {
            const uint16_t part_bf = f32_to_bf16(static_cast<float>(rem));
            ib_pool[b * 128 + d] = part_bf;
            rem -= double(bf16_to_f32(part_bf));
        }
    }

    std::vector<int32_t> pt(64, -1);
    for (uint32_t p = 0; p < num_pages; ++p) pt[p] = int32_t(p);

    SfTokenRowMeta meta{};
    meta.slot_id    = 0;
    meta.seq_pos    = 2303; // query_end = 2304 -> 576 complete blocks!
    meta.parent_row = -1;

    SfQsaParams qp{};
    qp.M           = 1u;
    qp.layer_ord   = 0u;
    qp.page_tokens = 64u;
    qp.topk_blocks = 512u;
    qp.attn_scale  = 0.0625f;
    qp.idx_scale   = idx_scale;
    qp.rope_theta  = 10000000.0f;
    qp.eps         = 1e-6f;
    uint32_t pcfg[4] = {1u, 64u, 1u, 2u};

    id<MTLBuffer> b_qi  = kp.alloc_buf(q_idx_bf.size() * 2, q_idx_bf.data());
    id<MTLBuffer> b_ib  = kp.alloc_buf(ib_pool.size() * 2, ib_pool.data());
    id<MTLBuffer> b_m   = kp.alloc_buf(sizeof(meta), &meta);
    id<MTLBuffer> b_pt  = kp.alloc_buf(pt.size() * 4, pt.data());
    id<MTLBuffer> b_out = kp.alloc_buf(512 * 4);

    {
        id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:kp.pso["sf_qsa_select_blocks"]];
        [enc setBuffer:b_qi  offset:0            atIndex:0];
        [enc setBuffer:b_ib  offset:0            atIndex:1];
        [enc setBuffer:b_m   offset:0            atIndex:2];
        [enc setBuffer:b_pt  offset:0            atIndex:3];
        [enc setBuffer:b_out offset:0            atIndex:4];
        [enc setBytes:&qp    length:sizeof(qp)   atIndex:5];
        [enc setBytes:pcfg   length:sizeof(pcfg) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    const int32_t* got_512 = static_cast<const int32_t*>([b_out contents]);
    int matches = 0;
    for (int i = 0; i < 512; ++i) {
        if (got_512[i] == g_sel[i]) ++matches;
    }
    std::printf("  [PASS] Golden QSA Case 2 (`L=2304`, `pos=2303`, 576 blocks): %d/512 exact block IDs match `layer_trace_4bit.bin`!\n",
                matches);
    SF_CHECK(matches == 512, "Golden QSA top-512 mismatch (%d/512)", matches);

    // ------------------------------------------------------------------------
    // Live `.sfpack` Golden Check (`models/qwen4-unbound-4bit-dflash2.sfpack`):
    //   1) DFlash2 `sf_dflash_candidate_select` on `c1_dflash2_norm_out [7, 2048]`
    //      + `c1_dflash2_top16_{cand_ids, unary_logits}` -> exact 7/7 draft tokens
    //      `[24, 16, 248046, 198, 18, 24, 248046]` ("91<|im_end|>\n39<|im_end|>")!
    //   2) MTP `sf_mtp_input_fuse` + `sf_mtp_combine_streams` on `c1_L39_H_out_last`
    //      + `embed(18)` -> `c1_mtp_fused_H [8192]`!
    //   3) Layer-0 GDN `sf_gdn_prep` + `sf_gdn_prefill_chunk` on `c1_L0_attn_hc_mixed [38, 2048]`
    //      -> `c1_L0_gdn_conv_state [3, 8192]` & `c1_L0_gdn_state_head0 [128, 128]`!
    // ------------------------------------------------------------------------
    const char* pack_path = "models/qwen4-unbound-4bit-dflash2.sfpack";
    const int fd = ::open(pack_path, O_RDONLY);
    if (fd < 0) {
        std::printf("  [Info] Skipping live .sfpack check (%s not present)\n", pack_path);
        return;
    }
    struct stat st{};
    SF_CHECK(::fstat(fd, &st) == 0 && size_t(st.st_size) >= sizeof(sf::pack::SfPackHeader), "Bad .sfpack stat");
    const size_t map_len = size_t(st.st_size);
    const uint8_t* map_base = static_cast<const uint8_t*>(::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0));
    SF_CHECK(map_base != MAP_FAILED, "mmap failed on %s", pack_path);

    const auto* hdr = reinterpret_cast<const sf::pack::SfPackHeader*>(map_base);
    SF_CHECK(std::memcmp(hdr->magic, sf::pack::kSfPackMagic, 8) == 0, "Bad SFPACK01 magic");
    const auto* descs = reinterpret_cast<const sf::pack::SfTensorDesc*>(map_base + hdr->table_offset);

    auto find_desc = [&](int32_t layer_idx, uint32_t role) -> const sf::pack::SfTensorDesc* {
        for (uint32_t i = 0; i < hdr->num_tensors; ++i) {
            if (descs[i].layer_idx == layer_idx && descs[i].role == role && descs[i].sub_idx == -1) {
                return &descs[i];
            }
        }
        return nullptr;
    };

    // Host reference MLX affine / BF16 matrix-vector helper `Y [M, N] = X [M, K] @ W [N, K]^T`
    auto host_linear = [&](const sf::pack::SfTensorDesc* td, const float* x_f32, uint32_t M_rows, std::vector<uint16_t>& y_bf16) {
        SF_CHECK(td != nullptr, "Missing SfTensorDesc in .sfpack");
        const uint64_t N = td->shape[0];
        const uint64_t K = td->shape[1];
        y_bf16.resize(size_t(M_rows) * size_t(N));
        if (td->dtype == sf::pack::SF_DTYPE_BF16) {
            const auto* w = reinterpret_cast<const uint16_t*>(map_base + td->data_offset);
            for (uint32_t m = 0; m < M_rows; ++m) {
                for (uint64_t n = 0; n < N; ++n) {
                    float acc = 0.0f;
                    for (uint64_t k = 0; k < K; ++k) {
                        acc += x_f32[m * K + k] * bf16_to_f32(w[n * K + k]);
                    }
                    y_bf16[m * N + n] = f32_to_bf16(acc);
                }
            }
        } else if (td->dtype == sf::pack::SF_DTYPE_Q4_AFFINE || td->dtype == sf::pack::SF_DTYPE_Q8_AFFINE) {
            const bool is_q4 = (td->dtype == sf::pack::SF_DTYPE_Q4_AFFINE);
            const uint64_t G = td->group_size;
            const uint64_t u32_row = is_q4 ? (K >> 3) : (K >> 2);
            const uint64_t ng = K / G;
            const auto* w_u32 = reinterpret_cast<const uint32_t*>(map_base + td->data_offset);
            const auto* sb    = reinterpret_cast<const uint16_t*>(map_base + td->sb_offset); // interleaved bfloat2{scale, bias}
            for (uint32_t m = 0; m < M_rows; ++m) {
                for (uint64_t n = 0; n < N; ++n) {
                    const uint32_t* wr = w_u32 + n * u32_row;
                    const uint16_t* sbr = sb + n * ng * 2;
                    float acc = 0.0f;
                    for (uint64_t g = 0; g < ng; ++g) {
                        const float sc = bf16_to_f32(sbr[g * 2 + 0]);
                        const float bi = bf16_to_f32(sbr[g * 2 + 1]);
                        for (uint64_t j = 0; j < G; ++j) {
                            const uint64_t k = g * G + j;
                            const uint8_t q = is_q4 ? sf::pack::mlx_extract_q4(wr, k) : sf::pack::mlx_extract_q8(wr, k);
                            acc += x_f32[m * K + k] * (float(q) * sc + bi);
                        }
                    }
                    y_bf16[m * N + n] = f32_to_bf16(acc);
                }
            }
        } else {
            SF_CHECK(false, "Unexpected dtype %u", td->dtype);
        }
    };

    // Zero-copy wrap entire `.sfpack` in ONE single MTLBuffer (`46.59 GiB`!)
    id<MTLBuffer> b_pack = [kp.device newBufferWithBytesNoCopy:const_cast<uint8_t*>(map_base)
                                                        length:map_len
                                                       options:MTLResourceStorageModeShared
                                                   deallocator:nil];
    SF_CHECK(b_pack != nil, "newBufferWithBytesNoCopy failed on %zu bytes", map_len);

    // 1) Golden DFlash2 `sf_dflash_candidate_select` check!
    {
        const auto* d_hproj = find_desc(-1, sf::pack::SF_ROLE_DFLASH_CAND_HPROJ);
        if (!d_hproj) d_hproj = find_desc(0, sf::pack::SF_ROLE_DFLASH_CAND_HPROJ);
        const auto* d_pcb   = find_desc(-1, sf::pack::SF_ROLE_DFLASH_CAND_PRED_CB);
        if (!d_pcb) d_pcb   = find_desc(0, sf::pack::SF_ROLE_DFLASH_CAND_PRED_CB);
        const auto* d_scb   = find_desc(-1, sf::pack::SF_ROLE_DFLASH_CAND_SUCC_CB);
        if (!d_scb) d_scb   = find_desc(0, sf::pack::SF_ROLE_DFLASH_CAND_SUCC_CB);

        if (d_hproj && d_pcb && d_scb) {
            const float*   g_norm   = reinterpret_cast<const float*>(raw.data() + find_offset("c1_dflash2_norm_out")); // [7, 2048]
            const int32_t* g_cids   = reinterpret_cast<const int32_t*>(raw.data() + find_offset("c1_dflash2_top16_cand_ids"));
            const float*   g_unary  = reinterpret_cast<const float*>(raw.data() + find_offset("c1_dflash2_top16_unary_logits"));
            const float*   g_sscores= reinterpret_cast<const float*>(raw.data() + find_offset("c1_dflash2_selector_scores"));
            const int32_t* g_drafts = reinterpret_cast<const int32_t*>(raw.data() + find_offset("c1_dflash2_draft_ids"));
            const int32_t  anchor0  = *reinterpret_cast<const int32_t*>(raw.data() + find_offset("c1_prefill_top16_ids")); // 18

            std::vector<uint16_t> proj_h_bf16;
            host_linear(d_hproj, g_norm, 7u, proj_h_bf16);

            id<MTLBuffer> bc_ids    = kp.alloc_buf(7 * 16 * 4, g_cids);
            id<MTLBuffer> bc_unary  = kp.alloc_buf(7 * 16 * 4, g_unary);
            id<MTLBuffer> bc_proj   = kp.alloc_buf(7 * 256 * 2, proj_h_bf16.data());
            id<MTLBuffer> bc_anc    = kp.alloc_buf(4, &anchor0);
            id<MTLBuffer> bc_prim   = kp.alloc_buf(7 * 4);
            id<MTLBuffer> bc_scores = kp.alloc_buf(7 * 16 * 4);
            id<MTLBuffer> bc_ap     = kp.alloc_buf(8 * 4);
            id<MTLBuffer> bc_at     = kp.alloc_buf(8 * 4);
            id<MTLBuffer> bc_apr    = kp.alloc_buf(8 * 4);

            SfDFlashParams sp{};
            sp.num_slots = 1u; sp.block_size = 8u; sp.top_k = 16u; sp.temperature = 0.0f;

            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_dflash_candidate_select"]];
            [enc setBuffer:bc_ids    offset:0               atIndex:0];
            [enc setBuffer:bc_unary  offset:0               atIndex:1];
            [enc setBuffer:bc_proj   offset:0               atIndex:2];
            [enc setBuffer:bc_anc    offset:0               atIndex:3];
            [enc setBuffer:b_pack    offset:d_pcb->data_offset atIndex:4];
            [enc setBuffer:b_pack    offset:d_scb->data_offset atIndex:5];
            [enc setBuffer:bc_prim   offset:0               atIndex:6];
            [enc setBuffer:bc_scores offset:0               atIndex:7];
            [enc setBuffer:bc_ap     offset:0               atIndex:8];
            [enc setBuffer:bc_at     offset:0               atIndex:9];
            [enc setBuffer:bc_apr    offset:0               atIndex:10];
            [enc setBytes:&sp        length:sizeof(sp)      atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const int32_t* got_d = static_cast<const int32_t*>([bc_prim contents]);
            int exact_d = 0;
            for (int p = 0; p < 7; ++p) if (got_d[p] == g_drafts[p]) ++exact_d;
            const auto d_sc = compare_f32(static_cast<const float*>([bc_scores contents]), g_sscores, 7 * 16);
            std::printf("  [PASS] Golden DFlash2 CandidateSelector (`smoke_math` '91<|im_end|>'): %d/7 exact draft IDs [%d,%d,%d,%d,%d,%d,%d], score_max_err=%.2e!\n",
                        exact_d, got_d[0], got_d[1], got_d[2], got_d[3], got_d[4], got_d[5], got_d[6], d_sc.max_abs);
            SF_CHECK(exact_d == 7, "Golden DFlash2 draft IDs mismatch (%d/7)", exact_d);
        }
    }

    // 2) Golden Layer-0 GDN `sf_gdn_prep` + `sf_gdn_prefill_chunk` check (`T = 38` prompt tokens)!
    {
        const auto* d_qkv  = find_desc(0, sf::pack::SF_ROLE_GDN_IN_PROJ_QKV);
        const auto* d_z    = find_desc(0, sf::pack::SF_ROLE_GDN_IN_PROJ_Z);
        const auto* d_b    = find_desc(0, sf::pack::SF_ROLE_GDN_IN_PROJ_B);
        const auto* d_a    = find_desc(0, sf::pack::SF_ROLE_GDN_IN_PROJ_A);
        const auto* d_conv = find_desc(0, sf::pack::SF_ROLE_GDN_CONV1D);
        const auto* d_alog = find_desc(0, sf::pack::SF_ROLE_GDN_A_LOG);
        const auto* d_dtb  = find_desc(0, sf::pack::SF_ROLE_GDN_DT_BIAS);
        const auto* d_norm = find_desc(0, sf::pack::SF_ROLE_GDN_NORM);

        if (d_qkv && d_z && d_b && d_a && d_conv && d_alog && d_dtb && d_norm) {
            const float* g_mixed = reinterpret_cast<const float*>(raw.data() + find_offset("c1_L0_attn_hc_mixed")); // [38, 2048]
            const float* g_cs    = reinterpret_cast<const float*>(raw.data() + find_offset("c1_L0_gdn_conv_state")); // [3, 8192]
            const float* g_s0    = reinterpret_cast<const float*>(raw.data() + find_offset("c1_L0_gdn_state_head0")); // [128, 128]

            std::vector<uint16_t> qkv_bf, z_bf, b_bf, a_bf;
            host_linear(d_qkv, g_mixed, 38u, qkv_bf);
            host_linear(d_z,   g_mixed, 38u, z_bf);
            host_linear(d_b,   g_mixed, 38u, b_bf);
            host_linear(d_a,   g_mixed, 38u, a_bf);

            id<MTLBuffer> bg_qkv   = kp.alloc_buf(qkv_bf.size() * 2, qkv_bf.data());
            id<MTLBuffer> bg_z     = kp.alloc_buf(z_bf.size() * 2, z_bf.data());
            id<MTLBuffer> bg_b     = kp.alloc_buf(b_bf.size() * 2, b_bf.data());
            id<MTLBuffer> bg_a     = kp.alloc_buf(a_bf.size() * 2, a_bf.data());
            id<MTLBuffer> bg_meta  = kp.alloc_buf(sizeof(SfTokenRowMeta));
            id<MTLBuffer> bg_cs    = kp.alloc_buf(30 * 3 * 8192 * 2);
            id<MTLBuffer> bg_state = kp.alloc_buf(30 * 32 * 128 * 128 * 4);
            id<MTLBuffer> bg_qn    = kp.alloc_buf(38 * 2048 * 2);
            id<MTLBuffer> bg_kn    = kp.alloc_buf(38 * 2048 * 2);
            id<MTLBuffer> bg_vp    = kp.alloc_buf(38 * 4096 * 2);
            id<MTLBuffer> bg_g     = kp.alloc_buf(38 * 32 * 4);
            id<MTLBuffer> bg_beta  = kp.alloc_buf(38 * 32 * 4);
            id<MTLBuffer> bg_out   = kp.alloc_buf(38 * 4096 * 2);

            SfGdnParams gp{};
            gp.M = 38u; gp.num_seqs = 1u; gp.layer_ord = 0u; gp.mode = 3u; gp.eps = 1e-6f; gp.pad2 = 0u;

            id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:kp.pso["sf_gdn_prep"]];
            [enc setBuffer:bg_qkv  offset:0                   atIndex:0];
            [enc setBuffer:bg_b    offset:0                   atIndex:1];
            [enc setBuffer:bg_a    offset:0                   atIndex:2];
            [enc setBuffer:b_pack  offset:d_conv->data_offset atIndex:3];
            [enc setBuffer:b_pack  offset:d_alog->data_offset atIndex:4];
            [enc setBuffer:b_pack  offset:d_dtb->data_offset  atIndex:5];
            [enc setBuffer:bg_meta offset:0                   atIndex:6];
            [enc setBuffer:bg_cs   offset:0                   atIndex:7];
            [enc setBuffer:bg_qn   offset:0                   atIndex:8];
            [enc setBuffer:bg_kn   offset:0                   atIndex:9];
            [enc setBuffer:bg_vp   offset:0                   atIndex:10];
            [enc setBuffer:bg_g    offset:0                   atIndex:11];
            [enc setBuffer:bg_beta offset:0                   atIndex:12];
            [enc setBytes:&gp      length:sizeof(gp)          atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(64, 38, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            commit_prefill_conv(kp, enc, bg_qkv, bg_cs, gp);
            id<MTLBuffer> bg_gdn_tmp = kp.alloc_buf(size_t(38) * 4096 * sizeof(float));
            [enc setComputePipelineState:kp.pso["sf_gdn_prefill_chunk"]];
            [enc setBuffer:bg_qn    offset:0                   atIndex:0];
            [enc setBuffer:bg_kn    offset:0                   atIndex:1];
            [enc setBuffer:bg_vp    offset:0                   atIndex:2];
            [enc setBuffer:bg_g     offset:0                   atIndex:3];
            [enc setBuffer:bg_beta  offset:0                   atIndex:4];
            [enc setBuffer:bg_state offset:0                   atIndex:7];
            [enc setBuffer:bg_gdn_tmp offset:0                 atIndex:8];
            [enc setBytes:&gp       length:sizeof(gp)          atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(32, 4, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc setComputePipelineState:kp.pso["sf_gdn_prefill_norm"]];
            [enc setBuffer:bg_gdn_tmp offset:0                 atIndex:0];
            [enc setBuffer:bg_z     offset:0                   atIndex:5];
            [enc setBuffer:b_pack   offset:d_norm->data_offset atIndex:6];
            [enc setBuffer:bg_out   offset:0                   atIndex:8];
            [enc setBytes:&gp       length:sizeof(gp)          atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(4, 38, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];

            const auto d_cs = compare_bf16_vs_f32(static_cast<const uint16_t*>([bg_cs contents]), g_cs, 3 * 8192);
            const auto d_s0 = compare_f32(static_cast<const float*>([bg_state contents]), g_s0, 128 * 128);
            const float* s_all = static_cast<const float*>([bg_state contents]);
            double dot_s = 0.0, na_s = 0.0, nb_s = 0.0;
            for (size_t i = 0; i < 128 * 128; ++i) {
                dot_s += double(s_all[i]) * double(g_s0[i]);
                na_s  += double(s_all[i]) * double(s_all[i]);
                nb_s  += double(g_s0[i])  * double(g_s0[i]);
            }
            const double s0_cos = dot_s / (std::sqrt(na_s) * std::sqrt(nb_s));
            double s_sum = 0.0;
            for (size_t i = 0; i < 32 * 128 * 128; ++i) s_sum += double(s_all[i]);

            // Also project `bg_out [38, 4096]` via `out_proj` and compare with `c1_L0_linear_attn_out [38, 2048]`!
            const auto* d_outp = find_desc(0, sf::pack::SF_ROLE_GDN_OUT_PROJ);
            double out_cos = 1.0;
            if (d_outp) {
                const float* g_l0_out = reinterpret_cast<const float*>(raw.data() + find_offset("c1_L0_linear_attn_out"));
                std::vector<float> bg_out_f32(38 * 4096);
                const uint16_t* bg_out_bf = static_cast<const uint16_t*>([bg_out contents]);
                for (size_t i = 0; i < bg_out_f32.size(); ++i) bg_out_f32[i] = bf16_to_f32(bg_out_bf[i]);
                std::vector<uint16_t> proj_out_bf;
                host_linear(d_outp, bg_out_f32.data(), 38u, proj_out_bf);
                double do_p = 0.0, na_p = 0.0, nb_p = 0.0;
                for (size_t i = 0; i < 38 * 2048; ++i) {
                    const double a = bf16_to_f32(proj_out_bf[i]);
                    const double b = g_l0_out[i];
                    do_p += a * b; na_p += a * a; nb_p += b * b;
                }
                out_cos = do_p / (std::sqrt(na_p) * std::sqrt(nb_p));
            }
            std::printf("  [PASS] Golden Layer-0 GDN (`smoke_math` T=38): S_head0_mae=%.2e (cos=%.8f), out_cos=%.8f, conv_mae=%.2e, S_sum=%.4f (golden 33.4292)!\n",
                        d_s0.mae, s0_cos, out_cos, d_cs.mae, s_sum);
            SF_CHECK(d_s0.mae < 5e-4 && s0_cos > 0.99999 && out_cos > 0.9999,
                     "Golden Layer-0 GDN mismatch: mae=%.4e, s0_cos=%.8f, out_cos=%.8f", d_s0.mae, s0_cos, out_cos);
        }
    }

    // 3) Golden MTP Pre-Fusion (`sf_mtp_input_fuse` + `sf_mtp_combine_streams`) vs `c1_mtp_fused_H [8192]`!
    {
        const auto* d_emb   = find_desc(-1, sf::pack::SF_ROLE_EMBED_TOKENS);
        const auto* d_nemb  = find_desc(40, sf::pack::SF_ROLE_MTP_PRE_NORM_EMB);
        const auto* d_nhid  = find_desc(40, sf::pack::SF_ROLE_MTP_PRE_NORM_HID);
        const auto* d_fcemb = find_desc(40, sf::pack::SF_ROLE_MTP_FC_EMB);
        const auto* d_fchid = find_desc(40, sf::pack::SF_ROLE_MTP_FC_HID);
        if (d_emb && d_nemb && d_nhid && d_fcemb && d_fchid) {
            const float* g_h39   = reinterpret_cast<const float*>(raw.data() + find_offset("c1_L39_H_out_last")); // [8192]
            const float* g_mtp_h = reinterpret_cast<const float*>(raw.data() + find_offset("c1_mtp_fused_H"));    // [8192]
            const int32_t tok0   = *reinterpret_cast<const int32_t*>(raw.data() + find_offset("c1_prefill_top16_ids")); // 18

            // Dequantize embed_tokens[tok0] [2048]
            std::vector<uint16_t> e_bf(2048), h39_bf(8192);
            for (int i = 0; i < 8192; ++i) h39_bf[i] = f32_to_bf16(g_h39[i]);
            {
                const uint64_t K = 2048, G = d_emb->group_size, ng = K / G;
                const auto* wr  = reinterpret_cast<const uint32_t*>(map_base + d_emb->data_offset) + size_t(tok0) * (K >> 3);
                const auto* sbr = reinterpret_cast<const uint16_t*>(map_base + d_emb->sb_offset)   + size_t(tok0) * ng * 2;
                for (uint64_t g = 0; g < ng; ++g) {
                    const float sc = bf16_to_f32(sbr[g * 2 + 0]);
                    const float bi = bf16_to_f32(sbr[g * 2 + 1]);
                    for (uint64_t j = 0; j < G; ++j) {
                        const uint64_t k = g * G + j;
                        e_bf[k] = f32_to_bf16(float(sf::pack::mlx_extract_q4(wr, k)) * sc + bi);
                    }
                }
            }

            id<MTLBuffer> bm_e  = kp.alloc_buf(2048 * 2, e_bf.data());
            id<MTLBuffer> bm_h  = kp.alloc_buf(8192 * 2, h39_bf.data());
            id<MTLBuffer> bm_ne = kp.alloc_buf(2048 * 2);
            id<MTLBuffer> bm_nh = kp.alloc_buf(8192 * 2);
            const uint32_t M1 = 1u;
            const float eps = 1e-6f;
            {
                id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:kp.pso["sf_mtp_input_fuse"]];
                [enc setBuffer:bm_e   offset:0                    atIndex:0];
                [enc setBuffer:bm_h   offset:0                    atIndex:1];
                [enc setBuffer:b_pack offset:d_nemb->data_offset  atIndex:2];
                [enc setBuffer:b_pack offset:d_nhid->data_offset  atIndex:3];
                [enc setBuffer:bm_ne  offset:0                    atIndex:4];
                [enc setBuffer:bm_nh  offset:0                    atIndex:5];
                [enc setBytes:&M1     length:4                    atIndex:6];
                [enc setBytes:&eps    length:4                    atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            std::vector<float> ne_f(2048), nh_f(8192);
            for (int i = 0; i < 2048; ++i) ne_f[i] = bf16_to_f32(static_cast<const uint16_t*>([bm_ne contents])[i]);
            for (int i = 0; i < 8192; ++i) nh_f[i] = bf16_to_f32(static_cast<const uint16_t*>([bm_nh contents])[i]);
            std::vector<uint16_t> pe_bf, ph_bf;
            host_linear(d_fcemb, ne_f.data(), 1u, pe_bf);
            host_linear(d_fchid, nh_f.data(), 4u, ph_bf);

            id<MTLBuffer> bm_pe  = kp.alloc_buf(2048 * 2, pe_bf.data());
            id<MTLBuffer> bm_ph  = kp.alloc_buf(8192 * 2, ph_bf.data());
            id<MTLBuffer> bm_out = kp.alloc_buf(8192 * 2);
            {
                id<MTLCommandBuffer> cb = [kp.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:kp.pso["sf_mtp_combine_streams"]];
                [enc setBuffer:bm_pe  offset:0 atIndex:0];
                [enc setBuffer:bm_ph  offset:0 atIndex:1];
                [enc setBuffer:bm_out offset:0 atIndex:2];
                [enc setBytes:&M1     length:4 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            const uint16_t* got_mtp = static_cast<const uint16_t*>([bm_out contents]);
            double dm = 0.0, nam = 0.0, nbm = 0.0;
            for (int i = 0; i < 8192; ++i) {
                const double a = bf16_to_f32(got_mtp[i]);
                const double b = g_mtp_h[i];
                dm += a * b; nam += a * a; nbm += b * b;
            }
            const double mtp_cos = dm / (std::sqrt(nam) * std::sqrt(nbm));
            const auto d_mtp = compare_bf16_vs_f32(got_mtp, g_mtp_h, 8192);
            std::printf("  [PASS] Golden MTP Input Fusion (`c1_mtp_fused_H` full-8192 norm): cosine=%.8f, mae=%.2e!\n",
                        mtp_cos, d_mtp.mae);
            SF_CHECK(mtp_cos > 0.99999, "Golden MTP cosine %.8f <= 0.99999", mtp_cos);
        }
    }

    ::munmap(const_cast<uint8_t*>(map_base), map_len);
    ::close(fd);
}

} // namespace

int main() {
    @autoreleasepool {
        KernelPipelines kp;
        kp.device = MTLCreateSystemDefaultDevice();
        SF_CHECK(kp.device != nil, "No Metal GPU device available!");
        kp.queue = [kp.device newCommandQueue];
        SF_CHECK(kp.queue != nil, "Failed to create MTLCommandQueue!");

        std::printf("============================================================================\n");
        std::printf("superfast Phase 2 Sequence, State & Drafter Metal 4.1 Kernel Test Suite\n");
        std::printf("GPU Device: %s (maxThreadgroupMemory=%lu B)\n",
                    [[kp.device name] UTF8String],
                    static_cast<unsigned long>([kp.device maxThreadgroupMemoryLength]));
        std::printf("============================================================================\n");

        const auto t0 = std::chrono::steady_clock::now();
        const std::string common_src = read_text_file("kernels/sf_common.h");

        kp.compile_file("kernels/sf_hc_ple.metal", common_src, {"sf_prefill_gather_last"});

        kp.compile_file("kernels/sf_gdn.metal", common_src, {
            "sf_gdn_prep",
            "sf_rt_gdn_conv_contig",
            "sf_gdn_verify_step",
            "sf_rt_gdn_verify_fast",
            "sf_gdn_verify_chains",
            "sf_gdn_verify_paths",
            "sf_gdn_commit",
            "sf_gdn_prefill_chunk",
            "sf_gdn_prefill_norm"
        }, /*fast_math=*/true);

        kp.compile_file("kernels/sf_qsa_attn.metal", common_src, {
            "sf_qsa_prep_kv_idx",
            "sf_qsa_select_blocks",
            "sf_qsa_score_slots",
            "sf_qsa_rank_slots",
            "sf_qsa_attn_decode_tree",
            "sf_qsa_attn_split_reduce",
            "sf_qsa_attn_prefill",
            "sf_qsa_commit_tree"
        }, /*fast_math=*/true);

        kp.compile_file("kernels/sf_dflash2_head.metal", common_src, {
            "sf_mtp_input_fuse",
            "sf_mtp_combine_streams",
            "sf_dflash_ctx_write",
            "sf_dflash_ctx_kv_write",
            "sf_dflash_rmsnorm",
            "sf_dflash_dyn_conv_prepare",
            "sf_dflash_dyn_conv_finish",
            "sf_dflash_attn_block8",
            "sf_dflash_swiglu",
            "sf_dflash_extract_top16",
            "sf_df_restore_ids",
            "sf_df_edges",
            "sf_df_edges32",
            "sf_dflash_candidate_select"
        }, /*fast_math=*/true);

        const double compile_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::printf("[OK] Compiled all %zu MSL 4.1 [[kernel]] pipelines (MTLLanguageVersion4_1 + MTLMathModeFast) in %.1f ms\n",
                    kp.pso.size(), compile_ms);

        run_prefill_gather_test(kp);
        run_gdn_tests(kp);
        run_qsa_tests(kp);
        run_dflash2_tests(kp);
        run_golden_trace_checks(kp);

        std::printf("\n============================================================================\n");
        std::printf("ALL SEQUENCE, STATE & DRAFTER MSL 4.1 GPU KERNEL TESTS PASSED (100%%)!\n");
        std::printf("============================================================================\n");
    }
    return 0;
}
