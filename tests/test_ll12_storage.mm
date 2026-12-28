// Drive the production dispatcher (including router, CSR, indirect grids and
// panel reuse) with one full synthetic layer. No BF16 reference pack required.
#include "src/sf_runtime.mm"
#include "pack/sf_ll12_codec.hpp"

#include <cstdlib>
#include <stdexcept>

namespace sf {

static void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

static void test_codec(SfMetalContext& ctx) {
    std::vector<uint16_t> words(65536), restored(words.size());
    for (size_t i = 0; i < words.size(); ++i) words[i] = uint16_t(i);
    std::vector<uint8_t> main(words.size() * 3 / 2), side;
    check(pack::ll12::encode(words.data(), words.size(), main.data(), side), "encode failed");
    check(pack::ll12::decode(main.data(), side, restored.data(), restored.size()) && words == restored,
          "codec failed to preserve every BF16 payload");
    // The monotonic sequence contains whole tiles of escapes, including
    // the final (256th) side record. Exercise sf_moe_ll12 directly on Metal.
    std::string error;
    check(ctx.compile_inline_msl("sf_test_ll12", R"(
        kernel void sf_test_ll12(device const uchar* main_data [[buffer(0)]],
                                 device const uchar* side [[buffer(1)]],
                                 device uint4* restored [[buffer(2)]],
                                 uint i [[thread_position_in_grid]]) {
            restored[i] = sf_moe_ll12(main_data, side, i);
        }
    )", true, &error), error);
    auto data = ctx.alloc_buffer(main.size(), true, "codec_main");
    auto escapes = ctx.alloc_buffer(side.size(), true, "codec_side");
    auto output = ctx.alloc_buffer(2 * words.size(), true, "codec_output");
    check(data.valid() && escapes.valid() && output.valid(), "codec allocation failed");
    std::memcpy(data.host_ptr, main.data(), main.size());
    std::memcpy(escapes.host_ptr, side.data(), side.size());
    check(ctx.commit_residency(&error), error);
    auto cb = ctx.new_command_buffer();
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ctx.get_pso("sf_test_ll12")];
    [enc setBuffer:data.buffer offset:data.offset atIndex:0];
    [enc setBuffer:escapes.buffer offset:escapes.offset atIndex:1];
    [enc setBuffer:output.buffer offset:output.offset atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(words.size() / 256, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    check(ctx.submit_and_wait(cb, nullptr, &error), error);
    check(std::memcmp(output.host_ptr, words.data(), 2 * words.size()) == 0,
          "Metal decoder failed to preserve every BF16 payload");
    auto valid = [&] {
        return pack::ll12::valid_side(main.data(), words.size()/256, side.data(), side.size());
    };
    check(valid(), "valid escape lists rejected");
    side[words.size()/64] ^= 1;
    check(!valid(), "corrupt escape index accepted");
    side[words.size()/64] ^= 1;
    side.pop_back();
    check(!valid(), "short side accepted");
    check(!pack::ll12::decode(main.data(), side, restored.data(), restored.size()),
          "truncated escape payload accepted");
    std::puts("[PASS] CPU and Metal LL12 preserve all 65536 BF16 words, CPU rejects truncated escape");
}

// Deterministic, nonuniform, finite BF16 values. Include both exponent tails.
static void fill(uint16_t* dst, uint32_t count, uint32_t seed, uint32_t min_exp) {
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t h = (i + seed) * 0x9e3779b9u;
        h ^= h >> 16;
        h *= 0x7feb352du;
        const uint32_t exp = (h >> 22) == 0 ? 127 : (h >> 22) == 1 ? 106 : min_exp + (h >> 30);
        dst[i] = uint16_t((h & 0x807f) | (exp << 7));
    }
}

static SfWeightTensor matrix(SfMetalContext& ctx, uint32_t n, uint32_t k, uint32_t seed, uint32_t e = 1) {
    SfWeightTensor w;
    w.ndim = e == 1 ? 2 : 3;
    w.shape[0] = e;
    w.shape[w.ndim - 2] = n;
    w.shape[w.ndim - 1] = k;
    w.data = ctx.alloc_buffer(2ull * n * k * e, true, "raw_weight");
    check(w.data.valid(), "raw allocation failed");
    fill(w.data.as<uint16_t>(), n * k * e, seed, 118);
    return w;
}

static void compress(SfMetalContext& ctx, SfWeightTensor& w, bool routed) {
    const size_t count = w.data.nbytes / 2;
    std::vector<uint8_t> side;
    w.ll12_moe = ctx.alloc_buffer(count * 3 / 2, true, "ll12_main");
    check(w.ll12_moe.valid(), "main allocation failed");
    check(pack::ll12::encode(w.data.as<uint16_t>(), count, w.ll12_moe.as<uint8_t>(), side), "LL12 encode");
    w.ll12_moe_side = ctx.alloc_buffer(side.size(), true, "ll12_side");
    check(w.ll12_moe_side.valid(), "side allocation failed");
    std::memcpy(w.ll12_moe_side.host_ptr, side.data(), side.size());
    if (routed) {
        w.flags |= pack::SF_TENSOR_FLAG_LL12_ROW;
        w.data = {};
    }
}

struct SfMoETestAccess {
    static void run() {
        SfRuntime rt;
        SfContextConfig cfg;
        cfg.max_slots = 8;
        cfg.max_model_len = 4096;
        cfg.kv_pool_tokens = 4096;
        cfg.prefill_chunk_size = 4096;
        cfg.max_batch_verify_m = 64;
        cfg.kernels_dir = "kernels";
        std::string error;
        auto& ctx = rt.ctx_;
        check(ctx.init(cfg, &error), error);
        test_codec(ctx);
        auto& pc = *rt.pso_cache_;
        pc.m5 = ctx.config().enable_mpp;
        pc.scalar_order = !pc.m5;
        check(ctx.has_pso("sf_mpp_bf16_16") == pc.m5 &&
              ctx.has_pso("sf_qsa_mpp_score") == pc.m5 &&
              ctx.has_pso("sf_moe_m5_mat_up_ll12_16") == pc.m5, "backend shader isolation");
        pc.dummy_buf = ctx.alloc_buffer(256, true, "dummy");
        check(pc.dummy_buf.valid(), "dummy allocation failed");
        check(rt.compile_runtime_helper_kernels(&error), error);
        const auto& sc = ctx.scratch();
        SfMoeWeights raw;
        raw.router_gate        = matrix(ctx, 256, 2048, 11);
        raw.shared_gate_scalar = matrix(ctx, 1, 2048, 23);
        raw.shared_gate_up     = matrix(ctx, 1024, 2048, 41);
        raw.shared_down        = matrix(ctx, 2048, 512, 67);
        raw.experts_gate_up    = matrix(ctx, 1024, 2048, 83, 256);
        raw.experts_down       = matrix(ctx, 2048, 512, 101, 256);
        auto compact = raw;
        compress(ctx, compact.shared_gate_up, false);
        compress(ctx, compact.shared_down, false);
        compress(ctx, compact.experts_gate_up, true);
        compress(ctx, compact.experts_down, true);
        fill(sc.x_mixed.as<uint16_t>(), 4096 * kHiddenSize, 131, 121);
        auto reference = ctx.alloc_buffer(4096 * kHiddenSize * 2u, true, "reference");
        check(reference.valid() && ctx.commit_residency(&error), error);
        const bool profile = std::getenv("SF_PROFILE_LL12") != nullptr;
        for (uint32_t m : {1u, 2u, 4u, 6u, 7u, 8u, 12u, 13u, 14u, 15u, 16u, 24u, 32u,
                           48u, 49u, 64u, 256u, 511u, 512u, 2047u, 2048u, 4096u}) {
            for (bool single : {false, true}) {
                if (single && m > kMaxTreeVerifyRows) continue;
                pc.single_bf16 = single;
                pc.wide_verify = m <= kMaxTreeVerifyRows;
                auto run_layer = [&](const SfMoeWeights& layer, SfBufferSlice dst) {
                    auto cb = ctx.new_command_buffer();
                    auto enc = m <= 12 ? [cb computeCommandEncoder]
                                       : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, layer, dst, m);
                    [enc endEncoding];
                    double ms = 0;
                    check(ctx.submit_and_wait(cb, profile ? &ms : nullptr, &error), error);
                    return ms;
                };
                if (profile && (m == 32 || m == 256 || m == 512 || m == 4096)) {
                    for (int i = 0; i < 15; ++i) {
                        const double bf16 = run_layer(raw, reference);
                        const double ll12 = run_layer(compact, sc.branch_out);
                        if (i >= 3)
                            std::printf("M=%u single_bf16=%d raw_ms=%.5f ll12_ms=%.5f\n", m, single, bf16, ll12);
                    }
                }
                const size_t words = size_t(m) * kHiddenSize;
                std::memset(reference.host_ptr, 0x7f, 2 * words);
                std::memset(sc.branch_out.host_ptr, 0xfe, 2 * words);
                SfRuntimeStats raw_stats{};
                pc.stats = &raw_stats;
                run_layer(raw, reference);
                const bool vec = m >= 2u && m <= 16u && pc.moe_m5_short;
                const bool mpp = m > 16u && pc.moe_m5_wide;
                check(raw_stats.bf16_fallback_dispatches == (mpp ? 4u : m >= 2048 ? 5u : 2u),
                      "unexpected BF16 dispatch count");
                const auto* ids = sc.moe_topk_ids.as<uint32_t>();
                const auto* weights = sc.moe_topk_weights.as<float>();
                const size_t slots = size_t(m) * kMoeTopK;
                const std::vector<uint32_t> ref_ids(ids, ids + slots);
                const std::vector<float> ref_weights(weights, weights + slots);
                // Keep an incomplete compact dispatch from inheriting correct
                // reference data. Zero indices and poison the float/BF16 inputs.
                std::memset(sc.moe_topk_ids.host_ptr, 0, slots * sizeof(*ids));
                std::memset(sc.moe_topk_weights.host_ptr, 0xff, slots * sizeof(*weights));
                std::memset(sc.moe_swiglu_mid.host_ptr, 0xff, slots * kMoeInterSize * 2);
                std::memset(sc.moe_down_tmp.host_ptr, 0xff, slots * kHiddenSize * 2);
                std::memset(sc.shared_swiglu_mid.host_ptr, 0xff, m * kSharedInterSize * 2);
                SfRuntimeStats stats{};
                pc.stats = &stats;
                run_layer(compact, sc.branch_out);
                pc.stats = nullptr;
                check(std::equal(ref_ids.begin(), ref_ids.end(), ids), "expert IDs differ");
                check(std::equal(ref_weights.begin(), ref_weights.end(), weights), "routing weights differ");
                const bool direct = pc.m5 && !vec && m <= 12;
                check(stats.bf16_fallback_dispatches == 0 &&
                      stats.ll12_direct_dispatches == (direct ? 2u : 0u) &&
                      stats.ll12_group_dispatches == (vec || mpp || (!direct && m < 16) ? 2u : 0u) &&
                      stats.ll12_tiled_dispatches == (vec ? 0u : mpp ? 2u : m >= 2048 ? 5u : m >= 16 ? 2u : 0u),
                      "unexpected dispatch counts");
                const auto* expected = reference.as<uint16_t>();
                const auto* got = sc.branch_out.as<uint16_t>();
                for (size_t i = 0; i < words; ++i) {
                    if (expected[i] != got[i] || (got[i] & 0x7f80) == 0x7f80) {
                        std::fprintf(stderr, "M=%u single=%d word=%zu raw=%04x LL12=%04x\n",
                                     m, single, i, expected[i], got[i]);
                        throw std::runtime_error("MoE output mismatch or nonfinite");
                    }
                }
                std::printf("[PASS] M=%4u single_bf16=%d routed IDs, weights and %zu BF16 words identical\n", m, single, words);
            }
        }
    }
};
} // namespace sf

int main() try { @autoreleasepool {
    sf::SfMoETestAccess::run();
    return 0;
} } catch (const std::exception& e) {
    std::fprintf(stderr, "LL12 storage test failed: %s\n", e.what());
    return 1;
}
