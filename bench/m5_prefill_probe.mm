// Standalone diagnostic, built like test_ll12_storage. The first four layers
// cover three GDN, one QSA and one PLE. Measure a normal concurrent pass and
// a serialized breakdown. Do not add split timings to service TTFT.
#include "src/sf_runtime.mm"
#include "pack/sf_tokenizer.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>

static double finish(id<MTLCommandBuffer> cb) {
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted || cb.GPUEndTime <= cb.GPUStartTime)
        throw std::runtime_error(cb.error ? cb.error.localizedDescription.UTF8String : "invalid GPU timestamps");
    return (cb.GPUEndTime - cb.GPUStartTime) * 1000;
}

// The production dispatchers bind all arguments after selecting the PSO.
// Split only on category changes. Within a category, preserve concurrent
// dispatches and the production barriers. Validate H against the unsplit pass.
@interface SfProbeEncoder : NSObject {
@public
    sf::SfMetalContext* ctx;
    std::map<const void*, std::string> labels;
    std::map<std::string, double> timings;
    std::string group;
    id<MTLCommandBuffer> cb;
    id<MTLComputeCommandEncoder> active;
}
@end

@implementation SfProbeEncoder
- (id)forwardingTargetForSelector:(SEL)sel { return active; }
- (MTLDispatchType)dispatchType { return MTLDispatchTypeConcurrent; }
- (void)endEncoding {
    if (!active) return;
    [active endEncoding];
    timings[group] += finish(cb);
    active = nil;
    cb = nil;
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pso {
    const auto& next = labels.at((__bridge const void*)pso);
    if (!active || group != next) {
        [self endEncoding];
        group = next;
        cb = ctx->new_command_buffer();
        active = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
    [active setComputePipelineState:pso];
}
@end

namespace sf {
struct SfMoETestAccess {
    static void run(SfRuntime& rt, const int32_t* ids) {
        constexpr uint32_t m = 4096;
        auto& ctx = rt.ctx();
        auto& sc = ctx.scratch();
        const auto& sb = ctx.state_buffers();
        const auto& pc = *rt.pso_cache_;
        const auto& w = rt.weights();
        SfProbeEncoder* probe = [SfProbeEncoder new];
        probe->ctx = &ctx;
#define TAG(name, group) probe->labels[(__bridge const void*)pc.name] = group
        TAG(rt_zero_slot_state, "init");
        TAG(embed_lookup_4s, "init");
        TAG(qmm_tiled_prefill_bf16, "qmm_tiled_bf16");
        TAG(qmm_rowmajor, "qmm_rowmajor");
        TAG(qmm_regdirect_64, "qmm_regdirect");
        TAG(ple_gate_norm, "ple");
        TAG(ple_dilated_conv, "ple");
        TAG(ple_commit, "ple");
        TAG(hc_norm_8192, "hc");
        TAG(rt_hc_down_epilogue, "hc");
        TAG(rt_hc_up_epilogue, "hc");
        TAG(hc_inject_add, "hc");
        TAG(gdn_prep, "gdn_setup_norm");
        TAG(rt_gdn_conv_contig, "gdn_setup_norm");
        TAG(gdn_prefill_norm, "gdn_setup_norm");
        TAG(gdn_prefill_chunk, "gdn_recurrence");
        TAG(qsa_prep_kv_idx, "qsa_prep");
        TAG(qsa_select_blocks, "qsa_select");
        TAG(qsa_attn_prefill, "qsa_attention");
        TAG(rt_moe_topk_parallel, "routing_shared");
        TAG(rt_sh_swiglu_scale, "routing_shared");
        TAG(rt_moe_build_csr_tiled32, "routing_shared");
        TAG(rt_moe_up_row_ll12[1], "row_ll12_up");
        TAG(rt_moe_down_row_ll12[1], "row_ll12_down");
        TAG(rt_sh_routed_combine, "combine");
#undef TAG

        std::vector<int32_t> pages(m / kKvPageTokens);
        std::iota(pages.begin(), pages.end(), 0);
        ctx.sync_slot_page_table(0, pages.data(), pages.size());
        auto* meta = sc.row_meta.as<SfTokenRowMeta>();
        state::SfPleHistory h;
        for (uint32_t i = 0; i < m; ++i) {
            meta[i] = {0, int32_t(i), int32_t(i) - 1, h.prev1, h.prev2, 0, 0, 7};
            h.push(ids[i]);
        }
        sc.commit_slot_ids.as<int32_t>()[0] = 0;
        std::memcpy(sc.token_ids.host_ptr, ids, m * sizeof(int32_t));
        if (!rt.ple_host_.active()) throw std::runtime_error("external PLE required");
        rt.ple_host_.start(ids, meta, m, sc.ple_input_bf16.as<uint16_t>(), true).finish();

        auto pass = [&](bool split) {
            const int32_t slot = 0;
            ctx.mark_slot_needs_zero(slot);
            id<MTLCommandBuffer> cb = split ? nil : ctx.new_command_buffer();
            id<MTLComputeCommandEncoder> enc = split ? (id<MTLComputeCommandEncoder>)probe
                : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_slot_zeros_compute_impl(enc, pc, sb, ctx, &slot, 1u);
            encode_embed_lookup_impl(enc, pc, sc.token_ids, w.embed_tokens, sc.H_main, m, kHcHiddenSize);
            for (int l = 0; l < 4; ++l) {
                const auto& lw = w.layers[l];
                if (l == kPleLayerIdx) {
                    buffer_barrier(enc);
                    encode_ple_layer1_impl(enc, pc, sc, sb, w.ple, sc.H_main, sc.token_ids,
                                           sc.row_meta, m, true, slot);
                }
                auto pre = [&](const SfHcWeights& weights) {
                    buffer_barrier(enc);
                    encode_hc_pre_impl(enc, pc, sc, sc.H_main, weights, sc.x_mixed, sc.hc_inj_w, m, true);
                    buffer_barrier(enc);
                };
                auto post = [&] {
                    buffer_barrier(enc);
                    encode_hc_post_impl(enc, pc, sc.H_main, sc.branch_out, sc.hc_inj_w, pc.dummy_buf, m);
                };
                pre(lw.attn_hc);
                if (lw.is_full_attn)
                    encode_qsa_layer_impl(enc, pc, sc, sb, lw.qsa, lw.qsa_ord, sc.x_mixed, sc.row_meta,
                                          sc.branch_out, m, m-1, true);
                else
                    encode_gdn_layer_impl(enc, pc, sc, sb, lw.gdn, lw.gdn_ord, sc.x_mixed, sc.row_meta,
                                          sc.commit_slot_ids, sc.branch_out, m, 1, true, slot, false);
                post();
                pre(lw.mlp_hc);
                encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, lw.moe, sc.branch_out, m);
                post();
            }
            [enc endEncoding];
            return split ? 0.0 : finish(cb);
        };
        pass(false); // warm-up
        const uint16_t* out = sc.H_main.as<uint16_t>();
        const std::vector<uint16_t> expected(out, out + m*kHcHiddenSize);
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(out, CC_LONG(expected.size() * 2), digest);
        std::printf("{\"rows\":4096,\"layers\":[0,1,2,3],\"h_sha256\":\"");
        for (auto byte : digest) std::printf("%02x", byte);
        std::printf("\",\"runs\":[");
        for (int i = 0; i < 3; ++i) {
            probe->timings.clear();
            double normal = pass(false);
            if (!std::equal(expected.begin(), expected.end(), out))
                throw std::runtime_error("unsplit H mismatch");
            pass(true);
            if (!std::equal(expected.begin(), expected.end(), out))
                throw std::runtime_error("split H mismatch");
            if (rt.stats().bf16_fallback_dispatches || !probe->timings.contains("row_ll12_down"))
                throw std::runtime_error("unexpected routed dispatch");
            std::printf("%s{\"gpu_ms\":%.6f,\"split_ms\":{", i ? "," : "", normal);
            bool first = true;
            for (const auto& [name, ms] : probe->timings) {
                std::printf("%s\"%s\":%.6f", first ? "" : ",", name.c_str(), ms);
                first = false;
            }
            std::printf("}}");
        }
        std::puts("]}");
    }
};
} // namespace sf

int main(int argc, char** argv) try { @autoreleasepool {
    if (argc != 3) throw std::runtime_error("usage: m5_prefill_probe TARGET TOKENIZER < user.txt");
    sf::Qwen4Tokenizer tokenizer;
    std::string err;
    if (!tokenizer.load(argv[2], &err)) throw std::runtime_error(err);
    const std::string prompt{std::istreambuf_iterator<char>(std::cin), {}};
    const sf::ChatMessage msg{"user", prompt};
    const auto ids = tokenizer.encode_chat({&msg, 1}, false, true);
    if (ids.size() < 4096) throw std::runtime_error("prompt shorter than 4096");
    sf::SfContextConfig cfg;
    cfg.max_slots = 1;
    cfg.max_model_len = cfg.kv_pool_tokens = cfg.prefill_chunk_size = 4096;
    cfg.enable_dflash2 = false;
    cfg.kernels_dir = "kernels";
    sf::SfRuntime rt;
    if (!rt.init(cfg, argv[1], "", false, &err)) throw std::runtime_error(err);
    sf::SfMoETestAccess::run(rt, ids.data());
    return 0;
} } catch (const std::exception& e) {
    std::fprintf(stderr, "m5_prefill_probe: %s\n", e.what());
    return 1;
}
