// Exercise the real runtime dispatchers without mapping a model into Metal.
#include "src/sf_runtime.mm"
#include <bit>
#include <cmath>
#include <stdexcept>

#include "q8_loader.inc"

namespace sf {

static void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

static uint16_t q8_bf16(float x) {
    const uint32_t u = std::bit_cast<uint32_t>(x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static float q8_f32(uint16_t h) {
    return std::bit_cast<float>(uint32_t(h) << 16);
}

// Test the production byte/scale index calculation above 2^27, separately
// from small-table gathers. No multi-GiB allocation or out-of-range GPU read.
template <typename PC>
static void test_ple_gather(SfMetalContext& ctx, PC& pc) {
    std::string error;
    check(ctx.compile_inline_msl("sf_test_ple_addresses", R"(
        kernel void sf_test_ple_addresses(device ulong2* dst [[buffer(0)]],
                                          constant SfPleParams& p [[buffer(1)]],
                                          uint i [[thread_position_in_grid]]) {
            ulong r = (i < 16u) ? 134217729ul : 160003583ul;
            dst[i] = sf_ple_offsets(r, i & 15u, p.shard_format);
        }
    )", true, &error), error);
    constexpr uint32_t m = 5, rows = 16 * 64, dim = 128;
    constexpr int32_t ids[m] = {13, 248319, 589, 589, 0};
    constexpr int32_t prev[m] = {42, 13, 248044, 248044, 589};
    constexpr int32_t prev2[m] = {137, 42, 17, 248044, 248046};
    int64_t sizes[16], offsets[16];
    for (int i = 0; i < 16; ++i) {
        sizes[i] = 61 + (i % 3);
        offsets[i] = i * 64;
    }
    const auto& sc = ctx.scratch();
    auto data = ctx.alloc_buffer(rows * dim * 2, true, "test_ple");
    auto sb = ctx.alloc_buffer(rows * 4 * 4, true, "test_ple_sb");
    auto addr = ctx.alloc_buffer(32 * 16, true, "test_ple_addresses");
    check(data.valid() && sb.valid() && addr.valid() && ctx.commit_residency(&error), error);
    for (unsigned i = 0; i < m; ++i) {
        sc.token_ids.as<int32_t>()[i] = ids[i];
        auto& meta = sc.row_meta.as<SfTokenRowMeta>()[i];
        meta.tok_prev1 = prev[i];
        meta.tok_prev2 = prev2[i];
    }
    for (unsigned bits : {16u, 4u, 8u}) {
        for (unsigned gs : {32u, 64u, 128u}) {
            if (bits == 16u && gs != 64u) continue;
            SfPleParams pp{m, sf_ple_shard_format(bits, bits == 16u ? 0 : gs), kRmsNormEps, 0};
            auto* scale = sb.as<uint16_t>();
            auto* q = data.as<uint8_t>();
            for (unsigned g = 0; g < rows * dim / gs; ++g) {
                scale[2 * g] = q8_bf16((int(g % 23) - 11) * 0.013f);
                scale[2 * g + 1] = q8_bf16((int(g % 37) - 18) * 0.103f);
            }
            for (unsigned i = 0; i < rows * dim * bits / 8; ++i)
                q[i] = uint8_t(i * 31u + (i >> 5) * 17u + (i >> 11));
            if (bits == 16u)
                for (unsigned i = 0; i < rows * dim; ++i)
                    data.as<uint16_t>()[i] = q8_bf16(float(i % 617) - 308.f);
            std::memset(sc.x_mixed.host_ptr, 0xff, m * kHiddenSize * 2);
            auto cb = ctx.new_command_buffer();
            auto enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx.get_pso("sf_test_ple_addresses")];
            bind_buf(enc, addr, pc.dummy_buf, 0);
            [enc setBytes:&pp length:sizeof(pp) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc setComputePipelineState:pc.ple_gather];
            bind_buf(enc, sc.token_ids, pc.dummy_buf, 0);
            bind_buf(enc, sc.row_meta, pc.dummy_buf, 1);
            bind_buf(enc, data, pc.dummy_buf, 2);
            bind_buf(enc, sb, pc.dummy_buf, 3);
            bind_buf(enc, sc.ple_multipliers, pc.dummy_buf, 4);
            [enc setBytes:sizes length:sizeof(sizes) atIndex:5];
            [enc setBytes:offsets length:sizeof(offsets) atIndex:6];
            bind_buf(enc, sc.x_mixed, pc.dummy_buf, 7);
            [enc setBytes:&pp length:sizeof(pp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(m,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc endEncoding];
            check(ctx.submit_and_wait(cb, nullptr, &error), error);
            for (int i = 0; i < 32; ++i) {
                uint64_t r = i < 16 ? (1ull << 27) + 1 : kPleTotalRows - 1;
                uint64_t n = r * dim + (i % 16) * 8;
                check(addr.as<uint64_t>()[2*i] == n * bits / 8 &&
                      addr.as<uint64_t>()[2*i+1] == (bits == 16 ? 0 : n / gs),
                      "PLE 64-bit byte/group index mismatch");
            }
            for (unsigned i = 0; i < m; ++i) {
                const auto t2 = prev[i] == 248044 ? 248044 : prev2[i];
                for (unsigned h = 0; h < 16; ++h) {
                    auto hash = (ids[i] * kPleMultipliers[0]) ^ (prev[i] * kPleMultipliers[1]);
                    if (h >= 8) hash ^= t2 * kPleMultipliers[2];
                    const unsigned row = offsets[h] + hash % sizes[h];
                    for (unsigned c = 0; c < dim; ++c) {
                        const unsigned n = row * dim + c;
                        uint16_t expected;
                        if (bits == 16) {
                            expected = data.as<uint16_t>()[n];
                        } else {
                            const unsigned g = n / gs;
                            unsigned v = bits == 8 ? q[n] : (q[n/2] >> (4 * (n % 2))) & 15;
                            expected = q8_bf16(std::fma(float(v), q8_f32(scale[2*g]), q8_f32(scale[2*g+1])));
                        }
                        check(sc.x_mixed.as<uint16_t>()[i*kHiddenSize + h*dim + c] == expected,
                              "PLE CPU / GPU BF16 word mismatch");
                    }
                }
            }
            std::printf("[PASS] PLE bits=%u group=%u EOS, high addresses, exact CPU gather\n", bits, bits==16 ? 0 : gs);
        }
    }
}

#include "q8_dense.inc"
#include "q8_moe.inc"

static void test_no_mtp_cache(SfRuntime& rt) {
    auto& ctx = rt.ctx();
    const auto& sb = ctx.state_buffers();
    const auto& lay = sb.layout;
    check(!rt.has_mtp() && rt.has_dflash2() && lay.qsa_layers == 10, "no-MTP QSA layout");
    // Clone into the final physical page. An 11-layer stride would overrun
    // the actual allocations. Check the complete K/V and both index planes.
    auto cpu = ctx.alloc_buffer(2 * lay.qsa_k_bytes() / lay.total_kv_pages, true, "cow_readback");
    std::string err;
    check(cpu.valid() && ctx.commit_residency(&err), err);
    for (const auto& plane : {sb.qsa_k, sb.qsa_v, sb.qsa_idx_raw, sb.qsa_idx_blk}) {
        const size_t bytes = plane.nbytes / lay.total_kv_pages;
        const int32_t last = int32_t(lay.total_kv_pages) - 1;
        auto cb = ctx.new_command_buffer();
        auto blit = [cb blitCommandEncoder];
        [blit fillBuffer:plane.buffer range:NSMakeRange(plane.offset + bytes, bytes) value:0x5a];
        [blit fillBuffer:plane.buffer range:NSMakeRange(plane.offset + (last - 1)*bytes, 2*bytes) value:0xa5];
        [blit endEncoding];
        check(ctx.encode_cow_kv_page_copies(cb, {{1, last}}), "CoW encoding failed");
        blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:plane.buffer sourceOffset:plane.offset + (last - 1)*bytes
                    toBuffer:cpu.buffer destinationOffset:cpu.offset size:2*bytes];
        [blit endEncoding];
        check(ctx.submit_and_wait(cb, nullptr, &err), err);
        const auto* p = cpu.as<uint8_t>();
        check(std::all_of(p, p + bytes, [](auto v) { return v == 0xa5; }) &&
              std::all_of(p + bytes, p + 2*bytes, [](auto v) { return v == 0x5a; }), "CoW stride");
    }

    state::SfSlotState a, b;
    a.slot_id = 0;
    b.slot_id = 1;
    a.committed_len = b.committed_len = 67;
    a.ple_hist.push(42);
    a.ple_hist.push(157);
    sb.dflash_ctx_len.as<int32_t>()[0] = a.committed_len;
    const size_t layer = kDFlashSlidingWindow * kDFlashNumKvHeads * kDFlashHeadDim;
    const size_t offset = (kDFlashNumLayers - 1) * layer + 66 * kDFlashNumKvHeads * kDFlashHeadDim;
    sb.dflash_ctx_k.as<uint16_t>()[offset] = 15678;
    sb.dflash_ctx_v.as<uint16_t>()[offset] = 37654;
    auto snap = rt.capture_recurrent_snapshot(a, false);
    check(snap && !snap->can_resume_mtp(a.committed_len), "no-MTP snapshot");
    rt.restore_recurrent_snapshot(b, snap);
    const size_t restored = kDFlashNumLayers * layer + offset;
    check(b.hybrid_mtp_len == -1 && b.ple_hist.prev1 == 157 && b.ple_hist.prev2 == 42 &&
          sb.dflash_ctx_len.as<int32_t>()[1] == b.committed_len &&
          sb.dflash_ctx_k.as<uint16_t>()[restored] == 15678 &&
          sb.dflash_ctx_v.as<uint16_t>()[restored] == 37654, "DFlash2 snapshot restore");
    snap.reset();
    ++a.committed_len;
    b.committed_len = a.committed_len;
    rt.restore_recurrent_snapshot(b, rt.capture_recurrent_snapshot(a, false));
    check(!sb.dflash_ctx_len.as<int32_t>()[1] && b.dflash_valid_from == b.committed_len,
          "snapshot with a draft gap was marked reusable");
    std::puts("[PASS] no-MTP 10-layer page CoW, PLE and DFlash2 snapshot restore, stale ring rejection");
}

struct SfMoETestAccess {
    static void run() {
        SfRuntime rt;
        SfContextConfig cfg;
        cfg.max_slots = 2;
        cfg.max_model_len = cfg.kv_pool_tokens = cfg.prefill_chunk_size = 2048;
        cfg.max_batch_verify_m = 64;
        cfg.enable_mtp = false;
        cfg.kernels_dir = "kernels";
        std::string error;
        auto& ctx = rt.ctx_;
        check(ctx.init(cfg, &error), error);
        // Only exercise ring state here. The draft PSOs use synthetic fixtures
        // in test_kernels_seq and no model weight buffer is bound in this test.
        rt.weights_.dflash.loaded = true;
        test_no_mtp_cache(rt);
        auto& pc = *rt.pso_cache_;
        pc.m5 = ctx.config().enable_mpp;
        pc.scalar_order = !pc.m5;
        check(ctx.has_pso("sf_mpp_q8_16") == pc.m5 &&
              ctx.has_pso("sf_qsa_mpp_prefill") == pc.m5 &&
              ctx.has_pso("sf_moe_m5_buckets") == pc.m5, "backend shader isolation");
        pc.dummy_buf = ctx.alloc_buffer(256, true, "dummy");
        check(pc.dummy_buf.valid(), "dummy allocation failed");
        check(rt.compile_runtime_helper_kernels(&error), error);
        test_ple_gather(ctx, pc);
        test_q8_dense(ctx, pc);
        test_q8_moe(ctx, pc);
    }
};

} // namespace sf

int main() try { @autoreleasepool {
    if (!run_q8_loader_tests()) return 1;
    sf::SfMoETestAccess::run();
    return 0;
} } catch (const std::exception& e) {
    std::fprintf(stderr, "Q8 test failed: %s\n", e.what());
    return 1;
}
