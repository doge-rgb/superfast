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

template<class PC>
static void test_packed_moe_buckets(SfMetalContext& ctx, const PC& pc) {
    // Spans of 25..40 rows total 520, requiring three shared gate strips.
    // Expert 255 has eight routes in even spans and nine in odd spans.
    // All other experts use tensor tiles. Rotate ranks to exercise scatter IDs.
    constexpr uint32_t M = 520, tile = 16, cfg[] = {M, tile, 9, 16};
    const auto& sc = ctx.scratch();
    auto* spans = sc.commit_local_rows.as<uint32_t>();
    auto* ids = sc.moe_topk_ids.as<uint32_t>();
    auto* groups = sc.moe_gate_up_mid.as<uint32_t>();
    auto* slots = sc.moe_csr_expert_ids.as<uint32_t>();
    auto* grids = sc.moe_indirect_args.as<uint32_t>();
    bool vector_route[M * 8] = {};
    uint32_t mat_rows[256] = {};
    uint32_t row = 0;
    for (uint32_t s = 0; s < 16; ++s) {
        // The shared subrange follows a 17-row span in the packed batch.
        const uint32_t span[] = {15 - s, 17 + row, 25 + s, 1};
        std::copy_n(span, 4, spans + 4*s);
        for (uint32_t j = 0; j < span[2]; ++j, ++row) {
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t i = row * 8 + (k + row) % 8;
                ids[i] = k < 7 ? k : j < 8 + s%2 ? 255u : 254u;
                vector_route[i] = ids[i] == 255 && s%2 == 0;
                if (!vector_route[i]) ++mat_rows[ids[i]];
            }
        }
    }
    uint32_t tiles = 0;
    for (auto n : mat_rows) tiles += (n + tile - 1) / tile;
    std::fill_n(groups, (258 + tiles) * 4, UINT32_MAX);
    std::fill_n(slots, M * 8, UINT32_MAX);
    std::fill_n(grids, 16, UINT32_MAX);
    auto cb = ctx.new_command_buffer();
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pc.moe_m5_buckets_packed];
    bind_buf(enc, sc.moe_topk_ids, pc.dummy_buf, 0);
    bind_buf(enc, sc.moe_gate_up_mid, pc.dummy_buf, 1);
    bind_buf(enc, sc.moe_csr_expert_ids, pc.dummy_buf, 2);
    bind_buf(enc, sc.moe_indirect_args, pc.dummy_buf, 3);
    [enc setBytes:cfg length:sizeof(cfg) atIndex:4];
    bind_buf(enc, sc.commit_local_rows, pc.dummy_buf, 5);
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding];
    std::string err;
    check(ctx.submit_and_wait(cb, nullptr, &err), err);

    const uint32_t shared = (M + tile - 1) / tile;
    const uint32_t expected[] = {64,3,1,0, 256,1,1,0, 16,tiles+shared,1,0, 32,tiles+shared,1,0};
    check(std::equal(grids, grids + 16, expected), "packed MoE shared or routed grid");
    const auto* mat = groups + 257*4;
    check(groups[0] == 1 && groups[1] == 0 && groups[2] == shared &&
          mat[0] == tiles && mat[1] == shared && mat[2] == M, "packed MoE worklist headers");
    // Descriptor allocation and scatter are atomic. Match by expert and
    // route ID, without depending on the order of the threadgroup's writes.
    bool seen[M * 8] = {};
    uint32_t visited = 0;
    for (uint32_t g = 0; g <= tiles; ++g) {
        const auto* desc = g ? mat + 4*g : groups + 4;
        const uint32_t expert = desc[0], start = desc[1], count = desc[2];
        check(expert < 256 && start < M*8 && count && count <= M*8 - start, "packed MoE descriptor bounds");
        if (!g) {
            check(expert == 255 && count == 64, "packed MoE eight-route vector spans");
        } else {
            check(count == std::min(tile, mat_rows[expert]), "packed MoE tensor tile size");
            mat_rows[expert] -= count;
        }
        for (uint32_t j = start; j < start + count; ++j) {
            const auto i = slots[j];
            check(i < M*8 && !seen[i] && ids[i] == expert && vector_route[i] == (g == 0),
                  "packed MoE duplicate, misclassified or invalid route");
            seen[i] = true;
            ++visited;
        }
    }
    check(visited == M*8, "packed MoE missing routes");
    std::puts("[PASS] packed M5 MoE 16 spans, 8/9 split, all 4160 routes and indirect grids");
}

static void test_no_mtp_cache(SfRuntime& rt) {
    auto& ctx = rt.ctx();
    const auto& sb = ctx.state_buffers();
    const auto& lay = sb.layout;
    check(!rt.has_mtp() && rt.has_dflash2() && lay.qsa_layers == 10, "no-MTP QSA layout");
    check(sb.dflash_ctx_k.offset == sb.ple_conv.offset + sb.ple_conv.nbytes &&
          sb.dflash_ctx_k.nbytes + sb.dflash_ctx_v.nbytes == lay.dflash_ctx_pool_bytes(),
          "unexpected persistent DFlash storage");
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
    const auto bytes = lay.gdn_state_f32_bytes_per_slot();
    auto* src = sb.gdn_state.as<uint8_t>();
    for (size_t i = 0; i < bytes; i += 4096) {
        src[i] = uint8_t(i / 4096 + 0x5a);
        src[i + 4095] = uint8_t(i / 65536 + 1);
    }
    auto& dst = src[bytes];
    dst = 0xa5;
    auto snap = rt.capture_recurrent_snapshot(a, false);
    check(snap && !snap->can_resume_mtp(a.committed_len), "no-MTP snapshot");
    check(snap->gdn_state.size() == bytes && !std::memcmp(snap->gdn_state.data(), src, bytes),
          "FP32 checkpoint differs from the source slot");
    int32_t pending = -1;
    auto check_rejected = [&] {
        ctx.mark_slot_needs_zero(b.slot_id);
        check(!rt.restore_recurrent_snapshot(b, snap), "malformed snapshot accepted");
        check(ctx.pop_pending_slot_zeros(&b.slot_id, 1, &pending) == 1 && pending == b.slot_id,
              "malformed snapshot consumed pending slot zero");
        check(dst == 0xa5 && b.ple_hist.prev1 == kTokEndOfText &&
              !sb.dflash_ctx_len.as<int32_t>()[1], "malformed snapshot partially restored");
    };
    snap->gdn_is_bf16 = true; // The backing store has FP32 length.
    check_rejected();
    snap->gdn_is_bf16 = false;
    for (auto* plane : {&snap->gdn_conv, &snap->ple_conv, &snap->ctx_k, &snap->ctx_v}) {
        const auto tail = plane->back();
        plane->pop_back();
        check_rejected();
        plane->push_back(tail);
    }
    ctx.mark_slot_needs_zero(b.slot_id);
    check(rt.restore_recurrent_snapshot(b, snap), "well-formed snapshot rejected");
    check(!std::memcmp(src, src + bytes, bytes), "FP32 checkpoint restore differs from original");
    check(ctx.pop_pending_slot_zeros(&b.slot_id, 1, &pending) == 0 && dst == 0x5a,
          "valid snapshot did not supersede pending slot zero");
    const size_t restored = kDFlashNumLayers * layer + offset;
    check(b.hybrid_mtp_len == -1 && b.ple_hist.prev1 == 157 && b.ple_hist.prev2 == 42 &&
          sb.dflash_ctx_len.as<int32_t>()[1] == b.committed_len &&
          sb.dflash_ctx_k.as<uint16_t>()[restored] == 15678 &&
          sb.dflash_ctx_v.as<uint16_t>()[restored] == 37654, "DFlash2 snapshot restore");
    snap.reset();
    ++a.committed_len;
    b.committed_len = a.committed_len;
    check(rt.restore_recurrent_snapshot(b, rt.capture_recurrent_snapshot(a, false)),
          "snapshot without draft coverage rejected");
    check(!sb.dflash_ctx_len.as<int32_t>()[1] && b.dflash_valid_from == b.committed_len,
          "snapshot with a draft gap was marked reusable");
    std::puts("[PASS] no-MTP 10-layer page CoW, PLE and DFlash2 snapshot restore, stale ring rejection");
}

// Compare the production row-pair specialization to the original SIMD
// reduction, including odd tails and the optional DFlash capture.
template <typename PC>
static void test_hc_up_pairs(SfMetalContext& ctx, const PC& pc) {
    constexpr size_t rows = 17, width = kHiddenSize, stride = rows * width;
    auto input = ctx.alloc_buffer(rows * kHcHiddenSize * 2, true, "hc_U");
    auto mid = ctx.alloc_buffer(rows * 256 * 2, true, "hc_mid");
    auto weights = ctx.alloc_buffer(kHcHiddenSize * 256 * 2, true, "hc_up");
    auto out = ctx.alloc_buffer(2 * 6 * stride * 2, true, "hc_comparison");
    std::string error;
    check(input.valid() && mid.valid() && weights.valid() && out.valid() &&
          ctx.commit_residency(&error), "HC fixture allocation " + error);
    uint32_t seed = 17;
    for (const auto& b : {input, mid, weights}) {
        auto* words = b.as<uint16_t>();
        for (size_t i = 0; i < b.nbytes / 2; ++i) {
            seed = seed * 1664525u + 1013904223u;
            words[i] = q8_bf16((int(seed >> 16) - 32768) / 65536.f);
        }
    }
    const SfHcWeightMetaHost wm{16, 0, 16, 0};
    constexpr size_t bytes = 6 * stride * sizeof(uint16_t);
    for (uint32_t m = 2; m <= 16; ++m) {
        const SfHcParams hp{m, 1, kRmsNormEps, m % 6};
        std::memset(out.host_ptr, 0xff, 2 * bytes);
        auto cb = ctx.new_command_buffer();
        auto enc = [cb computeCommandEncoder];
        for (unsigned pair = 0; pair < 2; ++pair) {
            [enc setComputePipelineState:pair ? pc.hc_up_pair_bf16 : pc.hc_up_m1_to_3];
            bind_buf(enc, input, pc.dummy_buf, 0);
            bind_buf(enc, mid, pc.dummy_buf, 1);
            bind_buf(enc, weights, pc.dummy_buf, 2);
            bind_buf(enc, pc.dummy_buf, pc.dummy_buf, 3);
            bind_buf(enc, out.subslice(pair * bytes, stride * 2), pc.dummy_buf, 4);
            [enc setBytes:&hp length:sizeof(hp) atIndex:5];
            [enc setBytes:&wm length:sizeof(wm) atIndex:6];
            bind_buf(enc, out.subslice(pair * bytes + stride * 2, stride * 10), pc.dummy_buf, 7);
            [enc dispatchThreadgroups:MTLSizeMake(256, pair ? (m + 1) / 2 : m, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        check(ctx.submit_and_wait(cb, nullptr, &error), error);
        const auto* words = out.as<uint16_t>();
        check(words[0] != 0xffff && !std::memcmp(words, words + 6 * stride, bytes),
              "BF16 HC row pair or tap mismatch at M=" + std::to_string(m));
    }
    std::puts("[PASS] BF16 HC up pairs, all M=2..16, taps and guard rows bitwise exact");
}

static void test_verify_bounds(SfRuntime& rt) {
    const auto& sc = rt.ctx().scratch();
    SfBatchVerifyOutput output;
    SfSlotVerifyTask task;
    state::SfSlotState slot;
    check(!rt.run_verify_forward({task}, &output), "null slot accepted");
    task.slot = &slot;
    slot.slot_id = 0;
    check(!rt.run_verify_forward({task}, &output), "empty verify plan accepted");
    task.plan.nodes.resize(kMaxTreeVerifyRows + 1);
    check(!rt.run_verify_forward({task}, &output), "oversized verify tree accepted");
    // Two individually valid trees must still fit the combined LM scratch.
    task.plan.nodes.resize(sc.max_verify_m);
    for (size_t i = 1; i < task.plan.nodes.size(); ++i) task.plan.nodes[i].parent = int32_t(i) - 1;
    state::SfSlotState peer;
    peer.slot_id = 1;
    SfSlotVerifyTask second;
    second.slot = &peer;
    second.plan.nodes.resize(1);
    check(!rt.run_verify_forward({task, second}, &output), "oversized LM projection accepted");
    task.plan.nodes.resize(1);
    slot.slot_id = rt.ctx().config().max_slots;
    check(!rt.run_verify_forward({task}, &output), "out-of-range slot accepted");
    slot.slot_id = 0;
    check(!rt.run_verify_forward({task, task, task}, &output), "oversized slot batch accepted");
    task.plan.nodes.resize(2);
    check(!rt.run_verify_forward({task}, &output), "invalid child parent accepted");
    task.plan.nodes[1].parent = 0;

    auto* ids = sc.dflash_top16_ids.as<int32_t>();
    for (int32_t invalid : {-1, int32_t(kVocabSize), INT32_MAX}) {
        std::fill_n(ids, 16, 1);
        ids[15] = invalid;
        SfSlotDraftProposal draft;
        draft.valid = true;
        read_proposal(sc, draft, 0, 1, 16, true);
        check(!draft.valid && draft.primary_chain.empty(), "invalid draft ID accepted");
        read_mtp_proposal(1, draft);
        check(draft.valid && draft.primary_chain.front() == 1, "valid MTP ID rejected");
        read_mtp_proposal(invalid, draft);
        check(!draft.valid && draft.primary_chain.empty(), "invalid MTP ID accepted");
        task.plan.nodes[1].token_id = invalid;
        check(!rt.run_verify_forward({task}, &output), "invalid verify token accepted");
    }
    std::puts("[PASS] verify slot and LM row bounds, invalid DFlash shortlist rejection");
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
        test_verify_bounds(rt);
        auto& pc = *rt.pso_cache_;
        pc.m5 = ctx.config().enable_mpp;
        pc.scalar_order = !pc.m5;
        check(ctx.has_pso("sf_mpp_q8_16") == pc.m5 &&
              ctx.has_pso("sf_qsa_mpp_prefill") == pc.m5 &&
              ctx.has_pso("sf_moe_m5_buckets") == pc.m5 &&
              ctx.has_pso("sf_moe_m5_buckets_packed") == pc.m5, "backend shader isolation");
        pc.dummy_buf = ctx.alloc_buffer(256, true, "dummy");
        check(pc.dummy_buf.valid(), "dummy allocation failed");
        check(rt.compile_runtime_helper_kernels(&error), error);
        test_ple_gather(ctx, pc);
        test_q8_dense(ctx, pc);
        test_q8_moe(ctx, pc);
        if (pc.m5) {
            test_packed_moe_buckets(ctx, pc);
            test_hc_up_pairs(ctx, pc);
        }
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
