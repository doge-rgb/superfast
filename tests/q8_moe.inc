// Included by test_q8_m5.mm inside namespace sf. Exercise the production
// router, fused decode, CSR, both MMA tile heights and shared expert.
template<class PC>
static void test_q8_moe(SfMetalContext& ctx, const PC& pc) {
    constexpr uint32_t H = 2048, I = 512, E = 16, M = 2048;
    const auto& sc = ctx.scratch();
    check(sc.x_mixed.nbytes >= M * H * 2 && sc.branch_out.nbytes >= M * H * 2,
          "Q8 MoE scratch too small");
    auto bf = q8_bf16;
    auto round_bf = [](float f) { return q8_f32(q8_bf16(f)); };
    auto matrix = [&](uint32_t n, uint32_t k, uint32_t count = 1, uint32_t group = 64) {
        SfWeightTensor t;
        t.dtype = pack::SF_DTYPE_Q8_AFFINE;
        t.quant_bits = 8;
        t.group_size = group;
        t.ndim = count == 1 ? 2 : 3;
        t.shape[0] = count;
        t.shape[t.ndim - 2] = n;
        t.shape[t.ndim - 1] = k;
        const uint32_t bytes = n * k * count;
        t.data = ctx.alloc_buffer(bytes, true, "q8_moe_weight");
        t.sb = ctx.alloc_buffer(bytes / group * 4, true, "q8_moe_affine");
        check(t.data.valid() && t.sb.valid(), "Q8 MoE allocation failed");
        return t;
    };
    // Two nonzeros in distinct affine groups. Vary the zero point and
    // scale by group, including byte values 0 and 255. Exact dyadics make
    // the FP32 affine dot and BF16-dequantized MMA share the same oracle.
    auto col = [](uint32_t e, uint32_t j, uint32_t t, uint32_t k) {
        return (j * 131u + e * 53u + t * 197u) % k;
    };
    auto sign = [](uint32_t e, uint32_t j, uint32_t t) {
        return ((j * 13u + e * 7u) >> (t + 1u)) & 1u ? -1 : 1;
    };
    auto expert = [&](uint32_t n, uint32_t k, bool shared, uint32_t group = 64) {
        const uint32_t count = shared ? 1 : E;
        SfWeightTensor w = matrix(n, k, count, group);
        for (uint32_t i = 0; i < count * n; ++i) {
            const uint32_t e = shared ? E : i / n, j = i % n;
            auto* q = w.data.as<uint8_t>() + i * k;
            auto* sb = w.sb.as<uint16_t>() + i * k / group * 2;
            for (uint32_t g = 0; g < k / group; ++g) {
                const int z = (i + g) & 1u ? 64 : 191;
                const int unit = 16 << ((i + g) % 3);
                std::memset(q + g * group, z, group);
                sb[2*g] = bf(1.f / unit);
                sb[2*g+1] = bf(-float(z) / unit);
                for (uint32_t t = 0; t < 2; ++t) {
                    const uint32_t c = col(e, j, t, k);
                    if (c / group == g) q[c] = uint8_t(z + sign(e, j, t) * (unit >> t));
                }
            }
        }
        return w;
    };
    // The first 16 experts alternate +16 and -16 logits. The other 240
    // always score zero. Only the reachable experts need storage (~51 MiB).
    SfMoeWeights layer;
    layer.router_gate = matrix(256, H);
    layer.shared_gate_scalar = matrix(1, H);
    for (const auto* t : {&layer.router_gate, &layer.shared_gate_scalar}) {
        std::memset(t->data.host_ptr, 128, t->data.nbytes);
        auto* sb = t->sb.as<uint16_t>();
        for (size_t i = 0; i < t->data.nbytes / 64; ++i) {
            sb[2*i] = bf(0.25f);
            sb[2*i+1] = bf(-32.f);
        }
    }
    for (uint32_t e = 0; e < E; ++e)
        layer.router_gate.data.as<uint8_t>()[e*H] = (e & 1u) ? 64 : 192;
    layer.shared_gate_scalar.data.as<uint8_t>()[1] = 132;
    layer.experts_gate_up = expert(2*I, H, false);
    layer.experts_down = expert(H, I, false);
    layer.shared_gate_up = expert(2*I, H, true);
    layer.shared_down = expert(H, I, true);
    auto x = [](uint32_t m, uint32_t k) {
        if (k == 0) return (m & 1u) ? -1.f : 1.f;
        const uint32_t u = (k * 0x9e3779b9u) ^ (m * 0x7feb352du);
        return ((u ^ (u >> 13)) * 0x846ca68bu) >> 31 ? -1.f : 1.f;
    };
    std::vector<uint16_t> expected(M * H);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t k = 0; k < H; ++k) sc.x_mixed.as<uint16_t>()[m*H+k] = bf(x(m, k));
        float acc[H] = {};
        for (uint32_t rank = 0; rank <= 8; ++rank) {
            const uint32_t e = rank == 0 ? E : E - 2 * rank + (m & 1u);
            auto proj = [&](uint32_t j, uint32_t k, auto value) {
                return sign(e, j, 0) * value(col(e, j, 0, k)) +
                       sign(e, j, 1) * value(col(e, j, 1, k)) * 0.5f;
            };
            float mid[I];
            auto input = [&](uint32_t k) { return x(m, k); };
            for (uint32_t j = 0; j < I; ++j) {
                const float g = proj(j, H, input);
                const float u = proj(j + I, H, input);
                mid[j] = round_bf(round_bf(g / (1.f + std::exp(-g))) * round_bf(u));
            }
            const float gate = round_bf(1.f / (1.f + std::exp(-x(m, 1))));
            for (uint32_t j = 0; j < H; ++j) {
                const float d = round_bf(proj(j, I, [&](uint32_t k){ return mid[k]; }));
                acc[j] += rank == 0 ? d * gate : round_bf(d * 0.125f);
            }
        }
        for (uint32_t j = 0; j < H; ++j) expected[m*H+j] = bf(acc[j]);
    }
    std::string err;
    auto run = [&](uint32_t m, bool tiled, bool even_rows = false) {
        std::memset(sc.branch_out.host_ptr, 0xff, m * H * 2);
        std::memset(sc.moe_indirect_args.host_ptr, 0, 64);
        std::memset(sc.moe_topk_ids.host_ptr, 0, m * 8 * 4);
        auto cb = ctx.new_command_buffer();
        const bool direct = m <= 12;
        auto enc = direct ? [cb computeCommandEncoder]
                           : [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_moe_layer_impl(enc, pc, sc, sc.x_mixed, layer, sc.branch_out, m);
        [enc endEncoding];
        check(ctx.submit_and_wait(cb, nullptr, &err), err);
        const auto* grid = sc.moe_indirect_args.as<uint32_t>();
        const bool g64 = layer.experts_gate_up.group_size == 64 && layer.experts_down.group_size == 64;
        const bool vec = g64 && m >= 8 && m <= 16 && pc.moe_m5_short;
        const bool mpp = g64 && m > 16 && pc.moe_m5_wide;
        const bool grouped = g64 && !direct && m <= 32 && !vec && !mpp;
        const uint32_t up_x = vec || grouped || mpp ? 64 : direct ? 0 : m < 512 ? 16 : 8;
        const uint32_t down_x = vec || grouped || mpp ? 256 : direct ? 0 : !tiled ? 64 : m < 512 ? 32 : m < 2048 ? 16 : 4;
        check(grid[0] == up_x && grid[4] == down_x, "unexpected MoE dispatch geometry");
        if (vec || mpp) {
            const auto* descriptors = sc.moe_gate_up_mid.as<uint32_t>();
            const uint32_t tile = m <= 24 ? 8 : m < 512 ? 16 : m < 1536 ? 32 : 64;
            const uint32_t threshold = vec ? 17 : m <= 256 ? 5 : 9;
            // Eight experts see even rows, eight see odd rows. M=17
            // requires two tiles for the nine-row experts and one for eight.
            uint32_t sparse = 0, dense = 0;
            const uint32_t odd = even_rows ? 0 : m / 2;
            for (uint32_t n : {odd, m - odd}) {
                if (!n) continue;
                if (n < threshold) sparse += 8;
                else dense += 8 * ((n + tile - 1) / tile);
            }
            const uint32_t v = std::max(1u, sparse + uint32_t(vec));
            const uint32_t shared_tiles = mpp && m <= 64 ? (m + tile - 1) / tile : 0;
            const uint32_t t = std::max(1u, dense + shared_tiles);
            check(descriptors[0] == sparse && grid[1] == v && grid[5] == v &&
                  grid[2] == 1 && grid[6] == 1, "wrong compact vector grid");
            if (mpp) check(descriptors[257*4] == dense && grid[8] == 16 && grid[12] == 32 &&
                           grid[9] == t && grid[13] == t, "wrong MPP expert tile count");
        } else if (grouped) {
            const uint32_t groups = 8u * (((m/2 + 3)/4) + (((m+1)/2 + 3)/4));
            check(grid[1] == groups && grid[5] == groups, "wrong compact Q8 expert group count");
        }
        for (uint32_t i = 0; i < m * 8; ++i) {
            check(sc.moe_topk_ids.as<uint32_t>()[i] == E - 2 - 2 * (i % 8) + (even_rows ? 0u : (i / 8) & 1u) &&
                  sc.moe_topk_weights.as<float>()[i] == 0.125f, "incorrect Q8 router IDs or weights");
        }
        const auto* out = sc.branch_out.as<uint16_t>();
        for (uint32_t i = 0; i < m * H; ++i) {
            const uint32_t ref = even_rows ? i + (i / H) * H : i;
            if (out[i] != expected[ref]) {
                std::fprintf(stderr, "Q8 MoE M=%u row=%u n=%u expected=%04x got=%04x\n",
                             m, i/H, i%H, expected[ref], out[i]);
                check(false, "Q8 MoE disagrees with CPU reference");
            }
        }
        std::printf("[PASS] Q8 MoE M=%u G%u/G%u swizzled=%d, IDs and weights exact, %u BF16 values exact\n",
                    m, layer.experts_gate_up.group_size, layer.experts_down.group_size,
                    layer.experts_gate_up.has_swizzle(), m * H);
    };
    check(ctx.commit_residency(&err), err);
    for (uint32_t m : {1u, 4u, 7u, 8u, 9u, 12u, 13u, 15u, 16u, 17u, 20u, 22u, 24u, 25u, 32u, 33u,
                       36u, 42u, 59u, 64u, 65u, 256u, 520u, M}) run(m, true);

    // Give every expert in the selected set sixteen distinct rows. This
    // exercises the hot register block and rejects duplicate descriptors.
    if (pc.moe_m5_short) {
        auto* input = sc.x_mixed.as<uint16_t>();
        for (uint32_t i = 1; i < 16; ++i)
            std::memcpy(input + i * H, input + 2 * i * H, H * sizeof(*input));
        run(16, true, true);
        for (uint32_t i = 1; i < 16; ++i)
            for (uint32_t k = 0; k < H; ++k) input[i * H + k] = bf(x(i, k));
    }

    // The 16-expert oracle above overestimates reuse on short batches.
    // Time full layers with 256 distinct expert addresses and spread the
    // router's top-8 across them using a different input per row.
    if (std::getenv("SF_PROFILE_Q8_BATCH")) {
        auto profile = layer;
        for (auto* w : {&profile.experts_gate_up, &profile.experts_down}) {
            SfWeightTensor all = matrix(w->shape[1], w->shape[2], 256);
            for (unsigned j = 0; j < 256 / E; ++j) {
                std::memcpy(all.data.as<uint8_t>() + j*w->data.nbytes, w->data.host_ptr, w->data.nbytes);
                std::memcpy(all.sb.as<uint8_t>() + j*w->sb.nbytes, w->sb.host_ptr, w->sb.nbytes);
            }
            *w = all;
        }
        profile.router_gate = matrix(256, H);
        auto& router = profile.router_gate;
        for (unsigned j = 0; j < 256 * H; ++j) {
            const uint32_t u = (j * 0x9e3779b9u) ^ (j >> 3);
            router.data.as<uint8_t>()[j] = uint8_t(((u ^ (u >> 13)) * 0x846ca68bu) >> 24);
        }
        // Keep logits near unit variance. Large gaps underflow the top-8
        // softmax and silently route most rows to the same tie-break IDs.
        for (unsigned j = 0; j < router.sb.nbytes / 2; ++j)
            router.sb.as<uint16_t>()[j] = bf(j % 2 ? -128.f/4096.f : 1.f/4096.f);
        q8_dense::swizzle(ctx, profile.shared_gate_up);
        q8_dense::swizzle(ctx, profile.shared_down);
        check(ctx.commit_residency(&err), err);
        auto plan = pc;
        plan.wide_verify = true;
        auto direct = plan;
        direct.vector_verify = true;
        for (uint32_t m : {13u, 16u, 20u, 24u, 32u, 40u, 48u, 64u}) {
            auto us = q8_dense::profile_us(ctx, m <= 32 ? 3 : 2, [&](id<MTLComputeCommandEncoder> enc, unsigned mode) {
                if (mode == 2) encode_moe_layer_impl(enc, plan, sc, sc.x_mixed, profile, sc.branch_out, m);
                else encode_moe_layer_impl<PC, 0>(enc, mode == 1 ? direct : plan, sc, sc.x_mixed, profile, sc.branch_out, m);
            });
            bool active[256] = {};
            for (unsigned j = 0; j < m*8; ++j) {
                const auto id = sc.moe_topk_ids.as<uint32_t>()[j];
                check(id < 256, "invalid profile expert ID");
                active[id] = true;
            }
            std::printf("Q8 MoE M=%u active=%td median_us tiled=%.3f direct=%.3f",
                        m, std::count(active, active+256, true), us[0], us[1]);
            if (us.size() == 3) std::printf(" grouped=%.3f", us[2]);
            std::puts("");
        }
    }

    // Independent up/down metadata in non-G64 packs. The old exact CSR
    // kernels expect swizzled strips, never a row-major alias.
    layer.experts_gate_up = expert(2*I, H, false, 32);
    layer.experts_down = expert(H, I, false, 128);
    layer.shared_gate_up = expert(2*I, H, true, 32);
    layer.shared_down = expert(H, I, true, 128);
    check(ctx.commit_residency(&err), err);
    run(4, false);
    run(13, false);
    run(32, false);
    for (auto* w : {&layer.experts_gate_up, &layer.experts_down}) {
        w->swizzled = ctx.alloc_buffer(w->data.nbytes, true, "q8_moe_swizzled");
        check(w->swizzled.valid(), "Q8 swizzle allocation failed");
        pack::swizzle_q8_matrix_g15d(w->data.as<uint32_t>(), w->swizzled.as<uint32_t>(),
                                      w->shape[0]*w->shape[1], w->shape[2]);
    }
    check(ctx.commit_residency(&err), err);
    run(32, false);
}
