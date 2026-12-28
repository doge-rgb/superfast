// Synthetic Q8_G64 inputs exercise the production host dispatcher and PSOs.
// Dyadic scales make the FP32 reductions exact even with different SIMD trees.
namespace q8_dense {

static SfWeightTensor matrix(SfMetalContext& ctx, uint32_t n, uint32_t k) {
    SfWeightTensor w;
    w.ndim = 2;
    w.shape[0] = n;
    w.shape[1] = k;
    w.quant_bits = 8;
    w.group_size = 64;
    w.dtype = pack::SF_DTYPE_Q8_AFFINE;
    w.data = ctx.alloc_buffer(n * k, true, "q8_matrix");
    w.sb = ctx.alloc_buffer(n * k / 16, true, "q8_scale_bias");
    check(w.data.valid() && w.sb.valid(), "Q8 matrix allocation");
    return w;
}

static void swizzle(SfMetalContext& ctx, SfWeightTensor& w) {
    w.swizzled = ctx.alloc_buffer(w.data.nbytes, true, "q8_swizzled");
    check(w.swizzled.valid(), "Q8 swizzle allocation");
    pack::swizzle_q8_matrix_g15d(w.data.as<uint32_t>(), w.swizzled.as<uint32_t>(), w.shape[0], w.shape[1]);
}

static float weight(const SfWeightTensor& w, uint32_t idx) {
    const uint16_t* sb = w.sb.as<uint16_t>() + 2 * (idx / 64);
    return w.data.as<uint8_t>()[idx] * q8_f32(sb[0]) + q8_f32(sb[1]);
}

static float round_bf(float x) { return q8_f32(q8_bf16(x)); }

static void exact(float got, float want, const char* what, uint32_t m, uint32_t i) {
    if (got != want) {
        std::fprintf(stderr, "%s M=%u index=%u got=%.9g expected=%.9g\n", what, m, i, got, want);
        check(false, what);
    }
}

// Opt-in, warm-buffer microbenchmarks. Alternate the order to limit clock
// ramp bias. Report the median GPU time per dispatch, never a pass criterion.
template <typename Encode>
static std::vector<double> profile_us(SfMetalContext& ctx, uint32_t count, Encode encode) {
    constexpr unsigned repeats = 8;
    std::vector<std::vector<double>> times(count);
    for (unsigned round = 0; round < 11; ++round) {
        for (unsigned v = 0; v < count; ++v) {
            const unsigned i = (round + v) % count;
            auto cb = ctx.new_command_buffer();
            auto enc = [cb computeCommandEncoder];
            for (unsigned j = 0; j < repeats; ++j) encode(enc, i);
            [enc endEncoding];
            double ms = 0;
            std::string error;
            check(ctx.submit_and_wait(cb, &ms, &error), error);
            if (round >= 2) times[i].push_back(ms * 1000.0 / repeats);
        }
    }
    std::vector<double> medians;
    for (auto& samples : times) {
        std::sort(samples.begin(), samples.end());
        medians.push_back(samples[samples.size() / 2]);
    }
    return medians;
}

template <typename PC>
static void profile_qmm(SfMetalContext& ctx, const PC& pc) {
    constexpr uint32_t K = 2048;
    const auto& sc = ctx.scratch();
    auto w = matrix(ctx, 8192, K);
    for (uint32_t i = 0; i < w.data.nbytes; ++i) w.data.as<uint8_t>()[i] = uint8_t(i * 13u ^ (i >> 6));
    for (uint32_t i = 0; i < w.sb.nbytes / 2; ++i) w.sb.as<uint16_t>()[i] = q8_bf16(i % 2 ? -.5f : 1.f/256.f);
    for (uint32_t i = 0; i < 8 * K; ++i) sc.x_mixed.as<uint16_t>()[i] = q8_bf16((int(i % 23) - 11) / 16.f);
    std::string error;
    check(ctx.commit_residency(&error), error);
    for (uint32_t n : {2048u, 8192u}) {
        for (uint32_t m : {1u, 4u, 8u}) {
            const SfQmmParams p{m, K, n, 64u, 8u, 0u, K, n};
            auto t = profile_us(ctx, m == 1 ? 3 : 2, [&](id<MTLComputeCommandEncoder> enc, unsigned i) {
                [enc setComputePipelineState:i == 0 ? pc.qmm_decode_q8_g64 :
                    (i == 1 && m == 1 ? pc.qmm_rowmajor_m1 : pc.qmm_rowmajor)];
                bind_buf(enc, sc.x_mixed, pc.dummy_buf, 0);
                bind_buf(enc, w.data, pc.dummy_buf, 1);
                bind_buf(enc, w.sb, pc.dummy_buf, 2);
                bind_buf(enc, sc.H_alt, pc.dummy_buf, 3);
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n / (i == 0 ? 4u : 8u), 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            std::printf("Q8 QMM K=%u N=%u M=%u median_us one_col=%.3f legacy=%.3f", K,n,m,t[0],t[1]);
            if (m == 1) std::printf(" dot2=%.3f", t[2]);
            std::puts("");
        }
    }
}

// Pin the two available Q8 kernels independently of the dispatch crossover.
// Both paths see the same exactly representable dyadic weights. The
// verification split-K kernels only support Q4 and BF16.
template <typename PC>
static void profile_batch_qmm(SfMetalContext& ctx, const PC& pc) {
    struct Shape { uint32_t k, n, flags; };
    constexpr Shape shapes[] = {
        {2048, kGdnFusedInDim, 0}, {2048, kQsaFusedInDim, 0},
        {4096, 2048, 0}, {8192, 256, kQmmFlagOutF32},
        {256, 8192, kQmmFlagOutF32}, {2048, 32768, kQmmFlagOutF32} // vocabulary slice
    };
    for (const auto [k, n, flags] : shapes) {
        SfWeightTensor w = matrix(ctx, n, k);
        SfBufferSlice x = ctx.alloc_buffer(48 * k * 2, true, "q8_batch_x");
        const uint32_t bytes = 48 * n * (flags ? 4 : 2);
        SfBufferSlice y[] = {ctx.alloc_buffer(bytes, true, "q8_batch_reg"),
                             ctx.alloc_buffer(bytes, true, "q8_batch_vec")};
        check(x.valid() && y[0].valid() && y[1].valid(), "Q8 batch profile allocations");
        for (uint32_t i = 0; i < n * k; ++i)
            w.data.as<uint8_t>()[i] = uint8_t(i * 157u ^ (i >> 6) ^ (i >> 13));
        for (uint32_t i = 0; i < n * k / 64; ++i) {
            w.sb.as<uint16_t>()[2 * i] = q8_bf16(1.f / 256.f);
            w.sb.as<uint16_t>()[2 * i + 1] = q8_bf16(-.5f);
        }
        for (uint32_t i = 0; i < 48 * k; ++i) x.as<uint16_t>()[i] = q8_bf16((int(i % 7) - 3) / 8.f);
        swizzle(ctx, w);
        std::string error;
        check(ctx.commit_residency(&error), error);
        for (uint32_t m : {8u, 9u, 12u, 13u, 16u, 17u, 24u, 32u, 48u}) {
            const SfQmmParams p{m, k, n, 64u, 8u, flags, k, n};
            for (auto& dst : y) std::memset(dst.host_ptr, 0xff, bytes);
            auto t = profile_us(ctx, 2, [&](id<MTLComputeCommandEncoder> enc, unsigned i) {
                [enc setComputePipelineState:i ? pc.qmm_decode_q8_g64 : pc.qmm_regdirect_64];
                bind_buf(enc, x, pc.dummy_buf, 0);
                bind_buf(enc, i ? w.data : w.swizzled, pc.dummy_buf, 1);
                bind_buf(enc, w.sb, pc.dummy_buf, 2);
                bind_buf(enc, y[i], pc.dummy_buf, 3);
                [enc setBytes:&p length:sizeof(p) atIndex:4];
                const auto grid = i ? MTLSizeMake(n / 4, (m + 7) / 8, 1)
                                    : MTLSizeMake(n / 64, (m + 15) / 16, 1);
                [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            });
            for (uint32_t j = 0; j < m * n; ++j) {
                auto value = [&](unsigned i) {
                    return flags ? y[i].as<float>()[j] : q8_f32(y[i].as<uint16_t>()[j]);
                };
                exact(value(0), value(1), "Q8 batch regdirect/vector", m, j);
            }
            std::printf("Q8 batch QMM K=%u N=%u M=%u median_us regdirect=%.3f vector=%.3f\n",
                        k, n, m, t[0], t[1]);
        }
    }
}

template <typename PC>
static void qmm(SfMetalContext& ctx, const PC& pc) {
    std::string error;
    constexpr uint32_t N = 72, K = 512, X = K + 8, Y = N + 8, max_m = 300;
    auto w = matrix(ctx, N, K);
    auto x = ctx.alloc_buffer(max_m * X * 2, true, "q8_x");
    auto y = ctx.alloc_buffer(max_m * Y * 4, true, "q8_y");
    check(x.valid() && y.valid(), "Q8 QMM allocations");
    for (uint32_t i = 0; i < max_m * X; ++i)
        x.as<uint16_t>()[i] = q8_bf16((int((i * 73u ^ (i >> 5)) % 9u) - 4) / 8.f);
    for (uint32_t i = 0; i < N * K; ++i) {
        w.data.as<uint8_t>()[i] = uint8_t((i * 157u) ^ (i >> 6));
        if (i % 64u == 0u) {
            const float scale = (1u + ((i >> 6) & 1u)) / 128.f;
            w.sb.as<uint16_t>()[i / 32] = q8_bf16(scale);
            // High codes cross BF16 spacing boundaries. MMA must round
            // the dequantized weights, while the GEMV dot stays FP32.
            w.sb.as<uint16_t>()[i / 32 + 1] = q8_bf16(-scale * (64.5f + ((i >> 7) & 31u)));
        }
    }
    swizzle(ctx, w);
    check(ctx.commit_residency(&error), error);
    auto exercise = [&](uint32_t m, bool verify) {
        auto dispatch = pc;
        dispatch.wide_verify = dispatch.vector_verify = verify;
        std::vector<float> expected(m * N);
        for (uint32_t n = 0; n < N; ++n) {
            float row[K];
            for (uint32_t k = 0; k < K; ++k) {
                const float v = weight(w, n * K + k);
                row[k] = (m <= 8 || verify) ? v : round_bf(v);
            }
            for (uint32_t r = 0; r < m; ++r)
                for (uint32_t k = 0; k < K; ++k)
                    expected[r * N + n] += q8_f32(x.as<uint16_t>()[r * X + k]) * row[k];
        }
        auto run = [&](SfWeightTensor matrix, uint32_t flags) {
            std::memset(y.host_ptr, 0xff, y.nbytes);
            auto cb = ctx.new_command_buffer();
            auto enc = [cb computeCommandEncoder];
            encode_qmm_impl(enc, dispatch, x, matrix, y, m, flags, X, Y);
            [enc endEncoding];
            check(ctx.submit_and_wait(cb, nullptr, &error), error);
            for (uint32_t r = 0; r < m; ++r) {
                for (uint32_t n = 0; n < N; ++n) {
                    const uint32_t i = r * Y + n;
                    const float want = expected[r * N + n];
                    if (flags) exact(y.as<float>()[i], want, "Q8 QMM F32", m, i);
                    else exact(q8_f32(y.as<uint16_t>()[i]), round_bf(want), "Q8 QMM BF16", m, i);
                }
            }
        };
        run(w, kQmmFlagOutF32);
        if (verify || m == 1 || m == 16 || m == 300) run(w, 0);
        if (m == 9 || m == 64) {
            auto plain = w;
            plain.swizzled = {};
            run(plain, kQmmFlagOutF32);
        }
    };
    for (uint32_t m : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 16u, 64u, 300u}) exercise(m, false);
    // The row offset must honor padded X/Y strides and both output element
    // sizes, even when only the last row of a proposal occupies the tile.
    for (uint32_t m : {9u, 16u, 19u, 32u, 64u}) exercise(m, true);
    // Odd N forces the two-column M=1 path, including a single final column.
    w.shape[0] = N - 1;
    auto cb = ctx.new_command_buffer();
    auto enc = [cb computeCommandEncoder];
    encode_qmm_impl(enc, pc, x, w, y, 1, kQmmFlagOutF32);
    [enc endEncoding];
    check(ctx.submit_and_wait(cb, nullptr, &error), error);
    for (uint32_t n = 0; n < N - 1; ++n) {
        float sum = 0;
        for (uint32_t k = 0; k < K; ++k) sum += q8_f32(x.as<uint16_t>()[k]) * weight(w, n * K + k);
        exact(y.as<float>()[n], sum, "Q8 dot2 M=1", 1, n);
    }
    std::puts("[PASS] Q8_G64 QMM M=1..9,16,64,300, dot2, swizzled + plain, exact FP32/BF16");
}

// At production projection sizes, one nonzero input per row isolates one
// affine weight. Halfway cases distinguish FP32 GEMV from BF16 MMA and
// catch accidentally binding the swizzled matrix to the vector dispatch.
template <typename PC>
static void projection_boundaries(SfMetalContext& ctx, const PC& pc) {
    struct Shape { uint32_t k, n, limit; };
    for (const auto [k, n, limit] : {Shape{4096, 2048, 48}, Shape{2048, kQsaFusedInDim, 12}}) {
        SfWeightTensor w = matrix(ctx, n, k);
        SfBufferSlice x = ctx.alloc_buffer((limit+1) * k * 2, true, "q8_projection_x");
        SfBufferSlice y = ctx.alloc_buffer((limit+1) * n * 4, true, "q8_projection_y");
        check(x.valid() && y.valid(), "Q8 projection allocations");
        std::memset(x.host_ptr, 0, x.nbytes);
        for (unsigned i = 0; i <= limit; ++i) x.as<uint16_t>()[i*k + i*73] = q8_bf16(1.f);
        for (unsigned i = 0; i < n*k; ++i)
            w.data.as<uint8_t>()[i] = uint8_t(128 + ((i*13u ^ (i>>8)) & 127u));
        for (unsigned i = 0; i < w.sb.nbytes/2; ++i)
            w.sb.as<uint16_t>()[i] = q8_bf16(i%2 ? -1.f/512.f : 1.f/256.f);
        swizzle(ctx, w);
        std::string error;
        check(ctx.commit_residency(&error), error);
        for (uint32_t m : {2u, 8u, limit, limit+1}) {
            std::memset(y.host_ptr, 0xff, y.nbytes);
            auto cb = ctx.new_command_buffer();
            auto enc = [cb computeCommandEncoder];
            encode_qmm_impl(enc, pc, x, w, y, m, kQmmFlagOutF32);
            [enc endEncoding];
            check(ctx.submit_and_wait(cb, nullptr, &error), error);
            for (unsigned i = 0; i < m*n; ++i) {
                const auto v = weight(w, (i%n)*k + (i/n)*73);
                // MPP reconstructs each operand as BF16 once its width reaches 17.
                const bool vector = m <= limit && (!pc.m5 || m <= 16u);
                exact(y.as<float>()[i], vector ? v : round_bf(v), "Q8 projection crossover", m, i);
            }
        }
    }
    std::puts("[PASS] Q8_G64 swizzled QSA input and attention output crossovers, exact FP32");
}

// The shared router and paired GEMV must exactly reproduce a one-row
// dispatch for every row, including non-dyadic accumulated results.
template <typename PC>
static void verify_rows(SfMetalContext& ctx, const PC& pc) {
    constexpr uint32_t K = 2048, M = 16;
    const auto& sc = ctx.scratch();
    for (uint32_t n : {256u, 2048u}) {
        auto w = matrix(ctx, n, K);
        for (uint32_t i = 0; i < n*K; ++i)
            w.data.as<uint8_t>()[i] = uint8_t((i*317u) ^ (i >> 9));
        for (uint32_t i = 0; i < n*K/32; ++i)
            w.sb.as<uint16_t>()[i] = q8_bf16(i%2 ? -0.832f : (i%17+1)*.00097f);
        for (uint32_t i = 0; i < M*K; ++i)
            sc.x_mixed.as<uint16_t>()[i] = q8_bf16((int(i*71u%173u)-87) / 53.f);
        std::string error;
        check(ctx.commit_residency(&error), error);
        auto opts = pc;
        opts.vector_verify = true;
        for (uint32_t m : {4u, 8u, 9u, 12u, M}) {
            auto cb = ctx.new_command_buffer();
            auto enc = [cb computeCommandEncoder];
            encode_qmm_impl(enc, opts, sc.x_mixed, w, sc.logits_f32, m, kQmmFlagOutF32);
            for (uint32_t r = 0; r < m; ++r) {
                auto x = sc.x_mixed, y = sc.logits_f32;
                x.offset += r*K*2u;
                y.offset += (M+r)*n*4u;
                encode_qmm_impl(enc, opts, x, w, y, 1, kQmmFlagOutF32);
            }
            [enc endEncoding];
            check(ctx.submit_and_wait(cb, nullptr, &error), error);
            auto y = sc.logits_f32.as<float>();
            for (uint32_t i = 0; i < m*n; ++i) exact(y[i], y[M*n+i], "Q8 root vs tree", m, i);
        }
    }
    std::puts("[PASS] Q8_G64 router and dense M=4,8,9,12,16 match root FP32");
}

// Keep the full vocabulary but reduce K to one affine group (~16 MiB).
// Each activation selects one byte, so logits and greedy ties are exact.
template <typename PC>
static void lm_head(SfMetalContext& ctx, const PC& pc) {
    constexpr uint32_t K = 64, V = kVocabSize;
    const auto& sc = ctx.scratch();
    auto w = matrix(ctx, V, K);
    std::memset(w.data.host_ptr, 0, w.data.nbytes);
    std::memset(sc.x_mixed.host_ptr, 0, 16 * K * 2);
    for (uint32_t n = 0; n < V; ++n) {
        w.sb.as<uint16_t>()[2 * n] = q8_bf16(1.f / 64.f);
        w.sb.as<uint16_t>()[2 * n + 1] = q8_bf16(-2.f);
        for (uint32_t r = 0; r < 16; ++r)
            w.data.as<uint8_t>()[n * K + r * 4] = uint8_t(n * 13u + r * 47u);
    }
    std::string error;
    check(ctx.commit_residency(&error), error);
    for (uint32_t m : {1u, 2u, 3u, 6u, 8u, 9u, 12u, 16u}) {
        const bool gumbel = m > 1;
        for (uint32_t r = 0; r < m; ++r) {
            sc.x_mixed.as<uint16_t>()[r * K + r * 4] = q8_bf16(1.f);
            sc.lm_gumbel_rows.as<SfLmGumbelRowHost>()[r] =
                SfLmGumbelRowHost{42u, 100u + r, 2.f, .5f, r & 1u, 0u};
        }
        auto cb = ctx.new_command_buffer();
        auto enc = [cb computeCommandEncoder];
        auto dispatch = pc;
        dispatch.vector_verify = true;
        encode_lm_head_impl(enc, dispatch, sc, sc.x_mixed, w, m, true, false);
        encode_lm_head_impl(enc, dispatch, sc, sc.x_mixed, w, m, false, false, gumbel);
        [enc endEncoding];
        check(ctx.submit_and_wait(cb, nullptr, &error), error);
        std::vector<float> logits(V);
        for (uint32_t r = 0; r < m; ++r) {
            for (uint32_t n = 0; n < V; ++n) {
                logits[n] = weight(w, n * K + r * 4);
                exact(sc.logits_f32.as<float>()[r * V + n], logits[n], "Q8 LM logits", m, n);
            }
            spec::SampleParams p;
            p.temperature = (r & 1u) ? .5f : 0.f;
            const auto token = spec::sample_token_exact(logits.data(), V, 100u + r, p);
            check(sc.greedy_out_ids.as<int32_t>()[r] == token, "Q8 LM greedy/Philox token");
        }
    }
    std::puts("[PASS] Q8_G64 LM M=1,2,3,6,8,9,12,16, full vocabulary, exact FP32 logits, greedy ties and Philox");
}

// Every HC down/inj row selects one element per stream, every up row
// selects one low-rank element. Nonzero affine biases encode the other zeros.
static uint32_t tap(uint32_t n, uint32_t s, uint32_t width) {
    return s * width + ((n * 73u + s * 137u + 23u) % width);
}

static SfWeightTensor projection(SfMetalContext& ctx, uint32_t n, uint32_t k) {
    SfWeightTensor w = matrix(ctx, n, k);
    const uint32_t streams = k == 8192 ? 4 : 1;
    for (uint32_t g = 0; g < n * k / 64; ++g) {
        const uint8_t zero = 1u + (g % 3u);
        const float scale = (1u + (g % 2u)) / 128.f;
        w.sb.as<uint16_t>()[2 * g] = q8_bf16(scale);
        w.sb.as<uint16_t>()[2 * g + 1] = q8_bf16(-zero * scale);
        std::memset(w.data.as<uint8_t>() + 64u * g, zero, 64u);
    }
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t s = 0; s < streams; ++s)
            w.data.as<uint8_t>()[i * k + tap(i, s, k / streams)] += ((i + s) & 1u) ? 64u : 32u;
    if (n >= 8) swizzle(ctx, w);
    return w;
}

template <typename PC>
static void hc(SfMetalContext& ctx, const PC& pc) {
    std::string error;
    const auto& sc = ctx.scratch();
    SfHcWeights h;
    h.down = projection(ctx, 256, 8192);
    h.inj = projection(ctx, 4, 8192);
    h.up = projection(ctx, 8192, 256);
    h.norm.data = ctx.alloc_buffer(8192 * 2, true, "q8_hc_norm");
    auto residual = ctx.alloc_buffer(8192 * 2, true, "q8_residual");
    auto prev = ctx.alloc_buffer(4 * 4, true, "q8_inj_prev");
    check(h.norm.data.valid() && residual.valid() && prev.valid(), "Q8 HC allocation");
    for (uint32_t i = 0; i < 8192; ++i) h.norm.data.as<uint16_t>()[i] = q8_bf16((int(i % 3u) - 1) / 4.f);
    for (uint32_t s = 0; s < 4; ++s) prev.as<float>()[s] = (s + 1u) / 4.f;
    for (uint32_t i = 0; i < 2048; ++i) sc.branch_out.as<uint16_t>()[i] = q8_bf16(i % 2 ? .5f : -.5f);
    check(ctx.commit_residency(&error), error);
    const auto input = [](uint32_t i) { return ((i * 0x9e3779b9u) >> 31) ? 1.f : -1.f; };
    auto run = [&](uint32_t m, bool fused, bool inject) {
        for (uint32_t i = 0; i < m * 8192; ++i) {
            const float delta = fused ? q8_f32(sc.branch_out.as<uint16_t>()[i % 2048]) * prev.as<float>()[i / 2048] : 0;
            sc.H_main.as<uint16_t>()[i] = q8_bf16(input(i) - delta);
        }
        const auto& low = m > (pc.m5 ? 16u : kQ8HcSplitMax) ? sc.attn_mid : sc.hc_lowrank_tmp;
        std::memset(low.host_ptr, 0xff, m * 256 * 2);
        std::memset(sc.x_mixed.host_ptr, 0xff, m * 2048 * 2);
        std::memset(sc.hc_inj_w.host_ptr, 0xff, m * 4 * 4);
        auto cb = ctx.new_command_buffer();
        auto enc = [cb computeCommandEncoder];
        if (fused) {
            encode_hc_fused_step_m1(enc, pc, sc, sc.H_main, sc.branch_out, prev, residual,
                                    pc.dummy_buf, 0xFFFFFFFFu, h, sc.x_mixed, sc.hc_inj_w, inject);
        } else {
            encode_hc_pre_impl(enc, pc, sc, sc.H_main, h, sc.x_mixed, sc.hc_inj_w, m, inject);
        }
        [enc endEncoding];
        check(ctx.submit_and_wait(cb, nullptr, &error), error);
        for (uint32_t r = 0; r < m; ++r) {
            float u[8192], rank[256];
            const float inv = 1.f / std::sqrt(1.f + kRmsNormEps);
            for (uint32_t i = 0; i < 8192; ++i) {
                const uint32_t j = r * 8192 + i;
                u[i] = round_bf(input(j) * inv * (1.f + q8_f32(h.norm.data.as<uint16_t>()[i])));
                if (fused) exact(q8_f32(residual.as<uint16_t>()[j]), input(j), "HC residual", m, j);
                exact(q8_f32(sc.H_alt.as<uint16_t>()[j]), u[i], "HC norm", m, j);
            }
            for (uint32_t n = 0; n < (inject ? 260u : 256u); ++n) {
                const auto& w = n < 256 ? h.down : h.inj;
                const uint32_t col = n % 256;
                float z = 0;
                for (uint32_t s = 0; s < 4; ++s) {
                    const uint32_t k = tap(col, s, 2048);
                    z += u[k] * weight(w, col * 8192 + k);
                }
                z *= .25f;
                if (n < 256) {
                    rank[n] = round_bf(z / (1.f + std::exp(-z)));
                    exact(q8_f32(low.template as<uint16_t>()[r * 256 + n]), rank[n], "HC down", m, r * 256 + n);
                } else {
                    exact(sc.hc_inj_w.as<float>()[r * 4 + col], round_bf(2.f / (1.f + std::exp(-z))),
                          "HC inj", m, r * 4 + col);
                }
            }
            for (uint32_t d = 0; d < 2048; ++d) {
                float sum = 0;
                for (uint32_t s = 0; s < 4; ++s) {
                    const uint32_t n = s * 2048 + d, k = tap(n, 0, 256);
                    const float z = rank[k] * weight(h.up, n * 256 + k);
                    sum += u[n] * round_bf(1.f / (1.f + std::exp(-z)));
                }
                exact(q8_f32(sc.x_mixed.as<uint16_t>()[r * 2048 + d]), round_bf(sum / 4.f), "HC mix", m, r * 2048 + d);
            }
        }
    };
    for (uint32_t m : {1u, 2u, 8u, 16u, 17u, 24u, 32u, 64u, 65u}) run(m, false, true);
    run(1, true, true);
    run(1, true, false);
    std::puts("[PASS] Q8_G64 HC M=1,2,8,16,17,24,32,64,65 and fused M=1 with/without injection, exact BF16");
    if (std::getenv("SF_PROFILE_Q8_BATCH")) {
        for (uint32_t m : {16u, 17u, 24u, 32u, 48u, 64u, 96u, 128u, 256u}) {
            auto us = profile_us(ctx, 2, [&](id<MTLComputeCommandEncoder> enc, unsigned split) {
                if (split) encode_hc_pre_impl<PC, 256>(enc, pc, sc, sc.H_main, h, sc.x_mixed, sc.hc_inj_w, m, true);
                else encode_hc_pre_impl<PC, 0>(enc, pc, sc, sc.H_main, h, sc.x_mixed, sc.hc_inj_w, m, true);
            });
            std::printf("Q8 HC M=%u median_us tiled=%.3f split=%.3f\n", m, us[0], us[1]);
        }
    }
    if (std::getenv("SF_PROFILE_Q8")) {
        const SfHcWeightMetaHost wm{8u, 64u, 8u, 64u};
        const SfHcParams fp{1u, 0u, kRmsNormEps, 0u}; // SfRtHcFusedM1Params
        auto t = profile_us(ctx, 2, [&](id<MTLComputeCommandEncoder> enc, unsigned i) {
            [enc setComputePipelineState:i == 0 ? pc.hc_inject_down_q8 : pc.hc_inject_norm_down_m1];
            bind_buf(enc, sc.H_main, pc.dummy_buf, 0);
            bind_buf(enc, sc.branch_out, pc.dummy_buf, 1);
            bind_buf(enc, prev, pc.dummy_buf, 2);
            bind_buf(enc, residual, pc.dummy_buf, 3);
            bind_buf(enc, h.norm.data, pc.dummy_buf, 5);
            bind_buf(enc, sc.H_alt, pc.dummy_buf, 6);
            bind_buf(enc, h.down.data, pc.dummy_buf, 7);
            bind_buf(enc, h.down.sb, pc.dummy_buf, 8);
            bind_buf(enc, h.inj.data, pc.dummy_buf, 9);
            bind_buf(enc, h.inj.sb, pc.dummy_buf, 10);
            bind_buf(enc, sc.hc_lowrank_tmp, pc.dummy_buf, 11);
            bind_buf(enc, sc.hc_inj_w, pc.dummy_buf, 12);
            [enc setBytes:&fp length:sizeof(fp) atIndex:13];
            [enc setBytes:&wm length:sizeof(wm) atIndex:14];
            [enc dispatchThreadgroups:MTLSizeMake(i == 0 ? 260u : 33u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        });
        std::printf("Q8 HC fused M=1 median_us split260=%.3f legacy33=%.3f\n", t[0], t[1]);
    }
}
} // namespace q8_dense

template <typename PC>
static void test_q8_dense(SfMetalContext& ctx, const PC& pc) {
    q8_dense::qmm(ctx, pc);
    q8_dense::projection_boundaries(ctx, pc);
    q8_dense::verify_rows(ctx, pc);
    q8_dense::lm_head(ctx, pc);
    if (std::getenv("SF_PROFILE_Q8")) q8_dense::profile_qmm(ctx, pc);
    if (std::getenv("SF_PROFILE_Q8_BATCH")) q8_dense::profile_batch_qmm(ctx, pc);
    q8_dense::hc(ctx, pc);
}
