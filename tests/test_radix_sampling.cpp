// Build from the project root after make all:
// clang++ -std=c++20 -O3 -Iinclude tests/test_radix_sampling.cpp -Lbuild -lsuperfast -Wl,-rpath,@executable_path -o build/test_radix_sampling
#include "sf_abi.h"

#include <cstdio>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void success(sf_status_t status, const char* what) {
    if (status != SF_OK)
        throw std::runtime_error(std::string(what) + " returned " + std::to_string(status));
}

struct Sampling {
    uint64_t seed;
    float temperature;
    float top_p = 1.0f;
    int32_t top_k = 0;
};

enum class Cache { Miss, Hit, Bypass, ResetAfterHit };
} // namespace

int main(int argc, char** argv) try {
    sf_init_cfg_t cfg{};
    const bool full = argc == 3 && std::string_view(argv[2]) == "--full-context";
    cfg.abi_version = SF_ABI_VERSION;
    cfg.model_path = argc > 1 ? argv[1] : "models/qwen4-unbound-4bit-dflash2.sfpack";
    cfg.max_slots = 1;
    cfg.max_model_len = full ? 1048576 : 512;
    cfg.kv_pool_tokens = full ? 1048576 : 2048;
    cfg.prefill_chunk_size = full ? 16384 : 128;
    cfg.spec_mode = SF_SPEC_NONE;
    cfg.enable_radix_cache = 1;
    cfg.max_radix_checkpoints = 4;
    cfg.gdn_state_bf16_ckpt = 1;
    sf_engine_t* engine = nullptr;
    success(sf_engine_create(&cfg, &engine), "create");
    std::unique_ptr<sf_engine_t, decltype(&sf_engine_destroy)> owner(engine, sf_engine_destroy);

    // An open-ended continuation avoids an almost deterministic ChatML opening.
    constexpr char text[] = "When we arrived at the harbor just before sunset, we spotted a";
    int32_t prompt[128];
    size_t length = 0;
    success(sf_engine_tokenize(engine, text, sizeof(text) - 1, prompt, 128, &length), "tokenize");
    check(length > 0 && length < 128, "expected a single short prefill chunk");
    auto metrics = [&] {
        sf_metrics_t m{};
        success(sf_engine_metrics(engine, &m), "metrics");
        return m;
    };
    uint64_t next_id = 1;
    auto run = [&](Sampling s, Cache mode, uint64_t salt = 0) {
        sf_req_params_t req{};
        req.request_id = next_id++;
        req.cache_salt_hash = salt;
        req.seed = s.seed;
        req.temperature = s.temperature;
        req.top_p = s.top_p;
        req.top_k = s.top_k;
        req.flags = SF_REQ_FLAG_IGNORE_EOS;
        if (mode == Cache::Bypass) req.flags |= SF_REQ_FLAG_NO_PREFIX_CACHE;
        req.max_tokens = mode == Cache::ResetAfterHit ? 2 : 1;
        const bool hit = mode == Cache::Hit || mode == Cache::ResetAfterHit;
        const auto before = metrics();
        uint32_t cached = 0;
        success(sf_engine_submit(engine, &req, prompt, length, &cached), "submit");
        const std::string label = "request " + std::to_string(req.request_id);
        check(cached == (hit ? length : 0), label + " unexpected cached count " + std::to_string(cached));
        if (mode == Cache::ResetAfterHit)
            success(sf_engine_reset_cache(engine), "reset with pending hit");

        int32_t first = -1;
        for (int i = 0; i < req.max_tokens; ++i) {
            sf_step_token_t token{};
            size_t count = 0;
            success(sf_engine_step(engine, &token, 1, &count), "step");
            check(count == 1 && token.request_id == req.request_id && token.token_id >= 0,
                  label + " missing token");
            const bool done = i + 1 == req.max_tokens;
            check(bool(token.is_finished) == done &&
                  token.finish_reason == (done ? SF_FINISH_LENGTH : SF_FINISH_NONE),
                  label + " unexpected finish");
            if (!i) first = token.token_id;
        }
        const auto after = metrics();
        check(after.active_slots == 0, label + " leaked a slot");
        check(after.prefill_tokens_total - before.prefill_tokens_total == length - cached,
              label + " unexpected prefill work");
        check(after.cached_prefix_tokens_total - before.cached_prefix_tokens_total == cached,
              label + " inconsistent cache metrics");
        return first;
    };

    const Sampling greedy{0, 0.0f};
    const int32_t initial = run(greedy, Cache::Miss);
    std::set<int32_t> sampled;
    const Sampling cases[] = {
        greedy, {42, 1.0f}, {42, 0.7f}, {42, 0.9f, 0.75f},
        {42, 1.0f, 1.0f, 7}, {42, 1.0f, 0.85f, 12},
        {1, 2.5f}, {2, 2.5f}, {3, 2.5f}, {4, 2.5f},
    };
    for (auto s : cases) {
        const auto cold = run(s, Cache::Bypass);
        const auto warm = run(s, Cache::Hit);
        check(cold == warm, "cached and fresh tokens differ for seed " + std::to_string(s.seed));
        if (s.temperature == 2.5f) sampled.insert(warm);
    }
    check(sampled.size() > 1, "different seeds replayed a single sampled winner");
    check(run(greedy, Cache::Bypass, 99) == initial, "bypass changed greedy token");
    check(run(greedy, Cache::Miss, 99) == initial, "salt isolation failed");
    check(run(greedy, Cache::Hit, 99) == initial, "salted replay changed greedy token");
    check(run(greedy, Cache::ResetAfterHit) == initial, "reset invalidated pending hit");
    check(run(greedy, Cache::Miss) == initial, "reset did not discard old checkpoint");

    // A changed suffix must hit the document boundary, then reconstruct
    // the same recurrent state as the uncached path. Exercise both ends
    // of the 32..95 token final-chunk range, across multiple chunks.
    auto generate = [&](const std::vector<int32_t>& ids, uint32_t expected,
                        bool bypass, Sampling sampling) {
        sf_req_params_t req{};
        req.request_id = next_id++;
        req.max_tokens = 6;
        req.flags = SF_REQ_FLAG_IGNORE_EOS;
        if (bypass) req.flags |= SF_REQ_FLAG_NO_PREFIX_CACHE;
        req.temperature = sampling.temperature;
        req.seed = sampling.seed;
        req.top_p = sampling.top_p;
        req.top_k = sampling.top_k;
        auto collect = [](void* p, const sf_step_token_t* tok) {
            if (tok->token_id >= 0)
                static_cast<std::vector<int32_t>*>(p)->push_back(tok->token_id);
            return 0;
        };
        std::vector<int32_t> tokens;
        uint32_t cached = 0;
        success(sf_engine_generate_sync(engine, &req, ids.data(), ids.size(), collect,
                                        &tokens, &cached, nullptr), "generate");
        check(cached == expected, "wrong document checkpoint " + std::to_string(cached));
        check(tokens.size() == 6u, "incomplete continuation");
        return tokens;
    };
    if (full) {
        // An unaligned short prompt should finish in a single prefill pass.
        std::vector<int32_t> ids(659);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = prompt[i % length];
        success(sf_engine_reset_cache(engine), "short reset");
        const auto steps = metrics().steps_total;
        const auto cold = generate(ids, 0, false, greedy);
        check(metrics().steps_total == steps + 6, "unexpected short document split");
        check(cold == generate(ids, ids.size(), false, greedy), "short replay");
        ids.back() = 42;
        check(generate(ids, 0, false, greedy) == generate(ids, 0, true, greedy), "short prompt changed");
    }
    const size_t prefix = full ? 4096 : 192;
    for (size_t tail : {32u, 95u}) {
        success(sf_engine_reset_cache(engine), "document reset");
        std::vector<int32_t> ids(prefix + tail);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = prompt[i % length];
        const auto cold = generate(ids, 0, false, greedy);
        check(cold == generate(ids, ids.size(), false, greedy), "greedy full continuation");
        const Sampling sampled_req{74, 1.0f};
        auto ref = generate(ids, 0, true, sampled_req);
        check(ref == generate(ids, ids.size(), false, sampled_req), "resampled full continuation");
        ids.back() = ids.back() == 42 ? 43 : 42;
        ref = generate(ids, 0, true, sampled_req);
        check(ref == generate(ids, prefix, false, sampled_req), "resampled partial continuation");
    }
    success(sf_engine_reset_cache(engine), "final reset");
    check(metrics().kv_used_pages == 0, "leaked KV pages");
    std::printf("PASS: %zu-token replay, %zu seeded samples, filters, salt, reset, 32/95-token tails\n",
                length, sampled.size());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
