// Fixed raw-ID conformance smoke. Run from the repository root with
// SF_TOKENIZER_PATH set to the source model and pass TARGET.sfpack DRAFT.sfpack.
#include "sf_golden_fixture.hpp"
#include "sf_config.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <memory>
#include <stdexcept>

using namespace sf::test;

namespace {
using Tokens = std::vector<int32_t>;

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

void checked(sf_status_t status, const std::string& operation) {
    if (status != SF_OK)
        throw std::runtime_error(operation + " failed, status=" + std::to_string(status));
}

const char* mode_name(uint32_t mode) {
    return mode == SF_SPEC_NONE ? "none" : mode == SF_SPEC_MTP ? "mtp" : "dflash2-tree";
}

size_t common_prefix(const Tokens& a, const Tokens& b) {
    return std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin();
}

struct Runner {
    sf_engine_t* engine;
    uint64_t request = 0;
    unsigned comparisons = 0, failures = 0;

    void reset() {
        checked(sf_engine_reset_cache(engine), "reset cache");
        sf_metrics_t m{};
        checked(sf_engine_metrics(engine, &m), "cache metrics");
        require(!m.active_slots && !m.radix_cached_nodes && !m.kv_used_pages, "live slot or KV page after reset");
    }

    sf_runtime_metrics_t stats() const {
        sf_runtime_metrics_t s{};
        checked(sf_engine_runtime_metrics(engine, &s), "runtime metrics");
        return s;
    }

    StreamCapture generate(const std::string& label, const Tokens& prompt, int limit,
                           uint32_t mode, uint32_t flags, uint32_t expected_cached = 0,
                           uint64_t seed = 0, float temperature = 0.f) {
        sf_req_params_t p{};
        p.request_id = ++request;
        p.seed = seed;
        p.temperature = temperature;
        p.top_p = 1.0f;
        p.max_tokens = limit;
        p.spec_mode_override = mode;
        p.flags = flags;
        const auto before = stats();
        uint32_t cached = 0, emitted = 0;
        StreamCapture cap{};
        cap.t0_ms = now_ms();
        checked(sf_engine_generate_sync(engine, &p, prompt.data(), prompt.size(),
            capture_token_cb, &cap, &cached, &emitted), label);
        const auto after = stats();
        const auto resumed = after.mtp_prefix_resumes - before.mtp_prefix_resumes;
        const auto fallback = after.mtp_prefix_fallbacks - before.mtp_prefix_fallbacks;
        const auto proposed = after.mtp_proposed_total - before.mtp_proposed_total;
        const auto accepted = after.mtp_accepted_total - before.mtp_accepted_total;
        std::printf("%s %s prompt=%zu cached=%u mtp=%" PRIu64 "/%" PRIu64
                    " resume=%" PRIu64 " fallback=%" PRIu64 " finish=%u ids=[",
                    label.c_str(), mode_name(mode), prompt.size(), cached, accepted, proposed,
                    resumed, fallback, unsigned(cap.finish_reason));
        for (size_t i = 0; i < cap.tokens.size(); ++i) std::printf("%s%d", i ? "," : "", cap.tokens[i]);
        std::puts("]");
        require(emitted == cap.tokens.size() && emitted > 0 &&
                (cap.finish_reason == SF_FINISH_STOP ||
                 (cap.finish_reason == SF_FINISH_LENGTH && emitted == uint32_t(limit))),
                label + " invalid generated stream");
        require(cached == expected_cached, label + " unexpected prefix hit length");
        if (expected_cached && mode == SF_SPEC_MTP) {
            require(resumed == 1 && !fallback && proposed > 0,
                    label + " expected a resumed MTP proposal without fallback");
        }
        require(!after.bf16_fallback_dispatches, label + " routed MoE fell back to BF16");
        return cap;
    }

    void compare(const std::string& label, const StreamCapture& reference, const StreamCapture& got) {
        ++comparisons;
        const size_t n = common_prefix(reference.tokens, got.tokens);
        const bool ok = reference.tokens == got.tokens && reference.finish_reason == got.finish_reason;
        failures += !ok;
        std::printf("[%s] %s vs cold none: common=%zu reference=%zu got=%zu finish=%u/%u\n",
                    ok ? "PASS" : "FAIL", label.c_str(), n, reference.tokens.size(), got.tokens.size(),
                    unsigned(reference.finish_reason), unsigned(got.finish_reason));
    }

    void golden(const GoldenCase& gc) {
        require(!gc.prompt_token_ids.empty() && !gc.output_token_ids.empty(), "empty golden fixture");
        // The streaming ABI withholds EOS. Report the fixture's convention
        // explicitly and compare its IDs separately from same-engine parity.
        auto expected = gc.output_token_ids;
        const bool eos = sf::is_eos_token(expected.back());
        if (eos) expected.pop_back();
        const auto finish = gc.finish_reason == "stop" ? SF_FINISH_STOP : SF_FINISH_LENGTH;
        StreamCapture reference;
        for (auto mode : {SF_SPEC_NONE, SF_SPEC_MTP, SF_SPEC_DFLASH2_TREE}) {
            reset();
            const auto cap = generate(gc.id, gc.prompt_token_ids, gc.max_tokens, mode,
                                      SF_REQ_FLAG_NO_PREFIX_CACHE);
            if (mode == SF_SPEC_NONE) reference = cap;
            else compare(gc.id + " " + mode_name(mode), reference, cap);
            std::printf("[GOLDEN] %s %s prefix=%zu/%zu got=%zu fixture_eos=%d exact=%d finish_match=%d\n",
                        gc.id.c_str(), mode_name(mode), common_prefix(expected, cap.tokens),
                        expected.size(), cap.tokens.size(), int(eos), int(cap.tokens == expected),
                        int(cap.finish_reason == finish));
            require(cap.tokens == expected && cap.finish_reason == finish, gc.id + " BF16 golden mismatch");
        }
    }

    void grouped_prefill(const GoldenCase& gc) {
        const auto& ids = gc.prompt_token_ids;
        require(ids.size() >= 15, "short grouped fixture");
        for (size_t n : {13u, 14u, 15u}) {
            const Tokens tail(ids.end() - n, ids.end());
            const auto before = stats();
            // Stop after the prompt readout so every dispatch belongs to the
            // grouped prefill. The truncated chat prompt may predict EOS.
            generate("grouped", tail, 1, SF_SPEC_NONE,
                     SF_REQ_FLAG_NO_PREFIX_CACHE | SF_REQ_FLAG_IGNORE_EOS);
            const auto after = stats();
            const auto grouped = after.ll12_group_dispatches - before.ll12_group_dispatches;
            require(grouped == 2u * sf::kNumLayers && after.ple_rows - before.ple_rows == n &&
                    after.ll12_direct_dispatches == before.ll12_direct_dispatches &&
                    after.ll12_tiled_dispatches == before.ll12_tiled_dispatches,
                    "unexpected LL12 grouped prefill dispatches for M=" + std::to_string(n));
            std::printf("[PASS] M=%zu real prefill grouped dispatches=%" PRIu64 "\n", n, grouped);
        }
    }

    void dflash_boundary() {
        reset();
        // Leave a full KV page at the anchor. The 32-token suffix makes
        // both prefill schedulers checkpoint at the same two-page prefix.
        constexpr uint32_t len = 2 * sf::kKvPageTokens;
        constexpr char text[] = "When we arrived at the harbor just before sunset, we spotted a";
        Tokens prompt(len);
        size_t n = 0;
        checked(sf_engine_tokenize(engine, text, sizeof(text) - 1, prompt.data(), len, &n), "tokenize page");
        require(n && n <= len, "invalid page fixture");
        prompt.resize(n);
        prompt.insert(prompt.begin(), len - n, 220);

        constexpr auto warm = SF_REQ_FLAG_NO_SAM_COPY | SF_REQ_FLAG_IGNORE_EOS;
        constexpr auto cold = warm | SF_REQ_FLAG_NO_PREFIX_CACHE;
        constexpr int limit = 4; // queue the initial draft and consume it before finishing
        constexpr float temperature = 2.5f;
        const auto a = generate("df-page-a", prompt, limit, SF_SPEC_NONE, cold, 0, 1, temperature);
        const auto b = generate("df-page-b", prompt, limit, SF_SPEC_NONE, cold, 0, 2, temperature);
        require(a.tokens.front() != b.tokens.front(), "page fixture needs distinct sampled anchors");
        Tokens suffix = prompt;
        // Avoid accidentally matching the turn-end checkpoint of either stream.
        int32_t next = 220;
        while (next == a.tokens.front() || next == b.tokens.front()) ++next;
        suffix.insert(suffix.end(), 32, next);
        const auto tail = generate("df-suffix", suffix, limit, SF_SPEC_NONE, cold, 0, 2, temperature);

        compare("df-page-seed", a, generate("df-page-seed", prompt, limit, SF_SPEC_DFLASH2_TREE,
                                            warm, 0, 1, temperature));
        compare("df-page-repeat", b, generate("df-page-repeat", prompt, limit, SF_SPEC_DFLASH2_TREE,
                                              warm, len, 2, temperature));
        compare("df-page-suffix", tail, generate("df-page-suffix", suffix, limit, SF_SPEC_DFLASH2_TREE,
                                                warm, len, 2, temperature));
        compare("df-page-replay", a, generate("df-page-replay", prompt, limit, SF_SPEC_DFLASH2_TREE,
                                              warm, len, 1, temperature));
        reset();
    }

    void boundary(const GoldenCase& gc, size_t len) {
        reset();
        Tokens prompt = gc.prompt_token_ids;
        // Preserve the original generation prefix. Insert ordinary whitespace
        // immediately after the user header to set the requested token length.
        require(prompt.size() < len && prompt.size() > 16 && prompt[13] == sf::kTokImStart &&
                prompt[15] == 198, "unexpected json_struct chat template");
        prompt.insert(prompt.begin() + 16, len - prompt.size(), 220);
        Tokens suffix = prompt;
        suffix.push_back(198);
        const std::string id = "page-" + std::to_string(len);
        constexpr auto warm = SF_REQ_FLAG_NO_SAM_COPY; // isolate the native MTP path
        constexpr auto cold = warm | SF_REQ_FLAG_NO_PREFIX_CACHE;
        constexpr int limit = 8;
        const auto ref = generate(id, prompt, limit, SF_SPEC_NONE, cold);
        const auto tail = generate(id + "-suffix", suffix, limit, SF_SPEC_NONE, cold);
        compare(id + "-seed", ref, generate(id + "-seed", prompt, limit, SF_SPEC_MTP, warm));
        compare(id + "-full", ref, generate(id + "-full", prompt, limit, SF_SPEC_MTP, warm, len));
        compare(id + "-suffix", tail, generate(id + "-suffix", suffix, limit, SF_SPEC_MTP, warm, len));
        // A write through the shared page can poison a later sibling/replay.
        compare(id + "-replay", ref, generate(id + "-replay", prompt, limit, SF_SPEC_MTP, warm, len));
        compare(id + "-suffix-replay", tail,
                generate(id + "-suffix-replay", suffix, limit, SF_SPEC_MTP, warm, len + 1));
    }
};

int q8_parity(Runner& run, const sf_engine_info_t& info) {
    constexpr auto caps = SF_CAP_QUANT_AFFINE | SF_CAP_DFLASH2 | SF_CAP_RADIX_CACHE;
    require((info.capabilities & caps) == caps && !(info.capabilities & SF_CAP_MTP) &&
            info.draft_bytes_mapped, "requires affine target without MTP and a DFlash2 draft");
    const uint64_t bytes_per_layer = 2 * (2 * sf::kQsaNumKvHeads * sf::kQsaHeadDim +
        sf::kQsaIdxHeadDim + sf::kQsaIdxHeadDim / sf::kQsaCompressRatio);
    require(run.stats().kv_pool_bytes == info.kv_pool_tokens * bytes_per_layer * sf::kNumFullAttnLayers,
            "unexpected QSA layer count");
    auto chat = [&](const std::string& text) {
        sf_chat_msg_t msg{"user", text.c_str()};
        Tokens ids(4096);
        size_t n = 0;
        checked(sf_engine_encode_chat(run.engine, &msg, 1, 0, ids.data(), ids.size(), &n), "chat");
        ids.resize(n);
        return ids;
    };
    auto metrics = [&]() {
        sf_metrics_t m{};
        checked(sf_engine_metrics(run.engine, &m), "draft metrics");
        return m;
    };
    constexpr auto cold = SF_REQ_FLAG_NO_PREFIX_CACHE | SF_REQ_FLAG_NO_SAM_COPY;
    const auto fixture = read_file("tests/golden/http_prompts.json");
    for (std::string name : {"story", "code"}) {
        const auto prompt = chat(parse_str_after_key(fixture, name));
        std::printf("%s input=[", name.c_str());
        for (size_t i = 0; i < prompt.size(); ++i) std::printf("%s%d", i ? "," : "", prompt[i]);
        std::puts("]");
        run.reset();
        const auto before = metrics();
        const auto ref = run.generate(name, prompt, 64, SF_SPEC_NONE, cold | SF_REQ_FLAG_IGNORE_EOS);
        const auto mid = metrics();
        require(mid.draft_proposed_total == before.draft_proposed_total, "none proposed drafts");
        run.reset();
        const auto tree = run.generate(name, prompt, 64, SF_SPEC_DFLASH2_TREE,
                                       SF_REQ_FLAG_NO_PREFIX_CACHE | SF_REQ_FLAG_IGNORE_EOS);
        run.compare(name, ref, tree);
        const auto post = metrics();
        require(post.draft_accepted_total > mid.draft_accepted_total, "no accepted drafts");
        std::printf("%s accepted/proposed=%llu/%llu dflash=%llu copy=%llu sam=%llu\n", name.c_str(),
            post.draft_accepted_total - mid.draft_accepted_total, post.draft_proposed_total - mid.draft_proposed_total,
            post.dflash_accepted_total - mid.dflash_accepted_total, post.copy_accepted_total - mid.copy_accepted_total,
            post.sam_accepted_total - mid.sam_accepted_total);
    }
    std::string doc = "港口资料\n";
    for (int i = 1; i <= 24; ++i)
        doc += "第" + std::to_string(i) + "号码头有" + std::to_string(i + 10) + "艘船。\n";
    auto a = chat(doc + "第3号码头有几艘船？只回答数字。");
    auto b = chat(doc + "第9号码头有几艘船？只回答数字。");
    const auto split = (a.size() - 32) / sf::kKvPageTokens * sf::kKvPageTokens;
    require(split && split <= common_prefix(a, b) && a != b, "no document checkpoint");
    run.reset();
    auto ref_a = run.generate("first", a, 16, SF_SPEC_NONE, cold);
    auto ref_b = run.generate("changed", b, 16, SF_SPEC_NONE, cold);
    require(ref_a.tokens != ref_b.tokens, "question did not affect answer");
    run.reset();
    run.compare("cold", ref_a, run.generate("cold", a, 16, SF_SPEC_DFLASH2_TREE, 0));
    run.compare("repeat", ref_a, run.generate("repeat", a, 16, SF_SPEC_DFLASH2_TREE, 0, a.size()));
    run.compare("change", ref_b, run.generate("change", b, 16, SF_SPEC_DFLASH2_TREE, 0, split));
    run.compare("replay", ref_a, run.generate("replay", a, 16, SF_SPEC_DFLASH2_TREE, 0, a.size()));
    const auto m = run.stats();
    require(!m.ple_rows && !m.ll12_routed_bytes && !m.mtp_proposed_total && m.max_verify_rows > 1 &&
            metrics().dflash_accepted_total, "expected GPU PLE and actual tree verification without MTP");
    run.reset();
    return run.failures ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) try {
    const bool q8 = argc == 4 && std::string(argv[3]) == "--q8";
    require(argc == 3 || q8, "usage: test_m5_tokens TARGET.sfpack DRAFT.sfpack [--q8]");
    const char* tokenizer = std::getenv("SF_TOKENIZER_PATH");
    require(tokenizer && *tokenizer, "set SF_TOKENIZER_PATH to the original model/tokenizer");
    sf_init_cfg_t cfg{};
    cfg.abi_version = SF_ABI_VERSION;
    cfg.max_slots = 1;
    cfg.max_model_len = cfg.kv_pool_tokens = cfg.prefill_chunk_size = 4096;
    cfg.max_radix_checkpoints = 16;
    cfg.spec_mode = SF_SPEC_DFLASH2_TREE;
    cfg.max_verify_rows_c1 = 0; // exercise the active device default
    cfg.model_path = argv[1];
    cfg.draft_model_path = argv[2];
    cfg.tokenizer_path = tokenizer;
    cfg.enable_radix_cache = cfg.enable_sam_and_copy = 1;
    const char* scalar = std::getenv("SF_SCALAR_ORDER");
    cfg.quantize_drafter_q4 = !scalar || std::strcmp(scalar, "1") != 0;
    sf_engine_t* raw = nullptr;
    checked(sf_engine_create(&cfg, &raw), "create engine");
    std::unique_ptr<sf_engine_t, decltype(&sf_engine_destroy)> engine(raw, sf_engine_destroy);
    sf_engine_info_t info{};
    checked(sf_engine_info(raw, &info), "engine info");
    Runner run{raw};
    // A callback cancellation retires a pending prefill or decode submission.
    // Reusing the same ID must not consume a stale cancellation event.
    const Tokens prompt(39, 233);
    sf_req_params_t params{};
    params.request_id = 100000;
    params.top_p = 1;
    params.max_tokens = 12;
    params.flags = SF_REQ_FLAG_IGNORE_EOS | SF_REQ_FLAG_NO_PREFIX_CACHE;
    params.spec_mode_override = SF_SPEC_DFLASH2_TREE;
    for (int stop : {1, 2, 12}) {
        int remaining = stop;
        uint32_t emitted = 0;
        checked(sf_engine_generate_sync(raw, &params, prompt.data(), prompt.size(),
            [](void* count, const sf_step_token_t*) -> int { return --*static_cast<int*>(count) == 0; },
            &remaining, nullptr, &emitted), "cancel and reuse");
        require(emitted == uint32_t(stop), "stale callback cancellation or lost tokens");
        run.reset();
    }
    std::puts("PASS prefill and decode cancellation with request ID reuse");
    run.dflash_boundary();
    if (q8) return q8_parity(run, info);
    constexpr auto fixture = "tests/golden/golden_bf16_greedy.json";
    const auto cases = load_golden_cases(fixture);
    auto get = [&](const std::string& name) -> const GoldenCase& {
        auto i = std::find_if(cases.begin(), cases.end(), [&](const auto& gc) { return gc.id == name; });
        require(i != cases.end(), "missing golden case " + name);
        return *i;
    };
    const auto source = read_file(fixture);
    std::printf("Golden fixtures: model=%s spec=%s. Strict token and finish parity required.\n",
                parse_str_after_key(source, "model").c_str(), parse_str_after_key(source, "spec").c_str());
    constexpr auto caps = SF_CAP_BF16_NATIVE | SF_CAP_MTP | SF_CAP_DFLASH2 | SF_CAP_RADIX_CACHE;
    require((info.capabilities & caps) == caps && info.draft_bytes_mapped,
            "requires BF16 target, MTP, Radix and DFlash2 draft");
    for (auto name : {"smoke_math", "smoke_paris", "smoke_beijing", "json_struct"}) run.golden(get(name));
    run.grouped_prefill(get("smoke_math"));
    for (size_t len : {256u, 257u}) run.boundary(get("json_struct"), len);
    run.reset();
    const auto m = run.stats();
    const bool direct = (info.capabilities & SF_CAP_DIRECT_M5) != 0;
    require(bool(m.ll12_direct_dispatches) == direct, "unexpected LL12 direct dispatches for backend");
    require(m.ple_rows && m.ll12_group_dispatches && m.ll12_tiled_dispatches && !m.bf16_fallback_dispatches,
            "expected host PLE and compact LL12 routed experts");
    std::printf("Same-engine parity %u/%u, MTP accepted/proposed=%" PRIu64 "/%" PRIu64
                ", prefix resumes=%" PRIu64 " fallbacks=%" PRIu64 ", routed BF16 fallback=%" PRIu64 "\n",
                run.comparisons - run.failures, run.comparisons, m.mtp_accepted_total, m.mtp_proposed_total,
                m.mtp_prefix_resumes, m.mtp_prefix_fallbacks, m.bf16_fallback_dispatches);
    return run.failures ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "test_m5_tokens failed: %s\n", e.what());
    return 1;
}
