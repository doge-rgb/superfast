// Fixed raw-ID conformance smoke. Run from the repository root with
// SF_TOKENIZER_PATH set to the source model and pass TARGET.sfpack DRAFT.sfpack.
#include "sf_golden_fixture.hpp"
#include "sf_config.h"

#include <algorithm>
#include <cinttypes>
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
                           uint32_t mode, uint32_t flags, uint32_t expected_cached = 0) {
        sf_req_params_t p{};
        p.request_id = ++request;
        p.temperature = 0.0f;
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
        if (expected_cached) {
            require(mode == SF_SPEC_MTP && resumed == 1 && !fallback && proposed > 0,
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
} // namespace

int main(int argc, char** argv) try {
    require(argc == 3, "usage: test_m5_tokens TARGET.sfpack DRAFT.sfpack");
    const char* tokenizer = std::getenv("SF_TOKENIZER_PATH");
    require(tokenizer && *tokenizer, "set SF_TOKENIZER_PATH to the original model/tokenizer");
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
    sf_init_cfg_t cfg{};
    cfg.abi_version = SF_ABI_VERSION;
    cfg.max_slots = 1;
    cfg.max_model_len = cfg.kv_pool_tokens = cfg.prefill_chunk_size = 4096;
    cfg.max_radix_checkpoints = 16;
    cfg.spec_mode = SF_SPEC_DFLASH2_TREE;
    cfg.max_verify_rows_c1 = 32;
    cfg.model_path = argv[1];
    cfg.draft_model_path = argv[2];
    cfg.tokenizer_path = tokenizer;
    cfg.enable_radix_cache = cfg.enable_sam_and_copy = 1;
    cfg.quantize_drafter_q4 = 0;
    sf_engine_t* raw = nullptr;
    checked(sf_engine_create(&cfg, &raw), "create engine");
    std::unique_ptr<sf_engine_t, decltype(&sf_engine_destroy)> engine(raw, sf_engine_destroy);
    sf_engine_info_t info{};
    checked(sf_engine_info(raw, &info), "engine info");
    constexpr auto caps = SF_CAP_BF16_NATIVE | SF_CAP_MTP | SF_CAP_DFLASH2 | SF_CAP_RADIX_CACHE;
    require((info.capabilities & caps) == caps && info.draft_bytes_mapped,
            "requires BF16 target, MTP, Radix and DFlash2 draft");
    Runner run{raw};
    for (auto name : {"smoke_math", "smoke_paris", "smoke_beijing", "json_struct"}) run.golden(get(name));
    run.grouped_prefill(get("smoke_math"));
    for (size_t len : {256u, 257u}) run.boundary(get("json_struct"), len);
    run.reset();
    const auto m = run.stats();
    require(m.ple_rows && m.ll12_direct_dispatches && m.ll12_tiled_dispatches && !m.bf16_fallback_dispatches,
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
