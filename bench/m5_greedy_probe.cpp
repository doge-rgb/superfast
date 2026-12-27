// Same-process Story control. Hold the prompt, weights and decoding policy fixed.
// Vary the verify budget and record raw IDs without SSE, SAM/Copy or prefix reuse.
#include "tests/sf_golden_fixture.hpp"

#include <iostream>
#include <memory>
#include <stdexcept>

using namespace sf::test;

static void check(sf_status_t rc) {
    if (rc != SF_OK) throw std::runtime_error("engine status " + std::to_string(rc));
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: m5_greedy_probe TARGET DRAFT TOKENIZER");
    const auto story = parse_str_after_key(read_file("tests/golden/http_prompts.json"), "story");
    const sf_chat_msg_t message{"user", story.c_str()};
    std::cout << "[";
    size_t request = 0;
    for (uint32_t budget : {1u, 32u}) {
        sf_init_cfg_t cfg{};
        cfg.abi_version = SF_ABI_VERSION;
        cfg.max_slots = 1;
        cfg.max_model_len = cfg.kv_pool_tokens = cfg.prefill_chunk_size = 4096;
        cfg.max_radix_checkpoints = 16;
        cfg.spec_mode = SF_SPEC_DFLASH2_TREE;
        cfg.max_verify_rows_c1 = budget;
        cfg.model_path = argv[1];
        cfg.draft_model_path = argv[2];
        cfg.tokenizer_path = argv[3];
        cfg.binary_archive_path = "build/m5-kernels.binarch";
        sf_engine_t* raw = nullptr;
        check(sf_engine_create(&cfg, &raw));
        std::unique_ptr<sf_engine_t, decltype(&sf_engine_destroy)> engine(raw, sf_engine_destroy);
        int32_t ids[1024];
        size_t n = 0;
        check(sf_engine_encode_chat(raw, &message, 1, 0, ids, 1024, &n));
        if (n != 42) throw std::runtime_error("Story prompt changed");
        for (auto mode : {SF_SPEC_NONE, SF_SPEC_MTP, SF_SPEC_DFLASH2_TREE}) {
            check(sf_engine_reset_cache(raw));
            sf_metrics_t pre{}, post{};
            check(sf_engine_metrics(raw, &pre));
            sf_req_params_t p{};
            p.request_id = ++request;
            p.max_tokens = 64;
            p.top_p = 1;
            p.spec_mode_override = mode;
            p.flags = SF_REQ_FLAG_IGNORE_EOS | SF_REQ_FLAG_NO_PREFIX_CACHE | SF_REQ_FLAG_NO_SAM_COPY;
            StreamCapture capture{};
            uint32_t cached = 0, emitted = 0;
            check(sf_engine_generate_sync(raw, &p, ids, n, capture_token_cb, &capture, &cached, &emitted));
            check(sf_engine_metrics(raw, &post));
            if (cached || emitted != 64 || capture.tokens.size() != 64 || capture.finish_reason != SF_FINISH_LENGTH)
                throw std::runtime_error("unexpected generation result");
            if (request > 1) std::cout << ',';
            const char* label = mode == SF_SPEC_NONE ? "none" : mode == SF_SPEC_MTP ? "mtp" : "tree";
            std::cout << R"({"verify_budget":)" << budget << R"(,"mode":")" << label
                      << R"(","proposed":)" << post.draft_proposed_total - pre.draft_proposed_total
                      << R"(,"accepted":)" << post.draft_accepted_total - pre.draft_accepted_total
                      << R"(,"ids":[)";
            for (size_t i = 0; i < capture.tokens.size(); ++i) std::cout << (i ? "," : "") << capture.tokens[i];
            std::cout << "]}";
        }
    }
    std::cout << "]\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
