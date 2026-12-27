// Same-process Story control. Hold the prompt, weights and decoding policy fixed.
// Vary the verify budget and record raw IDs without SSE, SAM/Copy or prefix reuse.
#include "tests/sf_golden_fixture.hpp"
#include "src/sf_runtime.h"

#include <bit>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

using namespace sf::test;

static void check(sf_status_t rc) {
    if (rc != SF_OK) throw std::runtime_error("engine status " + std::to_string(rc));
}

namespace {
constexpr int kPrompt = 42;
constexpr std::array<int32_t, 5> prefix = {2, 561, 78812, 314, 2274};
constexpr size_t last = prefix.size() - 1;
struct Observation {
    int32_t winner = -1, row = -1;
    std::array<int, prefix.size()> widths{}, changed{};
    float a = 0, b = 0;
    double check_a = 0, check_b = 0;
    bool block_scores = false;
};
Observation obs;
std::array<std::array<uint16_t, sf::kHiddenSize>, prefix.size()> reference;
bool recording_reference = false;

double dot64(const uint16_t* x, const uint16_t* w) {
    auto bf = [](uint16_t v) { return double(std::bit_cast<float>(uint32_t(v) << 16)); };
    double acc = 0;
    for (int i = 0; i < sf::kHiddenSize; ++i) acc += bf(x[i]) * bf(w[i]);
    return acc;
}
} // namespace

// Called only by the separately compiled diagnostic runtime. Do not force
// full-logit mode: that would change the LM-head kernel being measured.
namespace sf {
void observe_verify(const spec::SpecTreePlan& plan, const std::vector<int32_t>& winners,
                    const SfScratchArena& sc, const SfWeightTensor& lm) {
    if (plan.base_pos > kPrompt + int(last)) return;
    const auto result = spec::verify_exact_tree(plan, winners.data(), winners.size());
    const size_t m = winners.size();
    for (int32_t row : result.accepted_rows) {
        const auto& node = plan.nodes[row];
        const size_t i = plan.base_pos + node.depth - kPrompt;
        if (i > last || node.token_id != prefix[i]) continue;
        obs.widths[i] = int(m);
        const auto* x = sc.x_mixed.as<uint16_t>() + row * kHiddenSize;
        if (recording_reference) std::copy_n(x, kHiddenSize, reference[i].begin());
        for (int d = 0; d < kHiddenSize; ++d) obs.changed[i] += x[d] != reference[i][d];
        if (i != last) continue;

        // sf_lm_bf16 retains FP32 maxima and token IDs for 64-word blocks.
        // Only read a score if that token actually won its block.
        constexpr int blocks = kVocabSize / 64;
        if (m <= 12 && (m <= 4 || lm.packed_bf16.valid()) &&
            m * blocks * sizeof(float) <= sc.greedy_stage1_vals.nbytes) {
            const auto* ids = sc.greedy_Stage1_ids.as<int32_t>() + row * blocks;
            const auto* vals = sc.greedy_stage1_vals.as<float>() + row * blocks;
            constexpr int a = 656 / 64, b = 856 / 64;
            if (ids[a] != 656 || ids[b] != 856) {
                std::cerr << "unexpected block winners " << ids[a] << ", " << ids[b] << '\n';
                return;
            }
            obs.a = vals[a];
            obs.b = vals[b];
            obs.block_scores = true;
        } else {
            if (m <= 3) return;  // generic small-M stage 1 has a different layout
            const auto* vals = sc.logits_f32.as<float>() + row * kVocabSize;
            obs.a = vals[656];
            obs.b = vals[856];
        }
        // Cross-check both projections from the same BF16 hidden vector
        // with scalar FP64 accumulation against the original row-major head.
        const auto* w = lm.data.as<uint16_t>();
        obs.check_a = dot64(x, w + 656 * kHiddenSize);
        obs.check_b = dot64(x, w + 856 * kHiddenSize);
        obs.winner = winners[row];
        obs.row = row;
    }
}
} // namespace sf

int main(int argc, char** argv) try {
    const bool strict = argc == 5 && std::string_view(argv[4]) == "--check";
    if (argc != 4 && !strict) throw std::runtime_error("usage: m5_greedy_probe TARGET DRAFT TOKENIZER [--check]");
    const auto story = parse_str_after_key(read_file("tests/golden/http_prompts.json"), "story");
    const sf_chat_msg_t message{"user", story.c_str()};
    std::cout << "[";
    size_t request = 0;
    std::vector<int32_t> reference_ids;
    bool consistent = true;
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
        if (n != kPrompt) throw std::runtime_error("Story prompt changed");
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
            obs = {};
            recording_reference = request == 1;
            check(sf_engine_generate_sync(raw, &p, ids, n, capture_token_cb, &capture, &cached, &emitted));
            check(sf_engine_metrics(raw, &post));
            if (cached || emitted != 64 || capture.tokens.size() != 64 || capture.finish_reason != SF_FINISH_LENGTH)
                throw std::runtime_error("unexpected generation result");
            if (!std::equal(prefix.begin(), prefix.end(), capture.tokens.begin()) ||
                std::find(obs.widths.begin(), obs.widths.end(), 0) != obs.widths.end() ||
                obs.winner != capture.tokens[prefix.size()] || !std::isfinite(obs.a) || !std::isfinite(obs.b) ||
                (obs.a >= obs.b ? 656 : 856) != obs.winner)
            {
                std::cerr << "First six IDs:";
                for (int i = 0; i < 6; ++i) std::cerr << ' ' << capture.tokens[i];
                std::cerr << " widths:";
                for (auto m : obs.widths) std::cerr << ' ' << m;
                std::cerr << " winner=" << obs.winner << '\n';
                throw std::runtime_error("missing or inconsistent sixth-token scores");
            }
            if (request > 1) std::cout << ',';
            const char* label = mode == SF_SPEC_NONE ? "none" : mode == SF_SPEC_MTP ? "mtp" : "tree";
            if (recording_reference) reference_ids = capture.tokens;
            if (strict && (reference_ids != capture.tokens ||
                           std::any_of(obs.changed.begin(), obs.changed.end(), [](int n) { return n != 0; }) ||
                           !(std::abs(obs.a - obs.check_a) < 1e-5 && std::abs(obs.b - obs.check_b) < 1e-5) ||
                           (budget > 1 && mode != SF_SPEC_NONE &&
                            *std::max_element(obs.widths.begin(), obs.widths.end()) <= 1))) {
                std::cerr << "Story parity failed for " << label << " budget " << budget << '\n';
                consistent = false;
            }
            std::cout << R"({"verify_budget":)" << budget << R"(,"mode":")" << label
                      << R"(","proposed":)" << post.draft_proposed_total - pre.draft_proposed_total
                      << R"(,"accepted":)" << post.draft_accepted_total - pre.draft_accepted_total
                      << R"(,"ids":[)";
            for (size_t i = 0; i < capture.tokens.size(); ++i) std::cout << (i ? "," : "") << capture.tokens[i];
            std::cout << std::setprecision(17)
                      << R"(],"diagnostics":{"input_pos":)" << n + last
                      << R"(,"verify_rows":)" << obs.widths[last] << R"(,"row":)" << obs.row
                      << R"(,"source":")" << (obs.block_scores ? "block64" : "full")
                      << R"(","top1":)" << obs.winner
                      << R"(,"logit_656":)" << obs.a << R"(,"logit_856":)" << obs.b
                      << R"(,"margin_656_minus_856":)" << double(obs.a) - obs.b
                      << R"(,"dot64_656":)" << obs.check_a << R"(,"dot64_856":)" << obs.check_b
                      << R"(,"widths":[)";
            for (size_t i = 0; i <= last; ++i) std::cout << (i ? "," : "") << obs.widths[i];
            std::cout << R"(],"hidden_diffs_vs_m1":[)";
            for (size_t i = 0; i <= last; ++i) std::cout << (i ? "," : "") << obs.changed[i];
            std::cout << "]}}";
        }
    }
    std::cout << "]\n";
    return consistent ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
