// Public-ABI regression for the direct M5 short-prefill scheduler.
// Run test_packed TARGET.sfpack DRAFT.sfpack TOKENIZER with SF_PLE_ROOT set for BF16.
#include "sf_abi.h"
#ifdef SF_TEST_PACKED_FAULTS
// The fault fixture needs access to the allocator after admission. The
// ordinary test_packed executable always links the public library instead.
#include "src/sf_engine.mm"
#endif

#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Tokens = std::vector<int32_t>;
struct Request {
    Tokens prompt;
    sf_req_params_t params{};
};

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
void check(sf_status_t rc, const char* op) {
    require(rc == SF_OK, std::string(op) + " returned " + std::to_string(rc));
}

struct Test {
    sf_engine_t* engine;
    uint64_t next_id = 1;

    sf_metrics_t metrics() const {
        sf_metrics_t m{};
        check(sf_engine_metrics(engine, &m), "metrics");
        return m;
    }

#ifdef SF_TEST_PACKED_FAULTS
    void faults(std::span<const Request> batch) {
        const auto submit = [&](size_t i, uint32_t flags = SF_REQ_FLAG_NO_PREFIX_CACHE) {
            sf_req_params_t p{};
            p.request_id = next_id++;
            p.spec_mode_override = SF_SPEC_NONE;
            p.flags = flags | SF_REQ_FLAG_IGNORE_EOS;
            p.max_tokens = 2;
            const auto& ids = batch[i].prompt;
            check(sf_engine_submit(engine, &p, ids.data(), ids.size(), nullptr), "fault fixture submit");
            return p.request_id;
        };
        const auto drain = [&](uint64_t rid, uint8_t reason) {
            sf_step_token_t token{};
            size_t n = 0;
            check(sf_engine_step(engine, &token, 1, &n), "bounded fault drain");
            require(n == 1 && token.request_id == rid && token.finish_reason == reason &&
                    bool(token.is_finished) == (reason != SF_FINISH_NONE) &&
                    (reason == SF_FINISH_FAULT ? token.token_id == -1 : valid_token(token.token_id)),
                    "incorrect stream event");
        };
        const auto empty = [&] {
            size_t n = 1;
            sf_step_token_t token{};
            check(sf_engine_step(engine, &token, 1, &n), "empty drain");
            const auto m = metrics();
            require(!n && !m.active_slots && !m.kv_used_pages && !m.radix_cached_nodes,
                    "residual events, slots, pages or checkpoints");
        };
        const auto live = submit(0);
        drain(live, SF_FINISH_NONE);

        // Admission accounts for the whole request. To exercise the packed
        // rollback path, invalidate the second span's partial tail after
        // admission so the first span has already acquired a page.
        const auto first = submit(1), second = submit(2);
        auto& broken = engine->slots.at(engine->req_to_slot.at(second));
        broken.prefill_cursor = broken.committed_len = 1;
        drain(first, SF_FINISH_FAULT);
        require(metrics().active_slots == 1 && metrics().kv_used_pages == 1, "packed rollback");
        drain(second, SF_FINISH_FAULT);

        // Force the single-slot allocation path to fail with a live sibling.
        const auto serial = submit(1);
        std::vector<int32_t> held;
        while (engine->kv_alloc.free_pages()) held.push_back(engine->kv_alloc.alloc_page());
        drain(serial, SF_FINISH_FAULT);
        for (int32_t pid : held) engine->kv_alloc.release_page(pid);
        drain(live, SF_FINISH_LENGTH);
        empty();

        // Invalid backing arrays cannot earn a full hit. The cold replay
        // replaces this entry, then two deferred hits exercise each fault.
        const auto& prompt = batch[0].prompt;
        auto broken_state = std::make_shared<sf::state::SfRecurrentSnapshot>();
        broken_state->seq_len = int32_t(prompt.size());
        broken_state->last_x_mixed_2048.resize(sf::kHiddenSize);
        const int32_t page = engine->kv_alloc.alloc_page();
        engine->radix_cache.insert_checkpoint(0, prompt.data(), broken_state->seq_len,
                                              &page, 1, broken_state, engine->kv_alloc);
        engine->kv_alloc.release_page(page);
        run(batch.first(1), 1, 0, 1);
        const auto readout = submit(0, 0), restore = submit(0, 0);
        auto& a = engine->slot_ext.at(engine->req_to_slot.at(readout));
        auto& b = engine->slot_ext.at(engine->req_to_slot.at(restore));
        require(a.deferred_snapshot && b.deferred_snapshot, "expected two full hits");
        a.deferred_snapshot.reset();
        drain(readout, SF_FINISH_FAULT);
        drain(restore, SF_FINISH_NONE);
        b.deferred_snapshot = broken_state;
        drain(restore, SF_FINISH_FAULT);
        check(sf_engine_reset_cache(engine), "fault fixture reset");
        empty();

        // An out-of-range final token must never publish an anchor. Give
        // the slot a complete page table so checkpoint insertion is eligible.
        for (int32_t bad : {-1, sf::kVocabSize}) {
            const auto rid = submit(1, 0);
            auto& sl = engine->slots.at(engine->req_to_slot.at(rid));
            require(sl.ensure_capacity_for_append(sl.prompt_len, engine->kv_alloc), "fixture page");
            sl.committed_len = sl.prompt_len;
            sf::SfPrefillResult result{};
            result.greedy_token = bad;
            engine->emit_prompt_token(sl, result, true);
            drain(rid, SF_FINISH_FAULT);
            empty();
            require(!valid_winners(Tokens{0, bad}, 2), "invalid verification winner");
        }
        require(!valid_winners(Tokens{1}, 2) && valid_winners(Tokens{0, sf::kVocabSize - 1}, 2),
                "verification winner bounds");
        std::puts("PASS packed rollback, isolated OOM, cached faults, bounded drain and invalid winners");
    }
#endif

    std::vector<Tokens> run(std::span<const Request> batch, int limit, uint32_t hit,
                            uint64_t prefill_steps) {
        const auto before = metrics();
        const uint64_t first_id = next_id;
        size_t rows = 0;
        for (const auto& r : batch) {
            auto p = r.params;
            p.request_id = next_id++;
            p.max_tokens = limit;
            p.flags = SF_REQ_FLAG_IGNORE_EOS | SF_REQ_FLAG_NO_SAM_COPY;
            uint32_t cached = 0;
            check(sf_engine_submit(engine, &p, r.prompt.data(), r.prompt.size(), &cached), "submit");
            require(cached == hit, "incorrect prefix hit length");
            rows += r.prompt.size() - cached;
        }
        // Drain one token per call, including buffered first tokens. Each
        // first token must arrive before any request starts its decode.
        std::vector<Tokens> output(batch.size());
        for (size_t i = 0; i < batch.size() * limit; ++i) {
            sf_step_token_t token{};
            size_t count = 0;
            check(sf_engine_step(engine, &token, 1, &count), "step");
            require(count == 1 && token.token_id >= 0, "expected one token");
            auto& ids = output.at(token.request_id - first_id);
            require(ids.empty() == (i < batch.size()), "incorrect prefill/decode ordering");
            ids.push_back(token.token_id);
            const bool done = ids.size() == size_t(limit);
            require(ids.size() <= size_t(limit) && bool(token.is_finished) == done &&
                    token.finish_reason == (done ? SF_FINISH_LENGTH : SF_FINISH_NONE), "bad finish");
            if (i + 1 == batch.size()) {
                const auto m = metrics();
                const auto steps = m.steps_total - before.steps_total;
                require(steps == prefill_steps, "C=" + std::to_string(batch.size()) + " prefill steps " +
                        std::to_string(steps) + ", expected " + std::to_string(prefill_steps));
                require(m.prefill_tokens_total - before.prefill_tokens_total == rows, "prefill count");
            }
        }
        const auto after = metrics();
        require(!after.active_slots && after.emitted_tokens_total - before.emitted_tokens_total ==
                batch.size() * limit, "leaked slots or incorrect emission count");
        return output;
    }

    void compare(const char* label, std::span<const Request> batch, const Tokens& prefix = {},
                 bool has_mtp = false) {
        const auto reset = [&] {
            check(sf_engine_reset_cache(engine), "reset");
            require(!metrics().kv_used_pages, "leaked pages after reset");
            if (!prefix.empty()) {
                const Request base{prefix};
                run({&base, 1}, 1, 0, 1);
            }
        };
        reset();
        std::vector<Tokens> ref;
        for (const auto& req : batch) ref.push_back(run({&req, 1}, 2, prefix.size(), 1).front());
        reset();
        auto result = run(batch, 2, prefix.size(), has_mtp ? 2 : 1);
        for (size_t i = 0; i < batch.size(); ++i) {
            const auto desc = std::string(label) + " slot " + std::to_string(i);
            for (size_t j = 0; j < ref[i].size(); ++j)
                require(result[i][j] == ref[i][j], desc + " token " + std::to_string(j) +
                        " serial " + std::to_string(ref[i][j]) + ", packed " + std::to_string(result[i][j]));
            // A full hit reuses the saved mixer from the packed final row.
            const auto replay = run(batch.subspan(i, 1), 1, batch[i].prompt.size(), 1);
            require(replay.front().front() == ref[i].front(), desc + " cached readout differs");
        }
        std::printf("PASS %s C=%zu, serial and packed IDs, drain and cached anchors\n", label, batch.size());
    }
};
} // namespace

int main(int argc, char** argv) try {
    require(argc == 4, "usage: test_packed TARGET.sfpack DRAFT.sfpack TOKENIZER");
    sf_init_cfg_t cfg{};
    cfg.abi_version = SF_ABI_VERSION;
    cfg.backend_mode = SF_BACKEND_DIRECT;
    cfg.model_path = argv[1];
    cfg.draft_model_path = argv[2];
    cfg.tokenizer_path = argv[3];
    cfg.max_slots = 16;
    cfg.max_model_len = cfg.prefill_chunk_size = 1024;
    cfg.kv_pool_tokens = 4096;
    cfg.max_radix_checkpoints = 32;
    cfg.enable_radix_cache = cfg.quantize_drafter_q4 = 1;
    cfg.spec_mode = SF_SPEC_DFLASH2_TREE;
    sf_engine_t* raw = nullptr;
    check(sf_engine_create(&cfg, &raw), "create");
    std::unique_ptr<sf_engine_t, decltype(&sf_engine_destroy)> engine(raw, sf_engine_destroy);
    sf_engine_info_t info{};
    check(sf_engine_info(raw, &info), "info");
    require((info.capabilities & SF_CAP_DIRECT_M5) && (info.capabilities & SF_CAP_DFLASH2),
            "requires M5 direct with DFlash2");
    Test test{raw};
    constexpr char text[] =
        "A fishing boat left the harbor shortly before sunset. Nobody noticed the small green light "
        "on the western cliff until the sun disappeared behind the distant hills. As we watched from "
        "the bridge, the light began to flash in a pattern that seemed almost familiar. We found "
        "an old chart in the cabin and traced our course along the coast toward a hidden inlet.";
    Tokens ids(128);
    size_t n = 0;
    check(sf_engine_tokenize_ordinary(raw, text, sizeof(text)-1, ids.data(), ids.size(), &n), "tokenize");
    require(n >= 64 && n <= ids.size(), "unexpected token count");
    std::vector<Request> requests(16);
    for (size_t i = 0; i < requests.size(); ++i) {
        auto& r = requests[i];
        // Unsorted lengths force different physical-slot and packed-row order.
        r.prompt.assign(ids.begin() + i, ids.begin() + i + 33 + (7*i)%16);
        r.params.spec_mode_override = i%2 ? SF_SPEC_DFLASH2_TREE : SF_SPEC_NONE;
        r.params.top_p = 1;
        r.params.seed = 123 + i;
    }
#ifdef SF_TEST_PACKED_FAULTS
    test.faults(requests);
    return 0;
#endif
    for (float t : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
        auto p = requests.front().params;
        p.request_id = test.next_id++;
        p.max_tokens = 1;
        p.temperature = t;
        require(sf_engine_submit(raw, &p, ids.data(), n, nullptr) == SF_ERR_INVALID_ARG &&
                !test.metrics().active_slots && !test.metrics().kv_used_pages, "non-finite temperature");
    }
    auto pair_sample = std::vector<Request>{requests[0], requests[1]};
    pair_sample[1].params.spec_mode_override = SF_SPEC_NONE;
    const auto greedy = test.run(pair_sample, 8, 0, 1);
    check(sf_engine_reset_cache(raw), "reset sampling pair");
    pair_sample[1].params.temperature = 1.25f;
    pair_sample[1].params.top_p = .85f;
    pair_sample[1].params.top_k = 12;
    const auto filtered = test.run(pair_sample, 8, 0, 1);
    require(filtered.front() == greedy.front(), "greedy stream affected by filtered sibling");
    for (float t : {-1.f, std::numeric_limits<float>::denorm_min(), 1e-5f}) {
        check(sf_engine_reset_cache(raw), "reset greedy threshold");
        pair_sample[1].params.temperature = t;
        require(test.run(pair_sample, 2, 0, 1)[1] == Tokens(greedy[1].begin(), greedy[1].begin() + 2),
                "greedy temperature threshold");
    }
    std::puts("PASS finite temperatures, greedy threshold and mixed verification isolation");
    std::vector<Request> staggered(requests.begin(), requests.begin() + 3);
    staggered[0].prompt.resize(17);
    staggered[1].prompt.resize(32);
    staggered[2].prompt.resize(32);
    test.compare("shared MoE after short span", staggered);
    test.compare("greedy", requests);
    requests.resize(4);
    test.compare("greedy", requests);
    if (info.capabilities & SF_CAP_MTP) {
        auto mixed = requests;
        mixed[2].params.spec_mode_override = SF_SPEC_MTP;
        test.compare("separate MTP prefill", mixed, {}, true);
    }
    for (auto& r : requests) r.params.temperature = 1.25f;
    test.compare("Gumbel", requests);
    requests[0].params.top_k = 12;
    requests[1].params.top_p = .85f;
    requests[2].params.temperature = 0;
    test.compare("mixed filters", requests);
    // Four siblings must independently copy the same partial 64-token page.
    Tokens prefix(ids.begin(), ids.begin()+37);
    for (auto& r : requests) r.prompt.insert(r.prompt.begin(), prefix.begin(), prefix.end());
    test.compare("copy-on-write", requests, prefix);

    // Two narrow proposals can jointly exceed the M5 vector verify width.
    // Exercise both sides of the previously divergent seventh and 27th IDs.
    std::vector<Request> pair;
    for (auto prompt : {
        "Write a detailed technical essay of at least 1500 words explaining how transformer language "
        "models generate text: tokenization, attention, the KV cache, sampling and speculative decoding.",
        "请写一篇不少于两千字的文章，分章节详细论述中国古代四大发明的起源、传播以及对世界文明的影响。"
    }) {
        const sf_chat_msg_t message{"user", prompt};
        check(sf_engine_encode_chat(raw, &message, 1, 0, ids.data(), ids.size(), &n), "encode chat");
        require(n > 16 && n <= 64, "short pair must use packed prefill");
        auto& r = pair.emplace_back();
        r.prompt.assign(ids.begin(), ids.begin() + n);
        r.params.top_p = 1;
        r.params.seed = 123;
    }
    const auto cross_mode = [&](std::vector<Request>& batch, int tokens) {
        std::vector<Tokens> expected;
        for (auto mode : {SF_SPEC_NONE, SF_SPEC_MTP, SF_SPEC_DFLASH2_TREE}) {
            if (mode == SF_SPEC_MTP && !(info.capabilities & SF_CAP_MTP)) continue;
            check(sf_engine_reset_cache(raw), "reset cross-mode batch");
            for (auto& r : batch) r.params.spec_mode_override = mode;
            auto output = test.run(batch, tokens, 0, mode == SF_SPEC_MTP ? batch.size() : 1);
            if (expected.empty()) expected = output;
            require(output == expected, "mixed C" + std::to_string(batch.size()) +
                    " greedy drift in mode " + std::to_string(mode));
        }
        std::printf("PASS mixed C%zu, %d greedy tokens per slot across loaded modes\n", batch.size(), tokens);
        return expected;
    };
    cross_mode(pair, 32);

    // This triple previously requested 21 verify rows and changed the
    // seventh greedy ID of the first stream on Q8.
    std::vector<Request> triple;
    for (auto prompt : {
        "Explain in three concise sentences how a transformer KV cache reduces autoregressive "
        "decoding complexity from O(T^2) to O(T) per step.",
        "用三句话简明扼要地解释快速排序（Quicksort）的分治思想与平均/最坏时间复杂度。",
        "Write a clean C++20 function `int lower_bound_i32(const int* a, int n, int target)` "
        "with no comments and no markdown prose outside a single code block."
    }) {
        const sf_chat_msg_t message{"user", prompt};
        check(sf_engine_encode_chat(raw, &message, 1, 0, ids.data(), ids.size(), &n), "encode triple");
        require(n > 16 && n <= 64, "short triple must use packed prefill");
        auto& r = triple.emplace_back();
        r.prompt.assign(ids.begin(), ids.begin() + n);
        r.params.top_p = 1;
        r.params.seed = 42;
    }
    const auto expected = cross_mode(triple, 8);
    check(sf_engine_reset_cache(raw), "reset mixed triple");
    triple.back().params.temperature = 1.25f;
    triple.back().params.top_p = .85f;
    triple.back().params.top_k = 12;
    const auto mixed = test.run(triple, 8, 0, 1);
    require(mixed[0] == expected[0] && mixed[1] == expected[1],
            "greedy tree verification affected by filtered sibling");
    std::puts("PASS mixed C3, filtered peer preserves greedy DFlash IDs");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "test_packed failed: %s\n", ex.what());
    return 1;
}
