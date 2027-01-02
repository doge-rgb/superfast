// clang++ -std=c++20 -O2 -Iinclude tests/test_spec.cpp -o build/test_spec
#include "sf_spec.hpp"
#include "sf_draft_vocab.hpp"
#include "sf_suffix.hpp"
#include "sf_state.hpp"

#include <array>
#include <cassert>
#include <cstdio>

namespace {

// Independent full-sort oracle. The normalizer and cumulative sums must be
// evaluated in logit order, including ascending token IDs for ties.
int32_t reference_filtered(const std::vector<float>& logits, uint64_t pos,
                           const sf::spec::SampleParams& p) {
    const double inv = 1.0 / double(p.temperature);
    auto value = [&](int32_t id) {
        return std::isfinite(logits[id]) ? logits[id] : -std::numeric_limits<float>::infinity();
    };
    std::vector<int32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        return value(a) == value(b) ? a < b : value(a) > value(b);
    });
    if (p.top_k > 0 && size_t(p.top_k) < ids.size()) ids.resize(p.top_k);
    if (p.top_p > 0 && p.top_p < 1) {
        const double peak = double(value(ids.front())) * inv;
        std::vector<double> sums;
        double total = 0;
        for (auto id : ids) {
            total += std::exp(double(value(id)) * inv - peak);
            sums.push_back(total);
        }
        for (size_t i = 0; i < ids.size(); ++i) {
            if (sums[i] >= p.top_p * total) {
                ids.resize(i + 1);
                break;
            }
        }
    }
    int32_t winner = ids.front();
    double best = -std::numeric_limits<double>::infinity();
    for (auto id : ids) {
        const double s = double(value(id)) * inv + sf::spec::Philox4x32::gumbel_f64(p.seed, pos, id);
        if (s > best || (s == best && id < winner)) {
            winner = id;
            best = s;
        }
    }
    return winner;
}

void test_filtered_sampling() {
    auto check = [](const std::vector<float>& logits, float temp, float top_p, int k, uint64_t seed) {
        const sf::spec::SampleParams p{seed, temp, top_p, k};
        const uint64_t pos = (1ULL << 33) + seed;
        assert(sf::spec::sample_token_exact(logits.data(), int(logits.size()), pos, p) ==
               reference_filtered(logits, pos, p));
    };
    for (uint64_t seed = 0; seed < 16; ++seed) {
        check({NAN, INFINITY, -INFINITY}, 1, 0.9f, 2, seed);
        check({1, 1, NAN, -1, 1}, 0.5f, 1, 2, seed);
        check({-0.0f, 0.0f, -0.0f, 0.0f}, 1, 0.5f, 0, seed);
    }
    std::vector<float> logits(4096);
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = i % 2 ? 0.0f : -0.0f;
    // This seed makes token 2048 the winner as soon as it enters the nucleus.
    // At exactly p=0.5, IDs 0..2047 already supply the requested mass.
    for (float p : {std::nextafter(0.5f, 0.0f), 0.5f, std::nextafter(0.5f, 1.0f)})
        check(logits, 1, p, 0, 5186);
    for (size_t i = 0; i < logits.size(); ++i)
        logits[i] = i % 257 ? float(int((i * 379u) % 901u) - 450) / 37 : NAN;
    for (int k : {0, 1, 17, 128, 1024, 2049, 4095, 4096}) {
        for (float p : {0.001f, 0.9f, 1.0f}) check(logits, 0.81f, p, k, 111 + k);
    }
    logits.resize(sf::kVocabSize, -123.5f);
    logits.back() = 12.5f;
    check(logits, 0.9f, 0.95f, 0, 1);
    check(logits, 0.9f, 0.95f, 40, 2);
    std::puts("PASS filtered sampling vs full-sort Philox reference");
}

void test_throughput_gate() {
    sf::spec::DFlashThroughputGate gate;
    gate.begin_batch(1);
    assert(gate.should_draft());
    assert(gate.cost(8, true) > gate.cost(8, false));
    assert(gate.cost(1, false) < gate.cost(2, false));
    const double before = gate.alpha();
    for (int i = 0; i < 6; ++i) gate.observe(4, false, 12, true, 1.8, 0);
    assert(!gate.should_draft() && gate.alpha() < before);
    for (int i = 0; i < 12; ++i) gate.observe(1, false, 6.5, false, 0, 0);
    assert(gate.should_draft());
    gate.begin_batch(1, true);
    const double initial_cost = gate.cost(4, false);
    for (int i = 0; i < 24; ++i) gate.observe(4, false, 20, true, 1.8, 0);
    assert(gate.should_draft() && gate.alpha() < before);
    assert(gate.cost(4, false) == initial_cost && gate.draft_ms == 2.2);
    gate.begin_batch(1, true, true);
    assert(gate.cost(4, false) < initial_cost && gate.cost(16, false) < gate.cost(12, false));
    gate.begin_batch(1, true, false);
    assert(gate.cost(4, false) == initial_cost);
    gate.begin_batch(2, true, true);
    assert(!gate.ll12);
    gate.begin_batch(2, true);
    for (int i = 0; i < 6; ++i) gate.observe(4, false, 20, true, 1.8, 0);
    assert(!gate.should_draft());
    gate.begin_batch(1, true);
    assert(gate.should_draft());
    gate.begin_batch(2, true);
    assert(gate.should_draft() && gate.root_ms > 15);
    gate.observe(4, false, 19, true, 1, 0);
    for (int i = 0; i < 20; ++i) gate.observe(4, false, 19, true, 1, 1);
    assert(gate.should_draft());
    for (uint32_t c : {4u, 8u, 64u}) {
        gate.begin_batch(c);
        assert(!gate.should_draft());
    }
}

void test_mtp_anchor_cow() {
    using namespace sf::state;
    for (int len : {63, 64, 65, 128}) {
        SfKvPageAllocator alloc(5);
        SfSlotState sl;
        assert(sl.ensure_capacity_for_append(len + 64, alloc));
        sl.committed_len = len;
        const size_t tail = (len - 1) / sf::kKvPageTokens;
        const int original = sl.page_table[tail];
        const int spare = sl.page_table.back();
        alloc.retain_page(original);
        std::vector<std::pair<int32_t, int32_t>> copies;
        assert(sl.ensure_capacity_for_append(len, alloc, &copies, true));
        assert(copies.size() == 1 && copies[0].first == original && copies[0].second == sl.page_table[tail]);
        assert(alloc.refcount(original) == 1 && alloc.refcount(sl.page_table[tail]) == 1);
        assert(sl.page_table.back() == spare);
        assert(sl.ensure_capacity_for_append(len, alloc, &copies, true) && copies.size() == 1);
        sl.reset(alloc);
        alloc.release_page(original);
        assert(alloc.used_pages() == 0);
    }
}

void test_draft_vocabulary() {
    using namespace sf::spec;
    assert(!draft_head_covers_recent({}));
    assert(!draft_head_covers_recent({-1}));
    assert(!draft_head_covers_recent({sf::kVocabSize}));
    assert(!draft_head_covers_recent({kDraftCommonRows}));
    assert(!draft_head_covers_recent({kDraftTailStart - 1}));
    std::vector<int32_t> context{0, kDraftCommonRows - 1, kDraftTailStart, sf::kTokImEnd, sf::kVocabSize - 1};
    assert(draft_head_covers_recent(context));
    context.push_back(kDraftCommonRows);
    assert(!draft_head_covers_recent(context));
    context.insert(context.end(), 64, 17);
    assert(draft_head_covers_recent(context));
}

void test_m5_gate_and_vocab() {
    using namespace sf::spec;
    DFlashThroughputGate gate;
    gate.begin_batch(1, false, false, true);
    assert(gate.m5 && gate.should_draft() && gate.cost(64, false) > gate.cost(12, false));
    for (int i = 0; i < 10; ++i) gate.observe(6, false, 14, true, 3, 3);
    assert(gate.should_draft());
    const double prior = gate.cost(6, false) / gate.cost(1, false);
    gate.observe(64, false, 200, false, 0, 63);
    assert(std::abs(gate.cost(6, false) / gate.cost(1, false) - prior) < 1.e-10);
    for (bool full : {false, true}) {
        DFlashThroughputGate nominal, loaded;
        nominal.begin_batch(1, full, full, true);
        loaded = nominal;
        for (int i = 0; i < 32; ++i) {
            const double factor = i < 12 ? 1.45 : .8;
            const int rows = i == 20 ? 1 : 4;
            const double verify = nominal.prior(rows, rows > 1);
            nominal.observe_draft(1.6);
            loaded.observe_draft(1.6 * factor);
            nominal.observe(rows, rows > 1, verify, rows > 1, 1, 1);
            loaded.observe(rows, rows > 1, verify * factor, rows > 1, 1, 1);
            assert(loaded.should_draft() && nominal.should_draft());
            auto price = [](const auto& g) { return (g.cost(8, true) + g.draft_cost()) / g.cost(1, false); };
            assert(std::abs(price(nominal) - price(loaded)) < 1.e-10);
        }
    }
    for (int i = 0; i < 24 && gate.should_draft(); ++i)
        gate.observe(4, false, 20, true, 1, 0);
    assert(!gate.should_draft());
    for (int i = 0; i < 20; ++i) gate.observe(1, false, 10, false, 0, 0);
    assert(gate.should_draft());
    gate.begin_batch(4, true, true, true);
    assert(!gate.m5 && !gate.should_draft());

    struct Tokenizer {
        bool is_special_token(int id) const { return id == 200000; }
        std::string_view token_bytes(int id) const { return id == 100000 ? "文本" : "a"; }
    };
    for (int n : {65536, 81920}) {
        DraftVocabulary v;
        std::vector<int32_t> tables(2 * (n + DraftVocabulary::kDynamicRows));
        v.init(Tokenizer{}, n, tables.data());
        const int32_t mixed[] = {1, 100000, 120001, 120001, 200000};
        auto m = v.project(mixed, 2, tables.data());
        assert(m.offset == v.stride() && m.count == uint32_t(n + 1));
        auto* ids = tables.data() + m.offset;
        assert(ids[n] == 120001);
        assert(std::binary_search(ids, ids + n, sf::kVocabSize - 1));
        assert(std::binary_search(ids, ids + n, 200000));
        assert(std::binary_search(ids, ids + n, 100000));
        int32_t shifted[] = {2, 120001, 120002, 120003, 120004};
        assert(!v.project(shifted, 4, tables.data()).count);
        assert(v.project(shifted, 0, tables.data()).count == uint32_t(n + 4));
        assert(v.project(std::span(shifted, 1), 0, tables.data()).count == uint32_t(n));

        DraftVocabulary::History batch[] = {{shifted, 0}, {mixed, 2}, {shifted, 4}};
        assert(!v.project_multi(batch, tables.data()).count);
        auto both = v.project_multi(std::span(batch, 2), tables.data());
        assert(both.offset == v.stride() && both.count == uint32_t(n + 4));
        assert(ids[n] == 120004 && ids[n + 1] == 120003 && ids[n + 2] == 120001);
        batch[1] = {shifted, 0};
        batch[2].emitted = 3;
        auto latin = v.project_multi(batch, tables.data());
        assert(!latin.offset && latin.count == uint32_t(n + 4));
    }
}

void test_multi_order_suffix() {
    using namespace sf::spec;
    SuffixAutomaton sam;
    std::array<int32_t, 128> source;
    std::iota(source.begin(), source.end(), 1);
    sam.append(source);
    sam.append(std::span(source).first(12));
    auto first = sam.propose(63);
    assert(first.order == 12 && first.tokens.size() == 63);
    assert(first.tokens.front() == 13 && first.tokens.back() == 75);
    int32_t tip[] = {13, 14, 15};
    assert((sam.propose_after(tip, 2).tokens == std::vector<int32_t>{16, 17}));
    assert(sam.propose(1).tokens.front() == 13);
    sam.append(tip);
    assert(sam.propose(1).tokens.front() == 16);
    struct Node {
        int parent, token;
        float mass;
        DraftSource source = kDraftDFlash2;
    };
    std::vector<Node> ranked = {{0, 16, .9f}, {1, 777, .3f}, {0, 666, .1f}};
    sam.graft(ranked, 12);
    assert(ranked.size() > 3 && ranked[1].token == 17 && ranked[1].source == kDraftSam);
    for (size_t i = 0; i < ranked.size(); ++i) assert(size_t(ranked[i].parent) <= i);
    SpecTreePlan p;
    p.init_root(12, 11, 11, 10);
    assert(p.add_chain(0, first.tokens.data(), first.tokens.size(), kDraftCopy) == 63);
    assert(p.nodes.back().anc_mask == UINT64_MAX && p.add_child(63, 76, kDraftCopy) == -1);
    const auto outcome = verify_exact_tree(p, source.data() + 12, 64);
    assert(outcome.draft_accepted == 63 && outcome.emitted_tokens.back() == 76);
}

void test_copy_edit() {
    sf::spec::CopyPredictionDrafter copy;
    std::array<int32_t, 32> prompt{};
    std::iota(prompt.begin(), prompt.end(), 1);
    copy.add_source_tokens(prompt.data(), prompt.size());
    auto draft = copy.propose_copy(prompt.data(), 4);
    assert(draft.size() == 8 && draft.front() == 5);

    sf::spec::SpecTreePlan plan;
    plan.init_root(4, 3, 3, 2);
    plan.add_chain(0, draft.data(), draft.size(), sf::spec::kDraftCopy);
    const int32_t targets[] = {5, 6, 7, 8, 90, 10, 11, 12, 13};
    auto result = sf::spec::verify_exact_tree(plan, targets, std::size(targets));
    assert(result.draft_accepted == 4);
    assert((result.emitted_tokens == std::vector<int32_t>{5, 6, 7, 8, 90}));
    assert((result.accepted_rows == std::vector<int32_t>{0, 1, 2, 3, 4}));
    copy.record_outcome(static_cast<int32_t>(draft.size()), result.draft_accepted);
    copy.add_source_tokens(result.emitted_tokens.data(), result.emitted_tokens.size());
    draft = copy.propose_copy(result.emitted_tokens.data(), result.emitted_tokens.size());
    assert(draft.size() == 8 && draft.front() == 10 && draft.back() == 17);
    copy.record_outcome(8, 0);
    assert(copy.propose_copy(result.emitted_tokens.data(), result.emitted_tokens.size()).empty());
    copy.reset();
    assert(copy.propose_copy(prompt.data(), 4).empty());
}

void test_copy_substitution() {
    using Tokens = std::vector<int32_t>;
    using sf::spec::CopyPredictionDrafter;
    for (int removed = 1; removed <= 3; ++removed) {
        for (int added = 1; added <= 3; ++added) {
            CopyPredictionDrafter copy;
            const Tokens old = {50, 51, 52}, replacement = {90, 91, 92};
            Tokens history = {1, 2, 3, 4, 15, 16};
            history.insert(history.end(), old.begin(), old.begin() + removed);
            history.insert(history.end(), {60, 61, 62, 63, 11, 12, 13, 14});
            const size_t second = history.size();
            history.insert(history.end(), old.begin(), old.begin() + removed);
            history.insert(history.end(), {70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81});
            copy.add_source_tokens(history.data(), history.size());
            const auto draft = copy.propose_copy(history.data(), 4);
            assert(draft.size() == 8 && draft[2] == 50);
            // An unverified DFlash leaf may ask for a continuation before
            // the proposal is scored. It must not replace the pending map.
            auto bridge = [&](int cap = 8) {
                return copy.continuation(history.data() + second - 4, 4, cap);
            };
            assert(bridge().front() == 50 && bridge(0).empty());
            copy.record_outcome(4, 2); // truncated by the scheduler
            Tokens actual = {15, 16};
            actual.insert(actual.end(), replacement.begin(), replacement.begin() + added);
            actual.insert(actual.end(), {60, 61, 62});
            for (const auto& token : actual) {
                assert(bridge().front() == 50); // still awaiting the three-token suffix
                copy.add_source_tokens(&token, 1);
            }
            Tokens expected(replacement.begin(), replacement.begin() + added);
            expected.insert(expected.end(), {70, 71, 72, 73, 74, 75, 76});
            expected.resize(8);
            assert(bridge() == expected && bridge(1) == Tokens{90});
            assert(copy.propose_copy(history.data() + second - 4, 4) == expected);
            if (added == 3) {
                // A mismatch *inside* a prior replacement must not teach
                // an edit for a neighboring raw token at the same offset.
                auto inside = copy;
                inside.record_outcome(8, 2);
                const int32_t correction[] = {90, 91, 94, 73, 74, 75};
                inside.add_source_tokens(correction, std::size(correction));
                assert(inside.continuation(history.data() + second - 4, 4, 8) == expected);
            }
            // A later correction has shifted by (added - removed) in this
            // proposal. Both learning and single-edit resume use raw indices.
            copy.record_outcome(8, added + 1);
            Tokens next(expected.begin(), expected.begin() + added + 1);
            next.push_back(99);
            copy.add_source_tokens(next.data(), next.size());
            if (added == 3) {
                const auto resume = copy.propose_copy(next.data(), next.size());
                assert(resume.size() == 8 && resume.front() == 72 && resume.back() == 79);
            }
            const int32_t suffix[] = {72, 73, 74};
            copy.add_source_tokens(suffix, 3);
            expected[added + 1] = 99;
            assert(bridge() == expected);
            copy.reset();
            copy.add_source_tokens(history.data(), history.size());
            assert(bridge().front() == 50);
        }
    }

    // Weak matches, misreported accepted prefixes, and unrelated suffixes
    // must never train a replacement. Invalid prediction IDs cannot escape.
    const Tokens src = {1, 2, 3, 4, 15, 16, 50, 60, 61, 62, 63, 11, 12, 13, 14, 50, 70};
    auto rejected = [&](int proposed, int accepted, Tokens actual) {
        CopyPredictionDrafter copy;
        copy.add_source_tokens(src.data(), src.size());
        assert(copy.propose_copy(src.data(), 4).size() == 8);
        copy.record_outcome(proposed, accepted);
        copy.add_source_tokens(actual.data(), actual.size());
        assert((copy.continuation(src.data() + 11, 4, 2) == Tokens{50, 70}));
    };
    rejected(3, 2, {15, 16, 90, 60, 61, 62});
    rejected(9, 2, {15, 16, 90, 60, 61, 62});
    rejected(8, 2, {15, 17, 90, 60, 61, 62});
    rejected(8, 2, {15, 16, 90, 60, 61, 98, 99, 100});
    rejected(8, 2, {15, 16, -1, 60, 61, 62});
    for (int invalid : {-1, sf::kVocabSize}) {
        CopyPredictionDrafter copy;
        const int32_t hint[] = {1, 2, 3, 4, invalid};
        copy.add_source_tokens(hint, 5);
        assert(copy.propose_copy(hint, 4).empty() && copy.continuation(hint, 4, 4).empty());
    }
}

} // namespace

int main() {
    test_filtered_sampling();
    test_throughput_gate();
    test_mtp_anchor_cow();
    test_draft_vocabulary();
    test_m5_gate_and_vocab();
    test_multi_order_suffix();
    test_copy_edit();
    test_copy_substitution();
    std::puts("PASS: adaptive DFlash2 depth, draft vocabulary and verified copy edits");
}
