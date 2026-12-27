// clang++ -std=c++20 -O2 -Iinclude tests/test_spec.cpp -o build/test_spec
#include "sf_spec.hpp"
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
    assert(gate.cost(4, false) < initial_cost);
    assert(gate.greedy_tree_budget(48, 0.49f, 256, true) == 4);
    assert(gate.greedy_tree_budget(3, 0.49f, 256, true) == 3);
    assert(gate.greedy_tree_budget(48, 0.50f, 256, true) == 48);
    assert(gate.greedy_tree_budget(48, 0.49f, 256, false) == 48);
    assert(gate.greedy_tree_budget(48, 0.49f, sf::kQsaDenseBypassMaxTokens, true) == 48);
    for (int m = 2; m <= 48; ++m) {
        assert(gate.cost(m, false) > gate.cost(m - 1, false));
        assert(gate.cost(m, true) > gate.cost(m - 1, true));
    }
    gate.begin_batch(1, true, false);
    assert(gate.cost(4, false) == initial_cost);
    assert(gate.greedy_tree_budget(48, 0.49f, 256, true) == 48);
    gate.begin_batch(2, true, true);
    assert(!gate.ll12);
    assert(gate.greedy_tree_budget(20, 0.49f, 256, true) == 20);
    assert(gate.paired_ll12 && gate.fixed_prices() && gate.draft_ms == 2.8);
    const double pair_cost = gate.cost(8, true);
    for (int i = 0; i < 12; ++i) gate.observe(8, true, 35, true, 1.8, 0);
    assert(gate.should_draft() && gate.cost(8, true) == pair_cost && gate.alpha() < before);
    gate.begin_batch(2, true);
    assert(!gate.fixed_prices());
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

void test_edit_draft() {
    using namespace sf::spec;
    const std::string block = "\n```lang\na a12 a_ x.a = b\n```";
    const auto hint = fenced_edit_draft("Change `a` to `b` and 'b' -> 'c'." + block + "\ntrailing");
    assert(hint == "```lang\nb a12 a_ x.b = c\n```");
    assert(fenced_edit_draft("No substitutions." + block).empty());
    assert(fenced_edit_draft("Replace `missing` with `a`." + block).empty());
    assert(fenced_edit_draft("`a` to `b` \n```lang\na").empty());
    assert(fenced_edit_draft("`a` to `b` and `a` to `c`" + block).empty());

    CopyPredictionDrafter copy;
    const int32_t first = 10;
    copy.add_source_tokens(&first, 1);
    const auto next = [&]() { return copy.propose_copy(&first, 1, 3); };
    copy.set_prediction({11, 12}, first);
    assert(next().empty());
    copy.set_prediction({10, -1}, first);
    assert(next().empty());
    copy.set_prediction({10, 11, 12, 13, 14, 15}, first);
    assert((next() == std::vector<int32_t>{11, 12, 13}));
    const int32_t unverified[] = {10, 11, 12, 13};
    assert(copy.continuation(unverified, 4, 2).empty());
    copy.record_outcome(3, 3);
    assert(copy.current_width() == 8);
    const int32_t committed[] = {11, 12};
    copy.add_source_tokens(committed, 2);
    assert((next() == std::vector<int32_t>{13, 14, 15}));
    const int32_t correction = 99;
    copy.add_source_tokens(&correction, 1);
    assert(next().empty());
    copy.set_prediction({10, 11, 12}, first);
    copy.add_source_tokens(committed, 2);
    assert(next().empty());
    copy.set_prediction({10, 11, 12, 13}, first);
    const int32_t corrupt[] = {11, sf::kVocabSize};
    copy.add_source_tokens(corrupt, 2);
    assert(next().empty());
    copy.set_prediction({10, 11, 12}, first);
    copy.reset();
    assert(next().empty());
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
    test_copy_edit();
    test_edit_draft();
    test_copy_substitution();
    std::puts("PASS: adaptive DFlash2 depth, draft vocabulary and verified copy edits");
}
