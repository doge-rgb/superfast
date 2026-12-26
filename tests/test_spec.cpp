// clang++ -std=c++20 -O2 -Iinclude tests/test_spec.cpp -o build/test_spec
#include "sf_spec.hpp"

#include <array>
#include <cassert>
#include <cstdio>

namespace {

void test_throughput_gate() {
    sf::spec::DFlashThroughputGate gate;
    gate.begin_batch(1);
    assert(!gate.should_draft());
    for (int i = 0; i < sf::kDFlashBlockSize; ++i) gate.observe_single(8.0);
    assert(gate.should_draft());

    // Two tokens in 14 + 4 ms loses against one in 8 ms, even though the
    // verify pass alone would appear to beat the baseline.
    gate.draft_ms = 4.0;
    gate.observe_verify(2, 3, 14.0);
    gate.observe_verify(2, 2, 14.0);
    assert(!gate.should_draft() && gate.depth == 2);
    for (int i = 0; i < 64; ++i) gate.observe_single(8.0);
    assert(gate.should_draft());
    gate.observe_verify(3, 2, 12.0);
    assert(gate.should_draft() && gate.depth > 2);

    for (uint32_t c : {4u, 8u, 64u}) {
        gate.begin_batch(c);
        for (int i = 0; i < sf::kDFlashBlockSize; ++i) gate.observe_single(15.0);
        assert(!gate.should_draft());
    }
    gate.begin_batch(2);
    assert(!gate.should_draft() && gate.single_ms == 0.0);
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

} // namespace

int main() {
    test_throughput_gate();
    test_copy_edit();
    std::puts("PASS: speculative throughput gate and verified copy edits");
}
