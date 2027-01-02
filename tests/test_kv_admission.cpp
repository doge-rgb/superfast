// Host-only tests. Page IDs and refcounts follow the same transitions as the
// engine, without allocating the backing Metal pool.
#include "sf_state.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <set>

using namespace sf::state;
using Copies = std::vector<std::pair<int32_t, int32_t>>;

// Inject a failure at each vector growth in this host-only test executable.
static int fail_after = -1;
void* operator new(std::size_t bytes) {
    if (fail_after >= 0 && fail_after-- == 0) throw std::bad_alloc();
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

static void test_append_allocation_failure() {
    for (int fail_at : {0, 1}) {
        SfKvPageAllocator alloc(4);
        SfSlotState sl;
        assert(sl.ensure_capacity_for_append(7, alloc));
        sl.committed_len = 7;
        const auto old = sl.page_table;
        alloc.retain_page(old[0]);
        Copies blits;
        // One shared tail and two new pages require both vectors to grow.
        fail_after = fail_at;
        const bool ok = sl.ensure_capacity_for_append(129, alloc, &blits);
        assert(!ok && fail_after == -1 && blits.empty() && sl.page_table == old);
        assert(alloc.refcount(old[0]) == 2 && alloc.used_pages() == 1);
        assert(sl.ensure_capacity_for_append(129, alloc, &blits));
        assert(blits.size() == 1 && blits[0] == std::make_pair(old[0], sl.page_table[0]));
        assert(sl.page_table.size() == 3 && alloc.used_pages() == 4);
        sl.reset(alloc);
        alloc.release_page(old[0]);
        assert(!alloc.used_pages());
    }
}

static void test_reservations(uint32_t tokens) {
    const uint32_t n = kv_pages_for_tokens(tokens);
    assert(n == tokens / 64);
    std::vector<SfSlotState> slots(8);
    assert(kv_can_admit(n, slots, tokens, 0, {}));
    assert(!kv_can_admit(n, slots, tokens + 1, 0, {}));
    for (auto& sl : slots) {
        assert(kv_can_admit(n, slots, tokens / 8, 0, {}));
        sl.active = true;
        sl.prompt_len = tokens / 8 - 17;
        sl.max_tokens = 17;
    }
    // No slot has prefetched a page yet. All tokens are already reserved.
    assert(!kv_can_admit(n, slots, 1, 0, {}));
    slots.front().active = false;
    assert(kv_can_admit(n, slots, tokens / 8, 0, {}));
    assert(!kv_can_admit(n, slots, tokens / 8 + 1, 0, {}));
}

static void test_reclaim_before_cow() {
    SfKvPageAllocator alloc(4);
    SfRadixPrefixCache cache(16);
    SfSlotState sl;
    std::vector<int32_t> tokens(65, 17);
    assert(sl.ensure_capacity_for_append(64, alloc));
    cache.insert_checkpoint(1, tokens.data(), 64, sl.page_table.data(), 1,
                            std::make_shared<SfRecurrentSnapshot>(), alloc);
    sl.reset(alloc);
    assert(sl.ensure_capacity_for_append(65, alloc));
    sl.committed_len = 65;
    cache.insert_checkpoint(2, tokens.data(), 65, sl.page_table.data(), 2,
                            std::make_shared<SfRecurrentSnapshot>(), alloc);
    const auto old = sl.page_table;
    const auto needed = sl.additional_pages_for_append(129, alloc);
    assert(alloc.free_pages() == 1 && needed == 2);
    Copies blits;
    assert(!sl.ensure_capacity_for_append(129, alloc, &blits));
    assert(sl.page_table == old && blits.empty() && alloc.refcount(old[1]) == 2);
    cache.reclaim_for_batch(alloc, needed);
    assert(cache.size() == 1 && !cache.lookup_longest(1, tokens.data(), 64).snapshot);
    assert(sl.ensure_capacity_for_append(129, alloc, &blits));
    assert(sl.page_table.size() == 3 && sl.page_table[0] == old[0]);
    assert(blits.size() == 1 && blits[0] == std::make_pair(old[1], sl.page_table[1]));
    assert(alloc.refcount(old[1]) == 1 && alloc.free_pages() == 0);
    assert(cache.lookup_longest(2, tokens.data(), 65).shared_pages == old);
    // A rejected branch leaves the committed tail one page before the end.
    alloc.retain_page(sl.page_table[1]);
    cache.clear(alloc);
    blits.clear();
    assert(sl.ensure_capacity_for_append(66, alloc, &blits));
    assert(blits.size() == 1 && blits[0].second == sl.page_table[1]);
    alloc.release_page(blits[0].first);
    sl.reset(alloc);
    assert(!alloc.used_pages());
}

static void test_shared_prompt(int len, bool suffix) {
    // Include an aligned bridge write, where token L needs a new page and
    // token L-1 needs a *different* private copy of the shared tail.
    constexpr int streams = 8, budget = 320;
    const int frozen = (len - 1) / 64;
    const int pages = frozen + streams * (budget / 64 - frozen);
    SfKvPageAllocator alloc(pages);
    SfRadixPrefixCache cache(16);
    std::vector<int32_t> tokens(len + 1, 99);
    auto snap = std::make_shared<SfRecurrentSnapshot>();
    snap->seq_len = len;
    snap->last_h8192.resize(sf::kHcHiddenSize);
    assert(!snap->can_resume_mtp(len));
    snap->hybrid_mtp_ready = true;
    assert(!snap->can_resume_mtp(len + 1));
    snap->last_h8192.pop_back();
    assert(!snap->can_resume_mtp(len));
    snap->last_h8192.push_back(3);
    snap->last_x_mixed_2048.resize(sf::kHiddenSize);
    SfSlotState source;
    assert(source.ensure_capacity_for_append(len, alloc));
    cache.insert_checkpoint(4, tokens.data(), len, source.page_table.data(),
                            source.page_table.size(), snap, alloc);
    source.reset(alloc);

    std::vector<SfSlotState> slots(streams);
    const auto hit = cache.lookup_longest(4, tokens.data(), len + int(suffix));
    assert(hit.matched_tokens == len && hit.snapshot->can_resume_mtp(len));
    for (auto& sl : slots) {
        assert(kv_can_admit(pages, slots, budget, len, hit.shared_pages));
        if (&sl == &slots.back())
            assert(!kv_can_admit(pages - 1, slots, budget, len, hit.shared_pages));
        sl.active = true;
        sl.prompt_len = len + int(suffix);
        sl.max_tokens = budget - sl.prompt_len;
        sl.committed_len = len;
        sl.page_table = hit.shared_pages;
        for (auto pid : sl.page_table) alloc.retain_page(pid);
    }

    uint64_t need = 0;
    for (const auto& sl : slots)
        need += sl.additional_pages_for_append(sl.prompt_len, alloc, true);
    cache.reclaim_for_batch(alloc, need);
    std::set<int32_t> private_tails;
    Copies blits;
    for (auto& sl : slots) {
        assert(sl.ensure_capacity_for_append(sl.prompt_len, alloc, &blits, true));
        assert(private_tails.insert(sl.page_table[frozen]).second);
        assert(alloc.refcount(sl.page_table[frozen]) == 1);
        for (int i = 0; i < frozen; ++i) assert(sl.page_table[i] == hit.shared_pages[i]);
        sl.committed_len = sl.prompt_len;
    }
    for (auto [src, dst] : blits) {
        assert(src == hit.shared_pages.back() && alloc.refcount(src) > 0);
        assert(dst != src && private_tails.count(dst));
    }
    if (cache.size()) assert(!private_tails.count(hit.shared_pages.back()));
    need = 0;
    for (const auto& sl : slots) need += sl.additional_pages_for_append(budget, alloc);
    cache.reclaim_for_batch(alloc, need);
    for (auto& sl : slots) assert(sl.ensure_capacity_for_append(budget, alloc));
    assert(alloc.free_pages() == 0);
    for (auto& sl : slots) sl.reset(alloc);
    cache.clear(alloc);
    assert(!alloc.used_pages());
}

int main() {
    static_assert(kv_pages_for_tokens(0) == 0 && kv_pages_for_tokens(63) == 1 &&
                  kv_pages_for_tokens(64) == 1 && kv_pages_for_tokens(65) == 2);
    test_reservations(524288);
    test_reservations(1048576);
    test_append_allocation_failure();
    test_reclaim_before_cow();
    for (int len : {256, 257})
        for (bool suffix : {false, true}) test_shared_prompt(len, suffix);
    std::puts("PASS: KV admission, LRU reclamation, eight-way CoW, MTP prompt checkpoints");
}
