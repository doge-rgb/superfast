#pragma once
// ============================================================================
// include/sf_state.hpp — Hybrid State Manager (`SfSlotState`), Refcounted CoW
//                        Paged QSA KV + 4:1 Indexer Pool, GatedDeltaNet + PLE
//                        Recurrent State, and Instant Radix Prefix Cache
//
// Designed for Qwen4-35B-A3B + MTP + DFlash2 on 512 GiB Apple M3 Ultra:
//   - 10 QSA layers (+1 optional MTP layer): 64-token KV pages (2 KV heads x 256
//     BF16 K & V = 128 KiB/page/layer, or 1.25 MiB/page across all 10 layers =
//     20.48 KiB/token) + 16 compressed 4-token Indexer blocks/page (`k_bar [16, 128]`
//     BF16 + raw tail [4, 128]). Complete 64-token pages are immutable and shared
//     copy-on-write across Radix Prefix Cache hits and concurrent branches!
//   - 30 GatedDeltaNet layers: live GPU pool holds FP32 `S [slot, 30, 32, 128, 128]`
//     (60.0 MiB/slot) + `conv_state [slot, 30, 3, 8192]` BF16 (1.41 MiB/slot).
//   - Layer 1 PLE: `conv_state [slot, 9, 8192]` BF16 (144 KiB/slot) + 2-token EOS-aware
//     history (`prev1`, `prev2`).
//   - Radix Prefix Cache (`SfRadixPrefixCache`): stores 64-token block edges with
//     retained QSA page IDs AND checkpointed GDN + PLE state (`30 MiB` BF16 or
//     `60 MiB` FP32) at prompt/turn boundaries -> `< 1.5 ms` TTFT on cached prefixes!
// ============================================================================

#include "sf_config.h"
#include "sf_spec.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <unordered_map>
#include <vector>

namespace sf::state {

// ============================================================================
// 1. Exact GPU Pool Byte Geometry Calculators (Shared single-allocation slabs)
// ============================================================================
struct SfGpuStatePoolLayout {
    uint32_t max_slots          = 32u;
    uint32_t total_kv_pages     = 16384u; // 16384 * 64 = 1,048,576 tokens
    uint32_t qsa_layers         = kNumFullAttnLayers + kMtpNumLayers; // 11 (10 backbone + 1 MTP)
    uint32_t max_pages_per_slot = (kMaxModelLen + kKvPageTokens - 1u) / kKvPageTokens; // 16384

    // Per-page QSA KV bytes across all `qsa_layers`:
    //   K: [total_kv_pages, qsa_layers, 64, 2, 256] BF16
    //   V: [total_kv_pages, qsa_layers, 64, 2, 256] BF16
    //   Idx raw keys: [total_kv_pages, qsa_layers, 64, 128] BF16
    //   Idx compressed 4-tok blocks: [total_kv_pages, qsa_layers, 16, 128] BF16
    constexpr uint64_t qsa_k_bytes() const noexcept {
        return uint64_t(total_kv_pages) * qsa_layers * kKvPageTokens * kQsaNumKvHeads * kQsaHeadDim * 2ULL;
    }
    constexpr uint64_t qsa_v_bytes() const noexcept { return qsa_k_bytes(); }
    constexpr uint64_t qsa_idx_raw_bytes() const noexcept {
        return uint64_t(total_kv_pages) * qsa_layers * kKvPageTokens * kQsaIdxHeadDim * 2ULL;
    }
    constexpr uint64_t qsa_idx_blk_bytes() const noexcept {
        return uint64_t(total_kv_pages) * qsa_layers * kIdxBlocksPerPage * kQsaIdxHeadDim * 2ULL;
    }
    constexpr uint64_t page_table_bytes() const noexcept {
        return uint64_t(max_slots) * max_pages_per_slot * sizeof(int32_t);
    }

    // Per-slot GatedDeltaNet recurrent FP32 state: [max_slots, 30, 32, 128, 128] float (60 MiB/slot)
    constexpr uint64_t gdn_state_f32_bytes_per_slot() const noexcept {
        return uint64_t(kNumLinearAttnLayers) * kGdnValHeads * kGdnHeadDim * kGdnHeadDim * sizeof(float);
    }
    constexpr uint64_t gdn_state_pool_bytes() const noexcept {
        return uint64_t(max_slots) * gdn_state_f32_bytes_per_slot();
    }

    // Per-slot GDN short conv state: [max_slots, 30, 3, 8192] BF16 (1,474,560 B/slot)
    constexpr uint64_t gdn_conv_bytes_per_slot() const noexcept {
        return uint64_t(kNumLinearAttnLayers) * kGdnConvStateLen * kGdnQkvDim * 2ULL;
    }
    constexpr uint64_t gdn_conv_pool_bytes() const noexcept {
        return uint64_t(max_slots) * gdn_conv_bytes_per_slot();
    }

    // Per-slot Layer-1 PLE dilated conv state: [max_slots, 9, 8192] BF16 (147,456 B/slot)
    constexpr uint64_t ple_conv_bytes_per_slot() const noexcept {
        return uint64_t(kPleConvStateLen) * kHcHiddenSize * 2ULL;
    }
    constexpr uint64_t ple_conv_pool_bytes() const noexcept {
        return uint64_t(max_slots) * ple_conv_bytes_per_slot();
    }

    // Per-slot DFlash2 sliding-window context KV ring: [max_slots, 5, 2048, 2, 128] BF16 K & V (10 MiB/slot)
    constexpr uint64_t dflash_ctx_kv_bytes_per_slot() const noexcept {
        return 2ULL * uint64_t(kDFlashNumLayers) * kDFlashSlidingWindow * kDFlashNumKvHeads * kDFlashHeadDim * 2ULL;
    }
    constexpr uint64_t dflash_ctx_pool_bytes() const noexcept {
        return uint64_t(max_slots) * dflash_ctx_kv_bytes_per_slot();
    }
};

// ============================================================================
// 2. Refcounted Copy-on-Write 64-Token QSA KV Page Allocator
// ============================================================================
inline constexpr uint32_t kv_pages_for_tokens(uint32_t tokens) noexcept {
    return tokens / kKvPageTokens + (tokens % kKvPageTokens != 0);
}

class SfKvPageAllocator {
public:
    explicit SfKvPageAllocator(uint32_t total_pages = 8192u) {
        init(total_pages);
    }

    void init(uint32_t total_pages) {
        total_pages_ = total_pages;
        refcounts_.assign(total_pages, 0u);
        free_list_.resize(total_pages);
        for (uint32_t i = 0; i < total_pages; ++i) {
            free_list_[i] = static_cast<int32_t>(total_pages - 1u - i);
        }
    }

    int32_t alloc_page() noexcept {
        if (free_list_.empty()) return -1;
        const int32_t pid = free_list_.back();
        free_list_.pop_back();
        refcounts_[static_cast<size_t>(pid)] = 1u;
        return pid;
    }

    void retain_page(int32_t pid) noexcept {
        if (pid >= 0 && static_cast<uint32_t>(pid) < total_pages_) {
            ++refcounts_[static_cast<size_t>(pid)];
        }
    }

    void release_page(int32_t pid) noexcept {
        if (pid < 0 || static_cast<uint32_t>(pid) >= total_pages_) return;
        uint32_t& rc = refcounts_[static_cast<size_t>(pid)];
        if (rc == 0u) return;
        if (--rc == 0u) {
            free_list_.push_back(pid);
        }
    }

    uint32_t refcount(int32_t pid) const noexcept {
        return (pid >= 0 && static_cast<uint32_t>(pid) < total_pages_)
                   ? refcounts_[static_cast<size_t>(pid)]
                   : 0u;
    }

    uint32_t free_pages() const noexcept { return static_cast<uint32_t>(free_list_.size()); }
    uint32_t used_pages() const noexcept { return total_pages_ - free_pages(); }
    uint32_t total_pages() const noexcept { return total_pages_; }

private:
    uint32_t total_pages_ = 0u;
    std::vector<uint32_t> refcounts_;
    std::vector<int32_t>  free_list_;
};

// ============================================================================
// 3. Layer-1 PLE EOS-Aware Token History Tracker (docs/qwen4_spec.md Sec 5.1)
// ============================================================================
struct SfPleHistory {
    int32_t prev1 = kTokEndOfText; // t_{-1}
    int32_t prev2 = kTokEndOfText; // t_{-2}

    void reset() noexcept {
        prev1 = kTokEndOfText;
        prev2 = kTokEndOfText;
    }

    // Updates state after committing `tok` at position `p`
    void push(int32_t tok) noexcept {
        if (tok == kTokEndOfText) {
            prev1 = kTokEndOfText;
            prev2 = kTokEndOfText;
        } else {
            prev2 = prev1;
            prev1 = tok;
        }
    }
};

// ============================================================================
// 4. Per-Slot Live Inference State (`SfSlotState`)
// ============================================================================
struct SfSlotState {
    int32_t  slot_id         = -1;
    bool     active          = false;
    uint64_t request_id      = 0ULL;
    uint64_t cache_salt_hash = 0ULL;

    int32_t  committed_len   = 0;   // total tokens committed into QSA KV + GDN S
    int32_t  prompt_split    = 0;   // exact structural prefix length, or zero
    int32_t  prefill_cursor  = 0;   // < prompt_len while chunked prefill is in progress
    int32_t  prompt_len      = 0;
    int32_t  dflash_valid_from = 0; // first position of contiguous draft KV coverage
    // Both standalone and hybrid MTP consume (H[p], token[p+1]). A prompt checkpoint
    // therefore covers one fewer MTP row than target rows. -1 disables it.
    int32_t  hybrid_mtp_len  = -1;
    int32_t  emitted_count   = 0;
    int32_t  max_tokens      = 0;
    uint32_t req_flags       = 0u;
    uint32_t spec_mode       = 0u;

    SfPleHistory                 ple_hist{};
    sf::spec::SampleParams       sample_params{};
    std::vector<int32_t>         tokens;      // full prompt + generated token sequence
    std::vector<int32_t>         page_table;  // physical QSA KV page IDs (64 tokens/page)
    std::vector<uint16_t>        last_h8192;  // latest committed layer-39 unmixed BF16 [8192] (for MTP)

    // Per-request zero-GPU-cost speculative drafters
    sf::spec::SkeletonSamIndex      sam_index{};
    sf::spec::CopyPredictionDrafter copy_drafter{};
    float                           accept_rate_ema = 0.70f;

    void reset(SfKvPageAllocator& alloc) {
        for (int32_t pid : page_table) alloc.release_page(pid);
        page_table.clear();
        tokens.clear();
        last_h8192.clear();
        active = false;
        request_id = 0ULL;
        cache_salt_hash = 0ULL;
        committed_len = 0;
        prompt_split = 0;
        prefill_cursor = 0;
        prompt_len = 0;
        dflash_valid_from = 0;
        hybrid_mtp_len = -1;
        emitted_count = 0;
        max_tokens = 0;
        req_flags = 0u;
        spec_mode = 0u;
        ple_hist.reset();
        sam_index.reset();
        copy_drafter.reset();
        accept_rate_ema = 0.70f;
    }

    uint32_t additional_pages_for_append(int32_t target_len, const SfKvPageAllocator& alloc,
                                         bool write_previous = false) const noexcept {
        if (target_len <= 0) return 0;
        const uint32_t needed = kv_pages_for_tokens(target_len);
        uint32_t extra = needed > page_table.size() ? needed - uint32_t(page_table.size()) : 0;
        if (committed_len > 0 && (write_previous || committed_len % kKvPageTokens != 0)) {
            const size_t tail = size_t(committed_len - 1) / kKvPageTokens;
            if (tail < page_table.size() && alloc.refcount(page_table[tail]) > 1) ++extra;
        }
        return extra;
    }

    // Ensures writable physical pages exist for appending up to `target_len` tokens,
    // performing Copy-on-Write (`out_cow_copies` pairs of `{src_page, dst_page}`) if
    // the partial tail page is currently shared with the Radix Prefix Cache!
    bool ensure_capacity_for_append(
        int32_t target_len,
        SfKvPageAllocator& alloc,
        std::vector<std::pair<int32_t, int32_t>>* out_cow_copies = nullptr,
        bool write_previous = false
    ) {
        if (target_len <= 0) return true;
        // Do not leave a half-grown page table or a pending CoW on failure.
        if (additional_pages_for_append(target_len, alloc, write_previous) > alloc.free_pages()) return false;
        const size_t needed_pages = kv_pages_for_tokens(target_len);
        // The MTP bridge writes position L-1, even when L is page-aligned.
        // A previous speculative verify can have allocated unused pages past L.
        size_t tail_idx = 0;
        int32_t cow_src = -1;
        if (committed_len > 0 && (write_previous || committed_len % kKvPageTokens != 0)) {
            tail_idx = static_cast<size_t>(committed_len - 1) / kKvPageTokens;
            if (tail_idx >= page_table.size()) return false;
            if (alloc.refcount(page_table[tail_idx]) > 1u) cow_src = page_table[tail_idx];
        }
        // Complete both potentially throwing growth operations before changing
        // any refcount. Preserve geometric growth for token-by-token appends.
        try {
            if (needed_pages > page_table.capacity())
                page_table.reserve(std::max(needed_pages, 2 * page_table.capacity()));
            if (cow_src >= 0 && out_cow_copies && out_cow_copies->size() == out_cow_copies->capacity())
                out_cow_copies->reserve(std::max<size_t>(1, 2 * out_cow_copies->size()));
        } catch (const std::bad_alloc&) {
            return false;
        }
        if (cow_src >= 0) {
            const int32_t new_pid = alloc.alloc_page();
            if (new_pid < 0) return false;
            alloc.release_page(cow_src);
            page_table[tail_idx] = new_pid;
            if (out_cow_copies) out_cow_copies->emplace_back(cow_src, new_pid);
        }
        while (page_table.size() < needed_pages) {
            const int32_t pid = alloc.alloc_page();
            if (pid < 0) return false;
            page_table.push_back(pid);
        }
        return true;
    }
};

// Reserve complete request budgets. Verify rows are already capped by remaining
// output tokens. Only pages strictly before the committed tail can be shared
// for the life of a request: even an aligned tail can get an MTP bridge write.
// Cache-only references are reclaimable before GPU work is encoded.
inline bool kv_can_admit(uint32_t total_pages, const std::vector<SfSlotState>& slots,
                         uint32_t request_tokens, uint32_t prefix_tokens,
                         const std::vector<int32_t>& prefix_pages) {
    uint64_t reserved = kv_pages_for_tokens(request_tokens);
    if (reserved > total_pages || prefix_tokens > request_tokens) return false;
    for (const auto& sl : slots) {
        if (sl.active) reserved += kv_pages_for_tokens(sl.prompt_len + sl.max_tokens);
    }
    if (reserved <= total_pages) return true;
    std::vector<uint8_t> seen(total_pages, 0);
    auto credit_shared = [&](uint32_t length, const std::vector<int32_t>& pages) {
        const auto frozen = length ? (length - 1) / kKvPageTokens : 0;
        for (size_t i = 0; i < frozen && i < pages.size(); ++i) {
            const uint32_t id = static_cast<uint32_t>(pages[i]);
            if (id >= total_pages) continue;
            if (seen[id]) --reserved;
            seen[id] = 1;
        }
    };
    for (const auto& sl : slots) {
        if (sl.active) credit_shared(sl.committed_len, sl.page_table);
    }
    credit_shared(prefix_tokens, prefix_pages);
    return reserved <= total_pages;
}

// ============================================================================
// 5. Recurrent GDN + Conv Checkpoint & Radix Prefix Cache (`SfRadixPrefixCache`)
//    - Matches prompts at 64-token (`kKvPageTokens`) block granularity so every
//      matched prefix consists of 100% full, immutable QSA KV + Indexer pages
//      (ZERO partial-page copying on cache hits!) plus an exact Recurrent Snapshot
//      at that block boundary!
//    - Also supports exact arbitrary-length prompt-end checkpoints (`exact_len`
//      with CoW tail page) so identical re-asks (`bench.py context/cache`) reuse
//      all prompt tokens and sample from the saved final readout.
// ============================================================================
struct SfRecurrentSnapshot {
    int32_t               seq_len      = 0;
    bool                  hybrid_mtp_ready = false; // KV through seq_len-2, never the next anchor
    bool                  gdn_is_bf16  = true; // true = 30 MiB BF16, false = 60 MiB FP32
    SfPleHistory          ple_hist{};
    // Every byte is written before publication. Snapshot owners may
    // outlive the runtime and release the allocation on any thread.
    struct StateBytes {
        void allocate(size_t bytes) {
            data_ = std::make_unique_for_overwrite<uint8_t[]>(bytes);
            size_ = bytes;
        }
        size_t size() const noexcept { return data_ ? size_ : 0; }
        uint8_t* data() noexcept { return data_.get(); }
        const uint8_t* data() const noexcept { return data_.get(); }
    private:
        size_t size_ = 0;
        std::unique_ptr<uint8_t[]> data_;
    };
    StateBytes gdn_state;
    std::vector<uint16_t> gdn_conv;            // [30, 3, 8192] BF16 (1,474,560 B)
    std::vector<uint16_t> ple_conv;            // [9, 8192] BF16 (147,456 B)
    std::vector<uint16_t> last_h8192;          // [8192] BF16
    // A deferred hit keeps the readout and draft ring alive across LRU eviction
    // or cache reset. Only full prompt snapshots include the final mixer.
    std::vector<uint16_t> last_x_mixed_2048;
    int32_t               ctx_len = 0;
    uint32_t              ring_rows_saved = 0;
    std::vector<uint16_t> ctx_k, ctx_v;        // [5, ring_rows_saved, 2, 128]

    bool can_resume_mtp(int32_t length) const noexcept {
        return length > 0 && seq_len == length && hybrid_mtp_ready && last_h8192.size() == kHcHiddenSize;
    }
};

class SfRadixPrefixCache {
public:
    struct MatchResult {
        int32_t                                  matched_tokens = 0;
        std::vector<int32_t>                     shared_pages;
        std::shared_ptr<const SfRecurrentSnapshot> snapshot;
    };

    explicit SfRadixPrefixCache(uint32_t max_checkpoints = 128u)
        : max_checkpoints_(max_checkpoints) {}

    void clear(SfKvPageAllocator& alloc) {
        for (auto& kv : entries_) {
            for (int32_t pid : kv.second.pages) alloc.release_page(pid);
        }
        entries_.clear();
        clock_ = 0ULL;
    }

    // Looks up the longest cached checkpoint matching `prompt[0..max_match_len-1]`
    MatchResult lookup_longest(
        uint64_t cache_salt_hash,
        const int32_t* prompt,
        int32_t max_match_len
    ) {
        MatchResult best;
        if (!prompt || max_match_len <= 0 || entries_.empty()) return best;

        uint64_t best_key = 0ULL;
        for (auto& [key, entry] : entries_) {
            if (entry.salt != cache_salt_hash) continue;
            const int32_t elen = static_cast<int32_t>(entry.tokens.size());
            if (elen <= best.matched_tokens || elen > max_match_len) continue;
            if (std::memcmp(entry.tokens.data(), prompt, static_cast<size_t>(elen) * sizeof(int32_t)) == 0) {
                best.matched_tokens = elen;
                best.shared_pages   = entry.pages;
                best.snapshot       = entry.snapshot;
                best_key            = key;
            }
        }
        if (best.matched_tokens > 0) {
            entries_[best_key].last_touch = ++clock_;
        }
        return best;
    }

    // Inserts or updates a prefix checkpoint (retaining its QSA KV pages via refcount++)
    // and evicts LRU checkpoints when `entries_.size() > max_checkpoints_`.
    void insert_checkpoint(
        uint64_t cache_salt_hash,
        const int32_t* tokens,
        int32_t len,
        const int32_t* page_ids,
        size_t num_pages,
        std::shared_ptr<SfRecurrentSnapshot> snap,
        SfKvPageAllocator& alloc
    ) {
        if (max_checkpoints_ == 0u || !tokens || len <= 0 || !page_ids || !snap) return;
        const uint64_t h = hash_prefix(cache_salt_hash, tokens, len);

        auto it = entries_.find(h);
        if (it != entries_.end()) {
            // A chunk or completed turn may land on an earlier prompt.
            // Keep its readout and the matching page/state set together.
            const auto& old = it->second;
            if (snap->last_x_mixed_2048.empty() && old.snapshot &&
                !old.snapshot->last_x_mixed_2048.empty() && old.salt == cache_salt_hash &&
                old.tokens.size() == static_cast<size_t>(len) &&
                std::equal(old.tokens.begin(), old.tokens.end(), tokens)) {
                it->second.last_touch = ++clock_;
                return;
            }
            // Release old pages before replacing (handles hash collision cleanly!)
            for (int32_t pid : it->second.pages) alloc.release_page(pid);
            entries_.erase(it);
        }

        while (entries_.size() >= max_checkpoints_) {
            evict_lru(alloc);
        }

        Entry e;
        e.salt = cache_salt_hash;
        e.last_touch = ++clock_;
        e.tokens.assign(tokens, tokens + len);
        e.pages.assign(page_ids, page_ids + num_pages);
        for (int32_t pid : e.pages) alloc.retain_page(pid);
        e.snapshot = std::move(snap);
        entries_.emplace(h, std::move(e));
    }

    uint32_t size() const noexcept { return static_cast<uint32_t>(entries_.size()); }

    // Run once before collecting a batch's CoW pairs. Eviction between
    // allocation and encoding would let another slot recycle a source page.
    void reclaim_for_batch(SfKvPageAllocator& alloc, uint64_t required_free) {
        while (alloc.free_pages() < required_free && !entries_.empty()) evict_lru(alloc);
    }

private:
    struct Entry {
        uint64_t                             salt       = 0ULL;
        uint64_t                             last_touch = 0ULL;
        std::vector<int32_t>                 tokens;
        std::vector<int32_t>                 pages;
        std::shared_ptr<SfRecurrentSnapshot> snapshot;
    };

    static uint64_t hash_prefix(uint64_t salt, const int32_t* toks, int32_t len) noexcept {
        uint64_t h = 0xCBF29CE484222325ULL ^ salt ^ (static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ULL);
        for (int32_t i = 0; i < len; ++i) {
            h ^= static_cast<uint32_t>(toks[i]);
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    void evict_lru(SfKvPageAllocator& alloc) {
        if (entries_.empty()) return;
        auto oldest = entries_.begin();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->second.last_touch < oldest->second.last_touch) oldest = it;
        }
        for (int32_t pid : oldest->second.pages) alloc.release_page(pid);
        entries_.erase(oldest);
    }

    uint32_t max_checkpoints_ = 128u;
    uint64_t clock_           = 0ULL;
    std::unordered_map<uint64_t, Entry> entries_;
};

} // namespace sf::state
