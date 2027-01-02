// ============================================================================
// src/sf_engine.mm — Full `libsuperfast.dylib` C ABI (`include/sf_abi.h`),
//                    Continuous Batching Speculative Scheduler, Instant Radix
//                    Prefix Cache, and Multi-Tier Lossless Speculation
//                    (DFlash2 Block-8 + CandidateSelector Tree + MTP +
//                     O(1) Baker Skeleton SAM + Adaptive Copy Drafter +
//                     TargetLogitRecycler + Philox4x32 Exact Tree Verify)
// ============================================================================

#include "sf_abi.h"
#include "sf_config.h"
#include "sf_spec.hpp"
#include "sf_suffix.hpp"
#include "sf_state.hpp"
#include "sf_runtime.h"
#include "pack/sf_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <sys/sysctl.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool valid_token(int32_t token) {
    return token >= 0 && token < sf::kVocabSize;
}

bool valid_winners(std::span<const int32_t> tokens, size_t rows) {
    return tokens.size() == rows && std::all_of(tokens.begin(), tokens.end(), valid_token);
}

// Larger prompt tiles amortize expert grouping and avoid partial tiles.
// Keep the smaller scratch footprint unless the machine has the memory
// capacity used for the large-chunk benchmarks.
uint32_t default_prefill_chunk_size() {
    uint64_t bytes = 0;
    size_t size = sizeof(bytes);
    const bool large = sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 &&
                       bytes >= (512ULL << 30);
    return large ? 16384u : 4096u;
}

uint32_t default_kv_pool_tokens(uint32_t max_model_len) {
    uint64_t bytes = 0;
    size_t size = sizeof(bytes);
    const bool large = sysctlbyname("hw.memsize", &bytes, &size, nullptr, 0) == 0 &&
                       bytes >= (256ULL << 30);
    return large ? std::max<uint32_t>(1048576u, max_model_len) : 524288u;
}

// Classify fixed syntax/keyword literals across the 248,320 Qwen4 vocabulary once
// at engine init (~1.5 ms) so `SkeletonSamIndex` maps user identifiers as variables
// (`parse_line -> parse_record`, `row -> item`) while locking language syntax & keywords!
std::unordered_set<int32_t> build_sam_fixed_literals(const sf::Qwen4Tokenizer& tok) {
    static const std::unordered_set<std::string_view> kKeywords = {
        "def", "return", "if", "elif", "else", "for", "while", "in", "not", "and", "or", "is",
        "None", "True", "False", "class", "import", "from", "as", "try", "except", "finally",
        "raise", "with", "lambda", "yield", "pass", "break", "continue", "async", "await",
        "self", "cls", "len", "range", "enumerate", "zip", "isinstance", "int", "str", "float",
        "bool", "list", "dict", "set", "tuple", "Optional", "List", "Dict", "Any",
        "fn", "let", "mut", "pub", "struct", "enum", "impl", "trait", "match", "use", "mod",
        "const", "static", "void", "double", "char", "auto", "nullptr", "true", "false", "null",
        "function", "var", "typeof", "new", "switch", "case", "default", "throw", "catch"
    };

    std::unordered_set<int32_t> lits;
    lits.reserve(65536);

    for (int32_t id = 0; id < sf::kVocabSize; ++id) {
        if (id >= sf::kBaseBpeVocabSize || tok.is_special_token(id)) {
            lits.insert(id);
            continue;
        }
        std::string_view sv = tok.token_bytes(id);
        if (sv.empty()) {
            lits.insert(id);
            continue;
        }

        // Check if token contains any identifier character [A-Za-z0-9_]
        bool has_ident_char = false;
        bool all_digits     = true;
        for (unsigned char ch : sv) {
            if (std::isalnum(ch) || ch == '_') {
                has_ident_char = true;
                if (!std::isdigit(ch)) all_digits = false;
            } else if (!std::isspace(ch)) {
                all_digits = false;
            }
        }

        if (!has_ident_char) {
            // Pure punctuation / operators / indentation / newlines -> fixed structural literal!
            lits.insert(id);
            continue;
        }
        if (all_digits) {
            // Small numeric literals (`0`, `1`, `2`) keep array indices anchored
            lits.insert(id);
            continue;
        }

        // Strip leading/trailing ASCII whitespace and check if exact language keyword
        size_t a = 0;
        size_t b = sv.size();
        while (a < b && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\n' || sv[a] == '\r')) ++a;
        while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\n' || sv[b - 1] == '\r')) --b;
        if (b > a) {
            std::string_view core = sv.substr(a, b - a);
            if (kKeywords.find(core) != kKeywords.end()) {
                lits.insert(id);
            }
        }
    }
    return lits;
}

std::string derive_model_display_name(const std::string& model_path) {
    fs::path mp(model_path);
    std::string fn = mp.filename().string();
    if (fn.empty()) fn = mp.parent_path().filename().string();
    if (fn.size() > 7 && fn.substr(fn.size() - 7) == ".sfpack") {
        fn.resize(fn.size() - 7);
    }
    if (fn.empty()) fn = "qwen4-35b-a3b-uncensored";
    return fn;
}

// Only use boundaries visible in the current, already templated token stream.
// This also defines the cold schedule with the cache disabled. Never split a
// merged byte sequence or retain a checkpoint inside the final chat suffix.
int32_t prompt_boundary(const sf::Qwen4Tokenizer& tok, const int32_t* ids, int32_t n, bool m5) {
    constexpr int page = sf::kKvPageTokens;
    if (!m5) return n < 128 ? 0 : (n - 32) / page * page;
    // A single short user message only has a system preamble before
    // its final suffix. Avoid splitting at that preamble.
    const int floor = std::max(1, n - sf::kDFlashMaxContextRing);
    if (n < 512) {
        int last = 0;
        for (int i = n - 8; i >= floor; --i) {
            if (ids[i-1] != sf::kTokImEnd) continue;
            if (last) return last;
            last = i;
        }
        if (n < 128) return 0;
    } else {
        int line = 0;
        for (int i = n - 8; i >= floor; --i) {
            if (ids[i-1] == sf::kTokImEnd) return i;
            const auto bytes = tok.token_bytes(ids[i-1]);
            if (!bytes.ends_with('\n')) continue;
            if (bytes.ends_with("\n\n") || (i > 1 && tok.token_bytes(ids[i-2]).ends_with('\n')))
                return i;
            if (!line) line = i;
            if (i < n) {
                auto next = tok.token_bytes(ids[i]);
                if (next.starts_with("Question") || next.starts_with("问题")) return i;
            }
        }
        if (line) return line;
    }
    // An aligned prompt already has an end checkpoint. Don't back up a page.
    return n % page ? n / page * page : 0;
}

struct PerSlotRuntimeExt {
    int32_t                  pending_anchor      = -1;    // Uncommitted token at `slot.committed_len`
    int32_t                  pending_runner_up   = -1;
    bool                     index_pending       = true;
    bool                     emit_anchor_next    = false; // True on 100% full-prompt Radix hit (< 0.5 ms TTFT!)
    std::shared_ptr<const sf::state::SfRecurrentSnapshot> deferred_snapshot;
    sf::SfSlotDraftProposal  cached_draft{};
    int32_t                  last_copy_proposed  = 0;
    sf::spec::DFlashThroughputGate throughput{};
    std::unique_ptr<sf::spec::SuffixAutomaton> suffix;
    int bridge_start = 16;
    double planned_mass = 0;
    bool mtp_contiguous = true;
    bool cpu_draft_only = false;
    bool wide_batch_seen = false;

    void reset() {
        pending_anchor      = -1;
        pending_runner_up   = -1;
        emit_anchor_next    = false;
        index_pending = true;
        deferred_snapshot.reset();
        last_copy_proposed  = 0;
        throughput = {};
        suffix.reset();
        mtp_contiguous = true;
        cpu_draft_only = false;
        wide_batch_seen = false;
        cached_draft.clear();
    }
};

} // namespace

struct sf_engine_t {
    mutable std::mutex                api_mu;
    sf_init_cfg_t                     cfg{};
    uint32_t                          effective_spec_mode = SF_SPEC_NONE;
    std::string                       model_path_str;
    std::string                       draft_path_str;
    std::string                       model_name_str;

    sf::Qwen4Tokenizer                tokenizer;
    std::unordered_set<int32_t>       sam_literals;
    sf::SfRuntime                     runtime;

    sf::state::SfKvPageAllocator      kv_alloc{8192u};
    sf::state::SfRadixPrefixCache     radix_cache{128u};
    sf::spec::TargetLogitRecycler     recycler{8192u};

    std::vector<sf::state::SfSlotState> slots;
    std::vector<PerSlotRuntimeExt>      slot_ext;
    std::unordered_map<uint64_t, int32_t> req_to_slot;
    std::deque<sf_step_token_t>       ready_tokens;

    sf_metrics_t                      metrics{};
    uint64_t                          mtp_proposed_total = 0, mtp_accepted_total = 0;
    uint64_t                          mtp_prefix_resumes = 0, mtp_prefix_fallbacks = 0;

    uint32_t resolve_slot_spec_mode(uint32_t req_override) const noexcept {
        uint32_t m = (req_override != SF_SPEC_DEFAULT) ? req_override : effective_spec_mode;
        if ((m == SF_SPEC_DFLASH2 || m == SF_SPEC_DFLASH2_TREE) && !runtime.has_dflash2()) {
            m = runtime.has_mtp() ? SF_SPEC_MTP : SF_SPEC_NONE;
        }
        if (m == SF_SPEC_MTP && !runtime.has_mtp()) {
            m = runtime.has_dflash2() ? SF_SPEC_DFLASH2_TREE : SF_SPEC_NONE;
        }
        return m;
    }

    // The GPU owns the shared arena until the tail ticket retires. The
    // caller already owns the verified IDs and may stream them meanwhile.
    int32_t tail_slot = -1;
    bool tail_prefill = false;
    bool early_delivery = false;
    std::array<uint16_t, sf::kHiddenSize> tail_mixer{};

    bool retire_tail(bool save_checkpoint = true) {
        if (tail_slot < 0) return true;
        const int32_t sid = std::exchange(tail_slot, -1);
        auto& sl = slots[sid];
        auto& ext = slot_ext[sid];
        double ms = 0;
        std::string error;
        sf::SfSlotDraftProposal proposal;
        if (!runtime.finish_tail(&proposal, &ms, &error)) {
            std::fprintf(stderr, "[superfast] GPU tail failed: %s\n", error.c_str());
            fail_slot(sl);
            return false;
        }
        if (tail_prefill) {
            metrics.total_prefill_gpu_ms += ms;
            if (save_checkpoint) maybe_insert_radix_checkpoint(sl, tail_mixer.data());
            // This timing includes context construction. Do not train the
            // per-step draft price with the combined tail duration.
            if (proposal.valid) ext.cached_draft = std::move(proposal);
        } else {
            metrics.total_draft_gpu_ms += ms;
            if (proposal.valid) {
                ext.throughput.observe_draft(ms);
                ext.cached_draft = std::move(proposal);
            }
        }
        return true;
    }

    void release_slot(int32_t slot_id) {
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots.size()) return;
        auto& sl = slots[static_cast<size_t>(slot_id)];
        if (sl.active) {
            req_to_slot.erase(sl.request_id);
        }
        sl.reset(kv_alloc);
        slot_ext[static_cast<size_t>(slot_id)].reset();
    }

    void maybe_insert_radix_checkpoint(
        const sf::state::SfSlotState& sl,
        const uint16_t* last_x_mixed = nullptr
    ) {
        if (!cfg.enable_radix_cache || (sl.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE) != 0u) return;
        if (sl.committed_len <= 0 || static_cast<size_t>(sl.committed_len) > sl.tokens.size()) return;
        const size_t needed_pages = sf::state::kv_pages_for_tokens(sl.committed_len);
        if (needed_pages == 0 || sl.page_table.size() < needed_pages) return;

        // Keep unfinished prompts in FP32. Rounding a live GDN matrix at
        // every page or chunk changes the logits of later prompt tokens.
        const bool at_turn_boundary = sl.committed_len > sl.prompt_len;
        auto snap = runtime.capture_recurrent_snapshot(
            sl, at_turn_boundary && cfg.gdn_state_bf16_ckpt != 0, last_x_mixed
        );
        if (!snap) return;
        radix_cache.insert_checkpoint(
            sl.cache_salt_hash,
            sl.tokens.data(),
            sl.committed_len,
            sl.page_table.data(),
            needed_pages,
            std::move(snap),
            kv_alloc
        );
    }

    // Stream faults travel in the bounded event queue. Returning a step
    // error would cause callers to discard the events they just drained.
    void fail_slot(sf::state::SfSlotState& sl) {
        const uint64_t rid = sl.request_id;
        release_slot(sl.slot_id);
        ready_tokens.push_back({rid, -1, 1u, SF_FINISH_FAULT, 0u, 0u});
    }

    // Cached, serial and packed prompts all leave an uncommitted anchor.
    // Queue every result before draining the caller's bounded output buffer.
    void emit_prompt_token(sf::state::SfSlotState& sl, const sf::SfPrefillResult& result,
                           bool checkpoint = false) {
        const int32_t token = result.greedy_token;
        const bool valid = valid_token(token);
        const bool stop = !(sl.req_flags & SF_REQ_FLAG_IGNORE_EOS) && sf::is_eos_token(token);
        // Retire outstanding GPU writes before releasing the slot. An
        // invalid readout must never become a reusable prompt checkpoint.
        if (tail_slot == sl.slot_id && (!valid || stop) && !retire_tail(valid)) return;
        if (!valid) {
            fail_slot(sl);
            return;
        }
        if (checkpoint) maybe_insert_radix_checkpoint(sl, result.last_x_mixed_2048.data());
        if (valid_token(result.runner_up_token) && sl.committed_len >= 2) {
            recycler.record(sl.tokens[sl.committed_len - 2], sl.tokens[sl.committed_len - 1],
                            token, result.runner_up_token);
        }
        if (stop) {
            ready_tokens.push_back({sl.request_id, -1, 1u, SF_FINISH_STOP, sf::spec::kDraftTargetRoot, 0u});
            release_slot(sl.slot_id);
            return;
        }
        sl.tokens.push_back(token);
        ++sl.emitted_count;
        ++metrics.emitted_tokens_total;
        slot_ext[sl.slot_id].pending_anchor = token;
        const bool done = sl.emitted_count >= sl.max_tokens;
        ready_tokens.push_back({sl.request_id, token, static_cast<uint8_t>(done),
                                static_cast<uint8_t>(done ? SF_FINISH_LENGTH : SF_FINISH_NONE),
                                sf::spec::kDraftTargetRoot, 0u});
        if (done) release_slot(sl.slot_id);
    }

    // A declined batch leaves the shortest request on the serial path.
    std::optional<sf_status_t> prefill_short_batch(const sf::state::SfSlotState& first) {
        auto remaining = [](const auto& sl) { return sl.prompt_len - sl.prefill_cursor; };
        auto eligible = [&](const auto& sl) {
            // Keep each span in the MPP projection regime and dense decode
            // attention. A prompt split or standalone MTP needs its own pass.
            return sl.active && sl.spec_mode != SF_SPEC_MTP && sl.prompt_len <= 128 &&
                   sl.committed_len == sl.prefill_cursor && sl.prompt_split <= sl.prefill_cursor &&
                   remaining(sl) > 16 && remaining(sl) <= static_cast<int32_t>(cfg.prefill_chunk_size);
        };
        if (!eligible(first) || !runtime.supports_packed_prefill()) return std::nullopt;
        std::vector<sf::state::SfSlotState*> batch;
        for (auto& sl : slots) if (eligible(sl)) batch.push_back(&sl);
        if (batch.size() < 2) return std::nullopt;
        std::sort(batch.begin(), batch.end(), [&](const auto* a, const auto* b) {
            const int32_t x = remaining(*a), y = remaining(*b);
            return x == y ? a->slot_id < b->slot_id : x < y;
        });
        const uint32_t cap = std::min(1024u, runtime.ctx().scratch().max_m);
        uint32_t rows = 0;
        uint64_t pages = 0;
        size_t count = 0;
        for (auto* sl : batch) {
            const auto m = static_cast<uint32_t>(remaining(*sl));
            if (count == 16 || count == runtime.ctx().scratch().max_verify_m || rows + m > cap) break;
            rows += m;
            pages += sl->additional_pages_for_append(sl->prompt_len, kv_alloc);
            ++count;
        }
        if (count < 2) return std::nullopt;
        batch.resize(count);

        // Evict once before collecting CoW sources. After the first page
        // table change we must submit the copies or release the batch.
        radix_cache.reclaim_for_batch(kv_alloc, pages);
        if (kv_alloc.free_pages() < pages) return std::nullopt;
        std::vector<std::pair<int32_t, int32_t>> copies;
        for (auto* sl : batch) {
            if (!sl->ensure_capacity_for_append(sl->prompt_len, kv_alloc, &copies)) {
                for (auto* failed : batch) fail_slot(*failed);
                return SF_OK;
            }
        }
        // Multi-stream decode never consumes hybrid MTP. Only invalidate
        // it after the whole batch has been admitted.
        for (auto* sl : batch) sl->hybrid_mtp_len = -1;
        std::vector<sf::SfPrefillResult> results;
        std::string error;
        if (!runtime.run_prefill_batch(batch, copies, &results, &error) || results.size() != count) {
            std::fprintf(stderr, "[superfast] Packed prefill failed: %s\n", error.c_str());
            for (auto* sl : batch) fail_slot(*sl);
            return SF_OK;
        }
        metrics.prefill_tokens_total += rows;
        for (size_t i = 0; i < count; ++i) {
            auto& sl = *batch[i];
            sl.prefill_cursor = sl.committed_len;
            metrics.total_prefill_gpu_ms += results[i].gpu_ms;
            emit_prompt_token(sl, results[i], /*checkpoint=*/true);
        }
        return SF_OK;
    }

    // Query CPU proposals before scheduling a GPU draft. A short incidental
    // match is too costly to verify, especially if it breaks an in-place batch.
    bool propose_cpu_chain(sf::state::SfSlotState& sl, sf::SfSlotDraftProposal& proposal) const {
        if (!cfg.enable_sam_and_copy ||
            (sl.req_flags & SF_REQ_FLAG_NO_SAM_COPY) || sl.tokens.empty()) return false;
        const auto* tail = sl.tokens.data();
        const size_t n = sl.tokens.size();
        auto chain = sl.copy_drafter.propose_copy(tail, n);
        auto source = sf::spec::kDraftCopy;
        // Keep learned identifier replacement ahead of exact continuation.
        // A matched suffix can carry the next anchor without another draft.
        const auto& ext = slot_ext[sl.slot_id];
        if (ext.suffix && chain.size() < 4u) {
            auto match = ext.suffix->propose(63);
            if (match.order >= 6 && match.tokens.size() >= 4) {
                chain = std::move(match.tokens);
                source = sf::spec::kDraftSam;
            }
        }
        if (chain.size() < 4u) {
            // At least two structural literals reduce false positives on prose.
            size_t literals = 0;
            for (size_t i = n > 6u ? n - 6u : 0u; i < n; ++i)
                literals += sam_literals.contains(tail[i]);
            if (literals < 2u) return false;
            chain = sl.sam_index.extend_chain(tail, n, ext.suffix ? 63 : 23);
            if (chain.size() < 4u) return false;
            source = sf::spec::kDraftSam;
        }
        // User-supplied prediction hints are untrusted token IDs.
        if (std::any_of(chain.begin(), chain.end(), [](int32_t tok) {
                return tok < 0 || tok >= sf::kVocabSize;
            })) return false;
        proposal.clear();
        proposal.primary_chain = std::move(chain);
        proposal.source = source;
        proposal.valid = true;
        return true;
    }

    struct Option {
        int rows = 1;
        bool tree = false, gpu = false;
        double expected = 1, mass = 0;
    };

    std::vector<Option> options(sf::state::SfSlotState& sl, PerSlotRuntimeExt& ext, int budget) {
        using namespace sf::spec;
        std::vector<Option> out(1);
        ext.last_copy_proposed = 0;
        int cap = std::min(budget, sl.max_tokens - sl.emitted_count);
        if (cap <= 1 || (sl.spec_mode == SF_SPEC_NONE && !ext.cpu_draft_only)) return out;
        auto& draft = ext.cached_draft;
        // A first draft can arrive on the prefill ticket. Give the copy
        // engine the same priority as on a synchronous first step.
        if (!draft.valid || sl.spec_mode == SF_SPEC_MTP ||
            (ext.throughput.m5 && sl.emitted_count == 1 && draft.source == kDraftDFlash2))
            propose_cpu_chain(sl, draft);
        if (!draft.valid || draft.primary_chain.empty()) return out;

        auto& chain = draft.primary_chain;
        if (draft.source != kDraftDFlash2) {
            const int n = std::min(cap - 1, int(chain.size()));
            if (draft.source == kDraftMtp || ext.throughput.streams > 2 ||
                (ext.throughput.m5 && (draft.source == kDraftCopy || n >= 16)))
                return {{1 + n, false, false, 1.0 + n}};
            // Exact matches ramp up from eight rows. A longer verified streak
            // is stronger evidence than a fresh SAM skeleton match.
            double reach = 1, expected = 1;
            const bool copy = draft.source == kDraftCopy;
            for (int j = 1; j <= n; ++j) {
                reach *= copy ? (j == 1 ? 0.85 : 0.986) : 0.84;
                expected += reach;
                out.push_back({1 + j, false, false, expected});
            }
            return out;
        }

        if (ext.throughput.m5) cap = std::min(cap, 16);
        const int positions = std::min(cap - 1, int(chain.size()));
        // Bridge an otherwise missed copy from a predicted four-token suffix.
        // Never train on a proposed continuation. All IDs still need verification.
        if (positions >= 7 && cap > 8 && cfg.enable_sam_and_copy && !(sl.req_flags & SF_REQ_FLAG_NO_SAM_COPY)) {
            auto tail = sl.copy_drafter.continuation(chain.data(), 7, std::min(24, cap - 8));
            if (ext.suffix && tail.size() < 4) {
                auto match = ext.suffix->propose_after({chain.data(), 7}, cap - 8);
                if (match.order >= 4) tail = std::move(match.tokens);
            }
            if (tail.size() >= 4 && std::all_of(tail.begin(), tail.end(), [](int t) {
                    return t >= 0 && t < sf::kVocabSize;
                })) {
                chain.resize(7);
                chain.insert(chain.end(), tail.begin(), tail.end());
                ext.bridge_start = 7;
            }
        }
        const double alpha = ext.throughput.alpha();
        double mass = 0, survival = 1;
        for (int i = 0; i < std::min(cap - 1, int(chain.size())); ++i) {
            survival = i < ext.bridge_start ? safe_clamp01(draft.survival_probs[i]) : survival * 0.94;
            mass += survival;
            out.push_back({i + 2, false, true, 1 + std::min(double(i + 1), alpha * mass), mass});
        }
        // The sparse indexer ranks completed blocks along one history. It
        // cannot share a ranking across branches at the sparse boundary.
        if (sl.spec_mode == SF_SPEC_DFLASH2_TREE) {
            // DFlash ranks at most 15 proposal nodes. Only linear
            // continuations can use the rest of the 64-row budget.
            const int tree_cap = std::min(cap, 16);
            if (ext.suffix && ext.throughput.m5)
                ext.suffix->graft(draft.ranked, tree_cap);
            mass = 0;
            bool branched = false;
            for (int i = 0; i < std::min(tree_cap - 1, int(draft.ranked.size())); ++i) {
                if (sl.committed_len + i + 2 > sf::kQsaDenseBypassMaxTokens) break;
                const auto& node = draft.ranked[i];
                branched |= node.parent != i;
                mass += node.mass;
                if (branched) out.push_back({i + 2, true, true, 1 + alpha * mass, mass});
            }
        }
        return out;
    }

    // Jointly enumerate both slots. The model charges the draft once per
    // batch, and uses the combined row count even for a root-only peer.
    std::vector<Option> plan_batch(const std::vector<sf::state::SfSlotState*>& slots, int budget) {
        std::vector<Option> picks;
        std::vector<std::vector<Option>> choices;
        // Three short drafts can jointly exceed the M5 vector path
        // (e.g. 7 + 7 + 7). Keep each proposal within its share of 16 rows
        // so verification retains the target-only reduction order.
        if (slots.size() == 3 && runtime.m5_enabled() &&
            std::all_of(slots.begin(), slots.end(), [](const auto* sl) { return sl->prompt_len <= 64; })) {
            budget = std::min(budget, 16 / 3);
        }
        for (auto* sl : slots) {
            auto& ext = slot_ext[sl->slot_id];
            ext.bridge_start = 16;
            choices.push_back(options(*sl, ext, budget));
            picks.push_back(choices.back().back());
        }
        if (slots.size() > 2) return picks;
        if (slots.size() == 1) choices.push_back({{0, false, false, 0}});
        const auto& first = slot_ext[slots.front()->slot_id];
        const auto& gate = first.throughput;
        const bool paid = gate.m5 && first.cached_draft.valid &&
                          first.cached_draft.source == sf::spec::kDraftDFlash2;
        // Price both short prompts together. Two individually narrow trees
        // can otherwise cross the 16-row M5 reduction boundary (e.g. 9 + 8).
        // Longer contexts and single-stream copy chains keep their own budget.
        const bool short_pair = slots.size() == 2 && runtime.m5_enabled() &&
            slots[0]->prompt_len <= 64 && slots[1]->prompt_len <= 64;
        const int joint_limit = short_pair ? (gate.bf16 ? 12 : 10) : sf::kMaxBatchVerifyRows;
        double best = 0;
        for (const auto& a : choices[0]) for (const auto& b : choices[1]) {
            if (a.rows + b.rows > joint_limit) continue;
            double ms = gate.cost(a.rows + b.rows, a.tree || b.tree);
            // Price the complete M5 step even when discarding a proposal
            // that's already been produced. A root with no draft stays free
            // of that charge. The gate handles whether to draft next time.
            if (paid) ms += gate.draft_cost();
            else if (a.gpu || b.gpu) {
                const auto& payer = a.gpu ? gate : slot_ext[slots[1]->slot_id].throughput;
                ms += 0.45 * payer.draft_cost();
            }
            const double rate = (a.expected + b.expected) / ms;
            if (rate > best) {
                best = rate;
                picks[0] = a;
                if (slots.size() == 2) picks[1] = b;
            }
        }
        return picks;
    }

    void build_spec_tree_for_slot(sf::state::SfSlotState& sl, PerSlotRuntimeExt& ext,
                                  const Option& pick, sf::spec::SpecTreePlan& plan) {
        using namespace sf::spec;
        plan.init_root(ext.pending_anchor, sl.committed_len, sl.ple_hist.prev1, sl.ple_hist.prev2);
        const auto& d = ext.cached_draft;
        if (pick.tree) {
            for (int j = 0; j < pick.rows - 1; ++j)
                plan.add_child(d.ranked[j].parent, d.ranked[j].token, d.ranked[j].source);
        } else {
            for (int j = 0; j < pick.rows - 1; ++j)
                plan.add_child(j, d.primary_chain[j], j >= ext.bridge_start && d.source == kDraftDFlash2
                    ? kDraftCopy : d.source);
            if (d.source == kDraftCopy) ext.last_copy_proposed = pick.rows - 1;
        }
    }
};

// ============================================================================
// C ABI Exports (`include/sf_abi.h`)
// ============================================================================

extern "C" {

sf_status_t sf_engine_create(const sf_init_cfg_t* cfg, sf_engine_t** out_engine) {
    if (!cfg || !out_engine) return SF_ERR_INVALID_ARG;
    *out_engine = nullptr;

    if (cfg->abi_version != SF_ABI_VERSION) return SF_ERR_ABI_MISMATCH;
    if (!cfg->model_path || cfg->model_path[0] == '\0') return SF_ERR_INVALID_ARG;

    auto eng = std::make_unique<sf_engine_t>();
    // Validate explicit requests before tokenizer or pack I/O. Pass the resolved
    // mode through to compilation so later changes to the environment cannot
    // change this engine's backend.
    sf::SfContextConfig ctx_cfg{};
    ctx_cfg.backend_mode = cfg->backend_mode;
    std::string err;
    const auto status = eng->runtime.ctx().select_backend(ctx_cfg, &err);
    if (status != SF_OK) {
        std::fprintf(stderr, "[superfast] %s\n", err.c_str());
        return status;
    }
    eng->cfg = *cfg;
    eng->cfg.backend_mode = ctx_cfg.backend_mode;
    eng->cfg.max_slots = cfg->max_slots
                             ? std::clamp<uint32_t>(cfg->max_slots, 1u, sf::kMaxSlots)
                             : 32u;
    eng->cfg.max_model_len = cfg->max_model_len
                                 ? std::clamp<uint32_t>(cfg->max_model_len, 256u, sf::kMaxModelLen)
                                 : 1048576u;
    eng->cfg.kv_pool_tokens = cfg->kv_pool_tokens
                                  ? cfg->kv_pool_tokens
                                  : default_kv_pool_tokens(eng->cfg.max_model_len);
    eng->cfg.max_radix_checkpoints = (cfg->enable_radix_cache == 0u)
                                         ? 0u
                                         : (cfg->max_radix_checkpoints ? cfg->max_radix_checkpoints : 128u);
    eng->cfg.max_verify_rows_c1 = cfg->max_verify_rows_c1
                                      ? std::clamp<uint32_t>(cfg->max_verify_rows_c1, 1u, sf::kMaxTreeVerifyRows)
                                      : 32u;
    eng->cfg.prefill_chunk_size = cfg->prefill_chunk_size
                                      ? std::clamp<uint32_t>(cfg->prefill_chunk_size, 64u, 16384u)
                                      : default_prefill_chunk_size();

    eng->model_path_str = cfg->model_path;
    eng->draft_path_str = (cfg->draft_model_path && cfg->draft_model_path[0] != '\0')
                              ? std::string(cfg->draft_model_path)
                              : std::string();
    eng->model_name_str = derive_model_display_name(eng->model_path_str);

    // 1. Load zero-dependency C++20 Qwen4 Tokenizer
    // Allow a deterministic tokenizer path when deployments keep multiple packs together.
    const char* tokenizer = cfg->tokenizer_path;
    if (!tokenizer || !*tokenizer) tokenizer = std::getenv("SF_TOKENIZER_PATH");
    const std::string tok_path = tokenizer && *tokenizer ? tokenizer : eng->model_path_str;
    if (!eng->tokenizer.load(tok_path, &err)) {
        std::fprintf(stderr, "[superfast] Tokenizer load failed (%s): %s\n", tok_path.c_str(), err.c_str());
        return SF_ERR_IO_OR_PACK;
    }
    eng->sam_literals = build_sam_fixed_literals(eng->tokenizer);

    // 2. Initialize Metal 4.1 Context + Zero-Copy `.sfpack` Weights + Runtime Pipelines
    ctx_cfg.max_slots          = eng->cfg.max_slots;
    ctx_cfg.max_model_len      = eng->cfg.max_model_len;
    ctx_cfg.kv_pool_tokens     = eng->cfg.kv_pool_tokens;
    ctx_cfg.prefill_chunk_size = eng->cfg.prefill_chunk_size;
    ctx_cfg.max_batch_verify_m = sf::kMaxBatchVerifyRows;
    if (cfg->binary_archive_path) ctx_cfg.binary_archive_path = cfg->binary_archive_path;

    if (!eng->runtime.init(
            ctx_cfg,
            eng->model_path_str,
            eng->draft_path_str,
            eng->cfg.quantize_drafter_q4 != 0u,
            &err)) {
        std::fprintf(stderr, "[superfast] Runtime init failed: %s\n", err.c_str());
        if (err.find("Metal") != std::string::npos || err.find("MSL") != std::string::npos ||
            err.find("PSO") != std::string::npos) {
            return SF_ERR_METAL_INIT;
        }
        if (err.find("memory") != std::string::npos) {
            return SF_ERR_OUT_OF_MEMORY;
        }
        return SF_ERR_IO_OR_PACK;
    }

    eng->runtime.init_draft_vocab(eng->tokenizer);
    if (!cfg->max_verify_rows_c1 && eng->runtime.m5_enabled())
        eng->cfg.max_verify_rows_c1 = sf::kMaxTreeVerifyRows;

    // 3. Resolve effective speculative mode based on loaded model heads
    uint32_t req_spec = cfg->spec_mode;
    if (req_spec == SF_SPEC_DEFAULT) {
        if (eng->runtime.has_dflash2())     req_spec = SF_SPEC_DFLASH2_TREE;
        else if (eng->runtime.has_mtp())    req_spec = SF_SPEC_MTP;
        else                                req_spec = SF_SPEC_NONE;
    } else if ((req_spec == SF_SPEC_DFLASH2 || req_spec == SF_SPEC_DFLASH2_TREE) && !eng->runtime.has_dflash2()) {
        req_spec = eng->runtime.has_mtp() ? SF_SPEC_MTP : SF_SPEC_NONE;
    } else if (req_spec == SF_SPEC_MTP && !eng->runtime.has_mtp()) {
        req_spec = eng->runtime.has_dflash2() ? SF_SPEC_DFLASH2_TREE : SF_SPEC_NONE;
    }
    eng->effective_spec_mode = req_spec;

    // 4. Initialize Paged KV Allocator, Radix Prefix Cache, and Live Slots
    const uint32_t total_pages = eng->runtime.ctx().state_buffers().layout.total_kv_pages;
    eng->kv_alloc.init(total_pages);
    eng->radix_cache = sf::state::SfRadixPrefixCache(eng->cfg.max_radix_checkpoints);

    eng->slots.resize(eng->cfg.max_slots);
    eng->slot_ext.resize(eng->cfg.max_slots);
    for (uint32_t i = 0; i < eng->cfg.max_slots; ++i) {
        eng->slots[i].slot_id = static_cast<int32_t>(i);
        eng->slots[i].sam_index.set_fixed_literals(eng->sam_literals);
        eng->runtime.ctx().zero_slot_recurrent_state(static_cast<int32_t>(i));
    }

    eng->metrics.kv_total_pages = total_pages;

    eng->early_delivery = eng->runtime.m5_enabled() && !std::getenv("SF_SYNC_TAIL");
    *out_engine = eng.release();
    return SF_OK;
}

void sf_engine_destroy(sf_engine_t* engine) {
    if (!engine) return;
    delete engine;
}

sf_status_t sf_engine_info(const sf_engine_t* engine, sf_engine_info_t* out_info) {
    if (!engine || !out_info) return SF_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->api_mu);
    std::memset(out_info, 0, sizeof(*out_info));

    out_info->abi_version      = SF_ABI_VERSION;
    out_info->vocab_size       = static_cast<uint32_t>(sf::kVocabSize);
    out_info->max_slots        = engine->cfg.max_slots;
    out_info->max_model_len    = engine->cfg.max_model_len;
    out_info->kv_pool_tokens   = engine->kv_alloc.total_pages() * sf::kKvPageTokens;
    out_info->active_spec_mode = engine->effective_spec_mode;

    uint64_t caps = 0ULL;
    if (engine->runtime.is_quant_affine())        caps |= SF_CAP_QUANT_AFFINE;
    if (engine->runtime.is_full_bf16())           caps |= SF_CAP_BF16_NATIVE;
    if (engine->runtime.has_dflash2())            caps |= SF_CAP_DFLASH2;
    if (engine->runtime.has_mtp())                caps |= SF_CAP_MTP;
    if (engine->cfg.enable_sam_and_copy != 0u)    caps |= (SF_CAP_SKELETON_SAM | SF_CAP_COPY_DRAFTER);
    if (engine->cfg.enable_radix_cache != 0u)     caps |= SF_CAP_RADIX_CACHE;
    if (engine->runtime.has_g15d_swizzle())       caps |= SF_CAP_G15D_REG_DIRECT;
    if (engine->runtime.m5_enabled())             caps |= SF_CAP_DIRECT_M5;
    out_info->capabilities = caps;

    out_info->model_bytes_mapped = engine->runtime.target_bytes_mapped();
    out_info->draft_bytes_mapped = engine->runtime.draft_bytes_mapped();

    std::snprintf(out_info->engine_name, sizeof(out_info->engine_name), "%s", "superfast-metal4-v1.0");
    std::snprintf(out_info->model_name,  sizeof(out_info->model_name),  "%s", engine->model_name_str.c_str());
    return SF_OK;
}

sf_status_t sf_engine_metrics(const sf_engine_t* engine, sf_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return SF_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->api_mu);
    *out_metrics = engine->metrics;
    out_metrics->active_slots       = static_cast<uint32_t>(engine->req_to_slot.size());
    out_metrics->kv_used_pages      = engine->kv_alloc.used_pages();
    out_metrics->kv_total_pages     = engine->kv_alloc.total_pages();
    out_metrics->radix_cached_nodes = engine->radix_cache.size();
    return SF_OK;
}

sf_status_t sf_engine_runtime_metrics(const sf_engine_t* engine, sf_runtime_metrics_t* out_metrics) {
    if (!engine || !out_metrics) return SF_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->api_mu);
    const auto& s = engine->runtime.stats();
    *out_metrics = {
        .ll12_direct_dispatches = s.ll12_direct_dispatches,
        .ll12_group_dispatches = s.ll12_group_dispatches,
        .ll12_tiled_dispatches = s.ll12_tiled_dispatches,
        .bf16_fallback_dispatches = s.bf16_fallback_dispatches,
        .ple_host_gather_us = s.ple_host_gather_us,
        .ple_wait_before_commit_us = s.ple_wait_before_commit_us,
        .ple_rows = s.ple_rows,
        .ll12_resident_bytes = s.ll12_resident_bytes,
        .metal_allocated_bytes = s.metal_allocated_bytes,
        .metal_current_allocated_bytes = engine->runtime.ctx().device().currentAllocatedSize,
        .kv_pool_bytes = s.kv_pool_bytes,
        .scratch_bytes = s.scratch_bytes,
        .mtp_proposed_total = engine->mtp_proposed_total,
        .mtp_accepted_total = engine->mtp_accepted_total,
        .mtp_prefix_resumes = engine->mtp_prefix_resumes,
        .mtp_prefix_fallbacks = engine->mtp_prefix_fallbacks,
        .max_verify_slots = s.max_verify_slots,
        .max_verify_rows = s.max_verify_rows,
        .ple_prefetched_rows = s.ple_prefetched_rows,
        .ll12_routed_bytes = s.ll12_routed_bytes,
    };
    return SF_OK;
}

sf_status_t sf_engine_reset_cache(sf_engine_t* engine) {
    if (!engine) return SF_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->api_mu);
    if (!engine->retire_tail()) return SF_ERR_NUMERICAL_FAULT;
    engine->radix_cache.clear(engine->kv_alloc);
    engine->recycler = sf::spec::TargetLogitRecycler(8192u);
    return SF_OK;
}

static sf_status_t tokenize_segment(
    bool allow_special,
    const sf_engine_t* engine,
    const char* text,
    size_t text_bytes,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
) {
    if (!engine || !out_len) return SF_ERR_INVALID_ARG;
    if (text_bytes > 0 && !text) return SF_ERR_INVALID_ARG;

    if (text_bytes == 0) {
        *out_len = 0;
        return SF_OK;
    }

    std::vector<int32_t> ids = engine->tokenizer.encode(std::string_view(text, text_bytes), allow_special);
    *out_len = ids.size();
    if (out_tokens && max_out > 0 && !ids.empty()) {
        const size_t n = std::min(max_out, ids.size());
        std::memcpy(out_tokens, ids.data(), n * sizeof(int32_t));
    }
    return SF_OK;
}

sf_status_t sf_engine_tokenize(
    const sf_engine_t* engine,
    const char* text,
    size_t text_bytes,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
) {
    return tokenize_segment(true, engine, text, text_bytes, out_tokens, max_out, out_len);
}

sf_status_t sf_engine_tokenize_ordinary(
    const sf_engine_t* engine,
    const char* text,
    size_t text_bytes,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
) {
    return tokenize_segment(false, engine, text, text_bytes, out_tokens, max_out, out_len);
}

sf_status_t sf_engine_encode_chat(
    const sf_engine_t* engine,
    const sf_chat_msg_t* messages,
    size_t num_messages,
    int enable_thinking,
    int32_t* out_tokens,
    size_t max_out,
    size_t* out_len
) {
    if (!engine || !out_len) return SF_ERR_INVALID_ARG;
    if (num_messages > 0 && !messages) return SF_ERR_INVALID_ARG;

    std::vector<sf::ChatMessage> chat_msgs;
    chat_msgs.reserve(num_messages);
    for (size_t i = 0; i < num_messages; ++i) {
        if (!messages[i].role || !messages[i].content) return SF_ERR_INVALID_ARG;
        chat_msgs.push_back(sf::ChatMessage{
            std::string_view(messages[i].role),
            std::string_view(messages[i].content),
            std::string_view{}
        });
    }

    std::vector<int32_t> ids = engine->tokenizer.encode_chat(
        std::span<const sf::ChatMessage>(chat_msgs.data(), chat_msgs.size()),
        /*enable_thinking=*/(enable_thinking != 0),
        /*add_generation_prompt=*/true
    );
    *out_len = ids.size();
    if (out_tokens && max_out > 0 && !ids.empty()) {
        const size_t n = std::min(max_out, ids.size());
        std::memcpy(out_tokens, ids.data(), n * sizeof(int32_t));
    }
    return SF_OK;
}

sf_status_t sf_engine_detokenize(
    const sf_engine_t* engine,
    const int32_t* tokens,
    size_t num_tokens,
    char* out_utf8,
    size_t max_bytes,
    size_t* out_bytes
) {
    if (!engine || !out_bytes) return SF_ERR_INVALID_ARG;
    if (num_tokens > 0 && !tokens) return SF_ERR_INVALID_ARG;

    if (num_tokens == 0) {
        *out_bytes = 0;
        if (out_utf8 && max_bytes > 0) out_utf8[0] = '\0';
        return SF_OK;
    }

    std::string decoded = engine->tokenizer.decode(
        std::span<const int32_t>(tokens, num_tokens),
        /*skip_special_tokens=*/false
    );
    *out_bytes = decoded.size();
    if (out_utf8 && max_bytes > 0) {
        const size_t n = std::min(max_bytes, decoded.size());
        if (n > 0) std::memcpy(out_utf8, decoded.data(), n);
        if (n < max_bytes) out_utf8[n] = '\0';
    }
    return SF_OK;
}

sf_status_t sf_engine_submit(
    sf_engine_t* engine,
    const sf_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    uint32_t* out_cached_tokens
) {
    if (!engine || !params || !prompt_tokens || prompt_len == 0) return SF_ERR_INVALID_ARG;
    if (params->max_tokens <= 0 || !std::isfinite(params->temperature)) return SF_ERR_INVALID_ARG;
    if (out_cached_tokens) *out_cached_tokens = 0u;

    std::lock_guard<std::mutex> lock(engine->api_mu);
    // A deferred failure belongs to the prior request. Its terminal event
    // is consumed by step and must not fail a new, unrelated admission.
    engine->retire_tail();

    if (engine->req_to_slot.find(params->request_id) != engine->req_to_slot.end()) {
        return SF_ERR_INVALID_ARG;
    }
    if (prompt_len >= engine->cfg.max_model_len - sf::kKvPageTokens) {
        return SF_ERR_INVALID_ARG;
    }
    const int32_t max_gen_tokens = static_cast<int32_t>(
        engine->cfg.max_model_len - prompt_len - sf::kKvPageTokens
    );
    const int32_t clamped_max_tokens = std::min<int32_t>(params->max_tokens, max_gen_tokens);

    // Validate token IDs in [0, kVocabSize)
    for (size_t i = 0; i < prompt_len; ++i) {
        if (!valid_token(prompt_tokens[i])) {
            return SF_ERR_INVALID_ARG;
        }
    }

    // Find a free slot
    int32_t slot_id = -1;
    for (size_t i = 0; i < engine->slots.size(); ++i) {
        if (!engine->slots[i].active) {
            slot_id = static_cast<int32_t>(i);
            break;
        }
    }
    if (slot_id < 0) {
        return SF_ERR_ADMISSION_FULL;
    }

    // The HTTP wait queue retries ADMISSION_FULL. Reject permanently oversized
    // requests separately so they cannot block subsequent arrivals forever.
    const uint32_t request_tokens = uint32_t(prompt_len) + uint32_t(clamped_max_tokens);
    const uint32_t total_pages = engine->kv_alloc.total_pages();
    if (sf::state::kv_pages_for_tokens(request_tokens) > total_pages) return SF_ERR_OUT_OF_MEMORY;
    const bool use_cache = engine->cfg.enable_radix_cache && !(params->flags & SF_REQ_FLAG_NO_PREFIX_CACHE);
    sf::state::SfRadixPrefixCache::MatchResult hit;
    if (use_cache) {
        hit = engine->radix_cache.lookup_longest(params->cache_salt_hash, prompt_tokens, int32_t(prompt_len));
        if (hit.matched_tokens == int32_t(prompt_len) &&
            (!hit.snapshot || hit.snapshot->last_x_mixed_2048.size() != sf::kHiddenSize)) {
            hit = engine->radix_cache.lookup_longest(params->cache_salt_hash, prompt_tokens, int32_t(prompt_len) - 1);
        }
        // A malformed checkpoint cannot earn shared-page admission credit.
        if (hit.matched_tokens > 0 && (!hit.snapshot || hit.snapshot->seq_len != hit.matched_tokens ||
            !engine->runtime.valid_recurrent_snapshot(*hit.snapshot))) hit = {};
    }
    if (!sf::state::kv_can_admit(total_pages, engine->slots, request_tokens,
                                 hit.matched_tokens, hit.shared_pages)) {
        return SF_ERR_ADMISSION_FULL;
    }

    auto& sl  = engine->slots[static_cast<size_t>(slot_id)];
    auto& ext = engine->slot_ext[static_cast<size_t>(slot_id)];
    sl.reset(engine->kv_alloc);
    ext.reset();

    sl.active                   = true;
    sl.request_id               = params->request_id;
    sl.cache_salt_hash          = params->cache_salt_hash;
    sl.prompt_len               = static_cast<int32_t>(prompt_len);
    sl.max_tokens               = clamped_max_tokens;
    sl.req_flags                = params->flags;
    sl.spec_mode                = engine->resolve_slot_spec_mode(params->spec_mode_override);
    sl.sample_params.seed       = params->seed;
    sl.sample_params.temperature = params->temperature > 1e-5f ? params->temperature : 0.0f;
    sl.sample_params.top_p      = (params->top_p > 0.0f && params->top_p <= 1.0f) ? params->top_p : 1.0f;
    sl.sample_params.top_k      = params->top_k;
    sl.tokens.assign(prompt_tokens, prompt_tokens + prompt_len);
    sl.prompt_split = prompt_boundary(engine->tokenizer, prompt_tokens, sl.prompt_len,
                                      engine->runtime.m5_enabled());
    // Long M5 DFlash prompts spend more on maintaining the extra MTP KV
    // than they save during decoding. Standalone MTP always primes its KV.
    const bool hybrid = engine->runtime.is_full_bf16()
        ? (!engine->runtime.m5_enabled() || prompt_len < 2048)
        : (engine->runtime.has_companion() && prompt_len < 512);
    if (sl.spec_mode == SF_SPEC_MTP ||
        (hybrid &&
         engine->runtime.has_mtp() &&
         (sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE) &&
         std::getenv("SF_DISABLE_MTP_HYBRID") == nullptr)) {
        sl.hybrid_mtp_len = 0;
    }

    // Prediction hints are borrowed only during submit. The owned prompt
    // can be indexed after first-token emission, including on a full hit.
    const bool allow_sam_copy = (engine->cfg.enable_sam_and_copy != 0u) &&
                                ((params->flags & SF_REQ_FLAG_NO_SAM_COPY) == 0u) &&
                                (sl.spec_mode != SF_SPEC_NONE);
    if (allow_sam_copy) {
        if (params->prediction_tokens && params->prediction_len > 0) {
            sl.copy_drafter.add_source_tokens(params->prediction_tokens, params->prediction_len);
            sl.sam_index.append_tokens(params->prediction_tokens, params->prediction_len);
        }
    }

    // Exact prompt hits retain the distribution-independent final mixer.
    // A mid-document or end-of-generation checkpoint has no prompt readout.
    uint32_t cached_toks = 0u;
    bool restored_from_cache = false;
    if (use_cache) {
        if (hit.matched_tokens > 0 && hit.snapshot) {
            // A complete MTP checkpoint has rows [0, L-2] and H[L-1].
            // The suffix's first token (or re-sampled anchor) supplies the
            // remaining input. Both paths acquire a writable tail first.
            if (sl.spec_mode == SF_SPEC_MTP) {
                if (hit.snapshot->can_resume_mtp(hit.matched_tokens)) {
                    ++engine->mtp_prefix_resumes;
                } else {
                    ++engine->mtp_prefix_fallbacks;
                    sl.hybrid_mtp_len = -1;
                    ext.mtp_contiguous = false;
                    ext.cpu_draft_only = true;
                    sl.spec_mode = SF_SPEC_NONE;
                }
            }
            // The target state remains usable across request modes. A prior
            // non-DFlash generation may have stopped maintaining draft KV.
            if ((sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE) &&
                hit.snapshot->ctx_len != hit.matched_tokens &&
                sl.prompt_len - hit.matched_tokens < sf::kDFlashMaxContextRing) {
                ext.cpu_draft_only = true;
            }
            sl.page_table = hit.shared_pages;
            for (int32_t pid : sl.page_table) {
                engine->kv_alloc.retain_page(pid);
            }
            sl.committed_len  = hit.matched_tokens;
            sl.prefill_cursor = hit.matched_tokens;
            restored_from_cache = true;

            if (hit.matched_tokens == sl.prompt_len) {
                ext.deferred_snapshot = hit.snapshot;
                ext.emit_anchor_next = true;
            } else {
                if (!engine->runtime.restore_recurrent_snapshot(sl, hit.snapshot)) {
                    engine->release_slot(slot_id);
                    return SF_ERR_NUMERICAL_FAULT;
                }
                engine->runtime.ctx().sync_slot_page_table(slot_id, sl.page_table.data(), sl.page_table.size());
            }

            cached_toks = static_cast<uint32_t>(hit.matched_tokens);
            engine->metrics.radix_cache_hits += 1ULL;
            engine->metrics.cached_prefix_tokens_total += cached_toks;
        } else {
            engine->metrics.radix_cache_misses += 1ULL;
        }
    }

    if (!restored_from_cache) {
        engine->runtime.ctx().zero_slot_recurrent_state(slot_id);
    }

    if (engine->runtime.m5_enabled()) engine->runtime.prefetch_prompt(sl);
    if (out_cached_tokens) *out_cached_tokens = cached_toks;
    engine->req_to_slot[sl.request_id] = slot_id;
    return SF_OK;
}

static sf_status_t cancel_request(sf_engine_t* engine, uint64_t request_id, bool notify) {
    if (!engine) return SF_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->api_mu);
    engine->retire_tail();
    auto it = engine->req_to_slot.find(request_id);
    if (it == engine->req_to_slot.end()) return SF_ERR_NOT_FOUND;

    const int32_t slot_id = it->second;
    engine->release_slot(slot_id);
    std::erase_if(engine->ready_tokens, [=](const sf_step_token_t& t) { return t.request_id == request_id; });
    if (notify) engine->ready_tokens.push_back(sf_step_token_t{
        request_id,
        -1,
        1u,
        SF_FINISH_CANCELLED,
        0u,
        0u
    });
    return SF_OK;
}

sf_status_t sf_engine_cancel(sf_engine_t* engine, uint64_t request_id) {
    return cancel_request(engine, request_id, true);
}

sf_status_t sf_engine_abort_all(sf_engine_t* engine) {
    if (!engine) return SF_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lock(engine->api_mu);
    const bool ok = engine->retire_tail();
    std::vector<int32_t> active_ids;
    for (const auto& kv : engine->req_to_slot) active_ids.push_back(kv.second);
    for (int32_t sid : active_ids) {
        engine->release_slot(sid);
    }
    engine->ready_tokens.clear();
    return ok ? SF_OK : SF_ERR_NUMERICAL_FAULT;
}

sf_status_t sf_engine_step(
    sf_engine_t* engine,
    sf_step_token_t* out_tokens,
    size_t max_out_tokens,
    size_t* out_count
) {
    if (!engine || !out_count) return SF_ERR_INVALID_ARG;
    if (max_out_tokens == 0 || !out_tokens) return SF_ERR_INVALID_ARG;
    *out_count = 0;

    std::lock_guard<std::mutex> lock(engine->api_mu);
    engine->retire_tail(); // queues SF_FINISH_FAULT for the affected stream on failure

    auto flush_ready = [&]() {
        size_t n = 0;
        while (n < max_out_tokens && !engine->ready_tokens.empty()) {
            out_tokens[n++] = engine->ready_tokens.front();
            engine->ready_tokens.pop_front();
        }
        *out_count = n;
    };

    // 0. Drain any buffered multi-token step burst first
    if (!engine->ready_tokens.empty()) {
        flush_ready();
        return SF_OK;
    }

    if (engine->req_to_slot.empty()) {
        return SF_OK;
    }

    engine->metrics.steps_total += 1ULL;

    // Re-sample complete prompt hits before expanding recurrent state.
    for (auto& sl : engine->slots) {
        if (!sl.active) continue;
        auto& ext = engine->slot_ext[static_cast<size_t>(sl.slot_id)];
        if (ext.emit_anchor_next) {
            ext.emit_anchor_next  = false;
            sf::SfPrefillResult pres{};
            std::string err;
            if (!ext.deferred_snapshot || !engine->runtime.sample_cached_prompt(
                    *ext.deferred_snapshot, sl.sample_params, pres, &err)) {
                std::fprintf(stderr, "[superfast] Cached readout failed: %s\n", err.c_str());
                engine->fail_slot(sl);
            } else {
                engine->metrics.total_prefill_gpu_ms += pres.gpu_ms;
                engine->emit_prompt_token(sl, pres);
            }
            flush_ready();
            return SF_OK;
        }
    }

    // Materialize any deferred recurrent snapshot before running Step #2 GPU decode!
    for (auto& sl : engine->slots) {
        if (!sl.active) continue;
        auto& ext = engine->slot_ext[static_cast<size_t>(sl.slot_id)];
        if (sl.emitted_count == 1 && engine->cfg.enable_sam_and_copy &&
            !(sl.req_flags & SF_REQ_FLAG_NO_SAM_COPY) &&
            (sl.spec_mode != SF_SPEC_NONE || ext.cpu_draft_only) && ext.index_pending) {
            sl.copy_drafter.add_source_tokens(sl.tokens.data(), sl.tokens.size());
            sl.sam_index.append_tokens(sl.tokens.data(), sl.tokens.size());
            if (engine->runtime.m5_enabled() && !std::getenv("SF_DISABLE_DRAFT_SUFFIX")) {
                ext.suffix = std::make_unique<sf::spec::SuffixAutomaton>();
                ext.suffix->append(sl.tokens);
            }
            ext.index_pending = false;
        }
        if (ext.deferred_snapshot) {
            if (!engine->runtime.restore_recurrent_snapshot(sl, ext.deferred_snapshot)) {
                engine->fail_slot(sl);
                flush_ready();
                return SF_OK;
            }
            engine->runtime.ctx().sync_slot_page_table(sl.slot_id, sl.page_table.data(), sl.page_table.size());
            ext.deferred_snapshot.reset();
        }
    }

    // 1. Check if any active slots still need prefill (`prefill_cursor < prompt_len`).
    //    Shortest-Remaining-Prefill-First (`SRPF`) via exact `sf_qsa_attn_prefill` + `sf_gdn_prefill_chunk`!
    int32_t prefill_slot_id  = -1;
    int32_t best_rem_prefill = std::numeric_limits<int32_t>::max();
    for (auto& sl : engine->slots) {
        if (!sl.active) continue;
        if (sl.prefill_cursor < sl.prompt_len) {
            const int32_t rem = sl.prompt_len - sl.prefill_cursor;
            if (rem < best_rem_prefill) {
                best_rem_prefill = rem;
                prefill_slot_id  = sl.slot_id;
            }
        }
    }

    if (prefill_slot_id >= 0) {
        auto& sl  = engine->slots[static_cast<size_t>(prefill_slot_id)];
        if (engine->runtime.m5_enabled() && engine->req_to_slot.size() > 1u) {
            if (auto status = engine->prefill_short_batch(sl)) {
                flush_ready();
                return *status;
            }
        }

        const int32_t rem_total   = sl.prompt_len - sl.prefill_cursor;
        const int32_t max_chunk   = static_cast<int32_t>(engine->cfg.prefill_chunk_size);
        int32_t       chunk_len   = std::min(rem_total, max_chunk);

        // Use the same tail shape with and without caching. This keeps the
        // projection and attention reduction order independent of cache policy.
        const bool want_ckpt = engine->cfg.enable_radix_cache &&
                               !(sl.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE);
        if (sl.prompt_split > sl.prefill_cursor)
            chunk_len = std::min(chunk_len, sl.prompt_split - sl.prefill_cursor);

        const bool is_final_chunk = (sl.prefill_cursor + chunk_len == sl.prompt_len);
        std::vector<std::pair<int32_t, int32_t>> cow_copies;
        engine->radix_cache.reclaim_for_batch(engine->kv_alloc, sl.additional_pages_for_append(
            sl.prefill_cursor + chunk_len, engine->kv_alloc, sl.hybrid_mtp_len >= 0));
        if (!sl.ensure_capacity_for_append(sl.prefill_cursor + chunk_len, engine->kv_alloc, &cow_copies,
                                           sl.hybrid_mtp_len >= 0)) {
            engine->fail_slot(sl);
            flush_ready();
            return SF_OK;
        }

        const bool need_full_logits = is_final_chunk && (sl.sample_params.temperature > 0.0f);
        sf::SfPrefillResult pres{};
        std::string err;
        if (!engine->runtime.run_prefill_chunk(
                sl,
                sl.tokens.data() + sl.prefill_cursor,
                chunk_len,
                cow_copies,
                /*compute_last_logits=*/is_final_chunk,
                need_full_logits,
                &pres,
                &err, engine->early_delivery && sl.max_tokens > 1,
                engine->req_to_slot.size() == 1 && engine->cfg.max_verify_rows_c1 > 1 &&
                    sl.max_tokens > 2 && !engine->slot_ext[prefill_slot_id].cpu_draft_only)) {
            std::fprintf(stderr, "[superfast] Prefill chunk error on req %llu: %s\n",
                         static_cast<unsigned long long>(sl.request_id), err.c_str());
            engine->fail_slot(sl);
            flush_ready();
            return SF_OK;
        }

        sl.prefill_cursor = sl.committed_len;
        engine->metrics.prefill_tokens_total += static_cast<uint64_t>(chunk_len);
        engine->metrics.total_prefill_gpu_ms += pres.gpu_ms;

        const bool deferred = engine->runtime.has_tail();
        if (deferred) {
            engine->tail_slot = prefill_slot_id;
            engine->tail_prefill = true;
            engine->tail_mixer = pres.last_x_mixed_2048;
        }

        if (is_final_chunk) {
            engine->emit_prompt_token(sl, pres, want_ckpt && !deferred);
            flush_ready();
        } else if (want_ckpt && !deferred && (sl.committed_len == sl.prompt_split ||
                                             (sl.committed_len % sf::kKvPageTokens) == 0)) {
            engine->maybe_insert_radix_checkpoint(sl);
        }

        return SF_OK;
    }

    // ========================================================================
    // 2. Continuous-Batch Decode & Multi-Tier Speculative Tree Verification
    // ========================================================================
    std::vector<sf::state::SfSlotState*> decode_slots;
    decode_slots.reserve(engine->req_to_slot.size());
    for (auto& sl : engine->slots) {
        if (sl.active && sl.prefill_cursor >= sl.prompt_len) {
            decode_slots.push_back(&sl);
        }
    }
    if (decode_slots.empty()) return SF_OK;

    // 2a. At C >= 4, spend the row budget only on strong CPU proposals.
    // A change in occupancy invalidates the previous single-row timing.
    const bool use_gpu_drafter = decode_slots.size() < 4u;
    const bool is_c1 = decode_slots.size() == 1u;
    const int32_t budget = is_c1 ? static_cast<int32_t>(engine->cfg.max_verify_rows_c1)
                            : decode_slots.size() == 2 ? 20
                                 : std::min<int32_t>(8, 256 / static_cast<int32_t>(decode_slots.size()));
    std::vector<sf::SfSlotCommitTask> initial;
    for (auto* sl : decode_slots) {
        auto& ext = engine->slot_ext[static_cast<size_t>(sl->slot_id)];
        ext.throughput.begin_batch(static_cast<uint32_t>(decode_slots.size()), engine->runtime.is_full_bf16(),
                                   engine->runtime.has_ll12_verify(), engine->runtime.m5_enabled());
        // Never resume a history with a gap after a multi-stream interval.
        if (!is_c1 && sl->spec_mode != SF_SPEC_MTP) sl->hybrid_mtp_len = -1;
        if (!use_gpu_drafter) {
            ext.wide_batch_seen = true;
            ext.cached_draft.clear();
            // Once GPU MTP is skipped, its separate KV history has a gap.
            // CPU chains can still be verified against the complete target.
            ext.mtp_contiguous = false;
            sl->hybrid_mtp_len = -1;
            if (sl->spec_mode == SF_SPEC_DFLASH2 || sl->spec_mode == SF_SPEC_DFLASH2_TREE)
                ext.cpu_draft_only = true;
        } else if (sl->spec_mode == SF_SPEC_MTP && ext.mtp_contiguous &&
                   !ext.cached_draft.valid && sl->max_tokens - sl->emitted_count > 1 && budget > 1) {
            if (sl->hybrid_mtp_len == sl->committed_len - 1 && sl->last_h8192.size() == sf::kHcHiddenSize) {
                auto& ct = initial.emplace_back();
                ct.slot = sl;
                ct.next_anchor = ext.pending_anchor;
                ct.multi_stream = !is_c1;
                ct.already_committed_in_verify = true;
                ct.run_drafter = true;
                ct.draft_mode = SF_SPEC_MTP;
            } else {
                ext.mtp_contiguous = false;
                ext.cpu_draft_only = true;
                sl->hybrid_mtp_len = -1;
            }
        }
        // The first anchor already has a complete context from prefill or
        // a restored checkpoint. Batch these proposals across new requests.
        if (sl->emitted_count == 1 && budget > 1 && sl->max_tokens > 2 &&
            (sl->spec_mode == SF_SPEC_DFLASH2 || sl->spec_mode == SF_SPEC_DFLASH2_TREE) &&
            !ext.cpu_draft_only && ext.throughput.should_draft() && !ext.cached_draft.valid &&
            !engine->propose_cpu_chain(*sl, ext.cached_draft)) {
            auto& ct = initial.emplace_back();
            ct.slot = sl;
            ct.next_anchor = ext.pending_anchor;
            ct.multi_stream = !is_c1;
            ct.already_committed_in_verify = true;
            ct.run_drafter = true;
            ct.draft_mode = sl->spec_mode;
        }
        // Skip the five tap projections and context KV appends in verify
        // and commit. Stay CPU-only if occupancy subsequently shrinks,
        // because the draft context now has a gap. Target KV stays intact.
        if (ext.cpu_draft_only) sl->spec_mode = SF_SPEC_NONE;
    }

    using StepClock = std::chrono::steady_clock;
    if (!initial.empty()) {
        // An MTP anchor writes position L-1 even at a full page boundary.
        // Reclaim before collecting blits so their sources stay live.
        uint64_t anchor_pages = 0;
        for (const auto& ct : initial) {
            const auto& sl = *ct.slot;
            if (sl.hybrid_mtp_len >= 0)
                anchor_pages += sl.additional_pages_for_append(sl.committed_len, engine->kv_alloc, true);
        }
        engine->radix_cache.reclaim_for_batch(engine->kv_alloc, anchor_pages);
        for (auto& ct : initial) {
            auto& sl = *ct.slot;
            if (sl.hybrid_mtp_len >= 0 &&
                !sl.ensure_capacity_for_append(sl.committed_len, engine->kv_alloc, &ct.anchor_cow, true)) {
                sl.hybrid_mtp_len = -1;
                if (ct.draft_mode == SF_SPEC_MTP) {
                    ct.run_drafter = false;
                    engine->slot_ext[sl.slot_id].mtp_contiguous = false;
                }
            }
        }
        double ms = 0;
        std::string error;
        std::vector<sf::SfSlotDraftProposal> drafts;
        if (!engine->runtime.commit_and_draft_batch(initial, &drafts, &ms, &error)) {
            std::fprintf(stderr, "[superfast] Initial draft error: %s\n", error.c_str());
            for (const auto& ct : initial) engine->fail_slot(*ct.slot);
            flush_ready();
            return SF_OK;
        }
        engine->metrics.total_draft_gpu_ms += ms;
        for (size_t i = 0; i < initial.size(); ++i) {
            auto& ext = engine->slot_ext[initial[i].slot->slot_id];
            if (ext.throughput.m5 && drafts[i].source == sf::spec::kDraftDFlash2)
                ext.throughput.observe_draft(ms);
            ext.cached_draft = std::move(drafts[i]);
        }
    }
    const auto picks = engine->plan_batch(decode_slots, budget);
    uint64_t verify_pages = 0;
    for (size_t i = 0; i < decode_slots.size(); ++i) {
        const auto& sl = *decode_slots[i];
        verify_pages += sl.additional_pages_for_append(sl.committed_len + picks[i].rows, engine->kv_alloc);
    }
    engine->radix_cache.reclaim_for_batch(engine->kv_alloc, verify_pages);
    const bool tree_batch = std::any_of(picks.begin(), picks.end(), [](auto p) { return p.tree; });
    size_t pick_idx = 0;
    const auto verify_start = StepClock::now();
    // 2b. Build `SpecTreePlan` for each active slot & ensure physical QSA KV page capacity
    std::vector<sf::SfSlotVerifyTask> tasks;
    tasks.reserve(decode_slots.size());
    uint32_t total_verify_rows = 0u;

    for (sf::state::SfSlotState* sl : decode_slots) {
        auto& ext = engine->slot_ext[static_cast<size_t>(sl->slot_id)];

        sf::SfSlotVerifyTask task;
        task.slot = sl;
        const auto& pick = picks[pick_idx++];
        ext.planned_mass = pick.mass;
        engine->build_spec_tree_for_slot(*sl, ext, pick, task.plan);

        const int32_t m_slot = static_cast<int32_t>(task.plan.nodes.size());
        if (total_verify_rows + static_cast<uint32_t>(m_slot) > sf::kMaxBatchVerifyRows) {
            break;
        }

        if (!sl->ensure_capacity_for_append(sl->committed_len + m_slot, engine->kv_alloc, &task.cow_copies)) {
            engine->fail_slot(*sl);
            continue;
        }

        task.need_full_logits = (sl->sample_params.temperature > 0.0f);
        if (m_slot > 1) {
            engine->metrics.draft_proposed_total += static_cast<uint64_t>(m_slot - 1);
            if (ext.cached_draft.source == sf::spec::kDraftMtp)
                engine->mtp_proposed_total += static_cast<uint64_t>(m_slot - 1);
        }

        total_verify_rows += static_cast<uint32_t>(m_slot);
        tasks.push_back(std::move(task));
    }

    if (tasks.empty()) {
        flush_ready();
        return SF_OK;
    }

    // GDN mode and PLE commit are batch-wide decisions. If any member
    // verifies speculative rows, every slot needs the accepted-path commit.
    const bool in_place = total_verify_rows == tasks.size();
    for (auto& task : tasks) task.in_place_single = in_place;

    // 2c. Execute Single-CommandBuffer 40-Layer Target Forward Pass across ALL tasks!
    sf::SfBatchVerifyOutput vout{};
    std::string verr;
    if (!engine->runtime.run_verify_forward(tasks, &vout, &verr)) {
        std::fprintf(stderr, "[superfast] Verify forward error: %s\n", verr.c_str());
        for (const auto& t : tasks) engine->fail_slot(*t.slot);
        flush_ready();
        return SF_OK;
    }
    engine->metrics.total_decode_gpu_ms += vout.verify_gpu_ms;

    const double verify_elapsed = std::chrono::duration<double, std::milli>(
        StepClock::now() - verify_start).count();

    // 2d. Lossless Exact Tree Verification (`verify_exact_tree`) + Token Emission + Commit Planning
    std::vector<sf::SfSlotCommitTask> commits;
    commits.reserve(tasks.size());
    uint32_t batch_row_cursor = 0u;

    for (size_t ti = 0; ti < tasks.size(); ++ti) {
        const auto& task = tasks[ti];
        sf::state::SfSlotState& sl = *task.slot;
        auto& ext = engine->slot_ext[static_cast<size_t>(sl.slot_id)];
        const uint32_t m_slot = static_cast<uint32_t>(task.plan.nodes.size());

        if (ti >= vout.target_winners.size() || !valid_winners(vout.target_winners[ti], m_slot)) {
            engine->fail_slot(sl);
            batch_row_cursor += m_slot; // preserve subsequent slots' offsets into verify scratch
            continue;
        }
        const auto& winners = vout.target_winners[ti];
        const std::span<const int32_t> alts = ti < vout.target_alt_winners.size()
            ? std::span<const int32_t>(vout.target_alt_winners[ti]) : std::span<const int32_t>();

        // Record wrong-path & right-path target argmaxes into zero-cost TargetLogitRecycler!
        for (size_t ni = 0; ni < winners.size(); ++ni) {
            int32_t p1 = 0, p2 = 0;
            task.plan.ple_history_for_node(static_cast<int32_t>(ni), p1, p2);
            (void)p2;
            const int32_t alt_tok = ni < alts.size() && valid_token(alts[ni]) ? alts[ni] : -1;
            engine->recycler.record(p1, task.plan.nodes[ni].token_id, winners[ni], alt_tok);
        }

        auto outcome = sf::spec::verify_exact_tree(task.plan, winners.data(), winners.size());
        const bool tried = ext.cached_draft.valid && ext.cached_draft.source == sf::spec::kDraftDFlash2;
        const bool long_draft = tried && (ext.throughput.m5
            ? outcome.draft_accepted >= 5 || ext.cached_draft.survival_probs[5] > 0.35f
            : outcome.draft_accepted >= 7 || ext.cached_draft.survival_probs[6] > 0.5f);
        ext.cached_draft.clear();

        // Only train on the emitted part of a path. A predicted stop token
        // and any matching descendants after it are not generated tokens.
        const bool ignore_eos = (sl.req_flags & SF_REQ_FLAG_IGNORE_EOS) != 0u;
        int32_t copy_acc = 0, accepted = 0;
        for (size_t ei = 0; ei < outcome.emitted_sources.size(); ++ei) {
            if (ei >= size_t(sl.max_tokens - sl.emitted_count) ||
                (!ignore_eos && sf::is_eos_token(outcome.emitted_tokens[ei]))) break;
            const auto src = outcome.emitted_sources[ei];
            if (src != sf::spec::kDraftTargetRoot) {
                ++accepted;
                engine->metrics.draft_accepted_total += 1ULL;
                if (src == sf::spec::kDraftDFlash2)     engine->metrics.dflash_accepted_total += 1ULL;
                else if (src == sf::spec::kDraftMtp)    engine->mtp_accepted_total += 1ULL;
                else if (src == sf::spec::kDraftSam)    engine->metrics.sam_accepted_total    += 1ULL;
                else if (src == sf::spec::kDraftCopy) {
                    engine->metrics.copy_accepted_total += 1ULL;
                    ++copy_acc;
                }
            }
        }
        if (ext.last_copy_proposed > 0) {
            sl.copy_drafter.record_outcome(ext.last_copy_proposed, copy_acc);
        }
        // Compare GPU time with GPU time. Host stalls such as PLE page
        // faults do not measure the relative price of a wider GPU pass.
        const double verify_cost = ext.throughput.m5 && vout.verify_gpu_ms > 0 ?
            vout.verify_gpu_ms : verify_elapsed;
        ext.throughput.observe(total_verify_rows, tree_batch, verify_cost,
                               tried, ext.planned_mass, accepted);

        // Walk `outcome.emitted_tokens` in causal order, respecting EOS & `max_tokens`!
        const bool allow_sam_copy = (engine->cfg.enable_sam_and_copy != 0u) &&
                                    ((sl.req_flags & SF_REQ_FLAG_NO_SAM_COPY) == 0u) &&
                                    (sl.spec_mode != SF_SPEC_NONE || ext.cpu_draft_only);

        bool    finished      = false;
        uint8_t finish_reason = SF_FINISH_NONE;
        size_t  kept_emitted  = 0u;
        size_t  first_q_idx   = engine->ready_tokens.size();

        for (size_t ei = 0; ei < outcome.emitted_tokens.size(); ++ei) {
            const int32_t tok_id = outcome.emitted_tokens[ei];
            const uint8_t src    = static_cast<uint8_t>(outcome.emitted_sources[ei]);

            if (!ignore_eos && sf::is_eos_token(tok_id)) {
                finished      = true;
                finish_reason = SF_FINISH_STOP;
                if (engine->ready_tokens.size() > first_q_idx) {
                    // Attach STOP flag directly to the immediately preceding non-EOS token in this burst!
                    engine->ready_tokens.back().is_finished   = 1u;
                    engine->ready_tokens.back().finish_reason = SF_FINISH_STOP;
                } else {
                    // First token of step was EOS -> emit terminal stop sentinel (`token_id = -1`)
                    engine->ready_tokens.push_back(sf_step_token_t{
                        sl.request_id,
                        -1,
                        1u,
                        SF_FINISH_STOP,
                        src,
                        0u
                    });
                }
                break;
            }

            sl.tokens.push_back(tok_id);
            sl.emitted_count += 1;
            ++kept_emitted;
            engine->metrics.emitted_tokens_total += 1ULL;
            ext.pending_anchor = tok_id;

            if (allow_sam_copy) {
                sl.copy_drafter.add_source_tokens(&tok_id, 1);
                sl.sam_index.append_tokens(&tok_id, 1);
                if (ext.suffix) ext.suffix->append({&tok_id, 1});
            }

            const bool hit_len = (sl.emitted_count >= sl.max_tokens);
            engine->ready_tokens.push_back(sf_step_token_t{
                sl.request_id,
                tok_id,
                static_cast<uint8_t>(hit_len ? 1u : 0u),
                static_cast<uint8_t>(hit_len ? SF_FINISH_LENGTH : SF_FINISH_NONE),
                src,
                0u
            });

            if (hit_len) {
                finished      = true;
                finish_reason = SF_FINISH_LENGTH;
                break;
            }
        }
        (void)finish_reason;

        if (finished) {
            // Single-session (`tasks.size() == 1`) multi-turn Radix Prefix Cache checkpoint:
            // Skip mid-batch 60 MiB snapshots during `C >= 2` concurrent batching!
            const bool want_turn_ckpt = (tasks.size() == 1u) && !ext.wide_batch_seen &&
                                        !ext.cpu_draft_only &&
                                        (engine->cfg.enable_radix_cache != 0u) &&
                                        ((sl.req_flags & SF_REQ_FLAG_NO_PREFIX_CACHE) == 0u) &&
                                        (kept_emitted > 0u);
            if (want_turn_ckpt && !task.in_place_single) {
                const size_t n_commit = std::min(kept_emitted, outcome.accepted_rows.size());
                if (n_commit > 0u) {
                    sf::SfSlotCommitTask ct;
                    ct.slot          = &sl;
                    ct.plan          = &task.plan;
                    ct.batch_row_off = batch_row_cursor;
                    ct.accepted_rows.assign(outcome.accepted_rows.begin(), outcome.accepted_rows.begin() + static_cast<ptrdiff_t>(n_commit));
                    ct.next_anchor   = ext.pending_anchor;
                    ct.already_committed_in_verify = false;
                    ct.run_drafter   = false;
                    ct.draft_mode    = SF_SPEC_NONE;

                    std::vector<sf::SfSlotCommitTask> one_c{ct};
                    std::vector<sf::SfSlotDraftProposal> dummy_d;
                    double cms = 0.0;
                    if (engine->runtime.commit_and_draft_batch(one_c, &dummy_d, &cms, nullptr)) {
                        engine->metrics.total_decode_gpu_ms += cms;
                        engine->maybe_insert_radix_checkpoint(sl);
                    }
                }
            } else if (want_turn_ckpt && task.in_place_single) {
                engine->maybe_insert_radix_checkpoint(sl);
            }
            engine->release_slot(sl.slot_id);
        } else {
            // Request remains active -> schedule fast accepted-path commit + next DFlash2/MTP draft!
            sf::SfSlotCommitTask ct;
            ct.slot                        = &sl;
            ct.plan                        = &task.plan;
            ct.batch_row_off               = batch_row_cursor;
            ct.accepted_rows               = std::move(outcome.accepted_rows);
            ct.next_anchor                 = ext.pending_anchor;
            ct.already_committed_in_verify = task.in_place_single;
            const bool eligible = use_gpu_drafter && budget > 1 && sl.max_tokens - sl.emitted_count > 1;
            const bool df = sl.spec_mode == SF_SPEC_DFLASH2 || sl.spec_mode == SF_SPEC_DFLASH2_TREE;
            ct.run_drafter = eligible &&
                ((sl.spec_mode == SF_SPEC_MTP && ext.mtp_contiguous) ||
                 (df && ext.throughput.should_draft() &&
                  !engine->propose_cpu_chain(sl, ext.cached_draft)));
            ct.multi_stream = !is_c1;
            ct.long_draft = long_draft && budget > 8 && sl.max_tokens - sl.emitted_count > 8;
            ct.draft_mode = sl.spec_mode;
            if (ct.run_drafter || !ct.already_committed_in_verify) commits.push_back(std::move(ct));
        }

        batch_row_cursor += m_slot;
    }

    // 2e. Commit only speculative batches, optionally preparing the next draft.
    if (!commits.empty()) {
        const auto draft_start = StepClock::now();
        std::vector<sf::SfSlotDraftProposal> drafts;
        double draft_ms = 0.0;
        std::string cerr;
        if (!engine->runtime.commit_and_draft_batch(commits, &drafts, &draft_ms, &cerr,
                                                   is_c1 && engine->early_delivery)) {
            std::fprintf(stderr, "[superfast] Commit/Draft error: %s\n", cerr.c_str());
            for (const auto& c : commits) engine->fail_slot(*c.slot);
            flush_ready();
            return SF_OK;
        }
        if (engine->runtime.has_tail()) {
            engine->tail_slot = commits.front().slot->slot_id;
            engine->tail_prefill = false;
            flush_ready();
            return SF_OK;
        }
        engine->metrics.total_draft_gpu_ms += draft_ms;

        // Charge the combined commit + draft wall cost to the next
        // verification step that actually consumes this proposal.
        const double draft_elapsed = std::chrono::duration<double, std::milli>(
            StepClock::now() - draft_start).count();
        for (size_t ci = 0; ci < commits.size() && ci < drafts.size(); ++ci) {
            if (!commits[ci].run_drafter) continue;
            auto& ext = engine->slot_ext[static_cast<size_t>(commits[ci].slot->slot_id)];
            ext.throughput.observe_draft(ext.throughput.m5 && draft_ms > 0 ? draft_ms : draft_elapsed);
            ext.cached_draft = std::move(drafts[ci]);
        }
    }

    flush_ready();
    return SF_OK;
}

sf_status_t sf_engine_generate_sync(
    sf_engine_t* engine,
    const sf_req_params_t* params,
    const int32_t* prompt_tokens,
    size_t prompt_len,
    sf_token_stream_cb on_token,
    void* user_ctx,
    uint32_t* out_cached_tokens,
    uint32_t* out_emitted_tokens
) {
    if (!engine || !params || !prompt_tokens || prompt_len == 0) return SF_ERR_INVALID_ARG;
    if (out_cached_tokens)  *out_cached_tokens  = 0u;
    if (out_emitted_tokens) *out_emitted_tokens = 0u;

    uint32_t cached = 0u;
    sf_status_t st = sf_engine_submit(engine, params, prompt_tokens, prompt_len, &cached);
    if (st != SF_OK) return st;
    if (out_cached_tokens) *out_cached_tokens = cached;

    uint32_t emitted = 0u;
    bool     done    = false;
    std::array<sf_step_token_t, 128> step_buf{};

    while (!done) {
        size_t count = 0;
        st = sf_engine_step(engine, step_buf.data(), step_buf.size(), &count);
        if (st != SF_OK) {
            cancel_request(engine, params->request_id, false);
            if (out_emitted_tokens) *out_emitted_tokens = emitted;
            return st;
        }

        for (size_t i = 0; i < count; ++i) {
            const sf_step_token_t& tok = step_buf[i];
            if (tok.request_id != params->request_id) continue;

            if (tok.token_id >= 0) {
                ++emitted;
            }
            if (on_token) {
                const int cb_rc = on_token(user_ctx, &tok);
                if (cb_rc != 0 && !tok.is_finished) {
                    cancel_request(engine, params->request_id, false);
                    done = true;
                    break;
                }
            }
            if (tok.is_finished) {
                if (tok.finish_reason == SF_FINISH_FAULT) {
                    if (out_emitted_tokens) *out_emitted_tokens = emitted;
                    return SF_ERR_NUMERICAL_FAULT;
                }
                done = true;
            }
        }
    }

    if (out_emitted_tokens) *out_emitted_tokens = emitted;
    return SF_OK;
}

} // extern "C"
