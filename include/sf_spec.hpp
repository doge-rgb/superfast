#pragma once
// ============================================================================
// include/sf_spec.hpp — Lossless Speculative Tree Verification, Philox4x32
//                       Coupled Gumbel-Max, adaptive verify depth, O(1) Baker
//                       Skeleton SAM, and Adaptive Copy Prediction Drafter
//
// Adapted from ds41-fast (`ds41_sampler.hpp`, `ds41_spec.hpp`, `ds41_sched.hpp`)
// for Qwen4-35B-A3B (`vocab=248,320`) + DFlash2 (`block_size=8`) on M3 Ultra.
// Zero external dependencies; header-only C++20.
// ============================================================================

#include "sf_config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace sf::spec {

enum DraftSource : uint8_t {
    kDraftTargetRoot = 0u,
    kDraftDFlash2    = 1u,
    kDraftMtp        = 2u,
    kDraftSam        = 3u,
    kDraftCopy       = 4u,
    kDraftRecycler   = 5u,
};

inline float safe_clamp01(float v) noexcept {
    return std::isfinite(v) ? std::max(0.0f, std::min(1.0f, v)) : 0.0f;
}

// ============================================================================
// 1. Exact FP64 Philox4x32-10 Coupled Gumbel-Max Sampler
//    - Maps 52 random bits to u = (bits52 + 0.5) * 2^-52 strictly in
//      [2^-53, 1 - 2^-53] -> zero risk of log(0) or +inf Gumbel overflow.
//    - Canonical tie-break: strictly ascending token_id.
//    - Coupled draft-target RNG key = (seed, seq_pos, token_id): verifying with
//      the same (seed, seq_pos) yields 100.000% target-identical distribution!
// ============================================================================
struct Philox4x32 {
    static constexpr uint32_t kMul0        = 0xD2511F53u;
    static constexpr uint32_t kMul1        = 0xCD9E8D57u;
    static constexpr uint32_t kWeyl0       = 0x9E3779B9u;
    static constexpr uint32_t kWeyl1       = 0xBB67AE85u;
    static constexpr uint32_t kDomainGumbel = 0x53463431u; // "SF41"

    struct Word4 { uint32_t v[4]; };

    static inline Word4 round10(
        uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
        uint32_t k0, uint32_t k1
    ) noexcept {
        for (int r = 0; r < 10; ++r) {
            const uint64_t p0 = static_cast<uint64_t>(kMul0) * c0;
            const uint64_t p1 = static_cast<uint64_t>(kMul1) * c2;
            const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
            const uint32_t lo0 = static_cast<uint32_t>(p0);
            const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
            const uint32_t lo1 = static_cast<uint32_t>(p1);
            c0 = hi1 ^ c1 ^ k0;
            c1 = lo1;
            c2 = hi0 ^ c3 ^ k1;
            c3 = lo0;
            k0 += kWeyl0;
            k1 += kWeyl1;
        }
        return {{c0, c1, c2, c3}};
    }

    static inline double uniform_open_f64(
        uint64_t seed, uint64_t pos, uint32_t token_id, uint32_t domain = kDomainGumbel
    ) noexcept {
        const Word4 w = round10(
            token_id,
            static_cast<uint32_t>(pos),
            static_cast<uint32_t>(pos >> 32),
            domain,
            static_cast<uint32_t>(seed),
            static_cast<uint32_t>(seed >> 32)
        );
        const uint64_t bits52 =
            ((static_cast<uint64_t>(w.v[0]) << 20) ^ (w.v[1] & 0xFFFFFu)) & ((1ULL << 52) - 1ULL);
        constexpr double kInv2p52 = 1.0 / 4503599627370496.0; // 2^-52
        return (static_cast<double>(bits52) + 0.5) * kInv2p52;
    }

    static inline double gumbel_f64(
        uint64_t seed, uint64_t pos, uint32_t token_id, uint32_t domain = kDomainGumbel
    ) noexcept {
        const double u = uniform_open_f64(seed, pos, token_id, domain);
        return -std::log(-std::log(u));
    }
};

struct SampleParams {
    uint64_t seed        = 42ULL;
    float    temperature = 0.0f;
    float    top_p       = 1.0f;
    int32_t  top_k       = 0; // <= 0 disables top_k
};

inline int32_t sample_token_exact(
    const float* logits,
    int32_t vocab_size,
    uint64_t seq_pos,
    const SampleParams& params
) {
    if (!logits || vocab_size <= 0) return -1;
    auto safe_logit = [](float v) noexcept -> float {
        return std::isfinite(v) ? v : -std::numeric_limits<float>::infinity();
    };

    if (!std::isfinite(params.temperature) || params.temperature <= 0.0f) {
        int32_t best_id = 0;
        float best_val = safe_logit(logits[0]);
        for (int32_t i = 1; i < vocab_size; ++i) {
            const float v = safe_logit(logits[i]);
            if (v > best_val) {
                best_val = v;
                best_id = i;
            }
        }
        return best_id;
    }

    const double inv_temp = 1.0 / static_cast<double>(params.temperature);
    const bool need_filter = (params.top_p > 0.0f && params.top_p < 1.0f) ||
                             (params.top_k > 0 && params.top_k < vocab_size);
    if (!need_filter) {
        int32_t best_id = 0;
        double best_score = static_cast<double>(safe_logit(logits[0])) * inv_temp +
                            Philox4x32::gumbel_f64(params.seed, seq_pos, 0u);
        for (int32_t i = 1; i < vocab_size; ++i) {
            const double s = static_cast<double>(safe_logit(logits[i])) * inv_temp +
                             Philox4x32::gumbel_f64(params.seed, seq_pos, static_cast<uint32_t>(i));
            if (s > best_score) {
                best_score = s;
                best_id = i;
            }
        }
        return best_id;
    }

    std::vector<int32_t> idx(static_cast<size_t>(vocab_size));
    std::iota(idx.begin(), idx.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) noexcept {
        const float la = safe_logit(logits[a]);
        const float lb = safe_logit(logits[b]);
        return (la != lb) ? (la > lb) : (a < b);
    };

    int32_t limit = vocab_size;
    if (params.top_k > 0 && params.top_k < limit) {
        limit = params.top_k;
        std::nth_element(idx.begin(), idx.begin() + limit, idx.end(), cmp);
        std::sort(idx.begin(), idx.begin() + limit, cmp);
    } else {
        std::sort(idx.begin(), idx.end(), cmp);
    }

    const double max_l = static_cast<double>(safe_logit(logits[idx[0]])) * inv_temp;
    std::vector<double> probs(static_cast<size_t>(limit));
    double sum_p = 0.0;
    for (int32_t j = 0; j < limit; ++j) {
        const double p = std::exp(static_cast<double>(safe_logit(logits[idx[static_cast<size_t>(j)]])) * inv_temp - max_l);
        probs[static_cast<size_t>(j)] = p;
        sum_p += p;
    }
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        const double thresh = static_cast<double>(params.top_p) * sum_p;
        double cum = 0.0;
        int32_t cut = 1;
        for (int32_t j = 0; j < limit; ++j) {
            cum += probs[static_cast<size_t>(j)];
            cut = j + 1;
            if (cum >= thresh) break;
        }
        limit = cut;
    }

    int32_t best_id = idx[0];
    double best_score = -std::numeric_limits<double>::infinity();
    for (int32_t j = 0; j < limit; ++j) {
        const int32_t id = idx[static_cast<size_t>(j)];
        const double s = static_cast<double>(safe_logit(logits[id])) * inv_temp +
                         Philox4x32::gumbel_f64(params.seed, seq_pos, static_cast<uint32_t>(id));
        if (s > best_score || (s == best_score && id < best_id)) {
            best_score = s;
            best_id = id;
        }
    }
    return best_id;
}

// ============================================================================
// 2. General Multi-Branch Speculative Tree Plan & Exact Lossless Verifier
//    - Node 0 is always the committed anchor/root token (`parent = -1, depth = 0`).
//    - Nodes 1..M-1 are candidate continuations forming a tree (`0 <= parent < i`).
//    - Builds exact 64-bit causal ancestor masks (`tree_mask_lo`, `tree_mask_hi`)
//      and Layer-1 PLE 2-token history (`tok_prev1`, `tok_prev2`) with EOS reset!
//    - Given `target_winner[0..M-1]` sampled at each node's `base_pos + depth`,
//      walks the unique accepted path from root 0, adopting any matching child
//      branch (primary DFlash2, CandidateSelector alt branch, SAM fork, or Copy)
//      and emitting `target_winner[leaf]` as the exact bonus/correction token!
// ============================================================================
struct SpecTreeNode {
    int32_t     token_id   = 0;
    int32_t     parent     = -1;   // -1 for root node 0, else 0 <= parent < idx
    int32_t     depth      = 0;    // 0 for root;seq_pos = base_pos + depth
    DraftSource source     = kDraftTargetRoot;
    uint64_t    anc_mask   = 1ULL; // bit i == 1 iff node i is in causal prefix (incl. self)
};

struct SpecTreePlan {
    int32_t base_pos       = 0;
    int32_t root_prev1     = kTokEndOfText; // t_{-1} before root (after EOS reset)
    int32_t root_prev2     = kTokEndOfText; // t_{-2} before root (after EOS reset)
    std::vector<SpecTreeNode> nodes;

    void init_root(int32_t anchor_tok, int32_t anchor_pos, int32_t prev1, int32_t prev2) {
        base_pos = anchor_pos;
        root_prev1 = prev1;
        root_prev2 = prev2;
        nodes.clear();
        nodes.push_back({anchor_tok, -1, 0, kDraftTargetRoot, 1ULL});
    }

    // Adds a child node if under `max_nodes` (<= 64) and not duplicating an existing sibling.
    int32_t add_child(int32_t parent_idx, int32_t tok_id, DraftSource src, size_t max_nodes = kMaxTreeVerifyRows) {
        if (parent_idx < 0 || static_cast<size_t>(parent_idx) >= nodes.size()) return -1;
        for (size_t i = 1; i < nodes.size(); ++i) {
            if (nodes[i].parent == parent_idx && nodes[i].token_id == tok_id) {
                return static_cast<int32_t>(i); // deduplicate identical branch prefix!
            }
        }
        if (nodes.size() >= std::min<size_t>(max_nodes, 64u)) return -1;
        const int32_t idx = static_cast<int32_t>(nodes.size());
        const SpecTreeNode& p = nodes[static_cast<size_t>(parent_idx)];
        nodes.push_back({tok_id, parent_idx, p.depth + 1, src, p.anc_mask | (1ULL << idx)});
        return idx;
    }

    int32_t add_chain(int32_t start_parent, const int32_t* toks, size_t count, DraftSource src, size_t max_nodes = kMaxTreeVerifyRows) {
        int32_t cur = start_parent;
        for (size_t i = 0; i < count && cur >= 0; ++i) {
            cur = add_child(cur, toks[i], src, max_nodes);
        }
        return cur;
    }

    // Exact Layer-1 PLE shifted token history `(prev1, prev2)` for node `idx`
    // obeying Section 5.1 of docs/qwen4_spec.md (`248044` segment reset!).
    void ple_history_for_node(int32_t idx, int32_t& out_prev1, int32_t& out_prev2) const noexcept {
        if (idx <= 0 || static_cast<size_t>(idx) >= nodes.size()) {
            out_prev1 = root_prev1;
            out_prev2 = root_prev2;
            return;
        }
        const int32_t p1_idx = nodes[static_cast<size_t>(idx)].parent;
        const int32_t t_m1 = nodes[static_cast<size_t>(p1_idx)].token_id;
        if (t_m1 == kTokEndOfText) {
            out_prev1 = kTokEndOfText;
            out_prev2 = kTokEndOfText;
            return;
        }
        out_prev1 = t_m1;
        if (p1_idx == 0) {
            out_prev2 = root_prev1;
        } else {
            const int32_t p2_idx = nodes[static_cast<size_t>(p1_idx)].parent;
            out_prev2 = nodes[static_cast<size_t>(p2_idx)].token_id;
        }
    }
};

struct SpecVerifyOutcome {
    std::vector<int32_t>     emitted_tokens;  // 1..(max_depth + 1) accepted + bonus tokens
    std::vector<int32_t>     accepted_rows;   // tree node indices [0, r_1, ..., r_k] whose KV/GDN state is committed!
    std::vector<DraftSource> emitted_sources; // telemetry source for each emitted token
    int32_t                  draft_accepted = 0;
};

inline SpecVerifyOutcome verify_exact_tree(
    const SpecTreePlan& plan,
    const int32_t* target_winners, // [plan.nodes.size()] exact target-sampled tokens
    size_t num_winners
) {
    SpecVerifyOutcome out;
    if (plan.nodes.empty() || !target_winners || num_winners < plan.nodes.size()) return out;

    int32_t cur = 0;
    while (true) {
        out.accepted_rows.push_back(cur);
        const int32_t want = target_winners[cur];

        // Check if any child of `cur` proposed `want`
        int32_t matched_child = -1;
        for (size_t i = static_cast<size_t>(cur) + 1u; i < plan.nodes.size(); ++i) {
            if (plan.nodes[i].parent == cur && plan.nodes[i].token_id == want) {
                matched_child = static_cast<int32_t>(i);
                break;
            }
        }

        if (matched_child >= 0) {
            out.emitted_tokens.push_back(want);
            out.emitted_sources.push_back(plan.nodes[static_cast<size_t>(matched_child)].source);
            ++out.draft_accepted;
            cur = matched_child;
        } else {
            // Mismatch or leaf reached: emit exact target bonus/correction token at `cur`!
            out.emitted_tokens.push_back(want);
            out.emitted_sources.push_back(kDraftTargetRoot);
            break;
        }
    }
    return out;
}

// ============================================================================
// 3. Adaptive DFlash2 verification and multi-stream row allocation
// ============================================================================
struct ActiveStreamBid {
    uint64_t request_id = 0;
    int32_t  slot_id    = 0;
    float    step_conf  = 0.65f;
    int32_t  max_rows   = 12;
    int32_t  rem_tokens = 128;
};

struct StreamRowAlloc {
    uint64_t request_id = 0;
    int32_t  slot_id    = 0;
    int32_t  rows       = 1;
};

// Qwen4's common BPE range and its 64-row-aligned tail of chat/tool IDs.
// Only greedy proposals may use this reduced vocabulary. Verification always
// sees every token in the target model.
inline constexpr uint32_t kDraftCommonRows = 96u * 1024u;
inline constexpr uint32_t kDraftTailStart = kBaseBpeVocabSize & ~63u;
inline constexpr uint32_t kDraftHeadRows = kDraftCommonRows + kVocabSize - kDraftTailStart;

inline bool draft_head_covers_recent(const std::vector<int32_t>& tokens) noexcept {
    constexpr size_t history = 32;
    const size_t start = tokens.size() > history ? tokens.size() - history : 0;
    for (size_t i = start; i < tokens.size(); ++i) {
        const auto id = static_cast<uint32_t>(tokens[i]);
        if (id >= kVocabSize || (id >= kDraftCommonRows && id < kDraftTailStart)) return false;
    }
    return !tokens.empty();
}

// One controller per request. Estimate the cost of one root-only step at
// the current concurrency, then compare verified tokens against the number
// that could have been generated in the same time without a GPU proposal.
struct DFlashThroughputGate {
    uint32_t streams = 0;
    int32_t single_steps = 0;
    int32_t probe_steps = 0;
    int32_t depth = 3;
    int32_t cooldown = 0;
    static constexpr int32_t kInitialBackoff = 16;
    int32_t backoff = kInitialBackoff;
    double single_ms = 0.0;
    double draft_ms = 0.0;
    double verify_row_ms = 0.0;
    double weighted_tokens = 0.0;
    double weighted_ms = 0.0;

    void begin_batch(uint32_t count) noexcept {
        if (streams == count) return;
        *this = {};
        streams = count;
    }

    bool should_draft() const noexcept {
        // Collect one complete block of root-only timings first. The first
        // post-prefill step may include a KV page copy and cold pipelines.
        return streams > 0 && streams < 4 && single_steps >= kDFlashBlockSize && cooldown == 0;
    }

    void observe_single(double elapsed_ms) noexcept {
        if (!(elapsed_ms > 0.0)) return;
        if (single_steps == 0) single_ms = elapsed_ms;
        else single_ms = 0.8 * single_ms + 0.2 * elapsed_ms;
        ++single_steps;
        if (cooldown > 0) --cooldown;
    }

    // A draft is already available. Compare the expected rates of the
    // possible prefixes, including the fixed draft and target launch costs.
    // Most diverse text only pays for one successor. Highly predictable
    // spans can amortize that cost over the full seven-token block.
    int32_t select_depth(const float* survival, int32_t available) const noexcept {
        const int32_t limit = std::min(depth, available);
        if (limit <= 0) return 0;
        if (!survival) return limit; // Coupled sampling has no selector scores.
        if (single_ms <= 0.0) return 1;
        const double row_ms = verify_row_ms > 0.0 ? verify_row_ms : single_ms * 0.2;
        double expected = 1.0;
        double best_rate = 0.0;
        int32_t best = 1;
        for (int32_t n = 1; n <= limit; ++n) {
            expected += safe_clamp01(survival[n - 1]);
            const double rate = expected / (single_ms + draft_ms + row_ms * n);
            if (rate > best_rate) {
                best_rate = rate;
                best = n;
            }
        }
        return best;
    }

    void observe_verify(int32_t tokens, int32_t proposed, double verify_ms) noexcept {
        if (single_ms <= 0.0 || proposed <= 0 || tokens <= 0) return;
        const double row_ms = std::max(0.0, verify_ms - single_ms) / proposed;
        verify_row_ms = verify_row_ms > 0.0 ? 0.8 * verify_row_ms + 0.2 * row_ms : row_ms;
        weighted_tokens = 0.92 * weighted_tokens + tokens;
        weighted_ms = 0.92 * weighted_ms + verify_ms + draft_ms;
        ++probe_steps;

        // A single rejected first position is common even for a profitable
        // drafter. Let the short probes settle before backing off. Repeated
        // losses still converge to target-only decode on difficult text.
        if (probe_steps >= 8 && weighted_tokens * single_ms < 0.97 * weighted_ms) {
            cooldown = backoff;
            backoff = std::min(512, 2 * backoff);
            depth = 2;
            probe_steps = 0;
            weighted_tokens = weighted_ms = 0.0;
            return;
        }
        if (probe_steps >= 8 && weighted_tokens * single_ms > weighted_ms)
            backoff = kInitialBackoff;
        if (tokens > depth)
            depth = std::min(kDFlashDraftTokens, depth + 2);
        else if (tokens <= 2)
            depth = std::max(2, depth - 1);
    }
};

inline std::vector<StreamRowAlloc> allocate_rows_confidence_auction(
    std::vector<ActiveStreamBid> streams,
    int32_t total_row_budget,
    double marginal_cost_cutoff = 0.22
) {
    if (total_row_budget <= 0 || streams.empty()) return {};
    std::sort(streams.begin(), streams.end(), [](const auto& a, const auto& b) {
        return (a.request_id != b.request_id) ? (a.request_id < b.request_id) : (a.slot_id < b.slot_id);
    });
    if (static_cast<int32_t>(streams.size()) > total_row_budget) {
        streams.resize(static_cast<size_t>(total_row_budget));
    }
    std::vector<StreamRowAlloc> out;
    out.reserve(streams.size());
    for (const auto& s : streams) out.push_back({s.request_id, s.slot_id, 1});

    int32_t used = static_cast<int32_t>(streams.size());
    while (used < total_row_budget) {
        int best_i = -1;
        double best_gain = -1.0;
        for (size_t i = 0; i < streams.size(); ++i) {
            const int32_t cap = std::min(streams[i].max_rows, std::max(1, streams[i].rem_tokens));
            if (out[i].rows >= cap) continue;
            const double p = static_cast<double>(safe_clamp01(streams[i].step_conf));
            const double gain = std::pow(p, static_cast<double>(out[i].rows));
            if (gain > best_gain) {
                best_gain = gain;
                best_i = static_cast<int>(i);
            }
        }
        if (best_i < 0 || best_gain <= marginal_cost_cutoff) break;
        out[static_cast<size_t>(best_i)].rows += 1;
        ++used;
    }
    return out;
}

// ============================================================================
// 4. O(1) Incremental CPU Baker Skeleton Suffix Automaton (SAM)
//    Matches structural code/JSON templates even when identifier names change
//    (e.g. `parse_line -> parse_record` in the code-edit benchmark) at 0 GPU cost!
// ============================================================================
class SkeletonSamIndex {
public:
    static constexpr int kWinSizes[3] = {12, 8, 5};
    static constexpr int kMinCont     = 2;

    explicit SkeletonSamIndex(std::unordered_set<int32_t> fixed_literals = {})
        : literals_(std::move(fixed_literals)) {}

    void set_fixed_literals(std::unordered_set<int32_t> fixed_literals) {
        literals_ = std::move(fixed_literals);
        index_.clear();
        indexed_up_to_ = 0;
        index_new_windows();
    }

    void reset() {
        history_.clear();
        index_.clear();
        indexed_up_to_ = 0;
    }

    void append_tokens(const int32_t* toks, size_t count) {
        if (!toks || count == 0) return;
        history_.insert(history_.end(), toks, toks + count);
        index_new_windows();
    }

    std::vector<int32_t> extend_chain(const int32_t* tail, size_t tail_len, int max_extra) const {
        std::vector<int32_t> out;
        if (!tail || max_extra <= 0 || history_.empty()) return out;
        const int n  = static_cast<int>(history_.size());
        const int qn = static_cast<int>(tail_len);

        for (int w : kWinSizes) {
            if (qn < w) continue;
            const int32_t* qwin = tail + (qn - w);
            const auto it = index_.find(baker_hash(qwin, w));
            if (it == index_.end()) continue;

            const int match_pos = it->second;
            std::unordered_map<int32_t, int32_t> rename_map;
            bool ok = true;
            for (int j = 0; j < w; ++j) {
                const int32_t h_tok = history_[static_cast<size_t>(match_pos + j)];
                const int32_t q_tok = qwin[j];
                if (is_literal(h_tok)) {
                    if (h_tok != q_tok) { ok = false; break; }
                } else {
                    if (is_literal(q_tok)) { ok = false; break; }
                    const auto rm = rename_map.find(h_tok);
                    if (rm != rename_map.end() && rm->second != q_tok) { ok = false; break; }
                    rename_map[h_tok] = q_tok;
                }
            }
            if (!ok) continue;

            for (int step = 0; step < max_extra; ++step) {
                const int src = match_pos + w + step;
                if (src >= n) break;
                const int32_t cand = history_[static_cast<size_t>(src)];
                if (is_literal(cand)) {
                    out.push_back(cand);
                } else {
                    const auto rm = rename_map.find(cand);
                    if (rm == rename_map.end()) break; // stop immediately on unmapped non-literal!
                    out.push_back(rm->second);
                }
            }
            if (!out.empty()) return out;
        }
        return out;
    }

private:
    bool is_literal(int32_t tok) const noexcept {
        return literals_.find(tok) != literals_.end();
    }

    void index_new_windows() {
        const int n = static_cast<int>(history_.size());
        for (int w : kWinSizes) {
            const int max_pos = n - w - kMinCont;
            if (max_pos < 0) continue;
            const int start_pos = std::max(0, static_cast<int>(indexed_up_to_) - w - kMinCont + 1);
            for (int pos = start_pos; pos <= max_pos; ++pos) {
                index_[baker_hash(history_.data() + pos, w)] = pos;
            }
        }
        indexed_up_to_ = history_.size();
    }

    uint64_t baker_hash(const int32_t* win, int w) const noexcept {
        int32_t seen_tok[12];
        int     seen_pos[12];
        int     n_seen = 0;
        uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(w);
        for (int j = 0; j < w; ++j) {
            const int32_t t = win[j];
            uint64_t sym;
            if (is_literal(t)) {
                sym = (1ULL << 32) | static_cast<uint32_t>(t);
            } else {
                int dist = 0;
                bool found = false;
                for (int s = 0; s < n_seen; ++s) {
                    if (seen_tok[s] == t) {
                        dist = j - seen_pos[s];
                        seen_pos[s] = j;
                        found = true;
                        break;
                    }
                }
                if (!found && n_seen < 12) {
                    seen_tok[n_seen] = t;
                    seen_pos[n_seen] = j;
                    ++n_seen;
                }
                sym = static_cast<uint64_t>(dist);
            }
            h ^= sym;
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    std::unordered_set<int32_t> literals_;
    std::vector<int32_t> history_;
    std::unordered_map<uint64_t, int> index_;
    size_t indexed_up_to_ = 0;
};

// ============================================================================
// 5. Adaptive Exact Copy & Predicted-Outputs Drafter (8 -> 16 -> 32 -> 64 rows)
//    Indexes 3-gram & 4-gram occurrences across prompt + generated tokens +
//    optional OpenAI `prediction` tokens; widens exponentially on full hits!
// ============================================================================
class CopyPredictionDrafter {
public:
    static constexpr int    kGram          = 4;
    static constexpr int32_t kMaxCopyWidth = 63; // root + 63 = 64 verify rows
    static constexpr size_t kMaxOccPerGram = 8;

    void reset() {
        source_.clear();
        index_.clear();
        consecutive_misses_ = 0;
        current_width_ = 8;
        proposal_start_ = -1;
        resume_at_size_ = 0;
    }

    void add_source_tokens(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        const size_t old_sz = source_.size();
        source_.insert(source_.end(), toks, toks + n);
        if (source_.size() < static_cast<size_t>(kGram)) return;
        const size_t start = (old_sz >= static_cast<size_t>(kGram - 1)) ? (old_sz - (kGram - 1)) : 0u;
        for (size_t i = start; i + static_cast<size_t>(kGram) <= source_.size(); ++i) {
            auto& occ = index_[gram_hash(source_.data() + i)];
            if (occ.size() >= kMaxOccPerGram) occ.erase(occ.begin());
            occ.push_back(static_cast<int32_t>(i));
        }
    }

    std::vector<int32_t> propose_copy(const int32_t* tail, size_t tail_len, int32_t max_len = -1) {
        std::vector<int32_t> out;
        if (!tail) return out;
        const int32_t cap = (max_len > 0) ? std::min(max_len, current_width_) : current_width_;
        // After a long verified run, a mismatch is often a one-token edit.
        // Probe the following source words without requiring a fresh 4-gram.
        // A second mismatch falls back to the regular index. The target
        // verifier always decides which tokens may actually be emitted.
        if (resume_at_size_ == source_.size() && proposal_start_ >= 0) {
            const auto begin = source_.begin() + proposal_start_;
            const auto take = std::min<int32_t>(cap, 8);
            out.assign(begin, begin + take);
            return out;
        }
        proposal_start_ = -1;
        const int need_match = std::min(32, kGram << std::min(consecutive_misses_, 3));
        if (static_cast<int>(tail_len) < need_match || source_.size() <= static_cast<size_t>(kGram)) return out;
        const auto it = index_.find(gram_hash(tail + tail_len - kGram));
        if (it == index_.end() || it->second.empty()) return out;

        const int32_t src_sz = static_cast<int32_t>(source_.size());
        int32_t best_pos = -1;
        int best_len = need_match - 1;
        const int max_check = std::min(static_cast<int>(tail_len), 64);
        for (int32_t pos : it->second) {
            if (pos < 0 || pos + kGram >= src_sz) continue; // skip self-match at tail!
            int matched = 0;
            while (matched < max_check && pos + kGram - 1 - matched >= 0) {
                if (source_[static_cast<size_t>(pos + kGram - 1 - matched)] !=
                    tail[tail_len - 1u - static_cast<size_t>(matched)]) {
                    break;
                }
                ++matched;
            }
            if (matched >= need_match && matched >= best_len) {
                best_len = matched;
                best_pos = pos;
            }
        }
        if (best_pos < 0) return out;
        const int32_t next_pos = best_pos + kGram;
        const int32_t take = std::min(cap, src_sz - next_pos);
        if (take > 0) {
            proposal_start_ = next_pos;
            out.assign(source_.begin() + next_pos, source_.begin() + next_pos + take);
        }
        return out;
    }

    void record_outcome(int32_t proposed, int32_t accepted) noexcept {
        if (proposed <= 0) return;
        resume_at_size_ = 0;
        if (accepted >= proposed) {
            consecutive_misses_ = 0;
            if (current_width_ < 16)      current_width_ = 16;
            else if (current_width_ < 32) current_width_ = 32;
            else                          current_width_ = kMaxCopyWidth;
        } else if (accepted >= kGram && proposal_start_ >= 0) {
            consecutive_misses_ = 0;
            proposal_start_ += accepted + 1;
            // Require a continuation in the source that existed before
            // appending this step's accepted tokens and correction.
            if (static_cast<size_t>(proposal_start_) + 8u <= source_.size())
                resume_at_size_ = source_.size() + accepted + 1;
        } else {
            consecutive_misses_ = std::min(consecutive_misses_ + 1, 4);
            current_width_ = 8;
        }
    }

    int32_t current_width() const noexcept { return current_width_; }

private:
    static uint64_t gram_hash(const int32_t* p) noexcept {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int i = 0; i < kGram; ++i) {
            h ^= static_cast<uint32_t>(p[i]);
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    std::vector<int32_t> source_;
    std::unordered_map<uint64_t, std::vector<int32_t>> index_;
    int     consecutive_misses_ = 0;
    int32_t current_width_      = 8;
    int32_t proposal_start_     = -1;
    size_t  resume_at_size_     = 0;
};

// ============================================================================
// 6. Zero-Cost Target-Logit Wrong-Path Token Recycler
// ============================================================================
class TargetLogitRecycler {
public:
    struct Hint {
        int32_t next_tok = -1;
        int32_t alt_tok  = -1;
    };

    explicit TargetLogitRecycler(size_t cap_pow2 = 4096)
        : mask_(cap_pow2 - 1u), keys_(cap_pow2, 0ULL), vals_(cap_pow2) {}

    void record(int32_t prev_tok, int32_t tok, int32_t next_tok, int32_t alt_tok = -1) noexcept {
        const uint64_t key = pack_key(prev_tok, tok);
        const size_t slot = hash64(key) & mask_;
        keys_[slot] = key;
        vals_[slot] = {next_tok, alt_tok};
    }

    bool lookup(int32_t prev_tok, int32_t tok, Hint& out) const noexcept {
        const uint64_t key = pack_key(prev_tok, tok);
        const size_t slot = hash64(key) & mask_;
        if (keys_[slot] != key || vals_[slot].next_tok < 0) return false;
        out = vals_[slot];
        return true;
    }

private:
    static uint64_t pack_key(int32_t a, int32_t b) noexcept {
        return ((static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b)) ^
               0x9E3779B97F4A7C15ULL;
    }
    static uint64_t hash64(uint64_t x) noexcept {
        x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
        x ^= x >> 27; x *= 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    size_t mask_;
    std::vector<uint64_t> keys_;
    std::vector<Hint> vals_;
};

} // namespace sf::spec
