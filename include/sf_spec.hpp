#pragma once
// ============================================================================
// include/sf_spec.hpp — Lossless Speculative Tree Verification, Philox4x32
//                       Coupled Gumbel-Max, adaptive verify depth, O(1) Baker
//                       Skeleton SAM, and Adaptive Copy Prediction Drafter
//
// Adapted from ds41-fast (`ds41_sampler.hpp`, `ds41_spec.hpp`, `ds41_sched.hpp`)
// for Qwen4-35B-A3B (`vocab=248,320`) + DFlash2 (8 or 16 positions) on M3 Ultra.
// Zero external dependencies; header-only C++20.
// ============================================================================

#include "sf_config.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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

// Metal returns sanitized FP32 logits and original vocabulary IDs, ordered by
// descending logit then ascending ID. Nucleus accumulation must use that same
// order and precision on both paths. Philox is keyed by ID, never shortlist rank.
struct TokenLogit { float logit; int32_t id; };
static_assert(sizeof(TokenLogit) == 8);

template<class CandidateAt>
inline int32_t sample_filtered_exact(int32_t limit, uint64_t seq_pos,
                                     const SampleParams& params, CandidateAt at) {
    if (limit == 1) return at(0).id;
    const double inv_temp = 1.0 / static_cast<double>(params.temperature);
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        const double max_l = static_cast<double>(at(0).logit) * inv_temp;
        std::array<double, 64> small;
        std::vector<double> large;
        if (limit > int(small.size())) large.resize(limit);
        double* probs = large.empty() ? small.data() : large.data();
        double sum_p = 0.0;
        for (int32_t j = 0; j < limit; ++j) {
            const double p = std::exp(static_cast<double>(at(j).logit) * inv_temp - max_l);
            probs[j] = p;
            sum_p += p;
        }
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

    int32_t best_id = at(0).id;
    double best_score = -std::numeric_limits<double>::infinity();
    for (int32_t j = 0; j < limit; ++j) {
        const auto [logit, id] = at(j);
        const double s = static_cast<double>(logit) * inv_temp +
                         Philox4x32::gumbel_f64(params.seed, seq_pos, static_cast<uint32_t>(id));
        if (s > best_score || (s == best_score && id < best_id)) {
            best_score = s;
            best_id = id;
        }
    }
    return best_id;
}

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

    if (!std::isfinite(params.temperature) || params.temperature <= 0.0f || params.top_k == 1) {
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

    const bool nucleus = params.top_p > 0.0f && params.top_p < 1.0f;
    int32_t limit = params.top_k > 0 ? std::min(vocab_size, params.top_k) : vocab_size;
    auto cmp = [&](int32_t a, int32_t b) noexcept {
        const float la = safe_logit(logits[a]);
        const float lb = safe_logit(logits[b]);
        return (la != lb) ? (la > lb) : (a < b);
    };

    std::vector<int32_t> idx;
    if (limit <= 1024) {
        // Visit IDs in ascending order. A later ID tied with the worst
        // retained logit cannot enter the top K, even for signed zeros.
        idx.resize(limit);
        std::iota(idx.begin(), idx.end(), 0);
        std::make_heap(idx.begin(), idx.end(), cmp);
        float cutoff = safe_logit(logits[idx.front()]);
        for (int32_t id = limit; id < vocab_size; ++id) {
            if (!(logits[id] > cutoff) || !std::isfinite(logits[id])) continue;
            std::pop_heap(idx.begin(), idx.end(), cmp);
            idx.back() = id;
            std::push_heap(idx.begin(), idx.end(), cmp);
            cutoff = safe_logit(logits[idx.front()]);
        }
        if (nucleus) std::sort_heap(idx.begin(), idx.end(), cmp);
    } else {
        idx.resize(vocab_size);
        std::iota(idx.begin(), idx.end(), 0);
        if (!nucleus) {
            // Gumbel-Max breaks ties explicitly. Top-K alone needs only the set.
            std::nth_element(idx.begin(), idx.begin() + limit, idx.end(), cmp);
        } else {
            // Stable LSD radix sort gives the exact descending FP32 order,
            // with token ID as secondary key. Keep the normalizer in this
            // order so rounding cannot shift a nucleus boundary by one ID.
            auto key = [&](int32_t id) {
                const float x = safe_logit(logits[id]);
                const uint32_t bits = x == 0.0f ? 0u : std::bit_cast<uint32_t>(x);
                return (bits >> 31) ? bits : (bits ^ 0x7fffffffu);
            };
            std::vector<int32_t> tmp(idx.size());
            for (unsigned shift : {0u, 11u, 22u}) {
                std::array<uint32_t, 2048> offsets{};
                auto bucket = [&](int32_t id) { return (key(id) >> shift) & 2047u; };
                for (int32_t id : idx) ++offsets[bucket(id)];
                std::exclusive_scan(offsets.begin(), offsets.end(), offsets.begin(), 0u);
                for (int32_t id : idx) tmp[offsets[bucket(id)]++] = id;
                idx.swap(tmp);
            }
        }
    }

    return sample_filtered_exact(limit, seq_pos, params, [&](int32_t j) {
        return TokenLogit{safe_logit(logits[idx[j]]), idx[j]};
    });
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
// Only proposals may use this reduced vocabulary. Verification always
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

inline bool use_compact_draft_head(const std::vector<int32_t>& tokens) noexcept {
    static const bool force_full = std::getenv("SF_DFLASH_FULL_HEAD") != nullptr;
    return !force_full && draft_head_covers_recent(tokens);
}

// Refit M3 Ultra wall time priors online by shape and occupancy.
struct DFlashThroughputGate {
    uint32_t streams = 0;
    bool bf16 = false, ll12 = false, paired_ll12 = false;
    int cooldown = 0, probes = 0, backoff = 12;
    double draft_ms = 1.2;
    double predicted = 0, observed = 0, tokens = 0, elapsed = 0;
    std::array<double, 2> scale{1, 1};
    double root_ms = 0;

    void begin_batch(uint32_t count, bool full = false, bool compressed = false) noexcept {
        const bool use_ll12 = full && count == 1 && compressed;
        const bool pair = full && count == 2 && compressed;
        if (streams == count && bf16 == full && ll12 == use_ll12 && paired_ll12 == pair) return;
        *this = {};
        streams = count;
        bf16 = full;
        ll12 = use_ll12;
        paired_ll12 = pair;
        draft_ms = pair ? 2.8 : count == 1 ? (full ? 2.2 : 1.2) : 1.8;
        root_ms = prior(count, false);
    }
    bool fixed_prices() const noexcept { return (bf16 && streams == 1) || paired_ll12; }
    // A diffuse root can assign substantial total mass to many weak
    // continuations. Keep these plans on the direct MoE path. Full-head
    // and sparse attention plans have different measured cost curves.
    int greedy_tree_budget(int budget, float root_mass, int prefix, bool compact) const noexcept {
        if (ll12 && compact && root_mass < 0.5f && prefix < kQsaDenseBypassMaxTokens)
            return std::min(budget, 4);
        return budget;
    }
    bool should_draft() const noexcept {
        return streams && streams < 4 && !cooldown;
    }
    double prior(unsigned m, bool tree) const noexcept {
        static constexpr unsigned width[] = {1, 2, 4, 8, 12, 16, 24, 32, 40, 48};
        static constexpr double q4[] = {6.6, 8.3, 9.8, 13.4, 17.4, 17.9, 22, 26, 30, 34};
        static constexpr double bf[] = {13, 16.3, 18.2, 23.4, 28.7, 30, 35, 38.5, 43, 47};
        // M3 Ultra, single-stream BF16. Preserve the established wide-copy costs.
        static constexpr double single[] = {12.4, 14.3, 17.3, 21.8, 25.8, 29.7, 35.1, 38.5, 43, 47};
        // M3 Ultra BF16 tree plans with tiled routed and shared experts
        // from 5 through 16 rows. Interpolate halfway from the previous
        // prices to the short-prefix measurements to allow for lower reuse
        // on less predictable branches. Keep the wider copy-chain prices.
        static constexpr double packed[] = {11.8, 13.0, 16.3, 19.95, 23.45, 24.0, 29.8, 35.1, 40.0, 44.8};
        const auto* t = ll12 ? packed : bf16 ? (streams == 1 ? single : bf) : q4;
        unsigned i = 1;
        while (i < 9 && width[i] < m) ++i;
        const double base = t[i-1] + (t[i]-t[i-1]) * (double(m)-width[i-1]) / (width[i]-width[i-1]);
        const double extra = streams > 1 && m > 2 ? (bf16 ? 0.30 : 0.10) * (m-2) : 0;
        const double branch = bf16 && streams == 1 ? 0.15 : 0.10 * m;
        return base + extra + (tree ? branch : 0);
    }
    double cost(unsigned m, bool tree) const noexcept {
        return m == streams ? root_ms : prior(m, tree) * scale[tree];
    }
    double alpha() const noexcept {
        return std::clamp((observed + 6.0) / (predicted + 7.0), 0.25, 1.35);
    }
    void observe(unsigned rows, bool tree, double ms, bool tried, double mass, int accepted) noexcept {
        // Timing jitter can otherwise change verify shape and BF16 rounding
        // across cache hits. For a pair, charging the entire batch time to
        // each stream can put just the slower one into repeated cooldown.
        // Keep adapting to acceptance on both streams at stable prices.
        if (fixed_prices()) {
            if (tried) {
                predicted = predicted * 0.92 + mass;
                observed = observed * 0.92 + accepted;
            }
            return;
        }
        if (cooldown > 0) --cooldown;
        if (rows == streams) root_ms = 0.85 * root_ms + 0.15 * std::min(ms, 1.5 * root_ms);
        else scale[tree] = 0.85 * scale[tree] + 0.15 * std::clamp(ms / prior(rows, tree), 0.65, 1.6);
        if (!tried) return;
        predicted = predicted * 0.92 + mass;
        observed = observed * 0.92 + accepted;
        tokens = tokens * 0.90 + 1 + accepted;
        elapsed = elapsed * 0.90 + ms + draft_ms;
        // Include paid but discarded drafts. Only this request backs off.
        if (++probes >= 6 && tokens * root_ms < 0.98 * elapsed) {
            cooldown = backoff;
            backoff = std::min(384, backoff * 2);
            probes = 0;
            tokens = elapsed = 0;
        } else if (probes >= 6 && tokens * root_ms > elapsed) backoff = 12;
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

// Explicit quoted substitutions and a fenced source block supply a
// possible continuation. Replace whole names simultaneously.
inline std::string fenced_edit_draft(std::string_view prompt) {
    const size_t start = prompt.find("\n```");
    if (start == prompt.npos) return {};
    const size_t end = prompt.find("\n```", start + 4);
    if (end == prompt.npos) return {};
    const auto source = prompt.substr(start + 1, end + 3 - start); // retain both fences
    const auto instructions = prompt.substr(0, start);
    const auto ident = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    std::unordered_map<std::string_view, std::string_view> edits;
    for (size_t i = 0; i < instructions.size();) {
        const char quote = instructions[i++];
        if (quote != '`' && quote != '"' && quote != '\'') continue;
        const auto name = [&]() -> std::string_view {
            const size_t a = i;
            while (i < instructions.size() && ident(instructions[i])) ++i;
            if (a == i || i == instructions.size() || instructions[i] != quote) return {};
            const auto word = instructions.substr(a, i - a);
            ++i;
            return word;
        };
        const auto from = name();
        if (from.empty()) continue;
        const auto link = instructions.substr(i);
        if (link.starts_with(" to ") || link.starts_with(" -> ") || link.starts_with(" => ")) i += 4;
        else if (link.starts_with(" with ")) i += 6;
        else continue;
        if (i == instructions.size() || instructions[i] != quote) continue;
        ++i;
        const auto to = name();
        if (to.empty() || to.size() > 128 || edits.size() == 32 || !edits.emplace(from, to).second) return {};
    }
    if (edits.empty()) return {};
    std::string out(source.substr(0, source.find('\n') + 1));
    for (size_t i = out.size(); i < source.size();) {
        if (!ident(source[i])) {
            out += source[i++];
            continue;
        }
        const size_t begin = i;
        while (i < source.size() && ident(source[i])) ++i;
        const auto word = source.substr(begin, i - begin);
        const auto it = edits.find(word);
        out += it == edits.end() ? word : it->second;
        if (out.size() > 2 * source.size()) return {};
    }
    if (out == source) return {};
    return out;
}

// ============================================================================
// 5. Adaptive Exact Copy & Predicted-Outputs Drafter (8 -> 16 -> 32 -> 64 rows)
//    Indexes 4-gram occurrences across prompt + generated tokens +
//    optional OpenAI `prediction` tokens; widens exponentially on full hits!
// ============================================================================
class CopyPredictionDrafter {
public:
    static constexpr int    kGram          = 4;
    static constexpr int32_t kMaxCopyWidth = 63; // root + 63 = 64 verify rows
    static constexpr size_t kMaxOccPerGram = 8;

    void reset() {
        source_.clear();
        prediction_.clear();
        predicted_at_ = 0;
        index_.clear();
        edits_.clear();
        pending_ = {};
        consecutive_misses_ = 0;
        current_width_ = 8;
        proposal_len_ = 0;
        resume_at_size_ = 0;
    }

    void add_source_tokens(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        // Prediction hints are untrusted. Reject an invalid span as a unit
        // so that neither a copy nor a read-only continuation can return it.
        const size_t old_sz = source_.size();
        if (n > size_t(std::numeric_limits<int32_t>::max()) - old_sz ||
            std::any_of(toks, toks + n, [](int32_t t) { return t < 0 || t >= kVocabSize; })) {
            prediction_.clear();
            pending_ = {};
            proposal_len_ = 0;
            resume_at_size_ = 0;
            return;
        }
        if (!prediction_.empty()) {
            if (n >= prediction_.size() - predicted_at_ ||
                !std::equal(toks, toks + n, prediction_.data() + predicted_at_))
                prediction_.clear();
            else
                predicted_at_ += n;
        }
        source_.insert(source_.end(), toks, toks + n);
        for (auto& p : pending_) if (p.accepted) observe_correction(p);
        if (source_.size() < static_cast<size_t>(kGram)) return;
        const size_t start = (old_sz >= static_cast<size_t>(kGram - 1)) ? (old_sz - (kGram - 1)) : 0u;
        for (size_t i = start; i + static_cast<size_t>(kGram) <= source_.size(); ++i) {
            auto& occ = index_[gram_hash(source_.data() + i)];
            if (occ.size() >= kMaxOccPerGram) occ.erase(occ.begin());
            occ.push_back(static_cast<int32_t>(i));
        }
    }

    // Keep this prediction separate from history. A single mismatch,
    // including a correction after a full hit, cancels its continuation.
    void set_prediction(std::vector<int32_t> ids, int32_t first) {
        prediction_.clear();
        if (ids.size() <= 1 || ids.front() != first ||
            std::any_of(ids.begin(), ids.end(), [](int32_t t) { return t < 0 || t >= kVocabSize; })) return;
        prediction_ = std::move(ids);
        predicted_at_ = 1;
    }

    // DFlash can probe an unverified leaf without changing which copy
    // proposal will receive the next verifier outcome.
    std::vector<int32_t> continuation(const int32_t* tail, size_t tail_len, int32_t max_len) const {
        if (max_len <= 0) return {};
        return splice(match(tail, tail_len, kGram), std::min(max_len, kMaxCopyWidth), nullptr);
    }

    std::vector<int32_t> propose_copy(const int32_t* tail, size_t tail_len, int32_t max_len = -1) {
        proposal_len_ = 0;
        if (!tail || !tail_len) return {};
        if (!prediction_.empty()) {
            const size_t limit = max_len > 0 ? std::min(max_len, kMaxCopyWidth) : kMaxCopyWidth;
            return {prediction_.begin() + predicted_at_,
                    prediction_.begin() + std::min(predicted_at_ + limit, prediction_.size())};
        }
        int32_t cap = (max_len > 0) ? std::min(max_len, current_width_) : current_width_;
        int32_t pos;
        if (resume_at_size_ && resume_at_size_ == source_.size()) {
            // Probe past a single-token correction after a long verified run.
            pos = resume_pos_;
            cap = std::min(cap, 8);
        } else {
            const int need = kGram << std::min(consecutive_misses_, 3);
            pos = match(tail, tail_len, need);
        }
        auto out = splice(pos, cap, offsets_.data());
        proposal_len_ = static_cast<int32_t>(out.size());
        proposal_end_ = source_.size();
        std::copy(out.begin(), out.end(), proposal_.begin());
        return out;
    }

    void record_outcome(int32_t proposed, int32_t accepted) noexcept {
        // An explicitly positioned prediction has no offset in source_.
        // Only a normal copy proposal participates in adaptive edit learning.
        if (proposed <= 0 || !prediction_.empty()) return;
        resume_at_size_ = 0;
        // The scheduler can truncate the proposal to fit its tree. A
        // mismatch inside an inserted replacement has no raw source offset.
        const bool valid = proposed <= proposal_len_ && accepted >= 0 &&
                           accepted < proposed && source_.size() == proposal_end_;
        const int32_t mismatch = valid ? offsets_[accepted] : -1;
        proposal_len_ = 0;
        if (proposed >= 4 && accepted >= 2 && mismatch >= 0) {
            for (auto& p : pending_) {
                if (p.accepted) continue;
                p.old = static_cast<size_t>(mismatch);
                p.before = source_.size();
                p.accepted = accepted;
                std::copy_n(proposal_.begin(), accepted, p.prefix.begin());
                break;
            }
        }
        if (accepted >= proposed) {
            consecutive_misses_ = 0;
            if (current_width_ < 16)      current_width_ = 16;
            else if (current_width_ < 32) current_width_ = 32;
            else                          current_width_ = kMaxCopyWidth;
        } else if (accepted >= kGram && mismatch >= 0) {
            consecutive_misses_ = 0;
            resume_pos_ = mismatch + 1;
            if (static_cast<size_t>(resume_pos_) + 8u <= source_.size())
                resume_at_size_ = source_.size() + accepted + 1;
        } else {
            consecutive_misses_ = std::min(consecutive_misses_ + 1, 4);
            current_width_ = 8;
        }
    }

    int32_t current_width() const noexcept { return current_width_; }

private:
    struct Pending {
        size_t old = 0, before = 0;
        int32_t accepted = 0;
        std::array<int32_t, kMaxCopyWidth> prefix{};
    };
    struct Edit {
        size_t old, replacement;
        size_t removed, inserted;
    };

    void observe_correction(Pending& p) {
        // record_outcome precedes appending the accepted prefix and the
        // target correction. Use only actual emissions to realign the two
        // sides, and keep all source reads before the original proposal end.
        const size_t actual = p.before + p.accepted;
        if (source_.size() < actual + 4) return;
        const int32_t* s = source_.data();
        if (!std::equal(s + p.before, s + actual, p.prefix.begin()) || s[actual] == s[p.old]) {
            p.accepted = 0;
            return;
        }
        for (size_t added = 1; added <= 3; ++added) {
            if (actual + added + 3 > source_.size()) return;
            for (size_t removed = 1; removed <= 3 && p.old + removed + 3 <= p.before; ++removed) {
                if (!std::equal(s + actual + added, s + actual + added + 3, s + p.old + removed))
                    continue;
                // The source is append-only. Indices remain valid across
                // reallocations, and resetting the slot discards every edit.
                const Edit edit{p.old, actual, removed, added};
                edits_[edit_key(s[p.old - 1], s[p.old])] = edit;
                // Identifiers recur after different operators. Also try the
                // latest spelling when the exact left context is unseen.
                edits_[edit_key(-1, s[p.old])] = edit;
                consecutive_misses_ = 0; // realignment restores the four-token match threshold
                p.accepted = 0;
                return;
            }
        }
        p.accepted = 0;
    }

    int32_t match(const int32_t* tail, size_t tail_len, int need) const {
        if (!tail || tail_len < size_t(need) || source_.size() <= kGram) return -1;
        const auto it = index_.find(gram_hash(tail + tail_len - kGram));
        if (it == index_.end()) return -1;
        int32_t best = -1;
        int best_len = need;
        const int max_check = static_cast<int>(std::min<size_t>(tail_len, 64));
        for (int32_t pos : it->second) {
            const int32_t end = pos + kGram;
            if (static_cast<size_t>(end) >= source_.size()) continue;
            int matched = 0;
            while (matched < max_check && matched < end &&
                   source_[end - 1 - matched] == tail[tail_len - 1 - matched]) ++matched;
            if (matched >= best_len) {
                best_len = matched;
                best = end;
            }
        }
        return best;
    }

    static uint64_t edit_key(int32_t prev, int32_t token) noexcept {
        return (uint64_t(uint32_t(prev)) << 32) | uint32_t(token);
    }

    std::vector<int32_t> splice(int32_t start, int32_t cap, int32_t* offsets) const {
        if (start < 0) return {};
        std::vector<int32_t> out;
        out.reserve(cap);
        const int32_t* s = source_.data();
        for (size_t i = start; i < source_.size() && out.size() < size_t(cap);) {
            auto it = edits_.find(edit_key(s[i - 1], s[i]));
            if (it == edits_.end()) it = edits_.find(edit_key(-1, s[i]));
            if (it != edits_.end()) {
                const auto& e = it->second;
                if (i + e.removed <= source_.size() && std::equal(s + i, s + i + e.removed, s + e.old)) {
                    for (size_t j = 0; j < e.inserted && out.size() < size_t(cap); ++j) {
                        if (offsets) offsets[out.size()] = -1;
                        out.push_back(s[e.replacement + j]);
                    }
                    i += e.removed;
                    continue;
                }
            }
            if (offsets) offsets[out.size()] = static_cast<int32_t>(i);
            out.push_back(s[i++]);
        }
        return out;
    }

    static uint64_t gram_hash(const int32_t* p) noexcept {
        uint64_t h = 0xCBF29CE484222325ULL;
        for (int i = 0; i < kGram; ++i) {
            h ^= static_cast<uint32_t>(p[i]);
            h *= 0x100000001B3ULL;
        }
        return h;
    }

    std::vector<int32_t> source_, prediction_;
    size_t predicted_at_ = 0;
    std::unordered_map<uint64_t, std::vector<int32_t>> index_;
    int     consecutive_misses_ = 0;
    int32_t current_width_      = 8;
    // At most two prior corrections can still need suffix tokens when a
    // new eligible mismatch arrives (each such step emits at least three).
    std::array<Pending, 3> pending_{};
    std::unordered_map<uint64_t, Edit> edits_;
    std::array<int32_t, kMaxCopyWidth> offsets_{}, proposal_{};
    int32_t proposal_len_ = 0;
    size_t proposal_end_ = 0;
    int32_t resume_pos_ = -1;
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
