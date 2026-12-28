#pragma once

#include "sf_spec.hpp"
#include <span>

namespace sf::spec {

// Multi-order exact suffix index, adapted from Blackwell's suffix_automaton.
// Fixed capacity bounds memory for million-token histories. Each six-way
// bucket stores end offsets only. Verify the match against the original IDs
// before trusting a hash hit. Only committed input is appended.
class SuffixAutomaton {
    static constexpr int kOrders[] = {12, 6, 3};
    static constexpr int kWays = 6;
    static constexpr size_t kMask = 16383;
    using Bucket = std::array<uint32_t, kWays>;
    std::array<std::vector<Bucket>, 3> tables_;
    std::vector<int32_t> history_;
    uint32_t cursor_ = 0;

    template<typename Read>
    static size_t bucket(Read at, uint32_t end, int n) {
        uint64_t key = 0xcbf29ce484222325ULL;
        for (int i = 1; i <= n; ++i)
            key = (key ^ uint32_t(at(end - i))) * 0x100000001b3ULL;
        return (key ^ (key >> 32)) & kMask;
    }

public:
    struct Match {
        uint32_t next = 0;
        int order = 0; // actual number of matching tokens
        std::vector<int32_t> tokens;
    };

    void append(std::span<const int32_t> tokens) {
        if (tokens.empty()) return;
        if (tables_[0].empty()) {
            for (auto& table : tables_) table.resize(kMask + 1);
            history_.reserve(tokens.size() + 256);
        }
        const auto at = [&](size_t i) { return history_[i]; };
        for (int32_t tok : tokens) {
            if (cursor_)
                cursor_ = cursor_ < history_.size() && history_[cursor_] == tok ? cursor_ + 1 : 0;
            history_.push_back(tok);
            const auto end = uint32_t(history_.size());
            for (int t = 0; t < 3; ++t) {
                if (end < uint32_t(kOrders[t])) continue;
                auto& hits = tables_[t][bucket(at, end, kOrders[t])];
                for (int j = kWays - 1; j > 0; --j) hits[j] = hits[j - 1];
                hits[0] = end;
            }
        }
    }

    // A hypothetical prefix can include any path, including a neural
    // alternative. It never mutates the lock or becomes a training example.
    Match propose_after(std::span<const int32_t> extra, int limit) const {
        Match best;
        const auto base = uint32_t(history_.size()), len = base + uint32_t(extra.size());
        if (!base || len < 4 || limit <= 0) return best;
        const auto at = [&](size_t i) { return i < base ? history_[i] : extra[i - base]; };
        auto consider = [&](uint32_t end) {
            if (!end || end >= len) return;
            int overlap = 0;
            while (overlap < 64 && uint32_t(overlap) < end &&
                   at(end - 1 - overlap) == at(len - 1 - overlap)) ++overlap;
            if (overlap >= 3 && overlap > best.order) {
                best.order = overlap;
                best.next = end;
            }
        };
        if (cursor_) {
            auto next = cursor_;
            for (uint32_t i = 0; i < extra.size() && next; ++i)
                next = next < base + i && at(next) == extra[i] ? next + 1 : 0;
            consider(next);
        }
        if (best.order < 6) {
            for (int t = 0; t < 3; ++t) {
                if (len < uint32_t(kOrders[t])) continue;
                for (uint32_t end : tables_[t][bucket(at, len, kOrders[t])]) consider(end);
            }
        }
        if (!best.next) return best;
        // Repeat a periodic overlap only on strong matches. A spurious
        // trigram can propose a fork but must never trigger a 64-row pass.
        const uint32_t span = len - best.next;
        const uint32_t n = std::min<uint32_t>(limit, best.order >= 12 ? 63u : std::min(span, 12u));
        for (uint32_t i = 0; i < n; ++i) best.tokens.push_back(at(best.next + i % span));
        return best;
    }

    Match propose(int limit) {
        auto m = propose_after({}, limit);
        cursor_ = m.order >= 6 ? m.next : 0;
        return m;
    }

    // Insert a continuation at high-mass interior nodes, including alternate
    // second words. Preserve parent-before-child order when reranking. An
    // existing child may inherit support, but never duplicate a sibling.
    template<class Node>
    void graft(std::vector<Node>& ranked, int cap) const {
        if (ranked.size() < 2 || cap <= 1) return;
        const size_t frontier = std::min<size_t>(ranked.size(), 6);
        bool changed = false;
        for (size_t i = 0; i < frontier; ++i) {
            if (ranked[i].mass < .10f) continue;
            int32_t path[6];
            int depth = 0;
            for (int r = int(i) + 1; r; r = ranked[r - 1].parent)
                path[depth++] = ranked[r - 1].token;
            std::reverse(path, path + depth);
            const auto fork = propose_after({path, size_t(depth)}, 3);
            if (fork.order < 4 && (fork.order < 3 || depth != 2)) continue;
            float mass = ranked[i].mass;
            int parent = int(i) + 1;
            for (int token : fork.tokens) {
                mass *= fork.order >= 8 ? .82f : fork.order >= 5 ? .55f : .25f;
                if (mass < .045f) break;
                const auto child = std::find_if(ranked.begin(), ranked.end(), [&](const Node& node) {
                    return node.parent == parent && node.token == token;
                });
                if (child == ranked.end()) {
                    ranked.push_back({parent, token, mass, kDraftSam});
                    parent = int(ranked.size());
                    changed = true;
                } else {
                    parent = int(child - ranked.begin()) + 1;
                    mass = std::min(mass, child->mass);
                }
            }
        }
        if (!changed) return;
        std::vector<int> order(ranked.size()), index(ranked.size() + 1);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return ranked[a].mass > ranked[b].mass;
        });
        std::vector<Node> result;
        for (int old : order) {
            if (int(result.size()) >= cap - 1) break;
            Node node = ranked[old];
            node.parent = index[node.parent];
            result.push_back(node);
            index[old + 1] = int(result.size());
        }
        ranked.swap(result);
    }
};

} // namespace sf::spec
