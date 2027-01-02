#pragma once

#include "sf_config.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace sf::spec {

// A draft column is an index into the original target vocabulary. Build two
// static orders once per tokenizer. Only IDs are materialized, never weights.
// The request-local union is rebuilt from the committed history on each use,
// so a reused slot or a radix restore cannot inherit another request's words.
class DraftVocabulary {
public:
    static constexpr uint32_t kDefaultRows = 81920;
    static constexpr uint32_t kDynamicRows = 2048;

    template<class Tokenizer>
    void init(const Tokenizer& tok, uint32_t rows, int32_t* tables) {
        rows_ = rows;
        if (!tables || (rows != 65536 && rows != kDefaultRows)) {
            rows_ = 0;
            return;
        }
        flags_.assign(kVocabSize, 0);
        for (int id = 0; id < kVocabSize; ++id) {
            if (id >= kBaseBpeVocabSize || tok.is_special_token(id)) flags_[id] = kSpecial;
            else if (contains_han(tok.token_bytes(id))) flags_[id] = kHan;
        }
        for (unsigned tier = 0; tier < 2; ++tier) {
            int32_t* dst = tables + stride() * tier;
            uint32_t n = 0;
            const uint8_t bit = 1u << tier;
            auto select = [&](int id) {
                if (n < rows && !(flags_[id] & bit)) {
                    flags_[id] |= bit;
                    dst[n++] = id;
                }
            };
            // BPE IDs are merge ranks. Preserve special tokens, single bytes,
            // and the earliest punctuation, Latin and code fragments in both.
            for (int id = 0; id < kVocabSize; ++id)
                if (id < 256 || (flags_[id] & kSpecial)) select(id);
            if (tier == 1) {
                const uint32_t han_end = n + rows * 7 / 16;
                for (int id = 0; id < kBaseBpeVocabSize && n < han_end; ++id)
                    if ((flags_[id] & kHan) && tok.token_bytes(id).size() <= 12) select(id);
                for (int id = 0; id < kBaseBpeVocabSize && n < han_end; ++id)
                    if (flags_[id] & kHan) select(id);
                // Retain punctuation and upper-case abbreviations even
                // beyond the common Latin range in mixed code and text.
                const uint32_t syntax_end = n + 4096;
                for (int id = 40000; id < kBaseBpeVocabSize && n < syntax_end; ++id)
                    if (syntax(tok.token_bytes(id))) select(id);
            }
            for (int id = 0; id < kBaseBpeVocabSize && n < rows; ++id) select(id);
            std::sort(dst, dst + rows);
        }
    }

    struct Selection {
        uint32_t offset = 0, count = 0; // zero count requests the full head
    };

    Selection project(std::span<const int32_t> history, int emitted, int32_t* tables) {
        if (!rows_ || history.empty()) return {};
        // Prefer script evidence from the current turn over earlier documents.
        const auto tail = history.last(std::min<size_t>(128, history.size()));
        unsigned tier = 0;
        for (int id : tail) {
            if (uint32_t(id) >= kVocabSize) return {};
            if (flags_[id] & kHan) tier = 1;
        }
        const uint8_t bit = 1u << tier;
        const uint32_t offset = tier * stride();
        auto* dynamic = tables + offset + rows_;
        const size_t window = std::min<size_t>({history.size(), 32, size_t(std::max(0, emitted))});
        const size_t begin = history.size() > 8192 ? history.size() - 8192 : 0;
        uint32_t count = 0;
        unsigned misses = 0;
        // Count a miss only the first time a generated token would have been
        // absent. A word already present in the prompt belongs to the union.
        for (size_t i = history.size(); i > begin && count < kDynamicRows; --i) {
            const auto id = uint32_t(history[i - 1]);
            if (id >= kVocabSize || (flags_[id] & (bit | kDynamic))) continue;
            flags_[id] |= kDynamic;
            dynamic[count++] = int32_t(id);
            if (i > history.size() - window) {
                const auto prior = history.subspan(begin, history.size() - window - begin);
                misses += std::find(prior.begin(), prior.end(), int(id)) == prior.end();
            }
        }
        for (uint32_t i = 0; i < count; ++i) flags_[dynamic[i]] &= ~kDynamic;
        // Four absent words in a 32-ID window signal an unsupported script
        // or domain shift. Re-evaluate after each new accepted burst.
        if (misses >= 4) return {};
        return {offset, rows_ + count};
    }

    struct History {
        std::span<const int32_t> tokens;
        int emitted;
    };

    Selection project_multi(std::span<const History> slots, int32_t* tables) {
        if (!rows_ || slots.empty()) return {};
        unsigned tier = 0;
        size_t longest = 0;
        for (auto [tokens, emitted] : slots) {
            if (tokens.empty()) return {};
            longest = std::max(longest, tokens.size());
            for (int id : tokens.last(std::min<size_t>(128, tokens.size()))) {
                if (uint32_t(id) >= kVocabSize) return {};
                if (flags_[id] & kHan) tier = 1;
            }
        }
        const uint8_t bit = 1u << tier;
        // A word from a different request must not hide a local miss.
        for (auto [tokens, emitted] : slots) {
            auto recent = tokens.last(std::min<size_t>(8192, tokens.size()));
            const auto window = std::min<size_t>(recent.size(), std::clamp(emitted, 0, 32));
            unsigned misses = 0;
            for (auto it = recent.end() - window; it != recent.end(); ++it) {
                if (!(flags_[*it] & bit) && std::find(recent.begin(), it, *it) == it &&
                    ++misses >= 4) return {};
            }
        }
        const uint32_t offset = tier * stride();
        auto* dynamic = tables + offset + rows_;
        uint32_t count = 0;
        // Visit all slots at the same recency before spending capacity on older IDs.
        for (size_t i = 1; i <= std::min<size_t>(8192, longest) && count < kDynamicRows; ++i) {
            for (auto [tokens, emitted] : slots) {
                if (tokens.size() < i) continue;
                const auto id = uint32_t(tokens[tokens.size() - i]);
                if (id >= kVocabSize || (flags_[id] & (bit | kDynamic))) continue;
                flags_[id] |= kDynamic;
                dynamic[count++] = int32_t(id);
                if (count == kDynamicRows) break;
            }
        }
        for (uint32_t i = 0; i < count; ++i) flags_[dynamic[i]] &= ~kDynamic;
        return {offset, rows_ + count};
    }

    uint32_t stride() const { return rows_ + kDynamicRows; }
    bool enabled() const { return rows_ != 0; }

private:
    static constexpr uint8_t kHan = 4, kSpecial = 8, kDynamic = 16;
    static bool syntax(std::string_view s) {
        if (s.empty() || s.size() > 12) return false;
        for (size_t i = 0; i < s.size(); ++i) {
            const auto c = uint8_t(s[i]);
            if (c < 128) {
                if (c >= 'a' && c <= 'z') return false;
            } else if ((c == 0xe3 || c == 0xef) && i + 2 < s.size() &&
                       (uint8_t(s[i+1]) == 0x80 || uint8_t(s[i+1]) == 0xbc)) {
                i += 2;
            } else return false;
        }
        return true;
    }

    // BPE tokens may contain partial UTF-8. Only complete three-byte Han
    // codepoints count as script evidence. Unmatched bytes retain BPE order.
    static bool contains_han(std::string_view s) {
        for (size_t i = 0; i + 2 < s.size(); ++i) {
            const auto a = uint8_t(s[i]), b = uint8_t(s[i + 1]), c = uint8_t(s[i + 2]);
            if (a >= 0xe3 && a <= 0xe9 && (b & 0xc0) == 0x80 && (c & 0xc0) == 0x80 &&
                (a > 0xe3 || b >= 0x90)) return true;
        }
        return false;
    }
    uint32_t rows_ = 0;
    std::vector<uint8_t> flags_;
};

} // namespace sf::spec
