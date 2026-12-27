#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// On-disk equivalent of sf_pack_moe_ll12 (pitch=0) and sf_moe_ll12.
// All operations use integer BF16 payloads, even for subnormals and NaNs.
namespace sf::pack::ll12 {
static_assert(std::endian::native == std::endian::little);
inline constexpr size_t words = 256, bytes = 384;

inline bool encode_tile(const uint16_t* src, uint8_t* dst, std::vector<uint8_t>& side, size_t tile) {
    if (side.size() > UINT32_MAX - words * 2) return false;
    const uint32_t start = static_cast<uint32_t>(side.size());
    for (unsigned lane = 0; lane < 32; ++lane) {
        uint32_t code = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned index = lane * 8 + j;
            const uint16_t w = src[index];
            const unsigned exp = (w >> 7) & 255;
            dst[lane * 8 + (j & 1) * 4 + j / 2] = ((w >> 8) & 128) | (w & 127);
            unsigned nib = exp - 110;
            if (nib >= 15) [[unlikely]] {
                nib = 15;
                side.push_back(static_cast<uint8_t>(index));
                side.push_back(static_cast<uint8_t>(exp));
            }
            code |= nib << (4 * j);
        }
        std::memcpy(dst + 256 + lane * 4, &code, 4);
    }
    const uint32_t off = side.size() == start ? 0 : start;
    std::memcpy(side.data() + tile * 4, &off, 4);
    return true;
}

// Prove that each escape walk terminates inside this tensor, even when an
// invalid pack has a consistent checksum. No heap allocation or BF16 copy.
inline bool valid_side(const uint8_t* main, size_t tiles, const uint8_t* side, size_t length) {
    if (tiles > length / 4) return false;
    size_t cursor = tiles * 4;
    for (size_t t = 0; t < tiles; ++t) {
        uint32_t off;
        std::memcpy(&off, side + t * 4, 4);
        const auto* codes = main + t * bytes + 256;
        if (!off) {
            uint64_t found = 0;
            for (unsigned i = 0; i < 128; i += 8) {
                uint64_t n;
                std::memcpy(&n, codes + i, 8);
                n &= n >> 1;
                found |= n & (n >> 2);
            }
            if (found & 0x1111111111111111ULL) return false;
            continue;
        }
        if (off != cursor) return false;
        for (unsigned lane = 0; lane < 32; ++lane) {
            uint32_t n;
            std::memcpy(&n, codes + lane * 4, 4);
            n &= n >> 1;
            uint32_t mask = n & (n >> 2) & 0x11111111u;
            while (mask) {
                const unsigned j = lane * 8 + std::countr_zero(mask) / 4;
                if (cursor + 2 > length || side[cursor] != j) return false;
                cursor += 2;
                mask &= mask - 1;
            }
        }
        if (cursor == off) return false;
    }
    return cursor == length;
}

// Offsets are tensor-relative. The writer emits lists in tile/lane order.
// Each pair contains the tile-local word index and its original exponent.
inline bool decode_tile(const uint8_t* src, const std::vector<uint8_t>& side, uint16_t* dst, size_t tile) {
    if (tile >= side.size() / 4) return false;
    uint32_t off;
    std::memcpy(&off, side.data() + tile * 4, 4);
    uint32_t has_escape = 0;
    for (unsigned lane = 0; lane < 32; ++lane) {
        uint32_t code, even, odd;
        std::memcpy(&even, src + lane * 8, 4);
        std::memcpy(&odd, src + lane * 8 + 4, 4);
        std::memcpy(&code, src + 256 + lane * 4, 4);
        const uint32_t mask = code & (code >> 1);
        has_escape |= mask & (mask >> 2) & 0x11111111u;
        for (unsigned pair = 0; pair < 4; ++pair) {
            // Reconstruct the same packed pair as sf_moe_ll12.
            const uint32_t sm = (even & 255u) | ((odd & 255u) << 16);
            const uint32_t exp = (code & 15u) | ((code & 240u) << 12);
            const uint32_t val = sm + (sm & 0x00800080u) * 255u + ((exp + 0x006e006eu) << 7);
            std::memcpy(dst + lane * 8 + pair * 2, &val, 4);
            even >>= 8;
            odd >>= 8;
            code >>= 8;
        }
    }
    // 125 denotes escape before applying the original exponent.
    if ((off != 0) != (has_escape != 0)) return false;
    if (off) {
        for (unsigned j = 0; j < words; ++j) {
            if (((dst[j] >> 7) & 255) != 125) continue;
            if (size_t(off) + 2 > side.size() || side[off] != j) return false;
            dst[j] = (dst[j] & 0x807f) | (uint16_t(side[off + 1]) << 7);
            off += 2;
        }
    }
    return true;
}

inline bool encode(const uint16_t* raw, size_t elements, uint8_t* main, std::vector<uint8_t>& side) {
    if (elements % words) return false;
    side.assign(elements / words * 4, 0);
    for (size_t t = 0; t < elements / words; ++t)
        if (!encode_tile(raw + words*t, main + bytes*t, side, t)) return false;
    return true;
}

inline bool decode(const uint8_t* main, const std::vector<uint8_t>& side, uint16_t* raw, size_t elements) {
    if (elements % words) return false;
    for (size_t t = 0; t < elements / words; ++t)
        if (!decode_tile(main + bytes*t, side, raw + words*t, t)) return false;
    return true;
}
} // namespace sf::pack::ll12
