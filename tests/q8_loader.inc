// Tiny zero-copy packs exercise the real two-MTLBuffer attachment path.
// Optional on-disk model checks are CPU-only, without prewarming tensor data.
#include "pack/sf_tokenizer.hpp"
#include <unistd.h>

namespace q8_loader_test {
using namespace sf::pack;

struct TinyPack {
    char path[64] = "build/sf-q8-fixture-XXXXXX";
    int fd = mkstemp(path);
    ~TinyPack() {
        if (fd >= 0) {
            close(fd);
            unlink(path);
        }
    }

    bool write(const SfTensorDesc& d, bool draft = false) const {
        SfPackHeader h{};
        std::memcpy(h.magic, kSfPackMagic, 8);
        h.version = kSfPackVersion;
        h.pack_kind = draft ? SF_PACK_KIND_DFLASH2_DRAFT : SF_PACK_KIND_QWEN4_TARGET;
        h.flags = draft ? SF_PACK_FLAG_HAS_DFLASH2 | SF_PACK_FLAG_FULL_BF16
                        : SF_PACK_FLAG_QUANT_AFFINE | SF_PACK_FLAG_HAS_G15D_SWIZZLE;
        h.default_quant_bits = draft ? 16 : 8;
        h.default_group_size = d.group_size;
        h.num_tensors = 1;
        h.table_offset = sizeof(h);
        h.data_offset = kSfPackPageAlign;
        h.total_file_bytes = kSfPackPageAlign * 2;
        uint8_t table[96 + sizeof(d)];
        std::memcpy(table, &h, 96);
        std::memcpy(table + 96, &d, sizeof(d));
        sf_sha256_bytes(table, sizeof(table), h.table_sha256);
        return fd >= 0 && ftruncate(fd, h.total_file_bytes) == 0 &&
               pwrite(fd, &h, sizeof(h), 0) == ssize_t(sizeof(h)) &&
               pwrite(fd, &d, sizeof(d), sizeof(h)) == ssize_t(sizeof(d));
    }
};

static bool tiny_packs() {
    TinyPack target, draft;
    SfTensorDesc q{};
    std::strcpy(q.name, "lm_head");
    q.role = SF_ROLE_LM_HEAD;
    q.layer_idx = q.sub_idx = -1;
    q.dtype = SF_DTYPE_Q8_AFFINE;
    q.flags = SF_TENSOR_FLAG_INTERLEAVED_SB | SF_TENSOR_FLAG_HAS_SWIZZLE;
    q.group_size = 64;
    q.ndim = 2;
    q.shape[0] = 8;
    q.shape[1] = 128;
    q.data_offset = kSfPackPageAlign;
    q.data_nbytes = 1024;
    q.sb_offset = kSfPackPageAlign + 1024;
    q.sb_nbytes = 64;
    q.swizzled_offset = kSfPackPageAlign + 1280;
    q.swizzled_nbytes = 1024;
    SfTensorDesc f{};
    std::strcpy(f.name, "dflash.fc");
    f.role = SF_ROLE_DFLASH_FC;
    f.layer_idx = f.sub_idx = -1;
    f.dtype = SF_DTYPE_BF16;
    f.ndim = 2;
    f.shape[0] = 8;
    f.shape[1] = 128;
    f.data_offset = kSfPackPageAlign;
    f.data_nbytes = 2048;
    if (!target.write(q) || !draft.write(f, true)) return false;

    std::string error;
    SfMmapLoader loader;
    SfLoadOptions opts;
    opts.allow_autopack = false;
    opts.draft_model_path = draft.path;
    auto dev = MTLCreateSystemDefaultDevice();
    if (!dev || !loader.open(target.path, dev, opts, &error)) {
        std::fprintf(stderr, "Tiny Q8 loader: %s\n", error.c_str());
        return false;
    }
    const auto& head = loader.get(-1, SF_ROLE_LM_HEAD);
    const auto& fc = loader.get(-1, SF_ROLE_DFLASH_FC);
    if (loader.has_mtp() || !loader.has_dflash2() || loader.is_full_bf16() ||
        !head.has_swizzle() || head.quant_bits != 8 || fc.quant_bits != 16 ||
        !head.metal_buffer() || !fc.metal_buffer() || head.metal_buffer() == fc.metal_buffer() ||
        head.metal_buffer() != loader.metal_buffer() || fc.metal_buffer() != loader.draft_metal_buffer() ||
        loader.attach_draft(draft.path)) return false;
    loader.close();
    opts.draft_model_path = nullptr;
    if (!loader.open_cpu_only(target.path, opts) || loader.attach_draft(target.path) ||
        loader.has_dflash2()) return false;
    loader.close();
    for (uint32_t bits : {4u, 8u}) {
        for (uint32_t g : {32u, 64u, 128u}) {
            q.dtype = bits == 8 ? SF_DTYPE_Q8_AFFINE : SF_DTYPE_Q4_AFFINE;
            q.data_nbytes = q.swizzled_nbytes = 8 * 128 * bits / 8;
            q.group_size = g;
            q.sb_nbytes = 8 * 128 / g * 4;
            if (!target.write(q) || !loader.open_cpu_only(target.path, opts)) return false;
            loader.close();
        }
    }
    auto rejects = [&](auto alter) {
        auto bad = q;
        alter(bad);
        return target.write(bad) && !loader.open_cpu_only(target.path, opts);
    };
    return rejects([](auto& d) { --d.data_nbytes; }) &&
           rejects([](auto& d) { --d.sb_nbytes; }) &&
           rejects([](auto& d) { --d.swizzled_nbytes; }) &&
           rejects([](auto& d) { d.group_size = 0; }) &&
           rejects([](auto& d) { d.shape[0] = UINT64_MAX; }) &&
           rejects([](auto& d) { d.role = SF_ROLE_PLE_SHARD; });
}

static bool check_cpu_pack(const char* path, const char* draft) {
    SfMmapLoader loader;
    SfLoadOptions opts;
    opts.allow_autopack = false;
    opts.draft_model_path = draft;
    std::string error;
    if (!loader.open_cpu_only(path, opts, &error)) {
        std::fprintf(stderr, "Q8 metadata: %s\n", error.c_str());
        return false;
    }
    const auto& ple = loader.get(1, SF_ROLE_PLE_SHARD);
    const auto& head = loader.get(-1, SF_ROLE_LM_HEAD);
    if (loader.has_mtp() || loader.is_full_bf16() || !loader.is_quant_affine() ||
        loader.metal_buffer() || loader.draft_metal_buffer() ||
        ple.quant_bits != 8 || ple.group_size != 64 || ple.has_swizzle() ||
        head.quant_bits != 8 || !head.has_swizzle()) return false;
    if (draft && (!loader.has_dflash2() || loader.get(-1, SF_ROLE_DFLASH_FC).quant_bits != 16))
        return false;
    const auto& last = loader.get(1, SF_ROLE_PLE_SHARD, sf::kPleNumShards - 1);
    if (!last.has_sb() || last.data_offset + last.data_nbytes != ple.data_offset + ple.data_nbytes ||
        last.sb_offset + last.sb_nbytes != ple.sb_offset + ple.sb_nbytes) return false;
    for (int l = 0; l < sf::kNumLayers; ++l) {
        for (auto role : {SF_ROLE_MOE_EXPERTS_GATE_UP, SF_ROLE_MOE_EXPERTS_DOWN}) {
            const auto& w = loader.get(l, role);
            if (w.quant_bits != 8 || w.group_size != 64 || w.has_swizzle() || !w.has_sb())
                return false;
        }
    }
    std::puts("[PASS] AtomicChat Q8 CPU-only metadata, 80 row-major MoE tensors, final PLE shard, no MTP");
    return true;
}
} // namespace q8_loader_test

static bool run_q8_loader_tests() {
    if (!q8_loader_test::tiny_packs()) return false;
    std::puts("[PASS] Tiny Q8 + BF16 draft Metal ownership, affine sizes, invalid descriptors");
    if (const auto* pack = std::getenv("SF_Q8_PACK")) {
        if (!q8_loader_test::check_cpu_pack(pack, std::getenv("SF_Q8_DRAFT"))) return false;
    }
    if (const auto* path = std::getenv("SF_Q8_TOKENIZER")) {
        sf::Qwen4Tokenizer tok;
        std::string error;
        if (!tok.load(path, &error)) {
            std::fprintf(stderr, "Q8 tokenizer: %s\n", error.c_str());
            return false;
        }
        const std::string prompt = "<|im_start|>user\n测试 Q8<|im_end|><|endoftext|>";
        const auto ids = tok.encode(prompt);
        if (ids.size() < 3 || ids.front() != 248045 || ids[ids.size()-2] != 248046 ||
            ids.back() != 248044 || tok.decode(ids) != prompt ||
            tok.token_bytes(sf::kTokDFlashMask) != "<|MASK|>") return false;
        std::puts("[PASS] AtomicChat ChatML token IDs, UTF-8 round trip and reserved DFlash2 mask");
    }
    return true;
}
