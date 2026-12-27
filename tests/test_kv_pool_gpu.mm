// Touch the entire 25.44 GiB pool. Run without a model server.
#include "src/sf_metal_ctx.h"
#include <array>
#include <cstdio>

int main() {
    @autoreleasepool {
        sf::SfMetalContext ctx;
        sf::SfContextConfig cfg;
        cfg.max_slots = 8;
        cfg.max_model_len = cfg.kv_pool_tokens = 1048576;
        cfg.prefill_chunk_size = 4096;
        std::string error;
        if (!ctx.init(cfg, &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
        const auto& sb = ctx.state_buffers();
        const uint32_t pages = sb.layout.total_kv_pages;
        if (pages != 16384 || sb.layout.qsa_layers != 11) return 1;
        std::array pools{sb.qsa_k, sb.qsa_v, sb.qsa_idx_raw, sb.qsa_idx_blk};
        size_t bytes = 0;
        for (const auto& b : pools) bytes += b.nbytes;
        auto output = ctx.alloc_buffer(3 * (bytes / pages), true, "kv_cow_readback");
        if (!output.valid() || !ctx.commit_residency(&error)) return 1;
        auto cb = ctx.new_command_buffer();
        auto blit = [cb blitCommandEncoder];
        // Paint every page. Seed the last page with distinct plane values.
        for (size_t i = 0; i < pools.size(); ++i) {
            const auto& b = pools[i];
            const size_t stride = b.nbytes / pages;
            [blit fillBuffer:b.buffer range:NSMakeRange(0, b.nbytes) value:0x55];
            [blit fillBuffer:b.buffer range:NSMakeRange(b.nbytes - stride, stride) value:uint8_t(7+i)];
        }
        [blit endEncoding];
        if (!ctx.encode_cow_kv_page_copies(cb, {{16383, 0}, {0, 16382}})) return 1;
        blit = [cb blitCommandEncoder];
        size_t cursor = 0;
        for (size_t id : {0, 8192, 16382}) {
            for (const auto& b : pools) {
                const auto stride = b.nbytes / pages;
                [blit copyFromBuffer:b.buffer sourceOffset:id * stride toBuffer:output.buffer
                   destinationOffset:cursor size:stride];
                cursor += stride;
            }
        }
        [blit endEncoding];
        if (!ctx.submit_and_wait(cb, nullptr, &error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
        cursor = 0;
        for (size_t id : {0, 8192, 16382}) {
            for (size_t i = 0; i < pools.size(); ++i) {
                const auto stride = pools[i].nbytes / pages;
                const auto value = id == 8192 ? 0x55 : 7 + i;
                const auto* p = output.as<uint8_t>() + cursor;
                for (size_t j = 0; j < stride; ++j) {
                    if (p[j] != value) {
                        std::fprintf(stderr, "Mismatch on page %zu plane %zu byte %zu\n", id, i, j);
                        return 1;
                    }
                }
                cursor += stride;
            }
        }
        std::printf("PASS: 1M KV pool, %zu bytes touched, %u pages, 11 layers, CoW 16383 -> 0 -> 16382, page 8192 intact\n",
                    bytes, pages);
        return 0;
    }
}
