#pragma once
#include "sf_common.h"
#include "sf_config.h"

#include <array>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace sf {
// Owned by one runtime. All async work uses immutable token/history snapshots.
class SfPleHost {
public:
    using Rows = std::array<const uint8_t*, kPleNumShards>;
    struct Work {
        uint64_t elapsed_us = 0;
        bool prefetched = false;
        std::future<uint64_t> task;
        uint64_t finish() { return task.valid() ? task.get() : elapsed_us; }
    };
    bool open(const void* json, size_t length, std::string* error);
    static uint64_t gather(const Rows& shards, const int32_t* ids, const SfTokenRowMeta* meta,
                           size_t n, uint16_t* dst);
    Work start(const int32_t* ids, const SfTokenRowMeta* meta, size_t n, uint16_t* dst, bool prefill, uint32_t slot = 0);
    void prefetch(const int32_t* ids, size_t n, int32_t prev1, int32_t prev2, uint32_t slot = 0);
    // Call after finishing the current gather, before prefetching another chunk.
    bool release_cold_pages() noexcept;
    bool active() const { return shards_[0] != nullptr; }
private:
    struct Mapping {
        std::shared_ptr<void> address;
        size_t size;
    };
    std::vector<Mapping> files_;
    Rows shards_{};
    struct Pending {
        std::vector<int32_t> ids;
        std::vector<SfTokenRowMeta> meta;
        std::vector<uint16_t> output;
        std::future<uint64_t> task; // waits before releasing snapshots and mappings
    };
    // A later admission must not join or evict another slot's in-flight gather.
    std::array<std::unique_ptr<Pending>, kMaxSlots> next_{};
};
}
