// CPU-only. Exercise the full logical PLE shape without creating a second pack.
#import <Foundation/Foundation.h>
#include "sf_pack.h"
#include "src/sf_ple_host.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <sys/mman.h>

namespace {
using namespace sf;
using Tokens = std::vector<int32_t>;
using History = std::vector<SfTokenRowMeta>;
constexpr size_t row_bytes = 128 * sizeof(uint16_t);
const Tokens ids = [] {
    Tokens t{0, 248319, 248044, 11, 248046, 11, 248044, 248044,
             11, 589, 412, 23546, 153, 170089, 12501, 48, 0};
    // This suffix exercises at least one row from each of the 128 shards.
    while (t.size() < 64) t.push_back((t.size() * 35713) % 248320);
    return t;
}();

void check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

History history() {
    History meta(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        meta[i].tok_prev1 = i ? ids[i - 1] : 137;
        meta[i].tok_prev2 = meta[i].tok_prev1 == 248044 ? 248044 :
                            i > 1 ? ids[i - 2] : (i ? 137 : 211);
    }
    return meta;
}

// Scalar oracle based on the model's n-gram definition. Compute offsets
// cumulatively and use an independent flat table reader for each test.
template<class Read>
std::vector<uint16_t> reference(const Tokens& tokens, const History& meta, size_t n, Read read) {
    constexpr uint64_t multipliers[] = {23703573157769, 20109073645365, 8052911324071};
    std::vector<uint16_t> out(n * 2048);
    for (size_t i = 0; i < n; ++i) {
        const int32_t context[] = {tokens[i], meta[i].tok_prev1,
            meta[i].tok_prev1 == 248044 ? 248044 : meta[i].tok_prev2};
        uint64_t base = 0;
        for (int h = 0; h < 16; ++h) {
            uint64_t hash = 0;
            for (int j = 0; j < 2 + h / 8; ++j) hash ^= multipliers[j] * context[j];
            read(base + hash % kPleVocabSizes[h], out.data() + i * 2048 + h * 128);
            base += kPleVocabSizes[h];
        }
    }
    return out;
}

void synthetic() {
    // Only touched pages consume RAM. Each populated row carries the full
    // global row index and a distinct signature for every pair of BF16 words.
    constexpr size_t bytes = kPleTotalRows * row_bytes;
    auto* table = static_cast<uint8_t*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                            MAP_PRIVATE | MAP_ANON, -1, 0));
    check(table != MAP_FAILED, "cannot reserve virtual table");
    SfPleHost::Rows shards{};
    for (size_t s = 0; s < shards.size(); ++s) shards[s] = table + s * kPleRowsPerShard * row_bytes;
    auto meta = history();
    meta[3].tok_prev2 = 928; // EOS must override stale history.
    meta[6].tok_prev2 = 311; // Independent tree branch.
    Tokens batch;
    History branches;
    for (size_t i = 0; i < 4096; ++i) {
        batch.push_back(ids[i % ids.size()]);
        branches.push_back(meta[i % meta.size()]);
    }
    auto expected = reference(batch, branches, batch.size(), [&](uint64_t row, uint16_t* dst) {
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t word = uint32_t(row) + i * 0x9e3779b9u;
            std::memcpy(dst + 2 * i, &word, 4);
        }
        std::memcpy(table + row * row_bytes, dst, row_bytes);
    });
    for (size_t n : {0u, 1u, 4u, 5u, 17u, 4096u}) {
        std::vector<uint16_t> result(n * 2048 + 1, 0xf00d);
        SfPleHost::gather(shards, batch.data(), branches.data(), n, result.data());
        check(result.back() == 0xf00d && std::equal(result.begin(), result.end() - 1, expected.begin()),
              "synthetic gather mismatch");
    }
    munmap(table, bytes);
    std::puts("[PASS] synthetic PLE 0..4096 rows, EOS 248044 and independent branch history");
}

NSData* manifest(const char* path) {
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    pack::SfPackHeader h;
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    check(!std::memcmp(h.magic, pack::kSfPackMagicV2, 8), "expected SFPACK02");
    in.seekg(h.table_offset);
    for (uint32_t i = 0; i < h.num_tensors; ++i) {
        pack::SfTensorDesc d;
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        if (d.role != pack::SF_ROLE_PLE_SHARD) continue;
        check((d.flags & pack::SF_TENSOR_FLAG_EXTERNAL_PLE) && d.data_nbytes <= (1u << 20),
              "expected external PLE manifest");
        auto* data = [NSMutableData dataWithLength:d.data_nbytes];
        in.seekg(d.data_offset);
        in.read(static_cast<char*>(data.mutableBytes), d.data_nbytes);
        return data;
    }
    throw std::runtime_error("missing PLE manifest");
}

void real(const char* path) {
    NSData* data = manifest(path);
    SfPleHost host;
    check(!host.release_cold_pages(), "inactive PLE reported advice");
    std::string error;
    check(host.open(data.bytes, data.length, &error) && host.active(), error);
    NSDictionary* json = [NSJSONSerialization JSONObjectWithData:data
        options:NSJSONReadingMutableContainers error:nil];
    NSString* root = json[@"root"];
    if (const char* dir = std::getenv("SF_PLE_ROOT")) root = [NSString stringWithUTF8String:dir];
    NSMutableArray* shards = json[@"shards"];
    std::map<std::string, std::ifstream> files;
    std::array<bool, kPleNumShards> touched{};
    auto read = [&](uint64_t r, uint16_t* dst) {
        touched.at(r / kPleRowsPerShard) = true;
        NSDictionary* sh = shards[r / kPleRowsPerShard];
        auto& f = files[[sh[@"file"] UTF8String]];
        if (!f.is_open()) {
            f.exceptions(std::ios::badbit | std::ios::failbit);
            f.open([root stringByAppendingPathComponent:sh[@"file"]].fileSystemRepresentation, std::ios::binary);
        }
        f.seekg([sh[@"offset"] unsignedLongLongValue] + (r % kPleRowsPerShard) * row_bytes);
        f.read(reinterpret_cast<char*>(dst), row_bytes);
    };
    const auto meta = history();
    auto run = [&](Tokens t, History m, size_t n, bool prefill, const char* label) {
        if (prefill) {
            auto snapshot = ids;
            host.prefetch(snapshot.data(), snapshot.size(), 137, 211);
        }
        std::vector<uint16_t> result(n * 2048);
        auto work = host.start(t.data(), m.data(), n, result.data(), prefill);
        if (n > 4 || prefill) check(work.task.valid(), "expected asynchronous gather");
        work.finish();
        check(reference(t, m, n, read) == result, label);
    };
    // Admit two requests before the first prefill and collect them out of order.
    for (auto slot : {1u, 7u}) host.prefetch(ids.data(), 33, 137, 211, slot);
    host.release_cold_pages(); // May skip in-flight snapshots. Both must remain usable.
    for (auto slot : {7u, 1u}) {
        std::vector<uint16_t> result(33 * kHiddenSize);
        auto work = host.start(ids.data(), meta.data(), 33, result.data(), true, slot);
        check(work.prefetched, "another slot evicted PLE prefetch");
        work.finish();
        check(reference(ids, meta, 33, read) == result, "wrong slot PLE gather");
    }
    run(ids, meta, 1, false, "decode");
    run(ids, meta, 4, true, "shortened chunk prefetch");
    run(ids, meta, ids.size(), true, "full chunk prefetch");
    check(std::all_of(touched.begin(), touched.end(), [](bool b) { return b; }), "incomplete shard coverage");
    check(host.release_cold_pages(), "PLE MADV_DONTNEED failed");
    run(ids, meta, ids.size(), false, "direct gather after MADV_DONTNEED");
    run(ids, meta, ids.size(), true, "prefetch after MADV_DONTNEED");
    // A skipped prefetch must retire the prior occupant's snapshot.
    host.prefetch(ids.data(), 33, 137, 211);
    host.prefetch(ids.data(), 4, 137, 211);
    std::vector<uint16_t> short_rows(4 * kHiddenSize);
    auto fallback = host.start(ids.data(), meta.data(), 4, short_rows.data(), true);
    fallback.finish();
    check(!fallback.prefetched && short_rows == reference(ids, meta, 4, read), "stale prefetch after slot reuse");
    std::puts("[PASS] PLE advice preserves all 128 shards and per-slot prefetch");
    auto other = ids;
    other[8] += 1;
    run(other, meta, 17, true, "stale token IDs");
    for (size_t i : {0u, 9u}) {
        auto branch = meta;
        branch[i].tok_prev1++;
        run(ids, branch, 17, true, "stale prev1");
        branch[i] = meta[i];
        branch[i].tok_prev2++;
        run(ids, branch, 17, true, "stale prev2");
        run(ids, branch, 17, false, "tree verify");
    }
    [shards exchangeObjectAtIndex:0 withObjectAtIndex:1];
    NSData* wrong = [NSJSONSerialization dataWithJSONObject:json options:0 error:nil];
    SfPleHost bad;
    check(wrong && !bad.open(wrong.bytes, wrong.length, &error) && !bad.active(),
          "accepted swapped shard records");
    std::puts("[PASS] SFPACK02 vs all 128 PLE shards, async prefetch, history/ID mismatch and swapped shards");
}
} // namespace

int main(int argc, const char** argv) try { @autoreleasepool {
    synthetic();
    const char* path = argc > 1 ? argv[1] : "models/qwen4-bf16-ll12.sfpack";
    if (argc > 1 || std::filesystem::exists(path)) real(path);
    else std::puts("[SKIP] optional external PLE tests require a compact model");
    return 0;
} } catch (const std::exception& e) {
    std::fprintf(stderr, "PLE host test failed: %s\n", e.what());
    return 1;
}
