#include "sf_ple_host.h"
#import <Foundation/Foundation.h>
#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <new>
#include <system_error>

namespace sf {
namespace {
using Clock = std::chrono::steady_clock;
NSDictionary* dictionary(const void* data, size_t len) {
    NSData* bytes = [NSData dataWithBytesNoCopy:const_cast<void*>(data) length:len freeWhenDone:NO];
    id obj = [NSJSONSerialization JSONObjectWithData:bytes options:0 error:nil];
    return [obj isKindOfClass:[NSDictionary class]] ? obj : nil;
}
std::string hash_header(const uint8_t* data, uint32_t length) {
    uint8_t digest[32];
    CC_SHA256(data, length, digest);
    std::string s;
    for (auto b : digest) {
        s.push_back("0123456789abcdef"[b >> 4]);
        s.push_back("0123456789abcdef"[b & 15]);
    }
    return s;
}
}
bool SfPleHost::open(const void* json, size_t length, std::string* error) {
    @autoreleasepool {
        auto fail = [&](std::string reason) {
            if (error) *error = "External PLE: " + reason;
            return false;
        };
        NSDictionary* manifest = dictionary(json, length);
        NSString* root = manifest[@"root"];
        NSArray* shards = manifest[@"shards"];
        if (![root isKindOfClass:NSString.class] || ![shards isKindOfClass:NSArray.class] ||
            shards.count != kPleNumShards) return fail("invalid manifest");
        if (const char* override_dir = getenv("SF_PLE_ROOT"))
            root = [NSString stringWithUTF8String:override_dir];
        struct File { const uint8_t* data; uint64_t size, header; std::string hash; NSDictionary* tensors; };
        std::map<std::string,File> files;
        Rows rows{};
        constexpr uint64_t bytes = kPleRowsPerShard * kPleHeadDim * 2;
        for (int i=0; i<kPleNumShards; ++i) {
            NSDictionary* sh = shards[i];
            if (![sh isKindOfClass:NSDictionary.class]) return fail("invalid shard record");
            NSString* name = sh[@"file"];
            if (![name isKindOfClass:NSString.class] || ![name.lastPathComponent isEqual:name] ||
                ![name hasSuffix:@".safetensors"] || ![sh[@"header_sha256"] isKindOfClass:NSString.class])
                return fail("invalid shard filename or hash");
            for (NSString* field in @[@"offset", @"nbytes", @"file_size"])
                if (![sh[field] isKindOfClass:NSNumber.class]) return fail("missing shard field");
            auto& file = files[name.UTF8String];
            if (!file.data) {
                NSString* path = [root stringByAppendingPathComponent:name];
                int fd = ::open(path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC);
                if (fd < 0) return fail(std::string("cannot open ")+path.UTF8String);
                struct stat st{};
                if (fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size < 8) {
                    close(fd); return fail("invalid source file");
                }
                file.size = st.st_size;
                void* p = mmap(nullptr,file.size,PROT_READ,MAP_PRIVATE,fd,0);
                close(fd);
                if (p==MAP_FAILED) return fail("mmap failed");
                files_.push_back({{p, [n=file.size](void* a){ munmap(a,n); }}, file.size});
                madvise(p,file.size,MADV_RANDOM);
                file.data = static_cast<const uint8_t*>(p);
                std::memcpy(&file.header, p, 8);
                if (file.header > file.size-8 || file.header > (64u<<20)) return fail("bad header length");
                file.hash = hash_header(file.data+8, file.header);
                file.tensors = dictionary(file.data+8, file.header);
            }
            uint64_t offset = [sh[@"offset"] unsignedLongLongValue];
            if (file.size != [sh[@"file_size"] unsignedLongLongValue] ||
                file.hash != [sh[@"header_sha256"] UTF8String] || offset > file.size ||
                bytes > file.size-offset || bytes != [sh[@"nbytes"] unsignedLongLongValue])
                return fail("file metadata mismatch for shard "+std::to_string(i));
            // Validate the numeric ID and absolute range against the source itself.
            NSString* suffix = [NSString stringWithFormat:@"layers.1.ple.ple_embedding.ngram_embedding.shards.%d.weight",i];
            NSString* other = [NSString stringWithFormat:@"layers.1.ple.ple_embedding.ngram_embedding.shard_%d.weight",i];
            NSDictionary* entry = nil;
            for (NSString* key in file.tensors)
                if ([key hasSuffix:suffix] || [key hasSuffix:other]) { entry=file.tensors[key]; break; }
            if (offset < 8+file.header || ![entry isKindOfClass:NSDictionary.class] ||
                ![entry[@"dtype"] isEqual:@"BF16"] ||
                ![entry[@"shape"] isEqual:@[@(kPleRowsPerShard), @(kPleHeadDim)]] ||
                ![entry[@"data_offsets"] isEqual:@[@(offset-8-file.header), @(offset-8-file.header+bytes)]])
                return fail("wrong tensor for shard "+std::to_string(i));
            rows[i]=file.data+offset;
        }
        shards_=rows;
        return true;
    }
}

bool SfPleHost::release_cold_pages() noexcept {
    if (!active()) return false;
    // A different slot can still be faulting in PLE rows. Never wait for it.
    for (const auto& p : next_) {
        if (p && p->task.valid() && p->task.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
            return false;
    }
    // Only clean, read-only source mappings. Gathered rows live in separate buffers.
    std::atomic<bool> ok{true};
    auto advise = [&](size_t i) {
        const auto& file = files_[i];
        if (madvise(file.address.get(), file.size, MADV_DONTNEED)) ok.store(false);
    };
    dispatch_apply(files_.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t i){ advise(i); });
    return ok.load();
}

uint64_t SfPleHost::gather(const Rows& shards, const int32_t* ids, const SfTokenRowMeta* meta,
                           size_t n, uint16_t* dst) {
    auto start = Clock::now();
    auto run = [&](size_t i) {
        const auto& m = meta[i];
        const int32_t t2 = m.tok_prev1==kTokEndOfText ? kTokEndOfText : m.tok_prev2;
        const int64_t h2 = (ids[i]*kPleMultipliers[0]) ^ (m.tok_prev1*kPleMultipliers[1]);
        const int64_t h3 = h2 ^ (t2*kPleMultipliers[2]);
        for (int j=0;j<kPleTotalHeads;++j) {
            const int64_t r = (j<8 ? h2 : h3) % kPleVocabSizes[j] + kPleOffsets[j];
            const auto* src = shards[r/kPleRowsPerShard] + (r%kPleRowsPerShard)*256;
            std::memcpy(dst+i*kHiddenSize+j*kPleHeadDim,src,256);
        }
    };
    if (n <= 4) {
        for (size_t i=0;i<n;++i) run(i);
    } else {
        const size_t workers = std::min<size_t>(n, 12);
        dispatch_apply(workers, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^(size_t w){
            for (size_t i=w;i<n;i+=workers) run(i);
        });
    }
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
}

SfPleHost::Work SfPleHost::start(const int32_t* ids, const SfTokenRowMeta* meta,
                                 size_t n, uint16_t* dst, bool prefill, uint32_t slot) {
    Work work;
    if (!active() || !n) return work;
    if (prefill && slot < next_.size() && next_[slot]) {
        auto p = std::move(next_[slot]);
        if (p->ids.size()>=n && std::equal(meta,meta+n,p->meta.begin(),
                [](const auto& a, const auto& b) {
                    return a.tok_prev1==b.tok_prev1 && a.tok_prev2==b.tok_prev2;
                }) &&
            std::equal(ids,ids+n,p->ids.begin())) {
            work.prefetched=true;
            work.task=std::async(std::launch::async,[p=std::move(p),n,dst] {
                auto us=p->task.get();
                std::memcpy(dst,p->output.data(),n*kHiddenSize*2);
                return us;
            });
            return work;
        }
    }
    if (n<=4) work.elapsed_us=gather(shards_,ids,meta,n,dst);
    else work.task=std::async(std::launch::async,[this,ids,meta,n,dst] {
        return gather(shards_,ids,meta,n,dst);
    });
    return work;
}

void SfPleHost::prefetch(const int32_t* ids, size_t n, int32_t p1, int32_t p2, uint32_t slot) try {
    if (!active() || slot >= next_.size()) return;
    next_[slot].reset();
    if (n < 8) return;
    auto snapshot = std::make_unique<Pending>();
    auto* p = snapshot.get();
    p->ids.assign(ids,ids+n);
    p->meta.resize(n);
    p->output.resize(n*kHiddenSize);
    for (size_t i=0;i<n;++i) {
        p->meta[i].tok_prev1=p1; p->meta[i].tok_prev2=p2;
        p2=ids[i]==kTokEndOfText ? kTokEndOfText : p1;
        p1=ids[i];
    }
    p->task=std::async(std::launch::async,[this,p,n] {
        return gather(shards_,p->ids.data(),p->meta.data(),n,p->output.data());
    });
    next_[slot] = std::move(snapshot);
} catch (const std::bad_alloc&) {
    // Optional scratch allocation failed. start() will gather on demand.
} catch (const std::system_error&) {
    // The async worker could not start. Leave the slot empty.
}
}
