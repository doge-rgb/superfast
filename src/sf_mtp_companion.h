#pragma once
// Optional proposal-only MTP overlay. The authenticated LL12 table identifies
// the supported checkpoint and all 33 views (including the two aliases).
// No second target or PLE table is loaded.
#include "sf_runtime.h"
#include <CommonCrypto/CommonDigest.h>
#include <arm_neon.h>
#include <bit>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace sf {
namespace mtp_detail {
inline uint16_t to_bf16(float x) {
    uint32_t u = std::bit_cast<uint32_t>(x);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float from_bf16(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }
inline void q8_group(const uint16_t* base, uint8_t* dst, uint16_t* sb) {
    auto read = [](const uint16_t* ptr) { return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(ptr), 16)); };
    float32x4_t mn = read(base), mx = mn;
    for (int j = 4; j < 64; j += 4) {
        float32x4_t v = read(base + j);
        mn = vminq_f32(mn, v);
        mx = vmaxq_f32(mx, v);
    }
    const float lo = vminvq_f32(mn), hi = vmaxvq_f32(mx);
    sb[0] = to_bf16(std::max((hi - lo) / 255.0f, 1e-20f));
    sb[1] = to_bf16(lo);
    const auto scale = vdupq_n_f32(from_bf16(sb[0]));
    const auto bias = vdupq_n_f32(lo);
    auto codes = [&](int j) {
        auto f = vdivq_f32(vsubq_f32(read(base + j), bias), scale);
        return vqmovn_u32(vcvtnq_u32_f32(f));
    };
    for (int j = 0; j < 64; j += 8)
        vst1_u8(dst + j, vqmovn_u16(vcombine_u16(codes(j), codes(j + 4))));
}
template <class Array> bool make_q8(sf::SfMetalContext& ctx, Array& views) {
    using namespace sf::pack;

    for (auto role : {SF_ROLE_MOE_EXPERTS_GATE_UP, SF_ROLE_MOE_EXPERTS_DOWN, SF_ROLE_SHARED_EXPERT_GATE_UP,
                      SF_ROLE_SHARED_EXPERT_DOWN}) {
        auto& v = views[role];
        const uint64_t count = v.numel(), sbbytes = count / 64 * 4;
        if (!v.valid() || v.dtype != SF_DTYPE_BF16 || v.cols() % 64 || count % 65536)
            return false;
        auto buf = ctx.alloc_buffer(count + sbbytes, true, "Q8 MTP proposal");
        if (!buf.valid() || !buf.host_ptr)
            return false;
        const uint16_t* src = v.template data_as<uint16_t>();
        auto* q = buf.template as<uint8_t>();
        auto* sb = reinterpret_cast<uint16_t*>(q + count);
        dispatch_apply(count / 65536, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t block) {
          for (size_t i = block * 1024; i < (block + 1) * 1024; i++)
              q8_group(src + i * 64, q + i * 64, sb + i * 2);
        });
        v.desc = nullptr;
        v.mtl_buf_opaque = (__bridge void*)buf.buffer;
        v.data_offset = 0;
        v.data_nbytes = count;
        v.host_data = q;
        v.gpu_data_addr = buf.gpu_addr;
        v.sb_offset = count;
        v.sb_nbytes = sbbytes;
        v.host_sb = q + count;
        v.gpu_sb_addr = buf.gpu_addr + count;
        v.dtype = SF_DTYPE_Q8_AFFINE;
        v.quant_bits = 8;
        v.group_size = 64;
        v.flags = SF_TENSOR_FLAG_INTERLEAVED_SB;
    }
    for (unsigned p = 0; p < 2; p++) {
        auto role = p ? SF_ROLE_SHARED_EXPERT_UP : SF_ROLE_SHARED_EXPERT_GATE;
        auto& v = views[role];
        v = views[SF_ROLE_SHARED_EXPERT_GATE_UP];
        v.role = role;
        v.data_nbytes /= 2;
        v.sb_nbytes /= 2;
        v.shape[0] /= 2;
        v.data_offset += p * v.data_nbytes;
        v.host_data += p * v.data_nbytes;
        v.gpu_data_addr += p * v.data_nbytes;
        v.sb_offset += p * v.sb_nbytes;
        v.host_sb += p * v.sb_nbytes;
        v.gpu_sb_addr += p * v.sb_nbytes;
    }

    return ctx.commit_residency();
}
} // namespace mtp_detail

struct SfMtpCompanion {
    static constexpr size_t roles = pack::SF_ROLE_MTP_FINAL_HC_UP + 1;
    std::array<pack::SfTensorDesc, roles> descs{};
    std::array<pack::SfTensorView, roles> views{};
    id<MTLBuffer> buffer = nil;

    bool load(SfMetalContext& ctx, const char* path, bool quantize, std::string* out_err) {
        using namespace pack;
        auto error = [&](const char* reason) {
            if (out_err)
                *out_err = std::string("MTP companion: ") + reason;
            return false;
        };
        struct File {
            int fd;
            ~File() {
                if (fd >= 0)
                    close(fd);
            }
        };
        File f{open(path, O_RDONLY | O_CLOEXEC)};
        struct stat info{};
        SfPackHeader hdr{};
        if (f.fd < 0 || fstat(f.fd, &info) || pread(f.fd, &hdr, sizeof(hdr), 0) != sizeof(hdr))
            return error("cannot read header");
        if (memcmp(hdr.magic, kSfPackMagicV2, 8) || hdr.version != 2 || hdr.default_quant_bits != 16 ||
            !(hdr.flags & SF_PACK_FLAG_HAS_MTP) || hdr.total_file_bytes != uint64_t(info.st_size) ||
            hdr.table_offset != 128 || hdr.num_tensors != 1088)
            return error("expected local BF16 LL12 target");
        std::vector<SfTensorDesc> table(hdr.num_tensors);
        const auto n = sizeof(SfTensorDesc) * table.size();
        if (pread(f.fd, table.data(), n, hdr.table_offset) != ssize_t(n))
            return error("descriptor read");
        CC_SHA256_CTX hash;
        CC_SHA256_Init(&hash);
        CC_SHA256_Update(&hash, &hdr, 96);
        CC_SHA256_Update(&hash, table.data(), CC_LONG(n));
        uint8_t digest[32];
        CC_SHA256_Final(digest, &hash);
        // Restrict the companion to the schema and weights audited against the BF16 master.
        const uint8_t expected[32] = {0x52, 0x04, 0x21, 0xd1, 0xb6, 0x07, 0x8c, 0x99, 0x2b, 0xd4, 0x68,
                                      0xed, 0xc4, 0x7f, 0xe6, 0xac, 0x7e, 0xb3, 0x5a, 0xf5, 0x47, 0xcf,
                                      0xd3, 0xd2, 0x17, 0x98, 0x04, 0xd7, 0x4d, 0xed, 0xcb, 0x06};
        if (memcmp(digest, hdr.table_sha256, 32) || memcmp(digest, expected, 32))
            return error("descriptor digest mismatch");
        uint64_t lo = hdr.total_file_bytes, hi = 0;
        unsigned count = 0;
        for (const auto& t : table)
            if (t.layer_idx == 40) {
                if (t.role >= roles || descs[t.role].data_nbytes || t.dtype != SF_DTYPE_BF16 || t.group_size ||
                    t.sb_nbytes || t.bias_nbytes || t.swizzled_nbytes || t.data_offset < hdr.data_offset ||
                    t.data_offset >= hdr.total_file_bytes ||
                    t.data_nbytes > hdr.total_file_bytes - t.data_offset || t.data_offset % 256 || t.ndim < 1 ||
                    t.ndim > 3 || strncmp(t.name, "mtp.", 4))
                    return error("unexpected MTP descriptor");
                ++count;
                descs[t.role] = t;
                lo = std::min(lo, t.data_offset);
                hi = std::max(hi, t.data_offset + t.data_nbytes);
            }
        if (count != 33 || lo != 53969418240ULL || hi != 55686667776ULL)
            return error("MTP range mismatch");
        uint64_t page = getpagesize(), base = lo / page * page, sz = align_up_u64(hi, page) - base;
        void* ptr = mmap(nullptr, sz, PROT_READ, MAP_SHARED, f.fd, off_t(base));
        if (ptr == MAP_FAILED)
            return error("mmap failed");
        id<MTLBuffer> owner = [ctx.device() newBufferWithBytesNoCopy:ptr
                                                              length:sz
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:^(void* addr, NSUInteger len) {
                                                           munmap(addr, len);
                                                         }];
        if (!owner) {
            munmap(ptr, sz);
            return error("MTLBuffer mapping failed");
        }
        owner.label = @"BF16 MTP proposal";
        if (!ctx.register_external_buffer(owner))
            return error("residency registration failed");
        buffer = owner;
        for (const auto& d : descs)
            if (d.data_nbytes) {
                auto& v = views[d.role];
                v.desc = &d;
                v.mtl_buf_opaque = (__bridge void*)owner;
                v.data_offset = d.data_offset - base;
                v.data_nbytes = d.data_nbytes;
                v.host_data = static_cast<const uint8_t*>(ptr) + v.data_offset;
                v.gpu_data_addr = owner.gpuAddress + v.data_offset;
                std::memcpy(v.shape, d.shape, sizeof(v.shape));
                v.ndim = d.ndim;
                v.dtype = SF_DTYPE_BF16;
                v.quant_bits = 16;
                v.flags = d.flags;
                v.role = static_cast<SfTensorRole>(d.role);
                v.layer_idx = d.layer_idx;
                v.sub_idx = d.sub_idx;
                // Table integrity alone does not validate the mapped tensor payload.
                uint8_t actual[32];
                if (v.data_nbytes > UINT32_MAX ||
                    !CC_SHA256(v.host_data, static_cast<CC_LONG>(v.data_nbytes), actual) ||
                    std::memcmp(actual, d.sha256, sizeof(actual)))
                    return error("tensor digest mismatch");
                if (v.numel() * 2 != v.data_nbytes)
                    return error("MTP size mismatch");
            }
        if (quantize && !mtp_detail::make_q8(ctx, views))
            return error("Q8 overlay allocation failed");
        return true;
    }
};
} // namespace sf
