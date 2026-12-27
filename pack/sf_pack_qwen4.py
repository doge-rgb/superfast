#!/usr/bin/env python3
"""
pack/sf_pack_qwen4.py — Fast 32-Core Streaming `.sfpack` Zero-Copy Weight Builder

Converts Qwen4-35B-A3B safetensors directories (supporting BOTH MLX {4, 8}-bit
affine checkpoints like `Qwen4-35B-A3B-Unbound-MLX-4bit` AND full BF16 checkpoints
like `OpenUncensored/Qwen4-35B-A3B-Uncensored`) + optional companion DFlash2
drafter safetensors directory (`Qwen4-35B-A3B-Dflash2-Uncensored-Agent`) into a
single 16 KiB-aligned `SFPACK01` zero-copy file matching `include/sf_pack.h`.
With --compact-ll12, write SFPACK02 containing verified row-major LL12
routed experts and an external manifest for the original BF16 PLE shards.

Compiles an embedded C++20 + Apple CommonCrypto + pthread helper into
`build/sf_swizzle_helper.dylib` (importing `sf::pack::swizzle_q4_matrix_g15d` and
`swizzle_q8_matrix_g15d` directly from `include/sf_pack.h`) so all byte copies,
`bfloat2(scale, bias)` interleaving, `applegpu_g15d` register-direct swizzling,
DFlash2 `Q4_G64` affine quantization, and per-tensor SHA-256 checksums execute
across 24-32 CPU threads at NVMe bandwidth.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ============================================================================
# Constants synced 1:1 with `include/sf_config.h` and `include/sf_pack.h`
# ============================================================================
SF_PACK_MAGIC = b"SFPACK01"
SF_PACK_VERSION = 1
SF_PAGE_ALIGN = 16384
SF_TENSOR_ALIGN = 256
M3_ULTRA_MAX_BUFFER_BYTES = 373662154752  # 348.00 GiB

# SfPackKind
SF_PACK_KIND_QWEN4_TARGET = 1
SF_PACK_KIND_DFLASH2_DRAFT = 2
SF_PACK_KIND_COMBINED = 3

# SfPackFlags
SF_PACK_FLAG_NONE = 0
SF_PACK_FLAG_QUANT_AFFINE = 1 << 0
SF_PACK_FLAG_FULL_BF16 = 1 << 1
SF_PACK_FLAG_HAS_MTP = 1 << 2
SF_PACK_FLAG_HAS_DFLASH2 = 1 << 3
SF_PACK_FLAG_FUSED_PROJECTIONS = 1 << 4
SF_PACK_FLAG_HAS_G15D_SWIZZLE = 1 << 5
SF_PACK_FLAG_HAS_CERT_LMHEAD = 1 << 6

# SfDType
SF_DTYPE_F32 = 0
SF_DTYPE_BF16 = 1
SF_DTYPE_F16 = 2
SF_DTYPE_I64 = 3
SF_DTYPE_I32 = 4
SF_DTYPE_U8 = 5
SF_DTYPE_Q4_AFFINE = 6
SF_DTYPE_Q8_AFFINE = 7

# Source safetensors dtype codes for C++ helper
SRC_DT_BF16 = 1
SRC_DT_F16 = 2
SRC_DT_F32 = 3
SRC_DT_U32 = 4
SRC_DT_I64 = 5
SRC_DT_I32 = 6

ST_DTYPE_MAP = {
    "BF16": (SRC_DT_BF16, 2),
    "F16": (SRC_DT_F16, 2),
    "F32": (SRC_DT_F32, 4),
    "U32": (SRC_DT_U32, 4),
    "I64": (SRC_DT_I64, 8),
    "I32": (SRC_DT_I32, 4),
}

# SfTensorFlags
SF_TENSOR_FLAG_NONE = 0
SF_TENSOR_FLAG_INTERLEAVED_SB = 1 << 0
SF_TENSOR_FLAG_SEPARATE_SB = 1 << 1
SF_TENSOR_FLAG_HAS_SWIZZLE = 1 << 2
SF_TENSOR_FLAG_NORM_ZERO_CTR = 1 << 3
SF_TENSOR_FLAG_NORM_ONE_CTR = 1 << 4
SF_TENSOR_FLAG_LL12_ROW = 1 << 5
SF_TENSOR_FLAG_EXTERNAL_PLE = 1 << 6

# SfTensorRole (exact enum ordinals from `include/sf_pack.h`)
ROLE_NAMES = [
    "SF_ROLE_UNKNOWN",
    # Global backbone
    "SF_ROLE_EMBED_TOKENS",
    "SF_ROLE_FINAL_HC_NORM",
    "SF_ROLE_FINAL_HC_MIX_DOWN",
    "SF_ROLE_FINAL_HC_MIX_UP",
    "SF_ROLE_LM_HEAD",
    "SF_ROLE_LM_HEAD_CERT_INT8",
    # Per-layer Hyper-Connections
    "SF_ROLE_ATTN_HC_NORM",
    "SF_ROLE_ATTN_HC_DOWN",
    "SF_ROLE_ATTN_HC_UP",
    "SF_ROLE_ATTN_HC_INJ",
    "SF_ROLE_MLP_HC_NORM",
    "SF_ROLE_MLP_HC_DOWN",
    "SF_ROLE_MLP_HC_UP",
    "SF_ROLE_MLP_HC_INJ",
    # Layer 1 PLE
    "SF_ROLE_PLE_SHARD",
    "SF_ROLE_PLE_KEY_PROJ",
    "SF_ROLE_PLE_VAL_PROJ",
    "SF_ROLE_PLE_NORM_KEY",
    "SF_ROLE_PLE_NORM_QUERY",
    "SF_ROLE_PLE_NORM_CONV",
    "SF_ROLE_PLE_CONV1D",
    # 30x Linear Attention (GatedDeltaNet)
    "SF_ROLE_GDN_FUSED_IN_PROJ",
    "SF_ROLE_GDN_IN_PROJ_QKV",
    "SF_ROLE_GDN_IN_PROJ_Z",
    "SF_ROLE_GDN_IN_PROJ_B",
    "SF_ROLE_GDN_IN_PROJ_A",
    "SF_ROLE_GDN_CONV1D",
    "SF_ROLE_GDN_A_LOG",
    "SF_ROLE_GDN_DT_BIAS",
    "SF_ROLE_GDN_NORM",
    "SF_ROLE_GDN_OUT_PROJ",
    # 10x Full Attention (QSA)
    "SF_ROLE_QSA_FUSED_QKV_IDX",
    "SF_ROLE_QSA_Q_PROJ",
    "SF_ROLE_QSA_K_PROJ",
    "SF_ROLE_QSA_V_PROJ",
    "SF_ROLE_QSA_O_PROJ",
    "SF_ROLE_QSA_Q_NORM",
    "SF_ROLE_QSA_K_NORM",
    "SF_ROLE_QSA_IDX_QK_PROJ",
    "SF_ROLE_QSA_IDX_Q_NORM",
    "SF_ROLE_QSA_IDX_K_NORM",
    # 40x (+1 MTP) MoE + Shared Expert
    "SF_ROLE_MOE_ROUTER_GATE",
    "SF_ROLE_MOE_EXPERTS_GATE_UP",
    "SF_ROLE_MOE_EXPERTS_GATE",
    "SF_ROLE_MOE_EXPERTS_UP",
    "SF_ROLE_MOE_EXPERTS_DOWN",
    "SF_ROLE_SHARED_EXPERT_GATE_SCALAR",
    "SF_ROLE_SHARED_EXPERT_GATE_UP",
    "SF_ROLE_SHARED_EXPERT_GATE",
    "SF_ROLE_SHARED_EXPERT_UP",
    "SF_ROLE_SHARED_EXPERT_DOWN",
    # MTP Head
    "SF_ROLE_MTP_PRE_NORM_EMB",
    "SF_ROLE_MTP_PRE_NORM_HID",
    "SF_ROLE_MTP_FC_EMB",
    "SF_ROLE_MTP_FC_HID",
    "SF_ROLE_MTP_FINAL_HC_NORM",
    "SF_ROLE_MTP_FINAL_HC_DOWN",
    "SF_ROLE_MTP_FINAL_HC_UP",
    # DFlash2 Drafter
    "SF_ROLE_DFLASH_FC",
    "SF_ROLE_DFLASH_HIDDEN_NORM",
    "SF_ROLE_DFLASH_IN_NORM",
    "SF_ROLE_DFLASH_ATTN_CONV_BASE",
    "SF_ROLE_DFLASH_ATTN_CONV_PROJ",
    "SF_ROLE_DFLASH_QKV_FUSED",
    "SF_ROLE_DFLASH_Q_PROJ",
    "SF_ROLE_DFLASH_K_PROJ",
    "SF_ROLE_DFLASH_V_PROJ",
    "SF_ROLE_DFLASH_O_PROJ",
    "SF_ROLE_DFLASH_Q_NORM",
    "SF_ROLE_DFLASH_K_NORM",
    "SF_ROLE_DFLASH_POST_NORM",
    "SF_ROLE_DFLASH_MLP_CONV_BASE",
    "SF_ROLE_DFLASH_MLP_CONV_PROJ",
    "SF_ROLE_DFLASH_MLP_GATE_UP",
    "SF_ROLE_DFLASH_MLP_GATE",
    "SF_ROLE_DFLASH_MLP_UP",
    "SF_ROLE_DFLASH_MLP_DOWN",
    "SF_ROLE_DFLASH_FINAL_NORM",
    "SF_ROLE_DFLASH_CAND_HPROJ",
    "SF_ROLE_DFLASH_CAND_PRED_CB",
    "SF_ROLE_DFLASH_CAND_SUCC_CB",
]
ROLE = {name: idx for idx, name in enumerate(ROLE_NAMES)}

EXPECTED_PLE_MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
EXPECTED_PLE_VOCAB_SIZES = [
    10000019, 10000079, 10000103, 10000121,
    10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253,
    10000261, 10000271, 10000303, 10000339,
]
EXPECTED_PLE_OFFSETS = [
    0, 10000019, 20000098, 30000201,
    40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659,
    120001912, 130002173, 140002444, 150002747,
]

# C++ Job opcodes
JOB_RAW_CONCAT = 1
JOB_AFFINE_2D_CONCAT = 2
JOB_MOE_3D = 3
JOB_QUANT_BF16_TO_Q4_2D_CONCAT = 4
JOB_LL12 = 5


def align_up(v: int, a: int) -> int:
    return ((v + a - 1) // a) * a


def can_swizzle_q4(n: int, k: int) -> bool:
    return n >= 8 and (n % 8) == 0 and k >= 32 and (k % 32) == 0


def can_swizzle_q8(n: int, k: int) -> bool:
    return n >= 8 and (n % 8) == 0 and k >= 16 and (k % 16) == 0


# ============================================================================
# Embedded Multi-Core C++20 Swizzle / Interleave / Quantize / SHA-256 Helper
# ============================================================================
CPP_HELPER_SOURCE = r"""
#include "sf_pack.h"
#include "sf_ll12_codec.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

namespace {

enum SrcDType : uint32_t {
    SRC_DT_BF16 = 1,
    SRC_DT_F16  = 2,
    SRC_DT_F32  = 3,
    SRC_DT_U32  = 4,
    SRC_DT_I64  = 5,
    SRC_DT_I32  = 6,
};

enum JobKind : uint32_t {
    JOB_RAW_CONCAT                 = 1,
    JOB_AFFINE_2D_CONCAT           = 2,
    JOB_MOE_3D                     = 3,
    JOB_QUANT_BF16_TO_Q4_2D_CONCAT = 4,
    JOB_LL12                       = 5,
};

struct SrcSlice {
    int32_t  file_idx;
    uint32_t src_dtype;
    uint64_t offset;
    uint64_t nbytes;
};

struct CPackJob {
    uint32_t kind;
    uint32_t num_parts;
    uint32_t dst_dtype;   // SfDType
    uint32_t quant_bits;  // 4, 8, or 16
    uint32_t group_size;  // 32, 64, 128, or 0
    uint32_t do_swizzle;  // 0 or 1
    uint64_t E;           // 256 for 3D MoE, else 1
    uint64_t K;           // columns
    uint64_t part_rows[4];
    SrcSlice w_slice[4];
    SrcSlice s_slice[4];
    SrcSlice b_slice[4];
    uint64_t dst_data_offset;
    uint64_t dst_sb_offset;
    uint64_t dst_swizzled_offset;
};

static inline uint16_t fp32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

static inline float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float read_scalar_as_fp32(const uint8_t* ptr, uint32_t src_dt, uint64_t idx) noexcept {
    if (src_dt == SRC_DT_BF16) {
        uint16_t b;
        std::memcpy(&b, ptr + idx * 2u, 2u);
        return bf16_to_fp32(b);
    }
    if (src_dt == SRC_DT_F16) {
        __fp16 h;
        std::memcpy(&h, ptr + idx * 2u, 2u);
        return static_cast<float>(h);
    }
    float f = 0.0f;
    std::memcpy(&f, ptr + idx * 4u, 4u);
    return f;
}

static inline uint16_t read_scalar_as_bf16(const uint8_t* ptr, uint32_t src_dt, uint64_t idx) noexcept {
    if (src_dt == SRC_DT_BF16) {
        uint16_t b;
        std::memcpy(&b, ptr + idx * 2u, 2u);
        return b;
    }
    return fp32_to_bf16_rne(read_scalar_as_fp32(ptr, src_dt, idx));
}

static bool pwrite_all(int fd, const void* buf, uint64_t len, uint64_t offset) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    uint64_t rem = len;
    uint64_t cur = offset;
    while (rem > 0) {
        const size_t chunk = (rem > 0x20000000ULL) ? 0x20000000ULL : static_cast<size_t>(rem);
        const ssize_t n = ::pwrite(fd, p, chunk, static_cast<off_t>(cur));
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        p   += static_cast<uint64_t>(n);
        cur += static_cast<uint64_t>(n);
        rem -= static_cast<uint64_t>(n);
    }
    return true;
}

static void interleave_sb_block(
    const uint8_t* s_ptr, uint32_t s_dt,
    const uint8_t* b_ptr, uint32_t b_dt,
    uint32_t* dst_u32,
    uint64_t count
) noexcept {
    if (s_dt == SRC_DT_BF16 && b_dt == SRC_DT_BF16) {
        const auto* s16 = reinterpret_cast<const uint16_t*>(s_ptr);
        const auto* b16 = reinterpret_cast<const uint16_t*>(b_ptr);
        for (uint64_t i = 0; i < count; ++i) {
            dst_u32[i] = static_cast<uint32_t>(s16[i]) | (static_cast<uint32_t>(b16[i]) << 16);
        }
    } else {
        for (uint64_t i = 0; i < count; ++i) {
            const uint16_t sv = read_scalar_as_bf16(s_ptr, s_dt, i);
            const uint16_t bv = read_scalar_as_bf16(b_ptr, b_dt, i);
            dst_u32[i] = static_cast<uint32_t>(sv) | (static_cast<uint32_t>(bv) << 16);
        }
    }
}

static bool pread_all(int fd, void* dest, size_t len, uint64_t offset) noexcept {
    auto* p = static_cast<uint8_t*>(dest);
    while (len) {
        const ssize_t n = ::pread(fd, p, len, static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        p += n;
        len -= n;
        offset += n;
    }
    return true;
}

// Avoid faulting tens of GiB of packed PLE pages into the process just to hash them.
static bool sha256_region(int fd, sf::pack::SfTensorDesc& d, std::vector<uint8_t>& buf) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto update = [&](uint64_t offset, uint64_t bytes) {
        while (bytes) {
            const size_t n = std::min<uint64_t>(bytes, buf.size());
            if (!pread_all(fd, buf.data(), n, offset)) return false;
            CC_SHA256_Update(&ctx, buf.data(), static_cast<CC_LONG>(n));
            offset += n;
            bytes -= n;
        }
        return true;
    };
    if (!update(d.data_offset, d.data_nbytes)) return false;
    if ((d.flags & sf::pack::SF_TENSOR_FLAG_LL12_ROW) && !update(d.sb_offset, d.sb_nbytes)) return false;
    CC_SHA256_Final(d.sha256, &ctx);
    return true;
}

struct MappedInput {
    int            fd   = -1;
    const uint8_t* base = nullptr;
    uint64_t       size = 0;
};

// These windows bound resident input pages for both the dense matrices and
// the 128 PLE shards. Keep the original mmap path for unquantized tensors.
struct AffineWindow {
    std::vector<uint8_t> scale, bias;
    bool read(const std::vector<MappedInput>& inputs, const CPackJob& job, uint32_t part,
              uint64_t row, uint64_t rows, void* data, uint32_t* sb) {
        const uint64_t stride = job.K * job.quant_bits / 8;
        const uint64_t groups = job.K / job.group_size;
        auto get = [&](const SrcSlice& s, void* dst, uint64_t width) {
            if (row + rows > s.nbytes / width) return false;
            return pread_all(inputs[s.file_idx].fd, dst, rows * width, s.offset + row * width);
        };
        auto aux = [&](const SrcSlice& s, auto& v) {
            const uint64_t width = groups * (s.src_dtype == SRC_DT_F32 ? 4u : 2u);
            v.resize(rows * width);
            return get(s, v.data(), width);
        };
        const auto& s = job.s_slice[part];
        const auto& b = job.b_slice[part];
        if (!get(job.w_slice[part], data, stride) || !aux(s, scale) || !aux(b, bias)) return false;
        interleave_sb_block(scale.data(), s.src_dtype, bias.data(), b.src_dtype, sb, rows * groups);
        return true;
    }
};

// Use bounded buffers even for 1 GiB gate_up tensors. Side tables are small
// and retained until all jobs finish, then appended in descriptor order.
static bool write_ll12(const CPackJob& job, const std::vector<MappedInput>& inputs,
                       int fd, std::vector<uint8_t>& side) {
    using namespace sf::pack::ll12;
    uint64_t elements = 0;
    for (uint32_t p = 0; p < job.num_parts; ++p) {
        const auto& sl = job.w_slice[p];
        if (sl.src_dtype != SRC_DT_BF16 || job.K % words ||
            sl.nbytes != 2 * job.E * job.part_rows[p] * job.K) return false;
        elements += sl.nbytes / 2;
    }
    const size_t header_bytes = elements / words * 4;
    side.reserve(header_bytes + elements / 512);
    side.resize(header_bytes);
    constexpr size_t chunk = 1u << 20;
    std::vector<uint8_t> packed(chunk / words * bytes);
    std::vector<uint16_t> decoded(chunk);
    size_t tile = 0;
    for (uint64_t e = 0; e < job.E; ++e) {
        for (uint32_t p = 0; p < job.num_parts; ++p) {
            const auto& sl = job.w_slice[p];
            const auto* src = reinterpret_cast<const uint16_t*>(inputs[sl.file_idx].base + sl.offset);
            const size_t stride = job.part_rows[p] * job.K;
            src += e * stride;
            for (size_t first = 0; first < stride; first += chunk) {
                const size_t n = std::min(chunk, stride - first);
                for (size_t i = 0; i < n / words; ++i)
                    if (!encode_tile(src + first + i*words, packed.data() + i*bytes, side, tile + i)) return false;
                for (size_t i = 0; i < n / words; ++i)
                    if (!decode_tile(packed.data() + i*bytes, side, decoded.data() + i*words, tile + i)) return false;
                if (std::memcmp(decoded.data(), src + first, n * 2) != 0) {
                    std::fprintf(stderr, "LL12 mismatch, source %d offset %llu, expert %llu, tile %zu\n",
                                 sl.file_idx, sl.offset, e, tile);
                    return false;
                }
                if (!pwrite_all(fd, packed.data(), n / words * bytes, job.dst_data_offset + tile * bytes))
                    return false;
                tile += n / words;
            }
        }
    }
    return tile * words == elements;
}

static bool execute_one_job(
    const CPackJob& job,
    const std::vector<MappedInput>& inputs,
    int out_fd
) noexcept {
    if (job.kind == JOB_RAW_CONCAT) {
        uint64_t cur_dst = job.dst_data_offset;
        std::vector<uint16_t> conv_buf;
        for (uint32_t p = 0; p < job.num_parts; ++p) {
            const SrcSlice& sl = job.w_slice[p];
            const uint8_t* src = inputs[static_cast<size_t>(sl.file_idx)].base + sl.offset;
            const bool direct =
                (job.dst_dtype == sf::pack::SF_DTYPE_BF16 && sl.src_dtype == SRC_DT_BF16) ||
                (job.dst_dtype == sf::pack::SF_DTYPE_F32  && sl.src_dtype == SRC_DT_F32)  ||
                (job.dst_dtype == sf::pack::SF_DTYPE_I64  && sl.src_dtype == SRC_DT_I64)  ||
                (job.dst_dtype == sf::pack::SF_DTYPE_I32  && sl.src_dtype == SRC_DT_I32);
            if (direct) {
                if (!pwrite_all(out_fd, src, sl.nbytes, cur_dst)) return false;
                cur_dst += sl.nbytes;
            } else if (job.dst_dtype == sf::pack::SF_DTYPE_BF16 &&
                       (sl.src_dtype == SRC_DT_F16 || sl.src_dtype == SRC_DT_F32)) {
                const uint64_t elem_sz = (sl.src_dtype == SRC_DT_F16) ? 2ULL : 4ULL;
                const uint64_t n_elems = sl.nbytes / elem_sz;
                constexpr uint64_t kChunk = 1ULL << 20; // 1M elements
                conv_buf.resize(static_cast<size_t>(std::min(n_elems, kChunk)));
                uint64_t done = 0;
                while (done < n_elems) {
                    const uint64_t batch = std::min(kChunk, n_elems - done);
                    for (uint64_t i = 0; i < batch; ++i) {
                        conv_buf[static_cast<size_t>(i)] = read_scalar_as_bf16(src, sl.src_dtype, done + i);
                    }
                    if (!pwrite_all(out_fd, conv_buf.data(), batch * 2ULL, cur_dst)) return false;
                    cur_dst += batch * 2ULL;
                    done    += batch;
                }
            } else {
                return false;
            }
        }
        return true;
    }

    if (job.kind == JOB_AFFINE_2D_CONCAT) {
        const uint64_t K            = job.K;
        const uint64_t row_data_b   = (K * job.quant_bits) / 8ULL;
        const uint64_t groups_per_r = K / job.group_size;
        const uint64_t row_sb_b     = groups_per_r * 4ULL; // bfloat2 = 4 B
        const uint64_t strip_swiz_b = 8ULL * row_data_b;   // 8 rows per g15d strip

        uint64_t cur_data_off = job.dst_data_offset;
        uint64_t cur_sb_off   = job.dst_sb_offset;
        uint64_t cur_swiz_off = job.dst_swizzled_offset;

        // Process in L2-cache-friendly row blocks (multiple of 8 rows, ~4-8 MiB)
        const uint64_t block_rows = std::max<uint64_t>(64ULL, (4ULL << 20) / std::max<uint64_t>(1ULL, row_data_b) & ~7ULL);
        AffineWindow window;
        std::vector<uint32_t> data_buf, sb_buf;
        std::vector<uint32_t> swiz_buf;

        for (uint32_t p = 0; p < job.num_parts; ++p) {
            const uint64_t N_part    = job.part_rows[p];
            // Read each weight block once for both views.
            uint64_t r0 = 0;
            while (r0 < N_part) {
                const uint64_t nr = std::min(block_rows, N_part - r0);
                const uint64_t n_groups = nr * groups_per_r;
                data_buf.resize(nr * row_data_b / 4);
                sb_buf.resize(static_cast<size_t>(n_groups));
                if (!window.read(inputs, job, p, r0, nr, data_buf.data(), sb_buf.data())) return false;
                if (!pwrite_all(out_fd, data_buf.data(), nr * row_data_b, cur_data_off)) return false;
                cur_data_off += nr * row_data_b;
                if (!pwrite_all(out_fd, sb_buf.data(), nr * row_sb_b, cur_sb_off + r0 * row_sb_b)) {
                    return false;
                }

                if (job.do_swizzle != 0) {
                    const uint64_t swiz_bytes = (nr / 8ULL) * strip_swiz_b;
                    swiz_buf.resize(static_cast<size_t>(swiz_bytes / 4ULL));
                    const auto* src_u32 = data_buf.data();
                    if (job.quant_bits == 4u) {
                        sf::pack::swizzle_q4_matrix_g15d(src_u32, swiz_buf.data(), nr, K);
                    } else {
                        sf::pack::swizzle_q8_matrix_g15d(src_u32, swiz_buf.data(), nr, K);
                    }
                    if (!pwrite_all(out_fd, swiz_buf.data(), swiz_bytes, cur_swiz_off + (r0 / 8ULL) * strip_swiz_b)) {
                        return false;
                    }
                }
                r0 += nr;
            }
            cur_sb_off += N_part * row_sb_b;
            if (job.do_swizzle != 0) {
                cur_swiz_off += (N_part / 8ULL) * strip_swiz_b;
            }
        }
        return true;
    }

    if (job.kind == JOB_MOE_3D) {
        const uint64_t E = job.E;
        const uint64_t K = job.K;
        uint64_t N_total = 0;
        for (uint32_t p = 0; p < job.num_parts; ++p) N_total += job.part_rows[p];

        if (job.dst_dtype == sf::pack::SF_DTYPE_BF16) {
            // Unquantized 3D BF16 per-expert concatenation (if split switch_mlp BF16)
            const uint64_t row_b = K * 2ULL;
            std::vector<uint16_t> e_buf(static_cast<size_t>(N_total * K));
            for (uint64_t e = 0; e < E; ++e) {
                uint64_t row_off = 0;
                for (uint32_t p = 0; p < job.num_parts; ++p) {
                    const uint64_t N_p = job.part_rows[p];
                    const SrcSlice& ws = job.w_slice[p];
                    const uint8_t* src = inputs[static_cast<size_t>(ws.file_idx)].base + ws.offset;
                    if (ws.src_dtype == SRC_DT_BF16) {
                        std::memcpy(e_buf.data() + row_off * K, src + e * N_p * row_b, static_cast<size_t>(N_p * row_b));
                    } else {
                        const uint64_t elem_sz = (ws.src_dtype == SRC_DT_F16) ? 2ULL : 4ULL;
                        const uint8_t* esrc = src + e * N_p * K * elem_sz;
                        for (uint64_t i = 0; i < N_p * K; ++i) {
                            e_buf[static_cast<size_t>(row_off * K + i)] = read_scalar_as_bf16(esrc, ws.src_dtype, i);
                        }
                    }
                    row_off += N_p;
                }
                if (!pwrite_all(out_fd, e_buf.data(), N_total * row_b, job.dst_data_offset + e * N_total * row_b)) {
                    return false;
                }
            }
            return true;
        }

        // At most 8 MiB per Q8 gate/up view per worker.
        const uint64_t row_data_b   = (K * job.quant_bits) / 8ULL;
        const uint64_t groups_per_r = K / job.group_size;
        const uint64_t row_sb_b     = groups_per_r * 4ULL;
        const uint64_t exp_data_b   = N_total * row_data_b;
        const uint64_t exp_sb_b     = N_total * row_sb_b;
        const uint64_t exp_swiz_b   = exp_data_b; // g15d swizzle has identical byte size to packed U32!

        constexpr uint64_t kExpBatch = 4ULL;
        AffineWindow window;
        std::vector<uint8_t>  data_batch(static_cast<size_t>(kExpBatch * exp_data_b));
        std::vector<uint32_t> sb_batch(static_cast<size_t>((kExpBatch * exp_sb_b) / 4ULL));
        std::vector<uint32_t> swiz_batch;
        if (job.do_swizzle != 0) {
            swiz_batch.resize(static_cast<size_t>((kExpBatch * exp_swiz_b) / 4ULL));
        }

        for (uint64_t e0 = 0; e0 < E; e0 += kExpBatch) {
            const uint64_t ne = std::min(kExpBatch, E - e0);
            for (uint64_t bi = 0; bi < ne; ++bi) {
                const uint64_t e = e0 + bi;
                uint64_t row_off = 0;
                for (uint32_t p = 0; p < job.num_parts; ++p) {
                    const uint64_t N_p       = job.part_rows[p];
                    uint8_t* w_dst = data_batch.data() + bi * exp_data_b + row_off * row_data_b;
                    uint32_t* sb_dst = sb_batch.data() + (bi * N_total + row_off) * groups_per_r;
                    if (!window.read(inputs, job, p, e * N_p, N_p, w_dst, sb_dst)) return false;

                    if (job.do_swizzle != 0) {
                        uint32_t* sw_dst = swiz_batch.data() + (bi * exp_swiz_b + row_off * row_data_b) / 4ULL;
                        const auto* w_u32 = reinterpret_cast<const uint32_t*>(w_dst);
                        if (job.quant_bits == 4u) {
                            sf::pack::swizzle_q4_matrix_g15d(w_u32, sw_dst, N_p, K);
                        } else {
                            sf::pack::swizzle_q8_matrix_g15d(w_u32, sw_dst, N_p, K);
                        }
                    }
                    row_off += N_p;
                }
            }

            if (!pwrite_all(out_fd, data_batch.data(), ne * exp_data_b, job.dst_data_offset + e0 * exp_data_b)) {
                return false;
            }
            if (!pwrite_all(out_fd, sb_batch.data(), ne * exp_sb_b, job.dst_sb_offset + e0 * exp_sb_b)) {
                return false;
            }
            if (job.do_swizzle != 0) {
                if (!pwrite_all(out_fd, swiz_batch.data(), ne * exp_swiz_b, job.dst_swizzled_offset + e0 * exp_swiz_b)) {
                    return false;
                }
            }
        }
        return true;
    }

    if (job.kind == JOB_QUANT_BF16_TO_Q4_2D_CONCAT) {
        // Group-64 MLX affine 4-bit quantization of 1..4 BF16/F16/F32 2D matrices + bfloat2(s,b) + g15d swizzle
        const uint64_t K            = job.K;
        const uint64_t G            = 64ULL;
        const uint64_t u32_per_row  = K / 8ULL;
        const uint64_t row_data_b   = u32_per_row * 4ULL;
        const uint64_t groups_per_r = K / G;
        const uint64_t row_sb_b     = groups_per_r * 4ULL;

        uint64_t N_total = 0;
        for (uint32_t p = 0; p < job.num_parts; ++p) N_total += job.part_rows[p];

        std::vector<uint32_t> q_data(static_cast<size_t>(N_total * u32_per_row), 0u);
        std::vector<uint32_t> sb_data(static_cast<size_t>(N_total * groups_per_r), 0u);

        uint64_t row_cursor = 0;
        for (uint32_t p = 0; p < job.num_parts; ++p) {
            const uint64_t N_p       = job.part_rows[p];
            const SrcSlice& ws       = job.w_slice[p];
            const uint8_t* src_base  = inputs[static_cast<size_t>(ws.file_idx)].base + ws.offset;
            const uint64_t elem_sz   = (ws.src_dtype == SRC_DT_F32) ? 4ULL : 2ULL;

            for (uint64_t r = 0; r < N_p; ++r) {
                const uint8_t* row_src = src_base + r * K * elem_sz;
                uint32_t* row_q        = q_data.data()  + (row_cursor + r) * u32_per_row;
                uint32_t* row_sb       = sb_data.data() + (row_cursor + r) * groups_per_r;

                for (uint64_t g = 0; g < groups_per_r; ++g) {
                    float vals[64];
                    float w_min = 0.0f;
                    float w_max = 0.0f;
                    for (uint64_t j = 0; j < 64ULL; ++j) {
                        const float v = read_scalar_as_fp32(row_src, ws.src_dtype, g * 64ULL + j);
                        vals[j] = v;
                        if (j == 0) {
                            w_min = v;
                            w_max = v;
                        } else {
                            if (v < w_min) w_min = v;
                            if (v > w_max) w_max = v;
                        }
                    }

                    const uint16_t bias_bf16  = fp32_to_bf16_rne(w_min);
                    const float    bias_f     = bf16_to_fp32(bias_bf16);
                    const float    span       = w_max - bias_f;
                    const uint16_t scale_bf16 = (span > 0.0f) ? fp32_to_bf16_rne(span / 15.0f) : 0u;
                    const float    scale_f    = bf16_to_fp32(scale_bf16);
                    const float    inv_scale  = (scale_f > 0.0f) ? (1.0f / scale_f) : 0.0f;

                    row_sb[g] = static_cast<uint32_t>(scale_bf16) | (static_cast<uint32_t>(bias_bf16) << 16);

                    for (uint64_t u = 0; u < 8ULL; ++u) {
                        uint32_t word = 0u;
                        for (uint64_t m = 0; m < 8ULL; ++m) {
                            int q = 0;
                            if (scale_f > 0.0f) {
                                q = static_cast<int>(std::nearbyintf((vals[u * 8ULL + m] - bias_f) * inv_scale));
                                if (q < 0) q = 0;
                                if (q > 15) q = 15;
                            }
                            word |= static_cast<uint32_t>(q) << (m * 4u);
                        }
                        row_q[g * 8ULL + u] = word;
                    }
                }
            }
            row_cursor += N_p;
        }

        if (!pwrite_all(out_fd, q_data.data(), N_total * row_data_b, job.dst_data_offset)) return false;
        if (!pwrite_all(out_fd, sb_data.data(), N_total * row_sb_b, job.dst_sb_offset)) return false;

        if (job.do_swizzle != 0) {
            std::vector<uint32_t> swiz(q_data.size());
            sf::pack::swizzle_q4_matrix_g15d(q_data.data(), swiz.data(), N_total, K);
            if (!pwrite_all(out_fd, swiz.data(), N_total * row_data_b, job.dst_swizzled_offset)) return false;
        }
        return true;
    }

    return false;
}

} // namespace

extern "C" int sf_execute_pack_plan(
    const char* out_path,
    uint64_t total_file_bytes,
    sf::pack::SfPackHeader* io_header,
    sf::pack::SfTensorDesc* io_descs,
    uint32_t num_descs,
    const char** src_file_paths,
    uint32_t num_src_files,
    const CPackJob* jobs,
    uint32_t num_jobs,
    uint32_t num_threads,
    const char* manifest, uint64_t manifest_len
) {
    // Q8 is often packed alongside a resident server. Avoid displacing its
    // file-backed pages with the one-pass reads and writes on these handles.
    auto streaming_io = [&](int fd) {
        if (io_header->default_quant_bits == 8u) (void)::fcntl(fd, F_NOCACHE, 1);
    };
    // 1. mmap all input safetensors shards PROT_READ
    std::vector<MappedInput> inputs(num_src_files);
    auto cleanup_inputs = [&]() {
        for (auto& in : inputs) {
            if (in.base != nullptr && in.size > 0) {
                ::munmap(const_cast<uint8_t*>(in.base), static_cast<size_t>(in.size));
            }
            if (in.fd >= 0) ::close(in.fd);
        }
    };

    for (uint32_t i = 0; i < num_src_files; ++i) {
        int fd = ::open(src_file_paths[i], O_RDONLY);
        if (fd < 0) {
            cleanup_inputs();
            return -10;
        }
        streaming_io(fd);
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            cleanup_inputs();
            return -11;
        }
        void* p = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED || p == nullptr) {
            ::close(fd);
            cleanup_inputs();
            return -12;
        }
        ::madvise(p, static_cast<size_t>(st.st_size), MADV_SEQUENTIAL);
        inputs[i].fd   = fd;
        inputs[i].base = static_cast<const uint8_t*>(p);
        inputs[i].size = static_cast<uint64_t>(st.st_size);
    }

    // 2. Open and pre-size output .sfpack file
    int out_fd = ::open(out_path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (out_fd < 0) {
        cleanup_inputs();
        return -20;
    }
    streaming_io(out_fd);
    if (::ftruncate(out_fd, static_cast<off_t>(total_file_bytes)) != 0) {
        ::close(out_fd);
        cleanup_inputs();
        return -21;
    }

    const uint32_t workers = std::max(1u, std::min(32u, num_threads));
    std::vector<std::vector<uint8_t>> sides(num_jobs);
    for (uint32_t j = 0; j < num_jobs; ++j) {
        if (jobs[j].kind != JOB_LL12) continue;
        for (uint32_t p = 0; p < jobs[j].num_parts; ++p) {
            const auto& sl = jobs[j].w_slice[p];
            const auto len = inputs[sl.file_idx].size;
            if (sl.offset > len || sl.nbytes > len - sl.offset) {
                ::close(out_fd);
                cleanup_inputs();
                return -22;
            }
        }
    }

    // 3. Pass 1: Execute all write/swizzle/quantize jobs in parallel
    {
        std::atomic<uint32_t> next_job{0};
        std::atomic<int>      err_code{0};
        std::vector<std::thread> pool;
        const uint32_t nw = std::min(workers, std::max(1u, num_jobs));
        pool.reserve(nw);
        for (uint32_t t = 0; t < nw; ++t) {
            pool.emplace_back([&]() {
                while (err_code.load(std::memory_order_relaxed) == 0) {
                    const uint32_t j = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (j >= num_jobs) break;
                    const bool ok = jobs[j].kind == JOB_LL12
                        ? write_ll12(jobs[j], inputs, out_fd, sides[j])
                        : execute_one_job(jobs[j], inputs, out_fd);
                    if (!ok) {
                        err_code.store(-30 - static_cast<int>(jobs[j].kind), std::memory_order_relaxed);
                        break;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        if (err_code.load() != 0) {
            ::close(out_fd);
            cleanup_inputs();
            return err_code.load();
        }
    }

    cleanup_inputs();

    // The planner can determine the main payload size from metadata alone.
    // Exact side sizes are known only after counting all escaping exponents.
    for (uint32_t d = 0; d < num_descs; ++d) {
        auto& desc = io_descs[d];
        if (desc.flags & sf::pack::SF_TENSOR_FLAG_EXTERNAL_PLE) {
            if (manifest_len != desc.data_nbytes ||
                !pwrite_all(out_fd, manifest, manifest_len, desc.data_offset)) {
                ::close(out_fd);
                return -36;
            }
        }
        if (!(desc.flags & sf::pack::SF_TENSOR_FLAG_LL12_ROW)) continue;
        const auto* job = std::find_if(jobs, jobs + num_jobs, [&](const auto& j) {
            return j.kind == JOB_LL12 && j.dst_data_offset == desc.data_offset;
        });
        if (job == jobs + num_jobs) { ::close(out_fd); return -37; }
        auto& side = sides[job - jobs];
        desc.sb_offset = (total_file_bytes + 255) & ~255ULL;
        desc.sb_nbytes = side.size();
        total_file_bytes = desc.sb_offset + desc.sb_nbytes;
        if (side.empty() || !pwrite_all(out_fd, side.data(), side.size(), desc.sb_offset)) {
            ::close(out_fd);
            return -38;
        }
        side.clear();
        side.shrink_to_fit();
    }
    constexpr auto page = sf::pack::kSfPackPageAlign;
    total_file_bytes = (total_file_bytes + page - 1) & ~(page - 1);
    if (::ftruncate(out_fd, total_file_bytes) != 0) { ::close(out_fd); return -39; }
    io_header->total_file_bytes = total_file_bytes;

    // 4. Stream per-descriptor SHA-256 largest-first, with one bounded buffer per worker.
    std::vector<uint32_t> desc_order(num_descs);
    std::iota(desc_order.begin(), desc_order.end(), 0u);
    std::sort(desc_order.begin(), desc_order.end(), [&](uint32_t a, uint32_t b) {
        return io_descs[a].data_nbytes > io_descs[b].data_nbytes;
    });

    {
        std::atomic<uint32_t> next_d{0};
        std::atomic<bool> failed{false};
        std::vector<std::thread> pool;
        const uint32_t nw = std::min(workers, std::max(1u, num_descs));
        pool.reserve(nw);
        for (uint32_t t = 0; t < nw; ++t) {
            pool.emplace_back([&]() {
                std::vector<uint8_t> buf(4u << 20);
                while (!failed.load(std::memory_order_relaxed)) {
                    const uint32_t ord = next_d.fetch_add(1, std::memory_order_relaxed);
                    if (ord >= num_descs) break;
                    sf::pack::SfTensorDesc& d = io_descs[desc_order[ord]];
                    if (!sha256_region(out_fd, d, buf)) failed.store(true);
                }
            });
        }
        for (auto& th : pool) th.join();
        if (failed.load()) { ::close(out_fd); return -40; }
    }

    // 5. Compute table_sha256 over SfPackHeader[0..95] + SfTensorDesc[0..num_descs-1] and pwrite header + table
    {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, reinterpret_cast<const uint8_t*>(io_header), 96u);
        const uint64_t table_bytes = static_cast<uint64_t>(num_descs) * sizeof(sf::pack::SfTensorDesc);
        if (table_bytes > 0) {
            CC_SHA256_Update(&ctx, reinterpret_cast<const uint8_t*>(io_descs), static_cast<CC_LONG>(table_bytes));
        }
        CC_SHA256_Final(io_header->table_sha256, &ctx);

        if (!pwrite_all(out_fd, io_header, sizeof(sf::pack::SfPackHeader), 0)) {
            ::close(out_fd);
            return -50;
        }
        if (table_bytes > 0 && !pwrite_all(out_fd, io_descs, table_bytes, io_header->table_offset)) {
            ::close(out_fd);
            return -51;
        }
    }

    ::close(out_fd);
    return 0;
}
"""


# ============================================================================
# Ctypes Structures Matching C++ POD ABI 1:1
# ============================================================================
class CSfPackHeader(ctypes.Structure):
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_char * 8),
        ("version", ctypes.c_uint32),
        ("pack_kind", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("default_quant_bits", ctypes.c_uint32),
        ("default_group_size", ctypes.c_uint32),
        ("num_tensors", ctypes.c_uint32),
        ("table_offset", ctypes.c_uint64),
        ("data_offset", ctypes.c_uint64),
        ("total_file_bytes", ctypes.c_uint64),
        ("reserved0", ctypes.c_uint64),
        ("source_sha256", ctypes.c_uint8 * 32),
        ("table_sha256", ctypes.c_uint8 * 32),
    ]


assert ctypes.sizeof(CSfPackHeader) == 128, f"CSfPackHeader size {ctypes.sizeof(CSfPackHeader)} != 128"


class CSfTensorDesc(ctypes.Structure):
    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("name", ctypes.c_char * 96),
        ("role", ctypes.c_uint32),
        ("layer_idx", ctypes.c_int32),
        ("sub_idx", ctypes.c_int32),
        ("dtype", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("ndim", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("shape", ctypes.c_uint64 * 4),
        ("data_offset", ctypes.c_uint64),
        ("data_nbytes", ctypes.c_uint64),
        ("sb_offset", ctypes.c_uint64),
        ("sb_nbytes", ctypes.c_uint64),
        ("bias_offset", ctypes.c_uint64),
        ("bias_nbytes", ctypes.c_uint64),
        ("swizzled_offset", ctypes.c_uint64),
        ("swizzled_nbytes", ctypes.c_uint64),
        ("sha256", ctypes.c_uint8 * 32),
    ]


assert ctypes.sizeof(CSfTensorDesc) == 256, f"CSfTensorDesc size {ctypes.sizeof(CSfTensorDesc)} != 256"


class CSrcSlice(ctypes.Structure):
    _fields_ = [
        ("file_idx", ctypes.c_int32),
        ("src_dtype", ctypes.c_uint32),
        ("offset", ctypes.c_uint64),
        ("nbytes", ctypes.c_uint64),
    ]


class CCPackJob(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("num_parts", ctypes.c_uint32),
        ("dst_dtype", ctypes.c_uint32),
        ("quant_bits", ctypes.c_uint32),
        ("group_size", ctypes.c_uint32),
        ("do_swizzle", ctypes.c_uint32),
        ("E", ctypes.c_uint64),
        ("K", ctypes.c_uint64),
        ("part_rows", ctypes.c_uint64 * 4),
        ("w_slice", CSrcSlice * 4),
        ("s_slice", CSrcSlice * 4),
        ("b_slice", CSrcSlice * 4),
        ("dst_data_offset", ctypes.c_uint64),
        ("dst_sb_offset", ctypes.c_uint64),
        ("dst_swizzled_offset", ctypes.c_uint64),
    ]


def ensure_cpp_helper_dylib(repo_root: Path) -> ctypes.CDLL:
    build_dir = repo_root / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    dylib_path = build_dir / "sf_swizzle_helper.dylib"
    hash_path = build_dir / "sf_swizzle_helper.sha256"
    include_dir = repo_root / "include"
    cpu = os.environ.get("CPU", "native")

    src_hash = hashlib.sha256(
        CPP_HELPER_SOURCE.encode("utf-8") + (include_dir / "sf_pack.h").read_bytes()
        + (include_dir / "sf_config.h").read_bytes() + (repo_root / "pack/sf_ll12_codec.hpp").read_bytes()
        + cpu.encode("utf-8") + subprocess.check_output(["clang++", "--version"])
    ).hexdigest()

    need_compile = not dylib_path.exists() or not hash_path.exists()
    if not need_compile:
        try:
            need_compile = hash_path.read_text().strip() != src_hash
        except OSError:
            need_compile = True

    if need_compile:
        with tempfile.NamedTemporaryFile("w", suffix=".cpp", delete=False) as tf:
            tf.write(CPP_HELPER_SOURCE)
            tmp_cpp = Path(tf.name)
        tmp_dylib = build_dir / f"sf_swizzle_helper.dylib.tmp.{os.getpid()}"
        try:
            cmd = [
                "clang++",
                "-std=c++20",
                "-O3",
                f"-mcpu={cpu}",
                "-pthread",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{include_dir}",
                f"-I{repo_root / 'pack'}",
                "-dynamiclib",
                str(tmp_cpp),
                "-o",
                str(tmp_dylib),
            ]
            subprocess.run(cmd, check=True)
            os.replace(tmp_dylib, dylib_path)
            hash_path.write_text(src_hash)
        finally:
            try:
                tmp_cpp.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                tmp_dylib.unlink(missing_ok=True)
            except OSError:
                pass

    lib = ctypes.CDLL(str(dylib_path))
    lib.sf_execute_pack_plan.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.POINTER(CSfPackHeader),
        ctypes.POINTER(CSfTensorDesc),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_uint32,
        ctypes.POINTER(CCPackJob),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint64,
    ]
    lib.sf_execute_pack_plan.restype = ctypes.c_int
    return lib


# ============================================================================
# Safetensors Directory Indexer (Metadata-only read, zero weight copies!)
# ============================================================================
@dataclass
class StTensorEntry:
    key: str
    file_idx: int
    file_path: str
    dtype: str
    src_dt_code: int
    elem_bytes: int
    shape: Tuple[int, ...]
    abs_offset: int
    nbytes: int

    def to_cslice(self) -> CSrcSlice:
        return CSrcSlice(self.file_idx, self.src_dt_code, self.abs_offset, self.nbytes)


class SafetensorsRepo:
    def __init__(self, model_dir: Path, file_table: List[str]):
        self.model_dir = model_dir.resolve()
        if not self.model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {self.model_dir}")

        self.config_path = self.model_dir / "config.json"
        self.config = json.loads(self.config_path.read_text()) if self.config_path.exists() else {}

        index = self.model_dir / "model.safetensors.index.json"
        weight_map = None
        if index.is_file():
            weight_map = json.loads(index.read_bytes())["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Invalid weight_map in {index}")
            files = sorted(set(weight_map.values()))
            if any(Path(name).name != name or not name.endswith(".safetensors") for name in files):
                raise ValueError(f"Invalid shard file in {index}")
            st_files = [str(self.model_dir / name) for name in files]
        else:
            st_files = sorted(glob.glob(str(self.model_dir / "*.safetensors")))
        if not st_files:
            raise FileNotFoundError(f"No *.safetensors files found in {self.model_dir}")

        self.tensors: Dict[str, StTensorEntry] = {}
        self.consumed: set[str] = set()
        self.file_metadata: Dict[str, dict] = {}
        self.meta_hasher = hashlib.sha256()
        if self.config_path.exists():
            self.meta_hasher.update(self.config_path.read_bytes())

        for sf_path in st_files:
            if sf_path in file_table:
                fidx = file_table.index(sf_path)
            else:
                fidx = len(file_table)
                file_table.append(sf_path)

            with open(sf_path, "rb") as f:
                file_size = os.fstat(f.fileno()).st_size
                hlen_raw = f.read(8)
                if len(hlen_raw) != 8:
                    raise ValueError(f"Truncated safetensors header in {sf_path}")
                hlen = int.from_bytes(hlen_raw, "little")
                if hlen > min(file_size - 8, 100_000_000):
                    raise ValueError(f"Invalid safetensors header size in {sf_path}")
                hdr_bytes = f.read(hlen)
                self.file_metadata[sf_path] = dict(file=Path(sf_path).name, file_size=file_size,
                                                   header_sha256=hashlib.sha256(hdr_bytes).hexdigest())
                self.meta_hasher.update(os.path.basename(sf_path).encode("utf-8"))
                self.meta_hasher.update(hdr_bytes)
                hdr = json.loads(hdr_bytes)
                data_start = 8 + hlen

            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                if k in self.tensors or (weight_map is not None and weight_map.get(k) != Path(sf_path).name):
                    raise ValueError(f"Duplicate or misindexed tensor {k} in {sf_path}")
                dt = info["dtype"]
                if dt not in ST_DTYPE_MAP:
                    raise ValueError(f"Unsupported safetensors dtype '{dt}' for tensor '{k}' in {sf_path}")
                dt_code, elem_b = ST_DTYPE_MAP[dt]
                sh = tuple(int(x) for x in info["shape"])
                o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if not 0 <= o0 <= o1 <= file_size - data_start or any(dim < 0 for dim in sh):
                    raise ValueError(f"Invalid tensor bounds for {k} in {sf_path}")
                nb = o1 - o0
                numel = 1
                for dim in sh:
                    numel *= dim
                if nb != numel * elem_b:
                    raise ValueError(f"Byte length mismatch on '{k}': {nb} != {numel * elem_b}")
                self.tensors[k] = StTensorEntry(
                    key=k,
                    file_idx=fidx,
                    file_path=sf_path,
                    dtype=dt,
                    src_dt_code=dt_code,
                    elem_bytes=elem_b,
                    shape=sh,
                    abs_offset=data_start + o0,
                    nbytes=nb,
                )
        if weight_map is not None and self.tensors.keys() != weight_map.keys():
            raise ValueError(f"Missing indexed tensors: {sorted(weight_map.keys() - self.tensors.keys())[:5]}")

    def has_key(self, k: str) -> bool:
        return k in self.tensors

    def take(self, k: str) -> StTensorEntry:
        if k not in self.tensors:
            raise KeyError(f"Missing required tensor '{k}' in {self.model_dir}")
        self.consumed.add(k)
        return self.tensors[k]

    def read_raw_bytes(self, entry: StTensorEntry) -> bytes:
        with open(entry.file_path, "rb") as f:
            f.seek(entry.abs_offset)
            return f.read(entry.nbytes)


@dataclass
class ResolvedLinear:
    is_quant: bool
    sf_dtype: int
    quant_bits: int
    group_size: int
    logical_shape: Tuple[int, ...]
    weight: StTensorEntry
    scales: Optional[StTensorEntry] = None
    biases: Optional[StTensorEntry] = None


def resolve_linear_or_raw(
    repo: SafetensorsRepo,
    base_key: str,
    expected_shape: Tuple[int, ...],
    allow_no_weight_suffix: bool = False,
) -> ResolvedLinear:
    s_key = f"{base_key}.scales"
    b_key = f"{base_key}.biases"
    w_key = f"{base_key}.weight"

    if repo.has_key(s_key) and repo.has_key(b_key):
        w = repo.take(w_key)
        s = repo.take(s_key)
        b = repo.take(b_key)
        if w.dtype != "U32":
            raise ValueError(f"Quantized weight '{w_key}' must have dtype U32, got {w.dtype}")
        if s.dtype not in ("BF16", "F16", "F32") or b.dtype not in ("BF16", "F16", "F32"):
            raise ValueError(f"Invalid affine scale or bias dtype for '{base_key}': {s.dtype}, {b.dtype}")
        if s.shape != b.shape:
            raise ValueError(f"Scales/biases shape mismatch for '{base_key}': {s.shape} vs {b.shape}")
        if w.shape[:-1] != expected_shape[:-1] or s.shape[:-1] != expected_shape[:-1]:
            raise ValueError(
                f"Leading dims mismatch on '{base_key}': got w={w.shape}, s={s.shape}, expected={expected_shape}"
            )
        k_expected = expected_shape[-1]
        k_packed_u32 = w.shape[-1]
        k_groups = s.shape[-1]
        if (k_packed_u32 * 32) % k_expected != 0:
            raise ValueError(f"Invalid packed U32 cols {k_packed_u32} for K={k_expected} on '{base_key}'")
        bits = (k_packed_u32 * 32) // k_expected
        if bits not in (4, 8):
            raise ValueError(f"Unsupported affine bitwidth {bits} on '{base_key}' (only 4 or 8 supported)")
        if k_expected % k_groups != 0:
            raise ValueError(f"K={k_expected} not divisible by groups={k_groups} on '{base_key}'")
        gs = k_expected // k_groups
        if gs not in (32, 64, 128):
            raise ValueError(f"Unsupported group_size={gs} on '{base_key}'")
        sf_dt = SF_DTYPE_Q4_AFFINE if bits == 4 else SF_DTYPE_Q8_AFFINE
        return ResolvedLinear(True, sf_dt, bits, gs, expected_shape, w, s, b)

    if repo.has_key(w_key):
        w = repo.take(w_key)
    elif allow_no_weight_suffix and repo.has_key(base_key):
        w = repo.take(base_key)
    else:
        raise KeyError(f"Could not find quantized or BF16 tensor for '{base_key}' in {repo.model_dir}")

    if w.shape != expected_shape:
        raise ValueError(f"Shape mismatch on '{w.key}': got {w.shape}, expected {expected_shape}")
    if w.dtype not in ("BF16", "F16", "F32"):
        raise ValueError(f"Unexpected unquantized dtype '{w.dtype}' on '{w.key}'")
    # Convert any F16 weights to BF16 so all Metal bfloat* kernels execute bit-exact
    sf_dt = SF_DTYPE_F32 if w.dtype == "F32" else SF_DTYPE_BF16
    q_bits = 32 if sf_dt == SF_DTYPE_F32 else 16
    return ResolvedLinear(False, sf_dt, q_bits, 0, expected_shape, w)


# ============================================================================
# Pack Layout Builder (256 B tensor alignment, 16 KiB page alignment, zero-copy sub-views)
# ============================================================================
@dataclass
class PlannedDesc:
    name: str
    role: int
    layer_idx: int
    sub_idx: int
    dtype: int
    flags: int
    group_size: int
    shape: Tuple[int, ...]
    rel_data_offset: int
    data_nbytes: int
    rel_sb_offset: int = 0
    sb_nbytes: int = 0
    rel_swizzled_offset: int = 0
    swizzled_nbytes: int = 0


@dataclass
class PlannedJob:
    kind: int
    dst_dtype: int
    quant_bits: int
    group_size: int
    do_swizzle: bool
    E: int
    K: int
    part_rows: List[int]
    w_slices: List[CSrcSlice]
    s_slices: List[CSrcSlice] = field(default_factory=list)
    b_slices: List[CSrcSlice] = field(default_factory=list)
    rel_data_offset: int = 0
    rel_sb_offset: int = 0
    rel_swizzled_offset: int = 0


class PackPlanner:
    def __init__(self, enable_swizzle: bool = True, compact_ll12: bool = False,
                 moe_swizzle: Optional[bool] = None):
        self.enable_swizzle = enable_swizzle
        self.moe_swizzle = moe_swizzle
        self.compact_ll12 = compact_ll12
        self.manifest = b""
        self.cursor = 0  # Relative to header.data_offset (which is 16 KiB aligned => 256 B aligned)
        self.descs: List[PlannedDesc] = []
        self.jobs: List[PlannedJob] = []
        self.pack_flags = SF_PACK_FLAG_NONE

    def alloc(self, nbytes: int) -> int:
        assert nbytes > 0
        self.cursor = align_up(self.cursor, SF_TENSOR_ALIGN)
        off = self.cursor
        self.cursor += nbytes
        return off

    def add_1d_or_raw(
        self,
        name: str,
        role: int,
        layer_idx: int,
        entry: StTensorEntry,
        logical_shape: Tuple[int, ...],
        flags: int = SF_TENSOR_FLAG_NONE,
        sub_idx: int = -1,
    ) -> None:
        if entry.dtype == "I64":
            dst_dt, dst_eb = SF_DTYPE_I64, 8
        elif entry.dtype == "I32":
            dst_dt, dst_eb = SF_DTYPE_I32, 4
        elif entry.dtype == "F32":
            dst_dt, dst_eb = SF_DTYPE_F32, 4
        else:
            # BF16 or F16 -> stored as BF16
            dst_dt, dst_eb = SF_DTYPE_BF16, 2

        numel = 1
        for d in logical_shape:
            numel *= d
        data_nb = numel * dst_eb
        d_off = self.alloc(data_nb)

        self.descs.append(
            PlannedDesc(
                name=name,
                role=role,
                layer_idx=layer_idx,
                sub_idx=sub_idx,
                dtype=dst_dt,
                flags=flags,
                group_size=0,
                shape=logical_shape,
                rel_data_offset=d_off,
                data_nbytes=data_nb,
            )
        )
        self.jobs.append(
            PlannedJob(
                kind=JOB_RAW_CONCAT,
                dst_dtype=dst_dt,
                quant_bits=dst_eb * 8,
                group_size=0,
                do_swizzle=False,
                E=1,
                K=logical_shape[-1],
                part_rows=[logical_shape[0]],
                w_slices=[entry.to_cslice()],
                rel_data_offset=d_off,
            )
        )

    def add_2d_group(
        self,
        parts: Sequence[Tuple[str, int, ResolvedLinear]],
        layer_idx: int,
        fused_name: Optional[str] = None,
        fused_role: Optional[int] = None,
        allow_swizzle: bool = True,
    ) -> None:
        """
        Emits 1..4 co-input 2D projections (N_i, K).
        Whenever all parts share identical `(sf_dtype, group_size)` and `fused_role` is
        provided, packs them contiguously ONCE in memory and emits BOTH the fused
        `SfTensorDesc` AND zero-copy 256-byte-aligned sub-view `SfTensorDesc` entries
        for each individual projection (`0` bytes duplicated!).
        """
        assert 1 <= len(parts) <= 4
        first = parts[0][2]
        K = first.logical_shape[1]
        can_fuse = (
            len(parts) > 1
            and fused_name is not None
            and fused_role is not None
            and all(
                p[2].is_quant == first.is_quant
                and p[2].sf_dtype == first.sf_dtype
                and p[2].group_size == first.group_size
                and p[2].logical_shape[1] == K
                for p in parts
            )
        )

        if not can_fuse and len(parts) > 1:
            for pname, prole, plin in parts:
                self.add_2d_group([(pname, prole, plin)], layer_idx, allow_swizzle=allow_swizzle)
            return

        N_total = sum(p[2].logical_shape[0] for p in parts)

        if first.is_quant:
            self.pack_flags |= SF_PACK_FLAG_QUANT_AFFINE
            bits = first.quant_bits
            gs = first.group_size
            row_data_b = (K * bits) // 8
            row_sb_b = (K // gs) * 4  # bfloat2 = 4 B
            do_swiz = (
                self.enable_swizzle
                and allow_swizzle
                and all(
                    can_swizzle_q4(p[2].logical_shape[0], K)
                    if bits == 4
                    else can_swizzle_q8(p[2].logical_shape[0], K)
                    for p in parts
                )
            )
            t_flags = SF_TENSOR_FLAG_INTERLEAVED_SB
            if do_swiz:
                t_flags |= SF_TENSOR_FLAG_HAS_SWIZZLE
                self.pack_flags |= SF_PACK_FLAG_HAS_G15D_SWIZZLE

            d_off = self.alloc(N_total * row_data_b)
            sb_off = self.alloc(N_total * row_sb_b)
            sw_off = self.alloc(N_total * row_data_b) if do_swiz else 0

            if can_fuse:
                self.pack_flags |= SF_PACK_FLAG_FUSED_PROJECTIONS
                self.descs.append(
                    PlannedDesc(
                        name=fused_name,  # type: ignore[arg-type]
                        role=fused_role,  # type: ignore[arg-type]
                        layer_idx=layer_idx,
                        sub_idx=-1,
                        dtype=first.sf_dtype,
                        flags=t_flags,
                        group_size=gs,
                        shape=(N_total, K),
                        rel_data_offset=d_off,
                        data_nbytes=N_total * row_data_b,
                        rel_sb_offset=sb_off,
                        sb_nbytes=N_total * row_sb_b,
                        rel_swizzled_offset=sw_off,
                        swizzled_nbytes=(N_total * row_data_b) if do_swiz else 0,
                    )
                )

            r_cur = 0
            for pname, prole, plin in parts:
                n_p = plin.logical_shape[0]
                sub_d_off = d_off + r_cur * row_data_b
                sub_sb_off = sb_off + r_cur * row_sb_b
                sub_sw_off = (sw_off + r_cur * row_data_b) if do_swiz else 0
                assert sub_d_off % SF_TENSOR_ALIGN == 0
                assert sub_sb_off % SF_TENSOR_ALIGN == 0
                assert sub_sw_off % SF_TENSOR_ALIGN == 0
                self.descs.append(
                    PlannedDesc(
                        name=pname,
                        role=prole,
                        layer_idx=layer_idx,
                        sub_idx=-1,
                        dtype=plin.sf_dtype,
                        flags=t_flags,
                        group_size=gs,
                        shape=(n_p, K),
                        rel_data_offset=sub_d_off,
                        data_nbytes=n_p * row_data_b,
                        rel_sb_offset=sub_sb_off,
                        sb_nbytes=n_p * row_sb_b,
                        rel_swizzled_offset=sub_sw_off,
                        swizzled_nbytes=(n_p * row_data_b) if do_swiz else 0,
                    )
                )
                r_cur += n_p

            self.jobs.append(
                PlannedJob(
                    kind=JOB_AFFINE_2D_CONCAT,
                    dst_dtype=first.sf_dtype,
                    quant_bits=bits,
                    group_size=gs,
                    do_swizzle=do_swiz,
                    E=1,
                    K=K,
                    part_rows=[p[2].logical_shape[0] for p in parts],
                    w_slices=[p[2].weight.to_cslice() for p in parts],
                    s_slices=[p[2].scales.to_cslice() for p in parts],  # type: ignore[union-attr]
                    b_slices=[p[2].biases.to_cslice() for p in parts],  # type: ignore[union-attr]
                    rel_data_offset=d_off,
                    rel_sb_offset=sb_off,
                    rel_swizzled_offset=sw_off,
                )
            )
        else:
            # Unquantized BF16 / F32 2D matrix or co-input fusion
            elem_b = 4 if first.sf_dtype == SF_DTYPE_F32 else 2
            row_b = K * elem_b
            d_off = self.alloc(N_total * row_b)
            if can_fuse:
                self.pack_flags |= SF_PACK_FLAG_FUSED_PROJECTIONS
                self.descs.append(
                    PlannedDesc(
                        name=fused_name,  # type: ignore[arg-type]
                        role=fused_role,  # type: ignore[arg-type]
                        layer_idx=layer_idx,
                        sub_idx=-1,
                        dtype=first.sf_dtype,
                        flags=SF_TENSOR_FLAG_NONE,
                        group_size=0,
                        shape=(N_total, K),
                        rel_data_offset=d_off,
                        data_nbytes=N_total * row_b,
                    )
                )

            r_cur = 0
            for pname, prole, plin in parts:
                n_p = plin.logical_shape[0]
                sub_d_off = d_off + r_cur * row_b
                assert sub_d_off % SF_TENSOR_ALIGN == 0
                self.descs.append(
                    PlannedDesc(
                        name=pname,
                        role=prole,
                        layer_idx=layer_idx,
                        sub_idx=-1,
                        dtype=plin.sf_dtype,
                        flags=SF_TENSOR_FLAG_NONE,
                        group_size=0,
                        shape=(n_p, K),
                        rel_data_offset=sub_d_off,
                        data_nbytes=n_p * row_b,
                    )
                )
                r_cur += n_p

            self.jobs.append(
                PlannedJob(
                    kind=JOB_RAW_CONCAT,
                    dst_dtype=first.sf_dtype,
                    quant_bits=elem_b * 8,
                    group_size=0,
                    do_swizzle=False,
                    E=1,
                    K=K,
                    part_rows=[p[2].logical_shape[0] for p in parts],
                    w_slices=[p[2].weight.to_cslice() for p in parts],
                    rel_data_offset=d_off,
                )
            )

    def add_2d_quantize_bf16_to_q4_g64(
        self,
        parts: Sequence[Tuple[str, int, StTensorEntry, Tuple[int, int]]],
        layer_idx: int,
        fused_name: Optional[str] = None,
        fused_role: Optional[int] = None,
    ) -> None:
        """
        Quantizes 1..3 BF16/F16/F32 2D DFlash2 linear projections to Q4_G64 with
        interleaved `bfloat2(scale, bias)` + `applegpu_g15d` swizzle, emitting both
        fused and zero-copy sub-view descriptors!
        """
        K = parts[0][3][1]
        assert K % 64 == 0
        N_total = sum(p[3][0] for p in parts)
        gs = 64
        row_data_b = K // 2  # 4-bit = 0.5 B/elem
        row_sb_b = (K // gs) * 4
        do_swiz = self.enable_swizzle and all(can_swizzle_q4(p[3][0], K) for p in parts)

        self.pack_flags |= SF_PACK_FLAG_QUANT_AFFINE
        t_flags = SF_TENSOR_FLAG_INTERLEAVED_SB
        if do_swiz:
            t_flags |= SF_TENSOR_FLAG_HAS_SWIZZLE
            self.pack_flags |= SF_PACK_FLAG_HAS_G15D_SWIZZLE

        d_off = self.alloc(N_total * row_data_b)
        sb_off = self.alloc(N_total * row_sb_b)
        sw_off = self.alloc(N_total * row_data_b) if do_swiz else 0

        if len(parts) > 1 and fused_name is not None and fused_role is not None:
            self.pack_flags |= SF_PACK_FLAG_FUSED_PROJECTIONS
            self.descs.append(
                PlannedDesc(
                    name=fused_name,
                    role=fused_role,
                    layer_idx=layer_idx,
                    sub_idx=-1,
                    dtype=SF_DTYPE_Q4_AFFINE,
                    flags=t_flags,
                    group_size=gs,
                    shape=(N_total, K),
                    rel_data_offset=d_off,
                    data_nbytes=N_total * row_data_b,
                    rel_sb_offset=sb_off,
                    sb_nbytes=N_total * row_sb_b,
                    rel_swizzled_offset=sw_off,
                    swizzled_nbytes=(N_total * row_data_b) if do_swiz else 0,
                )
            )

        r_cur = 0
        for pname, prole, _, (n_p, _) in parts:
            sub_d_off = d_off + r_cur * row_data_b
            sub_sb_off = sb_off + r_cur * row_sb_b
            sub_sw_off = (sw_off + r_cur * row_data_b) if do_swiz else 0
            assert sub_d_off % SF_TENSOR_ALIGN == 0
            assert sub_sb_off % SF_TENSOR_ALIGN == 0
            assert sub_sw_off % SF_TENSOR_ALIGN == 0
            self.descs.append(
                PlannedDesc(
                    name=pname,
                    role=prole,
                    layer_idx=layer_idx,
                    sub_idx=-1,
                    dtype=SF_DTYPE_Q4_AFFINE,
                    flags=t_flags,
                    group_size=gs,
                    shape=(n_p, K),
                    rel_data_offset=sub_d_off,
                    data_nbytes=n_p * row_data_b,
                    rel_sb_offset=sub_sb_off,
                    sb_nbytes=n_p * row_sb_b,
                    rel_swizzled_offset=sub_sw_off,
                    swizzled_nbytes=(n_p * row_data_b) if do_swiz else 0,
                )
            )
            r_cur += n_p

        self.jobs.append(
            PlannedJob(
                kind=JOB_QUANT_BF16_TO_Q4_2D_CONCAT,
                dst_dtype=SF_DTYPE_Q4_AFFINE,
                quant_bits=4,
                group_size=gs,
                do_swizzle=do_swiz,
                E=1,
                K=K,
                part_rows=[p[3][0] for p in parts],
                w_slices=[p[2].to_cslice() for p in parts],
                rel_data_offset=d_off,
                rel_sb_offset=sb_off,
                rel_swizzled_offset=sw_off,
            )
        )

    def add_3d_moe(
        self,
        name: str,
        role: int,
        layer_idx: int,
        parts: Sequence[ResolvedLinear],
    ) -> None:
        first = parts[0]
        E, _, K = first.logical_shape
        N_total = sum(p.logical_shape[1] for p in parts)

        if len(parts) > 1:
            self.pack_flags |= SF_PACK_FLAG_FUSED_PROJECTIONS

        if self.compact_ll12 and 0 <= layer_idx < 40:
            if (role not in (ROLE["SF_ROLE_MOE_EXPERTS_GATE_UP"], ROLE["SF_ROLE_MOE_EXPERTS_DOWN"])
                    or any(p.weight.dtype != "BF16" for p in parts)):
                raise ValueError(f"Compact packing requires BF16 routed experts ({name})")
            size = E * N_total * K * 3 // 2
            off = self.alloc(size)
            self.descs.append(PlannedDesc(name, role, layer_idx, -1, SF_DTYPE_BF16,
                                          SF_TENSOR_FLAG_LL12_ROW, 0, (E, N_total, K), off, size))
            self.jobs.append(PlannedJob(JOB_LL12, SF_DTYPE_BF16, 16, 0, False, E, K,
                                        [p.logical_shape[1] for p in parts],
                                        [p.weight.to_cslice() for p in parts], rel_data_offset=off))
            return

        if first.is_quant:
            self.pack_flags |= SF_PACK_FLAG_QUANT_AFFINE
            bits = first.quant_bits
            gs = first.group_size
            data_nb = E * N_total * ((K * bits) // 8)
            sb_nb = E * N_total * (K // gs) * 4
            if any((p.quant_bits, p.group_size) != (bits, gs) for p in parts):
                raise ValueError(f"Inconsistent affine layouts in {name}")
            # Q8_G64 reads row-major experts at every M. Its unused second
            # view costs 30 GiB and would exceed maxBufferLength on a 128 GiB Mac.
            use_swizzle = (bits, gs) != (8, 64) if self.moe_swizzle is None else self.moe_swizzle
            do_swiz = self.enable_swizzle and use_swizzle and all(
                can_swizzle_q4(p.logical_shape[1], K)
                if bits == 4
                else can_swizzle_q8(p.logical_shape[1], K)
                for p in parts
            )
            t_flags = SF_TENSOR_FLAG_INTERLEAVED_SB
            if do_swiz:
                t_flags |= SF_TENSOR_FLAG_HAS_SWIZZLE
                self.pack_flags |= SF_PACK_FLAG_HAS_G15D_SWIZZLE

            d_off = self.alloc(data_nb)
            sb_off = self.alloc(sb_nb)
            sw_off = self.alloc(data_nb) if do_swiz else 0

            self.descs.append(
                PlannedDesc(
                    name=name,
                    role=role,
                    layer_idx=layer_idx,
                    sub_idx=-1,
                    dtype=first.sf_dtype,
                    flags=t_flags,
                    group_size=gs,
                    shape=(E, N_total, K),
                    rel_data_offset=d_off,
                    data_nbytes=data_nb,
                    rel_sb_offset=sb_off,
                    sb_nbytes=sb_nb,
                    rel_swizzled_offset=sw_off,
                    swizzled_nbytes=data_nb if do_swiz else 0,
                )
            )
            self.jobs.append(
                PlannedJob(
                    kind=JOB_MOE_3D,
                    dst_dtype=first.sf_dtype,
                    quant_bits=bits,
                    group_size=gs,
                    do_swizzle=do_swiz,
                    E=E,
                    K=K,
                    part_rows=[p.logical_shape[1] for p in parts],
                    w_slices=[p.weight.to_cslice() for p in parts],
                    s_slices=[p.scales.to_cslice() for p in parts],  # type: ignore[union-attr]
                    b_slices=[p.biases.to_cslice() for p in parts],  # type: ignore[union-attr]
                    rel_data_offset=d_off,
                    rel_sb_offset=sb_off,
                    rel_swizzled_offset=sw_off,
                )
            )
        else:
            # Unquantized BF16 3D MoE (either single pre-fused experts.gate_up_proj or split BF16)
            data_nb = E * N_total * K * 2
            d_off = self.alloc(data_nb)
            self.descs.append(
                PlannedDesc(
                    name=name,
                    role=role,
                    layer_idx=layer_idx,
                    sub_idx=-1,
                    dtype=SF_DTYPE_BF16,
                    flags=SF_TENSOR_FLAG_NONE,
                    group_size=0,
                    shape=(E, N_total, K),
                    rel_data_offset=d_off,
                    data_nbytes=data_nb,
                )
            )
            if len(parts) == 1 and parts[0].weight.dtype == "BF16":
                self.jobs.append(
                    PlannedJob(
                        kind=JOB_RAW_CONCAT,
                        dst_dtype=SF_DTYPE_BF16,
                        quant_bits=16,
                        group_size=0,
                        do_swizzle=False,
                        E=1,
                        K=K,
                        part_rows=[E * N_total],
                        w_slices=[parts[0].weight.to_cslice()],
                        rel_data_offset=d_off,
                    )
                )
            else:
                self.jobs.append(
                    PlannedJob(
                        kind=JOB_MOE_3D,
                        dst_dtype=SF_DTYPE_BF16,
                        quant_bits=16,
                        group_size=0,
                        do_swizzle=False,
                        E=E,
                        K=K,
                        part_rows=[p.logical_shape[1] for p in parts],
                        w_slices=[p.weight.to_cslice() for p in parts],
                        rel_data_offset=d_off,
                    )
                )

    def add_external_ple(self, repo: SafetensorsRepo, shards: Sequence[ResolvedLinear]) -> None:
        if len(shards) != 128 or any(sh.weight.dtype != "BF16" for sh in shards):
            raise ValueError("Compact PLE requires all 128 BF16 shards")
        entries = [dict(repo.file_metadata[sh.weight.file_path], offset=sh.weight.abs_offset,
                        nbytes=sh.weight.nbytes) for sh in shards]
        self.manifest = json.dumps(dict(root=str(repo.model_dir), shards=entries),
                                   separators=(",", ":")).encode("utf-8")
        size = len(self.manifest)
        self.descs.append(PlannedDesc("layers.1.ple.ngram_embedding", ROLE["SF_ROLE_PLE_SHARD"], 1, -1,
                                      SF_DTYPE_BF16, SF_TENSOR_FLAG_EXTERNAL_PLE, 0,
                                      (160003584, 128), self.alloc(size), size))

    def add_consolidated_ple(self, shards: Sequence[ResolvedLinear]) -> None:
        """
        Consolidates all 128 Layer-1 PLE shards (`[1250028, 128]` each) into ONE
        contiguous `SF_ROLE_PLE_SHARD` (`layer_idx=1, sub_idx=-1`, `[160003584, 128]`),
        launching 128 independent shard jobs in parallel across all 32 CPU cores!
        `swizzled_offset = 0` because PLE is pure 16-head token-hash row gather.
        """
        assert len(shards) == 128
        first = shards[0]
        rows_per_shard = 1250028
        K = 128
        total_rows = 128 * rows_per_shard

        if first.is_quant:
            self.pack_flags |= SF_PACK_FLAG_QUANT_AFFINE
            bits = first.quant_bits
            gs = first.group_size
            shard_data_b = rows_per_shard * ((K * bits) // 8)
            shard_sb_b = rows_per_shard * (K // gs) * 4
            d_off = self.alloc(128 * shard_data_b)
            sb_off = self.alloc(128 * shard_sb_b)

            self.descs.append(
                PlannedDesc(
                    name="layers.1.ple.ngram_embedding",
                    role=ROLE["SF_ROLE_PLE_SHARD"],
                    layer_idx=1,
                    sub_idx=-1,
                    dtype=first.sf_dtype,
                    flags=SF_TENSOR_FLAG_INTERLEAVED_SB,
                    group_size=gs,
                    shape=(total_rows, K),
                    rel_data_offset=d_off,
                    data_nbytes=128 * shard_data_b,
                    rel_sb_offset=sb_off,
                    sb_nbytes=128 * shard_sb_b,
                    rel_swizzled_offset=0,
                    swizzled_nbytes=0,
                )
            )
            for s_idx, sh in enumerate(shards):
                assert sh.is_quant and sh.quant_bits == bits and sh.group_size == gs
                self.jobs.append(
                    PlannedJob(
                        kind=JOB_AFFINE_2D_CONCAT,
                        dst_dtype=sh.sf_dtype,
                        quant_bits=bits,
                        group_size=gs,
                        do_swizzle=False,
                        E=1,
                        K=K,
                        part_rows=[rows_per_shard],
                        w_slices=[sh.weight.to_cslice()],
                        s_slices=[sh.scales.to_cslice()],  # type: ignore[union-attr]
                        b_slices=[sh.biases.to_cslice()],  # type: ignore[union-attr]
                        rel_data_offset=d_off + s_idx * shard_data_b,
                        rel_sb_offset=sb_off + s_idx * shard_sb_b,
                        rel_swizzled_offset=0,
                    )
                )
        else:
            shard_data_b = rows_per_shard * K * 2
            d_off = self.alloc(128 * shard_data_b)
            self.descs.append(
                PlannedDesc(
                    name="layers.1.ple.ngram_embedding",
                    role=ROLE["SF_ROLE_PLE_SHARD"],
                    layer_idx=1,
                    sub_idx=-1,
                    dtype=SF_DTYPE_BF16,
                    flags=SF_TENSOR_FLAG_NONE,
                    group_size=0,
                    shape=(total_rows, K),
                    rel_data_offset=d_off,
                    data_nbytes=128 * shard_data_b,
                )
            )
            for s_idx, sh in enumerate(shards):
                assert not sh.is_quant
                self.jobs.append(
                    PlannedJob(
                        kind=JOB_RAW_CONCAT,
                        dst_dtype=SF_DTYPE_BF16,
                        quant_bits=16,
                        group_size=0,
                        do_swizzle=False,
                        E=1,
                        K=K,
                        part_rows=[rows_per_shard],
                        w_slices=[sh.weight.to_cslice()],
                        rel_data_offset=d_off + s_idx * shard_data_b,
                    )
                )


# ============================================================================
# Qwen4-35B-A3B (+ PLE + MTP) & DFlash2 Model Planners
# ============================================================================
def detect_qwen4_prefixes(repo: SafetensorsRepo) -> Tuple[str, str]:
    model_pfx = ""
    for cand in ("language_model.model.", "model.language_model.", "model.", ""):
        if repo.has_key(f"{cand}embed_tokens.weight"):
            model_pfx = cand
            break
    else:
        raise KeyError(f"Could not detect embed_tokens prefix in {repo.model_dir}")

    lm_head_base = ""
    for cand in ("language_model.lm_head", "lm_head", f"{model_pfx}lm_head"):
        if repo.has_key(f"{cand}.weight"):
            lm_head_base = cand
            break
    else:
        raise KeyError(f"Could not detect lm_head prefix in {repo.model_dir}")

    return model_pfx, lm_head_base


def plan_qwen4_layer_common(
    repo: SafetensorsRepo,
    planner: PackPlanner,
    src_pfx: str,
    canon_pfx: str,
    layer_idx: int,
    is_full_attn: bool,
) -> None:
    # 1. Pre-Attention 4-Stream Hyper-Connection
    planner.add_1d_or_raw(
        f"{canon_pfx}.attn_hyper_connection.hc_norm",
        ROLE["SF_ROLE_ATTN_HC_NORM"],
        layer_idx,
        repo.take(f"{src_pfx}.attn_hyper_connection.hc_norm.weight"),
        (8192,),
        flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
    )
    planner.add_2d_group(
        [(
            f"{canon_pfx}.attn_hyper_connection.input_mix_weight_down",
            ROLE["SF_ROLE_ATTN_HC_DOWN"],
            resolve_linear_or_raw(repo, f"{src_pfx}.attn_hyper_connection.input_mix_weight_down", (256, 8192)),
        )],
        layer_idx,
    )
    planner.add_2d_group(
        [(
            f"{canon_pfx}.attn_hyper_connection.input_mix_weight_up",
            ROLE["SF_ROLE_ATTN_HC_UP"],
            resolve_linear_or_raw(repo, f"{src_pfx}.attn_hyper_connection.input_mix_weight_up", (8192, 256)),
        )],
        layer_idx,
    )
    planner.add_2d_group(
        [(
            f"{canon_pfx}.attn_hyper_connection.block_inject_weight",
            ROLE["SF_ROLE_ATTN_HC_INJ"],
            resolve_linear_or_raw(repo, f"{src_pfx}.attn_hyper_connection.block_inject_weight", (4, 8192)),
        )],
        layer_idx,
    )

    # 2. Sequence Branch: QSA Full Attention vs GDN Linear Attention
    if is_full_attn:
        q_lin = resolve_linear_or_raw(repo, f"{src_pfx}.self_attn.q_proj", (8192, 2048))
        k_lin = resolve_linear_or_raw(repo, f"{src_pfx}.self_attn.k_proj", (512, 2048))
        v_lin = resolve_linear_or_raw(repo, f"{src_pfx}.self_attn.v_proj", (512, 2048))
        idx_lin = resolve_linear_or_raw(repo, f"{src_pfx}.self_attn.indexer.index_qk_proj", (640, 2048))
        planner.add_2d_group(
            [
                (f"{canon_pfx}.self_attn.q_proj", ROLE["SF_ROLE_QSA_Q_PROJ"], q_lin),
                (f"{canon_pfx}.self_attn.k_proj", ROLE["SF_ROLE_QSA_K_PROJ"], k_lin),
                (f"{canon_pfx}.self_attn.v_proj", ROLE["SF_ROLE_QSA_V_PROJ"], v_lin),
                (f"{canon_pfx}.self_attn.indexer.index_qk_proj", ROLE["SF_ROLE_QSA_IDX_QK_PROJ"], idx_lin),
            ],
            layer_idx,
            fused_name=f"{canon_pfx}.self_attn.fused_qkv_idx",
            fused_role=ROLE["SF_ROLE_QSA_FUSED_QKV_IDX"],
        )
        planner.add_2d_group(
            [(
                f"{canon_pfx}.self_attn.o_proj",
                ROLE["SF_ROLE_QSA_O_PROJ"],
                resolve_linear_or_raw(repo, f"{src_pfx}.self_attn.o_proj", (2048, 4096)),
            )],
            layer_idx,
        )
        planner.add_1d_or_raw(
            f"{canon_pfx}.self_attn.q_norm",
            ROLE["SF_ROLE_QSA_Q_NORM"],
            layer_idx,
            repo.take(f"{src_pfx}.self_attn.q_norm.weight"),
            (256,),
            flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
        )
        planner.add_1d_or_raw(
            f"{canon_pfx}.self_attn.k_norm",
            ROLE["SF_ROLE_QSA_K_NORM"],
            layer_idx,
            repo.take(f"{src_pfx}.self_attn.k_norm.weight"),
            (256,),
            flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
        )
        planner.add_1d_or_raw(
            f"{canon_pfx}.self_attn.indexer.q_layernorm",
            ROLE["SF_ROLE_QSA_IDX_Q_NORM"],
            layer_idx,
            repo.take(f"{src_pfx}.self_attn.indexer.q_layernorm.weight"),
            (128,),
            flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
        )
        planner.add_1d_or_raw(
            f"{canon_pfx}.self_attn.indexer.k_layernorm",
            ROLE["SF_ROLE_QSA_IDX_K_NORM"],
            layer_idx,
            repo.take(f"{src_pfx}.self_attn.indexer.k_layernorm.weight"),
            (128,),
            flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
        )
    else:
        qkv_lin = resolve_linear_or_raw(repo, f"{src_pfx}.linear_attn.in_proj_qkv", (8192, 2048))
        z_lin = resolve_linear_or_raw(repo, f"{src_pfx}.linear_attn.in_proj_z", (4096, 2048))
        b_lin = resolve_linear_or_raw(repo, f"{src_pfx}.linear_attn.in_proj_b", (32, 2048))
        a_lin = resolve_linear_or_raw(repo, f"{src_pfx}.linear_attn.in_proj_a", (32, 2048))
        planner.add_2d_group(
            [
                (f"{canon_pfx}.linear_attn.in_proj_qkv", ROLE["SF_ROLE_GDN_IN_PROJ_QKV"], qkv_lin),
                (f"{canon_pfx}.linear_attn.in_proj_z", ROLE["SF_ROLE_GDN_IN_PROJ_Z"], z_lin),
                (f"{canon_pfx}.linear_attn.in_proj_b", ROLE["SF_ROLE_GDN_IN_PROJ_B"], b_lin),
                (f"{canon_pfx}.linear_attn.in_proj_a", ROLE["SF_ROLE_GDN_IN_PROJ_A"], a_lin),
            ],
            layer_idx,
            fused_name=f"{canon_pfx}.linear_attn.fused_in_proj",
            fused_role=ROLE["SF_ROLE_GDN_FUSED_IN_PROJ"],
        )
        conv_e = repo.take(f"{src_pfx}.linear_attn.conv1d.weight")
        if conv_e.shape not in ((8192, 1, 4), (8192, 4, 1), (8192, 4)):
            raise ValueError(f"Unexpected GDN conv1d shape {conv_e.shape} on layer {layer_idx}")
        planner.add_1d_or_raw(
            f"{canon_pfx}.linear_attn.conv1d",
            ROLE["SF_ROLE_GDN_CONV1D"],
            layer_idx,
            conv_e,
            (8192, 4),
        )
        planner.add_1d_or_raw(
            f"{canon_pfx}.linear_attn.A_log",
            ROLE["SF_ROLE_GDN_A_LOG"],
            layer_idx,
            repo.take(f"{src_pfx}.linear_attn.A_log"),
            (32,),
        )
        planner.add_1d_or_raw(
            f"{canon_pfx}.linear_attn.dt_bias",
            ROLE["SF_ROLE_GDN_DT_BIAS"],
            layer_idx,
            repo.take(f"{src_pfx}.linear_attn.dt_bias"),
            (32,),
        )
        # CRITICAL: linear_attn.norm is 1-CENTERED (Qwen4ExpRMSNormGated)!
        planner.add_1d_or_raw(
            f"{canon_pfx}.linear_attn.norm",
            ROLE["SF_ROLE_GDN_NORM"],
            layer_idx,
            repo.take(f"{src_pfx}.linear_attn.norm.weight"),
            (128,),
            flags=SF_TENSOR_FLAG_NORM_ONE_CTR,
        )
        planner.add_2d_group(
            [(
                f"{canon_pfx}.linear_attn.out_proj",
                ROLE["SF_ROLE_GDN_OUT_PROJ"],
                resolve_linear_or_raw(repo, f"{src_pfx}.linear_attn.out_proj", (2048, 4096)),
            )],
            layer_idx,
        )

    # 3. Pre-MLP 4-Stream Hyper-Connection
    planner.add_1d_or_raw(
        f"{canon_pfx}.mlp_hyper_connection.hc_norm",
        ROLE["SF_ROLE_MLP_HC_NORM"],
        layer_idx,
        repo.take(f"{src_pfx}.mlp_hyper_connection.hc_norm.weight"),
        (8192,),
        flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
    )
    planner.add_2d_group(
        [(
            f"{canon_pfx}.mlp_hyper_connection.input_mix_weight_down",
            ROLE["SF_ROLE_MLP_HC_DOWN"],
            resolve_linear_or_raw(repo, f"{src_pfx}.mlp_hyper_connection.input_mix_weight_down", (256, 8192)),
        )],
        layer_idx,
    )
    planner.add_2d_group(
        [(
            f"{canon_pfx}.mlp_hyper_connection.input_mix_weight_up",
            ROLE["SF_ROLE_MLP_HC_UP"],
            resolve_linear_or_raw(repo, f"{src_pfx}.mlp_hyper_connection.input_mix_weight_up", (8192, 256)),
        )],
        layer_idx,
    )
    planner.add_2d_group(
        [(
            f"{canon_pfx}.mlp_hyper_connection.block_inject_weight",
            ROLE["SF_ROLE_MLP_HC_INJ"],
            resolve_linear_or_raw(repo, f"{src_pfx}.mlp_hyper_connection.block_inject_weight", (4, 8192)),
        )],
        layer_idx,
    )

    # 4. Sparse MoE Router + 256 Routed Experts + Gated Shared Expert
    planner.add_2d_group(
        [(
            f"{canon_pfx}.mlp.gate",
            ROLE["SF_ROLE_MOE_ROUTER_GATE"],
            resolve_linear_or_raw(repo, f"{src_pfx}.mlp.gate", (256, 2048)),
        )],
        layer_idx,
    )

    if repo.has_key(f"{src_pfx}.mlp.switch_mlp.gate_proj.weight"):
        e_gate = resolve_linear_or_raw(repo, f"{src_pfx}.mlp.switch_mlp.gate_proj", (256, 512, 2048))
        e_up = resolve_linear_or_raw(repo, f"{src_pfx}.mlp.switch_mlp.up_proj", (256, 512, 2048))
        e_down = resolve_linear_or_raw(repo, f"{src_pfx}.mlp.switch_mlp.down_proj", (256, 2048, 512))
        if (e_gate.sf_dtype, e_gate.group_size) == (e_up.sf_dtype, e_up.group_size):
            planner.add_3d_moe(
                f"{canon_pfx}.mlp.experts.gate_up_proj",
                ROLE["SF_ROLE_MOE_EXPERTS_GATE_UP"],
                layer_idx,
                [e_gate, e_up],
            )
        else:
            planner.add_3d_moe(f"{canon_pfx}.mlp.experts.gate_proj", ROLE["SF_ROLE_MOE_EXPERTS_GATE"], layer_idx, [e_gate])
            planner.add_3d_moe(f"{canon_pfx}.mlp.experts.up_proj", ROLE["SF_ROLE_MOE_EXPERTS_UP"], layer_idx, [e_up])
        planner.add_3d_moe(f"{canon_pfx}.mlp.experts.down_proj", ROLE["SF_ROLE_MOE_EXPERTS_DOWN"], layer_idx, [e_down])
    else:
        e_gate_up = resolve_linear_or_raw(
            repo, f"{src_pfx}.mlp.experts.gate_up_proj", (256, 1024, 2048), allow_no_weight_suffix=True
        )
        e_down = resolve_linear_or_raw(
            repo, f"{src_pfx}.mlp.experts.down_proj", (256, 2048, 512), allow_no_weight_suffix=True
        )
        planner.add_3d_moe(
            f"{canon_pfx}.mlp.experts.gate_up_proj",
            ROLE["SF_ROLE_MOE_EXPERTS_GATE_UP"],
            layer_idx,
            [e_gate_up],
        )
        planner.add_3d_moe(
            f"{canon_pfx}.mlp.experts.down_proj",
            ROLE["SF_ROLE_MOE_EXPERTS_DOWN"],
            layer_idx,
            [e_down],
        )

    planner.add_2d_group(
        [(
            f"{canon_pfx}.mlp.shared_expert_gate",
            ROLE["SF_ROLE_SHARED_EXPERT_GATE_SCALAR"],
            resolve_linear_or_raw(repo, f"{src_pfx}.mlp.shared_expert_gate", (1, 2048)),
        )],
        layer_idx,
    )
    sh_gate = resolve_linear_or_raw(repo, f"{src_pfx}.mlp.shared_expert.gate_proj", (512, 2048))
    sh_up = resolve_linear_or_raw(repo, f"{src_pfx}.mlp.shared_expert.up_proj", (512, 2048))
    planner.add_2d_group(
        [
            (f"{canon_pfx}.mlp.shared_expert.gate_proj", ROLE["SF_ROLE_SHARED_EXPERT_GATE"], sh_gate),
            (f"{canon_pfx}.mlp.shared_expert.up_proj", ROLE["SF_ROLE_SHARED_EXPERT_UP"], sh_up),
        ],
        layer_idx,
        fused_name=f"{canon_pfx}.mlp.shared_expert.gate_up_proj",
        fused_role=ROLE["SF_ROLE_SHARED_EXPERT_GATE_UP"],
    )
    planner.add_2d_group(
        [(
            f"{canon_pfx}.mlp.shared_expert.down_proj",
            ROLE["SF_ROLE_SHARED_EXPERT_DOWN"],
            resolve_linear_or_raw(repo, f"{src_pfx}.mlp.shared_expert.down_proj", (2048, 512)),
        )],
        layer_idx,
    )


def plan_qwen4_target(repo: SafetensorsRepo, planner: PackPlanner) -> Tuple[int, int]:
    model_pfx, lm_head_base = detect_qwen4_prefixes(repo)

    # Global embeddings (skip g15d swizzle on embed_tokens: pure token-ID gather!)
    embed_lin = resolve_linear_or_raw(repo, f"{model_pfx}embed_tokens", (248320, 2048))
    planner.add_2d_group(
        [("embed_tokens", ROLE["SF_ROLE_EMBED_TOKENS"], embed_lin)],
        layer_idx=-1,
        allow_swizzle=False,
    )
    if not embed_lin.is_quant:
        planner.pack_flags |= SF_PACK_FLAG_FULL_BF16

    default_bits = embed_lin.quant_bits if embed_lin.is_quant else 16
    default_gs = embed_lin.group_size if embed_lin.is_quant else 0

    # 40 Backbone Layers (0..39), plus Layer-1 PLE
    for layer_idx in range(40):
        src_l = f"{model_pfx}layers.{layer_idx}"
        canon_l = f"layers.{layer_idx}"

        if layer_idx == 1:
            ple_src = f"{src_l}.ple"
            # Verify & store I64 PLE hash metadata
            for meta_name, expected_vals in (
                ("layer_multipliers", EXPECTED_PLE_MULTIPLIERS),
                ("ngram_heads_vocab_sizes", EXPECTED_PLE_VOCAB_SIZES),
                ("ngram_heads_offsets", EXPECTED_PLE_OFFSETS),
            ):
                e_i64 = repo.take(f"{ple_src}.ple_embedding.{meta_name}")
                vals = list(struct.unpack(f"<{len(expected_vals)}q", repo.read_raw_bytes(e_i64)))
                if vals != expected_vals:
                    raise ValueError(f"PLE {meta_name} mismatch: {vals} != {expected_vals}")
                planner.add_1d_or_raw(
                    f"layers.1.ple.{meta_name}",
                    ROLE["SF_ROLE_UNKNOWN"],
                    1,
                    e_i64,
                    (len(expected_vals),),
                )

            shards: List[ResolvedLinear] = []
            for s_id in range(128):
                if repo.has_key(f"{ple_src}.ple_embedding.ngram_embedding.shards.{s_id}.weight"):
                    sh_base = f"{ple_src}.ple_embedding.ngram_embedding.shards.{s_id}"
                else:
                    sh_base = f"{ple_src}.ple_embedding.ngram_embedding.shard_{s_id}"
                shards.append(resolve_linear_or_raw(repo, sh_base, (1250028, 128)))
            if planner.compact_ll12:
                planner.add_external_ple(repo, shards)
            else:
                planner.add_consolidated_ple(shards)

            planner.add_2d_group(
                [(
                    "layers.1.ple.key_proj",
                    ROLE["SF_ROLE_PLE_KEY_PROJ"],
                    resolve_linear_or_raw(repo, f"{ple_src}.key_proj", (8192, 2048)),
                )],
                layer_idx=1,
            )
            planner.add_2d_group(
                [(
                    "layers.1.ple.value_proj",
                    ROLE["SF_ROLE_PLE_VAL_PROJ"],
                    resolve_linear_or_raw(repo, f"{ple_src}.value_proj", (2048, 2048)),
                )],
                layer_idx=1,
            )
            planner.add_1d_or_raw(
                "layers.1.ple.norm_key",
                ROLE["SF_ROLE_PLE_NORM_KEY"],
                1,
                repo.take(f"{ple_src}.norm_key.weight"),
                (8192,),
                flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
            )
            planner.add_1d_or_raw(
                "layers.1.ple.norm_query",
                ROLE["SF_ROLE_PLE_NORM_QUERY"],
                1,
                repo.take(f"{ple_src}.norm_query.weight"),
                (8192,),
                flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
            )
            planner.add_1d_or_raw(
                "layers.1.ple.norm_conv",
                ROLE["SF_ROLE_PLE_NORM_CONV"],
                1,
                repo.take(f"{ple_src}.norm_conv.weight"),
                (8192,),
                flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
            )
            ple_conv = repo.take(f"{ple_src}.conv1d.weight")
            if ple_conv.shape not in ((8192, 1, 4), (8192, 4, 1), (8192, 4)):
                raise ValueError(f"Unexpected PLE conv1d shape {ple_conv.shape}")
            planner.add_1d_or_raw(
                "layers.1.ple.conv1d",
                ROLE["SF_ROLE_PLE_CONV1D"],
                1,
                ple_conv,
                (8192, 4),
            )

        is_full_attn = ((layer_idx + 1) % 4) == 0
        plan_qwen4_layer_common(repo, planner, src_l, canon_l, layer_idx, is_full_attn)

    # Final Readout 4-Stream Hyper-Connection Mixer + LM Head (WITH g15d swizzle on lm_head!)
    planner.add_1d_or_raw(
        "hyper_connection_mixer.hc_norm",
        ROLE["SF_ROLE_FINAL_HC_NORM"],
        -1,
        repo.take(f"{model_pfx}hyper_connection_mixer.hc_norm.weight"),
        (8192,),
        flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
    )
    planner.add_2d_group(
        [(
            "hyper_connection_mixer.input_mix_weight_down",
            ROLE["SF_ROLE_FINAL_HC_MIX_DOWN"],
            resolve_linear_or_raw(repo, f"{model_pfx}hyper_connection_mixer.input_mix_weight_down", (256, 8192)),
        )],
        layer_idx=-1,
    )
    planner.add_2d_group(
        [(
            "hyper_connection_mixer.input_mix_weight_up",
            ROLE["SF_ROLE_FINAL_HC_MIX_UP"],
            resolve_linear_or_raw(repo, f"{model_pfx}hyper_connection_mixer.input_mix_weight_up", (8192, 256)),
        )],
        layer_idx=-1,
    )
    planner.add_2d_group(
        [(
            "lm_head",
            ROLE["SF_ROLE_LM_HEAD"],
            resolve_linear_or_raw(repo, lm_head_base, (248320, 2048)),
        )],
        layer_idx=-1,
        allow_swizzle=True,
    )

    # Optional Embedded Native Lightning MTP Head (`mtp.*`, layer_idx = 40)
    if repo.has_key("mtp.pre_fc_norm_embedding.weight"):
        planner.pack_flags |= SF_PACK_FLAG_HAS_MTP
        planner.add_1d_or_raw(
            "mtp.pre_fc_norm_embedding",
            ROLE["SF_ROLE_MTP_PRE_NORM_EMB"],
            40,
            repo.take("mtp.pre_fc_norm_embedding.weight"),
            (2048,),
            flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
        )
        planner.add_1d_or_raw(
            "mtp.pre_fc_norm_hidden",
            ROLE["SF_ROLE_MTP_PRE_NORM_HID"],
            40,
            repo.take("mtp.pre_fc_norm_hidden.weight"),
            (8192,),
            flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
        )
        planner.add_2d_group(
            [("mtp.fc_embedding", ROLE["SF_ROLE_MTP_FC_EMB"], resolve_linear_or_raw(repo, "mtp.fc_embedding", (2048, 2048)))],
            layer_idx=40,
        )
        planner.add_2d_group(
            [("mtp.fc_hidden", ROLE["SF_ROLE_MTP_FC_HID"], resolve_linear_or_raw(repo, "mtp.fc_hidden", (2048, 2048)))],
            layer_idx=40,
        )
        plan_qwen4_layer_common(repo, planner, "mtp.layers.0", "mtp.layers.0", 40, is_full_attn=True)
        planner.add_1d_or_raw(
            "mtp.hyper_connection_mixer.hc_norm",
            ROLE["SF_ROLE_MTP_FINAL_HC_NORM"],
            40,
            repo.take("mtp.hyper_connection_mixer.hc_norm.weight"),
            (8192,),
            flags=SF_TENSOR_FLAG_NORM_ZERO_CTR,
        )
        planner.add_2d_group(
            [(
                "mtp.hyper_connection_mixer.input_mix_weight_down",
                ROLE["SF_ROLE_MTP_FINAL_HC_DOWN"],
                resolve_linear_or_raw(repo, "mtp.hyper_connection_mixer.input_mix_weight_down", (256, 8192)),
            )],
            layer_idx=40,
        )
        planner.add_2d_group(
            [(
                "mtp.hyper_connection_mixer.input_mix_weight_up",
                ROLE["SF_ROLE_MTP_FINAL_HC_UP"],
                resolve_linear_or_raw(repo, "mtp.hyper_connection_mixer.input_mix_weight_up", (8192, 256)),
            )],
            layer_idx=40,
        )

    # Fail-closed check: ensure ZERO non-vision tensors were left unconsumed!
    unconsumed = [
        k
        for k in repo.tensors
        if k not in repo.consumed
        and not k.startswith("vision_tower.")
        and not k.startswith("model.visual.")
        and not k.startswith("visual.")
        and not k.startswith("multi_modal_projector.")
    ]
    if unconsumed:
        raise RuntimeError(
            f"Fail-closed check: {len(unconsumed)} Qwen4 tensors were not consumed! Sample: {unconsumed[:10]}"
        )

    return default_bits, default_gs


def plan_dflash2(repo: SafetensorsRepo, planner: PackPlanner, dflash_quant: str) -> Tuple[int, int]:
    planner.pack_flags |= SF_PACK_FLAG_HAS_DFLASH2
    quant_q4 = dflash_quant == "q4_g64"

    def add_dflash_linear_group(
        items: Sequence[Tuple[str, int, str, Tuple[int, int]]],
        layer_idx: int,
        fused_name: Optional[str] = None,
        fused_role: Optional[int] = None,
    ) -> None:
        # Support both BF16 DFlash2 checkpoints and pre-quantized MLX DFlash2 checkpoints
        any_prequant = any(repo.has_key(f"{src_base}.scales") for _, _, src_base, _ in items)
        if any_prequant or not quant_q4:
            resolved = [
                (canon_name, role, resolve_linear_or_raw(repo, src_base, shape))
                for canon_name, role, src_base, shape in items
            ]
            planner.add_2d_group(resolved, layer_idx, fused_name=fused_name, fused_role=fused_role)
        else:
            raw_parts = []
            for canon_name, role, src_base, shape in items:
                e = repo.take(f"{src_base}.weight")
                if e.shape != shape:
                    raise ValueError(f"DFlash2 '{e.key}' shape {e.shape} != expected {shape}")
                raw_parts.append((canon_name, role, e, shape))
            planner.add_2d_quantize_bf16_to_q4_g64(
                raw_parts, layer_idx, fused_name=fused_name, fused_role=fused_role
            )

    # Global tap projection & 1-centered hidden_norm
    add_dflash_linear_group([("dflash2.fc", ROLE["SF_ROLE_DFLASH_FC"], "fc", (2048, 10240))], layer_idx=-1)
    planner.add_1d_or_raw(
        "dflash2.hidden_norm",
        ROLE["SF_ROLE_DFLASH_HIDDEN_NORM"],
        -1,
        repo.take("hidden_norm.weight"),
        (2048,),
        flags=SF_TENSOR_FLAG_NORM_ONE_CTR,
    )

    # 5 DFlash2 Decoder Layers (layers.0..4)
    for l_idx in range(5):
        lp = f"layers.{l_idx}"
        cp = f"dflash2.layers.{l_idx}"

        planner.add_1d_or_raw(
            f"{cp}.input_layernorm",
            ROLE["SF_ROLE_DFLASH_IN_NORM"],
            l_idx,
            repo.take(f"{lp}.input_layernorm.weight"),
            (2048,),
            flags=SF_TENSOR_FLAG_NORM_ONE_CTR,
        )
        # Keep conv weights in exact BF16!
        planner.add_1d_or_raw(
            f"{cp}.attention_conv.base_kernel",
            ROLE["SF_ROLE_DFLASH_ATTN_CONV_BASE"],
            l_idx,
            repo.take(f"{lp}.attention_conv.base_kernel"),
            (2, 2, 2048),
        )
        planner.add_1d_or_raw(
            f"{cp}.attention_conv.kernel_projection",
            ROLE["SF_ROLE_DFLASH_ATTN_CONV_PROJ"],
            l_idx,
            repo.take(f"{lp}.attention_conv.kernel_projection.weight"),
            (512, 2048),
        )

        add_dflash_linear_group(
            [
                (f"{cp}.self_attn.q_proj", ROLE["SF_ROLE_DFLASH_Q_PROJ"], f"{lp}.self_attn.q_proj", (2048, 2048)),
                (f"{cp}.self_attn.k_proj", ROLE["SF_ROLE_DFLASH_K_PROJ"], f"{lp}.self_attn.k_proj", (256, 2048)),
                (f"{cp}.self_attn.v_proj", ROLE["SF_ROLE_DFLASH_V_PROJ"], f"{lp}.self_attn.v_proj", (256, 2048)),
            ],
            layer_idx=l_idx,
            fused_name=f"{cp}.self_attn.qkv_fused",
            fused_role=ROLE["SF_ROLE_DFLASH_QKV_FUSED"],
        )
        add_dflash_linear_group(
            [(f"{cp}.self_attn.o_proj", ROLE["SF_ROLE_DFLASH_O_PROJ"], f"{lp}.self_attn.o_proj", (2048, 2048))],
            layer_idx=l_idx,
        )
        planner.add_1d_or_raw(
            f"{cp}.self_attn.q_norm",
            ROLE["SF_ROLE_DFLASH_Q_NORM"],
            l_idx,
            repo.take(f"{lp}.self_attn.q_norm.weight"),
            (128,),
            flags=SF_TENSOR_FLAG_NORM_ONE_CTR,
        )
        planner.add_1d_or_raw(
            f"{cp}.self_attn.k_norm",
            ROLE["SF_ROLE_DFLASH_K_NORM"],
            l_idx,
            repo.take(f"{lp}.self_attn.k_norm.weight"),
            (128,),
            flags=SF_TENSOR_FLAG_NORM_ONE_CTR,
        )
        planner.add_1d_or_raw(
            f"{cp}.post_attention_layernorm",
            ROLE["SF_ROLE_DFLASH_POST_NORM"],
            l_idx,
            repo.take(f"{lp}.post_attention_layernorm.weight"),
            (2048,),
            flags=SF_TENSOR_FLAG_NORM_ONE_CTR,
        )
        planner.add_1d_or_raw(
            f"{cp}.mlp_conv.base_kernel",
            ROLE["SF_ROLE_DFLASH_MLP_CONV_BASE"],
            l_idx,
            repo.take(f"{lp}.mlp_conv.base_kernel"),
            (2, 2, 2048),
        )
        planner.add_1d_or_raw(
            f"{cp}.mlp_conv.kernel_projection",
            ROLE["SF_ROLE_DFLASH_MLP_CONV_PROJ"],
            l_idx,
            repo.take(f"{lp}.mlp_conv.kernel_projection.weight"),
            (512, 2048),
        )
        add_dflash_linear_group(
            [
                (f"{cp}.mlp.gate_proj", ROLE["SF_ROLE_DFLASH_MLP_GATE"], f"{lp}.mlp.gate_proj", (6144, 2048)),
                (f"{cp}.mlp.up_proj", ROLE["SF_ROLE_DFLASH_MLP_UP"], f"{lp}.mlp.up_proj", (6144, 2048)),
            ],
            layer_idx=l_idx,
            fused_name=f"{cp}.mlp.gate_up_proj",
            fused_role=ROLE["SF_ROLE_DFLASH_MLP_GATE_UP"],
        )
        add_dflash_linear_group(
            [(f"{cp}.mlp.down_proj", ROLE["SF_ROLE_DFLASH_MLP_DOWN"], f"{lp}.mlp.down_proj", (2048, 6144))],
            layer_idx=l_idx,
        )

    # Final 1-centered norm & exact BF16 CandidateSelector projection + codebooks
    planner.add_1d_or_raw(
        "dflash2.norm",
        ROLE["SF_ROLE_DFLASH_FINAL_NORM"],
        -1,
        repo.take("norm.weight"),
        (2048,),
        flags=SF_TENSOR_FLAG_NORM_ONE_CTR,
    )
    planner.add_1d_or_raw(
        "dflash2.candidate_selector.hidden_projection",
        ROLE["SF_ROLE_DFLASH_CAND_HPROJ"],
        -1,
        repo.take("candidate_selector.hidden_projection.weight"),
        (256, 2048),
    )
    planner.add_1d_or_raw(
        "dflash2.candidate_selector.predecessor_codebook",
        ROLE["SF_ROLE_DFLASH_CAND_PRED_CB"],
        -1,
        repo.take("candidate_selector.predecessor_codebook"),
        (248320, 256),
    )
    planner.add_1d_or_raw(
        "dflash2.candidate_selector.successor_codebook",
        ROLE["SF_ROLE_DFLASH_CAND_SUCC_CB"],
        -1,
        repo.take("candidate_selector.successor_codebook"),
        (248320, 256),
    )

    unconsumed = [k for k in repo.tensors if k not in repo.consumed]
    if unconsumed:
        raise RuntimeError(f"Fail-closed check: {len(unconsumed)} DFlash2 tensors unconsumed: {unconsumed[:10]}")

    return (4, 64) if quant_q4 else (16, 0)


# ============================================================================
# Main CLI Entrypoint
# ============================================================================
def build_sfpack(
    model_dir: Optional[Path],
    dflash_dir: Optional[Path],
    output_path: Path,
    dflash_quant: str = "q4_g64",
    enable_swizzle: bool = True,
    threads: int = 0,
    dry_run: bool = False,
    compact_ll12: bool = False,
    moe_swizzle: Optional[bool] = None,
) -> None:
    if compact_ll12 and (model_dir is None or dflash_dir is not None):
        raise ValueError("--compact-ll12 is target-only. Pack a separate drafter with --dflash.")
    if model_dir is None and dflash_dir is None:
        raise ValueError("At least one of --model or --dflash must be provided")

    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parent.parent
    file_table: List[str] = []
    planner = PackPlanner(enable_swizzle=enable_swizzle, compact_ll12=compact_ll12, moe_swizzle=moe_swizzle)
    src_hasher = hashlib.sha256()

    default_bits = 16
    default_gs = 0

    if model_dir is not None:
        qwen_repo = SafetensorsRepo(model_dir, file_table)
        src_hasher.update(qwen_repo.meta_hasher.digest())
        default_bits, default_gs = plan_qwen4_target(qwen_repo, planner)
        if compact_ll12 and (default_bits != 16 or planner.pack_flags & SF_PACK_FLAG_QUANT_AFFINE
                             or sum(job.kind == JOB_LL12 for job in planner.jobs) != 80):
            raise ValueError("Compact Qwen4 requires a BF16 target with 80 routed expert tensors")

    if dflash_dir is not None:
        df_repo = SafetensorsRepo(dflash_dir, file_table)
        src_hasher.update(df_repo.meta_hasher.digest())
        src_hasher.update(f"dflash_quant={dflash_quant}".encode("utf-8"))
        df_bits, df_gs = plan_dflash2(df_repo, planner, dflash_quant)
        if model_dir is None:
            default_bits, default_gs = df_bits, df_gs
            if dflash_quant == "bf16":
                planner.pack_flags |= SF_PACK_FLAG_FULL_BF16

    if model_dir is not None and dflash_dir is not None:
        pack_kind = SF_PACK_KIND_COMBINED
    elif model_dir is not None:
        pack_kind = SF_PACK_KIND_QWEN4_TARGET
    else:
        pack_kind = SF_PACK_KIND_DFLASH2_DRAFT

    num_tensors = len(planner.descs)
    table_offset = 128
    data_offset = align_up(table_offset + num_tensors * 256, SF_PAGE_ALIGN)
    total_file_bytes = align_up(data_offset + planner.cursor, SF_PAGE_ALIGN)

    if total_file_bytes > M3_ULTRA_MAX_BUFFER_BYTES:
        raise ValueError(
            f"Planned .sfpack size {total_file_bytes / (1024**3):.2f} GiB exceeds M3 Ultra 348 GiB single-MTLBuffer limit"
        )

    n_threads = threads if threads > 0 else min(32, os.cpu_count() or 8)
    plan_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[sf_pack_qwen4] Planned {num_tensors} tensor views ({len(planner.jobs)} parallel jobs) "
        f"from {len(file_table)} shard(s) in {plan_ms:.1f} ms:"
    )
    print(
        f"  kind={pack_kind} flags=0x{planner.pack_flags:02x} default_bits={default_bits} "
        f"default_gs={default_gs} data_offset={data_offset} "
        f"total_size={total_file_bytes / (1024**3):.3f} GiB ({total_file_bytes:,} B)"
        + (" + LL12 side tables determined while encoding" if compact_ll12 else "")
    )

    if dry_run:
        return

    lib = ensure_cpp_helper_dylib(repo_root)

    # Materialize C structs with absolute file offsets
    c_hdr = CSfPackHeader()
    c_hdr.magic = b"SFPACK02" if compact_ll12 else SF_PACK_MAGIC
    c_hdr.version = 2 if compact_ll12 else SF_PACK_VERSION
    c_hdr.pack_kind = pack_kind
    c_hdr.flags = planner.pack_flags
    c_hdr.default_quant_bits = default_bits
    c_hdr.default_group_size = default_gs
    c_hdr.num_tensors = num_tensors
    c_hdr.table_offset = table_offset
    c_hdr.data_offset = data_offset
    c_hdr.total_file_bytes = total_file_bytes
    c_hdr.reserved0 = 0
    src_digest = src_hasher.digest()
    for i in range(32):
        c_hdr.source_sha256[i] = src_digest[i]

    DescArray = CSfTensorDesc * num_tensors
    c_descs = DescArray()
    for idx, pd in enumerate(planner.descs):
        name_b = pd.name.encode("utf-8")
        if len(name_b) >= 96:
            raise ValueError(f"Canonical tensor name exceeds 95 bytes: '{pd.name}'")
        cd = c_descs[idx]
        cd.name = name_b
        cd.role = pd.role
        cd.layer_idx = pd.layer_idx
        cd.sub_idx = pd.sub_idx
        cd.dtype = pd.dtype
        cd.flags = pd.flags
        cd.group_size = pd.group_size
        cd.ndim = len(pd.shape)
        cd.reserved0 = 0
        for dim_i, dim_v in enumerate(pd.shape):
            cd.shape[dim_i] = dim_v
        cd.data_offset = data_offset + pd.rel_data_offset
        cd.data_nbytes = pd.data_nbytes
        cd.sb_offset = (data_offset + pd.rel_sb_offset) if pd.sb_nbytes > 0 else 0
        cd.sb_nbytes = pd.sb_nbytes
        cd.bias_offset = 0
        cd.bias_nbytes = 0
        cd.swizzled_offset = (data_offset + pd.rel_swizzled_offset) if pd.swizzled_nbytes > 0 else 0
        cd.swizzled_nbytes = pd.swizzled_nbytes

    num_jobs = len(planner.jobs)
    JobArray = CCPackJob * num_jobs
    c_jobs = JobArray()
    for idx, pj in enumerate(planner.jobs):
        cj = c_jobs[idx]
        cj.kind = pj.kind
        cj.num_parts = len(pj.part_rows)
        cj.dst_dtype = pj.dst_dtype
        cj.quant_bits = pj.quant_bits
        cj.group_size = pj.group_size
        cj.do_swizzle = 1 if pj.do_swizzle else 0
        cj.E = pj.E
        cj.K = pj.K
        for p_i, n_r in enumerate(pj.part_rows):
            cj.part_rows[p_i] = n_r
            cj.w_slice[p_i] = pj.w_slices[p_i]
            if pj.s_slices:
                cj.s_slice[p_i] = pj.s_slices[p_i]
            if pj.b_slices:
                cj.b_slice[p_i] = pj.b_slices[p_i]
        cj.dst_data_offset = data_offset + pj.rel_data_offset
        cj.dst_sb_offset = (data_offset + pj.rel_sb_offset) if pj.s_slices or pj.kind == JOB_QUANT_BF16_TO_Q4_2D_CONCAT else 0
        cj.dst_swizzled_offset = (data_offset + pj.rel_swizzled_offset) if pj.do_swizzle else 0

    encoded_files = [p.encode("utf-8") for p in file_table]
    FileArray = ctypes.c_char_p * len(encoded_files)
    c_files = FileArray(*encoded_files)

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.parent / f".{output_path.name}.tmp.{os.getpid()}"

    t_exec0 = time.perf_counter()
    try:
        rc = lib.sf_execute_pack_plan(
            str(tmp_out).encode("utf-8"),
            ctypes.c_uint64(total_file_bytes),
            ctypes.byref(c_hdr),
            c_descs,
            ctypes.c_uint32(num_tensors),
            c_files,
            ctypes.c_uint32(len(encoded_files)),
            c_jobs,
            ctypes.c_uint32(num_jobs),
            ctypes.c_uint32(n_threads),
            planner.manifest, len(planner.manifest),
        )
        if rc != 0:
            raise RuntimeError(f"sf_execute_pack_plan failed with error code {rc}")
        os.replace(tmp_out, output_path)
    finally:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass

    total_file_bytes = c_hdr.total_file_bytes
    if compact_ll12:
        total_escapes = total_elements = total_side = 0
        for d in c_descs:
            if not d.flags & SF_TENSOR_FLAG_LL12_ROW:
                continue
            words = d.data_nbytes * 2 // 3
            count = (d.sb_nbytes - words // 256 * 4) // 2
            total_escapes += count
            total_elements += words
            total_side += d.sb_nbytes
            print(f"  {d.name.decode()} elements={words} escapes={count} side_bytes={d.sb_nbytes} memcmp=PASS")
        print(f"LL12 verified {total_elements} BF16 words (0 bit mismatch), escapes={total_escapes} "
              f"({100*total_escapes/total_elements:.6f}%), side={total_side} B, pack={total_file_bytes} B")
    exec_s = time.perf_counter() - t_exec0
    total_s = time.perf_counter() - t0
    gb_s = (total_file_bytes / (1024**3)) / max(exec_s, 1e-6)
    table_hash_hex = bytes(c_hdr.table_sha256).hex()
    print(
        f"[sf_pack_qwen4] Wrote {output_path} ({total_file_bytes / (1024**3):.3f} GiB) "
        f"in {total_s:.2f} s ({gb_s:.2f} GiB/s across {n_threads} threads, table_sha256={table_hash_hex[:16]}...)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 16 KiB-aligned zero-copy .sfpack for superfast")
    ap.add_argument("--model", type=Path, default=None, help="Path to Qwen4-35B-A3B MLX-4bit, MLX-8bit or BF16 safetensors dir")
    ap.add_argument("--dflash", type=Path, default=None, help="Optional path to DFlash2 safetensors dir")
    ap.add_argument("--output", "-o", type=Path, required=True, help="Output .sfpack path")
    ap.add_argument(
        "--dflash-quant",
        choices=("q4_g64", "bf16"),
        default="q4_g64",
        help="Quantize DFlash2 2D linear layers to Q4_G64 (fits M3 Ultra SLC) or keep BF16 (default: q4_g64)",
    )
    ap.add_argument("--no-swizzle", action="store_true", help="Disable dual-view applegpu_g15d swizzle payload")
    ap.add_argument("--moe-swizzle", action=argparse.BooleanOptionalAction, default=None,
                    help="Override 3D expert swizzle only (default: off for Q8_G64, on for other affine layouts)")
    ap.add_argument("--compact-ll12", action="store_true",
                    help="Write a v2 BF16 target with external PLE and lossless LL12 routed experts")
    ap.add_argument("--threads", type=int, default=0, help="Worker thread count (default: auto up to 32)")
    ap.add_argument("--dry-run", action="store_true", help="Verify metadata & layout plan without writing output")
    args = ap.parse_args()

    build_sfpack(
        model_dir=args.model,
        dflash_dir=args.dflash,
        output_path=args.output,
        dflash_quant=args.dflash_quant,
        enable_swizzle=not args.no_swizzle,
        moe_swizzle=args.moe_swizzle,
        threads=args.threads,
        dry_run=args.dry_run,
        compact_ll12=args.compact_ll12,
    )


if __name__ == "__main__":
    main()
