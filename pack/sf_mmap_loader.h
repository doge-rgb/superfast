#pragma once
// ============================================================================
// pack/sf_mmap_loader.h — Zero-Copy 16 KiB-Aligned `.sfpack` `mmap` + Metal Loader
//
// Pure C++20 AND Objective-C++20 compatible:
//   - Wraps an entire `.sfpack` file (checked against MTLDevice.maxBufferLength, e.g. 4-bit dual-view
//     Qwen4-35B-A3B + PLE + MTP + Q4_G64 DFlash2) in a single `PROT_READ, MAP_SHARED`
//     `mmap` and a single zero-copy `MTLResourceStorageModeShared` `MTLBuffer`
//     via `[MTLDevice newBufferWithBytesNoCopy:...]`.
//   - Provides O(1) array-indexed lookup `get(layer_idx, role, sub_idx)` returning
//     a lightweight `SfTensorView` with host pointers, 256-byte-aligned `MTLBuffer`
//     offsets (`data_offset`, `sb_offset`, `swizzled_offset`), Metal GPU virtual
//     addresses (`gpu_data_addr`, `gpu_sb_addr`, `gpu_swizzled_addr`), logical
//     shape, dtype, `quant_bits`, `group_size`, and `SfTensorFlags`.
//   - Transparently supports raw HuggingFace / MLX safetensors directories via
//     cached on-the-fly packing (`<model_dir>/superfast_cached*.sfpack`), as well
//     as attaching a separate companion DFlash2 `.sfpack` or safetensors directory.
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "sf_config.h"
#include "sf_pack.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace sf::pack {

struct SfTensorView {
    const SfTensorDesc* desc              = nullptr; // Descriptor in mmap'd table (nullptr if absent)
    void*               mtl_buf_opaque    = nullptr; // Owning zero-copy id<MTLBuffer> (__bridge void*)

    // Host pointers inside PROT_READ mmap'd file (nullptr if respective payload absent)
    const uint8_t*      host_data         = nullptr; // Row-major BF16/F32/I64 or MLX LSB-first uint32
    const uint8_t*      host_sb           = nullptr; // Interleaved bfloat2{scale, bias} [..., N, K/G]
    const uint8_t*      host_bias         = nullptr; // Separate bfloat bias (only if SEPARATE_SB)
    const uint8_t*      host_swizzled     = nullptr; // applegpu_g15d tile [..., N/8, K/32_or_16, 32] uint32

    // 256-byte-aligned byte offsets inside owning zero-copy `MTLBuffer`
    uint64_t            data_offset       = 0;
    uint64_t            data_nbytes       = 0;
    uint64_t            sb_offset         = 0;
    uint64_t            sb_nbytes         = 0;
    uint64_t            bias_offset       = 0;
    uint64_t            bias_nbytes       = 0;
    uint64_t            swizzled_offset   = 0;
    uint64_t            swizzled_nbytes   = 0;

    // Precomputed Metal 3/4 GPU virtual addresses (`buffer.gpuAddress + offset`; 0 if absent/CPU-only)
    uint64_t            gpu_data_addr     = 0;
    uint64_t            gpu_sb_addr       = 0;
    uint64_t            gpu_bias_addr     = 0;
    uint64_t            gpu_swizzled_addr = 0;

    // Logical unpacked dimensions & quantization metadata
    uint64_t            shape[4]          = {0, 0, 0, 0};
    uint32_t            ndim              = 0;
    SfDType             dtype             = SF_DTYPE_F32;
    uint32_t            group_size        = 0;       // 32, 64, 128 for Q4/Q8 affine; 0 otherwise
    uint32_t            quant_bits        = 16;      // 4 (Q4), 8 (Q8), 16 (BF16/F16), 32 (F32/I32), 64 (I64)
    uint32_t            flags             = 0;       // SfTensorFlags bitmask
    SfTensorRole        role              = SF_ROLE_UNKNOWN;
    int32_t             layer_idx         = -1;
    int32_t             sub_idx           = -1;

    constexpr bool valid() const noexcept { return host_data != nullptr && data_nbytes != 0; }
    explicit constexpr operator bool() const noexcept { return valid(); }

    constexpr bool has_sb() const noexcept { return sb_nbytes != 0 && host_sb != nullptr; }
    constexpr bool has_interleaved_sb() const noexcept {
        return has_sb() && ((flags & SF_TENSOR_FLAG_INTERLEAVED_SB) != 0);
    }
    constexpr bool has_swizzle() const noexcept {
        return ((flags & SF_TENSOR_FLAG_HAS_SWIZZLE) != 0) && swizzled_nbytes != 0 && host_swizzled != nullptr;
    }
    constexpr bool is_quantized() const noexcept {
        return dtype == SF_DTYPE_Q4_AFFINE || dtype == SF_DTYPE_Q8_AFFINE;
    }
    constexpr bool is_zero_centered_norm() const noexcept {
        return (flags & SF_TENSOR_FLAG_NORM_ZERO_CTR) != 0;
    }
    constexpr bool is_one_centered_norm() const noexcept {
        return (flags & SF_TENSOR_FLAG_NORM_ONE_CTR) != 0;
    }

    // Matrix dimensions: for 2D [N, K] -> (N, K); for 3D [E, N, K] -> (N, K) per expert
    constexpr uint64_t experts() const noexcept { return (ndim == 3) ? shape[0] : 1ULL; }
    constexpr uint64_t rows() const noexcept { return (ndim == 3) ? shape[1] : shape[0]; }
    constexpr uint64_t cols() const noexcept {
        return (ndim == 3) ? shape[2] : ((ndim >= 2) ? shape[1] : shape[0]);
    }
    constexpr uint64_t numel() const noexcept {
        if (ndim == 0) return 0;
        uint64_t n = 1;
        for (uint32_t i = 0; i < ndim && i < 4; ++i) n *= shape[i];
        return n;
    }

    const char* name_cstr() const noexcept {
        return (desc != nullptr) ? desc->name : "";
    }

    template <typename T>
    const T* data_as() const noexcept { return reinterpret_cast<const T*>(host_data); }

    template <typename T>
    const T* sb_as() const noexcept { return reinterpret_cast<const T*>(host_sb); }

    template <typename T>
    const T* swizzled_as() const noexcept { return reinterpret_cast<const T*>(host_swizzled); }

#ifdef __OBJC__
    id<MTLBuffer> metal_buffer() const noexcept {
        return (__bridge id<MTLBuffer>)mtl_buf_opaque;
    }
#endif
};

struct SfLoadOptions {
    bool        verify_table_sha256  = true;    // Fail-closed SHA-256 check on header + SfTensorDesc table
    bool        verify_tensor_sha256 = false;   // Optional multi-threaded SHA-256 check over all tensor payloads
    bool        prewarm_pages        = false;   // Optional parallel MADV_WILLNEED kernel read-ahead across mapped file
    bool        fault_all_pages      = false;   // Optional synchronous parallel page-touch across CPU threads
    uint32_t    num_threads          = 0;       // 0 = auto hardware_concurrency (up to 32)
    bool        allow_autopack       = true;    // Auto-build/load cached .sfpack if given a safetensors directory
    bool        quantize_drafter_q4  = true;    // Quantize BF16 DFlash2 linear weights to Q4_G64 when auto-packing
    const char* draft_model_path     = nullptr; // Optional companion DFlash2 .sfpack or safetensors directory
    const char* cache_output_path    = nullptr; // Optional override path for auto-packed .sfpack output
};

class SfMmapLoader {
public:
    static constexpr int32_t  kMinLayerIdx = -1;
    static constexpr int32_t  kMaxLayerIdx = 40; // 0..39 backbone, 40 MTP, 0..4 DFlash2, -1 global
    static constexpr uint32_t kLayerSlots  = static_cast<uint32_t>(kMaxLayerIdx - kMinLayerIdx + 1); // 42
    static constexpr uint32_t kMaxRoles    = 96u;

    SfMmapLoader() noexcept;
    ~SfMmapLoader() noexcept;

    SfMmapLoader(const SfMmapLoader&)            = delete;
    SfMmapLoader& operator=(const SfMmapLoader&) = delete;
    SfMmapLoader(SfMmapLoader&& other) noexcept;
    SfMmapLoader& operator=(SfMmapLoader&& other) noexcept;

    // Open `.sfpack` file (or raw HuggingFace/MLX safetensors directory when allow_autopack=true)
    // and wrap in a single zero-copy `MTLResourceStorageModeShared` `MTLBuffer`.
    // Pass `mtl_device_opaque == nullptr` for CPU-only mmap verification/inspection.
    bool open(
        const char* path,
        void* mtl_device_opaque,
        const SfLoadOptions& opts = {},
        std::string* out_error = nullptr
    );

    bool open_cpu_only(
        const char* path,
        const SfLoadOptions& opts = {},
        std::string* out_error = nullptr
    ) {
        return open(path, static_cast<void*>(nullptr), opts, out_error);
    }

#ifdef __OBJC__
    bool open(
        const char* path,
        id<MTLDevice> device,
        const SfLoadOptions& opts = {},
        std::string* out_error = nullptr
    ) {
        return open(path, (__bridge void*)device, opts, out_error);
    }

    // Primary zero-copy MTLBuffer wrapping the entire `.sfpack`
    id<MTLBuffer> metal_buffer() const noexcept {
        return (__bridge id<MTLBuffer>)mtl_buffer_opaque_;
    }

    // DFlash2 zero-copy MTLBuffer: equals `metal_buffer()` for SF_PACK_KIND_COMBINED,
    // or the attached secondary DFlash2 MTLBuffer if loaded from a separate file.
    id<MTLBuffer> draft_metal_buffer() const noexcept {
        return draft_loader_ ? draft_loader_->metal_buffer() : metal_buffer();
    }
#endif

    // Optional: attach a standalone DFlash2 `.sfpack` (or DFlash2 safetensors directory)
    // onto an already-open `SF_PACK_KIND_QWEN4_TARGET` loader.
    bool attach_draft(
        const char* draft_path,
        const SfLoadOptions& opts = {},
        std::string* out_error = nullptr
    );

    // After all draft GPU users have retired, keep the attached file and
    // its tensor descriptors available for read-only CPU inspection.
    void release_attached_draft_gpu() noexcept;

    void close() noexcept;
    bool is_open() const noexcept { return mapped_base_ != nullptr; }

    // ------------------------------------------------------------------------
    // O(1) Structured Lookup (`layer_idx`: -1 global, 0..39 backbone, 40 MTP, 0..4 DFlash2)
    //   - Returns a reference to an invalid `SfTensorView` (`valid() == false`) if absent.
    //   - Singleton roles (`EMBED_TOKENS`, `LM_HEAD`, `FINAL_HC_*`, `MTP_*`, `PLE_*`,
    //     global `DFLASH_*`) resolve cleanly whether queried at `-1` or their canonical layer.
    //   - `SF_ROLE_PLE_SHARD` supports both consolidated `sub_idx = -1` (`[160003584, 128]`)
    //     and zero-copy per-shard views `sub_idx = 0..127` (`[1250028, 128]`).
    // ------------------------------------------------------------------------
    const SfTensorView& get(int32_t layer_idx, SfTensorRole role, int32_t sub_idx = -1) const noexcept;

    bool has(int32_t layer_idx, SfTensorRole role, int32_t sub_idx = -1) const noexcept {
        return get(layer_idx, role, sub_idx).valid();
    }

    const SfTensorView* find_by_name(std::string_view name) const noexcept;

    const std::vector<SfTensorView>& views() const noexcept { return views_; }
    const SfPackHeader& header() const noexcept { return header_; }
    const std::string& resolved_pack_path() const noexcept { return resolved_path_; }

    // Memory & GPU buffer accessors
    const void* mapped_base() const noexcept { return mapped_base_; }
    uint64_t    mapped_bytes() const noexcept { return mapped_bytes_; }
    uint64_t    target_mapped_bytes() const noexcept { return target_bytes_; }
    uint64_t    draft_mapped_bytes() const noexcept {
        return draft_loader_ ? draft_loader_->mapped_bytes() : draft_bytes_;
    }
    uint64_t    gpu_base_address() const noexcept { return gpu_base_addr_; }
    void*       mtl_buffer_opaque() const noexcept { return mtl_buffer_opaque_; }
    void*       draft_mtl_buffer_opaque() const noexcept {
        return draft_loader_ ? draft_loader_->mtl_buffer_opaque() : mtl_buffer_opaque_;
    }

    // Capability queries
    bool has_mtp() const noexcept { return (effective_flags_ & SF_PACK_FLAG_HAS_MTP) != 0; }
    bool has_dflash2() const noexcept { return (effective_flags_ & SF_PACK_FLAG_HAS_DFLASH2) != 0; }
    bool has_g15d_swizzle() const noexcept { return (effective_flags_ & SF_PACK_FLAG_HAS_G15D_SWIZZLE) != 0; }
    bool has_fused_projections() const noexcept { return (effective_flags_ & SF_PACK_FLAG_FUSED_PROJECTIONS) != 0; }
    bool is_quant_affine() const noexcept { return (effective_flags_ & SF_PACK_FLAG_QUANT_AFFINE) != 0; }
    bool is_full_bf16() const noexcept { return (effective_flags_ & SF_PACK_FLAG_FULL_BF16) != 0; }
    double load_time_ms() const noexcept { return load_time_ms_; }

private:
    static const SfTensorView kEmptyView;

    SfPackHeader                           header_{};
    std::string                            resolved_path_;
    void*                                  mtl_device_opaque_ = nullptr;
    void*                                  mtl_buffer_opaque_ = nullptr; // Retained via CFBridgingRetain
    const uint8_t*                         mapped_base_       = nullptr;
    uint64_t                               mapped_bytes_      = 0;
    uint64_t                               gpu_base_addr_     = 0;
    uint64_t                               target_bytes_      = 0;
    uint64_t                               draft_bytes_       = 0;
    uint32_t                               effective_flags_   = 0;
    int                                    fd_                = -1;
    double                                 load_time_ms_      = 0.0;

    std::vector<SfTensorView>              views_;
    std::unordered_map<std::string, size_t> name_to_idx_;
    int32_t                                role_grid_[kLayerSlots][kMaxRoles]{};
    SfTensorView                           ple_shard_views_[sf::kPleNumShards]{};
    bool                                   has_ple_shards_    = false;

    std::unique_ptr<SfMmapLoader>          draft_loader_;

    void reset_tables() noexcept;
};

// Compute SHA-256 over arbitrary (>4 GiB safe) byte buffer using Apple hardware SHA-256
void sf_sha256_bytes(const void* data, uint64_t nbytes, uint8_t out_hash[32]) noexcept;

} // namespace sf::pack
