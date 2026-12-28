// ============================================================================
// pack/sf_mmap_loader.mm — Zero-Copy 16 KiB-Aligned `.sfpack` `mmap` + Metal Loader
// ============================================================================

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "pack/sf_mmap_loader.h"
#include "pack/sf_ll12_codec.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <utility>

extern char** environ;

namespace sf::pack {

static_assert(offsetof(SfPackHeader, table_sha256) == 96, "SfPackHeader::table_sha256 offset must be 96");

const SfTensorView SfMmapLoader::kEmptyView{};

void sf_sha256_bytes(const void* data, uint64_t nbytes, uint8_t out_hash[32]) noexcept {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    const uint8_t* ptr = static_cast<const uint8_t*>(data);
    uint64_t rem = nbytes;
    while (rem > 0) {
        const uint32_t chunk = (rem > 0x40000000ULL) ? 0x40000000u : static_cast<uint32_t>(rem);
        CC_SHA256_Update(&ctx, ptr, chunk);
        ptr += chunk;
        rem -= chunk;
    }
    CC_SHA256_Final(out_hash, &ctx);
}

namespace {

inline void set_err(std::string* out_err, const std::string& msg) {
    if (out_err != nullptr) {
        *out_err = msg;
    }
}

inline constexpr bool is_dflash_role(SfTensorRole r) noexcept {
    return static_cast<uint32_t>(r) >= static_cast<uint32_t>(SF_ROLE_DFLASH_FC) &&
           static_cast<uint32_t>(r) <= static_cast<uint32_t>(SF_ROLE_DFLASH_CAND_SUCC_CB);
}

inline constexpr bool is_mtp_singleton_role(SfTensorRole r) noexcept {
    return static_cast<uint32_t>(r) >= static_cast<uint32_t>(SF_ROLE_MTP_PRE_NORM_EMB) &&
           static_cast<uint32_t>(r) <= static_cast<uint32_t>(SF_ROLE_MTP_FINAL_HC_UP);
}

inline constexpr bool is_ple_singleton_role(SfTensorRole r) noexcept {
    return static_cast<uint32_t>(r) >= static_cast<uint32_t>(SF_ROLE_PLE_KEY_PROJ) &&
           static_cast<uint32_t>(r) <= static_cast<uint32_t>(SF_ROLE_PLE_CONV1D);
}

inline constexpr bool is_global_singleton_role(SfTensorRole r) noexcept {
    switch (r) {
        case SF_ROLE_EMBED_TOKENS:
        case SF_ROLE_FINAL_HC_NORM:
        case SF_ROLE_FINAL_HC_MIX_DOWN:
        case SF_ROLE_FINAL_HC_MIX_UP:
        case SF_ROLE_LM_HEAD:
        case SF_ROLE_LM_HEAD_CERT_INT8:
        case SF_ROLE_DFLASH_FC:
        case SF_ROLE_DFLASH_HIDDEN_NORM:
        case SF_ROLE_DFLASH_FINAL_NORM:
        case SF_ROLE_DFLASH_CAND_HPROJ:
        case SF_ROLE_DFLASH_CAND_PRED_CB:
        case SF_ROLE_DFLASH_CAND_SUCC_CB:
            return true;
        default:
            return is_mtp_singleton_role(r) || is_ple_singleton_role(r);
    }
}

inline constexpr uint32_t dtype_quant_bits(SfDType dt) noexcept {
    switch (dt) {
        case SF_DTYPE_Q4_AFFINE: return 4u;
        case SF_DTYPE_Q8_AFFINE:
        case SF_DTYPE_U8:        return 8u;
        case SF_DTYPE_BF16:
        case SF_DTYPE_F16:       return 16u;
        case SF_DTYPE_F32:
        case SF_DTYPE_I32:       return 32u;
        case SF_DTYPE_I64:       return 64u;
    }
    return 16u;
}

// Metal affine kernels index interleaved bfloat2(scale, bias) by logical
// group, independently of whether a second register-direct copy is present.
bool valid_affine_storage(const SfTensorDesc& d) {
    const uint64_t group = d.group_size;
    if ((d.ndim != 2 && d.ndim != 3) || (group != 32 && group != 64 && group != 128) ||
        !(d.flags & SF_TENSOR_FLAG_INTERLEAVED_SB) || (d.flags & SF_TENSOR_FLAG_SEPARATE_SB) ||
        d.bias_nbytes || d.shape[d.ndim - 1] % group) return false;
    uint64_t n = 1;
    for (uint32_t i = 0; i < d.ndim; ++i) {
        if (!d.shape[i] || d.shape[i] > UINT64_MAX / n) return false;
        n *= d.shape[i];
    }
    const bool swizzled = d.flags & SF_TENSOR_FLAG_HAS_SWIZZLE;
    return d.data_nbytes == (d.dtype == SF_DTYPE_Q8_AFFINE ? n : n / 2) &&
           d.sb_nbytes == n / group * 4 &&
           d.swizzled_nbytes == (swizzled ? d.data_nbytes : 0) &&
           (!swizzled || d.shape[d.ndim - 2] % 8 == 0);
}

uint64_t sum_merged_intervals(std::vector<std::pair<uint64_t, uint64_t>>& ivals) {
    if (ivals.empty()) return 0;
    std::sort(ivals.begin(), ivals.end());
    uint64_t total = 0;
    uint64_t cur_s = ivals[0].first;
    uint64_t cur_e = ivals[0].second;
    for (size_t i = 1; i < ivals.size(); ++i) {
        if (ivals[i].first <= cur_e) {
            cur_e = std::max(cur_e, ivals[i].second);
        } else {
            total += (cur_e - cur_s);
            cur_s = ivals[i].first;
            cur_e = ivals[i].second;
        }
    }
    total += (cur_e - cur_s);
    return total;
}

bool is_directory_path(const char* p) {
    if (p == nullptr || p[0] == '\0') return false;
    struct stat st {};
    return (::stat(p, &st) == 0) && S_ISDIR(st.st_mode);
}

bool is_regular_file_path(const char* p) {
    if (p == nullptr || p[0] == '\0') return false;
    struct stat st {};
    return (::stat(p, &st) == 0) && S_ISREG(st.st_mode);
}

bool supported_header(const SfPackHeader& h) {
    return (h.version == kSfPackVersion && std::memcmp(h.magic, kSfPackMagic, 8) == 0) ||
           (h.version == kSfPackVersionV2 && std::memcmp(h.magic, kSfPackMagicV2, 8) == 0);
}

bool peek_sfpack_header(const std::string& path, SfPackHeader* out_hdr) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
    if (static_cast<uint64_t>(st.st_size) < sizeof(SfPackHeader)) return false;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    SfPackHeader hdr{};
    const ssize_t n = ::pread(fd, &hdr, sizeof(hdr), 0);
    ::close(fd);
    if (n != static_cast<ssize_t>(sizeof(hdr))) return false;
    if (!supported_header(hdr)) return false;
    if (hdr.total_file_bytes != static_cast<uint64_t>(st.st_size)) return false;
    if ((hdr.total_file_bytes % kSfPackPageAlign) != 0) return false;
    if (out_hdr != nullptr) *out_hdr = hdr;
    return true;
}

bool looks_like_dflash_dir(const std::filesystem::path& dir) {
    const auto cfg_p = dir / "config.json";
    std::ifstream ifs(cfg_p);
    if (!ifs) return false;
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return content.find("dflash_config") != std::string::npos ||
           content.find("DFlash2") != std::string::npos ||
           content.find("draft_vocab_size") != std::string::npos;
}

std::string locate_packer_script(const std::filesystem::path& model_dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;

    Dl_info dli{};
    if (::dladdr(reinterpret_cast<const void*>(&sf_sha256_bytes), &dli) != 0 && dli.dli_fname != nullptr) {
        std::error_code ec;
        fs::path bin_dir = fs::weakly_canonical(fs::path(dli.dli_fname), ec).parent_path();
        candidates.push_back(bin_dir / "../pack/sf_pack_qwen4.py");
        candidates.push_back(bin_dir / "pack/sf_pack_qwen4.py");
    }
    candidates.push_back(fs::current_path() / "pack/sf_pack_qwen4.py");
    candidates.push_back(model_dir / "../../pack/sf_pack_qwen4.py");
    candidates.push_back(model_dir / "../pack/sf_pack_qwen4.py");

    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::is_regular_file(c, ec)) {
            return fs::weakly_canonical(c, ec).string();
        }
    }
    return {};
}

bool run_packer_subprocess(
    const std::string& script_path,
    const std::string& model_dir,
    const std::string& draft_dir,
    bool dflash_only,
    bool quantize_drafter_q4,
    const std::string& output_path,
    uint32_t num_threads,
    std::string* out_error
) {
    std::vector<std::string> args_str;
    args_str.push_back("python3");
    args_str.push_back(script_path);
    if (dflash_only) {
        args_str.push_back("--dflash");
        args_str.push_back(model_dir);
    } else {
        args_str.push_back("--model");
        args_str.push_back(model_dir);
        if (!draft_dir.empty()) {
            args_str.push_back("--dflash");
            args_str.push_back(draft_dir);
        }
    }
    args_str.push_back("--dflash-quant");
    args_str.push_back(quantize_drafter_q4 ? "q4_g64" : "bf16");
    if (num_threads > 0) {
        args_str.push_back("--threads");
        args_str.push_back(std::to_string(num_threads));
    }
    args_str.push_back("--output");
    args_str.push_back(output_path);

    std::vector<char*> argv;
    argv.reserve(args_str.size() + 1);
    for (auto& s : args_str) {
        argv.push_back(s.data());
    }
    argv.push_back(nullptr);

    pid_t pid = 0;
    const int rc = ::posix_spawnp(&pid, "python3", nullptr, nullptr, argv.data(), environ);
    if (rc != 0) {
        set_err(out_error, "posix_spawnp(python3 sf_pack_qwen4.py) failed: " + std::string(std::strerror(rc)));
        return false;
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            set_err(out_error, "waitpid failed for sf_pack_qwen4.py");
            return false;
        }
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        set_err(out_error, "sf_pack_qwen4.py exited with non-zero status: " +
                           std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
        return false;
    }
    return true;
}

bool resolve_pack_file_or_autopack(
    const char* raw_path,
    const SfLoadOptions& opts,
    uint64_t max_buffer_bytes,
    bool* out_consumed_draft,
    std::string* out_resolved_path,
    std::string* out_error
) {
    if (out_consumed_draft != nullptr) *out_consumed_draft = false;
    if (raw_path == nullptr || raw_path[0] == '\0') {
        set_err(out_error, "SfMmapLoader::open received empty path");
        return false;
    }

    if (is_regular_file_path(raw_path)) {
        *out_resolved_path = raw_path;
        return true;
    }

    if (!is_directory_path(raw_path)) {
        set_err(out_error, std::string("Path does not exist: ") + raw_path);
        return false;
    }

    if (!opts.allow_autopack) {
        set_err(out_error, std::string("Path is a directory and allow_autopack=false: ") + raw_path);
        return false;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path dir = fs::weakly_canonical(fs::path(raw_path), ec);
    const bool dflash_only = looks_like_dflash_dir(dir);

    std::string draft_dir_str;
    if (!dflash_only && opts.draft_model_path != nullptr && opts.draft_model_path[0] != '\0') {
        if (is_directory_path(opts.draft_model_path)) {
            draft_dir_str = fs::weakly_canonical(fs::path(opts.draft_model_path), ec).string();
        }
    }

    std::string cache_path;
    if (opts.cache_output_path != nullptr && opts.cache_output_path[0] != '\0') {
        cache_path = opts.cache_output_path;
    } else if (dflash_only) {
        cache_path = (dir / (opts.quantize_drafter_q4 ? "superfast_cached_q4.sfpack"
                                                      : "superfast_cached_bf16.sfpack")).string();
    } else if (!draft_dir_str.empty()) {
        cache_path = (dir / (opts.quantize_drafter_q4 ? "superfast_cached_dflash_q4.sfpack"
                                                      : "superfast_cached_dflash_bf16.sfpack")).string();
    } else {
        cache_path = (dir / "superfast_cached.sfpack").string();
    }

    SfPackHeader cached_hdr{};
    // Old Q8 caches duplicated all routed experts. Keep them intact for
    // larger GPUs and let the packer produce its smaller default on demand.
    if (!opts.cache_output_path && peek_sfpack_header(cache_path, &cached_hdr) &&
        cached_hdr.default_quant_bits == 8 && cached_hdr.total_file_bytes > max_buffer_bytes) {
        cache_path = fs::path(cache_path).replace_extension("rowmoe.sfpack").string();
    }
    if (peek_sfpack_header(cache_path, &cached_hdr)) {
        if (!draft_dir_str.empty() && ((cached_hdr.flags & SF_PACK_FLAG_HAS_DFLASH2) != 0)) {
            if (out_consumed_draft != nullptr) *out_consumed_draft = true;
        }
        *out_resolved_path = cache_path;
        return true;
    }

    // Check generic `<dir>/superfast_cached.sfpack` if it already satisfies requirements
    if (opts.cache_output_path == nullptr) {
        const std::string generic_cache = (dir / "superfast_cached.sfpack").string();
        if (generic_cache != cache_path && peek_sfpack_header(generic_cache, &cached_hdr) &&
            cached_hdr.total_file_bytes <= max_buffer_bytes) {
            if (draft_dir_str.empty() || ((cached_hdr.flags & SF_PACK_FLAG_HAS_DFLASH2) != 0)) {
                if (!draft_dir_str.empty() && out_consumed_draft != nullptr) {
                    *out_consumed_draft = true;
                }
                *out_resolved_path = generic_cache;
                return true;
            }
        }
    }

    const std::string script = locate_packer_script(dir);
    if (script.empty()) {
        set_err(out_error, "Could not locate pack/sf_pack_qwen4.py for auto-packing directory: " + dir.string());
        return false;
    }

    if (!run_packer_subprocess(
            script,
            dir.string(),
            draft_dir_str,
            dflash_only,
            opts.quantize_drafter_q4,
            cache_path,
            opts.num_threads,
            out_error)) {
        return false;
    }

    if (!draft_dir_str.empty() && out_consumed_draft != nullptr) {
        *out_consumed_draft = true;
    }
    *out_resolved_path = cache_path;
    return true;
}

} // namespace

SfMmapLoader::SfMmapLoader() noexcept {
    reset_tables();
}

SfMmapLoader::~SfMmapLoader() noexcept {
    close();
}

SfMmapLoader::SfMmapLoader(SfMmapLoader&& other) noexcept {
    reset_tables();
    *this = std::move(other);
}

SfMmapLoader& SfMmapLoader::operator=(SfMmapLoader&& other) noexcept {
    if (this == &other) return *this;
    close();

    header_             = other.header_;
    resolved_path_      = std::move(other.resolved_path_);
    mtl_device_opaque_  = other.mtl_device_opaque_;
    mtl_buffer_opaque_  = other.mtl_buffer_opaque_;
    mapped_base_        = other.mapped_base_;
    mapped_bytes_       = other.mapped_bytes_;
    gpu_base_addr_      = other.gpu_base_addr_;
    target_bytes_       = other.target_bytes_;
    draft_bytes_        = other.draft_bytes_;
    effective_flags_    = other.effective_flags_;
    fd_                 = other.fd_;
    load_time_ms_       = other.load_time_ms_;
    views_              = std::move(other.views_);
    name_to_idx_        = std::move(other.name_to_idx_);
    std::memcpy(role_grid_, other.role_grid_, sizeof(role_grid_));
    for (int i = 0; i < sf::kPleNumShards; ++i) {
        ple_shard_views_[i] = other.ple_shard_views_[i];
    }
    has_ple_shards_     = other.has_ple_shards_;
    draft_loader_       = std::move(other.draft_loader_);

    other.mtl_device_opaque_ = nullptr;
    other.mtl_buffer_opaque_ = nullptr;
    other.mapped_base_       = nullptr;
    other.mapped_bytes_      = 0;
    other.gpu_base_addr_     = 0;
    other.target_bytes_      = 0;
    other.draft_bytes_       = 0;
    other.effective_flags_   = 0;
    other.fd_                = -1;
    other.reset_tables();
    return *this;
}

void SfMmapLoader::reset_tables() noexcept {
    for (uint32_t l = 0; l < kLayerSlots; ++l) {
        for (uint32_t r = 0; r < kMaxRoles; ++r) {
            role_grid_[l][r] = -1;
        }
    }
    for (int i = 0; i < sf::kPleNumShards; ++i) {
        ple_shard_views_[i] = SfTensorView{};
    }
    has_ple_shards_ = false;
}

void SfMmapLoader::close() noexcept {
    draft_loader_.reset();

    if (mtl_buffer_opaque_ != nullptr) {
        CFRelease(mtl_buffer_opaque_);
        mtl_buffer_opaque_ = nullptr;
    }
    if (mapped_base_ != nullptr && mapped_bytes_ > 0) {
        ::munmap(const_cast<uint8_t*>(mapped_base_), static_cast<size_t>(mapped_bytes_));
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    mapped_base_       = nullptr;
    mapped_bytes_      = 0;
    gpu_base_addr_     = 0;
    target_bytes_      = 0;
    draft_bytes_       = 0;
    effective_flags_   = 0;
    mtl_device_opaque_ = nullptr;
    header_            = SfPackHeader{};
    resolved_path_.clear();
    views_.clear();
    name_to_idx_.clear();
    reset_tables();
}

bool SfMmapLoader::open(
    const char* path,
    void* mtl_device_opaque,
    const SfLoadOptions& opts,
    std::string* out_error
) {
    const auto t0 = std::chrono::steady_clock::now();
    close();

    bool consumed_draft = false;
    std::string pack_file;
    const uint64_t max_buf = mtl_device_opaque
        ? [(__bridge id<MTLDevice>)mtl_device_opaque maxBufferLength] : UINT64_MAX;
    if (!resolve_pack_file_or_autopack(path, opts, max_buf, &consumed_draft, &pack_file, out_error)) {
        return false;
    }

    int fd = ::open(pack_file.c_str(), O_RDONLY);
    if (fd < 0) {
        set_err(out_error, "Failed to open .sfpack file '" + pack_file + "': " + std::strerror(errno));
        return false;
    }

    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(SfPackHeader))) {
        ::close(fd);
        set_err(out_error, "Invalid or truncated .sfpack file: " + pack_file);
        return false;
    }

    const uint64_t file_bytes = static_cast<uint64_t>(st.st_size);
    if ((file_bytes % kSfPackPageAlign) != 0) {
        ::close(fd);
        set_err(out_error, ".sfpack file length (" + std::to_string(file_bytes) +
                           ") is not 16 KiB page-aligned: " + pack_file);
        return false;
    }
    void* raw_map = ::mmap(nullptr, static_cast<size_t>(file_bytes), PROT_READ, MAP_SHARED, fd, 0);
    if (raw_map == MAP_FAILED || raw_map == nullptr) {
        const std::string emsg = std::strerror(errno);
        ::close(fd);
        set_err(out_error, "mmap(PROT_READ, MAP_SHARED) failed for '" + pack_file + "': " + emsg);
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(raw_map) % kSfPackPageAlign) != 0) {
        ::munmap(raw_map, static_cast<size_t>(file_bytes));
        ::close(fd);
        set_err(out_error, "mmap returned non-16KiB-aligned base pointer");
        return false;
    }

    fd_                = fd;
    mapped_base_       = static_cast<const uint8_t*>(raw_map);
    mapped_bytes_      = file_bytes;
    resolved_path_     = pack_file;
    mtl_device_opaque_ = mtl_device_opaque;

    std::memcpy(&header_, mapped_base_, sizeof(SfPackHeader));
    const bool compact = header_.version == kSfPackVersionV2;
    if (!supported_header(header_)) {
        close();
        set_err(out_error, "Unsupported .sfpack magic/version: " + pack_file);
        return false;
    }
    if (header_.total_file_bytes != file_bytes) {
        close();
        set_err(out_error, "SfPackHeader::total_file_bytes mismatch vs stat st_size");
        return false;
    }
    if (header_.table_offset != sizeof(SfPackHeader)) {
        close();
        set_err(out_error, "SfPackHeader::table_offset must equal 128");
        return false;
    }
    if ((header_.data_offset % kSfPackPageAlign) != 0 || header_.data_offset > file_bytes) {
        close();
        set_err(out_error, "SfPackHeader::data_offset is out of bounds or not 16 KiB aligned");
        return false;
    }
    const uint64_t table_bytes = static_cast<uint64_t>(header_.num_tensors) * sizeof(SfTensorDesc);
    if (header_.table_offset + table_bytes > header_.data_offset) {
        close();
        set_err(out_error, "SfTensorDesc table overflows header.data_offset");
        return false;
    }

    if (compact || opts.verify_table_sha256) {
        CC_SHA256_CTX ctx;
        CC_SHA256_Init(&ctx);
        CC_SHA256_Update(&ctx, mapped_base_, 96u);
        if (table_bytes > 0) {
            const uint8_t* tp = mapped_base_ + header_.table_offset;
            uint64_t rem = table_bytes;
            while (rem > 0) {
                const uint32_t chunk = (rem > 0x40000000ULL) ? 0x40000000u : static_cast<uint32_t>(rem);
                CC_SHA256_Update(&ctx, tp, chunk);
                tp += chunk;
                rem -= chunk;
            }
        }
        uint8_t digest[32];
        CC_SHA256_Final(digest, &ctx);
        if (std::memcmp(digest, header_.table_sha256, 32) != 0) {
            close();
            set_err(out_error, "SfPackHeader::table_sha256 integrity check failed: " + pack_file);
            return false;
        }
    }

    // Optional parallel MADV_WILLNEED handled below after n_threads is computed

    // Wrap entire mmap'd region in ONE zero-copy Metal Shared buffer
    if (mtl_device_opaque != nullptr) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device_opaque;
            if (mapped_bytes_ > max_buf) {
                close();
                set_err(out_error, ".sfpack size (" + std::to_string(file_bytes) +
                                   ") exceeds MTLDevice.maxBufferLength (" + std::to_string(max_buf) + ")");
                return false;
            }
            id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:const_cast<uint8_t*>(mapped_base_)
                                                       length:static_cast<NSUInteger>(mapped_bytes_)
                                                      options:MTLResourceStorageModeShared
                                                  deallocator:nil];
            if (buf == nil) {
                close();
                set_err(out_error, "MTLDevice newBufferWithBytesNoCopy: returned nil for " + pack_file);
                return false;
            }
            gpu_base_addr_     = static_cast<uint64_t>([buf gpuAddress]);
            mtl_buffer_opaque_ = const_cast<void*>(CFBridgingRetain(buf));
        }
    }

    // Validate all tensor descriptors and populate O(1) lookup tables
    const auto* descs = reinterpret_cast<const SfTensorDesc*>(mapped_base_ + header_.table_offset);
    views_.resize(header_.num_tensors);
    name_to_idx_.reserve(header_.num_tensors * 2 + 16);

    std::vector<std::pair<uint64_t, uint64_t>> target_ivals;
    std::vector<std::pair<uint64_t, uint64_t>> draft_ivals;
    target_ivals.reserve(header_.num_tensors * 3);
    draft_ivals.reserve(128);

    auto check_range = [&](uint64_t off, uint64_t len, const char* tname, const char* field) -> bool {
        if (len == 0) return true;
        if (off < header_.data_offset || (off % kSfTensorAlign) != 0 ||
            off > mapped_bytes_ || len > (mapped_bytes_ - off)) {
            set_err(out_error, std::string("Tensor '") + tname + "' has invalid/unaligned " + field);
            return false;
        }
        return true;
    };

    bool have_manifest = false;
    bool routed[40][2]{};
    uint32_t routed_count = 0;
    for (uint32_t i = 0; i < header_.num_tensors; ++i) {
        const SfTensorDesc& d = descs[i];
        if (std::memchr(d.name, '\0', sizeof(d.name)) == nullptr) {
            close();
            set_err(out_error, "SfTensorDesc[" + std::to_string(i) + "] name is not null-terminated");
            return false;
        }
        if (d.ndim < 1 || d.ndim > 4 || d.data_nbytes == 0) {
            const std::string tname = d.name;
            close();
            set_err(out_error, "Tensor '" + tname + "' has invalid ndim or zero data_nbytes");
            return false;
        }
        if (!check_range(d.data_offset, d.data_nbytes, d.name, "data_offset") ||
            !check_range(d.sb_offset, d.sb_nbytes, d.name, "sb_offset") ||
            !check_range(d.bias_offset, d.bias_nbytes, d.name, "bias_offset") ||
            !check_range(d.swizzled_offset, d.swizzled_nbytes, d.name, "swizzled_offset")) {
            close();
            return false;
        }

        // In v2 logical BF16 dimensions must never authorize a raw read of
        // either the 12-bit payload or the host-only PLE manifest.
        const bool up = d.role == SF_ROLE_MOE_EXPERTS_GATE_UP;
        const bool expert = (up || d.role == SF_ROLE_MOE_EXPERTS_DOWN) &&
                            d.layer_idx >= 0 && d.layer_idx < 40;
        const bool ll = (d.flags & SF_TENSOR_FLAG_LL12_ROW) != 0;
        const bool ext = (d.flags & SF_TENSOR_FLAG_EXTERNAL_PLE) != 0;
        bool valid = ll == (compact && expert) && ext == (compact && d.role == SF_ROLE_PLE_SHARD);
        const bool affine = d.dtype == SF_DTYPE_Q4_AFFINE || d.dtype == SF_DTYPE_Q8_AFFINE;
        if (valid && affine) valid = valid_affine_storage(d);
        if (valid && !ext && d.role == SF_ROLE_PLE_SHARD) {
            const uint64_t rows = d.sub_idx == -1 ? sf::kPleTotalRows : sf::kPleRowsPerShard;
            valid = d.sub_idx >= -1 && d.sub_idx < sf::kPleNumShards &&
                    d.ndim == 2 && d.shape[0] == rows && d.shape[1] == sf::kPleHeadDim &&
                    (affine || (d.dtype == SF_DTYPE_BF16 && d.data_nbytes == rows * sf::kPleHeadDim * 2 &&
                                !d.sb_nbytes && !d.bias_nbytes));
        }
        if (valid && ll) {
            const uint64_t n = up ? 256ULL * 1024 * 2048 : 256ULL * 2048 * 512;
            valid = !routed[d.layer_idx][up] && d.dtype == SF_DTYPE_BF16 && d.ndim == 3 &&
                    d.shape[0] == 256 && d.shape[1] == (up ? 1024 : 2048) &&
                    d.shape[2] == (up ? 2048 : 512) && d.data_nbytes == n * 3 / 2 &&
                    d.sb_nbytes >= n / 64 && d.sb_nbytes <= n / 64 + n * 2 &&
                    !(d.sb_nbytes & 1) && !d.swizzled_nbytes && !d.bias_nbytes;
            routed[d.layer_idx][up] = true;
            ++routed_count;
        }
        if (valid && ext) {
            valid = !have_manifest && d.layer_idx == 1 && d.sub_idx == -1 &&
                    d.dtype == SF_DTYPE_BF16 && d.ndim == 2 && d.shape[0] == sf::kPleTotalRows &&
                    d.shape[1] == sf::kPleHeadDim && d.data_nbytes <= (1u << 20) &&
                    !d.sb_nbytes && !d.bias_nbytes && !d.swizzled_nbytes;
            have_manifest = true;
        }
        if (!valid) {
            set_err(out_error, std::string("Invalid tensor storage descriptor: ") + d.name);
            close();
            return false;
        }

        SfTensorView& v   = views_[i];
        v.desc            = &d;
        v.mtl_buf_opaque  = mtl_buffer_opaque_;
        v.host_data       = mapped_base_ + d.data_offset;
        v.host_sb         = (d.sb_nbytes > 0) ? (mapped_base_ + d.sb_offset) : nullptr;
        v.host_bias       = (d.bias_nbytes > 0) ? (mapped_base_ + d.bias_offset) : nullptr;
        v.host_swizzled   = (d.swizzled_nbytes > 0) ? (mapped_base_ + d.swizzled_offset) : nullptr;

        v.data_offset     = d.data_offset;
        v.data_nbytes     = d.data_nbytes;
        v.sb_offset       = d.sb_offset;
        v.sb_nbytes       = d.sb_nbytes;
        v.bias_offset     = d.bias_offset;
        v.bias_nbytes     = d.bias_nbytes;
        v.swizzled_offset = d.swizzled_offset;
        v.swizzled_nbytes = d.swizzled_nbytes;

        if (gpu_base_addr_ != 0) {
            v.gpu_data_addr     = gpu_base_addr_ + d.data_offset;
            v.gpu_sb_addr       = (d.sb_nbytes > 0) ? (gpu_base_addr_ + d.sb_offset) : 0ULL;
            v.gpu_bias_addr     = (d.bias_nbytes > 0) ? (gpu_base_addr_ + d.bias_offset) : 0ULL;
            v.gpu_swizzled_addr = (d.swizzled_nbytes > 0) ? (gpu_base_addr_ + d.swizzled_offset) : 0ULL;
        }

        for (uint32_t k = 0; k < 4; ++k) v.shape[k] = d.shape[k];
        v.ndim       = d.ndim;
        v.dtype      = static_cast<SfDType>(d.dtype);
        v.group_size = d.group_size;
        v.quant_bits = dtype_quant_bits(v.dtype);
        v.flags      = d.flags;
        v.role       = static_cast<SfTensorRole>(d.role);
        v.layer_idx  = d.layer_idx;
        v.sub_idx    = d.sub_idx;

        name_to_idx_[std::string(d.name)] = i;

        auto& ivals = is_dflash_role(v.role) ? draft_ivals : target_ivals;
        ivals.emplace_back(d.data_offset, d.data_offset + d.data_nbytes);
        if (d.sb_nbytes > 0)       ivals.emplace_back(d.sb_offset, d.sb_offset + d.sb_nbytes);
        if (d.bias_nbytes > 0)     ivals.emplace_back(d.bias_offset, d.bias_offset + d.bias_nbytes);
        if (d.swizzled_nbytes > 0) ivals.emplace_back(d.swizzled_offset, d.swizzled_offset + d.swizzled_nbytes);

        const uint32_t r_id = static_cast<uint32_t>(v.role);
        if (r_id != 0 && r_id < kMaxRoles) {
            if (v.role == SF_ROLE_PLE_SHARD && v.sub_idx >= 0 && v.sub_idx < sf::kPleNumShards) {
                ple_shard_views_[v.sub_idx] = v;
                has_ple_shards_ = true;
            } else if (v.layer_idx >= kMinLayerIdx && v.layer_idx <= kMaxLayerIdx) {
                role_grid_[v.layer_idx - kMinLayerIdx][r_id] = static_cast<int32_t>(i);

                // Populate singleton aliases so callers can pass either -1 or canonical layer
                if (is_mtp_singleton_role(v.role)) {
                    role_grid_[0][r_id]  = static_cast<int32_t>(i); // layer_idx == -1
                    role_grid_[41][r_id] = static_cast<int32_t>(i); // layer_idx == 40
                } else if (is_ple_singleton_role(v.role) || (v.role == SF_ROLE_PLE_SHARD && v.sub_idx == -1)) {
                    role_grid_[0][r_id] = static_cast<int32_t>(i);  // layer_idx == -1
                    role_grid_[2][r_id] = static_cast<int32_t>(i);  // layer_idx == 1
                }
            }
        }
    }

    if (compact && (!have_manifest || routed_count != 80 || header_.pack_kind != SF_PACK_KIND_QWEN4_TARGET ||
                    !(header_.flags & SF_PACK_FLAG_FULL_BF16) || (header_.flags & SF_PACK_FLAG_QUANT_AFFINE))) {
        set_err(out_error, "SFPACK02 requires external PLE and 40 pairs of LL12 routed experts");
        close();
        return false;
    }

    // Synthesize 128 zero-copy per-shard views if consolidated [160003584, 128] PLE table is present
    const int32_t ple_cons_idx = role_grid_[1 - kMinLayerIdx][SF_ROLE_PLE_SHARD];
    if (ple_cons_idx >= 0 && !has_ple_shards_) {
        const SfTensorView& cons = views_[static_cast<size_t>(ple_cons_idx)];
        if (!(cons.flags & SF_TENSOR_FLAG_EXTERNAL_PLE) && cons.ndim == 2 &&
            cons.shape[0] == static_cast<uint64_t>(sf::kPleTotalRows) &&
            cons.shape[1] == static_cast<uint64_t>(sf::kPleHeadDim)) {
            const uint64_t shard_data_b = cons.data_nbytes / static_cast<uint64_t>(sf::kPleNumShards);
            const uint64_t shard_sb_b   = cons.sb_nbytes / static_cast<uint64_t>(sf::kPleNumShards);
            for (int s = 0; s < sf::kPleNumShards; ++s) {
                SfTensorView sv   = cons;
                const uint64_t su = static_cast<uint64_t>(s);
                sv.sub_idx        = s;
                sv.shape[0]       = static_cast<uint64_t>(sf::kPleRowsPerShard);
                sv.data_offset    = cons.data_offset + su * shard_data_b;
                sv.data_nbytes    = shard_data_b;
                sv.host_data      = cons.host_data + su * shard_data_b;
                if (gpu_base_addr_ != 0) {
                    sv.gpu_data_addr = gpu_base_addr_ + sv.data_offset;
                }
                if (cons.has_sb()) {
                    sv.sb_offset = cons.sb_offset + su * shard_sb_b;
                    sv.sb_nbytes = shard_sb_b;
                    sv.host_sb   = cons.host_sb + su * shard_sb_b;
                    if (gpu_base_addr_ != 0) {
                        sv.gpu_sb_addr = gpu_base_addr_ + sv.sb_offset;
                    }
                }
                ple_shard_views_[s] = sv;
            }
            has_ple_shards_ = true;
        }
    }

    target_bytes_    = sum_merged_intervals(target_ivals);
    draft_bytes_     = sum_merged_intervals(draft_ivals);
    effective_flags_ = header_.flags;

    const uint32_t hw_threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
    const uint32_t n_threads  = (opts.num_threads > 0) ? std::min(32u, opts.num_threads) : hw_threads;

    if (opts.prewarm_pages && mapped_bytes_ > 0) {
        const uint64_t total_pages = mapped_bytes_ / kSfPackPageAlign;
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (uint32_t tid = 0; tid < n_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                const uint64_t p_begin = (total_pages * tid) / n_threads;
                const uint64_t p_end   = (total_pages * (tid + 1)) / n_threads;
                if (p_end > p_begin) {
                    ::madvise(const_cast<uint8_t*>(mapped_base_) + p_begin * kSfPackPageAlign,
                              static_cast<size_t>((p_end - p_begin) * kSfPackPageAlign),
                              MADV_WILLNEED);
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    if (opts.fault_all_pages && mapped_bytes_ > 0) {
        const uint64_t total_pages = mapped_bytes_ / kSfPackPageAlign;
        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        std::atomic<uint64_t> sink{0};
        for (uint32_t tid = 0; tid < n_threads; ++tid) {
            pool.emplace_back([&, tid]() {
                const uint64_t p_begin = (total_pages * tid) / n_threads;
                const uint64_t p_end   = (total_pages * (tid + 1)) / n_threads;
                uint64_t acc = 0;
                for (uint64_t p = p_begin; p < p_end; ++p) {
                    acc += mapped_base_[p * kSfPackPageAlign];
                }
                sink.fetch_add(acc, std::memory_order_relaxed);
            });
        }
        for (auto& th : pool) th.join();
    }

    if ((compact || opts.verify_tensor_sha256) && !views_.empty()) {
        std::atomic<uint32_t> next_idx{0};
        std::atomic<int32_t>  failed_idx{-1};
        std::vector<std::thread> pool;
        const uint32_t workers = std::min<uint32_t>(n_threads, static_cast<uint32_t>(views_.size()));
        pool.reserve(workers);
        for (uint32_t tid = 0; tid < workers; ++tid) {
            pool.emplace_back([&]() {
                while (failed_idx.load(std::memory_order_relaxed) < 0) {
                    const uint32_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= views_.size()) break;
                    const SfTensorView& v = views_[idx];
                    uint8_t digest[32];
                    if (v.flags & SF_TENSOR_FLAG_LL12_ROW) {
                        // The shader follows offsets in side. Always verify both streams.
                        CC_SHA256_CTX ctx;
                        CC_SHA256_Init(&ctx);
                        CC_SHA256_Update(&ctx, v.host_data, static_cast<CC_LONG>(v.data_nbytes));
                        CC_SHA256_Update(&ctx, v.host_sb, static_cast<CC_LONG>(v.sb_nbytes));
                        CC_SHA256_Final(digest, &ctx);
                        if (!ll12::valid_side(v.host_data, v.data_nbytes / ll12::bytes, v.host_sb, v.sb_nbytes))
                            failed_idx.store(static_cast<int32_t>(idx));
                    } else {
                        sf_sha256_bytes(v.host_data, v.data_nbytes, digest);
                    }
                    if (std::memcmp(digest, v.desc->sha256, 32) != 0) {
                        int32_t expected = -1;
                        failed_idx.compare_exchange_strong(expected, static_cast<int32_t>(idx));
                        break;
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
        const int32_t bad = failed_idx.load();
        if (bad >= 0) {
            const std::string bad_name = views_[static_cast<size_t>(bad)].name_cstr();
            close();
            set_err(out_error, "Tensor integrity check failed for '" + bad_name + "'");
            return false;
        }
    }

    // Attach optional companion DFlash2 pack if provided separately and not already embedded
    if (!consumed_draft &&
        opts.draft_model_path != nullptr &&
        opts.draft_model_path[0] != '\0' &&
        ((effective_flags_ & SF_PACK_FLAG_HAS_DFLASH2) == 0)) {
        SfLoadOptions draft_opts = opts;
        draft_opts.draft_model_path  = nullptr;
        draft_opts.cache_output_path = nullptr;
        if (!attach_draft(opts.draft_model_path, draft_opts, out_error)) {
            close();
            return false;
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    load_time_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

bool SfMmapLoader::attach_draft(
    const char* draft_path,
    const SfLoadOptions& opts,
    std::string* out_error
) {
    if (!is_open()) {
        set_err(out_error, "Cannot attach_draft on a closed SfMmapLoader");
        return false;
    }
    if (has_dflash2()) {
        set_err(out_error, "DFlash2 is already loaded");
        return false;
    }
    auto sub = std::make_unique<SfMmapLoader>();
    SfLoadOptions sub_opts = opts;
    sub_opts.draft_model_path  = nullptr;
    sub_opts.cache_output_path = nullptr;
    if (!sub->open(draft_path, mtl_device_opaque_, sub_opts, out_error)) {
        return false;
    }
    if (!sub->has_dflash2() || !sub->has(-1, SF_ROLE_DFLASH_FC)) {
        set_err(out_error, "Draft pack does not contain a DFlash2 head");
        return false;
    }

    // Merge DFlash2 views into primary O(1) table (preserving each view's owning mtl_buf_opaque!)
    for (const SfTensorView& dv : sub->views()) {
        if (!is_dflash_role(dv.role)) continue;
        const size_t new_idx = views_.size();
        views_.push_back(dv);
        if (dv.desc != nullptr) {
            name_to_idx_[std::string(dv.desc->name)] = new_idx;
        }
        const uint32_t r_id = static_cast<uint32_t>(dv.role);
        if (r_id < kMaxRoles && dv.layer_idx >= kMinLayerIdx && dv.layer_idx <= kMaxLayerIdx) {
            role_grid_[dv.layer_idx - kMinLayerIdx][r_id] = static_cast<int32_t>(new_idx);
        }
    }
    effective_flags_ |= (sub->header().flags & (SF_PACK_FLAG_HAS_DFLASH2 |
                                                SF_PACK_FLAG_QUANT_AFFINE |
                                                SF_PACK_FLAG_HAS_G15D_SWIZZLE |
                                                SF_PACK_FLAG_FUSED_PROJECTIONS));
    effective_flags_ |= SF_PACK_FLAG_HAS_DFLASH2;
    draft_loader_ = std::move(sub);
    return true;
}

void SfMmapLoader::release_attached_draft_gpu() noexcept {
    auto* draft = draft_loader_.get();
    if (!draft || !draft->mtl_buffer_opaque_) return;
    // attach_draft copies views into the parent. Neither table may expose
    // the retired buffer or its virtual addresses.
    auto clear = [&](SfTensorView& v) {
        if (v.mtl_buf_opaque != draft->mtl_buffer_opaque_) return;
        v.mtl_buf_opaque = nullptr;
        v.gpu_data_addr = v.gpu_sb_addr = v.gpu_bias_addr = v.gpu_swizzled_addr = 0;
    };
    for (auto& v : views_) clear(v);
    for (auto& v : draft->views_) clear(v);
    for (auto& v : draft->ple_shard_views_) clear(v);
    CFRelease(draft->mtl_buffer_opaque_);
    draft->mtl_buffer_opaque_ = nullptr;
    draft->gpu_base_addr_ = 0;
    ::madvise(const_cast<uint8_t*>(draft->mapped_base_), draft->mapped_bytes_, MADV_DONTNEED);
}

const SfTensorView& SfMmapLoader::get(int32_t layer_idx, SfTensorRole role, int32_t sub_idx) const noexcept {
    const uint32_t r_id = static_cast<uint32_t>(role);
    if (r_id == 0 || r_id >= kMaxRoles) return kEmptyView;

    if (role == SF_ROLE_PLE_SHARD && sub_idx >= 0) {
        if (has_ple_shards_ && sub_idx < sf::kPleNumShards) {
            return ple_shard_views_[sub_idx];
        }
        return kEmptyView;
    }

    if (sub_idx != -1) return kEmptyView;

    if (layer_idx >= kMinLayerIdx && layer_idx <= kMaxLayerIdx) {
        const int32_t idx = role_grid_[layer_idx - kMinLayerIdx][r_id];
        if (idx >= 0) {
            return views_[static_cast<size_t>(idx)];
        }
        if (layer_idx != -1 && is_global_singleton_role(role)) {
            const int32_t g_idx = role_grid_[0][r_id];
            if (g_idx >= 0) {
                return views_[static_cast<size_t>(g_idx)];
            }
        }
    }
    return kEmptyView;
}

const SfTensorView* SfMmapLoader::find_by_name(std::string_view name) const noexcept {
    const auto it = name_to_idx_.find(std::string(name));
    if (it == name_to_idx_.end()) return nullptr;
    return &views_[it->second];
}

} // namespace sf::pack
