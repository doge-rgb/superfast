// ============================================================================
// src/sf_metal_ctx.mm — Metal 4.1 Context, Runtime MSL 4.1 Compiler with
//                       SHA-256 Validated MTLBinaryArchive, MTLResidencySet,
//                       MTLSharedEvent Sync, and Contiguous GPU Arena Pools
// ============================================================================

#include "sf_metal_ctx.h"
#include "sf_device_layout.h"
#include "sf_pack.h"

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <strings.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

#ifndef SF_DEFAULT_BACKEND
#define SF_DEFAULT_BACKEND SF_BACKEND_DIRECT
#endif
static_assert(SF_DEFAULT_BACKEND == SF_BACKEND_DIRECT || SF_DEFAULT_BACKEND == SF_BACKEND_METAL);

namespace sf {

namespace {

inline double steady_now_ms() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

bool read_file_to_string(const fs::path& p, std::string& out) {
    std::ifstream ifs(p, std::ios::in | std::ios::binary);
    if (!ifs.good()) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

std::string sha256_hex_multi(const std::vector<std::string_view>& parts) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    for (std::string_view sv : parts) {
        uint64_t len = static_cast<uint64_t>(sv.size());
        CC_SHA256_Update(&ctx, &len, sizeof(len));
        if (!sv.empty()) {
            CC_SHA256_Update(&ctx, sv.data(), static_cast<CC_LONG>(sv.size()));
        }
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string hex(CC_SHA256_DIGEST_LENGTH * 2, '0');
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        hex[static_cast<size_t>(2 * i + 0)] = kHex[(digest[i] >> 4) & 0xF];
        hex[static_cast<size_t>(2 * i + 1)] = kHex[digest[i] & 0xF];
    }
    return hex;
}

// Inlines `#include "sf_common.h"` (or `kernels/sf_common.h`) with `#line` tracking
// so runtime MSL 4.1 compilation requires zero external header search paths while
// preserving exact line numbers in diagnostics.
std::string inline_sf_common_header(
    const std::string& msl_src,
    const std::string& sf_common_src,
    const std::string& file_label
) {
    std::istringstream iss(msl_src);
    std::ostringstream oss;
    std::string line;
    int line_no = 0;
    bool inlined_once = false;

    while (std::getline(iss, line)) {
        ++line_no;
        // Trim leading whitespace to check for #include "...sf_common.h..."
        size_t first = line.find_first_not_of(" \t");
        if (first != std::string::npos && line.compare(first, 8, "#include") == 0 &&
            line.find("sf_common.h") != std::string::npos) {
            if (!inlined_once) {
                oss << "#line 1 \"sf_common.h\"\n"
                    << sf_common_src << "\n"
                    << "#line " << (line_no + 1) << " \"" << file_label << "\"\n";
                inlined_once = true;
            } else {
                oss << "// (sf_common.h already inlined)\n";
            }
        } else {
            oss << line << '\n';
        }
    }
    return oss.str();
}

struct ArenaPlanner {
    struct Ticket {
        uint64_t offset = 0ULL;
        uint64_t nbytes = 0ULL;
    };

    uint64_t cursor = 0ULL;

    Ticket reserve(uint64_t bytes, uint64_t align = kTensorAlignBytes) noexcept {
        const uint64_t sz = std::max<uint64_t>(bytes, 16ULL);
        cursor = sf::pack::align_up_u64(cursor, align);
        Ticket t{cursor, sz};
        cursor += sz;
        return t;
    }

    static SfBufferSlice bind(const SfBufferSlice& base, Ticket t) noexcept {
        return base.subslice(t.offset, t.nbytes);
    }
};

static void sf_anchor_symbol_for_dladdr() {}

} // namespace

SfMetalContext::SfMetalContext() = default;

SfMetalContext::~SfMetalContext() {
    @autoreleasepool {
        if (queue_ != nil && residency_set_ != nil && residency_active_) {
            [queue_ removeResidencySet:residency_set_];
        }
        psos_.clear();
        owned_buffers_.clear();
        residency_set_ = nil;
        shared_event_  = nil;
        queue_         = nil;
        device_        = nil;
    }
}

std::string SfMetalContext::resolve_default_kernels_dir() {
    // 1. Locate relative to `libsuperfast.dylib` / test binary via `dladdr`
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&sf_anchor_symbol_for_dladdr), &info) != 0 && info.dli_fname) {
        std::error_code ec;
        fs::path bin_path = fs::weakly_canonical(fs::path(info.dli_fname), ec);
        if (!ec) {
            auto dir = bin_path.parent_path();
            for (int i = 0; i < 4 && !dir.empty(); ++i, dir = dir.parent_path()) {
                const auto kernels = dir / "kernels";
                if (fs::is_regular_file(kernels / "sf_common.h", ec)) return kernels.string();
            }
        }
    }
    // 2. Check current working directory
    std::error_code ec;
    if (fs::exists(fs::path("kernels") / "sf_common.h", ec)) {
        return fs::weakly_canonical(fs::path("kernels"), ec).string();
    }
    return "kernels";
}

std::string SfMetalContext::device_name() const {
    if (device_ == nil) return "";
    return std::string(device_.name.UTF8String ? device_.name.UTF8String : "AppleGPU");
}

bool SfMetalContext::has_pso(std::string_view kernel_name) const noexcept {
    return psos_.find(std::string(kernel_name)) != psos_.end();
}

id<MTLComputePipelineState> SfMetalContext::get_pso(std::string_view kernel_name) const noexcept {
    auto it = psos_.find(std::string(kernel_name));
    return (it != psos_.end()) ? it->second : nil;
}

bool SfMetalContext::init(const SfContextConfig& cfg, std::string* out_err) {
    return init_device(cfg, out_err) && init_pools(cfg.enable_mtp, cfg.enable_dflash2, out_err);
}

sf_status_t SfMetalContext::select_backend(SfContextConfig& cfg, std::string* out_err) {
    uint8_t mode = cfg.backend_mode;
    if (mode > SF_BACKEND_METAL) {
        if (out_err) *out_err = "Invalid backend_mode (expected 0, 1 or 2)";
        return SF_ERR_INVALID_ARG;
    }
    if (mode == SF_BACKEND_AUTO) {
        const char* env = std::getenv("SF_BACKEND");
        if (env && *env && strcasecmp(env, "auto")) {
            if (!strcasecmp(env, "direct")) mode = SF_BACKEND_DIRECT;
            else if (!strcasecmp(env, "metal")) mode = SF_BACKEND_METAL;
            else {
                if (out_err) *out_err = std::string("Invalid SF_BACKEND='") + env + "' (expected auto, direct or metal)";
                return SF_ERR_INVALID_ARG;
            }
        }
    }
    if (mode == SF_BACKEND_AUTO) {
        const char* scalar = std::getenv("SF_SCALAR_ORDER");
        if (!cfg.enable_mpp || (scalar && !std::strcmp(scalar, "1"))) mode = SF_BACKEND_METAL;
    }
    if (!device_) device_ = MTLCreateSystemDefaultDevice();
    if (!device_) {
        if (out_err) *out_err = "MTLCreateSystemDefaultDevice() returned nil";
        return SF_ERR_METAL_INIT;
    }
    const bool apple10 = [device_ supportsFamily:MTLGPUFamilyApple10];
    if (mode == SF_BACKEND_DIRECT && !apple10) {
        if (out_err) *out_err = "Direct-M5 backend requires MTLGPUFamilyApple10 (Apple M5 Neural Accelerators)";
        return SF_ERR_METAL_INIT;
    }
    if (mode == SF_BACKEND_AUTO)
        mode = apple10 ? SF_DEFAULT_BACKEND : SF_BACKEND_METAL;
    cfg.backend_mode = mode;
    cfg.enable_mpp = mode == SF_BACKEND_DIRECT;
    return SF_OK;
}

bool SfMetalContext::init_device(const SfContextConfig& cfg, std::string* out_err, const char* helpers,
                                 const std::string& model_path) {
    @autoreleasepool {
        cfg_ = cfg;
        cfg_.max_slots = std::clamp<uint32_t>(cfg_.max_slots, 1u, kMaxSlots);
        cfg_.max_model_len = std::clamp<uint32_t>(cfg_.max_model_len, 256u, kMaxModelLen);
        if (cfg_.kv_pool_tokens < cfg_.max_slots * kKvPageTokens) {
            cfg_.kv_pool_tokens = cfg_.max_slots * kKvPageTokens * 4u;
        }
        if (cfg_.prefill_chunk_size < 64u) cfg_.prefill_chunk_size = 4096u;
        if (cfg_.max_batch_verify_m < 64u) cfg_.max_batch_verify_m = kMaxBatchVerifyRows;
        if (cfg_.kernels_dir.empty()) {
            cfg_.kernels_dir = resolve_default_kernels_dir();
        }

        if (select_backend(cfg_, out_err) != SF_OK) return false;
        if (cfg_.binary_archive_path.empty() && !model_path.empty()) {
            std::error_code ec;
            fs::path dir(model_path);
            if (!fs::is_directory(dir, ec)) dir = dir.parent_path();
            cfg_.binary_archive_path = (dir / (cfg_.enable_mpp ? "sf_kernels.binarch" :
                                                                "sf_kernels_metal.binarch")).string();
        }
        if (![device_ supportsFamily:MTLGPUFamilyApple9]) {
            if (out_err) *out_err = "GPU does not support MTLGPUFamilyApple9 (bfloat16 simdgroup_matrix required)";
            return false;
        }
        if (!check_device_layout(device_, out_err)) return false;
        device_.shouldMaximizeConcurrentCompilation = YES;

        queue_ = [device_ newCommandQueueWithMaxCommandBufferCount:128];
        if (queue_ == nil) {
            if (out_err) *out_err = "Failed to create MTLCommandQueue";
            return false;
        }

        shared_event_ = [device_ newSharedEvent];
        if (shared_event_ == nil) {
            if (out_err) *out_err = "Failed to create MTLSharedEvent";
            return false;
        }

        NSError* rerr = nil;
        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"sf_engine_residency_set";
        rdesc.initialCapacity = 64;
        residency_set_ = [device_ newResidencySetWithDescriptor:rdesc error:&rerr];
        if (residency_set_ != nil) {
            [queue_ addResidencySet:residency_set_];
            residency_active_ = true;
        }

        // Load `sf_common.h` once so both `.metal` files and inline MSL tests can use it
        fs::path common_path = fs::path(cfg_.kernels_dir) / "sf_common.h";
        if (!read_file_to_string(common_path, sf_common_source_)) {
            if (out_err) *out_err = "Failed to read " + common_path.string();
            return false;
        }

        // Compile any `.metal` shaders currently present in `cfg_.kernels_dir`
        return compile_sources(cfg_.kernels_dir, cfg_.binary_archive_path, out_err, helpers);
    }
}

bool SfMetalContext::init_pools(bool enable_mtp, bool enable_dflash2, std::string* out_err) {
    @autoreleasepool {
        cfg_.enable_mtp = enable_mtp;
        cfg_.enable_dflash2 = enable_dflash2;
        // Allocate persistent GPU state pools & contiguous 256B-aligned scratch arena
        if (!allocate_state_and_scratch_pools(out_err)) {
            return false;
        }

        return commit_residency(out_err);
    }
}

bool SfMetalContext::compile_kernels_dir(
    const std::string& kernels_dir,
    const std::string& archive_path,
    std::string* out_err
) {
    return compile_sources(kernels_dir, archive_path, out_err, nullptr);
}

bool SfMetalContext::compile_sources(
    const std::string& kernels_dir, const std::string& archive_path,
    std::string* out_err, const char* helpers
) {
    @autoreleasepool {
        if (device_ == nil) {
            if (out_err) *out_err = "SfMetalContext::compile_kernels_dir called before device init";
            return false;
        }

        fs::path kdir(kernels_dir);
        fs::path common_path = kdir / "sf_common.h";
        if (!read_file_to_string(common_path, sf_common_source_)) {
            if (out_err) *out_err = "Missing shared MSL header: " + common_path.string();
            return false;
        }

        const bool compile_mpp = cfg_.enable_mpp && [device_ supportsFamily:MTLGPUFamilyApple10];
        std::vector<fs::path> metal_files;
        std::error_code ec;
        if (fs::exists(kdir, ec)) {
            for (const auto& entry : fs::directory_iterator(kdir, ec)) {
                if (entry.is_regular_file(ec) && entry.path().extension() == ".metal") {
                    const auto name = entry.path().filename();
                    if (!compile_mpp && (name == "sf_mpp.metal" || name == "sf_moe_mpp.metal")) continue;
                    metal_files.push_back(entry.path());
                }
            }
        }
        std::sort(metal_files.begin(), metal_files.end());

        // Read all `.metal` sources & compute deterministic SHA-256 across device + MSL 4.1 + sources
        struct MetalUnit {
            std::string filename;
            std::string raw_src;
            std::string preprocessed_src;
        };
        std::vector<MetalUnit> units;
        units.reserve(metal_files.size());

        for (const fs::path& mp : metal_files) {
            MetalUnit u;
            u.filename = mp.filename().string();
            if (!read_file_to_string(mp, u.raw_src)) {
                if (out_err) *out_err = "Failed to read shader file: " + mp.string();
                return false;
            }
            u.preprocessed_src = inline_sf_common_header(u.raw_src, sf_common_source_, u.filename);
            units.push_back(std::move(u));
        }

        // Hash and archive the inline runtime entry points with the file
        // kernels so a hit covers the entire graph.
        if (helpers) {
            units.push_back({"sf_runtime_helpers.metal", helpers,
                "#line 1 \"sf_common.h\"\n" + sf_common_source_ +
                "\n#line 1 \"sf_runtime_helpers.metal\"\n" + helpers});
        }

        std::string dev_name = device_name();
        std::vector<std::string_view> hash_parts;
        hash_parts.push_back("SF_MSL41_FAST_ARCHIVE_V1");
        hash_parts.push_back(compile_mpp ? "SF_ENABLE_MPP=1" : "SF_DISABLE_MPP=1");
        hash_parts.push_back(dev_name);
        hash_parts.push_back(sf_common_source_);
        for (const auto& u : units) {
            hash_parts.push_back(u.filename);
            hash_parts.push_back(u.raw_src);
        }
        shader_sha256_ = sha256_hex_multi(hash_parts);

        if (units.empty()) {
            // Valid during early bootstrap before sibling `.metal` files land
            archive_hit_ = false;
            return true;
        }

        // Compile each `.metal` translation unit in isolation (prevents static helper collisions!)
        std::vector<id<MTLLibrary>> libs(units.size(), nil);
        std::vector<std::string>    errs(units.size());

        for (size_t i = 0; i < units.size(); ++i) {
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = MTLLanguageVersion4_1;
            opts.mathMode = MTLMathModeFast;
            if (!compile_mpp) opts.preprocessorMacros = @{ @"SF_DISABLE_MPP" : @1 };
            NSError* cerr = nil;
            NSString* src = [NSString stringWithUTF8String:units[i].preprocessed_src.c_str()];
            libs[i] = [device_ newLibraryWithSource:src options:opts error:&cerr];
            if (libs[i] == nil) {
                errs[i] = "MSL 4.1 compile failed in " + units[i].filename + ": " +
                          std::string(cerr ? cerr.localizedDescription.UTF8String : "unknown error");
                if (out_err) *out_err = errs[i];
                return false;
            }
        }

        // Collect all kernel functions across all compiled libraries
        struct FnEntry {
            std::string     name;
            std::string     unit_file;
            id<MTLFunction> fn;
        };
        std::vector<FnEntry> all_fns;
        std::unordered_map<std::string, std::string> seen_origin;

        for (size_t i = 0; i < libs.size(); ++i) {
            NSArray<NSString*>* names = libs[i].functionNames;
            for (NSString* ns_name in names) {
                id<MTLFunction> fn = [libs[i] newFunctionWithName:ns_name];
                if (fn == nil || fn.functionType != MTLFunctionTypeKernel) continue;
                std::string kname(ns_name.UTF8String);
                auto dup = seen_origin.find(kname);
                if (dup != seen_origin.end()) {
                    if (out_err) {
                        *out_err = "Duplicate [[kernel]] symbol '" + kname + "' in " +
                                   dup->second + " and " + units[i].filename;
                    }
                    return false;
                }
                seen_origin.emplace(kname, units[i].filename);
                all_fns.push_back({std::move(kname), units[i].filename, fn});
            }
        }

        // Attempt fast 0.25 ms warm reload from SHA-256-verified MTLBinaryArchive
        archive_hit_ = false;
        std::unordered_map<std::string, id<MTLComputePipelineState>> built_psos;
        built_psos.reserve(all_fns.size());

        const fs::path arch_file = archive_path.empty() ? fs::path() : fs::path(archive_path);
        const fs::path hash_file = archive_path.empty() ? fs::path() : fs::path(archive_path + ".sha256");

        if (!archive_path.empty() && fs::exists(arch_file, ec) && fs::exists(hash_file, ec)) {
            std::string saved_hash;
            if (read_file_to_string(hash_file, saved_hash)) {
                // Strip trailing whitespace
                while (!saved_hash.empty() && (saved_hash.back() == '\n' || saved_hash.back() == '\r' || saved_hash.back() == ' ')) {
                    saved_hash.pop_back();
                }
                if (saved_hash == shader_sha256_) {
                    NSError* aerr = nil;
                    MTLBinaryArchiveDescriptor* ldesc = [[MTLBinaryArchiveDescriptor alloc] init];
                    ldesc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:arch_file.c_str()]];
                    id<MTLBinaryArchive> loaded_arch = [device_ newBinaryArchiveWithDescriptor:ldesc error:&aerr];
                    if (loaded_arch != nil) {
                        bool all_hit = true;
                        for (const auto& fe : all_fns) {
                            MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                            pdesc.computeFunction = fe.fn;
                            pdesc.binaryArchives = @[loaded_arch];
                            NSError* perr = nil;
                            id<MTLComputePipelineState> pso =
                                [device_ newComputePipelineStateWithDescriptor:pdesc
                                                                       options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                                    reflection:nil
                                                                         error:&perr];
                            if (pso == nil) {
                                all_hit = false;
                                break;
                            }
                            built_psos.emplace(fe.name, pso);
                        }
                        if (all_hit) {
                            archive_hit_ = true;
                        } else {
                            built_psos.clear();
                        }
                    }
                }
            }
        }

        // Cold path: compile all PSOs and serialize fresh MTLBinaryArchive atomically
        if (!archive_hit_) {
            id<MTLBinaryArchive> new_arch = nil;
            if (!archive_path.empty()) {
                MTLBinaryArchiveDescriptor* adesc = [[MTLBinaryArchiveDescriptor alloc] init];
                NSError* aerr = nil;
                new_arch = [device_ newBinaryArchiveWithDescriptor:adesc error:&aerr];
            }

            for (const auto& fe : all_fns) {
                MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
                pdesc.computeFunction = fe.fn;
                NSError* perr = nil;
                id<MTLComputePipelineState> pso =
                    [device_ newComputePipelineStateWithDescriptor:pdesc
                                                           options:MTLPipelineOptionNone
                                                        reflection:nil
                                                             error:&perr];
                if (pso == nil) {
                    if (out_err) {
                        *out_err = "Failed to build PSO for kernel '" + fe.name + "' (" + fe.unit_file + "): " +
                                   std::string(perr ? perr.localizedDescription.UTF8String : "unknown");
                    }
                    return false;
                }
                if (new_arch != nil) {
                    NSError* add_err = nil;
                    if (![new_arch addComputePipelineFunctionsWithDescriptor:pdesc error:&add_err]) {
                        // A failed optional cache write must never publish a
                        // partial archive with a matching source hash.
                        new_arch = nil;
                    }
                }
                built_psos.emplace(fe.name, pso);
            }

            if (new_arch != nil && !archive_path.empty()) {
                fs::create_directories(arch_file.parent_path(), ec);
                fs::path tmp_arch = arch_file.string() + ".tmp." + std::to_string(::getpid());
                NSError* serr = nil;
                NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_arch.c_str()]];
                if ([new_arch serializeToURL:tmp_url error:&serr]) {
                    fs::rename(tmp_arch, arch_file, ec);
                    if (!ec) {
                        std::ofstream ofs(hash_file, std::ios::out | std::ios::trunc);
                        if (ofs.good()) ofs << shader_sha256_ << "\n";
                    } else {
                        fs::remove(tmp_arch, ec);
                    }
                } else {
                    fs::remove(tmp_arch, ec);
                }
            }
        }

        for (auto& kv : built_psos) {
            psos_[kv.first] = kv.second;
        }
        if (std::getenv("SF_M5_DIAGNOSTICS")) {
            size_t mpp = 0;
            for (const auto& fe : all_fns) {
                if (fe.name.starts_with("sf_mpp_") || fe.name.starts_with("sf_moe_m5_mat_") ||
                    fe.name.starts_with("sf_qsa_mpp_")) ++mpp;
            }
            std::fprintf(stderr, "[superfast] backend=%s mpp_psos=%zu shader_sha256=%s\n",
                         compile_mpp ? "direct" : "metal", mpp, shader_sha256_.c_str());
        }
        return true;
    }
}

bool SfMetalContext::compile_inline_msl(
    const std::string& module_label,
    const std::string& msl_source,
    bool prepend_sf_common,
    std::string* out_err
) {
    @autoreleasepool {
        if (device_ == nil) {
            if (out_err) *out_err = "compile_inline_msl called before device init";
            return false;
        }
        std::string full_src = msl_source;
        if (prepend_sf_common) {
            if (msl_source.find("sf_common.h") != std::string::npos) {
                full_src = inline_sf_common_header(msl_source, sf_common_source_, module_label);
            } else {
                full_src = "#line 1 \"sf_common.h\"\n" + sf_common_source_ +
                           "\n#line 1 \"" + module_label + "\"\n" + msl_source;
            }
        }

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion4_1;
        opts.mathMode = MTLMathModeFast;
        NSError* cerr = nil;
        id<MTLLibrary> lib = [device_ newLibraryWithSource:[NSString stringWithUTF8String:full_src.c_str()]
                                                   options:opts
                                                     error:&cerr];
        if (lib == nil) {
            if (out_err) {
                *out_err = "Inline MSL 4.1 compile error (" + module_label + "): " +
                           std::string(cerr ? cerr.localizedDescription.UTF8String : "unknown");
            }
            return false;
        }

        for (NSString* ns_name in lib.functionNames) {
            id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
            if (fn == nil || fn.functionType != MTLFunctionTypeKernel) continue;
            NSError* perr = nil;
            id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&perr];
            if (pso == nil) {
                if (out_err) {
                    *out_err = "Inline PSO error (" + std::string(ns_name.UTF8String) + "): " +
                               std::string(perr ? perr.localizedDescription.UTF8String : "unknown");
                }
                return false;
            }
            psos_[std::string(ns_name.UTF8String)] = pso;
        }
        return true;
    }
}

SfBufferSlice SfMetalContext::alloc_buffer(uint64_t nbytes, bool shared_cpu_visible, const char* label) {
    @autoreleasepool {
        SfBufferSlice out;
        if (device_ == nil) return out;
        const uint64_t aligned_bytes = sf::pack::align_up_u64(std::max<uint64_t>(nbytes, 256ULL), kTensorAlignBytes);
        if (aligned_bytes < nbytes || aligned_bytes > device_.maxBufferLength) return out;
        const MTLResourceOptions opts = shared_cpu_visible
                                            ? MTLResourceStorageModeShared
                                            : MTLResourceStorageModePrivate;
        id<MTLBuffer> buf = [device_ newBufferWithLength:static_cast<NSUInteger>(aligned_bytes) options:opts];
        if (buf == nil) return out;
        if (label) {
            buf.label = [NSString stringWithUTF8String:label];
        }
        owned_buffers_.push_back(buf);
        total_allocated_bytes_ += aligned_bytes;

        if (residency_set_ != nil) {
            [residency_set_ addAllocation:buf];
            residency_dirty_ = true;
        }

        out.buffer   = buf;
        out.offset   = 0ULL;
        out.nbytes   = aligned_bytes;
        out.host_ptr = shared_cpu_visible ? buf.contents : nullptr;
        out.gpu_addr = buf.gpuAddress;
        return out;
    }
}

bool SfMetalContext::register_external_buffer(id<MTLBuffer> buf, std::string* out_err) {
    @autoreleasepool {
        if (buf == nil) {
            if (out_err) *out_err = "Cannot register nil external MTLBuffer";
            return false;
        }
        if (residency_set_ != nil) {
            [residency_set_ addAllocation:buf];
            residency_dirty_ = true;
        }
        return commit_residency(out_err);
    }
}

bool SfMetalContext::commit_residency(std::string* out_err) {
    @autoreleasepool {
        (void)out_err;
        if (residency_set_ != nil && residency_dirty_) {
            [residency_set_ commit];
            [residency_set_ requestResidency];
            residency_dirty_ = false;
        }
        return true;
    }
}

bool SfMetalContext::allocate_state_and_scratch_pools(std::string* out_err) {
    // 1. Configure & allocate `SfGpuStatePoolLayout`
    auto& lay = state_bufs_.layout;
    lay.max_slots          = cfg_.max_slots;
    lay.total_kv_pages     = state::kv_pages_for_tokens(cfg_.kv_pool_tokens);
    lay.qsa_layers         = static_cast<uint32_t>(kNumFullAttnLayers + (cfg_.enable_mtp ? kMtpNumLayers : 0));
    lay.max_pages_per_slot = state::kv_pages_for_tokens(cfg_.max_model_len);

    const uint64_t pool_bytes = lay.qsa_k_bytes() + lay.qsa_v_bytes() +
                                lay.qsa_idx_raw_bytes() + lay.qsa_idx_blk_bytes();
    if (lay.qsa_k_bytes() > device_.maxBufferLength ||
        pool_bytes + device_.currentAllocatedSize > device_.recommendedMaxWorkingSetSize) {
        if (out_err) *out_err = "Requested KV pool exceeds Metal limits. Reduce --kv-pool-tokens";
        return false;
    }

    state_bufs_.qsa_k       = alloc_buffer(lay.qsa_k_bytes(),       /*shared=*/false, "sf_qsa_k_pool");
    state_bufs_.qsa_v       = alloc_buffer(lay.qsa_v_bytes(),       /*shared=*/false, "sf_qsa_v_pool");
    state_bufs_.qsa_idx_raw = alloc_buffer(lay.qsa_idx_raw_bytes(), /*shared=*/false, "sf_qsa_idx_raw_pool");
    state_bufs_.qsa_idx_blk = alloc_buffer(lay.qsa_idx_blk_bytes(), /*shared=*/false, "sf_qsa_idx_blk_pool");

    if (!state_bufs_.qsa_k.valid() || !state_bufs_.qsa_v.valid() ||
        !state_bufs_.qsa_idx_raw.valid() || !state_bufs_.qsa_idx_blk.valid()) {
        if (out_err) *out_err = "Out of GPU memory allocating paged QSA KV / Indexer pools";
        return false;
    }

    // Sub-allocate all CPU-accessible persistent state pools in ONE contiguous Shared slab
    ArenaPlanner sp;
    const auto t_pt      = sp.reserve(lay.page_table_bytes());
    const auto t_gdn_s   = sp.reserve(lay.gdn_state_pool_bytes());
    const auto t_gdn_c   = sp.reserve(lay.gdn_conv_pool_bytes());
    const auto t_ple_c   = sp.reserve(lay.ple_conv_pool_bytes());
    const uint64_t df_h_bytes  = cfg_.enable_dflash2
        ? (uint64_t(lay.max_slots) * kDFlashSlidingWindow * kDFlashHiddenSize * 2ULL)
        : 256ULL;
    const uint64_t df_kv_plane = cfg_.enable_dflash2
        ? (uint64_t(lay.max_slots) * kDFlashNumLayers * kDFlashSlidingWindow * kDFlashNumKvHeads * kDFlashHeadDim * 2ULL)
        : 256ULL;
    const auto t_df_h    = sp.reserve(df_h_bytes);
    const auto t_df_k    = sp.reserve(df_kv_plane);
    const auto t_df_v    = sp.reserve(df_kv_plane);
    const auto t_df_len  = sp.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));

    SfBufferSlice state_shared = alloc_buffer(sp.cursor, /*shared=*/true, "sf_recurrent_state_slab");
    if (!state_shared.valid()) {
        if (out_err) *out_err = "Out of memory allocating GDN + PLE + DFlash2 recurrent state slab";
        return false;
    }
    std::memset(state_shared.host_ptr, 0, static_cast<size_t>(state_shared.nbytes));

    state_bufs_.page_table     = ArenaPlanner::bind(state_shared, t_pt);
    state_bufs_.gdn_state      = ArenaPlanner::bind(state_shared, t_gdn_s);
    state_bufs_.gdn_conv       = ArenaPlanner::bind(state_shared, t_gdn_c);
    state_bufs_.ple_conv       = ArenaPlanner::bind(state_shared, t_ple_c);
    state_bufs_.dflash_ctx_h   = ArenaPlanner::bind(state_shared, t_df_h);
    state_bufs_.dflash_ctx_k   = ArenaPlanner::bind(state_shared, t_df_k);
    state_bufs_.dflash_ctx_v   = ArenaPlanner::bind(state_shared, t_df_v);
    state_bufs_.dflash_ctx_len = ArenaPlanner::bind(state_shared, t_df_len);

    // Initialize page table entries to -1 (unmapped)
    std::fill_n(
        state_bufs_.page_table.as<int32_t>(),
        static_cast<size_t>(lay.max_slots) * lay.max_pages_per_slot,
        -1
    );

    // 2. Plan & allocate ONE contiguous 256-byte-aligned Scratch Arena
    const uint32_t max_m        = std::max(cfg_.prefill_chunk_size, cfg_.max_batch_verify_m);
    const uint32_t max_verify_m = cfg_.max_batch_verify_m;
    const uint32_t max_idx_blks = (cfg_.max_model_len + kQsaCompressRatio - 1u) / kQsaCompressRatio;

    scratch_.max_m        = max_m;
    scratch_.max_verify_m = max_verify_m;

    ArenaPlanner ap;
    const auto a_tok       = ap.reserve(uint64_t(max_m) * sizeof(int32_t));
    const auto a_mtp_h = ap.reserve(uint64_t(kMaxTreeVerifyRows) * kHcHiddenSize * sizeof(uint16_t));
    const auto a_next_tok  = ap.reserve(uint64_t(max_m) * sizeof(int32_t));
    const auto a_meta      = ap.reserve(uint64_t(max_m) * sizeof(SfTokenRowMeta));
    const auto a_seq_lens  = ap.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));
    const auto a_c_rows    = ap.reserve(uint64_t(kMaxSlots) * (kMaxTreeVerifyRows + 4u) * sizeof(int32_t));
    const auto a_c_cnts    = ap.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));
    const auto a_c_slots   = ap.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));

    const auto a_ple_mult  = ap.reserve(sizeof(kPleMultipliers));
    const auto a_ple_voc   = ap.reserve(sizeof(kPleVocabSizes));
    const auto a_ple_off   = ap.reserve(sizeof(kPleOffsets));

    const auto a_H_main    = ap.reserve(uint64_t(max_m) * kHcHiddenSize * 2ULL);
    const auto a_H_alt     = ap.reserve(uint64_t(max_m) * kHcHiddenSize * 2ULL);
    const auto a_ple_t1    = ap.reserve(uint64_t(max_m) * kHcHiddenSize * 2ULL);
    const auto a_ple_t2    = ap.reserve(uint64_t(max_m) * kHcHiddenSize * 2ULL);
    const auto a_ple_input = ap.reserve(uint64_t(max_m) * kHiddenSize * 2ULL);
    const auto a_x_mixed   = ap.reserve(uint64_t(max_m) * kHiddenSize * 2ULL);
    const auto a_branch    = ap.reserve(uint64_t(max_m) * kHiddenSize * 2ULL);
    const auto a_hc_inj    = ap.reserve(uint64_t(max_m) * kHcCount * sizeof(float));
    const auto a_hc_lr     = ap.reserve(uint64_t(max_m) * kHcLowRank * sizeof(float));

    const auto a_proj_qkv  = ap.reserve(uint64_t(max_m) * kGdnFusedInDim * 2ULL); // 12352 >= 9856
    const auto a_gdn_conv  = ap.reserve(uint64_t(max_m) * kGdnQkvDim * 2ULL);
    const auto a_gdn_qn    = ap.reserve(uint64_t(max_m) * kGdnKeyDim * 2ULL);
    const auto a_gdn_kn    = ap.reserve(uint64_t(max_m) * kGdnKeyDim * 2ULL);
    const auto a_gdn_vp    = ap.reserve(uint64_t(max_m) * kGdnValDim * 2ULL);
    const auto a_gdn_gf    = ap.reserve(uint64_t(max_m) * kGdnValHeads * sizeof(float));
    const auto a_gdn_bf    = ap.reserve(uint64_t(max_m) * kGdnValHeads * sizeof(float));

    const uint64_t gv_rows = uint64_t(kNumLinearAttnLayers) * max_verify_m;
    const auto a_gv_qkv    = ap.reserve(gv_rows * kGdnFusedInDim * 2ULL);
    const auto a_gv_k      = ap.reserve(gv_rows * kGdnKeyDim * 2ULL);
    const auto a_gv_v      = ap.reserve(gv_rows * kGdnValDim * 2ULL);
    const auto a_gv_g      = ap.reserve(gv_rows * kGdnValHeads * sizeof(float));
    const auto a_gv_b      = ap.reserve(gv_rows * kGdnValHeads * sizeof(float));

    const auto a_attn_mid  = ap.reserve(uint64_t(max_m) * kQsaQGateProjDim * 2ULL); // 8192 >= 4096
    const auto a_qsa_k     = ap.reserve(uint64_t(max_m) * kQsaKvProjDim * 2ULL);
    const auto a_qsa_v     = ap.reserve(uint64_t(max_m) * kQsaKvProjDim * 2ULL);
    const auto a_qsa_idx   = ap.reserve(uint64_t(max_m) * kQsaIdxProjDim * 2ULL);
    const auto a_qsa_qidx  = ap.reserve(uint64_t(max_m) * kQsaIdxQHeads * kQsaIdxHeadDim * 2ULL);
    const auto a_qsa_sel   = ap.reserve(uint64_t(max_m) * kQsaTopKBlocks * sizeof(int32_t));
    const auto a_qsa_scnt  = ap.reserve(uint64_t(max_m) * sizeof(int32_t));
    const auto a_qsa_bscr  = ap.reserve(uint64_t(max_verify_m) * max_idx_blks * sizeof(float));
    const auto a_qsa_split = ap.reserve(uint64_t(max_verify_m) * 32ULL * kQsaNumQHeads * kQsaHeadDim * sizeof(float));
    const auto a_qsa_slse  = ap.reserve(uint64_t(max_verify_m) * 32ULL * kQsaNumQHeads * 2ULL * sizeof(float));

    const auto a_cm_bpos   = ap.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));
    const auto a_cm_lrow   = ap.reserve(uint64_t(kMaxSlots) * 64ULL * sizeof(int32_t));
    const auto a_cm_grow   = ap.reserve(uint64_t(kMaxSlots) * 64ULL * sizeof(int32_t));

    const auto a_moe_rlog  = ap.reserve(uint64_t(max_m) * kMoeNumExperts * sizeof(float));
    const auto a_moe_tids  = ap.reserve(uint64_t(max_m) * kMoeTopK * sizeof(int32_t));
    const auto a_moe_twts  = ap.reserve(uint64_t(max_m) * kMoeTopK * sizeof(float));
    const auto a_moe_nact  = ap.reserve(16ULL * sizeof(uint32_t));
    const auto a_moe_aids  = ap.reserve(uint64_t(kMoeNumExperts) * sizeof(int32_t));
    const auto a_moe_offs  = ap.reserve(uint64_t(kMoeNumExperts + 1) * sizeof(int32_t));
    const auto a_moe_ridx  = ap.reserve(uint64_t(max_m) * kMoeTopK * sizeof(int32_t));
    const auto a_moe_rwts  = ap.reserve(uint64_t(max_m) * kMoeTopK * sizeof(float));
    const auto a_moe_eids  = ap.reserve(uint64_t(max_m) * kMoeTopK * sizeof(int32_t));
    const auto a_moe_ind   = ap.reserve(16ULL * 256ULL); // 16 x 256B-aligned indirect dispatch slots
    const auto a_moe_gu    = ap.reserve(uint64_t(max_m) * kMoeTopK * kMoeGateUpSize * 2ULL);
    const auto a_moe_swi   = ap.reserve(uint64_t(max_m) * kMoeTopK * kMoeInterSize * 2ULL);
    const auto a_moe_down  = ap.reserve(uint64_t(max_m) * kMoeTopK * kHiddenSize * 2ULL);
    const auto a_sh_gsc    = ap.reserve(uint64_t(max_m) * 4ULL * sizeof(float));
    const auto a_sh_gu     = ap.reserve(uint64_t(max_m) * kSharedGateUpSize * 2ULL);
    const auto a_sh_swi    = ap.reserve(uint64_t(max_m) * kSharedInterSize * 2ULL);

    const uint64_t df_rows = uint64_t(kMaxSlots) * kDFlashBlockSize; // 512
    const uint64_t df_drft = uint64_t(kMaxSlots) * kDFlashDraftTokens; // 448
    const auto a_df_taps   = ap.reserve(uint64_t(max_m) * kDFlashTapConcatDim * 2ULL);
    const auto a_df_tapsc  = ap.reserve(uint64_t(max_verify_m) * kDFlashTapConcatDim * 2ULL);
    const auto a_df_fcout  = ap.reserve(uint64_t(max_m) * kDFlashHiddenSize * 2ULL);
    const auto a_df_hnew   = ap.reserve(uint64_t(max_m) * kDFlashHiddenSize * 2ULL);
    const auto a_df_ckt    = ap.reserve(uint64_t(max_m) * 256ULL * 2ULL);
    const auto a_df_cvt    = ap.reserve(uint64_t(max_m) * 256ULL * 2ULL);
    const auto a_df_cslot  = ap.reserve(uint64_t(max_m) * sizeof(int32_t));
    const auto a_df_cpos   = ap.reserve(uint64_t(max_m) * sizeof(int32_t));
    const auto a_df_aslot  = ap.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));
    const auto a_df_alen   = ap.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));
    const auto a_df_anch   = ap.reserve(uint64_t(kMaxSlots) * sizeof(int32_t));
    const auto a_df_bids   = ap.reserve(df_rows * sizeof(int32_t));
    const auto a_df_bh     = ap.reserve(df_rows * kDFlashHiddenSize * 2ULL);
    const auto a_df_bnorm  = ap.reserve(df_rows * kDFlashHiddenSize * 2ULL);
    const auto a_df_bprep  = ap.reserve(df_rows * kDFlashHiddenSize * 2ULL);
    const auto a_df_bqkv   = ap.reserve(df_rows * 2560ULL * 2ULL);
    const auto a_df_bsub   = ap.reserve(df_rows * kDFlashHiddenSize * 2ULL);
    const auto a_df_bmgu   = ap.reserve(df_rows * (2ULL * kDFlashInterSize) * 2ULL);
    const auto a_df_bmmid  = ap.reserve(df_rows * kDFlashInterSize * 2ULL);
    const auto a_df_cdyn   = ap.reserve(df_rows * kDFlashConvProjDim * 2ULL);
    const auto a_df_chprj  = ap.reserve(df_drft * kDFlashCodebookRank * 2ULL);
    const auto a_df_t16i   = ap.reserve(df_drft * kDFlashCandidateTopK * sizeof(int32_t));
    const auto a_df_t16l   = ap.reserve(df_drft * kDFlashCandidateTopK * sizeof(float));
    const auto a_df_sscr   = ap.reserve(df_drft * kDFlashCandidateTopK * kDFlashCandidateTopK * sizeof(float));
    const auto a_df_dout   = ap.reserve(uint64_t(kMaxSlots) * 64ULL * sizeof(int32_t));
    const auto a_df_apar   = ap.reserve(uint64_t(kMaxSlots) * 8ULL * sizeof(int32_t));
    const auto a_df_atok   = ap.reserve(uint64_t(kMaxSlots) * 8ULL * sizeof(int32_t));
    const auto a_df_aprb   = ap.reserve(uint64_t(kMaxSlots) * 8ULL * sizeof(float));

    const auto a_logits    = ap.reserve(uint64_t(max_verify_m) * uint64_t(kVocabSize) * sizeof(float));
    const auto a_gr_s1i    = ap.reserve(uint64_t(max_verify_m) * 1024ULL * sizeof(int32_t));
    const auto a_gr_s1v    = ap.reserve(uint64_t(max_verify_m) * 1024ULL * sizeof(float));
    const auto a_gr_oi     = ap.reserve(uint64_t(max_verify_m) * sizeof(int32_t));
    const auto a_gr_ov     = ap.reserve(uint64_t(max_verify_m) * sizeof(float));
    const auto a_t16_oi    = ap.reserve(uint64_t(max_verify_m) * 16ULL * sizeof(int32_t));
    const auto a_t16_ov    = ap.reserve(uint64_t(max_verify_m) * 16ULL * sizeof(float));
    const auto a_lm_gumb   = ap.reserve(uint64_t(max_m) * 32ULL);

    SfBufferSlice arena_buf = alloc_buffer(ap.cursor, /*shared=*/true, "sf_scratch_arena");
    if (!arena_buf.valid()) {
        if (out_err) *out_err = "Out of memory allocating contiguous GPU scratch arena";
        return false;
    }
    scratch_.total_bytes = arena_buf.nbytes;

    scratch_.token_ids           = ArenaPlanner::bind(arena_buf, a_tok);
    scratch_.mtp_commit_h        = ArenaPlanner::bind(arena_buf, a_mtp_h);
    scratch_.next_token_ids      = ArenaPlanner::bind(arena_buf, a_next_tok);
    scratch_.row_meta            = ArenaPlanner::bind(arena_buf, a_meta);
    scratch_.slot_seq_lens       = ArenaPlanner::bind(arena_buf, a_seq_lens);
    scratch_.commit_rows         = ArenaPlanner::bind(arena_buf, a_c_rows);
    scratch_.commit_counts       = ArenaPlanner::bind(arena_buf, a_c_cnts);
    scratch_.commit_slot_ids     = ArenaPlanner::bind(arena_buf, a_c_slots);

    scratch_.ple_multipliers     = ArenaPlanner::bind(arena_buf, a_ple_mult);
    scratch_.ple_vocab_sizes     = ArenaPlanner::bind(arena_buf, a_ple_voc);
    scratch_.ple_offsets         = ArenaPlanner::bind(arena_buf, a_ple_off);

    scratch_.H_main              = ArenaPlanner::bind(arena_buf, a_H_main);
    scratch_.H_alt               = ArenaPlanner::bind(arena_buf, a_H_alt);
    scratch_.ple_tmp_8192        = ArenaPlanner::bind(arena_buf, a_ple_t1);
    scratch_.ple_tmp2_8192       = ArenaPlanner::bind(arena_buf, a_ple_t2);
    scratch_.ple_input_bf16      = ArenaPlanner::bind(arena_buf, a_ple_input);
    scratch_.x_mixed             = ArenaPlanner::bind(arena_buf, a_x_mixed);
    scratch_.branch_out          = ArenaPlanner::bind(arena_buf, a_branch);
    scratch_.hc_inj_w            = ArenaPlanner::bind(arena_buf, a_hc_inj);
    scratch_.hc_lowrank_tmp      = ArenaPlanner::bind(arena_buf, a_hc_lr);

    scratch_.proj_qkv            = ArenaPlanner::bind(arena_buf, a_proj_qkv);
    scratch_.gdn_conv_out        = ArenaPlanner::bind(arena_buf, a_gdn_conv);
    scratch_.gdn_q_norm          = ArenaPlanner::bind(arena_buf, a_gdn_qn);
    scratch_.gdn_k_norm          = ArenaPlanner::bind(arena_buf, a_gdn_kn);
    scratch_.gdn_v_prep          = ArenaPlanner::bind(arena_buf, a_gdn_vp);
    scratch_.gdn_g_f32           = ArenaPlanner::bind(arena_buf, a_gdn_gf);
    scratch_.gdn_beta_f32        = ArenaPlanner::bind(arena_buf, a_gdn_bf);

    scratch_.gdn_verify_qkv      = ArenaPlanner::bind(arena_buf, a_gv_qkv);
    scratch_.gdn_verify_k        = ArenaPlanner::bind(arena_buf, a_gv_k);
    scratch_.gdn_verify_v        = ArenaPlanner::bind(arena_buf, a_gv_v);
    scratch_.gdn_verify_g        = ArenaPlanner::bind(arena_buf, a_gv_g);
    scratch_.gdn_verify_beta     = ArenaPlanner::bind(arena_buf, a_gv_b);

    scratch_.attn_mid            = ArenaPlanner::bind(arena_buf, a_attn_mid);
    scratch_.qsa_k_tmp           = ArenaPlanner::bind(arena_buf, a_qsa_k);
    scratch_.qsa_v_tmp           = ArenaPlanner::bind(arena_buf, a_qsa_v);
    scratch_.qsa_idx_tmp         = ArenaPlanner::bind(arena_buf, a_qsa_idx);
    scratch_.qsa_q_idx           = ArenaPlanner::bind(arena_buf, a_qsa_qidx);
    scratch_.qsa_sel_blocks      = ArenaPlanner::bind(arena_buf, a_qsa_sel);
    scratch_.qsa_sel_counts      = ArenaPlanner::bind(arena_buf, a_qsa_scnt);
    scratch_.qsa_block_scores    = ArenaPlanner::bind(arena_buf, a_qsa_bscr);
    scratch_.qsa_split_kv        = ArenaPlanner::bind(arena_buf, a_qsa_split);
    scratch_.qsa_split_lse       = ArenaPlanner::bind(arena_buf, a_qsa_slse);

    scratch_.commit_base_pos     = ArenaPlanner::bind(arena_buf, a_cm_bpos);
    scratch_.commit_local_rows   = ArenaPlanner::bind(arena_buf, a_cm_lrow);
    scratch_.commit_global_rows  = ArenaPlanner::bind(arena_buf, a_cm_grow);

    scratch_.moe_router_logits   = ArenaPlanner::bind(arena_buf, a_moe_rlog);
    scratch_.moe_topk_ids        = ArenaPlanner::bind(arena_buf, a_moe_tids);
    scratch_.moe_topk_weights    = ArenaPlanner::bind(arena_buf, a_moe_twts);
    scratch_.moe_csr_num_active  = ArenaPlanner::bind(arena_buf, a_moe_nact);
    scratch_.moe_csr_active_ids  = ArenaPlanner::bind(arena_buf, a_moe_aids);
    scratch_.moe_csr_offsets     = ArenaPlanner::bind(arena_buf, a_moe_offs);
    scratch_.moe_csr_row_indices = ArenaPlanner::bind(arena_buf, a_moe_ridx);
    scratch_.moe_csr_row_weights = ArenaPlanner::bind(arena_buf, a_moe_rwts);
    scratch_.moe_csr_expert_ids  = ArenaPlanner::bind(arena_buf, a_moe_eids);
    scratch_.moe_indirect_args   = ArenaPlanner::bind(arena_buf, a_moe_ind);
    scratch_.moe_gate_up_mid     = ArenaPlanner::bind(arena_buf, a_moe_gu);
    scratch_.moe_swiglu_mid      = ArenaPlanner::bind(arena_buf, a_moe_swi);
    scratch_.moe_down_tmp        = ArenaPlanner::bind(arena_buf, a_moe_down);
    scratch_.shared_gate_scalar  = ArenaPlanner::bind(arena_buf, a_sh_gsc);
    scratch_.shared_gate_up_mid  = ArenaPlanner::bind(arena_buf, a_sh_gu);
    scratch_.shared_swiglu_mid   = ArenaPlanner::bind(arena_buf, a_sh_swi);

    scratch_.dflash_taps         = ArenaPlanner::bind(arena_buf, a_df_taps);
    scratch_.dflash_taps_compact = ArenaPlanner::bind(arena_buf, a_df_tapsc);
    scratch_.dflash_fc_out       = ArenaPlanner::bind(arena_buf, a_df_fcout);
    scratch_.dflash_h_ctx_new    = ArenaPlanner::bind(arena_buf, a_df_hnew);
    scratch_.dflash_ctx_k_tmp    = ArenaPlanner::bind(arena_buf, a_df_ckt);
    scratch_.dflash_ctx_v_tmp    = ArenaPlanner::bind(arena_buf, a_df_cvt);
    scratch_.dflash_ctx_slots    = ArenaPlanner::bind(arena_buf, a_df_cslot);
    scratch_.dflash_ctx_pos      = ArenaPlanner::bind(arena_buf, a_df_cpos);
    scratch_.dflash_act_slots    = ArenaPlanner::bind(arena_buf, a_df_aslot);
    scratch_.dflash_act_lens     = ArenaPlanner::bind(arena_buf, a_df_alen);
    scratch_.dflash_anchors      = ArenaPlanner::bind(arena_buf, a_df_anch);
    scratch_.dflash_blk_ids      = ArenaPlanner::bind(arena_buf, a_df_bids);
    scratch_.dflash_blk_h        = ArenaPlanner::bind(arena_buf, a_df_bh);
    scratch_.dflash_blk_norm     = ArenaPlanner::bind(arena_buf, a_df_bnorm);
    scratch_.dflash_blk_prep     = ArenaPlanner::bind(arena_buf, a_df_bprep);
    scratch_.dflash_blk_qkv      = ArenaPlanner::bind(arena_buf, a_df_bqkv);
    scratch_.dflash_blk_sub      = ArenaPlanner::bind(arena_buf, a_df_bsub);
    scratch_.dflash_blk_mlp_gu   = ArenaPlanner::bind(arena_buf, a_df_bmgu);
    scratch_.dflash_blk_mlp_mid  = ArenaPlanner::bind(arena_buf, a_df_bmmid);
    scratch_.dflash_conv_dyn     = ArenaPlanner::bind(arena_buf, a_df_cdyn);
    scratch_.dflash_cand_hproj   = ArenaPlanner::bind(arena_buf, a_df_chprj);
    scratch_.dflash_top16_ids    = ArenaPlanner::bind(arena_buf, a_df_t16i);
    scratch_.dflash_top16_logits = ArenaPlanner::bind(arena_buf, a_df_t16l);
    scratch_.dflash_sel_scores   = ArenaPlanner::bind(arena_buf, a_df_sscr);
    scratch_.dflash_draft_out    = ArenaPlanner::bind(arena_buf, a_df_dout);
    scratch_.dflash_alt_parents  = ArenaPlanner::bind(arena_buf, a_df_apar);
    scratch_.dflash_alt_tokens   = ArenaPlanner::bind(arena_buf, a_df_atok);
    scratch_.dflash_alt_probs    = ArenaPlanner::bind(arena_buf, a_df_aprb);

    scratch_.logits_f32          = ArenaPlanner::bind(arena_buf, a_logits);
    scratch_.greedy_Stage1_ids   = ArenaPlanner::bind(arena_buf, a_gr_s1i);
    scratch_.greedy_stage1_vals  = ArenaPlanner::bind(arena_buf, a_gr_s1v);
    scratch_.greedy_out_ids      = ArenaPlanner::bind(arena_buf, a_gr_oi);
    scratch_.greedy_out_vals     = ArenaPlanner::bind(arena_buf, a_gr_ov);
    scratch_.top16_out_ids       = ArenaPlanner::bind(arena_buf, a_t16_oi);
    scratch_.top16_out_vals      = ArenaPlanner::bind(arena_buf, a_t16_ov);
    scratch_.lm_gumbel_rows      = ArenaPlanner::bind(arena_buf, a_lm_gumb);

    // Pre-populate Layer-1 PLE int64 constant tables
    std::memcpy(scratch_.ple_multipliers.host_ptr, kPleMultipliers, sizeof(kPleMultipliers));
    std::memcpy(scratch_.ple_vocab_sizes.host_ptr, kPleVocabSizes,  sizeof(kPleVocabSizes));
    std::memcpy(scratch_.ple_offsets.host_ptr,     kPleOffsets,     sizeof(kPleOffsets));

    // Pre-initialize indirect dispatch y=1, z=1 defaults
    auto* ind = scratch_.moe_indirect_args.as<uint8_t>();
    std::memset(ind, 0, static_cast<size_t>(scratch_.moe_indirect_args.nbytes));
    for (uint32_t i = 0; i < 16u; ++i) {
        auto* g = reinterpret_cast<SfIndirectGridArgs*>(ind + i * 256u);
        g->threadgroups_per_grid[0] = 0u;
        g->threadgroups_per_grid[1] = 1u;
        g->threadgroups_per_grid[2] = 1u;
    }

    return true;
}

void SfMetalContext::mark_slot_needs_zero(int32_t slot_id) noexcept {
    const auto& lay = state_bufs_.layout;
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= lay.max_slots || static_cast<uint32_t>(slot_id) >= kMaxSlots) {
        return;
    }
    const size_t s = static_cast<size_t>(slot_id);
    slot_needs_gpu_zero_[s] = true;
    state_bufs_.dflash_ctx_len.as<int32_t>()[s] = 0;
    int32_t* pt_row = state_bufs_.page_table.as<int32_t>() + s * lay.max_pages_per_slot;
    if (lay.max_pages_per_slot > 0u) {
        pt_row[0] = -1;
    }
}

void SfMetalContext::clear_slot_zero_pending(int32_t slot_id) noexcept {
    if (slot_id >= 0 && static_cast<uint32_t>(slot_id) < kMaxSlots) {
        slot_needs_gpu_zero_[static_cast<size_t>(slot_id)] = false;
    }
}

size_t SfMetalContext::pop_pending_slot_zeros(
    const int32_t* slot_ids,
    size_t count,
    int32_t* out_slot_ids
) noexcept {
    if (!slot_ids || !out_slot_ids || count == 0u) return 0u;
    const auto& lay = state_bufs_.layout;
    size_t n = 0u;
    for (size_t i = 0; i < count; ++i) {
        const int32_t sid = slot_ids[i];
        if (sid >= 0 && static_cast<uint32_t>(sid) < lay.max_slots && static_cast<uint32_t>(sid) < kMaxSlots) {
            const size_t s = static_cast<size_t>(sid);
            if (slot_needs_gpu_zero_[s]) {
                slot_needs_gpu_zero_[s] = false;
                out_slot_ids[n++]       = sid;
            }
        }
    }
    return n;
}

void SfMetalContext::zero_slot_recurrent_state(int32_t slot_id) {
    mark_slot_needs_zero(slot_id);
}

void SfMetalContext::sync_slot_page_table(int32_t slot_id, const int32_t* page_ids, size_t num_pages) {
    const auto& lay = state_bufs_.layout;
    if (slot_id < 0 || static_cast<uint32_t>(slot_id) >= lay.max_slots) return;
    int32_t* pt_row = state_bufs_.page_table.as<int32_t>() + static_cast<size_t>(slot_id) * lay.max_pages_per_slot;
    const size_t n = std::min<size_t>(num_pages, lay.max_pages_per_slot);
    if (n > 0 && page_ids) {
        std::memcpy(pt_row, page_ids, n * sizeof(int32_t));
    }
    if (n < lay.max_pages_per_slot) {
        pt_row[n] = -1;
    }
}

id<MTLCommandBuffer> SfMetalContext::new_command_buffer() const {
    if (queue_ == nil) return nil;
    if (residency_active_ && !residency_dirty_) {
        return [queue_ commandBufferWithUnretainedReferences];
    }
    return [queue_ commandBuffer];
}

uint64_t SfMetalContext::commit_and_signal(id<MTLCommandBuffer> cb) {
    if (cb == nil) return 0ULL;
    if (residency_dirty_) {
        commit_residency(nullptr);
    }
    const uint64_t ticket = event_counter_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
    [cb encodeSignalEvent:shared_event_ value:ticket];
    [cb commit];
    return ticket;
}

bool SfMetalContext::wait_ticket(
    uint64_t ticket,
    id<MTLCommandBuffer> cb,
    double* out_gpu_ms,
    std::string* out_err
) {
    if (ticket == 0ULL || shared_event_ == nil) {
        if (out_err) *out_err = "Invalid MTLSharedEvent ticket";
        return false;
    }

    const double t0_ms = steady_now_ms();
    uint32_t spin_iters = 0u;

    while (shared_event_.signaledValue < ticket) {
        #if defined(__aarch64__)
        __builtin_arm_yield();
        #endif
        ++spin_iters;
        // Keep zero-syscall sub-microsecond wakeup for the first ~20 ms (covers 100% of
        // DFlash2 draft, MTP, cached TTFT, and decode/tree-verify passes!), then switch
        // to gentle 25 us sleeps during long multi-thousand-token prefill chunks.
        if ((spin_iters & 0x3FFFFu) == 0u) {
            // An aborted command buffer can skip its signal event.
            if (cb != nil && cb.status == MTLCommandBufferStatusError) break;
            if ((steady_now_ms() - t0_ms) > 20.0) {
                ::usleep(25);
            }
        }
    }

    const double wall_ms = steady_now_ms() - t0_ms;

    if (cb != nil) {
        // If Metal command buffer is still finalizing status on the driver thread, check status cleanly
        if (cb.status == MTLCommandBufferStatusError) {
            if (out_err) {
                *out_err = "Metal GPU CommandBuffer error: " +
                           std::string(cb.error ? cb.error.localizedDescription.UTF8String : "unknown");
            }
            return false;
        }
        if (out_gpu_ms) {
            const double gs = cb.GPUEndTime - cb.GPUStartTime;
            *out_gpu_ms = (gs > 0.0) ? (gs * 1000.0) : wall_ms;
        }
    } else if (out_gpu_ms) {
        *out_gpu_ms = wall_ms;
    }
    return true;
}

bool SfMetalContext::submit_and_wait(
    id<MTLCommandBuffer> cb,
    double* out_gpu_ms,
    std::string* out_err
) {
    @autoreleasepool {
        const double t0_ms = steady_now_ms();
        const uint64_t ticket = commit_and_signal(cb);
        double wait_ms = 0.0;
        if (!wait_ticket(ticket, cb, &wait_ms, out_err)) {
            return false;
        }
        if (out_gpu_ms) {
            const double gs = (cb != nil) ? (cb.GPUEndTime - cb.GPUStartTime) : 0.0;
            *out_gpu_ms = (gs > 0.0) ? (gs * 1000.0) : (steady_now_ms() - t0_ms);
        }
        return true;
    }
}

bool SfMetalContext::encode_cow_kv_page_copies(
    id<MTLCommandBuffer> cb,
    const std::vector<std::pair<int32_t, int32_t>>& src_dst_pages
) {
    if (cb == nil || src_dst_pages.empty()) return true;
    const auto& lay = state_bufs_.layout;
    const uint64_t k_page_stride   = uint64_t(lay.qsa_layers) * kKvPageTokens * kQsaNumKvHeads * kQsaHeadDim * 2ULL;
    const uint64_t raw_page_stride = uint64_t(lay.qsa_layers) * kKvPageTokens * kQsaIdxHeadDim * 2ULL;
    const uint64_t blk_page_stride = uint64_t(lay.qsa_layers) * kIdxBlocksPerPage * kQsaIdxHeadDim * 2ULL;

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return false;

    for (const auto& [src_pid, dst_pid] : src_dst_pages) {
        if (src_pid < 0 || dst_pid < 0 || src_pid == dst_pid) continue;
        if (static_cast<uint32_t>(src_pid) >= lay.total_kv_pages ||
            static_cast<uint32_t>(dst_pid) >= lay.total_kv_pages) {
            [blit endEncoding];
            return false;
        }
        [blit copyFromBuffer:state_bufs_.qsa_k.buffer
                sourceOffset:static_cast<NSUInteger>(state_bufs_.qsa_k.offset + uint64_t(src_pid) * k_page_stride)
                    toBuffer:state_bufs_.qsa_k.buffer
           destinationOffset:static_cast<NSUInteger>(state_bufs_.qsa_k.offset + uint64_t(dst_pid) * k_page_stride)
                        size:static_cast<NSUInteger>(k_page_stride)];

        [blit copyFromBuffer:state_bufs_.qsa_v.buffer
                sourceOffset:static_cast<NSUInteger>(state_bufs_.qsa_v.offset + uint64_t(src_pid) * k_page_stride)
                    toBuffer:state_bufs_.qsa_v.buffer
           destinationOffset:static_cast<NSUInteger>(state_bufs_.qsa_v.offset + uint64_t(dst_pid) * k_page_stride)
                        size:static_cast<NSUInteger>(k_page_stride)];

        [blit copyFromBuffer:state_bufs_.qsa_idx_raw.buffer
                sourceOffset:static_cast<NSUInteger>(state_bufs_.qsa_idx_raw.offset + uint64_t(src_pid) * raw_page_stride)
                    toBuffer:state_bufs_.qsa_idx_raw.buffer
           destinationOffset:static_cast<NSUInteger>(state_bufs_.qsa_idx_raw.offset + uint64_t(dst_pid) * raw_page_stride)
                        size:static_cast<NSUInteger>(raw_page_stride)];

        [blit copyFromBuffer:state_bufs_.qsa_idx_blk.buffer
                sourceOffset:static_cast<NSUInteger>(state_bufs_.qsa_idx_blk.offset + uint64_t(src_pid) * blk_page_stride)
                    toBuffer:state_bufs_.qsa_idx_blk.buffer
           destinationOffset:static_cast<NSUInteger>(state_bufs_.qsa_idx_blk.offset + uint64_t(dst_pid) * blk_page_stride)
                        size:static_cast<NSUInteger>(blk_page_stride)];
    }
    [blit endEncoding];
    return true;
}

bool SfMetalContext::encode_pending_slot_zeros(
    id<MTLCommandBuffer> cb,
    const int32_t* slot_ids,
    size_t count
) {
    if (cb == nil || !slot_ids || count == 0u) return true;
    const auto& lay = state_bufs_.layout;
    bool any_pending = false;
    for (size_t i = 0; i < count; ++i) {
        const int32_t sid = slot_ids[i];
        if (sid >= 0 && static_cast<uint32_t>(sid) < lay.max_slots &&
            static_cast<uint32_t>(sid) < kMaxSlots && slot_needs_gpu_zero_[static_cast<size_t>(sid)]) {
            any_pending = true;
            break;
        }
    }
    if (!any_pending) return true;

    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    if (blit == nil) return false;

    const uint64_t gdn_s_stride = lay.gdn_state_f32_bytes_per_slot();
    const uint64_t gdn_c_stride = lay.gdn_conv_bytes_per_slot();
    const uint64_t ple_c_stride = lay.ple_conv_bytes_per_slot();

    for (size_t i = 0; i < count; ++i) {
        const int32_t sid = slot_ids[i];
        if (sid < 0 || static_cast<uint32_t>(sid) >= lay.max_slots || static_cast<uint32_t>(sid) >= kMaxSlots) {
            continue;
        }
        const size_t s = static_cast<size_t>(sid);
        if (!slot_needs_gpu_zero_[s]) continue;
        slot_needs_gpu_zero_[s] = false;

        [blit fillBuffer:state_bufs_.gdn_state.buffer
                   range:NSMakeRange(static_cast<NSUInteger>(state_bufs_.gdn_state.offset + s * gdn_s_stride),
                                     static_cast<NSUInteger>(gdn_s_stride))
                   value:0];
        [blit fillBuffer:state_bufs_.gdn_conv.buffer
                   range:NSMakeRange(static_cast<NSUInteger>(state_bufs_.gdn_conv.offset + s * gdn_c_stride),
                                     static_cast<NSUInteger>(gdn_c_stride))
                   value:0];
        [blit fillBuffer:state_bufs_.ple_conv.buffer
                   range:NSMakeRange(static_cast<NSUInteger>(state_bufs_.ple_conv.offset + s * ple_c_stride),
                                     static_cast<NSUInteger>(ple_c_stride))
                   value:0];
    }

    [blit endEncoding];
    return true;
}

} // namespace sf
