// ============================================================================
// tests/verify/compile_kernels.mm — Independent verifier harness (repo-model).
//
// For every kernels/sf_*.metal file:
//   1. Inline `#include "sf_common.h"` textually (no xcrun metal on this host).
//   2. Compile with [MTLDevice newLibraryWithSource:] at MTLLanguageVersion4_1.
//   3. List every compiled [[kernel]] function name, and build a compute
//      pipeline for each to catch link-time failures (e.g. too much tgmem).
//   4. Check the list against the kernel names promised in coordinator briefs.
//
// Build: clang++ -std=c++20 -O2 -fobjc-arc tests/verify/compile_kernels.mm \
//          -framework Metal -framework Foundation -o /tmp/sf_verify/compile_kernels
// Run:   /tmp/sf_verify/compile_kernels .
// ============================================================================
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static std::string slurp(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::string inline_common(const std::string& src, const std::string& common) {
    std::string out;
    std::istringstream is(src);
    std::string line;
    bool done = false;
    while (std::getline(is, line)) {
        if (!done && line.find("#include") != std::string::npos &&
            line.find("\"sf_common.h\"") != std::string::npos &&
            line.find("//") != 0) {
            out += common;
            out += "\n";
            done = true;
        } else {
            out += line;
            out += "\n";
        }
    }
    return out;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string root = argc > 1 ? argv[1] : ".";
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "no Metal device\n");
            return 2;
        }
        std::printf("device: %s\n", [[dev name] UTF8String]);
        const std::string common = slurp(root + "/kernels/sf_common.h");

        // Promised kernels from coordinator briefs #11 (kernels-seq) and #15 (ds41-scout).
        const std::map<std::string, std::vector<std::string>> promised = {
            {"sf_qmm.metal", {"sf_qmm_rowmajor_gemv", "sf_qmm_g15d_regdirect", "sf_qmm_tiled_prefill",
                              "sf_embed_lookup_4stream", "sf_lm_head_logits", "sf_lm_head_greedy_topk"}},
            {"sf_hc_ple.metal", {"sf_hc_mix_and_inject", "sf_hc_inject_add", "sf_ple_gather",
                                 "sf_ple_gate_norm", "sf_ple_dilated_conv_add", "sf_ple_commit"}},
            {"sf_moe.metal", {"sf_moe_router_csr", "sf_moe_experts_up_swiglu", "sf_moe_experts_down_accum",
                              "sf_moe_shared_expert"}},
            {"sf_gdn.metal", {"sf_gdn_verify_step", "sf_gdn_commit", "sf_gdn_prefill_chunk"}},
            {"sf_qsa_attn.metal", {"sf_qsa_prep_kv_idx", "sf_qsa_select_blocks", "sf_qsa_attn_decode_tree",
                                   "sf_qsa_attn_prefill"}},
            {"sf_dflash2_head.metal", {"sf_mtp_input_fuse", "sf_dflash_ctx_write", "sf_dflash_rmsnorm",
                                       "sf_dflash_dyn_conv_prepare", "sf_dflash_dyn_conv_finish",
                                       "sf_dflash_attn_block8", "sf_dflash_swiglu",
                                       "sf_dflash_candidate_select"}},
        };

        int failures = 0;
        for (const auto& [file, want] : promised) {
            const std::string path = root + "/kernels/" + file;
            std::ifstream probe(path);
            if (!probe) {
                std::printf("\n== %s: MISSING FILE\n", file.c_str());
                ++failures;
                continue;
            }
            const std::string src = inline_common(slurp(path), common);
            MTLCompileOptions* opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_1;
            opts.mathMode = MTLMathModeFast;
            NSError* err = nil;
            const auto t0 = [NSDate date];
            id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                                   options:opts
                                                     error:&err];
            const double ms = -[t0 timeIntervalSinceNow] * 1000.0;
            if (!lib) {
                std::printf("\n== %s: COMPILE FAILED (%.0f ms)\n%s\n", file.c_str(), ms,
                            err ? [[err localizedDescription] UTF8String] : "?");
                ++failures;
                continue;
            }
            std::set<std::string> have;
            for (NSString* n in [lib functionNames]) have.insert([n UTF8String]);
            std::printf("\n== %s: compiled OK in %.0f ms, %zu functions%s\n", file.c_str(), ms, have.size(),
                        (err ? " (with warnings)" : ""));
            int pso_fail = 0;
            for (const auto& fn : have) {
                id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:fn.c_str()]];
                NSError* perr = nil;
                id<MTLComputePipelineState> pso = nil;
                if (f && f.functionType == MTLFunctionTypeKernel) {
                    pso = [dev newComputePipelineStateWithFunction:f error:&perr];
                }
                if (f && f.functionType == MTLFunctionTypeKernel && !pso) {
                    // Function-constant-specialized kernels legitimately fail without constants.
                    std::printf("   [PSO-FAIL] %s: %s\n", fn.c_str(),
                                perr ? [[perr localizedDescription] UTF8String] : "?");
                    ++pso_fail;
                } else {
                    std::printf("   %-44s tg_max=%4lu  tgmem=%5lu\n", fn.c_str(),
                                pso ? (unsigned long)pso.maxTotalThreadsPerThreadgroup : 0ul,
                                pso ? (unsigned long)pso.staticThreadgroupMemoryLength : 0ul);
                }
            }
            for (const auto& w : want) {
                // Accept exact name or a name with a type/variant suffix (e.g. _q4, _bf16).
                bool found = have.count(w) > 0;
                if (!found) {
                    for (const auto& h : have) {
                        if (h.rfind(w + "_", 0) == 0) { found = true; break; }
                    }
                }
                if (!found) {
                    std::printf("   [MISSING PROMISED] %s\n", w.c_str());
                    ++failures;
                }
            }
            failures += pso_fail;
        }
        std::printf("\nRESULT: %s (%d issue(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 1;
    }
}
