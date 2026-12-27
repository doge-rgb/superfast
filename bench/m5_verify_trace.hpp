#pragma once
// Single-slot Story diagnostic only. Snapshot the anchor (row zero) after
// attention and MoE, without changing the forward kernels or splitting a CB.
#include "src/sf_runtime.h"
#include <bit>
#include <stdexcept>

namespace sf::probe {
struct VerifyTrace {
    id<MTLComputeCommandEncoder> enc;
    const SfScratchArena& sc;
    int rows;
    enum Kind { BF, F32, ID };
    struct Record { int layer; const char* name; Kind kind; size_t count, offset; };
    std::vector<Record> records;
    size_t cursor = 0;
    id<MTLComputePipelineState> copy = nil;

    VerifyTrace(id<MTLComputeCommandEncoder> e, const SfScratchArena& s, int m, int pos)
        : enc(e), sc(s), rows(m) {
        if (!std::getenv("SF_VERIFY_TRACE") || pos != 42 || rows > 12) return;
        // The diagnostic only observes the first anchor. The LM head can use
        // the front of the logit slab, so reserve its last 16 MiB for snapshots.
        if (sc.logits_f32.nbytes < (16u << 20) + size_t(rows) * kVocabSize * sizeof(float))
            throw std::runtime_error("insufficient trace space");
        cursor = sc.logits_f32.nbytes - (16u << 20);
        static id<MTLComputePipelineState> pso = [] (id<MTLDevice> dev) {
            NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                             "kernel void grab(device const uint* a [[buffer(0)]], device uint* b [[buffer(1)]],"
                             "uint i [[thread_position_in_grid]]) { b[i] = a[i]; }";
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
            if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
            auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"grab"] error:&err];
            if (!p) throw std::runtime_error(err.localizedDescription.UTF8String);
            return p;
        }(e.device);
        copy = pso;
    }

    void grab(int l, const char* name, const SfBufferSlice& src, size_t n, Kind type = BF, size_t at = 0) {
        const size_t bytes = n * (type == BF ? 2 : 4);
        if (at + bytes > src.nbytes || cursor + bytes > sc.logits_f32.nbytes)
            throw std::runtime_error("verify trace overflow");
        [enc setComputePipelineState:copy];
        [enc setBuffer:src.buffer offset:src.offset + at atIndex:0];
        [enc setBuffer:sc.logits_f32.buffer offset:sc.logits_f32.offset + cursor atIndex:1];
        [enc dispatchThreads:MTLSizeMake(bytes / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        records.push_back({l, name, type, n, cursor});
        cursor += (bytes + 255) & ~size_t(255);
    }

    void stage(int l, int ord, bool attention, const SfBufferSlice& inj) {
        if (!copy) return;
        grab(l, attention ? "a_norm" : "m_norm", sc.H_alt, 8192);
        grab(l, attention ? "a_low" : "m_low", sc.hc_lowrank_tmp, 256);
        grab(l, attention ? "a_inj" : "m_inj", inj, 4, F32);
        grab(l, attention ? "a_x" : "m_x", sc.x_mixed, 2048);
        if (attention && ord >= 0) {
            const size_t index = size_t(ord) * sc.max_verify_m;
            auto gdn = [&](const char* label, const SfBufferSlice& single, const SfBufferSlice& multi,
                           size_t n, Kind kind = BF) {
                grab(l, label, rows == 1 ? single : multi, n, kind,
                     rows == 1 ? 0 : index * n * (kind == BF ? 2 : 4));
            };
            gdn("qkvzba", sc.proj_qkv, sc.gdn_verify_qkv, kGdnFusedInDim);
            grab(l, "q", sc.gdn_q_norm, kGdnKeyDim);
            gdn("k", sc.gdn_k_norm, sc.gdn_verify_k, kGdnKeyDim);
            gdn("v", sc.gdn_v_prep, sc.gdn_verify_v, kGdnValDim);
            gdn("g", sc.gdn_g_f32, sc.gdn_verify_g, kGdnValHeads, F32);
            gdn("beta", sc.gdn_beta_f32, sc.gdn_verify_beta, kGdnValHeads, F32);
            grab(l, "mid", sc.attn_mid, kGdnValDim);
        } else if (!attention) {
            grab(l, "router", sc.moe_router_logits, 256, F32);
            grab(l, "ids", sc.moe_topk_ids, 8, ID);
            grab(l, "weight", sc.moe_topk_weights, 8, F32);
        }
        grab(l, attention ? "a_out" : "m_out", sc.branch_out, 2048);
    }

    void report() {
        if (!copy) return;
        static std::vector<uint8_t> base;
        static int run = 0;
        ++run;
        const auto* current = sc.logits_f32.as<uint8_t>();
        const size_t start = records.front().offset;
        if (run == 1) base.assign(current + start, current + cursor);
        for (auto rec : records) {
            auto get = [&](const uint8_t* p, size_t i) -> double {
                if (rec.kind == ID) return reinterpret_cast<const int32_t*>(p)[i];
                if (rec.kind == F32) return reinterpret_cast<const float*>(p)[i];
                return std::bit_cast<float>(uint32_t(reinterpret_cast<const uint16_t*>(p)[i]) << 16);
            };
            size_t diff = 0;
            double max_abs = 0, ss = 0, denom = 0;
            for (size_t i = 0; i < rec.count; ++i) {
                const double x = get(current + rec.offset, i);
                const double y = get(base.data() + rec.offset - start, i);
                diff += x != y;
                max_abs = std::max(max_abs, std::abs(x-y));
                ss += (x-y)*(x-y);
                denom += y*y;
            }
            std::fprintf(stderr, "{\"run\":%d,\"M\":%d,\"layer\":%d,\"name\":\"%s\",\"diff\":%zu,\"max\":%.8g,\"rel\":%.8g",
                         run, rows, rec.layer, rec.name, diff, max_abs, std::sqrt(ss / std::max(denom, 1e-24)));
            if (rec.kind == ID) {
                std::fprintf(stderr, ",\"ids\":[");
                for (size_t i=0;i<rec.count;++i) std::fprintf(stderr, "%s%d",i?",":"",int(get(current+rec.offset,i)));
                std::fprintf(stderr, "]");
            }
            std::fprintf(stderr, "}\n");
        }
    }
};
} // namespace sf::probe
