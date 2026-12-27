#pragma once
#import <Metal/Metal.h>
#include <cstdio>
#include <string>

namespace sf {
// Matrix fragment ownership is implementation-defined. The fast paths below
// depend on both the BF16 input layout and the FP32 accumulator layout.
inline bool check_device_layout(id<MTLDevice> dev, std::string* err, bool verbose = false) {
    auto fail = [&](std::string why) { if (err) *err = "Metal layout probe: " + why; return false; };
    if (!dev || !dev.hasUnifiedMemory || ![dev supportsFamily:MTLGPUFamilyApple9])
        return fail("requires unified memory and Apple GPU family 9 or newer");
    const char* code = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void sf_probe(device const bfloat* a [[buffer(0)]],
                     device float* result [[buffer(1)]],
                     uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_matrix<bfloat,8,8> x, t;
    simdgroup_load(x, a, 8);
    simdgroup_load(t, a, 8, ulong2(0), true);
    auto z = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_multiply_accumulate(z, x, x, z);
    for (uint i = 0; i < 2; ++i) {
        result[6*lane+i] = float(x.thread_elements()[i]);
        result[6*lane+2+i] = float(t.thread_elements()[i]);
        result[6*lane+4+i] = z.thread_elements()[i];
    }
}
)MSL";
    MTLCompileOptions *o = [MTLCompileOptions new];
    o.languageVersion = MTLLanguageVersion4_1;
    o.mathMode = MTLMathModeFast;
    NSError* e = nil;
    auto lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:code] options:o error:&e];
    if (!lib) return fail(e.localizedDescription.UTF8String);
    auto p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"sf_probe"] error:&e];
    if (!p) return fail(e.localizedDescription.UTF8String);
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32)
        return fail("unsupported SIMD width");
    uint16_t a[64];
    for (unsigned i=0;i<64;++i) a[i] = __builtin_bit_cast(uint32_t, float(i)) >> 16;
    auto in = [dev newBufferWithBytes:a length:sizeof(a) options:MTLResourceStorageModeShared];
    auto out = [dev newBufferWithLength:192*sizeof(float) options:MTLResourceStorageModeShared];
    auto queue = [dev newCommandQueue];
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:p];
    [enc setBuffer:in offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return fail("command failed");
    const float* r = static_cast<const float*>(out.contents);
    for (unsigned l=0;l<32;++l) {
        unsigned y = ((l>>4)<<2)|((l>>1)&3);
        unsigned x = (((l>>3)&1)<<2)|((l&1)<<1);
        for (unsigned j=0;j<2;++j) {
            unsigned dot=0;
            for (unsigned k=0;k<8;++k) dot += (y*8+k)*(k*8+x+j);
            if (r[6*l+j]!=y*8+x+j || r[6*l+2+j]!=(x+j)*8+y || r[6*l+4+j]!=dot)
                return fail("incompatible BF16 or FP32 fragment at lane "+std::to_string(l));
        }
    }
    if (verbose) std::printf("PASS %s: 32/32 lanes load, transpose, FP32 MMA; SIMD=%lu maxTG=%lu deviceTG=%lu smem=%lu maxBuffer=%lu workingSet=%llu\n",
        dev.name.UTF8String, p.threadExecutionWidth, p.maxTotalThreadsPerThreadgroup,
        dev.maxThreadsPerThreadgroup.width, dev.maxThreadgroupMemoryLength, dev.maxBufferLength,
        dev.recommendedMaxWorkingSetSize);
    return true;
}
}
