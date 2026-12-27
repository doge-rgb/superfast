# ============================================================================
# superfast
#
# Zero-Framework Raw Metal 4 + Objective-C++20 Inference Engine (`libsuperfast.dylib`)
# and Zero-Dependency Rust HTTP/SSE Server (`superfast-serve`) on Apple M3 Ultra.
#
# Metal shaders are compiled at runtime via newLibraryWithSource and cached
# in an MTLBinaryArchive. No standalone Metal compiler is required.
# ============================================================================

CXX          := clang++
DEPFLAGS      = -MMD -MP -MT $@ -MF $@.d
WARNFLAGS     = -Wall -Wextra -Werror -Wno-unused-parameter
CXXFLAGS      = -std=c++20 -O3 -mcpu=apple-m3 $(WARNFLAGS) -I. -Iinclude -Ikernels $(DEPFLAGS)
OBJCXXFLAGS   = $(CXXFLAGS) -fobjc-arc
FRAMEWORKS    = -framework Metal -framework Foundation -framework Accelerate

BUILD        := build
BIN          := bin
SHLIB        := $(BUILD)/libsuperfast.dylib
SERVE_BIN    := $(BIN)/superfast-serve
CLI_BIN      := $(BIN)/sf-bench
Q4_PACK      ?= models/qwen4-unbound-4bit-dflash2.sfpack
BF16_PACK    ?= models/qwen4-openuncensored-bf16-dflash2.sfpack
ENGINE_TESTS := $(BUILD)/test_engine_e2e $(BUILD)/test_radix_sampling
KERNEL_TESTS := $(BUILD)/test_kernels_dense_moe $(BUILD)/test_kernels_seq

OBJCXX_SRCS  := $(wildcard src/*.mm pack/*.mm)
CPP_SRCS     := $(wildcard src/*.cpp pack/*.cpp)
OBJCXX_OBJS  := $(patsubst %.mm,$(BUILD)/obj/%.o,$(OBJCXX_SRCS))
CPP_OBJS     := $(patsubst %.cpp,$(BUILD)/obj/%.o,$(CPP_SRCS))
ALL_OBJS     := $(OBJCXX_OBJS) $(CPP_OBJS)
METAL_SRCS   := $(wildcard kernels/*.metal)

.PHONY: all clean check-headers lib front cli test test-kernels

all: check-headers lib front

$(BUILD) $(BIN):
	@mkdir -p $@

# Syntax & contract verification for shared C11 / C++20 headers
check-headers: | $(BUILD)
	$(CXX) -std=c++20 -O2 $(WARNFLAGS) -Iinclude -Ikernels -fsyntax-only -x c++-header \
		include/sf_abi.h \
		include/sf_config.h \
		include/sf_pack.h \
		include/sf_spec.hpp \
		include/sf_state.hpp \
		kernels/sf_common.h
	clang -std=c11 -O2 $(WARNFLAGS) -Iinclude -fsyntax-only -x c-header include/sf_abi.h

$(BUILD)/obj/%.o: %.mm $(METAL_SRCS) | $(BUILD)
	@mkdir -p $(@D)
	$(CXX) $(OBJCXXFLAGS) -fPIC -c $< -o $@

$(BUILD)/obj/%.o: %.cpp | $(BUILD)
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

lib: $(SHLIB)

$(SHLIB): $(ALL_OBJS) | $(BUILD)
	@if [ -n "$(strip $(ALL_OBJS))" ]; then \
		$(CXX) $(OBJCXXFLAGS) -dynamiclib $(ALL_OBJS) $(FRAMEWORKS) -install_name @rpath/libsuperfast.dylib -o $@; \
	else \
		echo "[Makefile] No src/*.mm or pack/*.mm implementation files yet (Phase 1 skeleton ready)."; \
	fi

# Replace the executable atomically so a running macOS server keeps its signed inode.
front: | $(BIN)
	@if [ -f front/Cargo.toml ]; then \
		cargo build --release --manifest-path front/Cargo.toml && \
		cp front/target/release/superfast-serve $(SERVE_BIN).tmp.$$$$ && \
		mv -f $(SERVE_BIN).tmp.$$$$ $(SERVE_BIN); \
	else \
		echo "[Makefile] front/Cargo.toml not created yet (Phase 1 skeleton ready)."; \
	fi

cli: $(CLI_BIN)

$(CLI_BIN): bench/sf_direct_bench.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(ENGINE_TESTS): $(BUILD)/%: tests/%.cpp $(SHLIB) | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -L$(BUILD) -lsuperfast -Wl,-rpath,@executable_path -o $@

$(BUILD)/test_spec: tests/test_spec.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(KERNEL_TESTS): $(BUILD)/%: tests/%.mm | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< -framework Metal -framework Foundation -o $@

# Each recipe runs its GPU workloads sequentially, including under make -j.
test: $(BUILD)/test_spec $(ENGINE_TESTS)
	$(BUILD)/test_spec
	$(BUILD)/test_radix_sampling $(Q4_PACK)
	$(BUILD)/test_engine_e2e $(Q4_PACK)
	$(BUILD)/test_radix_sampling $(BF16_PACK) --full-context
	$(BUILD)/test_engine_e2e $(BF16_PACK) --smoke --full-context

test-kernels: $(KERNEL_TESTS)
	$(BUILD)/test_kernels_dense_moe
	$(BUILD)/test_kernels_seq

clean:
	rm -rf $(BUILD) $(BIN)

-include $(ALL_OBJS:.o=.o.d)
-include $(BUILD)/test_verify.d $(BUILD)/test_ll12.d $(CLI_BIN).d $(BUILD)/test_spec.d $(addsuffix .d,$(ENGINE_TESTS) $(KERNEL_TESTS))

.PHONY: test-verify test-ll12
$(BUILD)/test_verify $(BUILD)/test_ll12: $(BUILD)/%: tests/%.mm $(SHLIB) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< -L$(BUILD) -lsuperfast -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test-verify: $(BUILD)/test_verify
	$< $(Q4_PACK)
	$< $(BF16_PACK) --full-context

test-ll12: $(BUILD)/test_ll12
	$< $(BF16_PACK)
