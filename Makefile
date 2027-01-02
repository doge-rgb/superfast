# ============================================================================
# superfast
#
# Zero-Framework Raw Metal 4 + Objective-C++20 Inference Engine (`libsuperfast.dylib`)
# and Zero-Dependency Rust HTTP/SSE Server (`superfast-serve`) on Apple Silicon.
#
# Metal shaders are compiled at runtime via newLibraryWithSource and cached
# in an MTLBinaryArchive. No standalone Metal compiler is required.
# ============================================================================

CXX          := clang++
CPU          ?= native
export CPU
BACKEND      ?= direct
ifeq ($(BACKEND),direct)
BUILD        := build
BIN          := bin
CARGO_OUT    := front/target
BACKEND_CPPFLAGS := -DSF_DEFAULT_BACKEND=1
else ifeq ($(BACKEND),metal)
BUILD        := build/metal-ref
BIN          := bin/metal-ref
CARGO_OUT    := $(BUILD)/cargo
BACKEND_CPPFLAGS := -DSF_DEFAULT_BACKEND=2
else
$(error Unsupported BACKEND='$(BACKEND)'; expected 'direct' or 'metal')
endif

DEPFLAGS      = -MMD -MP -MT $@ -MF $@.d
WARNFLAGS     = -Wall -Wextra -Werror -Wno-unused-parameter
CXXFLAGS      = -std=c++20 -O3 -mcpu=$(CPU) $(BACKEND_CPPFLAGS) $(WARNFLAGS) -I. -Iinclude -Ikernels $(DEPFLAGS)
OBJCXXFLAGS   = $(CXXFLAGS) -fobjc-arc
FRAMEWORKS    = -framework Metal -framework Foundation -framework Accelerate

SHLIB        := $(BUILD)/libsuperfast.dylib
SERVE_BIN    := $(BIN)/superfast-serve
CLI_BIN      := $(BIN)/sf-bench
Q4_PACK      ?= models/qwen4-unbound-4bit-dflash2.sfpack
BF16_PACK    ?= models/qwen4-openuncensored-bf16-dflash2.sfpack
ENGINE_TESTS := $(BUILD)/test_engine_e2e $(BUILD)/test_radix_sampling $(BUILD)/test_m5_tokens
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
	$(CXX) -std=c++20 -O2 $(BACKEND_CPPFLAGS) $(WARNFLAGS) -Iinclude -Ikernels -fsyntax-only -x c++-header \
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

# Preserve the signed inode of the dylib mapped by any running server.
$(SHLIB): $(ALL_OBJS) | $(BUILD)
	@if [ -n "$(strip $(ALL_OBJS))" ]; then \
		$(CXX) $(OBJCXXFLAGS) -dynamiclib $(ALL_OBJS) $(FRAMEWORKS) -install_name @rpath/libsuperfast.dylib -o $@.tmp.$$$$ && \
		mv -f $@.tmp.$$$$ $@; \
	else \
		echo "[Makefile] No src/*.mm or pack/*.mm implementation files yet (Phase 1 skeleton ready)."; \
	fi

# Replace the executable atomically so a running macOS server keeps its signed inode.
front: | $(BIN)
	@if [ -f front/Cargo.toml ]; then \
		cargo build --release --locked --manifest-path front/Cargo.toml --target-dir $(CARGO_OUT) && \
		cp $(CARGO_OUT)/release/superfast-serve $(SERVE_BIN).tmp.$$$$ && \
		mv -f $(SERVE_BIN).tmp.$$$$ $(SERVE_BIN); \
	else \
		echo "[Makefile] front/Cargo.toml not created yet (Phase 1 skeleton ready)."; \
	fi

cli: $(CLI_BIN)

$(CLI_BIN): bench/sf_direct_bench.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

$(ENGINE_TESTS) $(BUILD)/test_packed: $(BUILD)/%: tests/%.cpp $(SHLIB) | $(BUILD)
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
	$(BUILD)/test_engine_e2e $(BF16_PACK) --smoke

test-kernels: $(KERNEL_TESTS)
	$(BUILD)/test_kernels_dense_moe
	$(BUILD)/test_kernels_seq

clean:
	rm -rf $(BUILD) $(BIN)

-include $(ALL_OBJS:.o=.o.d)
-include $(BUILD)/test_verify.d $(CLI_BIN).d $(BUILD)/test_spec.d $(addsuffix .d,$(ENGINE_TESTS) $(KERNEL_TESTS))

.PHONY: test-verify
$(BUILD)/test_verify $(BUILD)/test_backend: $(BUILD)/%: tests/%.mm $(SHLIB) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< -L$(BUILD) -lsuperfast -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

test-verify: $(BUILD)/test_verify
	$< $(Q4_PACK)
	$< $(BF16_PACK)

$(BUILD)/test_device_layout: tests/test_device_layout.mm src/sf_device_layout.h | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< $(FRAMEWORKS) -o $@

$(BUILD)/test_kv_admission: tests/test_kv_admission.cpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $< -o $@

$(BUILD)/test_ple_host: tests/test_ple_host.mm $(BUILD)/obj/src/sf_ple_host.o | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< $(BUILD)/obj/src/sf_ple_host.o $(FRAMEWORKS) -o $@

$(BUILD)/m5_ple_probe: bench/m5_ple_probe.mm $(BUILD)/obj/src/sf_ple_host.o | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< $(BUILD)/obj/src/sf_ple_host.o $(FRAMEWORKS) -o $@

$(BUILD)/m5_prefill_probe: bench/m5_prefill_probe.mm $(filter-out $(BUILD)/obj/src/sf_runtime.o,$(ALL_OBJS)) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< $(filter-out $(BUILD)/obj/src/sf_runtime.o,$(ALL_OBJS)) $(FRAMEWORKS) -o $@

# Keep the diagnostic readout out of the service and its benchmark timings.
$(BUILD)/m5_margin_runtime.o: src/sf_runtime.mm $(METAL_SRCS) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) -DSF_VERIFY_PROBE -fPIC -c $< -o $@

$(BUILD)/m5_greedy_probe: bench/m5_greedy_probe.cpp $(BUILD)/m5_margin_runtime.o $(filter-out $(BUILD)/obj/src/sf_runtime.o,$(ALL_OBJS)) | $(BUILD)
	$(CXX) $(CXXFLAGS) -DSF_VERIFY_PROBE $< $(BUILD)/m5_margin_runtime.o $(filter-out $(BUILD)/obj/src/sf_runtime.o,$(ALL_OBJS)) $(FRAMEWORKS) -o $@

-include $(BUILD)/m5_ple_probe.d $(BUILD)/m5_prefill_probe.d $(BUILD)/m5_greedy_probe.d $(BUILD)/m5_margin_runtime.o.d

$(BUILD)/test_ll12_storage $(BUILD)/test_q8_m5: $(BUILD)/%: tests/%.mm $(filter-out $(BUILD)/obj/src/sf_runtime.o,$(ALL_OBJS)) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< $(filter-out $(BUILD)/obj/src/sf_runtime.o,$(ALL_OBJS)) $(FRAMEWORKS) -o $@

.PHONY: test-m5
test-m5: $(addprefix $(BUILD)/test_,backend device_layout ple_host ll12_storage kv_admission q8_m5)
	python3 -B tests/test_m5_launcher.py
	python3 -B tests/test_q8_pack.py
	$(BUILD)/test_backend
	$(BUILD)/test_device_layout
	$(BUILD)/test_ple_host
	$(BUILD)/test_kv_admission
	$(BUILD)/test_ll12_storage
	$(BUILD)/test_q8_m5

-include $(addprefix $(BUILD)/test_,backend.d device_layout.d ple_host.d ll12_storage.d kv_admission.d q8_m5.d)

M5_TARGET ?= models/qwen4-bf16-ll12.sfpack
M5_DRAFT  ?= models/qwen4-dflash2-bf16.sfpack
M5_SOURCE ?= $(HOME)/llm/models/Qwen4-35B-A3B-Uncensored
.PHONY: test-m5-story
test-m5-story: $(BUILD)/m5_greedy_probe
	$< "$(M5_TARGET)" "$(M5_DRAFT)" "$(M5_SOURCE)/tiktoken.model" --check

.PHONY: test-m5-tokens
test-m5-tokens: $(BUILD)/test_m5_tokens
	SF_TOKENIZER_PATH="$(M5_SOURCE)/tiktoken.model" $< "$(M5_TARGET)" "$(M5_DRAFT)"

M5_Q8_TARGET ?= models/qwen4-atomicchat-8bit.sfpack
M5_Q8_SOURCE ?= $(M5_SOURCE)-MLX-AD-8bit
.PHONY: test-m5-q8-tokens
test-m5-q8-tokens: $(BUILD)/test_m5_tokens
	SF_TOKENIZER_PATH="$(M5_Q8_SOURCE)/tokenizer.json" $< "$(M5_Q8_TARGET)" "$(M5_DRAFT)" --q8

ifeq ($(BACKEND),direct)
$(BUILD)/test_packed_faults: tests/test_packed.cpp $(filter-out $(BUILD)/obj/src/sf_engine.o,$(ALL_OBJS)) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) -DSF_TEST_PACKED_FAULTS -x objective-c++ $< -x none \
		$(filter-out $(BUILD)/obj/src/sf_engine.o,$(ALL_OBJS)) $(FRAMEWORKS) -o $@

.PHONY: test-m5-packed
test-m5-packed: $(BUILD)/test_packed $(BUILD)/test_packed_faults
	$< "$(M5_Q8_TARGET)" "$(M5_DRAFT)" "$(M5_Q8_SOURCE)/tokenizer.json"
	SF_PLE_ROOT="$(M5_SOURCE)" $< "$(M5_TARGET)" "$(M5_DRAFT)" "$(M5_SOURCE)/tiktoken.model"
	$(BUILD)/test_packed_faults "$(M5_Q8_TARGET)" "$(M5_DRAFT)" "$(M5_Q8_SOURCE)/tokenizer.json"
	SF_PLE_ROOT="$(M5_SOURCE)" $(BUILD)/test_packed_faults "$(M5_TARGET)" "$(M5_DRAFT)" "$(M5_SOURCE)/tiktoken.model"

-include $(BUILD)/test_packed.d $(BUILD)/test_packed_faults.d
endif

$(BUILD)/test_kv_pool_gpu: tests/test_kv_pool_gpu.mm $(SHLIB) | $(BUILD)
	$(CXX) $(OBJCXXFLAGS) $< -L$(BUILD) -lsuperfast -Wl,-rpath,@executable_path $(FRAMEWORKS) -o $@

.PHONY: test-m5-pool
test-m5-pool: $(BUILD)/test_kv_pool_gpu
	$<

-include $(BUILD)/test_kv_pool_gpu.d
