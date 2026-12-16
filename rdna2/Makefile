GLSLC ?= glslc
SPIRV_VAL ?= spirv-val
CXXFLAGS ?= -O3 -march=native -Wall -Wextra
compile = $(CXX) -I. -Ibuild $(CPPFLAGS) $(CXXFLAGS) -std=c++20 -fopenmp -MMD -MP
link = $(CXX) $(CXXFLAGS) $(LDFLAGS) -fopenmp -o $@ $^ -lpcre2-8 -lvulkan $(LDLIBS)
shader = $(GLSLC) --target-env=vulkan1.2 -O
engine := build/engine.o build/model.o build/tokenizer.o build/cpu.o build/vulkan.o

.DELETE_ON_ERROR:
.PHONY: all check parity bench clean
all: build/rdna2

build:
	mkdir -p $@

build/%.o: %.cpp | build
	$(compile) -c $< -o $@

build/kernels.inc: kernels.comp ops.inc | build
	$(shader) -mfmt=c $< -o $@

build/kernels.spv: kernels.comp ops.inc | build
	$(shader) $< -o $@

build/vulkan.o: build/kernels.inc

build/qwen3_graph.hpp build/qwen3_graph.inc &: gen_graph.py qwen3_graph.def ops.inc | build
	python3 -I $< --out build

build/engine.o: build/qwen3_graph.hpp

build/rdna2: build/main.o $(engine)
	$(link)

build/check.o: tests/check.cpp | build
	$(compile) -c $< -o $@

build/check: build/check.o $(engine)
	$(link)

check: build/check build/kernels.spv
	@test -n "$(MODEL)" || { echo 'check requires MODEL=/path/to/model.gguf' >&2; exit 2; }
	$(SPIRV_VAL) --target-env vulkan1.2 build/kernels.spv
	build/check "$(MODEL)"

llama_bin = $(LLAMA)/build/bin
# Recompile reference clients when switching LLAMA trees, even with older headers.
.PHONY: force-reference
build/parity.o: tests/parity.cpp
build/bench.o: bench.cpp
build/parity.o build/bench.o: tests/reference.hpp force-reference | build
	@test -n "$(LLAMA)" || { echo '$@ requires LLAMA=/absolute/path/to/llama.cpp' >&2; exit 2; }
	$(compile) -I"$(LLAMA)/include" -I"$(LLAMA)/ggml/include" -c $(filter %.cpp,$^) -o $@

build/parity build/bench: build/%: build/%.o $(engine)
	$(link) -L"$(llama_bin)" -Wl,-rpath,"$(llama_bin)" -lllama -lggml -lggml-base -lggml-cpu

bench: build/bench

parity: build/parity
	@test -n "$(MODEL)" || { echo 'parity requires MODEL=/path/to/model.gguf' >&2; exit 2; }
	build/parity "$(MODEL)"

clean:
	rm -rf build

-include $(engine:.o=.d) build/main.d build/check.d build/parity.d build/bench.d
