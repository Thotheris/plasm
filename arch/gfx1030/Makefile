# Offline by default. Authorize and run each hardware stage separately.
ifneq ($(word 2,$(filter hw-%,$(MAKECMDGOALS))),)
$(error Run hardware targets in separate invocations)
endif
LLVM ?= /opt/rocm/llvm/bin
NASM ?= nasm
objdump := $(if $(filter /%,$(LLVM)),,$(CURDIR)/)$(LLVM)/llvm-objdump

.DELETE_ON_ERROR:
.PHONY: verify toolchain check-llvm check-host abi check-abi clean

verify: check-abi verify-blobs check-queue check-fence check-smoke check-vram check-ops check-parity check-runner check-bench

toolchain: check-host check-llvm

build:
	mkdir -p $@

check-llvm: tools/toolchain.py | build
	python3 -I $< llvm --llvm "$(LLVM)" --out build/llvm.json

check-host: tools/toolchain.py | build
	python3 -I $< host --nasm "$(NASM)" --cxx "$(CXX)" --out build/host.json

# Revalidate declared sources even if only a kernel file disappeared.
abi: tools/genabi.py abi/kernels.json ../../rdna2/ops.inc | build
	python3 -I $< --manifest abi/kernels.json --out build

build/layout.o: tests/layout.asm runtime/kfd.inc abi check-host
	"$(NASM)" -I. -f elf64 $< -o $@

build/layout: tests/layout.cpp build/layout.o runtime/kfd.h engines/qwen3/dispatch.h ../../rdna2/engine.hpp
	"$(CXX)" -std=c++20 -I. -Ibuild -I../../rdna2 $< build/layout.o -o $@

check-abi: build/layout
	./build/layout
	python3 -I tests/test_abi.py

# Rebuild from the recorded tool paths and flags, even on a change of LLVM alone.
# This single NASM-free gate also orders queue.asm's incbin under parallel make.
.PHONY: verify-blobs all-blobs k_index k_vram $(DENSE_KERNELS)
all-blobs: k_index k_vram $(DENSE_KERNELS)
override k_index_source := $(SMOKE_SOURCE)
override k_vram_source := tests/smoke/vram.s
k_index: $(k_index_source)
k_vram: $(k_vram_source)
ifneq ($(strip $(DENSE_KERNELS)),)
$(DENSE_KERNELS): kernels/qwen3/common.inc $(KERNEL_SOURCES)
else
all-blobs:
	$(error Missing dense kernel list; use verify-blobs)
endif
k_index k_vram $(DENSE_KERNELS): tools/build_blob.py
	python3 -I tools/build_blob.py "$($@_source)" $@
	python3 -I tools/mkblob.py --objdump "$(objdump)" build/$@.so $@ build/$@.bin
	python3 -I tools/mkblob.py --check --objdump "$(objdump)" build/$@.so $@ build/$@.bin
	python3 -I ../../toolchain/verify/amdgpu.py --arch gfx1030 --skip-desc 256 \
		--objdump "$(objdump)" build/$@.bin

verify-blobs: check-llvm abi tools/mkblob.py ../../toolchain/verify/amdgpu.py tests/test_blob.py
	# Read the freshly validated dependencies only after abi has finished.
	$(MAKE) -f build/kernels.mk -f Makefile all-blobs
	python3 -I tests/test_blob.py --objdump "$(objdump)"

runtime_objects := build/discover.o build/kfd.o build/queue.o build/pm4.o build/sys.o
queue_tests := build/uapi build/discovery build/lifecycle build/packets

$(runtime_objects): build/%.o: runtime/%.asm runtime/kfd.inc check-host
	"$(NASM)" -I. -Ibuild/ -f elf64 $< -o $@

build/discover.o build/kfd.o: runtime/kfd_consts.inc
build/pm4.o: runtime/gfx10.inc
build/queue.o: verify-blobs

# Keep the diagnostic ring geometry private to the N4 runtime and harness.
build/n4_kfd.o build/n4_queue.o: build/n4_%.o: runtime/%.asm runtime/kfd.inc check-host abi
	"$(NASM)" -DN4=1 -I. -Ibuild/ -f elf64 $< -o $@

build/n4_kfd.o: runtime/kfd_consts.inc
build/n4_queue.o: verify-blobs

build/test_vram.o: tests/queue/vram.asm runtime/kfd.inc verify-blobs check-host
	"$(NASM)" -DN4=1 -I. -Ibuild/ -f elf64 $< -o $@

build/test_%.o: tests/queue/%.asm check-host
	"$(NASM)" -I. -Ibuild/ -f elf64 $< -o $@

build/test_uapi.o: runtime/kfd_consts.inc
build/test_smoke.o: runtime/kfd.inc verify-blobs

# Inspect each freestanding ELF before any offline client can execute it.
define inspect_static
LC_ALL=C readelf -W -l -d -s $@ > $(basename $@).readelf
awk '$$1 == "INTERP" || $$2 == "(NEEDED)" || ($$7 == "UND" && $$1 != "0:") { bad = 1 } \
     $$1 == "GNU_STACK" { stack++; if ($$7 != "RW") bad = 1 } \
     END { exit (bad || stack != 1) }' $(basename $@).readelf
endef

build/runtime.elf: $(runtime_objects)
	ld -static -nostdlib -z noexecstack -e kfd_init --fatal-warnings $^ -o $@
	chmod a-x $@
	$(inspect_static)

.PHONY: check-queue check-uapi FORCE
uapi_objects := build/uapi.o build/lifecycle.o build/n4_lifecycle.o
check-uapi: $(uapi_objects)

build/uapi.o: tests/queue/uapi.c
build/lifecycle.o build/n4_lifecycle.o: tests/queue/lifecycle.c runtime/kfd.h tests/queue/device.h
build/n4_lifecycle.o: tests/queue/vram_fixture.inc abi
build/n4_lifecycle.o: lifecycle_flags := -DN4=1

queue_cflags := -std=gnu11 -Wall -Wextra -Werror -I. -Ibuild
kfd_sha256 := db48398039c14702df2b51b2461d80d36f7160479d45700b7e826051b1d2a997

# Re-resolve includes even when only CPATH changed. -MD includes system
# headers; -MP gives each one a separate path: line. An empty list fails.
$(uapi_objects): FORCE | build
	"$(CC)" $(queue_cflags) $(lifecycle_flags) -MD -MP -MF $@.d -c $(filter %.c,$^) -o $@
	sed -n 's|^\(.*kfd_ioctl\.h\):$$|$(kfd_sha256)  \1|p' $@.d | sha256sum --strict -c -

build/uapi: build/uapi.o build/test_uapi.o
build/lifecycle: build/lifecycle.o build/fence_client.o build/smoke_client.o build/test_smoke.o \
                 build/kfd.o build/queue.o build/pm4.o build/test_sys.o
build/discovery: tests/queue/discovery.c runtime/kfd.h tests/queue/device.h build/discover.o build/test_sys.o
build/packets: tests/queue/packets.c runtime/kfd.h tests/queue/golden.h build/queue.o build/pm4.o build/test_sys.o

client_sources := tests/queue/fence.c runtime/kfd.h tests/queue/device.h
build/fence_client.o: $(client_sources) | build
	"$(CC)" $(queue_cflags) -Dmain=fence_main -c $< -o $@

build/smoke_client.o: $(client_sources) | build
	"$(CC)" $(queue_cflags) -DSMOKE=1 -Dmain=smoke_main -c $< -o $@

build/fence: $(client_sources) $(runtime_objects)
build/smoke: $(client_sources) build/test_smoke.o $(runtime_objects)
	"$(CC)" $(queue_cflags) -DSMOKE=1 $(filter %.c %.o,$^) -o $@

vram_sources := tests/queue/vram.c runtime/kfd.h tests/queue/device.h
vram_flags := $(queue_cflags) -O2 -msse4.1 -DN4=1
vram_objects := build/test_vram.o build/n4_kfd.o build/n4_queue.o build/pm4.o

build/vram_client.o: $(vram_sources) abi
	"$(CC)" $(vram_flags) -DN4_FIXTURE=1 -Dmain=vram_main -c $< -o $@

build/residency.o: tests/queue/residency.c runtime/kfd.h tests/queue/device.h | build
	"$(CC)" $(queue_cflags) -O2 -c $< -o $@

build/vram: $(vram_sources) $(vram_objects) build/discover.o build/sys.o build/residency.o
	"$(CC)" $(vram_flags) $(filter %.c %.o,$^) -o $@

build/vram_fixture: build/n4_lifecycle.o build/fence_client.o build/smoke_client.o build/test_smoke.o \
                    build/vram_client.o $(vram_objects) build/test_sys.o

$(queue_tests) build/fence build/vram_fixture:
	"$(CC)" $(queue_cflags) $(filter %.c %.o,$^) -o $@

# Dense dispatch and its packet emitter are never linked into diagnostic clients.
dense_objects := build/dispatch.o build/validate.o build/dense_queue.o build/dense_pm4.o
build/dense_queue.o build/dense_pm4.o: build/dense_%.o: runtime/%.asm runtime/kfd.inc check-host abi
	"$(NASM)" -DDENSE=1 -I. -Ibuild/ -f elf64 $< -o $@

build/dense_pm4.o: runtime/gfx10.inc
build/dispatch.o build/validate.o: build/%.o: engines/qwen3/%.asm runtime/kfd.inc check-host abi
	"$(NASM)" -I. -Ibuild/ -f elf64 $< -o $@

build/dispatch.o: verify-blobs

native_flags := -DPLASM_NATIVE_GFX1030 -std=c++20 -O2 -fopenmp -I. -Ibuild -I../../rdna2
native_core := build/engine.o build/cpu.o
native_model := $(native_core) build/model.o build/tokenizer.o
native_live := build/native.o $(native_model) build/gfx1030.o $(dense_objects) \
               build/residency.o build/discover.o build/kfd.o build/sys.o
native_cpp := $(native_model) build/gfx1030.o build/check.o build/sessions.o build/native.o build/dense_fixture.o
native_cpp += build/q3_trace.o build/q3_frontend.o

include engines/qwen3/Makefile

build/qwen3_graph.hpp build/qwen3_graph.inc &: ../../rdna2/gen_graph.py ../../rdna2/qwen3_graph.def ../../rdna2/ops.inc | build
	python3 -I $< --out build

build/engine.o: build/qwen3_graph.hpp
build/q3_trace.o build/q3_frontend.o: build/q3_%.o: tests/%.cpp

$(native_model) build/gfx1030.o: build/%.o: ../../rdna2/%.cpp
build/check.o build/sessions.o: ../../rdna2/tests/check.cpp
build/sessions.o: session_flags := -DPLASM_NATIVE_SESSIONS
build/native.o build/dense_fixture.o: build/%.o: tests/queue/%.cpp
# Order generated-header dependencies from previous compiler runs after genabi.
build/layout.hpp: abi ;
$(native_cpp): Makefile | abi check-host
	"$(CXX)" $(native_flags) $(session_flags) -MMD -MP -c $(filter %.cpp,$^) -o $@

# The blob-only submake can run while the compiler is writing these files.
ifneq ($(MAKECMDGOALS),all-blobs)
-include $(native_cpp:.o=.d)
endif

build/native-check: build/check.o $(native_live)
build/native-sessions: build/sessions.o $(native_live)
build/native-check build/native-sessions:
	"$(CXX)" -fopenmp $^ -lpcre2-8 -o $@

# Opt-in only. Recompile and relink on every request, including switches to
# older oracle trees. Name each library directly to avoid a system fallback.
oracle_bin = $(LLAMA_CPU)/bin
build/native-parity: $(native_live)
build/cpu-parity build/qwen3_reference: $(native_model)
build/cpu-parity: parity_flags := -DPLASM_CPU_FIXTURES
build/qwen3_reference: parity_flags := -DPLASM_CPU_FIXTURES -DPLASM_N7_REFERENCE
build/native-parity build/cpu-parity build/qwen3_reference: ../../rdna2/tests/parity.cpp ../../rdna2/tests/reference.hpp FORCE
	@test -n "$(filter /%,$(LLAMA))" && test -n "$(filter /%,$(LLAMA_CPU))" || \
		{ echo '$@ requires absolute LLAMA and LLAMA_CPU paths' >&2; exit 2; }
	"$(CXX)" $(native_flags) $(parity_flags) -I"$(LLAMA)/include" -I"$(LLAMA)/ggml/include" \
		$(filter %.cpp %.o,$^) -lpcre2-8 -Wl,--disable-new-dtags,-rpath,"$(oracle_bin)" \
		-Wl,--no-as-needed $(foreach lib,llama ggml ggml-base ggml-cpu,"$(oracle_bin)/lib$(lib).so") \
		-Wl,--as-needed -o $@

build/dense_fixture: build/dense_fixture.o $(native_core) $(dense_objects) build/test_sys.o
	"$(CXX)" -fopenmp $^ -o $@

build/q3_trace: build/q3_trace.o build/q3_graph.o $(native_core)
	"$(CXX)" -no-pie -fopenmp $^ -o $@

build/q3_residency_test: tests/residency_test.c build/q3_residency.o
	"$(CC)" $(queue_cflags) -no-pie $^ -o $@

build/q3_frontend: build/q3_frontend.o build/model.o build/tokenizer.o $(q3_frontend_objects)
	"$(CXX)" -no-pie -fopenmp $^ -lpcre2-8 -o $@

.PHONY: check-runner check-runner-model qwen3_reference hw-replay
check-runner: build/qwen3_kfd build/qwen3_replay build/q3_cli_fixture build/q3_trace build/q3_residency_test
	./build/q3_trace
	./build/q3_residency_test
	python3 -I tests/test_runner.py
	python3 -I tests/queue/test_replay.py

check-runner-model: build/qwen3_kfd build/q3_frontend build/q3_cli_fixture
	@test -n "$(MODEL)" || { echo '$@ requires MODEL=/path/to/model.gguf' >&2; exit 2; }
	python3 -I tests/test_runner.py "$(MODEL)"
	./build/q3_frontend "$(MODEL)"

qwen3_reference: build/qwen3_reference

hw-replay: verify
	python3 -I tests/queue/replay.py "$(MODEL)" "$(REFERENCE)"

# Only the benchmark queue observes ticket progress. Keep the N7 runtime intact.
bench_objects := build/bench.o build/bench_time.o build/bench_scan.o build/bench_trace.o
bench_wrap := $(addprefix --wrap=,q3_read q3_write q3_load gfx_submit_dense kfd_wait q3_run)

$(bench_objects) build/bench_fixture.o: build/%.o: tests/%.asm check-host abi
	"$(NASM)" -I. -Ibuild/ -Iengines/qwen3/ -f elf64 $< -o $@

build/bench_queue.o: runtime/queue.asm runtime/kfd.inc check-host abi verify-blobs
	"$(NASM)" -DDENSE=1 -DN8_TRACE=1 -I. -Ibuild/ -f elf64 $< -o $@

build/qwen3_bench: $(bench_objects) $(subst build/dense_queue.o,build/bench_queue.o,$(q3_live))
build/q3_bench_fixture: $(bench_objects) $(q3_common) build/bench_fixture.o
build/qwen3_bench build/q3_bench_fixture:
	ld -static -nostdlib -z noexecstack --fatal-warnings $(bench_wrap) $^ -o $@
	$(inspect_static)

build/bench_scan_test: tests/bench_scan.c build/bench_scan.o
	"$(CC)" $(queue_cflags) -no-pie $^ -o $@

.PHONY: check-bench check-bench-model hw-bench
check-bench: build/qwen3_bench build/q3_bench_fixture build/bench_scan_test
	./build/bench_scan_test
	python3 -I -m unittest discover -s tests/queue -p 'test_bench*.py'

# Only explicit comparisons need Vulkan and the pinned llama.cpp tree.
check-bench-model: check-bench
hw-bench: verify
check-bench-model hw-bench:
	@test -n "$(filter /%,$(MODEL))" && test -n "$(filter /%,$(LLAMA))" || \
		{ echo '$@ requires absolute MODEL and LLAMA paths' >&2; exit 2; }
	$(MAKE) -C ../../rdna2 build/bench LLAMA="$(LLAMA)"
	python3 -I tests/compare.py $(if $(filter check-bench-model,$@),--panel) "$(MODEL)" "$(LLAMA)"

check-queue: build/runtime.elf $(queue_tests)
	./build/uapi
	./build/discovery
	./build/lifecycle
	./build/packets build/k_index.bin

.PHONY: check-fence check-smoke check-vram hw-fence hw-smoke hw-vram
# Compile the live clients, but exercise the protocols only through the fixture.
check-fence: build/lifecycle build/fence build/packets
	python3 -I tests/queue/test_host.py
	python3 -I tests/queue/test_supervise.py

check-smoke: build/lifecycle build/smoke
	python3 -I tests/queue/test_smoke.py

check-vram: build/vram_fixture build/vram
	python3 -I tests/queue/test_vram.py

.PHONY: check-ops hw-ops
check-ops: build/native-check build/dense_fixture
	./build/dense_fixture
	python3 -I tests/queue/test_ops.py

hw-ops: verify build/native-check
	python3 -I tests/queue/ops.py

.PHONY: check-parity hw-parity
check-parity: build/native-sessions
	python3 -I tests/queue/test_parity.py

ifneq ($(filter hw-parity,$(MAKECMDGOALS)),)
ifeq ($(PLASM_PARITY_CASE),sessions)
hw-parity: build/native-sessions
else ifeq ($(PLASM_PARITY_CASE),logits)
hw-parity: build/native-parity
else
$(error Set PLASM_PARITY_CASE to sessions or logits)
endif
hw-parity: verify
	python3 -I tests/queue/parity.py "$(MODEL)" "$(LLAMA_CPU)"
endif

hw-fence: verify build/fence
	bash tests/queue/run.sh

hw-smoke: verify build/smoke
	bash tests/queue/run.sh smoke

hw-vram: verify build/vram
	python3 -I tests/queue/vram.py

clean:
	rm -rf build
