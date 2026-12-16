# One architecture dependency graph owns the runtime, generated ABI and blobs.
# Only the engine-directory entry point delegates; arch/gfx1030 includes this file.
ifeq ($(notdir $(CURDIR)),qwen3)
.PHONY: all verify
all:
	$(MAKE) -C ../.. $(if $(filter verify,$(MAKECMDGOALS)),check-runner,build/qwen3_kfd)
verify: all
else

q3_frontend_objects := build/q3_gguf.o build/q3_tensors.o build/q3_bpe.o build/q3_split.o build/q3_tokenizer.o
q3_common := $(q3_frontend_objects) build/q3_io.o
q3_session := build/q3_graph.o build/q3_session.o build/q3_residency.o build/q3_wire.o
q3_live := $(q3_common) $(q3_session) $(dense_objects) build/discover.o build/kfd.o build/sys.o

build/q3_unicode.inc: tools/unicode_table.py | build
	python3 -I $< $@

$(q3_common) $(q3_session) build/q3_main.o: build/q3_%.o: engines/qwen3/%.asm
build/q3_replay.o build/q3_cli_fixture.o: build/q3_%.o: tests/%.asm
$(q3_common) $(q3_session) build/q3_main.o build/q3_replay.o build/q3_cli_fixture.o: check-host abi
	"$(NASM)" -I. -Ibuild/ -Iengines/qwen3/ -f elf64 $(filter %.asm,$^) -o $@

build/q3_split.o: build/q3_unicode.inc
build/q3_graph.o: build/qwen3_graph.inc
build/q3_session.o build/q3_wire.o build/q3_residency.o: runtime/kfd.inc

build/qwen3_kfd: build/q3_main.o $(q3_live)
build/qwen3_replay: build/q3_replay.o $(q3_live)
build/q3_cli_fixture: build/q3_main.o $(q3_common) build/q3_cli_fixture.o
build/qwen3_kfd build/qwen3_replay build/q3_cli_fixture:
	ld -static -nostdlib -z noexecstack --fatal-warnings $^ -o $@
	$(inspect_static)

endif
