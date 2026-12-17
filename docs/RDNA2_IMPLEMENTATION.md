# RDNA2: from Qwen3 correctness to Qwen4 hybrid inference

A local RX 6900 XT passed 100/100 fresh starts each for fence-only submission and [GTT shader dispatch](RDNA2_NATIVE.md#gtt-smoke-runbook), 20/20 for [CPU-visible VRAM](RDNA2_NATIVE.md#vram-runbook) and [all five native operator groups](RDNA2_NATIVE.md#operator-runbook). [Native sessions and logits](RDNA2_NATIVE.md#native-parity-results) passed separately, with exact greedy IDs at all eight logits checkpoints. The C++ harness drives native KFD/PM4 and nine handwritten Wave32 shaders. For gfx1030 use the [native parity runbook](RDNA2_NATIVE.md#native-parity-runbook), with a separate CPU-only llama.cpp build. The commands below build the C++ CPU/Vulkan reference; they are not prerequisites for native comparison.

The [standalone NASM runner](RDNA2_NATIVE.md#standalone-build-and-cli) passed [supervised replay and both CLI cases](RDNA2_NATIVE.md#standalone-results) on the RX 6900 XT. It shares the [graph definition](../rdna2/qwen3_graph.def) with the C++ engine but has its own loader, tokenizer and session. Build it with `make -C arch/gfx1030/engines/qwen3 LLVM=/usr/bin`. Use `arch/gfx1030/build/qwen3_kfd -m "$MODEL" -p 'Say hello.' --chat --ids -n 0` after the model download and hash check below for device-free tokenization. There is no `--backend` switch. Omitting `-n 0` defaults to live KFD inference. Direct use was not qualified and requires tested independent recovery and explicit clearance.

The opt-in [C++ Linux engine](../rdna2/) targets **Qwen3-0.6B Q8_0**, one sequence at a time. It owns GGUF loading, tokenization, the decoder, cache and greedy sampling. CPU and Vulkan execute the same graph. The parity test, optional benchmark and offline native reference generator use libllama; neither `rdna2/build/rdna2` nor `qwen3_kfd` does. The flagship goal is **Qwen4-35B-A3B GSQ-RCO Q3_K_XXS**, not a larger build of the current executable.

## Run Qwen3 on CPU and Vulkan

Start at the repository root in Bash. Use GNU Make, a C++20 compiler with OpenMP, PCRE2-8 development files, Vulkan headers and loader, and `glslc` (including for a CPU run). `make check` also requires `spirv-val` from SPIRV-Tools to validate the compiled shader. For local headers, set `export CPPFLAGS=-I/path/to/Vulkan-Headers/include` before Make and pass `-DVulkan_INCLUDE_DIR=/path/to/Vulkan-Headers/include` to CMake. Fetch the pinned model with curl and check its bytes before loading it. Keep the same shell for the commands below.

```bash
set -e
mkdir -p models
MODEL="$PWD/models/Qwen3-0.6B-Q8_0.gguf"
REV=23749fefcc72300e3a2ad315e1317431b06b590a
curl -fL "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/$REV/${MODEL##*/}" -o "$MODEL"
printf '%s  %s\n' 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 "$MODEL" | sha256sum -c -
make -C rdna2 -j8
export OMP_NUM_THREADS=8
run=("$PWD/rdna2/build/rdna2" -m "$MODEL" -c 128 -n 8 --ids)
"${run[@]}" --backend cpu -p 'The capital of France is'
```

For Vulkan use Mesa RADV on the discrete RX 6900 XT (Navi 21, gfx1030), Vulkan 1.2 and coherent host-visible device-local memory with Resizable BAR. The engine discovers the GPU's PCI address at runtime. Match it to the device symlink under `/sys/class/drm/renderD*/device` for the discrete GPU (`1002:73af`), not the gfx1036 integrated GPU. Neither the bus slot nor the render node number is fixed. Device selection or allocation failure is an error, not a CPU fallback.

```bash
"${run[@]}" --backend vulkan -p 'The capital of France is'
"${run[@]}" --backend vulkan --chat -p 'Say hello.'
make -C rdna2 check MODEL="$MODEL"
```

Compare prompt and generated IDs on stderr; stdout contains only generated text. Defaults are `--backend vulkan -n 32 -c 2048`. Raw mode adds no BOS. `--chat` wraps one user turn, recognizes special tokens and starts the assistant with an empty, closed thinking block. Budget for that wrapper in `-c` (1–2,048 tokens), not the model's advertised 40,960. `-n` caps generation; there is no sliding window or silent prompt truncation.

## Check against an independent decoder

Use Git and CMake to build shared libraries from the pinned llama.cpp revision. Start with an empty reference directory. Default parity checks both engine backends against libllama on CPU. The build includes Vulkan for an optional extra reference. The parity test and benchmark use headers in that checkout and libraries in its `build/bin`. Neither needs the llama.cpp CLI tools. Allow several GiB of temporary space for the expanded model. Neither the checkout nor model files belong in a commit.

```bash
LLAMA="$PWD/build/llama.cpp"
LLAMA_REV=08c00f2becc85024ef5cb4d705e402bf9a65b0a0
git init "$LLAMA"
git -C "$LLAMA" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_REV"
git -C "$LLAMA" checkout --detach "$LLAMA_REV"
cmake -S "$LLAMA" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=ON -DGGML_CPU_REPACK=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build "$LLAMA/build" --target llama -j8
make -C rdna2 parity MODEL="$MODEL" LLAMA="$LLAMA"
```

Optionally run `rdna2/build/parity "$MODEL" vulkan` to add libllama Q8_0 on Vulkan to the same checks. It selects the device by the PCI address discovered by the engine. Check the address and libllama's actual offloaded layer count in the logs: requesting full offload alone does not prove it happened.

### Phase 1 — operator and session gates

Use [the local checks](../rdna2/tests/check.cpp) before interpreting text. Keep the CPU path independent of shader arithmetic. An error shared by both backends needs an external oracle.

1. **Validate the file.** Require the Qwen3 layout (310 tensors), 151,936 token entries, `qwen2` pre-tokenization, FP32 norms and tied input/output weights. Reject bad spans, shapes, types or metadata before dispatch. Test malformed GGUF inputs with duplicate entries and incorrect control-token definitions so ambiguous lookups or altered chat and stop markers fail before inference. Each Q8_0 block has a leading FP16 scale and 32 signed bytes. Multiply dequantized weights by FP32 activations without requantizing the input.
2. **Compare operators.** Start with embedding rows and a 1,024 → 2,048 query projection. Check grouped-query attention over a growing cache, including one position, 16 positions and the context boundary. Map each pair of query heads to one of eight KV heads, width 128. Include RMS normalization, split-half RoPE, residual addition and SwiGLU, including supported in-place cases. Require finite outputs and enforce fixture-specific tolerances; the [dense fixture](RDNA2_FEASIBILITY.md#milestones-and-stop-conditions) limit of `< 1e-4` is not a decoder tolerance.
3. **Check the graph.** Ingest one token at a time. Across 28 blocks normalize Q and K per head before rotation, store rotated keys and unrotated values, attend through the current position, then apply attention and feed-forward residuals. Normalize and project with the embedding matrix. Keep weights and cache resident across Vulkan steps; synchronize for the result, not after each operator.
4. **Check boundaries.** Accept the last available slot. Reject a further step or an ID ≥ 151,936 without advancing or changing state. Reject context 0 and 2,049. After reset, replay a shorter prompt and compare with a fresh session. Stop on either 151645 (`<|im_end|>`) or 151643 (`<|endoftext|>`), including the first prediction, without emitting the marker. Reject non-finite logits and break ties by lowest ID.

### Phase 2 — full-model gates

In [parity](../rdna2/tests/parity.cpp), match token IDs first. The default run checks **eight identical-prefix checkpoints**:

- **Raw (3):** prefill `The capital of France is`, then force the two tokens of ` Paris.` (include the leading space). Check the end of prefill and each forced step.
- **Chat (5):** reset, prefill the non-thinking chat form of `Say hello.`, then feed back four greedy predictions from the expanded F32 reference. Check the end of prefill and each greedy step.

At every checkpoint compare all 151,936 logits, require finite values and assert matching greedy IDs for every comparison, including the optional Vulkan reference. The original Q8_0 file uses the same bounds on either libllama backend.

| Comparison | Acceptance per vector |
|---|---|
| Engine CPU vs Vulkan | max absolute error ≤ 0.005 |
| Engine vs libllama CPU, exact Q8_0 weights expanded to F32 | max absolute error ≤ 0.01 |
| Engine vs libllama CPU or optional Vulkan, original Q8_0 file | max absolute error ≤ 2.0 **and** RMSE ≤ 0.25 |

Expand the same file with `llama_model_quantize` and `LLAMA_FTYPE_ALL_F32`; do not substitute the original training weights. Use single-token steps, FP32 KV and no flash attention. Direct libllama Q8_0 also quantizes activations, hence the separate bound. A pass there cannot excuse failure against F32. On divergence record the first position, top-two gap and worst logit, then compare layer outputs and cache entries at that prefix. Fix the first mismatch rather than relaxing thresholds.

### Phase 3 — measure greedy generation and full-logits steps

For greedy generation, the runner uses `Session::step_greedy`. On Vulkan the GPU selects the next token in the same submission as the forward pass. The host reads one FP32 word for the result. The parity checks still read all logits so they can detect errors even when the winning ID matches. Both paths reject any non-finite logit and choose the lowest token ID on ties, including `+0.0` versus `-0.0`.

The Vulkan reduction follows the two-stage design of upstream ROCm/plasm’s [first](https://github.com/ROCm/plasm/blob/e91e171597c3bfdf67f2ba8bc1457adb92fa9f50/arch/gfx1201/engines/qwen4-dflash2/q4_kernels/k_argmax_s1.asm) and [second](https://github.com/ROCm/plasm/blob/e91e171597c3bfdf67f2ba8bc1457adb92fa9f50/arch/gfx1201/engines/qwen4-dflash2/q4_kernels/k_argmax_s2.asm) argmax kernels. First, 128 workgroups of 128 threads scan the logits in grid-strided order. Each group writes only its winning ID to reused scratch space. One final workgroup reads the candidate IDs and compares their original logits.

The optional `rdna2/build/bench` compares Qwen3 with the pinned llama.cpp build on CPU and RX 6900 XT Vulkan. Keep greedy generation separate from full-logits steps without sampling. `first_step_ms` includes the forward pass for the final prompt token and selection of the first generated token. The older `first_select_ms` timed selection alone. See the [benchmark results and reproduction commands](RDNA2_BENCHMARKS.md).

The [N8 benchmark](RDNA2_BENCHMARKS.md#n8--native-and-vulkan-comparison) completed all 18 runs on the RX 6900 XT. It compared supervised native KFD with fresh Plasm Vulkan and llama.cpp Vulkan runs, not the earlier CPU/Vulkan timings. All three engines agreed on greedy IDs and endpoint predictions. See the [benchmark runbook](RDNA2_NATIVE.md#benchmark-runbook) for the control builds and supervision requirements.

## Roadmap — not current engine features

Direct hardware control is a goal in itself. Use the supervised native measurements as the baseline for tuning. Profile synchronization, bandwidth and compute before trying batched prefill, fused kernels or different cache precision. Retain optimizations only after rerunning both correctness gates and showing a repeatable gain.

### Phase 4 — generalize on Qwen3-8B

Pin [Qwen3-8B Q4_K_M](https://huggingface.co/Qwen/Qwen3-8B-GGUF) and inventory actual tensor types. Replace fixed dimensions with validated model metadata, support an untied output head and dispatch by tensor type, not filename. Check each mixed K-block decoder against reference rows before GEMV. Plan for 576 MiB of FP32 KV at 2,048 tokens versus 448 MiB for 0.6B, plus weights, staging and scratch. Establish CPU reference parity, then require native parity and reset tests on both models. Freeze new model-specific fixtures and bounds before evaluating them.

### Phase 5 — fit the Qwen4 flagship

Use the [GSQ-RCO allocation and memory analysis](RDNA2_FEASIBILITY.md#gsq-rco-which-model-to-target). Pin and hash **both** the Q3_K_XXS main shard (14.46 GB) and one per-layer embedding (PLE) n-gram shard. Start with Q8_0 (21.76 GB); keep BF16 (40.96 GB) as a separate quality reference. Never compare two different PLE files as an engine parity test. The publisher's 12.07 GiB GPU weight estimate excludes host embeddings and leaves only about 0.57 GiB under the feasibility snapshot, before runtime state. Do not assume full offload or count GTT as extra VRAM.

First prove placement in a separate Qwen4-capable **reference** build of `llama-cli` with `--ple`. Set `CLI` to that executable, `TRUNK` and `PLE` to the respective paths and `DEV` to the Vulkan device name from `"$CLI" --list-devices` matching the discrete GPU's PCI address. Use one text session without speculation or vision:

```bash
"${CLI:?Qwen4 reference executable}" -m "${TRUNK:?main shard}" --ple "${PLE:?n-gram shard}" \
  --device "$DEV" -ngl 99 --n-cpu-moe 6 -c 2048 -ub 128 -n 128 -p 'Say hello.'
```

Six means **routed expert banks in layers 0–5**, not six whole layers or six experts. Confirm actual placement. Track memory through load, prefill and decode, including page faults and SSD reads. Increase the CPU layer count if headroom is inadequate; reduce it only when stable. Stop on allocation failure, persistent paging or unintended fallback. Shortening context cannot fix oversized resident weights.

### Phase 6 — implement Qwen4 in dependency order

1. **Loader and PLE.** Use checked 64-bit file offsets and bounded device buffers. Map BF16 token embeddings and the separate n-gram table on the host. Validate shard compatibility, row indices and strides. Compare history-derived lookup IDs, decoded rows and layer injections at sequence start, across chunk boundaries and after reset. Dispatch the Q5_K head and each dense tensor by its real format.
2. **Stateful blocks.** Follow the model's layer schedule. Compare gated delta network (GDN) convolution history and recurrent state against CPU reference traces after every step. For QSA check position handling, cache contents, selected attention indices and causal outputs. Require serial and chunked ingestion to agree across boundaries. Reset every state, not just the KV cursor.
3. **Routing.** Decode Q2_0, Q2_K, Q3_K and Q4_K banks independently. Match router scores, selected expert IDs, normalized weights and weighted outputs on fixed traces, including ties and shared paths where present. Compare each gate/up/down projection before testing the combined residual. Never silently drop a selected expert.
4. **Hybrid execution.** Start with deterministic CPU execution, then move verified banks to native gfx1030 kernels. For CPU-resident banks transfer activations and results, not expert weights per token. Synchronize before merging contributions. Compare CPU-only, GPU-resident subsets and multiple placement boundaries on identical prefixes. Require reference logits, routing, recurrent state, greedy IDs, reset and memory stability before overlapping transfers or tuning placement.

[Inkling-2-Mini IQ3_S](RDNA2_FEASIBILITY.md#gsq-rco-which-model-to-target) is an alternative if the flagship's storage or residency proves impractical, not an intermediate requirement. Its repeated middle layers share weights but need state per visit.

### Native hardware prerequisites

Use a nonessential host with tested independent recovery, exclusive GPU access and readable kernel logs. Never run GFX12 binaries on RDNA2. Follow the [fence-only runbook](RDNA2_NATIVE.md#fence-only-runbook) first. The [GTT smoke runbook](RDNA2_NATIVE.md#gtt-smoke-runbook) requires separate authorization for the reviewed executable and device. Only after both pass, seek separate approval for the [CPU-visible VRAM diagnostic](RDNA2_NATIVE.md#vram-runbook). Next qualify each [operator group](RDNA2_NATIVE.md#operator-runbook) before requesting native sessions and then logits. Follow [standalone qualification](RDNA2_NATIVE.md#standalone-qualification) before seeking separate [benchmark authorization](RDNA2_NATIVE.md#benchmark-runbook). Neither KFD nor UEFI is required for the Vulkan engine.
