# Qwen3-0.6B Q8_0 on CPU and RX 6900 XT

**Greedy selection took 160 ms of Plasm's 175 ms to first token on Vulkan.**
With selection on every step, Plasm generated **6.1 tokens/s** versus **311.5**
for llama.cpp. Feeding predetermined tokens instead gave 331.6 versus 365.4
tokens/s. That smaller gap does not describe interactive generation.

A separate probe held the synchronized first-token logits fixed. Scanning
151,936 floats directly in mapped VRAM took **160.1 ms**; copying them with
`memcpy` to a preallocated host buffer and scanning there took **24.6 ms**.
Scanning that host buffer alone took **0.406 ms**. All returned ID 12095
(medians of six repetitions after one warmup). The cost follows the read
path, not the argmax arithmetic. Next test a GPU argmax returning only the ID,
preserving tie and nonfinite checks. No engine optimization was applied.

[Raw samples, revisions and model SHA-256](../rdna2/benchmarks/qwen3-0.6b-q8_0.json)
cover engine `ffcb4dbfc498` and harness `f89d4fe7ce95` on 2026-12-15.

## Matched single-sequence measurements

Medians of six samples. Rates are tokens/s; latencies are milliseconds.

| Device | Engine | Serial PP512 | Serial TG128 | Loaded TTFT | First selection | Greedy |
|---|---|---:|---:|---:|---:|---:|
| CPU | Plasm | 25.1 | 25.9 | 192.6 | 0.407 | 25.8 |
| CPU | llama.cpp | 76.9 | 80.4 | 62.5 | 0.403 | 78.1 |
| Vulkan | Plasm | 203.3 | 331.6 | 175.0 | 160.000 | 6.1 |
| Vulkan | llama.cpp | 343.5 | 365.4 | 14.2 | 0.407 | 311.5 |

- After warmup, PP512 and TG128 each start with an empty cache. Both feed
  seeded IDs one at a time, returning host-readable logits at every position.
  The final argmax is outside the timer. TG does not extend the PP context.
- Loaded time to first token (TTFT) includes tokenizing `The capital of France is`,
  five forward steps and first selection, not model load. Greedy throughput
  covers the **next four** steps including selection, not a long generation.
- Both engines produced `[12095, 13, 576, 6722, 315]` in every continuation.
  All PP endpoints and all Vulkan TG endpoints matched. CPU TG seed 2 differed
  at the final argmax (Plasm 13, llama.cpp 220); CPU TG matched 5/6.

Replaying seed 2's TG stream against llama.cpp with the same Q8_0 weights
expanded to F32, Plasm CPU matched all 128 argmaxes (maximum logit error
0.000037). The original llama.cpp CPU Q8_0 path disagreed at 10 positions,
starting at position 0. At position 127 the logit difference for IDs 13 minus
220 was +0.03428 for both Plasm and F32 but −0.00743 for direct Q8_0.
Endpoint agreement is not a guarantee of identical intermediate predictions.

Ratio of medians with 95% paired bootstrap intervals (20,000 resamples,
seed 9800). Rates use llama.cpp / Plasm; latency uses Plasm / llama.cpp.

| Metric | CPU | Vulkan |
|---|---:|---:|
| Serial PP512 | 3.06× [3.00, 3.07] | 1.69× [1.68, 1.69] |
| Serial TG128 | 3.11× [2.86, 3.16] | 1.10× [1.07, 1.11] |
| Loaded TTFT | 3.08× [2.95, 3.18] | 12.29× [12.08, 12.53] |
| Greedy | 3.03× [2.90, 3.08] | 51.01× [50.35, 51.68] |

llama.cpp seeds 0–2 ran before Plasm and 3–5 after. Pairing by seed captures
within-run spread, not independent process variation. Six pairs on one host
cannot rule out run-order effects or predict other prompts or context lengths.

## Stock llama-bench (separate workload)

Stock medians over six repetitions, tokens/s. PP batches the 512 tokens
(batch 2048, microbatch 512); neither column measures greedy generation.
Do not compare batched PP directly with the serial adapter above.

| Device | Batched PP512 | TG128 |
|---|---:|---:|
| CPU | 778.1 | 82.4 |
| Vulkan | 15,368.2 | 390.8 |

## Placement and resource use

Ryzen 7 9800X3D, 30.44 GiB RAM; RX 6900 XT (Navi 21), 15.98 GiB VRAM,
Vulkan0 at `0000:03:00.0`. Linux 7.3.6-17-omarchy, GCC 16.2.1, Mesa RADV
26.3.1-3, performance profile and governor. llama.cpp logged 0/29 layers
offloaded on CPU and 29/29 on Vulkan.

Load measures initialization in a fresh process with the ambient OS page cache.
Slashes separate llama.cpp before/after processes. Memory figures are peak
MiB; busy and core clock are active medians. Active memory clock was 1,000 MHz.

| Device | Engine | Load ms | RSS | DRM VRAM | DRM GTT | Busy | Core MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Plasm | 202.0 | 750 | — | — | — | — |
| CPU | llama.cpp | 108.6 / 110.1 | 807 / 806 | — | — | — | — |
| Vulkan | Plasm | 319.6 | 661 | 717 | 2.0 | 99% | 2648 |
| Vulkan | llama.cpp | 234.9 / 248.8 | 704 / 704 | 721 / 721 | 2.6 / 2.6 | 96% / 96% | 2636 / 2635 |

Polling every 100 ms can miss short peaks. RSS also includes the `getrusage`
high-water mark. DRM figures are resident bytes from the process's `fdinfo`,
counting each DRM client once, not board totals. Active samples required GPU
busy more than five percentage points above the pre-run idle mean.

A 256 MiB copy measured 45.4 GB/s on CPU and 428.5 GB/s on Vulkan (read
plus write). A 2048³ FP32 matrix multiply reached 1.36 and 15.46 TFLOP/s
respectively (ggml, nine synchronized runs after three warmups). Reading the
633.5 MB tensor payload once per token plus the average distinct FP32 KV
traffic in TG128 gives about 649 MB/token. At the measured copy rates that's
70 and 661 steps/s, **not** hard ceilings: read-only access, cache reuse and
quantized kernels differ from these controls.

## Reproduce the workloads

From the repository root, complete the [model and parity setup](RDNA2_IMPLEMENTATION.md)
first. Keep `LLAMA` and `MODEL` in the same Bash shell. The opt-in `bench`
adapter and parity test link libllama; standalone `rdna2/build/rdna2` does not.
These commands print timings; telemetry, bootstrap analysis and the fixed-logit
and F32 replay probes are separate. Check `llama-bench --list-devices` first:
`Vulkan0` must be the discrete card, not the integrated GPU.

```bash
cmake -S "$LLAMA" -B "$LLAMA/build" \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_COMMIT=08c00f2becc85024ef5cb4d705e402bf9a65b0a0 -DLLAMA_BUILD_NUMBER=0
cmake --build "$LLAMA/build" --target llama-bench -j8
make -C rdna2 bench LLAMA="$LLAMA"
export OMP_NUM_THREADS=8
for backend in cpu vulkan; do
  taskset -c 0-7 rdna2/build/bench "$MODEL" llama "$backend" 512 128 3 0
  taskset -c 0-7 rdna2/build/bench "$MODEL" plasm "$backend" 512 128 6 0
  taskset -c 0-7 rdna2/build/bench "$MODEL" llama "$backend" 512 128 3 3
  if [[ $backend == cpu ]]; then
    placement=(-ngl 0 -nkvo 1 -nopo 1)
  else
    placement=(-dev Vulkan0 -ngl 99)
  fi
  taskset -c 0-7 "$LLAMA/build/bin/llama-bench" -m "$MODEL" -t 8 \
    -p 512 -n 128 -r 6 -ctk f32 -ctv f32 -fa off --repack 0 \
    -o json -v "${placement[@]}"
done
```
