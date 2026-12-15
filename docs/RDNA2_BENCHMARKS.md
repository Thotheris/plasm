# Qwen3-0.6B Q8_0 on CPU and RX 6900 XT

**On six autoregressive Vulkan chat samples, Plasm generated 300.5 tokens/s
versus llama.cpp's 314.8** (medians, 95.45% of llama.cpp throughput).
All **774 generated IDs** matched, including the first token of each reply.
Plasm selected on-device; libllama used the same host greedy scan as in the
[earlier comparison](../rdna2/benchmarks/qwen3-0.6b-q8_0.json).

This longer probe was separate from the checked-in `bench` adapter. It used
a 512-token context, resetting before every prompt. Each process warmed up
with `What is rain?` and four steps after the first prediction. llama.cpp ran
topics 0–2 before Plasm ran all six, then 3–5 after. See the
[new samples and topics](../rdna2/benchmarks/qwen3-0.6b-q8_0-argmax.json)
for the 2026-12-15 runs. SHA-256 hashes of token ID arrays use little-endian
`uint32` values. The exact prompt was (escaped newlines):

```text
<|im_start|>user\nWrite a detailed 500-word explanation of {topic} for a curious student. Use concrete examples.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
```

Only the **next 128 greedy steps** were timed, feeding back each prediction.
The short benchmark shows why duration matters: moving selection from mapped
VRAM on the host to the GPU took Plasm from **6.1 to 406.0 tokens/s** over
four steps, ahead of llama.cpp's 319.7. Separate short controls reproduced
the gain (host 6.04, device 404.32, host 6.06), not a sustained lead.

## Matched single-sequence measurements

Medians of six samples; rates in tokens/s, latencies in ms.

| Device | Engine | Serial PP512 | Serial TG128 | Loaded TTFT | First step | Greedy (4) |
|---|---|---:|---:|---:|---:|---:|
| CPU | Plasm | 32.2 | 33.5 | 145.81 | 29.31 | 34.3 |
| CPU | llama.cpp | 78.9 | 81.4 | 61.76 | 12.64 | 78.8 |
| Vulkan | Plasm | 207.7 | 345.2 | 20.24 | 2.65 | 406.0 |
| Vulkan | llama.cpp | 352.9 | 375.9 | 13.91 | 3.08 | 319.7 |

- After warmup, PP and TG each start with an empty cache and feed seeded IDs
  one at a time with host-readable logits. Final selection is outside the
  timer. TG neither extends PP nor feeds back predictions.
- Loaded TTFT includes tokenizing `The capital of France is`, five forward
  steps and first selection, not load. `first_step_ms` includes the final
  prompt token's forward pass **and** selection, not isolated argmax time.
  Greedy times the next four predictions. All runs gave `[12095, 13, 576, 6722, 315]`.
- All PP and Vulkan TG endpoints matched. CPU TG matched 5/6; seed 2 again
  ended at Plasm 13 versus llama.cpp Q8_0 220. Timing retained. In the earlier
  replay, expanding those weights to F32 in llama.cpp matched Plasm CPU at
  all 128 positions; direct CPU Q8_0 differed at ten.
- Two Plasm Vulkan sessions (host scan of full logits vs. on-device greedy
  selection) agreed at all 12 sampled positions at each context capacity
  (1,024 and 2,048 tokens). Both copied the raw few-shot prompt's example
  `[123,456,789]`. Independent Plasm CLI `--chat` runs without the example
  retrieved the test codes correctly at both lengths.

### Uncertainty

Plasm speedup over llama.cpp (Plasm/reference for rates, inverse for latency).
Brackets show paired 95% bootstrap intervals for ratios of medians, resampling
six seed pairs 20,000 times with seed 1030.

| Metric | CPU | Vulkan |
|---|---:|---:|
| Serial PP512 | 0.408× [0.340, 0.410] | 0.589× [0.585, 0.590] |
| Serial TG128 | 0.412× [0.322, 0.424] | 0.918× [0.904, 0.931] |
| Loaded TTFT | 0.424× [0.325, 0.555] | 0.687× [0.609, 0.797] |
| First step | 0.431× [0.331, 0.478] | 1.164× [1.005, 1.270] |
| Greedy (4) | 0.435× [0.334, 0.474] | 1.270× [1.239, 1.293] |

Against the earlier Plasm Vulkan host scan, four-step speedup was **66.49×
[65.16, 67.95]**. End-to-end TTFT for the short prompt fell from **174.96 ms**
with host selection to **20.24 ms** with device selection, an improvement of
**8.64× [7.68, 10.15]**. The short controls
gave 66.91× [66.70, 67.97] and 66.69× [66.33, 67.80] against host before/after.
llama.cpp ran seeds 0–2 before Plasm and 3–5 after. These are not independent
process replicates; the greedy prompt repeats. CPU llama.cpp greedy throughput
drifted −10.7% between halves. Do not attribute CPU changes to GPU selection.

## Stock llama-bench (separate workload)

Six-run medians in tokens/s: CPU **762.1 PP512 / 80.2 TG128**, Vulkan
**13,839.1 / 389.9**. PP batches tokens (batch 2048, microbatch 512), unlike
serial PP above. Neither stock workload measures greedy generation.

## Placement and resource use

Ryzen 7 9800X3D, 30.44 GiB RAM; RX 6900 XT (Navi 21), 15.98 GiB VRAM,
Vulkan0 at `0000:03:00.0`. Linux 7.3.6-17-omarchy, GCC 16.2.1, Mesa RADV
26.3.1-3, performance profile and governor. llama.cpp offloaded 0/29 layers
on CPU and 29/29 on Vulkan.

Matched runs: fresh-process load with ambient page cache, peak memory in MiB,
active median busy and core clock (memory 1,000 MHz). Slashes mean before/after.

| Device | Engine | Load ms | RSS | DRM VRAM | DRM GTT | Busy | Core MHz |
|---|---|---:|---:|---:|---:|---:|---:|
| CPU | Plasm | 198.5 | 750 | — | — | — | — |
| CPU | llama.cpp | 111.1 / 111.5 | 806 / 806 | — | — | — | — |
| Vulkan | Plasm | 335.1 | 661 | 717 | 2.0 | 98% | 2646 |
| Vulkan | llama.cpp | 246.0 / 240.8 | 704 / 704 | 721 / 721 | 2.6 / 2.6 | 96% / 96% | 2638 / 2635 |

Polling every 100 ms can miss peaks. RSS includes the `getrusage` high-water
mark; DRM residency counts each process `fdinfo` client once, not board totals.
Active means GPU busy more than five percentage points above pre-run idle.

The earlier 256 MiB Vulkan copy measured 428.5 GB/s (read plus write).
Dividing by ~649 MB/token (633.5 MB of tensors once plus average distinct
FP32 KV traffic in TG128) gives **~661 tokens/s** as a bandwidth proxy, not
a ceiling or prediction. Read-only traffic, cache reuse and kernel costs differ.

## Reproduce the workloads

Complete the [model and parity setup](RDNA2_IMPLEMENTATION.md) first. Keep
`LLAMA` and `MODEL` in the same Bash shell. Only the opt-in adapter and parity
test link libllama, not standalone `rdna2/build/rdna2`. These commands cover
matched and stock timings, not the longer probe, telemetry or analysis.
Check `llama-bench --list-devices`: `Vulkan0` must be the discrete card.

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

For the short controls, `HOST_BENCH` points to the `bench` binary preserved
from Plasm revision `e4610e12d8ba76778623583d4d34e9e1b657ca00` before the
change. Both binaries use PP8, TG4, six repetitions and seed offset 0.
Run host–device–host; the runs are too short to interpret anything other
than greedy throughput and TTFT.

```bash
taskset -c 0-7 "$HOST_BENCH" "$MODEL" plasm vulkan 8 4 6 0
taskset -c 0-7 rdna2/build/bench "$MODEL" plasm vulkan 8 4 6 0
taskset -c 0-7 "$HOST_BENCH" "$MODEL" plasm vulkan 8 4 6 0
```
