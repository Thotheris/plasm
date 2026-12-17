# Qwen3-0.6B Q8_0 on CPU and RX 6900 XT

## N8 — Native and Vulkan comparison

**Supervised native KFD generated 25.26 tokens/s wall-clock**, versus
308.71 for Plasm Vulkan and 317.97 for llama.cpp Vulkan. All three agreed
on **774/774 chat predictions** (six replies including their first tokens).
Prompts, seeded inputs, PP/TG endpoints, short replies and historical pins
also matched. All 18 processes completed; 5,551 journal checks found no
faults or resets. See the [raw samples, hashes and analysis](../rdna2/benchmarks/qwen3-0.6b-q8_0-native.json).

### Medians across six seed/topic pairs

Native **active** subtracts only timed synchronous safety pipe I/O from
**wall**. It retains guards, residency checks and instrumentation. Pauses
can change clocks and GPU duty. Neither column measures direct mode.

| Metric | Native wall | Native active | Plasm Vulkan | llama.cpp Vulkan |
|---|---:|---:|---:|---:|
| Decode, 128 feedback steps (tokens/s) | 25.2583 | 32.4224 | 308.706 | 317.972 |
| Greedy, 4 feedback steps (tokens/s) | 26.081 | 33.691 | 390.320 | 316.991 |
| Serial PP512 (tokens/s) | 24.285 | 30.779 | 204.399 | 351.557 |
| Serial TG128 (tokens/s) | 25.645 | 33.016 | 342.066 | 374.720 |
| Loaded time to first token (ms) | 192.077 | 148.957 | 14.681 | 13.950 |
| Final prompt step with selection (ms) | 38.690 | 29.924 | 2.702 | 3.040 |
| Fresh-process load (ms) | 187.456 | 187.456 | 320.980 | 260.877 |

### Paired comparisons

Ratios of medians: native/control for rates, control/native for latency.
Below 1 favors Vulkan. Brackets give paired 95% bootstrap percentile
intervals (six indices, 20,000 draws, seed 1030, nearest rank).

| Metric | Wall vs Plasm | Wall vs llama.cpp | Active vs Plasm | Active vs llama.cpp |
|---|---:|---:|---:|---:|
| Decode | .0818 [.0808, .0826] | .0794 [.0788, .0802] | .1050 [.1038, .1061] | .1020 [.1012, .1029] |
| Greedy | .0668 [.0642, .0751] | .0823 [.0815, .0835] | .0863 [.0829, .0969] | .1063 [.1049, .1073] |
| PP512 | .1188 [.1184, .1196] | .0691 [.0686, .0698] | .1506 [.1498, .1518] | .0876 [.0869, .0886] |
| TG128 | .0750 [.0746, .0777] | .0684 [.0679, .0692] | .0965 [.0958, .1001] | .0881 [.0874, .0892] |
| Loaded TTFT | .0764 [.0722, .0844] | .0726 [.0721, .0730] | .0986 [.0927, .1090] | .0936 [.0928, .0944] |
| Final step | .0698 [.0650, .0819] | .0786 [.0781, .0799] | .0903 [.0837, .1053] | .1016 [.1010, .1028] |
| Load | 1.712 [1.669, 1.873] | 1.392 [1.374, 1.498] | 1.712 [1.669, 1.873] | 1.392 [1.374, 1.498] |

Only load favored native. Even after subtracting pipe I/O, native sustained
about one tenth of either control's decode rate. These intervals describe
six pairs on one host, not variation across hardware or execution orders.

### Where native spent time

Median per-step times from each run's 128-step average were **39.591 ms
wall** and **30.843 ms active**. The host spent **29.26639 ms waiting for
the fence**, 17.02 µs submitting and 11.98 µs in the rest of the runner
(`record`, not just packet encoding). Other active work outside the runner
took 1.54552 ms; synchronous wire I/O took 8.72051 ms. Separately computed
medians need not sum. Fence wait is not a GPU execution timestamp.

The median upload interval was 145.9201 ms, including remaining setup from
model load return through session open. Copying both endpoint vectors took
47.0553 ms combined outside the serial timers. Neither measures isolated
bus bandwidth.

In six **separate five-token diagnostics**, the last greedy wait missed
no ticket observations. Shares of pooled wait time between adjacent host
observations were GEMV 62.069%, normalization 16.887%, RoPE 6.798%, add
6.209%, attention 3.710%, SwiGLU 3.570%, first-stage argmax 0.166% and
embedding 0.128%. The remaining head and fence tail are unattributed;
the final argmax stage was unresolved, not free. Intervals include barriers
and ordering costs. They do not break down sustained chat or establish a
kernel bottleneck. Next, compare representative GEMVs with a matched
minimal dispatch under the same barriers, clocks and supervision to
separate fixed ordering costs from work that scales with matrix size.

The earlier 256 MiB Vulkan copy (read plus write) measured 428.471825 GB/s.
Dividing by 648,520,768 bytes/token (tensors once plus average distinct
FP32 KV traffic for TG128) gives a **660.69 tokens/s** proxy. Active native
TG128 reached about 5.0% of that rate. This is neither measured bandwidth
utilization nor a ceiling: read-only access, cache reuse and kernel costs differ.

### Resources and drift

Sampled peaks in decimal MB; process RSS and DRM residency are separate
from whole-board totals. Busy and core clock are active medians; memory
ran at 1,000 MHz. Duty is the fraction of samples classified active.
Polling can miss peaks.

| Engine | RSS | Process VRAM / GTT | Board VRAM / GTT | Busy | Core MHz | Duty |
|---|---:|---:|---:|---:|---:|---:|
| Native | 651.1 | 751.7 / 30.7 | 7495.5 / 303.2 | 81% | 2265 | 99.2% |
| Plasm Vulkan | 693.4 | 752.3 / 2.1 | 7248.6 / 257.8 | 98% | 2647.8 | 86.9% |
| llama.cpp Vulkan | 738.4 | 756.3 / 2.8 | 7251.2 / 248.0 | 96% | 2645 | 83.3% |

Decode median drift (last three vs first three) was +0.11% native wall,
+0.23% native active, −1.13% Plasm and −1.32% llama.cpp. Plasm's repeated
short prompt varied more: greedy −12.52%, final step +12.94%. Native load
fell 6.69%. All samples were retained. The split cannot isolate topic,
order or clock effects.

### N8 workload and reproduction

Follow the [benchmark runbook](RDNA2_NATIVE.md#benchmark-runbook) for
builds, offline input checks, hardware authorization and offline analysis.
Each engine used a fresh process per index, context 512, FP32 KV, flash
attention off, CPUs 0–7 and eight OpenMP threads. Even indices ran
llama.cpp Vulkan → native KFD → Plasm Vulkan; odd indices reversed that
order. Load did not require a cold page cache.

Both controls used the sole eligible Vulkan `1002:73af` RX 6900 XT at
`0000:03:00.0`. llama.cpp offloaded 29/29 layers (604.15 MiB Vulkan0
model buffer); only the input embedding stayed CPU-mapped (157.65 MiB).
Stalled telemetry invalidates the run, not just the affected sample.

Reset before **each** section. For a first prediction, process all but
the final prompt token with full logits, then select greedily on the last.
Each engine feeds back its own winners.

1. Warm up twice on `The capital of France is`: five full steps, then a separate first prediction.
2. Time serial PP512 and TG128 separately using the first 512 and remaining 128 seeded IDs. Both start empty, return full logits and exclude endpoint selection. Neither is batched prefill or autoregressive decode.
3. Measure loaded TTFT from raw tokenization through first selection, the final prompt step including selection, then four more greedy steps.
4. Warm up on chat `What is rain?` through the first prediction and four more steps.
5. Use the [archived chat template](#archive--earlier-cpu-and-vulkan-runs) with the [topic at the seed index](../rdna2/benchmarks/qwen3-0.6b-q8_0-argmax.json). Compare all 129 predictions but time only the **128 after the first**. After a differing prediction, later inputs may differ too.
6. For native only, collect the separate ticket diagnostic after timing.

## Archive — Earlier CPU and Vulkan runs

These results predate N8 and are not its controls.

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

### Matched single-sequence measurements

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

#### Uncertainty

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

### Stock llama-bench (separate workload)

Six-run medians in tokens/s: CPU **762.1 PP512 / 80.2 TG128**, Vulkan
**13,839.1 / 389.9**. PP batches tokens (batch 2048, microbatch 512), unlike
serial PP above. Neither stock workload measures greedy generation.

### Placement and resource use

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

### Reproduce the workloads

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
