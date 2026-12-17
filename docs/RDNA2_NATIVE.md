# Native gfx1030 implementation plan

**N3 through N8 passed on a local RX 6900 XT (gfx1030).** The [fence-only diagnostic](#fence-only-runbook) and [GTT shader smoke](#gtt-smoke-runbook) each passed 100/100 fresh starts. All 25,600 shader output words matched, guards remained intact, and all queues closed cleanly without a logged GPU fault or reset. [CPU-visible VRAM](#vram-runbook) passed 20/20 and [all five operator groups](#operator-runbook) passed. [N6 sessions and logits](#native-parity-results) and [N7 standalone replay and CLI cases](#standalone-results) passed under supervision. The [N8 comparison](#n8--measure-before-tuning) established a supervised performance baseline, not clearance for unsupervised operation.

Baseline: fork `rdna2/qwen3` at `baa832e`, upstream Plasm `e91e171`. The static, zero-libc Linux x86-64 NASM runner supports Qwen3-0.6B Q8_0. Qwen3-8B and hybrid Qwen4 are future targets. LLVM MC assembles handwritten gfx1030 Wave32 `.s` at build time. The runner drives a compute queue through `/dev/kfd` and kernel `amdgpu`. This is not UEFI. No Vulkan, ROCr, HIP or llama.cpp in production; retain the [C++ CPU/Vulkan runbook](RDNA2_IMPLEMENTATION.md) and engines for differential testing.

Follow the runtime over [ARCHITECTURE.md](ARCHITECTURE.md) and the [smoke banner](../arch/gfx1201/tests/smoke/kfd_smoke.asm#L20): [queue creation](../arch/gfx1201/runtime/kfd.asm#L653-L706) selects `KFD_QUEUE_TYPE_COMPUTE`, direct PM4, **not AQL**. gfx1151 provides precedents for topology, packaging and supervision, not compatible ISA, descriptor defaults, packet fields or cache policy. Re-derive these for gfx1030. Bad submissions can hang or reset the GPU; no hardware work before N3 authorization.

## Offline checks

On Linux x86-64 install GNU Make, Python 3, NASM ≥3, GCC (`gcc` and `g++` with C++20), GNU binutils (`as`, `ld`, `objdump`, `readelf`) and Linux userspace headers (`linux-api-headers` with KFD 1.23 and DRM headers). Use an AMDGPU-enabled LLVM toolchain with `llvm-mc`, `llvm-objdump`, `llvm-readobj` and `ld.lld`. Set `LLVM` to their **bin directory** (example: LLVM/LLD 23.1.5 in `/usr/bin`). Set `NASM=/path/to/nasm` if needed.

From the repository root, select an individual check or run the last command for all model-free checks through N8. `verify-blobs` does not need NASM. The N4 test client requires SSE4.1. Install OpenMP and PCRE2 development files for the reference checks. The NASM runner needs PCRE2 only at build time: Python `ctypes` loads host `libpcre2-8.so.0` with Unicode 17.0.0 to generate the splitter table, checking the Unicode version and property digest. No Vulkan SDK is required.

```sh
make -C arch/gfx1030 check-abi LLVM=/usr/bin
make -C arch/gfx1030 verify-blobs LLVM=/usr/bin
make -C arch/gfx1030 check-smoke LLVM=/usr/bin
make -C arch/gfx1030 check-vram LLVM=/usr/bin
make -C arch/gfx1030 check-ops LLVM=/usr/bin
make -C arch/gfx1030 check-parity LLVM=/usr/bin
make -C arch/gfx1030 check-runner LLVM=/usr/bin
make -C arch/gfx1030 check-bench LLVM=/usr/bin
make verify-gfx1030 LLVM=/usr/bin
```

The [root delegate](../Makefile) is opt-in, separate from `all` and `verify`. The [architecture build](../arch/gfx1030/Makefile) records tool paths, versions, hashes and AMDGPU flags under `arch/gfx1030/build/` in `host.json` and `llvm.json`. `check-fence` and `check-smoke` build but **never start** the live `build/fence` and `build/smoke` clients. They exercise the supervisor with synthetic logs and topology and a fixture syscall adapter in `build/lifecycle`, without accessing live sysfs, KFD or DRM. Smoke fixtures cover incorrect first and last words, output and code guard corruption, wrong ticket and timeout. The freestanding runtime link is for inspection only. No downloads, model or GPU are needed.

## N0 — Freeze the build and launch contract

The [kernel manifest](../arch/gfx1030/abi/kernels.json) and [generator](../arch/gfx1030/tools/genabi.py) define the launch contract. Dense kernel declarations are not executable model support.

Key dense entries by [op ID](../rdna2/ops.inc). Declare ordered symbols, source, local size, grid rule, LDS and kernarg bytes. One Argmax op owns two ordered symbols. Generate Make dependencies, NASM tables/offsets, MC constants and C++ layout assertions against [Args](../rdna2/engine.hpp). Each launch owns a distinct 64-byte record until completion: weights and arena GPU VAs (u64 at 0 and 8), eight u32 Args fields by value at 16, zeros at 48–63. Arena offsets count floats; `w` normally counts weight bytes but indexes V floats in Attention. Pass only the record address in `s[0:1]`; enable group X in `s2`, local X in `v0`.

Freeze Linux x86-64 SysV signatures in [kfd.inc](../arch/gfx1030/runtime/kfd.inc) and [kfd.h](../arch/gfx1030/runtime/kfd.h). Serialize calls: one live session per process, same GPU across sessions. `kfd_init` opens without submitting; `kfd_alloc` returns owned mappings through output records. `kfd_begin` reserves a batch, `kfd_emit` records only, `kfd_submit` publishes once and returns a fence through an output pointer, `kfd_wait` acquires completion, `kfd_close` drains and releases session resources. Return zero or negative errno in RAX; retain failure stage separately.

**Exit:** deterministic regeneration; reject duplicate IDs, unknown dense ops, offset drift and missing declared sources. Mark unavailable kernels explicitly.

## N1 — Assemble and verify gfx1030 blobs offline

The [index smoke kernel](../arch/gfx1030/tests/smoke/index.s) uses both X IDs. LLVM MC targets `amdgcn-amd-amdhsa`, `gfx1030`, `+wavefrontsize32`, code object v5. `ld.lld -shared --no-undefined` links the result. LLVM supplies encoding and `.amdhsa_kernel` descriptors. Retain aligned `incbin` packaging, not the [GFX12 NASM encoder](../arch/gfx1201/engines/qwen4/Makefile) or binaries.

The [gfx1030 packer](../arch/gfx1030/tools/mkblob.py) requires linked AMDGPU HSA ELF with `(e_flags & EF_AMDGPU_MACH) == 0x36`, bounded matching function and 64-byte `.kd` symbols, self-contained code and no outstanding relocations. Check Wave32, register enables and allocation, LDS, zero scratch and kernarg size. Rewrite only signed entry offset at `0x10` to 256; emit descriptor, zero padding and exact dword-aligned function extent at +256, excluding linker padding. Raw bytes lack ELF target identity: `build/k_index.json` binds the blob hash, checked ELF hash, target and symbol.

**Exit:** run the shared [decoder](../toolchain/verify/amdgpu.py) before publishing the blob and manifest, again on `--check`, and independently with `--arch gfx1030 --skip-desc 256 --objdump $(LLVM)/llvm-objdump`. Require complete decode ending in `s_endpgm`; reject unknown or wrong targets, invalid descriptors or skips, out-of-function branches, truncation, unknown instructions and embedded `s_code_end`. Review annotated disassembly for gfx10 load/use waits, store completion, EXEC/VCC dependencies and uniform barriers. Decode alone cannot prove hazard safety.

## N2 — Build and audit the queue offline

The [runtime](../arch/gfx1030/runtime/) accepts fence-only batches or the checked `k_index` image with 4 × 64 threads. The [queue tests](../arch/gfx1030/tests/queue/) exercise the NASM implementation offline. Review against these pinned sources, not an inherited startup stream:

- Linux v7.3: [KFD 1.23 UAPI](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/include/uapi/linux/kfd_ioctl.h), [amdkfd queue validation](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdkfd/kfd_queue.c) and [GC 10.3 register offsets](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/include/asic_reg/gc/gc_10_3_0_offset.h).
- Mesa 26.3.1: [gfx103 registers](https://gitlab.freedesktop.org/mesa/mesa/-/blob/fec8830e9c94b1d67f3d8469467d5529fb2978cd/src/amd/registers/gfx103.json), [PM4 packets](https://gitlab.freedesktop.org/mesa/mesa/-/blob/fec8830e9c94b1d67f3d8469467d5529fb2978cd/src/amd/registers/pkt3.json) and [barriers](https://gitlab.freedesktop.org/mesa/mesa/-/blob/fec8830e9c94b1d67f3d8469467d5529fb2978cd/src/amd/common/ac_barrier.c).

Audit requirements:

- Verify the pinned SHA-256 of the `kfd_ioctl.h` actually compiled into both the UAPI probe and lifecycle fixture. Compare ioctl numbers, sizes, offsets and flags against the probe; zero reserved fields. Check `GET_VERSION` before acquiring the render VM.
- Enumerate sparse topology nodes; require nonzero GPU ID, exact `100300`, matching DRM minor, opened device identity and PCI BDF. Reject ambiguity without explicit BDF, stale mappings and `100306`. [Host observations](RDNA2_FEASIBILITY.md#machine-and-model-fit), not selectors: `1002:73af` at `0000:03:00.0`, renderD128 gfx1030 versus renderD129 gfx1036.
- After the first successful `ACQUIRE_VM`, retain one `CLOEXEC` DRM descriptor for the process lifetime, even if later initialization fails. Closing KFD does not undo the [VM binding to that DRM file](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdkfd/kfd_chardev.c#L1068-L1078). On serial reinitialization, repeat discovery, require the bound GPU ID and minor and reacquire with the same file, not a reopened render node.
- Check SIMD/CU divisibility, single-XCC context-save and control-stack sizes, debugger allowance, alignment and overflow against Linux queue validation. Derive EOP, ring, pointer and doorbell geometry, including the returned offset within the doorbell mapping. **Linux warns that the [gfx10 control-stack cap of `0x7000`](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L507-L519) can be insufficient for PM4.** Matching topology is not proof of capacity; review the workload before N3. The AQL rationale does not apply.
- Give both command-processor rings [GPU execute permission](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c#L513-L524), even for fence-only queues. As in [Plasm](../arch/gfx1201/runtime/kfd.asm#L585-L603), use coherent GTT for PM4 and private VRAM for the 4 KiB end-of-pipe (EOP) ring. Do not CPU-map the EOP ring or grant execute permission to ordinary VRAM, pointer, signal or kernarg buffers.
- Track session descriptors, VA reservations, BO handles, CPU/GPU mappings including partial map counts, queue and doorbell separately. Drain, destroy the queue, then release dependencies in reverse order. Preserve the first cleanup failure separately from the operation error, including during discovery. An ioctl can fail copying results after changing driver state. If ownership, cleanup or completion is uncertain, quarantine the session: never recycle possibly live resources or reinitialize in that process.

**Exit:** `tests/queue/` exercises discovery fixtures, injected failure at each acquisition/release and real emitters into guarded RAM. Independently decode complete fence and dispatch streams against reviewed goldens from pinned Linux gfx10 register headers and Mesa gfx10 PM4 definitions/emission. Account for packet counts, SH initialization, program VA at blob +256, descriptor resources, Wave32, user data, dimensions, initiator, acquire/release scopes and fence destination. Reject unresolved fields, malformed descriptors and invalid spans.

Model monotonic producer/consumer progress in dwords. Reserve the whole submission including wrap padding, records and final fence before writing; never auto-kick. Force rollover, full ring and stalled consumer: bounded backpressure, no overwrite or partial publication. Join N1 using its checked smoke image. Audit both ordering paths:

- **GPU:** [AMD PAL’s gfx10.3 erratum](https://github.com/GPUOpen-Drivers/pal/blob/c5e800072a32f68b6ccc4422936d96167c6e0728/src/core/hw/gfxip/gfx9/gfx9CmdUtil.cpp#L379-L440) warns that `CS_PARTIAL_FLUSH` can return early with CWSR and CP feature version below 35. Do not assume firmware eligibility. Before every dispatch, including the first, emit an EOP `RELEASE_MEM` to a 32-bit ticket at signal +64, `WAIT_REG_MEM` for exact equality with the one-based launch ordinal, then `ACQUIRE_MEM`. Use `BOTTOM_OF_PIPE_TS` with forward GCR sequencing (`SEQ_FORWARD`, [bit 22](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/gfx_v10_0.c#L8727-L8734)) for both ticket releases and the separate final 64-bit fence.
- **Host:** at submit, clear the ticket and poison the final signal. Order those stores, kernargs and PM4 → `sfence` → 64-bit write pointer → `sfence` → 64-bit doorbell → `sfence`. Require exact final fence equality then `lfence` before reading results. Read-pointer progress is not completion.

**Review boundary.** Before hardware testing, ISA and runtime reviewers must jointly inspect the exact smoke ELF, blob manifest, annotated disassembly and emitted packet words against the pins above. Resolve every hazard, register and cache-ordering question before requesting authorization. Authorize each hardware stage separately; never chain stages automatically. Runtime owns N3–N4. N7’s CPU-only GGUF/tokenizer work can proceed independently. After N4, integration supplies the minimal N6 adapter for each N5 fixture before full N6 parity.

## N3 — Prove fence first, then GTT dispatch

### Fence-only runbook

**Do not run on an essential machine or rely on the GPU under test for recovery.** A bad packet can hang the display or the entire host. Killing the client cannot guarantee recovery. Fence-only approval does not establish that a particular host is safe.

1. Use a nonessential machine you can reboot or power-cycle. Save work and test independent access and recovery **before** starting. Stop competing GPU workloads. The supervisor holds `/tmp/qwen4-gpu.lock` exclusively across all starts; this lock only coordinates cooperating programs. If busy, stop; do not remove the lock.
2. Confirm the discrete gfx1030 PCI address against KFD topology and the DRM render node. Require access to `/dev/kfd`, that render node and the current boot's kernel journal (`journalctl -k -b`). Resolve recent GPU faults, resets or missing log access before proceeding.
3. After review and explicit fence-only authorization, export these variables for this invocation only. **An operator must make the recovery attestation; automation must not supply it.**

| Variable | Required value |
| --- | --- |
| `PLASM_FENCE_BDF` | The verified lowercase PCI address in `dddd:bb:dd.f` form, not a render minor or a copied example. |
| `PLASM_FENCE_APPROVAL` | `fence-only` |
| `PLASM_RECOVERY` | `ssh` from a live, independently tested remote SSH session, or `out-of-band` to attest that you tested independent recovery on this expendable host. A local terminal is not a recovery path. |

From the repository root, use only the supervised target. It runs offline verification first. Never launch `build/fence` directly.

```sh
make -C arch/gfx1030 hw-fence LLVM=/usr/bin
```

The [supervisor](../arch/gfx1030/tests/queue/supervise.py) starts 100 sequential fresh processes and queues, each submitting one eight-dword `RELEASE_MEM` into zero-poisoned coherent GTT. No shader runs. Before publication it checks the actual ring words, device, signal address, distinct 64-bit sequence and initial pointers, and saves the pre-submit JSON to disk. Require exact signal equality after host acquire, eight dwords published and clean teardown on **100/100** starts. Read-pointer movement is not completion.

The runtime wait is 2 s monotonic; each child has a 30 s wall limit including the handshake, then TERM and at most 5 s grace before KILL. The supervisor checks kernel journal continuity before initialization and publication, after each exit and at final settling. **Stop on the first error, timeout, mismatch, fault, reset or log gap.** Do not retry or automatically reset. Preserve evidence, diagnose the failure and restore host health before any new qualification attempt. Apply these rules to later hardware stages too.

The supervisor prints its private run directory under repository `build/gfx1030-fence/`, outside `arch/gfx1030/build/` and its `clean` target. Retain the complete directory: build hashes and tool/blob manifests, kernel and topology data, journal deltas, pre-submit packet and queue geometry, result and pointer snapshots, stderr, status and first mismatch. Compare any GPU fault page with the recorded buffer addresses in that process’s `before` record; separate allocations need not be adjacent. Treat logs and addresses as sensitive.

### GTT smoke runbook

**Require 100/100 clean fence starts on the intended host and device first.** Recheck the [fence-only safety prerequisites](#fence-only-runbook), including independent recovery, device identity, exclusive lock and journal access. Fence approval does not authorize shader dispatch. `hw-smoke` runs offline verification, not `hw-fence`. Never start `build/smoke` directly.

1. Run `make verify-gfx1030 LLVM=/usr/bin` from the repository root. Complete the joint ISA and runtime review above, including the [smoke harness](../arch/gfx1030/tests/queue/smoke.asm) and the exact live executable. Capture its digest **at review time** with `sha256sum arch/gfx1030/build/smoke`. Record the first field with the review, not a hash of the shader blob or fixture.
2. Obtain separate operator approval for that digest and PCI device. Supply the following environment only for this invocation. Do not compute approval from whatever binary happens to be present at launch. If the executable changes, stop for a new review.

| Variable | Required value |
| --- | --- |
| `PLASM_SMOKE_BDF` | Verified lowercase gfx1030 PCI address in `dddd:bb:dd.f` form. |
| `PLASM_SMOKE_APPROVAL` | `gtt-smoke` |
| `PLASM_SMOKE_SHA256` | The 64 lowercase hex digits recorded at review. The supervisor compares them with the executable snapshot before launch. |
| `PLASM_RECOVERY` | Operator attestation as above: `ssh` from a tested live remote session or `out-of-band` for tested independent recovery. Never automate this attestation. |

With those variables set, run only the supervised target from the repository root:

```sh
make -C arch/gfx1030 hw-smoke LLVM=/usr/bin
```

Each of 100 fresh processes creates a new queue for exactly one `k_index` dispatch and a distinct 64-bit fence. Before publication the child checks the 316-byte executable GTT image and its 4096-byte zero guard, the actual 64-byte kernarg record and a separate 4096-byte GTT output buffer filled with `0xa5a5a5a5`. The record contains only the output payload pointer at byte 8 and `0x1000` at byte 44; all other bytes are zero. The supervisor independently checks all 65 ring dwords (57 dispatch and ordering, eight fence), buffer separation, kernargs, device, sequence and initial state, including a zero ticket. It saves and syncs the evidence before granting publication.

Require exact fence completion and host acquire **before** reading results, ticket 1, write pointer and tail 65, unchanged image, code guard and kernargs, and intact 384-word guards on both sides of the payload. For **4 groups × 64 threads**, `i = 64*s2 + v0` must produce `3*i + 0x1000` at every index 0–255. Require clean teardown, zero exit and no extra output on every start.

Keep the entire private `build/gfx1030-smoke/` run directory under the repository root. Retain the same evidence as for fences, including the `smoke` digest in `sha256.json`, ELF/blob and tool metadata, topology, journal, each pre-submit record and result, and the first mismatch. Completed results include all 256 words even on mismatch; an uncompleted wait yields no payload. Apply the same deadlines and **stop on the first failure** rules as for fences, including log gaps. Never retry or reset automatically. Only `passed 100/100` qualifies this GTT diagnostic, not CPU-visible VRAM, model kernels or inference.

## N4 — Qualify CPU-visible VRAM

**Local RX 6900 XT (gfx1030): passed 20/20.** Across 3,840 batches (1,280 per size), 7,680 dispatches and 100 actual ring wraps, 1,347,747,840 bytes matched the CPU transform exactly by direct VRAM readback and another 1,347,747,840 bytes matched via GTT. The minimum observed increase in local VM resident VRAM was 2,068 KiB. Zero errors; clean kernel journal.

### Offline review

Run `make -C arch/gfx1030 check-vram LLVM=/usr/bin` from the root. It builds the live client but exercises the [supervisor](../arch/gfx1030/tests/queue/vram.py) with `build/vram_fixture`, not the device. The fixture simulates transfers from the emitted packets. [Negative cases](../arch/gfx1030/tests/queue/test_vram.py) include mapping, placement and range failures before publication, corrupt direct or copied data, guards, ticket, timeout, wrap progress and teardown. The fixture rejects a wrong HDP mapping token or failed map before publication. It poisons the emulated page before use and again at simulated completion to check both host operations and detect writes outside the first dword. Simulation cannot establish real residency or cache visibility.

Review the [shader](../arch/gfx1030/tests/smoke/vram.s), `build/k_vram.{so,bin,json}` under `arch/gfx1030`, disassembly, [launch harness](../arch/gfx1030/tests/queue/vram.asm), [client](../arch/gfx1030/tests/queue/vram.c) and actual packet stream together. Only the diagnostic build changes the 512 KiB ring to **16 KiB**. It does not generalize the N3 `k_index` contract or add a model operator.

| Active bytes | Groups × threads per dispatch | Iterations per thread | Byte stride |
| ---: | ---: | ---: | ---: |
| 256 | 1 × 64 | 1 | 256 |
| 4096 | 16 × 64 | 1 | 4096 |
| 1048576 | 64 × 64 | 64 | 16384 |

`k_vram` uses Wave32, no scratch or LDS, and at most 128 waves per dispatch. Review the N2 control-stack warning for this workload. Each distinct 64-byte record holds source and destination VAs at offsets 0 and 8, iteration count at 32, byte stride at 36 and XOR mask at 44; the rest is zero. Each thread starts at byte `4*(64*s2 + v0)`. The first dispatch transforms weights into the disjoint arena with mask `0xa53cc35a`; the second copies that exact arena span to GTT with mask zero. Reject unowned, overflowing, out-of-request or wrong-domain spans before publishing either dispatch.

### Placement and ordering

Review the Linux v7.3 pins for [KFD BO creation and GPU mapping](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/amdgpu_amdkfd_gpuvm.c), [per-file memory accounting](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/amdgpu_fdinfo.c) and [VM BO accounting and page-table updates](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/amdgpu_vm.c).

- Request writable, non-executable `VRAM | PUBLIC` for weights and arena, not coherent GTT or private EOP memory. Require successful shared CPU mappings at the reserved VAs and GPU mappings on the selected device. Treat the CPU aperture as write-combining (WC), not coherent host RAM. The copy destination is non-executable coherent GTT. Each of these three allocations is 1 MiB + 8192 bytes, with the payload at +4096.
- Allocation flags and a working CPU pointer alone do not prove placement. Sample `/proc/self/fdinfo/<render-fd>` on the retained VM descriptor after queue initialization, before allocating the test buffers. Against that baseline require **both** `amd-requested-vram` and `drm-memory-vram` to increase by at least **2064 KiB** (two 1032 KiB buffers) before every publication, with `amd-evicted-vram` zero. The other new allocations are GTT. These are per-client samples, not system totals or a guarantee against later migration. Missing evidence, eviction or insufficient residency stops the run; never substitute GTT.
- CPU fences drain and order host stores, and shader cache operations cover GPU caches. Neither replaces **HDP flush and invalidation** on this discrete device. Require the KFD mapping and both operations below; stop immediately if unavailable. Retain the [N2 host publication fences](#n2--build-and-audit-the-queue-offline) and `mfence` before inspecting the actual stream.
- Before the producer, use the N2 forward EOP release, exact ticket-1 wait and full acquire, including instruction, scalar, vector, GL1 and GL2 invalidation. Before the consumer, repeat with ticket 2: finish producer stores, write back and invalidate GL2 before signaling the ticket, then wait and invalidate before dependent loads. There is **no host synchronization between dispatches**. Shader waits alone are insufficient. The final forward EOP release writes back results for system visibility before signaling the 64-bit fence. Require exact equality and host `lfence`, then the post-wait HDP operation below before inspecting or reusing data. Never read unacquired payloads on timeout.

#### Host data path (HDP)

After queue initialization and **before** the placement baseline, allocate one internal 4096-byte page with `MMIO_REMAP | WRITABLE | COHERENT` via the [KFD UAPI](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/include/uapi/linux/kfd_ioctl.h). Require a nonzero GPU ID ≤ 65535 and the [returned allocation token](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdkfd/kfd_chardev.c#L1212-L1259) to match the [v7.3 encoding](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdkfd/kfd_priv.h#L59-L81) `gpu_id << 46`. Use the **returned** offset on the KFD descriptor for the [uncached CPU mapping](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdkfd/kfd_chardev.c#L3734-L3807), shared and fixed inside its own reservation. Never map this page to the GPU, derive a BAR address, probe registers or use privileged access. Release the mapping and allocation in reverse acquisition order, including on failure.

Use only `KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL` at byte offset zero. Review Linux v7.3’s [GMC configuration](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/gmc_v10_0.c#L936), [NBIO remap](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/nbio_v2_3.c#L66-L72), [HDP flush](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/amdgpu_hdp.c#L51-L68) and [HDP 5.0 `FLUSH_INVALIDATE_CACHE` setting](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/hdp_v5_0.c#L199-L213). The same flush also invalidates the HDP cache; do not touch a second register.

Perform this sequence twice per batch while the queue is idle: **after** the WC upload and poison stores drain, before recording work; then **after** successful exact fence acquisition and `mfence`, before any result or guard comparison. Validate the session mapping and ownership of the first four bytes of the weights BO’s leading guard. Issue `sfence`, write one 32-bit zero to the remapped flush control, issue `mfence`, force a 32-bit read of that guard at the BO base (not the payload at +4096), then issue `mfence`. Ignore the read value. This passive same-device read drains the posted PCIe write without reading a control register. See Linux’s [device access ordering](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/Documentation/driver-api/device-io.rst), [register access](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/amdgpu_device.c#L845-L860) and [HDP handling](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdgpu/amdgpu_device.c#L6523-L6563).

### VRAM runbook

Require both N3 qualifications on the intended host and device. Recheck the [fence-only safety prerequisites](#fence-only-runbook), including tested independent recovery, device identity, journal continuity and exclusive lock. N3 approval does **not** authorize VRAM access. Do not chain hardware targets, repeat N3 automatically or run `build/vram` directly.

1. Run `make verify-gfx1030 LLVM=/usr/bin` from the root. At joint ISA/runtime review, record the first field of `sha256sum arch/gfx1030/build/vram` with the reviewed artifacts. Obtain separate operator approval for this exact executable and device. Never generate approval from a launch-time hash. A changed binary needs new review.
2. Supply these variables for this invocation only. The supervisor checks the reviewed digest against its private executable snapshot before launch.

| Variable | Required value |
| --- | --- |
| `PLASM_VRAM_BDF` | Verified lowercase gfx1030 PCI address in `dddd:bb:dd.f` form. |
| `PLASM_VRAM_APPROVAL` | `cpu-visible-vram` |
| `PLASM_VRAM_SHA256` | The 64 lowercase hex digits recorded at review, not the fixture or shader digest. |
| `PLASM_RECOVERY` | Operator only: `ssh` from a tested live remote session or `out-of-band` for tested independent recovery. Never automate. |

With those variables set, run only:

```sh
make -C arch/gfx1030 hw-vram LLVM=/usr/bin
```

**Exit: `passed 20/20`.** Require 20 fresh processes and queues, each reusing its allocations for 192 sequential batches: 64 rounds at each size in table order. For zero-based round `r`, input word `i` is `(i * 0x9e3779b9) ^ ((r >> 1) * 0x10204081)` modulo 32 bits, complemented on odd rounds. Poison arena, copy and the 4096 bytes immediately before and after each active payload with `0xa5`.

- After initialization authorization (`A`), require a separate grant (`G`) per batch. Before each grant check the journal, fixed geometry and addresses, placement, both actual records, zero signal and ticket, and every packet word. Require `hdp_flushed: true` and an unchanged, page-aligned `hdp_va` disjoint from every other allocation in each `before` record. Sync evidence to disk before publication. Each distinct 64-bit fence uses a common nonzero high half and low half `(start - 1)*192 + r + 1` for starts 1–20.
- Publish once per pair: 57 + 57 dispatch/order dwords and eight fence dwords. Reserve 144 dwords; when fewer remain, verify the 70-dword `0xffff1000` NOP suffix and restart at offset zero. Require five physical wraps of the 4096-dword ring at rounds 33, 66, 99, 132 and 165, absolute write-pointer progression and observed read-pointer progress modulo the ring. Neither pointer proves completion.
- After acquire require `hdp_invalidated: true` in the round result, ticket 2, unchanged code, 4096-byte zero code guard, records, weights and all payload guards. Compare **both** direct mapped arena and GTT copy byte-for-byte with the independent CPU transform, not just with each other. Require clean teardown, zero exit and no unexpected output on every start.

Apply the N3 deadlines and first-failure stop rules, including faults, resets and log gaps. No retry or automatic reset. Preserve the entire private repository `build/gfx1030-vram/` run directory, including `sha256.json`, manifests, topology, journal, per-start evidence (`001`–`020`), first mismatch, stderr and final status. A fixture pass or partial run does not qualify VRAM. This is not a bandwidth or inference benchmark.

Keep executable code in GTT after N4, weights and arena in qualified VRAM, kernargs and completion in coherent GTT. From first smoke onward, allocate **4096 zero bytes immediately after each code blob**, separate from kernargs, following the [optimization playbook](OPTIMIZATION_PLAYBOOK.md). Exclude this guard from disassembly.

## N5 — Qwen3-0.6B Wave32 kernels

The [nine kernels](../arch/gfx1030/kernels/qwen3/) use one 32-lane wave per group, FP32 activations, accumulation and transcendentals, fixed reduction trees, restored full EXEC and neutral tails. Review waits for scalar arguments and lane exchanges (`lgkmcnt`), vector loads (`vmcnt`) before use and stores (`vscnt`) before completion. Retain N4 inter-dispatch ordering.

1. **Add, Swiglu:** tile `n` by 32, mask before memory access, load both operands before overwriting either alias. Compute `x+y` or `x*sigmoid(x)*y`; include 257 elements and both destinations.
2. **Embed, Gemv:** consume original GGUF Q8_0. Each 34-byte block has an FP16 scale then 32 signed bytes; use halfword/byte loads safe at alternating alignments, convert to FP32. Embed selects row `pos`, one group/block. Gemv assigns one group/output row (`m`); lanes traverse `n/32` blocks by column, FMA with `x`, reduce, lane zero stores. Cover 256-wide fixtures, 1024/2048/3072 inputs and tied 151936-row output.
3. **Norm, Rope:** one group/vector (`m`). Reduce squares over `n=1024` or 128 before writing `x*rsqrt(mean_square+1e-6)*weight` with shared FP32 weights. Rotate NeoX half-pairs in place, reading both first; angle `pos*1000000^(-2i/n)` radians, convert to turns for ISA trig. Check small RMS and late positions.
4. **Attention:** one group/query head `h`, KV head `floor(h*aux/m)`. Stream times `0..pos` inclusive; `y,w` are K,V float offsets with time stride `aux*n`. Reduce Q·K divided by √n; use online stable softmax, rescaling denominator and lane-owned V sums when the maximum rises. Cover 8:2×64 and 16:8×128 through length 2048.
5. **Argmax:** 128 groups scan grid-strided logits; store winning float IDs at `dst+1..dst+128`. One dependent group rereads candidate scores and writes `dst`. Compare ordered FP32 bit keys preserving subnormals, canonicalize signed zeros, prefer lower IDs. Any NaN or infinity dominates both reductions as sentinel `vocab`; never index it. Distinguish empty lanes from finite lowest.

### Operator runbook

**Local RX 6900 XT: five groups passed**, with 32 queues, 58 batches and 85 dispatches. Residency, guards, tickets, queue closures and kernel journal were clean. Require N3 and N4 on the intended host and device. Recheck the [fence-only prerequisites](#fence-only-runbook), including independent recovery, device identity, continuous journal access and the exclusive lock. Neither prior approvals nor an offline pass authorize dispatch.

1. Run `make verify-gfx1030 LLVM=/usr/bin` from the root. Its `check-ops` target builds but does not run `arch/gfx1030/build/native-check`. It runs `dense_fixture` against the host dispatch path and synthetic [supervisor tests](../arch/gfx1030/tests/queue/test_ops.py), not the GPU. The native client pairs the independent [CPU fixtures](../rdna2/tests/check.cpp) with the gfx1030 backend only; no Vulkan fallback.
2. Jointly review all nine ELF images, raw blobs, manifests, disassembly, launch records and PM4 words. Record the first field of `sha256sum arch/gfx1030/build/native-check` at review. A changed executable requires fresh review; never derive approval from a launch-time hash.
3. Obtain explicit operator approval for **one** group, reviewed digest and device. Use the following order, inspecting each result before requesting the next approval. Do not loop, chain targets or invoke the client directly.

| Order | `PLASM_OPS_GROUP` | Operators | Live status |
| ---: | --- | --- | --- |
| 1 | `elementwise` | Add, Swiglu | Passed, peak absolute error `9.53674e-7` |
| 2 | `packed` | Embed, Gemv | Passed, exact |
| 3 | `heads` | Norm, Rope | Passed, peak absolute error `4.17233e-7` |
| 4 | `attention` | Attention | Passed, peak absolute error `5.96046e-8` |
| 5 | `argmax` | Both Argmax stages | Passed 27 batches, including nonfinite rejection and reuse |

For this invocation only, supply `PLASM_OPS_GROUP` from the table, `PLASM_OPS_APPROVAL=wave32-fixtures`, `PLASM_OPS_BDF` (verified lowercase `dddd:bb:dd.f`), `PLASM_OPS_SHA256` (64 reviewed lowercase hex digits) and `PLASM_RECOVERY=ssh` from a tested live remote session. Run only:

```sh
make -C arch/gfx1030 hw-ops LLVM=/usr/bin
```

**CWSR review.** A 151,936-group grid is not a safe bound on concurrent waves. For dense dispatches only, require `COMPUTE_RESOURCE_LIMITS = 64`: [Mesa’s gfx103 register layout](https://gitlab.freedesktop.org/mesa/mesa/-/blob/fec8830e9c94b1d67f3d8469467d5529fb2978cd/src/amd/registers/gfx103.json) places `WAVES_PER_SH` in bits 0–9 and [Mesa’s encoding](https://gitlab.freedesktop.org/mesa/mesa/-/blob/fec8830e9c94b1d67f3d8469467d5529fb2978cd/src/amd/common/ac_gpu_info.c#L2498-2535) uses waves directly on gfx1030. At 64 waves per shader array across eight arrays on Navi 21, the bound is 512 concurrent waves. Do not use the unrestricted diagnostic setting for dense grids. Linux warns that the [0x7000 control-stack cap](https://github.com/torvalds/linux/blob/c03c1a14507dfaf8b856c2608f9ac216021fc222/drivers/gpu/drm/amd/amdkfd/kfd_queue.c#L507-L519) can be insufficient for PM4 context save/restore; queue creation alone does not establish safety.

The [supervisor](../arch/gfx1030/tests/queue/ops.py) checks a private executable snapshot and authorizes initialization separately from publication. Before each grant, require placement evidence, zero signal and ticket, disjoint allocations and independent reconstruction of calls, grids, Argmax expansion, 64-byte slots and all packet words on the 512 KiB ring. Sync evidence before publication. Require exact fence and launch ticket, N4 HDP ordering, intact payload and code guards, clean queue closure, clean EOF, no stderr and a clean journal. Preserve the private `build/gfx1030-ops/` run directory including binary batches, protocol logs, fixture report and final status. Stop on the first error, mismatch, timeout, fault, reset or journal gap; no retry or automatic reset.

**Exit:** `passed 1/1` qualifies only the selected group. Require finite peak error `<1e-4`, exact winners, nonfinite rejection and successful reuse as applicable. All five groups must pass before session parity.

## N6 — Native comparison adapter and parity

[Session](../rdna2/engine.cpp) drives the [native adapter](../rdna2/gfx1030.cpp) with one weight upload and exactly `153984 + 57344*context` arena floats. Scratch is reused for query/attention, gate/up and logits; layer KV persists. The [NASM dispatcher](../arch/gfx1030/engines/qwen3/dispatch.asm) preflights a whole token before publication. Full logits take 479 launches. Greedy adds one Argmax call expanded to two launches (481 total, 30,784 kernarg bytes). Require one submission per token including ring wrap padding, no intermediate host waits and no fallback.

### Native parity results

The RX 6900 XT passed both supervised cases separately using native KFD/PM4, nine handwritten Wave32 shaders and a C++ comparison harness. Independent replay covered all 18,685 launches across 39 token batches. Guards, fences, queue closures and the kernel journal were clean.

**Sessions (context 6):** two serial sessions processed 11 + 2 batches (11 full, two greedy; 6,231 launches, two ring wraps). Reset versus fresh native was exact. Peak CPU/native error was `2.76566e-5`; greedy IDs matched, including mixed steps. Invalid IDs and context limits behaved as required.

**Logits (context 128):** raw prompt and forced suffix, then reset and chat, took 7 + 19 full batches (12,454 launches, six wraps). All 151,936 logits were finite at 8/8 checkpoints. All four implementations agreed on greedy IDs: `[12095, 13, 576]`, then `[9707, 0, 2585, 646, 358]`. Only the two reviewed tokenizer metadata warnings occurred.

| Comparison | Worst absolute error | Worst checkpoint RMSE |
| --- | ---: | ---: |
| CPU / gfx1030 | 2.19345e-5 | 4.95528e-6 |
| Expanded F32 / gfx1030 | 4.48227e-5 | 1.14833e-5 |
| Original Q8 / gfx1030 | 0.649903 | 0.159453 |
| Expanded F32 / CPU | 5.14984e-5 | 1.42148e-5 |
| Original Q8 / CPU | 0.649908 | 0.159455 |

### Native parity runbook

Start at the repository root in Bash. `make verify-gfx1030 LLVM=/usr/bin` exercises private-RAM graph and supervisor fixtures and builds `native-sessions` without running it. It needs neither GGUF nor llama.cpp. For review, capture the complete full and greedy batches with `arch/gfx1030/build/dense_fixture --capture-model`.

**Inputs.** Reuse the pinned files if available. Otherwise use the [model download](RDNA2_IMPLEMENTATION.md#run-qwen3-on-cpu-and-vulkan) only, stopping before Make. Require `Qwen/Qwen3-0.6B-GGUF` revision `23749fefcc72300e3a2ad315e1317431b06b590a`. For logits use llama.cpp `08c00f2becc85024ef5cb4d705e402bf9a65b0a0` (source archive SHA-256 `e5dba5c3333fcb8cf34e0f2412b71e1995c8ce00c380826edd31f2e0b10ea83a`). An extracted source tree suffices. Build in a separate clean directory; do not use or rebuild the Vulkan reference.

```bash
set -e
MODEL="$PWD/models/Qwen3-0.6B-Q8_0.gguf"
printf '%s  %s\n' 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 "$MODEL" | sha256sum -c -
LLAMA="$PWD/build/llama.cpp"
LLAMA_CPU="$PWD/build/llama-cpu"
unset LD_PRELOAD LD_LIBRARY_PATH
cmake -S "$LLAMA" -B "$LLAMA_CPU" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=OFF -DGGML_BACKEND_DL=OFF \
  -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF
cmake --build "$LLAMA_CPU" --target llama -j8
make -C arch/gfx1030 build/cpu-parity build/native-parity LLVM=/usr/bin \
  LLAMA="$LLAMA" LLAMA_CPU="$LLAMA_CPU"
PLASM_ORACLE_LOG="$PWD/build/cpu-oracle.log" OMP_NUM_THREADS=8 \
  arch/gfx1030/build/cpu-parity "$MODEL"
```

Require a clean CPU-only comparison before logits. Check the absolute RPATH to `$LLAMA_CPU/bin` and shared `llama`, `ggml`, `ggml-base` and `ggml-cpu` libraries; no GPU backends or plugins. Allow several GiB for F32 expansion. The CPU oracle uses FP32 KV without flash attention or offload.

**Before each live case**, require N3–N5 on the intended device and recheck [host interlocks](#fence-only-runbook), including tested SSH recovery, exclusive access and continuous journal coverage. Jointly review the exact executable, inputs, libraries, nine kernel images, disassembly, graph, slots, PM4 and supervision. Record the first field of `sha256sum` on the indicated binary at review, never at launch. Get separate explicit approval for that case, digest and verified lowercase PCI `BDF` (`dddd:bb:dd.f`). Set `BDF` and the corresponding digest variable below from the approval. Changes require fresh review. Never invoke a native client directly, loop or chain cases.

**1. Sessions** — review `arch/gfx1030/build/native-sessions` (`SESSIONS_SHA256`). Only the pinned model is needed for this case.

```bash
PLASM_PARITY_CASE=sessions PLASM_PARITY_APPROVAL=qwen3-0.6b PLASM_RECOVERY=ssh \
PLASM_PARITY_BDF="${BDF:?}" PLASM_PARITY_SHA256="${SESSIONS_SHA256:?}" \
make -C arch/gfx1030 hw-parity LLVM=/usr/bin MODEL="$MODEL" LLAMA="$LLAMA" LLAMA_CPU="$LLAMA_CPU"
```

Require `native sessions passed` and supervised `passed 1/1`. Inspect invalid capacities (0, 2049), invalid IDs and overflow without position changes, last slot, mixed full/greedy steps and reset versus a serial fresh session. Require finite full logits, CPU peak error ≤0.005 and exact greedy IDs. Inspect all evidence before seeking the next approval.

**2. Logits** — only after sessions pass, review `arch/gfx1030/build/native-parity` (`LOGITS_SHA256`) and independently review the four CPU oracle libraries. At review time, compute the separate library digest over the following ordered GNU `sha256sum` output (two spaces before each SONAME and a newline after each entry):

```bash
(
  set -o pipefail
  cd "$LLAMA_CPU/bin" || exit 1
  sha256sum libggml-base.so.1 libggml-cpu.so.1 libggml.so.1 libllama.so.1 | sha256sum
)
```

Record the first field as `ORACLE_SHA256`. Obtain new clearance for both digests and the device. Supply the approved literal digests separately, never recompute them at launch. `PLASM_PARITY_ORACLE_SHA256` is for logits only.

```bash
PLASM_PARITY_CASE=logits PLASM_PARITY_APPROVAL=qwen3-0.6b PLASM_RECOVERY=ssh \
PLASM_PARITY_BDF="${BDF:?}" PLASM_PARITY_SHA256="${LOGITS_SHA256:?}" \
PLASM_PARITY_ORACLE_SHA256="${ORACLE_SHA256:?}" \
make -C arch/gfx1030 hw-parity LLVM=/usr/bin MODEL="$MODEL" LLAMA="$LLAMA" LLAMA_CPU="$LLAMA_CPU"
```

Require `native parity passed` and supervised `passed 1/1`. Check tokenizer and chat IDs, then all 151,936 logits at eight checkpoints in one context-128 session: `The capital of France is` plus forced ` Paris.` (three), reset, nonthinking `Say hello.` plus four expanded-F32 greedy tokens (five). Require finite values, exact greedy IDs and peak/RMSE ceilings CPU/native 0.005/0.005, expanded F32 versus each 0.01/0.01, original Q8 versus each 2.0/0.25. Inspect the first failing position, worst logit ID and reference gap on divergence.

Inspect `oracle.log` for the two reviewed libllama warnings about classifying token 128247 (`</s>`), one per oracle (expanded F32 and original Q8). Any other warning fails the comparison.

**Both cases:** preserve the private repository `build/gfx1030-parity/` run directory with input hashes, manifests, `001/stdout.jsonl`, `001/batches.bin`, report, oracle log for logits and final status. Require unchanged inputs, independent reconstruction of every batch before publication, correct guards and tickets, clean closure and journal. Stop on any mismatch, error, timeout, fault, reset or log gap. Do not retry or advance.

## N7 — Ship a standalone NASM Qwen3 runner

### Standalone results

Three separately supervised cases passed on the RX 6900 XT (gfx1030). Fences, guards and teardown were clean. No faults or resets appeared across 61 journal checkpoints.

| Case | Batches | GPU launches | Ring wraps |
| --- | ---: | ---: | ---: |
| Forced replay | 26 | 12,454 | 6 |
| Raw CLI | 7 | 3,359 | 1 |
| Chat CLI | 19 | 9,111 | 4 |
| Total | 52 | 24,924 | 11 |

All eight replay checkpoints had 151,936 finite logits and identical greedy IDs across engines. Peak errors and RMSE matched the [N6 table](#native-parity-results) for CPU, expanded F32 and original Q8 versus native. CLI stdout and `--ids` stderr matched the CPU byte-for-byte: raw generated ` Paris. The` (leading space), chat generated `Hello! How can I`. Direct mode was not qualified. N8 performance has not been measured.

### Standalone build and CLI

From the repository root on Linux x86-64, use the [offline toolchain](#offline-checks). The [engine build](../arch/gfx1030/engines/qwen3/Makefile) produces `arch/gfx1030/build/qwen3_kfd`. The production CLI and supervised replay client are static ELF64 executables with embedded Wave32 images, no libc, C++ objects, Python, runtime PCRE2 or llama.cpp. The CLI needs no external executable at runtime. Both clients support one Qwen3-0.6B Q8_0 sequence at a time on gfx1030 only.

```bash
make -C arch/gfx1030/engines/qwen3 LLVM=/usr/bin
arch/gfx1030/build/qwen3_kfd --help
make -C arch/gfx1030 check-runner LLVM=/usr/bin
```

`check-runner` is model-free. It checks both ELF files for an interpreter, dynamic dependencies, undefined imports and executable stack, exercises help and argument errors, compares NASM calls and arguments with C++ session traces, and checks residency parsing and the replay supervisor with offline fixtures. The [graph and scratch layout](../rdna2/qwen3_graph.def) generate both C++ and NASM includes.

**Optional, still offline:** [download the pinned GGUF](RDNA2_IMPLEMENTATION.md#run-qwen3-on-cpu-and-vulkan) if needed. Use an absolute path because Make changes directory.

```bash
set -e
MODEL="$PWD/models/Qwen3-0.6B-Q8_0.gguf"
printf '%s  %s\n' 9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 "$MODEL" | sha256sum -c -
make -C arch/gfx1030 check-runner-model LLVM=/usr/bin MODEL="$MODEL"
arch/gfx1030/build/qwen3_kfd -m "$MODEL" -p 'The capital of France is' --ids -n 0
arch/gfx1030/build/qwen3_kfd -m "$MODEL" -p 'Say hello.' --chat --ids -n 0
```

The model check compares the NASM frontend with the C++ loader and tokenizer and exercises malformed files and CLI behavior. Positive-count offline generation uses a separate fixture executable, **not** a fallback in the production CLI. Before opening KFD, the runner maps the GGUF read-only, checks the fixed profile (310 tensors, tied head, Q8_0 weights, FP32 norms, 151,936 vocabulary entries and 151,387 merges), tokenizes and checks the context budget.

- `-h` or `--help` needs no model or device. Otherwise supply `-m MODEL` and a nonempty UTF-8 `-p PROMPT`. Raw mode adds no BOS. `--chat` wraps one non-thinking turn. The tokenizer uses the qwen2 splitter and ranked byte BPE.
- `-n COUNT` is the maximum new tokens (default **32**); `-c CONTEXT` sets capacity (1–2048, default 2048). Use unsigned decimal integers. Require `prompt_tokens + max(COUNT − 1, 0) ≤ CONTEXT`: the last prediction needs no feedback slot. `-n 0` stops after tokenization and validation.
- Generated bytes go to stdout. `--ids` writes `prompt:` and, when decoding, `generated:` IDs to stderr. Either stop ID (151645 or 151643) ends generation; include its ID but never its text. `--backend` is rejected.

**A positive count, including the default, runs directly on KFD.** Normal execution discovers the device and does not wait for supervisor grants. Direct live use requires separate explicit clearance, a nonessential host and tested independent recovery; it can hang or reset the GPU. Do not use direct execution for qualification. N6 results cover the C++ harness, not this runner.

### Standalone qualification

**Prepare the reference offline.** Follow [native parity inputs](#native-parity-runbook) through the clean CPU comparison, retaining `MODEL`, `LLAMA` and `LLAMA_CPU`. Run both runner checks above. Use a fresh private output directory and the same pinned CPU-only libraries, not the Vulkan build.

```bash
set -e
umask 077
REFDIR=$(mktemp -d "$PWD/build/qwen3-reference.XXXXXXXX")
REFERENCE="$REFDIR/reference.bin"
make -C arch/gfx1030 build/qwen3_reference LLVM=/usr/bin LLAMA="$LLAMA" LLAMA_CPU="$LLAMA_CPU"
PLASM_ORACLE_LOG="$REFDIR/oracle.log" OMP_NUM_THREADS=8 \
  arch/gfx1030/build/qwen3_reference "$MODEL" "$REFERENCE"
```

Require the N6 oracle policy, including the two reviewed token-128247 warnings only. Review the generator, library provenance, log and reference contents: 26 input IDs, eight predictions and decoded pieces, and eight complete sets of CPU, expanded-F32 and original-Q8 logits. No live oracle library is needed. At **review time only**, record the first field for each corresponding file:

```bash
sha256sum "$REFERENCE" arch/gfx1030/build/qwen3_replay arch/gfx1030/build/qwen3_kfd
```

**Before each individual case**, require N3–N6 on the intended GPU and repeat the [host interlocks](#fence-only-runbook). Require exclusive access, continuous kernel journal coverage and an independently tested live SSH recovery session. Only the operator can attest to recovery. Independently review the reference and exact client hashes, model, images, disassembly, graph, packets and supervisor. Obtain separate clearance for the case, verified lowercase PCI `BDF` and both digests. Set `REFERENCE_SHA256` and `REPLAY_SHA256` or `CLI_SHA256` from the approved literal values, **never by hashing at launch**. Changes require fresh review. Run only the authorized block; never loop, chain, bypass the supervisor or set its internal `PLASM_N7_SUPERVISED` flag yourself.

**1. Forced replay** (`qwen3_replay`):

```bash
PLASM_REPLAY_CASE=replay PLASM_REPLAY_APPROVAL=qwen3-0.6b PLASM_RECOVERY=ssh \
PLASM_REPLAY_BDF="${BDF:?}" PLASM_REPLAY_SHA256="${REPLAY_SHA256:?}" \
PLASM_REPLAY_REFERENCE_SHA256="${REFERENCE_SHA256:?}" \
make -C arch/gfx1030 hw-replay LLVM=/usr/bin MODEL="${MODEL:?}" REFERENCE="${REFERENCE:?}"
```

Require 26 full steps at capacity 128: seven raw, reset, then 19 chat. Reject invalid IDs without advancing. Compare all 151,936 finite logits at zero-based positions 4–6 and 14–18 respectively. Require exact greedy IDs and the [N6 peak/RMSE limits](#native-parity-runbook) unchanged. Inspect the worst errors and reference gap before seeking raw CLI clearance.

**2. Raw CLI** (`qwen3_kfd`, only after replay passes):

```bash
PLASM_REPLAY_CASE=raw PLASM_REPLAY_APPROVAL=qwen3-0.6b PLASM_RECOVERY=ssh \
PLASM_REPLAY_BDF="${BDF:?}" PLASM_REPLAY_SHA256="${CLI_SHA256:?}" \
PLASM_REPLAY_REFERENCE_SHA256="${REFERENCE_SHA256:?}" \
make -C arch/gfx1030 hw-replay LLVM=/usr/bin MODEL="${MODEL:?}" REFERENCE="${REFERENCE:?}"
```

Require `-p 'The capital of France is' --ids -n 3 -c 7`: five prompt IDs, four full steps and three greedy steps. Compare exact stderr IDs and stdout bytes with the reference before seeking chat clearance.

**3. Chat CLI** (`qwen3_kfd`, only after raw passes):

```bash
PLASM_REPLAY_CASE=chat PLASM_REPLAY_APPROVAL=qwen3-0.6b PLASM_RECOVERY=ssh \
PLASM_REPLAY_BDF="${BDF:?}" PLASM_REPLAY_SHA256="${CLI_SHA256:?}" \
PLASM_REPLAY_REFERENCE_SHA256="${REFERENCE_SHA256:?}" \
make -C arch/gfx1030 hw-replay LLVM=/usr/bin MODEL="${MODEL:?}" REFERENCE="${REFERENCE:?}"
```

Require `-p 'Say hello.' --chat --ids -n 5 -c 19`: 15 prompt IDs, 14 full steps and five greedy steps, again with exact IDs and bytes.

**Every case:** the supervisor must reconstruct and persist each batch before granting publication. Require matching token, position, mode, graph, bindings, resident VRAM, PM4, completion ticket and guards, then clean closure, EOF and journal. Retain each private repository `build/gfx1030-replay/` run directory, including manifests, `001/stdout.jsonl`, `001/batches.bin`, outputs, report and status, plus the reviewed reference and oracle log. Stop on any mismatch, error, timeout, fault, reset or log gap. Do not retry or advance. All three cases are required; none measures performance or establishes support for other models.

## N8 — Measure before tuning

**Passed 18/18 supervised processes.** For each of six inputs the [comparison supervisor](../arch/gfx1030/tests/compare.py) ran the static [NASM benchmark](../arch/gfx1030/tests/bench.asm) between two Vulkan controls, Plasm and pinned llama.cpp. All three clients agreed on **774/774 generated chat IDs** (first token plus 128 feedback steps per input), all short greedy sequences and every PP512 and TG128 endpoint.

The independent audit covered 5,078 native batches (4,232 full and 846 greedy), 2,434,054 launches and 1,266 ring wraps. All batches passed fence, ticket and guard checks. Across 5,551 kernel journal checks there were no GPU faults or resets.

N8 required a measured comparison, not a speed win. Neither native timing measures direct N7 CLI execution. See the [workload, timings and limitations](RDNA2_BENCHMARKS.md#n8--native-and-vulkan-comparison) and [sanitized benchmark evidence](../rdna2/benchmarks/qwen3-0.6b-q8_0-native.json).

### Benchmark runbook

**Offline, from the repository root in Bash:** `make verify-gfx1030 LLVM=/usr/bin` includes `check-bench`, which builds but does not launch `qwen3_bench` on hardware. For the optional panel check, use the [pinned model and llama.cpp source](#native-parity-runbook), with absolute `MODEL` and `LLAMA` paths. Verify the source archive before building; a commit string in CMake is not proof of origin. Use the [Vulkan build dependencies](RDNA2_IMPLEMENTATION.md), not N6's CPU-only build. Start with a clean `$LLAMA/build`.

```bash
set -e
unset LD_PRELOAD LD_LIBRARY_PATH
cmake -S "${LLAMA:?}" -B "$LLAMA/build" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=ON -DGGML_BACKEND_DL=OFF \
  -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF \
  -DLLAMA_BUILD_COMMIT=08c00f2becc85024ef5cb4d705e402bf9a65b0a0 -DLLAMA_BUILD_NUMBER=0
cmake --build "$LLAMA/build" --target llama -j8
make -C arch/gfx1030 check-bench-model LLVM=/usr/bin MODEL="${MODEL:?}" LLAMA="$LLAMA"
```

To inspect the six validated inputs without GPU execution or approval, run `python3 -I arch/gfx1030/tests/compare.py --panel "$MODEL" "$LLAMA"`. This checks tokenization and seeded inputs, not placement, predictions or speed.

**Live prerequisites:** require N3–N7 on this RX 6900 XT and repeat the [host interlocks](#fence-only-runbook). Use a tested live SSH recovery session, exclusive access, continuous kernel journal coverage, performance profile and CPU governor, CPUs 0–7 available and ample private disk space for thousands of packet captures. Stop competing work. Require settled CPU load below 50%, mean GPU busy below 45%, available RAM ≥2 GiB, process RSS <8 GiB, board VRAM <14.5 GiB and no evictions. Missing or stalled telemetry stops the run: the supervisor denies further native grants and terminates an active Vulkan control rather than relying on stale samples.

**Placement:** before dispatch, require exactly one eligible Vulkan `1002:73af` device and match its PCI address to the approved BDF. Check process VRAM residency for every client. For pinned llama.cpp, require 29/29 layers offloaded **and** verify the allocation diagnostics: a 604.15 MiB Vulkan0 model buffer and a 157.65 MiB CPU mapping for the input embedding only. Reject any other tensor substitution. The layer count alone does not prove placement.

Live metadata collection requires an Arch-based host with the RADV package and a Git checkout of Plasm. Both `/usr/bin/pacman -Q vulkan-radeon` and `/usr/bin/git rev-parse HEAD` must succeed from the repository root.

The Vulkan controls use `LC_ALL=C`, `OMP_NUM_THREADS=8`, the account's home directory and the session's `XDG_RUNTIME_DIR` (default `/run/user/<uid>`). An absolute `XDG_CACHE_HOME` is preserved for normal Mesa cache use. Loader and driver overrides are not passed through.

Review the exact model, clients, supervisor, nine kernel images, disassembly, launch records and PM4. Check the [control adapter](../rdna2/bench.cpp), CMake cache and resolved shared libraries (`llama`, `ggml`, `ggml-base`, `ggml-cpu`, `ggml-vulkan`) under `$LLAMA/build/bin`. **At review time only**, record the two executable digests in this order:

```bash
sha256sum arch/gfx1030/build/qwen3_bench rdna2/build/bench
```

Obtain separate operator clearance for this 18-process panel, verified lowercase PCI `BDF` and both digests. Set `BENCH_SHA256` and `ADAPTER_SHA256` to the approved literal values. Never derive approval at launch; changes require fresh review. Only the operator may attest to recovery. Run once, without chaining hardware targets, starting clients directly or setting internal supervision flags:

```bash
PLASM_BENCH_APPROVAL=qwen3-0.6b PLASM_RECOVERY=ssh PLASM_BENCH_BDF="${BDF:?}" \
PLASM_BENCH_SHA256="${BENCH_SHA256:?}" PLASM_BENCH_ADAPTER_SHA256="${ADAPTER_SHA256:?}" \
make -C arch/gfx1030 hw-bench LLVM=/usr/bin MODEL="${MODEL:?}" LLAMA="${LLAMA:?}"
```

Initialization authorization is **not** permission to submit. Before every native grant, independently check the scheduled token, position, mode, graph, bindings, VRAM placement, ring progress, records and PM4; sync the evidence and check telemetry and journal. Require exact acquired fence and ticket, HDP ordering and intact guards. Check each reported greedy ID against the client result and its use as the next input where feedback is due. Require clean closure, EOF and journal. Stop on the first protocol or input error, invalid ID, timeout, fault, reset, log gap or failed safety check. No retry or automatic reset. A valid prediction differing between engines is numerical evidence: retain and disclose it, not a reason to substitute a reference token or discard a timing.

**Evidence:** retain the entire private repository `build/gfx1030-bench/` run directory even on failure, including `PLAN.md`, configuration and manifests, journal, telemetry, packets and outputs. For a complete `18/18` run, inspect `panel.json`, `metadata.json`, `ledger.jsonl` and `summary.json`. Set `RUN_DIR` to that directory. Revalidate and export the comparison offline, without opening a GPU:

```bash
python3 -I arch/gfx1030/tests/compare.py --analyze "${RUN_DIR:?}" > comparison.json
```

Use only successful export output for sharing; raw evidence includes sensitive addresses and host details. Completion alone establishes neither parity nor a speed win. Keep optimizations only after parity and repeatable target improvement (95% speedup interval above one) without material regressions.

## N9 — Scale dense first, then hybrid

Require N8 data, not a speed win. Pin/hash Qwen3-8B Q4_K_M; inventory formats, parameterize graph dimensions and untied head. Use checked 64-bit file offsets and GPU VAs; rebase weights per tensor, prove remaining relative offsets fit or version the ABI. Test across 4 GiB. Gate mixed-block rows before GEMV, then both models against frozen model-specific logits, greedy and reset fixtures.

Before `arch/gfx1030/engines/qwen4/`, prove [GSQ-RCO placement](RDNA2_FEASIBILITY.md#gsq-rco-which-model-to-target) with separate Qwen4-capable llama.cpp, identical hashed Q3_K_XXS trunk and Q8_0 PLE. Budget actual free VRAM, state, staging and host working set; stop on paging, allocation failure or fallback. Start routed banks 0–5 on CPU, not whole layers. NASM `ple.asm` maps BF16 embeddings and history-indexed PLE; `experts.asm` computes selected CPU banks. Fence activation/result exchanges before merging; never stream banks per token.

**Exit:** follow [state and routing gates](RDNA2_IMPLEMENTATION.md#phase-6--implement-qwen4-in-dependency-order): compare PLE injections, GDN history/state, QSA cache/indices, router ties, weights, shared paths, Q2_0/Q2_K/Q3_K/Q4_K experts and Q5_K head. Require identical-prefix logits and greedy parity across placement boundaries, chunking and reset, stable residency and predeclared held-out quality bounds before overlap. BF16 PLE is a separate quality experiment.
