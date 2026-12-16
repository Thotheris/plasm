"""Independently replay each unpublished Wave32 fixture batch before granting it."""

import hashlib
import json
import os
import secrets
import struct
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise as gate
from fence_host import host_guard

RUNS = gate.ARCH.parents[1] / "build/gfx1030-ops"
RING_DW = 131072
U64 = (1 << 64) - 1
CALL = struct.Struct("<9I")
SLOT = struct.Struct("<QQ8I16x")
KERNELS = (
    "k_embed",
    "k_gemv",
    "k_norm",
    "k_rope",
    "k_attention",
    "k_add",
    "k_swiglu",
    "k_argmax_s1",
    "k_argmax_s2",
)
GROUPS = {"elementwise": {5, 6}, "packed": {0, 1}, "heads": {2, 3}, "attention": {4}, "argmax": {7}}
# Fields fixed for the lifetime of a queue, including across ring wrap.
FIXED = frozenset(
    [
        "signal_va",
        "ptrs_va",
        "args_va",
        "eop_va",
        "cwsr_va",
        "ring_va",
        "ring_bytes",
        "queue_id",
        "gpu_id",
        "minor",
        "cwsr_size",
        "ctl_stack_size",
        "cwsr_total",
        "kfd_major",
        "kfd_minor",
        "doorbell_va",
        "weights_va",
        "arena_va",
        "weight_bytes",
        "arena_floats",
        "hdp_va",
        "code",
        "blobs",
    ]
)
BEFORE = FIXED.union(
    ["phase", "seq", "launches", "calls", "signal", "ticket", "wptr", "rptr", "resident_kib", "requested_kib", "pad"]
)
ACQUIRED = frozenset(["phase", "seq", "signal", "ticket", "wptr", "tail", "rptr", "guards_ok"])


def _batch_size(calls, launches):
    return CALL.size * calls + SLOT.size * launches + (57 * launches + 8) * 4


def _size(record):
    calls = gate.unsigned(record, "calls", 512)
    launches = gate.unsigned(record, "launches", 512)
    if calls != 1 or not launches:
        raise RuntimeError("expected one nonempty fixture call")
    return _batch_size(calls, launches)


def _check_sizes(blobs):
    if len(blobs) != len(KERNELS) or any(type(n) is not int or not 256 < n <= 4096 or n % 4 for n in blobs):
        raise RuntimeError("invalid Wave32 image lengths")


def _placement(record, blobs):
    code = record["code"]
    if type(code) is not list or len(code) != len(KERNELS):
        raise RuntimeError("expected all nine Wave32 images")
    _check_sizes(blobs)
    gate._words(record, "blobs", blobs)
    weights = gate.unsigned(record, "weight_bytes")
    arena = gate.unsigned(record, "arena_floats", gate.U32 // 4) * 4
    if not weights or not arena:
        raise RuntimeError("empty VRAM payload")
    weights = ((weights + 4095) & -4096) + 8192
    arena = ((arena + 4095) & -4096) + 8192
    for key in ("resident_kib", "requested_kib"):
        if gate.unsigned(record, key, U64) < (weights + arena) // 1024:
            raise RuntimeError(f"insufficient {key} for guarded VRAM payloads")

    queue = dict(record, code_va=code[0])
    spans = [("weights_va", 4096, weights), ("arena_va", 4096, arena), ("hdp_va", 0, 4096)]
    for symbol, va in zip(KERNELS[1:], code[1:]):
        queue[symbol] = va
        spans.append((symbol, 0, 8192))
    gate._shader_spans(queue, spans)
    return queue


def _grids(op, args):
    n, m = args[4:6]
    if op == 7:
        return (128, 1)
    if op in (5, 6):
        return ((n + 31) // 32,)
    if op == 0:
        if n % 32:
            raise RuntimeError("partial Q8 block")
        return (n // 32,)
    return (m,)


def check_before(record, raw, seq, gpu_id, minor, tail, blobs, group):
    if record.keys() != BEFORE or len(raw) != _size(record):
        raise RuntimeError("invalid before record or binary size")
    call = CALL.unpack_from(raw)
    op = call[0]
    if group not in GROUPS or op not in GROUPS[group]:
        raise RuntimeError(f"op {op} not approved for {group}")
    return _replay(record, raw, seq, gpu_id, minor, tail, blobs, [call])


def _replay(record, raw, seq, gpu_id, minor, tail, blobs, calls):
    """Reconstruct one contiguous submission after validating its call schedule."""
    if not 0 < seq <= U64 or not seq >> 32 or not seq & gate.U32:
        raise RuntimeError("invalid fence sequence")
    gate._queue(record, seq, gpu_id, minor, RING_DW * 4)
    gate.unsigned(record, "rptr")  # Progress only, never completion.
    launches = len(calls) + (calls[-1][0] == 7)
    remaining = RING_DW - tail % RING_DW
    pad = remaining if remaining < 64 * launches + 16 else 0
    gate.expect(record, launches=launches, ticket=0, wptr=tail, pad=pad)
    queue = _placement(record, blobs)
    slots = CALL.size * len(calls)
    packets = slots + launches * SLOT.size
    index = 0
    for op, *args in calls:
        slot = SLOT.pack(record["weights_va"], record["arena_va"], *args)
        for stage, groups in enumerate(_grids(op, args)):
            if not 1 <= groups <= 151936:
                raise RuntimeError(f"invalid grid {groups}")
            if not raw.startswith(slot, slots + SLOT.size * index):
                raise RuntimeError(f"kernarg mismatch at slot {index}")
            queue["code_va"] = record["code"][op + stage]
            dispatch = gate._dispatch(
                queue, groups=groups, record=index, ticket=index + 1, local=32, resource=64, rsrc1=0x60AC0003
            )
            if not raw.startswith(struct.pack("<57I", *dispatch), packets + 57 * 4 * index):
                raise RuntimeError(f"packet mismatch at launch {index}")
            index += 1
    if index != launches or not raw.endswith(struct.pack("<8I", *gate._fence(record, seq))):
        raise RuntimeError("invalid dispatch count or final fence")
    end = tail + pad + 57 * launches + 8
    if not 0 <= tail < end <= U64:
        raise RuntimeError("invalid ring tail")
    return end


def check_acquired(record, seq, launches, tail):
    if record.keys() != ACQUIRED:
        raise RuntimeError("invalid acquired record")
    gate.expect(record, phase="acquired", seq=seq, signal=seq, ticket=launches, wptr=tail, tail=tail, guards_ok=True)
    gate.unsigned(record, "rptr")


def exchange(child, evidence, seq, gpu_id, minor, check_log, *, blobs, group):
    sessions = batches = current = tail = 0
    seen = set()
    fixed = {}
    with Path(evidence.name).with_name("batches.bin").open("xb") as binary:
        gate.authorize(child, check_log, b"A")
        while True:
            record = gate.read_record(child, evidence)
            if record.get("phase") == "done":
                if current or not sessions or record.keys() != {"phase", "sessions", "batches"}:
                    raise RuntimeError("missing queue teardown or invalid done record")
                gate.expect(record, sessions=sessions, batches=batches)
                if seen != GROUPS[group]:
                    raise RuntimeError(f"incomplete {group} coverage: {seen}")
                break
            if record.get("phase") == "closed":
                if not current or record.keys() != {"phase", "batches"}:
                    raise RuntimeError("unexpected queue teardown")
                gate.expect(record, batches=current)
                sessions += 1
                current = tail = 0
                continue

            gate.expect(record, phase="before")
            raw = child.stdout.read(_size(record))
            binary.write(raw)
            tail = check_before(record, raw, seq, gpu_id, minor, tail, blobs, group)
            if current:
                gate.expect(record, **fixed)
            else:
                fixed = {key: record[key] for key in FIXED}
            binary.flush()
            os.fsync(binary.fileno())
            os.fsync(evidence.fileno())
            gate.authorize(child, check_log, b"G")
            check_acquired(gate.read_record(child, evidence), seq, record["launches"], tail)
            seen.add(CALL.unpack_from(raw)[0])
            seq += 1
            batches += 1
            current += 1
    child.stdin.close()
    os.fsync(evidence.fileno())
    gate.finish(child, evidence, binary=True)


def _verify_tools(host, llvm):
    gate.expect(llvm, cpu="gfx1030", amdgpu=True, features="+wavefrontsize32", code_object_version=5)
    for inventory, names in (
        (host, ("python", "nasm", "cxx")),
        (host["binutils"], ("as", "ld", "objdump", "readelf")),
        (llvm["tools"], ("llvm-mc", "llvm-objdump", "llvm-readobj", "ld.lld")),
    ):
        for name in names:
            tool = inventory[name]
            with Path(tool["path"]).open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            gate.expect(tool, sha256=digest)


def _verify_embedded(executable, images):
    # Bind the evidence to the reviewed executable, not just to the build
    # directory. dense_blobs precedes the first 256-aligned image by the
    # 9 relative offset/length pairs and at most 255 bytes of padding.
    start = executable.find(images[0])
    if start < 0 or start % 256:
        raise RuntimeError("missing first embedded image")
    size = 8 * len(images)
    for distance in range(size, size + 256, 4):
        table = start - distance
        if table < 0 or struct.unpack_from("<I", executable, table)[0] != distance:
            continue
        pos = start
        for i, image in enumerate(images):
            entry = struct.unpack_from("<II", executable, table + 8 * i)
            if entry != (pos - table, len(image)) or not executable.startswith(image, pos):
                break
            pos = (pos + len(image) + 255) & -256
        else:
            return
    raise RuntimeError("embedded Wave32 table or images do not match snapshot")


def snapshot(directory, bdf, recovery, client):
    gate.snapshot_system(directory, bdf, recovery)
    hashes = {}

    def capture(name):
        data = (gate.BUILD / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        (directory / name).write_bytes(data)
        return data

    def manifest(name):
        return json.loads(capture(name), object_pairs_hook=gate.unique_fields)

    executable = capture(client)
    _verify_tools(manifest("host.json"), manifest("llvm.json"))
    images = []
    for symbol in KERNELS:
        images.append(capture(f"{symbol}.bin"))
        capture(f"{symbol}.so")
        gate.expect(
            manifest(f"{symbol}.json"),
            symbol=symbol,
            target="gfx1030",
            blob_sha256=hashes[f"{symbol}.bin"],
            elf_sha256=hashes[f"{symbol}.so"],
        )
    _check_sizes([len(image) for image in images])
    _verify_embedded(executable, images)
    (directory / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return hashes[client]


def qualify(command, directory, bdf, gpu_id, minor, check_log, cancel, *, group):
    blobs = [(directory / f"{symbol}.bin").stat().st_size for symbol in KERNELS]
    (directory / "group").write_text(group + "\n")
    seq = ((secrets.randbits(32) or 1) << 32) | 1
    gate.run_one(
        [*command, "--gfx1030-ops", group],
        directory / "001",
        bdf,
        seq,
        gpu_id,
        minor,
        check_log,
        cancel,
        exchange_fn=partial(exchange, blobs=blobs, group=group),
        timeout=120,
        binary=True,
        env={**os.environ, "PLASM_NATIVE_REPORT": str(directory / "report.txt")},
    )


def main():
    if sys.argv[1:]:
        raise SystemExit("usage: ops.py")
    group = os.environ.get("PLASM_OPS_GROUP")
    if group not in GROUPS:
        raise SystemExit(f"PLASM_OPS_GROUP must be one of {', '.join(GROUPS)}")
    if os.environ.get("PLASM_RECOVERY") != "ssh":
        raise SystemExit("hw-ops requires PLASM_RECOVERY=ssh")
    gate.supervise(
        "ops",
        "wave32-fixtures",
        RUNS,
        1,
        host_guard,
        partial(qualify, group=group),
        snapshot_fn=snapshot,
        executable_name="native-check",
    )


if __name__ == "__main__":
    main()
