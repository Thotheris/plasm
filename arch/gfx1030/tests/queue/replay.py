"""Supervise one reviewed NASM full-logit replay or one greedy CLI invocation."""

import json
import os
import re
import secrets
import stat
import struct
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ops
import oracle
import parity
import reference
import supervise as gate
from fence_host import host_guard

RUNS = gate.ARCH.parents[1] / "build/gfx1030-replay"
CLIENTS = {"replay": "qwen3_replay", "raw": "qwen3_kfd", "chat": "qwen3_kfd"}
# Prompt, forced-input slice (including feedback), checkpoint slice.
CLI = {
    "raw": ("The capital of France is", slice(0, 7), slice(0, 3)),
    "chat": ("Say hello.", slice(7, 26), slice(3, 8)),
}
BEFORE = struct.Struct("<49Q")
FIELDS = [
    "seq",
    "launches",
    "calls",
    "pad",
    "resident_kib",
    "requested_kib",
    "hdp_va",
    "signal_va",
    "signal",
    "ticket",
    "wptr",
    "rptr",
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
]
ACQUIRED = struct.Struct("<7Q")
CLOSED = struct.Struct("<Q")


def _frame(child, evidence, layout):
    raw = child.stdout.read(layout.size)
    if len(raw) != layout.size:
        gate._unexpected(evidence, raw, binary=True)
        raise RuntimeError(f"incomplete wire frame: {len(raw)} of {layout.size} bytes")
    return layout.unpack(raw)


def _record(evidence, phase, **fields):
    record = dict(phase=phase, **fields)
    evidence.write((json.dumps(record) + "\n").encode("ascii"))
    evidence.flush()
    return record


def _schedule(case, ref):
    if case not in CLIENTS or len(ref.ids) != 26 or len(ref.greedy) != 8:
        raise RuntimeError("invalid replay case or reference length")
    if case == "replay":
        context, queues = parity.SCHEDULES["logits"]
        return context, queues[0], ref.ids
    _, inputs, checkpoints = CLI[case]
    tokens = ref.ids[inputs]
    generated = ref.greedy[checkpoints]
    prefill = len(tokens) - len(generated)
    if tokens[prefill + 1 :] != generated[:-1]:
        raise RuntimeError(f"{case} input does not follow greedy predictions")
    steps = tuple((pos, parity.FULL if pos < prefill else parity.GREEDY) for pos in range(len(tokens)))
    return len(tokens), steps, tokens


def exchange(child, evidence, seq, gpu_id, minor, check_log, *, blobs, case, ref):
    context, steps, tokens = _schedule(case, ref)
    proof = "logits" if case == "replay" else "sessions"
    payload = struct.pack("<26I", *tokens) if case == "replay" else b""
    schedule = ((pos, launches, token) for (pos, launches), token in zip(steps, tokens, strict=True))
    _exchange(child, evidence, seq, gpu_id, minor, check_log, blobs, proof, context, schedule, payload)


def _exchange(child, evidence, seq, gpu_id, minor, check_log, blobs, proof, context, steps, payload, on_greedy=None):
    """Prove each input and batch before granting it; consume any prediction before advancing steps."""
    fixed = weights = None
    tail = batches = 0
    with Path(evidence.name).with_name("batches.bin").open("xb") as binary:
        gate.authorize(child, check_log, b"A")
        if payload:
            if child.stdin.write(payload) != len(payload):
                raise RuntimeError("short forced input write")
            child.stdin.flush()

        for position, launches, token in steps:
            words = _frame(child, evidence, BEFORE)
            record = _record(
                evidence,
                "before",
                **dict(zip(FIELDS, words[:31], strict=True)),
                code=list(words[31:40]),
                blobs=list(words[40:]),
            )
            # Bound the read by the approved schedule, never a client count.
            calls = 479 if launches == parity.FULL else 480
            gate.expect(record, calls=calls, launches=launches)
            raw = child.stdout.read(ops._batch_size(calls, launches))
            binary.write(raw)
            tail, pos, capacity, offsets = parity._prove(record, raw, seq, gpu_id, minor, tail, blobs, proof)
            if (pos, capacity) != (position, context):
                raise RuntimeError(f"expected position/context {position}/{context}, got {pos}/{capacity}")
            if ops.CALL.unpack_from(raw)[7] != token:
                raise RuntimeError(f"wrong input token at position {position}")
            if fixed is None:
                fixed = {key: record[key] for key in ops.FIXED}
                weights = offsets
            else:
                gate.expect(record, **fixed)
                if offsets != weights:
                    raise RuntimeError("model tensor offsets changed")

            binary.flush()
            os.fsync(binary.fileno())
            os.fsync(evidence.fileno())
            gate.authorize(child, check_log, b"G")
            completed, signal, ticket, wptr, end, rptr, guards = _frame(child, evidence, ACQUIRED)
            acquired = _record(
                evidence,
                "acquired",
                seq=completed,
                signal=signal,
                ticket=ticket,
                wptr=wptr,
                tail=end,
                rptr=rptr,
                guards_ok=guards == 1,
            )
            ops.check_acquired(acquired, seq, launches, tail)
            if launches == parity.GREEDY and on_greedy is not None:
                on_greedy(seq)
            seq += 1
            batches += 1

        (count,) = _frame(child, evidence, CLOSED)
        gate.expect(_record(evidence, "closed", batches=count), batches=batches)
    child.stdin.close()
    os.fsync(evidence.fileno())
    gate.finish(child, evidence, binary=True)


def _exact(path, expected):
    if path.stat().st_size != len(expected) or path.read_bytes() != expected:
        raise RuntimeError(f"unexpected {path.name} bytes")


def check_output(case, ref, result, ids, report):
    if case == "replay":
        _exact(ids, b"")
        ref.compare(result, report)
    elif case in CLI:
        _, inputs, checkpoints = CLI[case]
        generated = ref.greedy[checkpoints]
        prompt = ref.ids[inputs][: 1 - len(generated)]
        lines = f"prompt: {' '.join(map(str, prompt))}\ngenerated: {' '.join(map(str, generated))}\n"
        _exact(ids, lines.encode("ascii"))
        _exact(result, b"".join(ref.pieces[checkpoints]))
        with report.open("x") as stream:
            stream.write(f"{case}: exact IDs and output bytes\n{lines}")
    else:
        raise RuntimeError("unknown replay case")
    if not report.stat().st_size:
        raise RuntimeError("empty replay report")


def qualify(command, directory, bdf, gpu_id, minor, check_log, cancel, *, case, model, path, sha):
    if command != [directory / CLIENTS[case]]:
        raise RuntimeError("wrong executable for replay case")
    (directory / "case").write_text(case + "\n")
    ref = reference.load(path, sha)
    with (directory / "reference.json").open("x") as stream:
        json.dump({"path": str(path), "sha256": sha, "ids": ref.ids, "greedy": ref.greedy}, stream)
        stream.write("\n")
    blobs = [(directory / f"{symbol}.bin").stat().st_size for symbol in ops.KERNELS]
    run = directory / "001"
    result, ids = run / "result", run / "ids"
    with oracle.inputs(directory, model, "", "sessions") as pinned:
        if case == "replay":
            args = [pinned]
        else:
            prompt, inputs, checkpoints = CLI[case]
            args = ["-m", pinned, "-p", prompt]
            if case == "chat":
                args.append("--chat")
            args.extend(["--ids", "-n", str(len(ref.greedy[checkpoints])), "-c", str(len(ref.ids[inputs]))])
        seq = ((secrets.randbits(32) or 1) << 32) | 1
        gate.run_one(
            [*command, *args, result, ids],
            run,
            bdf,
            seq,
            gpu_id,
            minor,
            check_log,
            cancel,
            exchange_fn=partial(exchange, blobs=blobs, case=case, ref=ref),
            timeout=240,
            binary=True,
            env={"PLASM_N7_SUPERVISED": "1"},
        )
    _private_outputs(result, ids)
    check_output(case, ref, result, ids, directory / "report.txt")


def _private_outputs(*paths):
    for output in paths:
        info = output.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_nlink != 1:
            raise RuntimeError(f"expected private output file: {output}")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: replay.py MODEL REFERENCE")
    case = os.environ.get("PLASM_REPLAY_CASE")
    if case not in CLIENTS:
        raise SystemExit("PLASM_REPLAY_CASE must be replay, raw or chat")
    if os.environ.get("PLASM_RECOVERY") != "ssh":
        raise SystemExit("hw-replay requires PLASM_RECOVERY=ssh")
    model, path = map(Path, sys.argv[1:])
    if not model.is_absolute() or not path.is_absolute():
        raise SystemExit("absolute MODEL and REFERENCE required")
    sha = os.environ.get("PLASM_REPLAY_REFERENCE_SHA256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        raise SystemExit("reviewed lowercase PLASM_REPLAY_REFERENCE_SHA256 required")
    gate.supervise(
        "replay",
        "qwen3-0.6b",
        RUNS,
        1,
        host_guard,
        partial(qualify, case=case, model=model, path=path, sha=sha),
        snapshot_fn=ops.snapshot,
        executable_name=CLIENTS[case],
    )


if __name__ == "__main__":
    main()
