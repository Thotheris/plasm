"""Authorize one reviewed Qwen3 comparison, one complete token batch at a time."""

import os
import secrets
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph
import ops
import oracle
import supervise as gate
from fence_host import host_guard

RUNS = gate.ARCH.parents[1] / "build/gfx1030-parity"
CLIENTS = {"sessions": "native-sessions", "logits": "native-parity"}
FULL, GREEDY = 479, 481  # Launches, including the two Argmax stages.


def _full(steps):
    return tuple((pos, FULL) for pos in range(steps))


# Context and ordered queues of (position, launches). A reset never closes the queue.
SCHEDULES = {
    "sessions": (6, (_full(6) + _full(2) + ((0, GREEDY), (1, FULL), (2, GREEDY)), _full(2))),
    "logits": (128, (_full(7) + _full(19),)),
}


def _size(record, case):
    calls = gate.unsigned(record, "calls")
    launches = gate.unsigned(record, "launches")
    if case not in CLIENTS or not (
        (calls, launches) == (479, FULL) or (case == "sessions" and (calls, launches) == (480, GREEDY))
    ):
        raise RuntimeError(f"unapproved {case} batch: {calls} calls, {launches} launches")
    return ops._batch_size(calls, launches)


def _prove(record, raw, seq, gpu_id, minor, tail, blobs, case):
    if record.keys() != ops.BEFORE or len(raw) != _size(record, case):
        raise RuntimeError("invalid before record or binary size")
    calls = list(ops.CALL.iter_unpack(memoryview(raw)[: record["calls"] * ops.CALL.size]))
    position, context = graph.validate(
        calls, gate.unsigned(record, "weight_bytes"), gate.unsigned(record, "arena_floats")
    )
    if case == "logits" and context != SCHEDULES[case][0]:
        raise RuntimeError("expected context 128 for logits")
    end = ops._replay(record, raw, seq, gpu_id, minor, tail, blobs, calls)
    # Only Embed, Gemv and Norm use byte offsets into the uploaded weights.
    weights = tuple(call[4] for call in calls if call[0] in (0, 1, 2))
    return end, position, context, weights


def check_before(record, raw, seq, gpu_id, minor, tail, blobs, case):
    return _prove(record, raw, seq, gpu_id, minor, tail, blobs, case)[0]


def exchange(child, evidence, seq, gpu_id, minor, check_log, *, blobs, case):
    if case not in CLIENTS:
        raise RuntimeError("unknown parity case")
    context, queues = SCHEDULES[case]
    weights = None
    batches = 0
    with Path(evidence.name).with_name("batches.bin").open("xb") as binary:
        gate.authorize(child, check_log, b"A")
        for queue in queues:
            tail = 0
            fixed = None
            for position, launches in queue:
                record = gate.read_record(child, evidence)
                gate.expect(record, phase="before", launches=launches)
                raw = child.stdout.read(_size(record, case))
                binary.write(raw)
                tail, pos, capacity, offsets = _prove(record, raw, seq, gpu_id, minor, tail, blobs, case)
                if (pos, capacity) != (position, context):
                    raise RuntimeError(f"expected position/context {position}/{context}, got {pos}/{capacity}")
                if fixed is None:
                    fixed = {key: record[key] for key in ops.FIXED}
                else:
                    gate.expect(record, **fixed)
                if weights is None:
                    weights = offsets
                elif offsets != weights:
                    raise RuntimeError("model tensor offsets changed")

                binary.flush()
                os.fsync(binary.fileno())
                os.fsync(evidence.fileno())
                gate.authorize(child, check_log, b"G")
                ops.check_acquired(gate.read_record(child, evidence), seq, launches, tail)
                seq += 1
                batches += 1

            record = gate.read_record(child, evidence)
            if record.keys() != {"phase", "batches"}:
                raise RuntimeError("expected queue teardown")
            gate.expect(record, phase="closed", batches=len(queue))

        record = gate.read_record(child, evidence)
        if record.keys() != {"phase", "sessions", "batches"}:
            raise RuntimeError("expected done record")
        gate.expect(record, phase="done", sessions=len(queues), batches=batches)
    child.stdin.close()
    os.fsync(evidence.fileno())
    gate.finish(child, evidence, binary=True)


def qualify(command, directory, bdf, gpu_id, minor, check_log, cancel, *, case, model, cpu):
    if command != [directory / CLIENTS[case]]:
        raise RuntimeError("wrong executable for parity case")
    (directory / "case").write_text(case + "\n")
    blobs = [(directory / f"{symbol}.bin").stat().st_size for symbol in ops.KERNELS]
    report = directory / "report.txt"
    log = directory / "oracle.log"
    env = {"OMP_NUM_THREADS": "8", "PLASM_NATIVE_REPORT": str(report)}
    if case == "logits":
        env["PLASM_ORACLE_LOG"] = str(log)
    with oracle.inputs(directory, model, cpu, case) as absolute_model:
        seq = ((secrets.randbits(32) or 1) << 32) | 1
        gate.run_one(
            [*command, "--gfx1030", absolute_model],
            directory / "001",
            bdf,
            seq,
            gpu_id,
            minor,
            check_log,
            cancel,
            exchange_fn=partial(exchange, blobs=blobs, case=case),
            timeout=240,
            binary=True,
            env=env,
        )
    text = report.read_text()
    if case == "logits":
        messages = log.read_bytes()
        warnings = [line for line in text.splitlines() if line.startswith("oracle warnings=")]
        if warnings != ["oracle warnings=2"] or messages.count(b"[WARN]") != 2 or b"[ERROR]" in messages:
            raise RuntimeError("unexpected oracle warnings or errors")
        if text.count("position=") != 8:
            raise RuntimeError("incomplete checkpoint report")
        for label in ("CPU/gfx1030", "F32/CPU", "F32/gfx1030", "Q8/CPU", "Q8/gfx1030"):
            if text.count(f"{label} max_abs=") != 8:
                raise RuntimeError(f"missing {label} comparisons")
        marker = "native parity passed"
    else:
        marker = "native sessions passed"
    if "max_abs=" not in text or not text.endswith(f"\n{marker}\n"):
        raise RuntimeError(f"incomplete {case} report")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: parity.py MODEL LLAMA_CPU")
    case = os.environ.get("PLASM_PARITY_CASE")
    if case not in CLIENTS:
        raise SystemExit("PLASM_PARITY_CASE must be sessions or logits")
    if os.environ.get("PLASM_RECOVERY") != "ssh":
        raise SystemExit("hw-parity requires PLASM_RECOVERY=ssh")
    model, cpu = sys.argv[1:]
    if not Path(model).is_absolute() or (case == "logits" and not Path(cpu).is_absolute()):
        raise SystemExit("absolute MODEL and (for logits) LLAMA_CPU required")
    gate.supervise(
        "parity",
        "qwen3-0.6b",
        RUNS,
        1,
        host_guard,
        partial(qualify, case=case, model=model, cpu=cpu),
        snapshot_fn=ops.snapshot,
        executable_name=CLIENTS[case],
    )


if __name__ == "__main__":
    main()
