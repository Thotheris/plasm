"""Authorize each two-dispatch VRAM batch only after auditing its actual ring and BOs."""

import os
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise as gate
from fence_host import host_guard

RUNS = gate.ARCH.parents[1] / "build/gfx1030-vram"
STARTS = 20
ROUNDS = 192
RING_DW = 4096
BATCH_DW = 122
# Reserve 144 DW even though these two dispatches and the fence use only 122.
PER_LAP = 1 + (RING_DW - 144) // BATCH_DW
PADDING = RING_DW - PER_LAP * BATCH_DW
SHAPES = ((256, 1, 1), (4096, 16, 1), (1048576, 64, 64))
PAYLOADS = tuple((key, 4096, 1048576 + 8192) for key in ("weights_va", "arena_va", "copy_va"))
_SPANS = (*PAYLOADS, ("hdp_va", 0, 4096))


def _position(r):
    lap, index = divmod(r, PER_LAP)
    return lap * RING_DW + index * BATCH_DW


def _pointers(record, tail):
    gate.expect(record, wptr=tail, rptr=tail % RING_DW)


def _args(src, dst, iterations, stride, mask):
    words = [0] * 16
    words[0], words[1] = src & gate.U32, src >> 32
    words[2], words[3] = dst & gate.U32, dst >> 32
    words[8], words[9], words[11] = iterations, stride, mask
    return words


def check_before(record, seq, gpu_id, minor, r):
    size, groups, iterations = SHAPES[r // 64]
    pad = PADDING if r and r % PER_LAP == 0 else 0
    gate._queue(record, seq + r, gpu_id, minor, RING_DW * 4)
    gate.expect(record, round=r, bytes=size, pad=pad, ticket=0, blob_bytes=360)
    _pointers(record, _position(r) - pad)
    gate._shader_spans(record, _SPANS)
    gate.expect(record, hdp_flushed=True)
    for key in ("resident_kib", "requested_kib"):
        if gate.unsigned(record, key, (1 << 64) - 1) < 2064:
            raise RuntimeError(f"insufficient {key} for two guarded VRAM buffers")

    stride = groups * 64 * 4
    args = _args(record["weights_va"], record["arena_va"], iterations, stride, 0xA53CC35A)
    args += _args(record["arena_va"], record["copy_va"], iterations, stride, 0)
    gate._words(record, "kernarg", args)
    packet = gate._dispatch(record, groups=groups, record=0, ticket=1)
    packet += gate._dispatch(record, groups=groups, record=1, ticket=2)
    packet += gate._fence(record, seq + r)
    gate._words(record, "packet", packet)


def check_round(record, seq, r):
    size = SHAPES[r // 64][0]
    tail = _position(r) + BATCH_DW
    gate.expect(record, phase="round", round=r, bytes=size, seq=seq + r, signal=seq + r, tail=tail, ticket=2)
    _pointers(record, tail)
    gate.expect(record, hdp_invalidated=True)
    gate.expect(record, first_bad=-1, guards_ok=True, direct_bytes=size, copy_bytes=size, rc=0)


def exchange(child, evidence, seq, gpu_id, minor, check_log):
    gate.authorize(child, check_log, b"A")
    fixed = {}
    for r in range(ROUNDS):
        before = gate.read_record(child, evidence)
        check_before(before, seq, gpu_id, minor, r)
        if r == 0:
            # Other invariant fields (device, image size, ring size, etc.) are pinned above.
            fixed = {key: value for key, value in before.items() if key.endswith("_va")}
            for key in ("queue_id", "kfd_minor", "ctl_stack_size", "cwsr_size", "cwsr_total"):
                fixed[key] = before[key]
        else:
            gate.expect(before, **fixed)
        os.fsync(evidence.fileno())
        gate.authorize(child, check_log, b"G")
        check_round(gate.read_record(child, evidence), seq, r)
    child.stdin.close()
    result = gate.read_record(child, evidence)
    gate.expect(result, phase="result", rounds=ROUNDS, wraps=5)
    gate.expect(result, rc=0, close_rc=0, stage=0, cleanup_stage=0, cleanup_errno=0)
    os.fsync(evidence.fileno())
    gate.finish(child, evidence)


def qualify(command, directory, bdf, gpu_id, minor, check_log, cancel):
    prefix = (secrets.randbits(32) or 1) << 32
    for n in range(1, STARTS + 1):
        seq = prefix | ((n - 1) * ROUNDS + 1)
        gate.run_one(command, directory / f"{n:03}", bdf, seq, gpu_id, minor, check_log, cancel, exchange_fn=exchange)
        cancel.check()


def main():
    if sys.argv[1:]:
        raise SystemExit("usage: vram.py")
    gate.supervise("vram", "cpu-visible-vram", RUNS, STARTS, host_guard, qualify)


if __name__ == "__main__":
    main()
