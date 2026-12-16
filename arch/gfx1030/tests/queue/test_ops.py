"""Offline N5 protocol tests. The only child is an isolated pipe replay process."""

import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ops
import supervise as gate
from test_supervise import BDF, GPU, MINOR

SEQ = 0xFEDCBA9800000001
BLOBS = [512 + i * 32 for i in range(9)]
# Group, Args, and grids in op ID order, independent of the supervisor decoder.
CASES = (
    ("packed", (0, 0, 0, 0, 256, 0, 17, 0), (8,)),
    ("packed", (256, 0, 0, 0, 256, 64, 0, 0), (64,)),
    ("heads", (256, 0, 0, 0, 128, 2, 0, 0), (2,)),
    ("heads", (0, 0, 0, 0, 128, 2, 17, 0), (2,)),
    ("attention", (512, 0, 1024, 3072, 64, 8, 15, 2), (8,)),
    ("elementwise", (0, 0, 257, 0, 257, 0, 0, 0), (9,)),
    ("elementwise", (257, 0, 257, 0, 257, 0, 0, 0), (9,)),
    ("argmax", (151936, 0, 0, 0, 151936, 0, 0, 0), (128, 1)),
)


def batch(op=7, seq=SEQ, tail=0, **changes):
    _, args, grids = CASES[op]
    remaining = 131072 - tail % 131072
    before = {
        "phase": "before",
        "seq": seq,
        "calls": 1,
        "launches": len(grids),
        "signal": 0,
        "ticket": 0,
        "wptr": tail,
        "rptr": tail % 131072,
        "pad": remaining if remaining < 64 * len(grids) + 16 else 0,
        "ring_va": 0x100000000,
        "ring_bytes": 524288,
        "ptrs_va": 0x100100000,
        "signal_va": 0x100101000,
        "args_va": 0x100102000,
        "eop_va": 0x100110000,
        "cwsr_va": 0x110000000,
        "doorbell_va": 0x120000008,
        "queue_id": 5,
        "gpu_id": GPU,
        "minor": MINOR,
        "cwsr_size": 0x1547000,
        "ctl_stack_size": 0x7000,
        "cwsr_total": 0x1557000,
        "kfd_major": 1,
        "kfd_minor": 23,
        "hdp_va": 0x130000000,
        "weights_va": 0x200001000,
        "arena_va": 0x300001000,
        "weight_bytes": 65536,
        "arena_floats": 262144,
        "resident_kib": 1104,
        "requested_kib": 1104,
        "code": [0x400000000 + 8192 * i for i in range(9)],
        "blobs": BLOBS.copy(),
    }
    before.update(changes)
    code = before["code"]
    assert isinstance(code, list)
    call = struct.pack("<9I", op, *args)
    slot = struct.pack("<QQ8I16x", before["weights_va"], before["arena_va"], *args)
    packet = []
    for i, groups in enumerate(grids):
        queue = dict(before, code_va=code[op + i])
        packet += gate._dispatch(queue, groups=groups, record=i, ticket=i + 1, local=32, resource=64, rsrc1=0x60AC0003)
    packet += gate._fence(before, seq)
    return before, call + slot * len(grids) + struct.pack(f"<{len(packet)}I", *packet)


def check(before, raw, group="argmax", tail=0):
    return ops.check_before(before, raw, SEQ, GPU, MINOR, tail, BLOBS, group)


def line(**record):
    return json.dumps(record).encode("ascii") + b"\n"


def request(**kwargs):
    before, raw = batch(**kwargs)
    return line(**before) + raw


def acquired(seq=SEQ, tail=122):
    return {
        "phase": "acquired",
        "seq": seq,
        "signal": seq,
        "ticket": 2,
        "wptr": tail,
        "tail": tail,
        "rptr": 0,
        "guards_ok": True,
    }


def closed(count):
    return line(phase="closed", batches=count)


def done(count, sessions=1):
    return line(phase="done", sessions=sessions, batches=count)


class EvidenceTests(unittest.TestCase):
    def test_grids_and_group_boundary(self):
        for op, (allowed, _, grids) in enumerate(CASES):
            before, raw = batch(op)
            with self.subTest(op=op):
                self.assertEqual(check(before, raw, allowed), 57 * len(grids) + 8)
            for group in {case[0] for case in CASES} - {allowed}:
                with self.subTest(op=op, group=group), self.assertRaises(RuntimeError):
                    check(before, raw, group)

    def test_reservation_wrap(self):
        for remaining, pad in ((144, 0), (143, 143), (1, 1)):
            tail = 2 * 131072 - remaining
            before, raw = batch(tail=tail)
            self.assertEqual(check(before, raw, tail=tail), tail + pad + 122)
            with self.assertRaises(RuntimeError):
                check(dict(before, pad=pad + 1), raw, tail=tail)

    def test_binary_tampering(self):
        before, raw = batch()
        # Includes call vs copied arguments, both slots' reserved bytes, both
        # tickets, image selection, grids, ordering, and the full sequence fence.
        for offset in range(0, len(raw), 4):
            changed = bytearray(raw)
            changed[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(RuntimeError):
                check(before, bytes(changed))
        for changed in (raw[:-1], raw + b"\0"):
            with self.assertRaises(RuntimeError):
                check(before, changed)

    def test_guarded_placement(self):
        before, _ = batch()
        for changes in (
            {"hdp_va": before["arena_va"] - 4096},
            {"weights_va": before["arena_va"] + 1048576 + 4096},
            {"code": [before["hdp_va"], *before["code"][1:]]},
            {"code": [*before["code"][:-1], before["code"][7] + 4096]},
            {"args_va": before["ring_va"] + 524288 - 4096},
            {"blobs": [*BLOBS[:-1], BLOBS[-1] + 4]},
            {"resident_kib": 1103},
            {"requested_kib": 1103},
            {"signal": SEQ},
            {"ticket": 2},
            {"wptr": 122},
        ):
            with self.subTest(changes=changes), self.assertRaises(RuntimeError):
                check(*batch(**changes))

    def test_acquire_requires_fresh_completion(self):
        ops.check_acquired(acquired(), SEQ, 2, 122)
        for key, value in (
            ("phase", "done"),
            ("seq", SEQ - 1),
            ("signal", 1),
            ("signal", SEQ - 1),
            ("ticket", 1),
            ("tail", 121),
            ("wptr", 0),
            ("guards_ok", False),
            ("guards_ok", 1),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(RuntimeError):
                ops.check_acquired({**acquired(), key: value}, SEQ, 2, 122)


# Binary chunks include NULs and newlines. Require exactly one token per
# chunk; on rejection, exit nonzero if the supervisor leaked another grant.
REPLAY = """
import os, sys
mode = sys.argv[1]
for i, chunk in enumerate(sys.argv[2:-2]):
    if os.read(0, 1) != (b'G' if i else b'A'):
        sys.exit(2)
    if mode == 'stderr':
        os.write(2, b'unexpected diagnostic')
    data = bytes.fromhex(chunk)
    if os.write(1, data) != len(data):
        sys.exit(3)
if mode != 'finish' and os.read(0, 1):
    sys.exit(4)
"""


class ExchangeTests(unittest.TestCase):
    def replay(self, *chunks, mode="finish", group="argmax", log=lambda: None, error=None):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory())) / "001"
        command = [sys.executable, "-I", "-c", REPLAY, mode, *(chunk.hex() for chunk in chunks)]
        with self.assertRaises(error) if error else nullcontext():
            gate.run_one(
                command,
                directory,
                BDF,
                SEQ,
                GPU,
                MINOR,
                log,
                gate.Cancellation(),
                exchange_fn=partial(ops.exchange, blobs=BLOBS, group=group),
                timeout=0.5 if error is TimeoutError else 2,
            )
        status = json.loads((directory / "status.json").read_bytes())
        if error is not TimeoutError:  # At deadline the supervisor can terminate the blocked child.
            self.assertEqual(status["exit"], 0, status)
        return directory

    def test_reuse_across_queues_and_separate_evidence(self):
        first, second, third = batch(), batch(seq=SEQ + 1, tail=122), batch(seq=SEQ + 2, queue_id=6)
        a, b, c = (line(**acquired(SEQ + i, tail)) for i, tail in enumerate((122, 244, 122)))
        directory = self.replay(
            line(**first[0]) + first[1],
            a + line(**second[0]) + second[1],
            b + closed(2) + line(**third[0]) + third[1],
            c + closed(1) + done(3, 2),
        )
        self.assertEqual((directory / "batches.bin").read_bytes(), first[1] + second[1] + third[1])
        self.assertEqual(
            (directory / "stdout.jsonl").read_bytes(),
            line(**first[0]) + a + line(**second[0]) + b + closed(2) + line(**third[0]) + c + closed(1) + done(3, 2),
        )

    def test_withhold_grant(self):
        before, raw = batch()
        # Redirect stage two to the first slot. Its contents are identical,
        # so checking the kernarg values alone would miss this substitution.
        redirected = bytearray(raw)
        struct.pack_into("<Q", redirected, 36 + 128 + (57 + 50) * 4, before["args_va"])
        # Exactly one complete dispatch and fence, no surplus bytes for
        # authorize() to catch. Argmax must still expand to two launches.
        single_stage = raw[:100] + raw[164 : 164 + 57 * 4] + raw[-32:]
        for chunk in (
            line(**dict(before, launches=1)) + single_stage,
            line(**before) + redirected,
            request() + line(**acquired()),
            request() + b"\0",
            request(launches=1),
            request(op=5),
            request(calls=0),
            request(launches=513),
            request(calls=2**63),
            request(launches=True),
            done(0, 0),
        ):
            with self.subTest(header=chunk.split(b"\n", 1)[0]):
                self.replay(chunk, mode="reject", error=RuntimeError)

    def test_replay_and_queue_substitution(self):
        for following in (
            request(tail=122),
            closed(1) + request(),
            request(seq=SEQ + 1),
            request(seq=SEQ + 1, tail=122, queue_id=6),
            request(seq=SEQ + 1, tail=122, args_va=0x500000000),
            request(seq=SEQ + 1, tail=122, code=[0x500000000 + i * 8192 for i in range(9)]),
        ):
            with self.subTest(header=following.split(b"\n", 1)[0]):
                self.replay(request(), line(**acquired()) + following, mode="reject", error=RuntimeError)

    def test_incomplete_or_stale_output(self):
        complete = line(**acquired()) + closed(1) + done(1)
        for chunk in (
            closed(1) + done(1),
            line(**acquired()) + done(1),
            line(**acquired()) + closed(2) + done(1),
            complete + done(1),
            complete + b"\0",
            complete + request(),
            line(**acquired()) + closed(1) + done(2),
            line(**acquired()) + closed(1) + done(1, 2),
        ):
            with self.subTest(chunk=chunk[:200]):
                self.replay(request(), chunk, error=RuntimeError)
        # A valid Add without Swiglu cannot qualify the elementwise group.
        result = line(**dict(acquired(tail=65), ticket=1)) + closed(1) + done(1)
        self.replay(request(op=5), result, group="elementwise", error=RuntimeError)

    def test_partial_binary_eof_and_deadline(self):
        self.replay(request()[:-1], error=RuntimeError)
        self.replay(request()[:-1], mode="reject", error=TimeoutError)

    def test_journal_and_stderr_before_grant(self):
        checks = 0

        def journal():
            nonlocal checks
            checks += 1
            if checks == 2:
                raise RuntimeError("journal fault")

        self.replay(request(), mode="reject", log=journal, error=RuntimeError)
        self.replay(request(), mode="stderr", error=RuntimeError)


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(ops, "RUNS", root))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("unauthorized launch")))
        identity = nullcontext((GPU, MINOR, self.fail))
        self.guard = self.enterContext(patch.object(ops, "host_guard", return_value=identity))
        self.enterContext(patch.object(ops, "snapshot", return_value="b" * 64))
        self.enterContext(redirect_stdout(None))
        self.enterContext(patch.object(sys, "argv", ["ops.py"]))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "PLASM_OPS_APPROVAL": "wave32-fixtures",
                    "PLASM_OPS_GROUP": "argmax",
                    "PLASM_OPS_BDF": BDF,
                    "PLASM_OPS_SHA256": "a" * 64,
                    "PLASM_RECOVERY": "ssh",
                },
                clear=True,
            )
        )

    def test_exact_group_and_reviewed_digest(self):
        for group in {case[0] for case in CASES}:
            with (
                self.subTest(group=group),
                patch.dict(os.environ, PLASM_OPS_GROUP=group),
                self.assertRaisesRegex(RuntimeError, "PLASM_OPS_SHA256"),
            ):
                ops.main()

    def test_refuse_before_host_access(self):
        for key, invalid in (
            ("PLASM_OPS_GROUP", ("", "all", "Argmax", "argmax ", "packed,heads", "heads\n")),
            ("PLASM_OPS_APPROVAL", ("", "cpu-visible-vram", "gtt-smoke")),
            ("PLASM_OPS_SHA256", ("", "A" * 64, "a" * 63, "a" * 65)),
            ("PLASM_OPS_BDF", ("", "04:00.0")),
            ("PLASM_RECOVERY", ("", "out-of-band")),
        ):
            for value in invalid:
                with (
                    self.subTest(key=key, value=value),
                    patch.dict(os.environ, {key: value}),
                    self.assertRaises(SystemExit),
                ):
                    ops.main()
        with patch.object(sys, "argv", ["ops.py", "argmax"]), self.assertRaises(SystemExit):
            ops.main()
        self.guard.assert_not_called()


if __name__ == "__main__":
    unittest.main()
