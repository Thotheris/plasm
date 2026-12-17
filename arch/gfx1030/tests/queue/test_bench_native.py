"""Offline N8 exchange with N7's isolated pipe sender and synthetic model packets."""

import json
import struct
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_native
import bench_panel
import bench_stats
import supervise as gate
from test_ops import BLOBS, SEQ, acquired
from test_replay import SENDER, after, before, frame
from test_supervise import BDF, GPU, MINOR

SERIAL_IDS = list(range(65535, 65535 + 640))
ROW = {
    "index": 0,
    "input_hash": "af1604503e560f54",
    "prompt_ids": [
        151644,
        872,
        198,
        7985,
        264,
        11682,
        220,
        20,
        15,
        15,
        37328,
        16148,
        315,
        279,
        3015,
        10775,
        369,
        264,
        22208,
        5458,
        13,
        5443,
        14175,
        10295,
        13,
        151645,
        198,
        151644,
        77091,
        198,
        151667,
        271,
        151668,
        271,
    ],
    "serial_ids": SERIAL_IDS,
}
# Compress the workload, not the protocol: full, first, feedback, reset.
STEPS = ((0, 479, 785), (1, 481, 6722), (2, 481, None), (0, 481, 315))


def transcript(*, feedback=70001, reset=0, swap=False):
    chunks, bodies = [], []
    previous = b""
    tail = 0
    for i, (position, token, prediction) in enumerate(
        ((0, 785, None), (1, 6722, 70001), (2, feedback, 13), (reset, 315, 42))
    ):
        greedy = prediction is not None
        header, body = frame(i, tail, position, 512, greedy, token, swap=swap and i == 1)
        chunks.append(previous + before(header, body))
        bodies.append(body)
        tail += header["pad"] + (27425 if greedy else 27311)
        previous = after(dict(acquired(SEQ + i, tail), ticket=481 if greedy else 479))
        if greedy:
            previous += struct.pack("<I", prediction)
    chunks.append(previous + struct.pack("<Q", 4))
    return chunks, b"".join(bodies)


class NativeExchangeTests(unittest.TestCase):
    def exchange(self, *chunks, accept=False, eof=False, fault=None):
        class Watch:
            pid = None

            def attach(self, pid):
                self.pid = pid

            def check(self):
                if fault == "watch" and evidence.stat().st_size:
                    raise RuntimeError("telemetry fault")

        def journal():
            if fault == "journal" and evidence.stat().st_size:
                raise RuntimeError("journal fault")

        watch = Watch()
        output = []

        def exchange(*args):
            output.extend(bench_native.exchange(*args, blobs=BLOBS, row=ROW, watch=watch))

        with tempfile.TemporaryDirectory() as temp, patch.object(bench_native, "schedule", return_value=STEPS):
            root = Path(temp)
            run = root / "001"
            evidence = run / "stdout.jsonl"
            start = b"A" + struct.pack("<640I", *SERIAL_IDS)
            command = [sys.executable, "-I", "-c", SENDER, start.hex(), "eof" if eof or accept else "wait"]
            for i, chunk in enumerate(chunks):
                path = root / str(i)
                path.write_bytes(chunk)
                command.append(str(path))
            with nullcontext() if accept else self.assertRaises(RuntimeError):
                gate.run_one(
                    command,
                    run,
                    BDF,
                    SEQ,
                    GPU,
                    MINOR,
                    journal,
                    gate.Cancellation(),
                    exchange_fn=exchange,
                    timeout=5,
                    binary=True,
                )
            status = json.loads((run / "status.json").read_bytes())
            # The sender exits nonzero for any early, missing or surplus grant.
            self.assertEqual(status["exit"], 0, status)
            self.assertEqual(watch.pid, status["pid"])
            if accept:
                records = [json.loads(line) for line in evidence.read_bytes().splitlines()]
                return output, records, (run / "batches.bin").read_bytes()

    def test_feedback_reset_and_retained_evidence(self):
        chunks, bodies = transcript()
        outputs, records, retained = self.exchange(*chunks, accept=True)
        self.assertEqual(retained, bodies)
        self.assertEqual(outputs, [70001, 13, 42])
        observed = [(r["seq"], r["token"]) for r in records if r["phase"] == "greedy"]
        self.assertEqual(observed, [(SEQ + 1, 70001), (SEQ + 2, 13), (SEQ + 3, 42)])
        self.assertEqual(records[-1], {"phase": "closed", "batches": 4})

    def test_archived_placement_and_packets_are_reproved(self):
        chunks, _ = transcript()
        outputs, records, retained = self.exchange(*chunks, accept=True)
        with tempfile.TemporaryDirectory() as temp, patch.object(bench_panel, "schedule", return_value=STEPS):
            run = Path(temp)
            batches = run / "batches.bin"
            batches.write_bytes(retained)

            def prove(**changes):
                with (run / "stdout.jsonl").open("w") as stream:
                    for record in records:
                        # Preserve cross-batch consistency even for the wrong device.
                        archived = {**record, **changes} if record["phase"] == "before" else record
                        print(json.dumps(archived), file=stream)
                return bench_stats._replay(run, ROW, SEQ, GPU, MINOR, BLOBS)

            self.assertEqual(prove(), outputs)
            for change in ({"resident_kib": 0}, {"gpu_id": GPU + 1}, {"minor": MINOR + 1}):
                with self.subTest(change=change), self.assertRaises(RuntimeError):
                    prove(**change)
            # Keep the calls, length and completion record intact; damage only the PM4 fence.
            with batches.open("r+b") as stream:
                stream.seek(len(retained) - 1)
                stream.write(bytes([retained[-1] ^ 1]))
            with self.assertRaises(RuntimeError):
                prove()

    def test_rejection_withholds_next_grant(self):
        for change, requests in (({"swap": True}, 2), ({"feedback": 70002}, 3), ({"reset": 3}, 4)):
            with self.subTest(change=change):
                chunks, _ = transcript(**change)
                self.exchange(*chunks[:requests])
        self.exchange(before(*frame(0, 0, 0, 512, False, 786)))
        # A valid header cannot authorize a damaged call graph.
        header, body = frame(0, 0, 0, 512, False, 785)
        self.exchange(before(header, b"\x01" + body[1:]))

    def test_no_publication_before_or_without_authorization(self):
        chunks, _ = transcript()
        for fault in ("watch", "journal"):
            with self.subTest(fault=fault):
                self.exchange(chunks[0], fault=fault)
        # An ACQUIRED sent with BEFORE is not a valid completion.
        self.exchange(chunks[0] + chunks[1][:56])

    def test_framing_and_acquisition(self):
        chunks, _ = transcript()
        self.exchange(chunks[0][:-1], eof=True)
        self.exchange(chunks[0], chunks[1][:48] + bytes(8) + chunks[1][56:])
        self.exchange(*chunks[:2], chunks[2][:59], eof=True)
        # Even matching feedback cannot continue past a stop token.
        stopped, _ = transcript(feedback=151645)
        self.exchange(*stopped[:2], stopped[2][:56] + struct.pack("<I", 151645) + stopped[2][60:])
        # An invalid final ID must fail even though a reset follows it.
        self.exchange(*chunks[:3], chunks[3][:56] + struct.pack("<I", 151936) + chunks[3][60:])

    def test_requires_exact_close_and_eof(self):
        chunks, _ = transcript()
        last = chunks.pop()
        for end in (last[:-1], last[:-8] + struct.pack("<Q", 3), last + b"!"):
            with self.subTest(end=end):
                self.exchange(*chunks, end, eof=True)


class BinaryTests(unittest.TestCase):
    active = (100, 200, 150, 80, 20, 90, 1 << 33)
    wall = tuple(t + 10 for t in active)
    tickets = (600, 1, 0, *range(3, 482))
    data = struct.pack(
        "<7Q7Q5Q482Q2I5I129I",
        *active,
        *wall,
        11,
        12,
        13,
        14,
        15,
        *tickets,
        198,
        13,
        12095,
        13,
        576,
        6722,
        315,
        *range(70000, 70129),
    )

    def test_native_layout(self):
        keys = ("load", "pp", "tg", "ttft", "first_step", "greedy", "decode")
        self.assertEqual(
            bench_native.decode_result(self.data, ROW),
            {
                "engine": "native",
                "index": 0,
                "input_hash": ROW["input_hash"],
                "prompt_ids": ROW["prompt_ids"],
                "timings_ns": dict(zip(keys, self.active, strict=True)),
                "wall_ns": dict(zip(keys, self.wall, strict=True)),
                "profile": {
                    "submit_ns": 11,
                    "wait_ns": 12,
                    "record_ns": 13,
                    "upload_ns": 14,
                    "readback_ns": 15,
                    "tickets_ns": list(self.tickets),
                },
                "pp_id": 198,
                "tg_id": 13,
                "short_ids": [12095, 13, 576, 6722, 315],
                "generated": list(range(70000, 70129)),
            },
        )

    def test_private_output_must_match_acquired_predictions(self):
        result = bench_native.decode_result(self.data, ROW)
        observed = [90, 12095, 13, 576, 6722, 315, *range(91, 96), *range(70000, 70129), 96]
        bench_native.check_predictions(result, observed)
        for i in (1, 5, 11, 139):
            changed = observed.copy()
            changed[i] += 1
            with self.subTest(index=i), self.assertRaises(RuntimeError):
                bench_native.check_predictions(result, changed)
        with self.assertRaises(RuntimeError):
            bench_native.check_predictions(result, observed[:-1])

    def test_exact_size_and_invalid_fields(self):
        for name, data in (
            ("short", self.data[:-1]),
            ("padding", self.data + b"\0"),
            ("zero load", bytes(8) + self.data[8:]),
            ("invalid last id", self.data[:-4] + struct.pack("<I", 151936)),
        ):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                bench_native.decode_result(data, ROW)


if __name__ == "__main__":
    unittest.main()
