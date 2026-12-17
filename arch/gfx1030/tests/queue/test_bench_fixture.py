"""Run the N8 assembly workload against a RAM session, never a live client."""

import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "build" / "q3_bench_fixture"
MODEL = os.environ.get("MODEL")
SERIAL = struct.pack("<640I", *range(1000, 1640))
SHORT = tuple(range(5004, 5009))
RAIN = tuple(range(6015, 6020))
GENERATED = tuple(range(7012, 7141))
WARM = (2004, *SHORT, *RAIN)


class BenchmarkFixture(unittest.TestCase):
    def invoke(self, model, *, user="!", payload=SERIAL, grant=b"A", supervised=True, status=1, ids=()):
        with tempfile.TemporaryDirectory() as directory:
            result = Path(directory).resolve() / "result"
            errors = result.with_name("errors")
            proc = subprocess.run(
                [FIXTURE, model, user, result, errors, "0000:01:00.0", str((9 << 32) | 1)],
                env={"PLASM_N7_SUPERVISED": "1"} if supervised else {},
                input=grant + payload,
                capture_output=True,
                timeout=20,
                check=False,
            )
            self.assertEqual(proc.returncode, status, proc.stderr)
            self.assertEqual(proc.stderr, b"")
            self.assertEqual(proc.stdout, struct.pack(f"<{len(ids)}I", *ids))
            if not supervised or grant != b"A":
                self.assertFalse(result.exists())
                self.assertFalse(errors.exists())
                return
            self.assertEqual(errors.read_bytes(), b"")
            data = result.read_bytes()
            if status:
                self.assertEqual(data, b"")
            return data

    def test_private_startup(self):
        self.invoke("/dev/null", supervised=False)
        self.invoke("/dev/null", grant=b"X")
        self.invoke("/dev/null")  # grant accepted, GGUF rejected

    @unittest.skipUnless(MODEL, "supply MODEL for benchmark tokenizer and session tests")
    def test_bad_serial_stream_never_starts_warmup(self):
        for payload in (SERIAL[:-1], SERIAL[:-4] + struct.pack("<I", 151643), b"\xff" * 4 + SERIAL[4:]):
            with self.subTest(length=len(payload), last=payload[-4:]):
                self.invoke(MODEL, payload=payload)

    @unittest.skipUnless(MODEL, "supply MODEL for benchmark tokenizer and session tests")
    def test_first_stop_reported_but_not_fed_back(self):
        for user, stop in (("2", 151643), ("3", 151645)):
            with self.subTest(stop=stop):
                self.invoke(MODEL, user=user, ids=(*WARM, stop))

    @unittest.skipUnless(MODEL, "supply MODEL for benchmark tokenizer and session tests")
    def test_workload_and_private_result(self):
        data = self.invoke(MODEL, status=0, ids=(*WARM, *GENERATED, 8004))
        fields = struct.unpack("<7Q7Q5Q482Q136I", data)
        active, wall = fields[:7], fields[7:14]
        submit, wait, record, upload, readback = fields[14:19]
        tickets = fields[19:501]
        self.assertEqual(fields[501:], (42, 151934, *SHORT, *GENERATED))
        for i, (net, total) in enumerate(zip(active, wall)):
            self.assertGreater(net, 0)
            # Only greedy sections write to the wire in the RAM session.
            if i < 3:
                self.assertEqual(net, total)
            else:
                self.assertLess(net, total)
        self.assertLess(active[4], active[3])  # first step inside TTFT
        self.assertGreater(min(submit, wait, record, upload, readback), 0)
        self.assertLess(upload, wall[0])
        self.assertLessEqual(submit + wait + record, active[6])
        # The diagnostic wait observes two tickets. No interpolated values.
        self.assertGreater(tickets[1], 0)
        self.assertLess(tickets[1], tickets[481])
        self.assertLessEqual(tickets[481], tickets[0])
        self.assertEqual(tickets[2:481], (0,) * 479)
