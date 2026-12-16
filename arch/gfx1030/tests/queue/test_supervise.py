import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise as gate

FIXTURE = [gate.BUILD / "lifecycle"]
BDF = "0001:04:00.0"
GPU = 0x8ACD
MINOR = 137
SEQ = 0xFEDCBA9876543210


# Run the signal target in a separate interpreter, never the test runner.
SIGNAL_CLIENT = """
import json, os, signal, sys
parent = int(sys.argv[1])
assert parent == os.getppid() and os.getsid(0) != os.getsid(parent)
signal.alarm(5)

def terminate(*_):
    os.kill(parent, signal.SIGINT)
    sys.exit(23)

signal.signal(signal.SIGTERM, terminate)
assert os.read(0, 1) == b'A'
record = json.loads(sys.argv[3])
seq = record['seq'] = int(sys.argv[-1])
record['packet'][5:7] = [seq & 0xffffffff, seq >> 32]
print(json.dumps(record), flush=True)
assert os.read(0, 1) == b'G'
os.kill(parent, int(sys.argv[2]))
signal.pause()
"""


def signal_supervisor():
    _, _, root, signum, before = sys.argv
    command = [sys.executable, "-I", "-c", SIGNAL_CLIENT, str(os.getpid()), signum, before]
    checks = 0

    def check_log():
        nonlocal checks
        checks += 1
        if checks == 3:
            # Must already have reaped the client, even under repeated signals.
            signal.raise_signal(signal.SIGHUP)
            try:
                os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            raise AssertionError("client still present at final log check")

    with gate.Cancellation() as cancel:
        try:
            gate.qualify(command, Path(root), BDF, GPU, MINOR, check_log, cancel)
        except InterruptedError:
            if checks == 3:
                return
    raise AssertionError("interruption did not finish cancellation")


class SupervisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=gate.BUILD)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.first = self.root / "001"
        self.cancel = gate.Cancellation()
        self.checks = 0
        env = patch.dict(os.environ, N3_FIXTURE_TIMEOUT="0")
        env.start()
        self.addCleanup(env.stop)

    def log(self):
        self.checks += 1

    def records(self):
        return [json.loads(line) for line in (self.first / "stdout.jsonl").read_bytes().splitlines()]

    def status(self):
        return json.loads((self.first / "status.json").read_bytes())

    def test_fresh_starts(self):
        gate.qualify(FIXTURE, self.root, BDF, GPU, MINOR, self.log, self.cancel)
        self.assertEqual(self.checks, 300)
        sequences = set()
        for n in range(1, 101):
            run = self.root / f"{n:03}"
            status = json.loads((run / "status.json").read_bytes())
            self.assertEqual(status["exit"], 0)
            seq = status["seq"]
            self.assertTrue(seq >> 32 and seq & 0xFFFFFFFF)
            sequences.add(seq)
            before, result = map(json.loads, (run / "stdout.jsonl").read_bytes().splitlines())
            self.assertEqual((before["gpu_id"], before["minor"]), (GPU, MINOR))
            self.assertEqual(before["seq"], seq)
            self.assertEqual(result["signal"], seq)
        self.assertEqual(len(sequences), 100)

    def test_stderr_stops_successful_client(self):
        script = "import os, sys; os.write(2, b'warning'); os.execv(sys.argv[1], sys.argv[1:])"
        command = [sys.executable, "-I", "-c", script, *FIXTURE]
        with self.assertRaisesRegex(RuntimeError, "stderr"):
            gate.qualify(command, self.root, BDF, GPU, MINOR, self.log, self.cancel)
        status = self.status()
        self.assertEqual(status["exit"], 0)
        self.assertIn("stderr", status["error"])
        before, result = self.records()
        gate.check_before(before, status["seq"], GPU, MINOR)
        gate.check_result(result, status["seq"])
        self.assertEqual((self.first / "stderr").read_bytes(), b"warning")
        self.assertEqual(self.checks, 3)
        self.assertFalse((self.root / "002").exists())

    def test_fsync_failure_aborts_before_go(self):
        def fail_sync(fd):
            self.assertTrue(os.path.samestat(os.fstat(fd), (self.first / "stdout.jsonl").stat()))
            self.assertEqual(self.checks, 1)
            self.assertEqual(self.records()[0]["phase"], "before")
            raise OSError("disk full")

        with patch.object(os, "fsync", fail_sync), self.assertRaisesRegex(OSError, "disk full"):
            gate.qualify(FIXTURE, self.root, BDF, GPU, MINOR, self.log, self.cancel)
        self.assertEqual(self.checks, 2)
        self.assertIn("disk full", self.status()["error"])
        self.assertFalse((self.root / "002").exists())

    def test_wrong_device_aborts_before_go(self):
        with self.assertRaisesRegex(RuntimeError, "gpu_id"):
            gate.qualify(FIXTURE, self.root, BDF, GPU + 1, MINOR, self.log, self.cancel)
        self.assertEqual(self.checks, 2)
        self.assertIn("gpu_id", self.status()["error"])
        before, result = self.records()
        self.assertEqual(before["gpu_id"], GPU)
        self.assertLess(result["rc"], 0)
        self.assertEqual((result["seq"], result["wptr"], result["tail"]), (0, 0, 0))
        self.assertFalse((self.root / "002").exists())

    def test_journal_failure_at_each_barrier(self):
        for barrier in (1, 2, 3):
            with self.subTest(barrier=barrier):
                root = self.root / str(barrier)
                root.mkdir()
                self.checks = 0

                def fail_log(barrier=barrier):
                    self.log()
                    if self.checks == barrier:
                        raise RuntimeError("journal gap")

                with self.assertRaisesRegex(RuntimeError, "journal gap"):
                    gate.qualify(FIXTURE, root, BDF, GPU, MINOR, fail_log, self.cancel)
                self.assertEqual(self.checks, min(barrier + 1, 3))
                self.assertFalse((root / "002").exists())
                lines = (root / "001/stdout.jsonl").read_bytes().splitlines()
                result = json.loads(lines[-1])
                self.assertEqual(result["phase"], "result")
                self.assertEqual(result["wptr"], 8 if barrier == 3 else 0)
                self.assertEqual(result["rc"] == 0, barrier == 3)

    def test_stalled_release(self):
        with patch.dict(os.environ, N3_FIXTURE_TIMEOUT="1"), self.assertRaises(RuntimeError):
            gate.qualify(FIXTURE, self.root, BDF, GPU, MINOR, self.log, self.cancel)
        before, result = self.records()
        self.assertNotEqual(before["seq"], result["signal"])
        self.assertLess(result["rc"], 0)
        self.assertEqual(self.checks, 3)
        self.assertFalse((self.root / "002").exists())

    def test_unresponsive_client(self):
        # Inherit ignored TERM across exec, independent of child startup speed.
        old = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        self.addCleanup(signal.signal, signal.SIGTERM, old)
        command = [sys.executable, "-I", "-c", "import signal; signal.pause()"]
        with patch.multiple(gate, TIMEOUT=0.1, GRACE=0.1), self.assertRaises(TimeoutError):
            gate.qualify(command, self.root, BDF, GPU, MINOR, self.log, self.cancel)
        self.assertEqual(self.status()["exit"], -signal.SIGKILL)
        self.assertIn("deadline", self.status()["error"])
        self.assertEqual(self.checks, 2)
        self.assertFalse((self.root / "002").exists())

    def test_interrupted_after_publication(self):
        gate.run_one(FIXTURE, self.first, BDF, SEQ, GPU, MINOR, self.log, self.cancel)
        before = json.dumps(self.records()[0])
        script = (
            "import sys; sys.path.insert(0, sys.argv[1]); import test_supervise; test_supervise.signal_supervisor()"
        )
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            with self.subTest(sig=sig):
                root = self.root / sig.name
                root.mkdir()
                subprocess.run(
                    [sys.executable, "-I", "-c", script, gate.QUEUE, root, str(int(sig)), before],
                    check=True,
                    timeout=8,
                    start_new_session=True,
                )
                status = json.loads((root / "001/status.json").read_bytes())
                self.assertIn(sig.name, status["error"])
                self.assertEqual(status["exit"], 23)
                self.assertFalse((root / "002").exists())

    def test_stale_output_blocks_publication(self):
        gate.run_one(FIXTURE, self.first, BDF, SEQ, GPU, MINOR, self.log, self.cancel)
        # Replay both real records in one pipe write, before receiving G.
        output = (self.first / "stdout.jsonl").read_bytes()
        script = (
            "import os, sys; assert os.read(0, 1) == b'A'; "
            "os.write(1, sys.argv[1].encode()); sys.exit(1 if os.read(0, 1) else 0)"
        )
        command = [sys.executable, "-I", "-c", script, output.decode()]
        replay = self.root / "replay"
        with self.assertRaisesRegex(RuntimeError, "unexpected output"):
            gate.run_one(command, replay, BDF, SEQ, GPU, MINOR, self.log, self.cancel)
        self.assertEqual(json.loads((replay / "status.json").read_bytes())["exit"], 0)
        self.assertEqual((replay / "stdout.jsonl").read_bytes(), output)

    def test_packet_and_completion_mismatches(self):
        gate.run_one(FIXTURE, self.first, BDF, SEQ, GPU, MINOR, self.log, self.cancel)
        before, result = self.records()
        for i in range(8):
            words = before["packet"].copy()
            words[i] ^= 1
            with self.subTest(word=i), self.assertRaisesRegex(RuntimeError, "packet"):
                gate.check_before(dict(before, packet=words), SEQ, GPU, MINOR)
        with self.assertRaisesRegex(RuntimeError, "minor"):
            gate.check_before(before, SEQ, GPU, MINOR + 1)
        for key in ("ptrs_va", "args_va", "eop_va", "cwsr_va"):
            with self.subTest(field=key), self.assertRaisesRegex(RuntimeError, key):
                gate.check_before({**before, key: before[key] + 8}, SEQ, GPU, MINOR)
        gate.check_result(dict(result, rptr=0), SEQ)
        for key in ("signal", "seq", "wptr", "tail", "rc", "close_rc", "stage", "cleanup_stage", "cleanup_errno"):
            with self.subTest(field=key), self.assertRaisesRegex(RuntimeError, key):
                gate.check_result({**result, key: result[key] ^ 1}, SEQ)


if __name__ == "__main__":
    unittest.main()
