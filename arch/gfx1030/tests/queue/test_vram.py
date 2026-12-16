import hashlib
import json
import os
import signal
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise as gate
import vram
from test_supervise import BDF, GPU, MINOR, SEQ

FIXTURE = [gate.BUILD / "vram_fixture", "vram"]


def words(va):
    return [va & 0xFFFFFFFF, va >> 32]


def slot(src, dst, groups, size, mask):
    stride = groups * 256
    return words(src) + words(dst) + [0] * 4 + [size // stride, stride, 0, mask] + [0] * 4


# Send one chunk per expected token. A zero exit proves the supervisor
# withheld the next G rather than noticing a protocol error only at EOF.
REPLAY = """
import os, sys
with open(sys.argv[1], 'rb') as stream:
    for i, chunk in enumerate(stream.read().split(b'\\0')):
        assert os.read(0, 1) == (b'G' if i else b'A')
        sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
sys.exit(1 if os.read(0, 1) else 0)
"""


class VramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = patch.dict(os.environ, N3_FIXTURE_TIMEOUT="0")
        env.start()
        cls.addClassCleanup(env.stop)
        os.environ.pop("N4_FIXTURE_FAULT", None)
        temp = tempfile.TemporaryDirectory(dir=gate.BUILD)
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.run_dir = cls.root / "success"
        cls.barriers = []
        with patch.object(os, "fsync", wraps=os.fsync) as sync:
            gate.run_one(
                FIXTURE,
                cls.run_dir,
                BDF,
                SEQ,
                GPU,
                MINOR,
                lambda: cls.barriers.append(sync.call_count),
                gate.Cancellation(),
                exchange_fn=vram.exchange,
            )
        cls.lines = (cls.run_dir / "stdout.jsonl").read_bytes().splitlines(keepends=True)
        cls.records = list(map(json.loads, cls.lines))

    def test_batches(self):
        status = json.loads((self.run_dir / "status.json").read_bytes())
        self.assertEqual((status["seq"], status["exit"]), (SEQ, 0))
        self.assertEqual((self.run_dir / "stderr").read_bytes(), b"")
        self.assertEqual(self.barriers, list(range(194)))
        self.assertEqual(len(self.records), 385)
        for line in self.lines:
            self.assertTrue(line.endswith(b"\n"))
            self.assertLess(len(line), 4096)
        first = self.records[0]
        fixed = {k: v for k, v in first.items() if k.endswith("_va") or k == "queue_id"}
        tail = 0
        wraps = []
        for r in range(192):
            before, done = self.records[2 * r : 2 * r + 2]
            size, groups = ((256, 1), (4096, 16), (1048576, 64))[r // 64]
            seq = SEQ + r
            with self.subTest(r=r):
                self.assertEqual({k: before[k] for k in fixed}, fixed)
                self.assertEqual((before["gpu_id"], before["minor"]), (GPU, MINOR))
                self.assertEqual((before["phase"], done["phase"]), ("before", "round"))
                for record in (before, done):
                    self.assertEqual((record["round"], record["bytes"], record["seq"]), (r, size, seq))
                self.assertGreater(before["hdp_va"], 0)
                self.assertEqual(before["hdp_va"] % 4096, 0)
                self.assertIs(before["hdp_flushed"], True)
                self.assertIs(done["hdp_invalidated"], True)
                self.assertGreaterEqual(before["resident_kib"], 2064)
                self.assertGreaterEqual(before["requested_kib"], 2064)
                self.assertEqual((before["ring_bytes"], before["wptr"]), (16384, tail))
                self.assertEqual((before["signal"], before["ticket"]), (0, 0))
                remaining = 4096 - tail % 4096
                pad = remaining if remaining < 144 else 0
                self.assertEqual(before["pad"], pad)
                if pad:
                    wraps.append(r)
                tail += pad + 122
                packet = before["packet"]
                self.assertEqual(len(packet), 122)
                for offset, ticket in ((0, 1), (57, 2)):
                    self.assertEqual((packet[offset + 5], packet[offset + 12]), (ticket, ticket))
                    self.assertEqual(packet[offset + 50 : offset + 52], words(before["args_va"] + 64 * (ticket - 1)))
                    self.assertEqual(packet[offset + 53 : offset + 56], [groups, 1, 1])
                self.assertEqual(packet[-5:-1], words(before["signal_va"]) + words(seq))
                arena = before["arena_va"]
                producer = slot(before["weights_va"], arena, groups, size, 0xA53CC35A)
                consumer = slot(arena, before["copy_va"], groups, size, 0)
                self.assertEqual(before["kernarg"], producer + consumer)
                self.assertEqual((done["wptr"], done["tail"], done["rptr"] % 4096), (tail, tail, tail % 4096))
                self.assertEqual((done["signal"], done["ticket"], done["rc"]), (seq, 2, 0))
                self.assertIs(done["guards_ok"], True)
                self.assertEqual((done["direct_bytes"], done["copy_bytes"], done["first_bad"]), (size, size, -1))
        self.assertEqual(wraps, [33, 66, 99, 132, 165])
        result = self.records[-1]
        self.assertEqual((result["phase"], result["rounds"], result["wraps"]), ("result", 192, 5))
        for key in ("rc", "close_rc", "stage", "cleanup_stage", "cleanup_errno"):
            self.assertEqual(result[key], 0)

    def test_reject_changed_words(self):
        before = self.records[330]  # Largest transfer, after multiple physical wraps.
        for field in ("packet", "kernarg"):
            original = before[field]
            for changed in (original[:-1], original + [0], [float(original[0]), *original[1:]]):
                with self.subTest(field=field), self.assertRaises(RuntimeError):
                    vram.check_before({**before, field: changed}, SEQ, GPU, MINOR, 165)
            for i in range(len(original)):
                changed = original.copy()
                changed[i] ^= 1
                with self.subTest(field=field, index=i), self.assertRaises(RuntimeError):
                    vram.check_before({**before, field: changed}, SEQ, GPU, MINOR, 165)

    def test_reject_aliases(self):
        before = self.records[0]
        # Match both copies of the arena pointer. Even a one-page overlap
        # with the unused end of the full allocation must fail on round 0.
        for key, offset in (
            ("weights_va", 0),
            ("copy_va", 1056768 - 4096),
            ("code_va", 8192),
            ("ring_va", 16384),
            ("args_va", 32768),
            ("signal_va", 4096),
            ("ptrs_va", 4096),
            ("cwsr_va", before["cwsr_total"]),
            ("eop_va", 4096),
        ):
            addr = before[key] + offset
            args = before["kernarg"].copy()
            args[2:4] = args[16:18] = words(addr)
            with self.subTest(alias=key), self.assertRaises(RuntimeError):
                vram.check_before(dict(before, arena_va=addr, kernarg=args), SEQ, GPU, MINOR, 0)

    def test_reject_hdp_evidence(self):
        before, done = self.records[:2]
        for record, key in ((before, "hdp_flushed"), (done, "hdp_invalidated")):
            for value in (False, 1, None):
                changed = record.copy()
                if value is None:
                    del changed[key]
                else:
                    changed[key] = value
                with self.subTest(field=key, value=value), self.assertRaises(RuntimeError):
                    if record is before:
                        vram.check_before(changed, SEQ, GPU, MINOR, 0)
                    else:
                        vram.check_round(changed, SEQ, 0)
        missing = before.copy()
        del missing["hdp_va"]
        with self.assertRaises(RuntimeError):
            vram.check_before(missing, SEQ, GPU, MINOR, 0)
        for addr in (
            0,
            before["hdp_va"] + 8,
            1 << 47,
            before["doorbell_va"] & -4096,
            before["ring_va"] + 12288,
            before["code_va"] + 4096,
            before["weights_va"] - 4096,
            before["arena_va"] + 1048576,
            before["copy_va"],
        ):
            with self.subTest(hdp_va=addr), self.assertRaises(RuntimeError):
                vram.check_before(dict(before, hdp_va=addr), SEQ, GPU, MINOR, 0)

    def test_reject_geometry_and_completion(self):
        before, done = self.records[66:68]
        for key in ("gpu_id", "minor", "seq", "round", "bytes", "blob_bytes", "pad", "ticket", "signal", "wptr"):
            with self.subTest(field=key), self.assertRaises(RuntimeError):
                vram.check_before({**before, key: before[key] ^ 1}, SEQ, GPU, MINOR, 33)
        for key in ("ring_bytes", "cwsr_total", "cwsr_size", "ctl_stack_size"):
            with self.subTest(field=key), self.assertRaises(RuntimeError):
                vram.check_before({**before, key: before[key] + 4096}, SEQ, GPU, MINOR, 33)
        for key in ("seq", "signal", "round", "bytes", "ticket", "wptr", "tail", "rc", "direct_bytes", "copy_bytes"):
            with self.subTest(field=key), self.assertRaises(RuntimeError):
                vram.check_round({**done, key: done[key] ^ 1}, SEQ, 33)
        for key, value in (("guards_ok", False), ("guards_ok", 1), ("first_bad", 0), ("rptr", 4026)):
            with self.subTest(field=key, value=value), self.assertRaises(RuntimeError):
                vram.check_round({**done, key: value}, SEQ, 33)

    def reject_stream(self, name, chunks):
        stream = self.root / f"{name}.data"
        stream.write_bytes(b"\0".join(chunks))
        command = [sys.executable, "-I", "-c", REPLAY, stream]
        run = self.root / name
        with self.assertRaises(RuntimeError):
            gate.run_one(
                command, run, BDF, SEQ, GPU, MINOR, lambda: None, gate.Cancellation(), exchange_fn=vram.exchange
            )
        status = json.loads((run / "status.json").read_bytes())
        self.assertEqual(status["exit"], 0, (run / "stderr").read_bytes())
        self.assertTrue(status["error"])

    def test_malformed_stream_and_replay(self):
        first, completed, second = self.lines[:3]
        self.reject_stream("early", [first + completed])
        self.reject_stream("duplicate", [b'{"phase":"before",' + first[1:]])
        self.reject_stream("oversized", [b" " * 4096 + first])
        self.reject_stream("stale", [first, completed + first])
        self.reject_stream("round_replay", [first, completed + second, completed])
        queue = self.records[0]["queue_id"]
        for key, value in (("requested_kib", 2063), ("resident_kib", 2063), ("queue_id", queue ^ 1)):
            changed = json.dumps({**self.records[2], key: value}).encode() + b"\n"
            self.reject_stream(key, [first, completed + changed])

    def test_reject_changed_hdp_mapping(self):
        # A valid disjoint page by itself is not evidence of session continuity.
        changed = dict(self.records[2], hdp_va=1 << 46)
        self.assertNotEqual(changed["hdp_va"], self.records[0]["hdp_va"])
        vram.check_before(changed, SEQ, GPU, MINOR, 1)
        next_before = json.dumps(changed).encode() + b"\n"
        self.reject_stream("hdp_move", [self.lines[0], self.lines[1] + next_before])

    def test_reject_failed_stage(self):
        chunks = [self.lines[0]] + [self.lines[i] + self.lines[i + 1] for i in range(1, 383, 2)]
        failure = json.dumps(dict(self.records[-1], stage=1)).encode() + b"\n"
        self.reject_stream("stage", [*chunks, self.lines[-2] + failure])

    def test_interrupted_go(self):
        root = self.root / "interrupt"
        root.mkdir()
        checks = 0
        cancel = gate.Cancellation()

        def interrupt():
            nonlocal checks
            checks += 1
            if checks == 35:  # A, 33 grants, then interrupt before the first wrap.
                cancel.request(signal.SIGINT, None)

        with self.assertRaisesRegex(InterruptedError, "SIGINT"):
            vram.qualify(FIXTURE, root, BDF, GPU, MINOR, interrupt, cancel)
        self.assertFalse((root / "002").exists())
        self.assertEqual(checks, 36)
        records = list(map(json.loads, (root / "001/stdout.jsonl").read_bytes().splitlines()))
        self.assertEqual((records[66]["round"], records[66]["pad"]), (33, 70))
        self.assertEqual((records[-1]["phase"], records[-1]["rounds"]), ("result", 33))
        self.assertNotEqual(records[-1]["rc"], 0)

    def test_stop_on_first_fault(self):
        grants = {
            "hdp-map": 0,
            "hdp-token": 0,
            "map": 0,
            "placement": 0,
            "range": 0,
            "direct": 1,
            "copy": 1,
            "guard": 1,
            "ticket": 1,
            "timeout": 1,
            "wrap": 34,
            "teardown": 192,
        }
        for fault, count in grants.items():
            with self.subTest(fault=fault), patch.dict(os.environ, N4_FIXTURE_FAULT=fault):
                root = self.root / fault
                root.mkdir()
                checks = 0

                def log():
                    nonlocal checks
                    checks += 1

                with self.assertRaises(RuntimeError):
                    vram.qualify(FIXTURE, root, BDF, GPU, MINOR, log, gate.Cancellation())
                self.assertEqual(checks, count + 2)
                self.assertFalse((root / "002").exists())
                run = root / "001"
                status = json.loads((run / "status.json").read_bytes())
                self.assertTrue(status["error"])
                records = list(map(json.loads, (run / "stdout.jsonl").read_bytes().splitlines()))
                result = records[-1]
                self.assertEqual(result["phase"], "result")
                if fault == "teardown":
                    self.assertEqual((result["rounds"], result["wraps"]), (192, 5))
                    self.assertNotEqual(result["close_rc"], 0)
                    continue
                self.assertNotEqual(result["rc"], 0)
                rounds = [record for record in records if record["phase"] == "round"]
                if not count or fault == "timeout":
                    self.assertEqual(rounds, [])
                    self.assertEqual(result["rounds"], 0)
                    if fault in ("hdp-map", "hdp-token"):
                        self.assertEqual(records, [result])
                        for key in ("close_rc", "cleanup_stage", "cleanup_errno"):
                            self.assertEqual(result[key], 0)
                    continue
                self.assertEqual(len(rounds), count)
                failed = rounds[-1]
                self.assertEqual(failed["round"], count - 1)
                self.assertNotEqual(failed["rc"], 0)
                self.assertEqual(failed["signal"], status["seq"] + count - 1)
                self.assertEqual(failed["copy_bytes"], 0)
                self.assertEqual(failed["direct_bytes"], 256 if fault == "copy" else 0)
                self.assertEqual(failed["first_bad"], {"direct": 0, "copy": 63}.get(fault, -1))
                if fault == "guard":
                    self.assertIs(failed["guards_ok"], False)
                elif fault == "ticket":
                    self.assertNotEqual(failed["ticket"], 2)
                elif fault == "wrap":
                    self.assertEqual((failed["rptr"], failed["tail"]), (4026, 4218))


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=gate.BUILD)))
        build = root / "build"
        build.mkdir()
        self.enterContext(patch.multiple(gate, ARCH=root, BUILD=build))
        self.enterContext(patch.object(vram, "RUNS", root / "runs"))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("unauthorized launch")))
        identity = nullcontext((GPU, MINOR, self.fail))
        self.guard = self.enterContext(patch.object(vram, "host_guard", return_value=identity))
        self.env = {
            "PLASM_VRAM_BDF": BDF,
            "PLASM_VRAM_APPROVAL": "cpu-visible-vram",
            "PLASM_RECOVERY": "ssh",
            "PLASM_VRAM_SHA256": hashlib.sha256(b"reviewed").hexdigest(),
        }

    def test_separate_approval(self):
        smoke = {
            "PLASM_SMOKE_APPROVAL": "gtt-smoke",
            "PLASM_SMOKE_BDF": BDF,
            "PLASM_SMOKE_SHA256": self.env["PLASM_VRAM_SHA256"],
            "PLASM_RECOVERY": "ssh",
        }
        for args, env in (
            ([], smoke),
            ([], dict(self.env, PLASM_VRAM_APPROVAL="gtt-smoke")),
            ([], dict(self.env, PLASM_VRAM_APPROVAL="fence-only")),
            ([], dict(self.env, PLASM_VRAM_BDF="", PLASM_SMOKE_BDF=BDF)),
            ([], dict(self.env, PLASM_RECOVERY="")),
            ([], dict(self.env, PLASM_VRAM_SHA256="", PLASM_SMOKE_SHA256="a" * 64)),
            ([], dict(self.env, PLASM_VRAM_SHA256="A" * 64)),
            (["smoke"], self.env),
        ):
            with (
                self.subTest(args=args, env=env),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["vram.py", *args]),
                self.assertRaises(SystemExit),
            ):
                vram.main()
        self.guard.assert_not_called()

    def test_changed_reviewed_binary(self):
        (gate.ARCH / "runtime").mkdir()
        (gate.ARCH / "runtime/kfd_consts.inc").write_bytes(b"")
        (gate.BUILD / "vram").write_bytes(b"changed after review")
        for name in ("k_vram.bin", "k_vram.so", "host.json", "llvm.json"):
            (gate.BUILD / name).write_bytes(b"{}")
        digest = hashlib.sha256(b"{}").hexdigest()
        (gate.BUILD / "k_vram.json").write_text(json.dumps({"blob_sha256": digest, "elf_sha256": digest}))
        with (
            patch.dict(os.environ, self.env, clear=True),
            patch.object(sys, "argv", ["vram.py"]),
            redirect_stdout(None),
            self.assertRaisesRegex(RuntimeError, "PLASM_VRAM_SHA256"),
        ):
            vram.main()


if __name__ == "__main__":
    unittest.main()
