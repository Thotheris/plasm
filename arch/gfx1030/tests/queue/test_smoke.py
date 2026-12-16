import hashlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import supervise as gate
from test_supervise import BDF, GPU, MINOR, SEQ

FIXTURE = [gate.BUILD / "lifecycle", "smoke"]
EXPECTED = [3 * i + 0x1000 for i in range(256)]


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=gate.BUILD)))
        self.enterContext(patch.dict(os.environ, N3_FIXTURE_TIMEOUT="0"))
        os.environ.pop("N3_FIXTURE_SMOKE_FAULT", None)
        self.cancel = gate.Cancellation()
        self.checks = 0

    def log(self):
        self.checks += 1

    def records(self, run):
        lines = (run / "stdout.jsonl").read_bytes().splitlines(keepends=True)
        for line in lines:
            self.assertTrue(line.endswith(b"\n"))
            self.assertLess(len(line), 4096)
        before, result = map(json.loads, lines)
        return before, result

    def clean_run(self):
        run = self.root / "001"
        gate.run_one(FIXTURE, run, BDF, SEQ, GPU, MINOR, self.log, self.cancel, smoke=True)
        return self.records(run)

    def test_fresh_starts(self):
        gate.qualify(FIXTURE, self.root, BDF, GPU, MINOR, self.log, self.cancel, smoke=True)
        self.assertEqual(self.checks, 300)
        sequences = set()
        for n in range(1, 101):
            run = self.root / f"{n:03}"
            status = json.loads((run / "status.json").read_bytes())
            self.assertEqual(status["exit"], 0)
            seq = status["seq"]
            self.assertTrue(seq >> 32 and seq & 0xFFFFFFFF)
            sequences.add(seq)
            before, result = self.records(run)
            self.assertEqual((before["gpu_id"], before["minor"], before["seq"]), (GPU, MINOR, seq))
            self.assertEqual(len(before["packet"]), 65)
            self.assertEqual((before["blob_bytes"], before["ticket"]), (316, 0))
            addr = before["output_va"]
            self.assertEqual(addr % 4096, 1536)
            slot = [0] * 16
            slot[2:4] = [addr & 0xFFFFFFFF, addr >> 32]
            slot[11] = 0x1000
            self.assertEqual(before["kernarg"], slot)
            self.assertEqual((result["seq"], result["signal"], result["ticket"]), (seq, seq, 1))
            self.assertEqual((result["wptr"], result["tail"]), (65, 65))
            self.assertIs(result["guards_ok"], True)
            self.assertEqual(result["output"], EXPECTED)
        self.assertEqual(len(sequences), 100)

    def test_reject_changed_words(self):
        before, result = self.clean_run()

        def reject(field, value):
            with self.assertRaises(RuntimeError):
                if field == "output":
                    gate.check_result({**result, field: value}, SEQ, smoke=True)
                else:
                    gate.check_before({**before, field: value}, SEQ, GPU, MINOR, smoke=True)

        for field in ("packet", "kernarg", "output"):
            words = (result if field == "output" else before)[field]
            with self.subTest(field=field):
                reject(field, words[:-1])
                reject(field, [*words, 0])
                reject(field, [float(words[0]), *words[1:]])
            for i in range(len(words)):
                changed = words.copy()
                changed[i] ^= 1
                with self.subTest(field=field, index=i):
                    reject(field, changed)

    def test_reject_aligned_cwsr_geometry(self):
        before, _ = self.clean_run()
        geometry = ("ctl_stack_size", "cwsr_size", "cwsr_total")
        # Shifting all three preserves the CU count and debug allocation,
        # but the control stack no longer matches that CU count.
        for fields in (("ctl_stack_size",), ("cwsr_size",), ("cwsr_total",), geometry):
            changed = before.copy()
            for key in fields:
                changed[key] -= 4096
            with self.subTest(fields=fields), self.assertRaises(RuntimeError):
                gate.check_before(changed, SEQ, GPU, MINOR, smoke=True)

    def test_reject_changed_device_and_buffers(self):
        before, _ = self.clean_run()
        for key in (
            "seq",
            "gpu_id",
            "minor",
            "signal",
            "ticket",
            "wptr",
            "rptr",
            "blob_bytes",
            "ring_bytes",
            "ring_va",
            "ptrs_va",
            "signal_va",
            "args_va",
            "eop_va",
            "cwsr_va",
            "doorbell_va",
            "code_va",
            "output_va",
        ):
            with self.subTest(field=key), self.assertRaises(RuntimeError):
                gate.check_before({**before, key: before[key] ^ 1}, SEQ, GPU, MINOR, smoke=True)
        for key in ("code_va", "args_va"):
            with self.subTest(relocated=key), self.assertRaises(RuntimeError):
                gate.check_before({**before, key: before[key] + 4096}, SEQ, GPU, MINOR, smoke=True)
        # Keep the payload and record consistent. Aliasing even the second
        # page of the executable guard or the ring must still be rejected.
        for key, offset in (
            ("code_va", 4096),
            ("ring_va", 4096),
            ("args_va", 0),
            ("ptrs_va", 0),
            ("signal_va", 0),
            ("eop_va", 0),
            ("cwsr_va", 0),
        ):
            addr = before[key] + offset + 1536
            slot = before["kernarg"].copy()
            slot[2:4] = [addr & 0xFFFFFFFF, addr >> 32]
            alias = dict(before, output_va=addr, kernarg=slot)
            with self.subTest(alias=key), self.assertRaises(RuntimeError):
                gate.check_before(alias, SEQ, GPU, MINOR, smoke=True)

    def test_reject_changed_completion(self):
        _, result = self.clean_run()
        gate.check_result(dict(result, rptr=0), SEQ, smoke=True)
        for key in (
            "seq",
            "signal",
            "wptr",
            "tail",
            "ticket",
            "rc",
            "close_rc",
            "stage",
            "cleanup_stage",
            "cleanup_errno",
        ):
            with self.subTest(field=key), self.assertRaises(RuntimeError):
                gate.check_result({**result, key: result[key] ^ 1}, SEQ, smoke=True)
        for key, value in (("guards_ok", False), ("guards_ok", 1), ("ticket", True), ("rptr", -1)):
            with self.subTest(field=key, value=value), self.assertRaises(RuntimeError):
                gate.check_result({**result, key: value}, SEQ, smoke=True)

    def test_denied_publication(self):
        def deny():
            self.log()
            if self.checks == 2:
                raise RuntimeError("journal fault")

        with self.assertRaisesRegex(RuntimeError, "journal fault"):
            gate.qualify(FIXTURE, self.root, BDF, GPU, MINOR, deny, self.cancel, smoke=True)
        self.assertFalse((self.root / "002").exists())
        before, result = self.records(self.root / "001")
        self.assertEqual(len(before["packet"]), 65)
        self.assertLess(result["rc"], 0)
        self.assertEqual((result["seq"], result["wptr"], result["tail"]), (0, 0, 0))
        self.assertEqual(result["output"], [])

    def test_stop_on_first_fault(self):
        for fault in ("first", "last", "prefix", "suffix", "code_guard", "ticket", "timeout"):
            with self.subTest(fault=fault), patch.dict(os.environ, N3_FIXTURE_SMOKE_FAULT=fault):
                root = self.root / fault
                root.mkdir()
                self.checks = 0
                with self.assertRaises(RuntimeError):
                    gate.qualify(FIXTURE, root, BDF, GPU, MINOR, self.log, self.cancel, smoke=True)
                self.assertEqual(self.checks, 3)
                self.assertFalse((root / "002").exists())
                run = root / "001"
                status = json.loads((run / "status.json").read_bytes())
                self.assertTrue(status["error"])
                before, result = self.records(run)
                self.assertEqual((result["wptr"], result["tail"]), (65, 65))
                if fault == "timeout":
                    self.assertNotEqual(result["signal"], before["seq"])
                    self.assertLess(result["rc"], 0)
                    self.assertEqual(result["output"], [])
                    continue
                self.assertEqual(result["signal"], before["seq"])
                if fault == "ticket":
                    self.assertNotEqual(result["ticket"], 1)
                else:
                    self.assertLess(result["rc"], 0)
                    self.assertIs(result["guards_ok"], False)
                output = result["output"]
                self.assertEqual(len(output), 256)
                bad = [i for i, value in enumerate(output) if value != EXPECTED[i]]
                self.assertEqual(bad, {"first": [0], "last": [255]}.get(fault, []))


class ApprovalTests(unittest.TestCase):
    def setUp(self):
        # Never point the CLI at a live client, host guard or evidence tree,
        # even if it accidentally accepts one of the rejected invocations.
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=gate.BUILD)))
        self.build = root / "build"
        self.build.mkdir()
        self.enterContext(
            patch.multiple(gate, ARCH=root, BUILD=self.build, RUNS=root / "fence", SMOKE_RUNS=root / "smoke")
        )
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("unauthorized launch")))
        identity = nullcontext((GPU, MINOR, self.fail))
        self.guard = self.enterContext(patch.object(gate, "host_guard", return_value=identity))
        self.fence = {"PLASM_FENCE_BDF": BDF, "PLASM_FENCE_APPROVAL": "fence-only", "PLASM_RECOVERY": "ssh"}
        self.smoke = {
            "PLASM_SMOKE_BDF": BDF,
            "PLASM_SMOKE_APPROVAL": "gtt-smoke",
            "PLASM_RECOVERY": "ssh",
            "PLASM_SMOKE_SHA256": "a" * 64,
        }

    def test_separate_approval_and_review(self):
        for args, env in (
            ([], self.smoke),
            (["smoke"], self.fence),
            (["smoke"], dict(self.smoke, PLASM_SMOKE_APPROVAL="fence-only")),
            (["smoke"], dict(self.smoke, PLASM_SMOKE_BDF="", PLASM_FENCE_BDF=BDF)),
            (["smoke"], dict(self.smoke, PLASM_RECOVERY="")),
            (["smoke"], dict(self.smoke, PLASM_SMOKE_SHA256="")),
            (["smoke"], dict(self.smoke, PLASM_SMOKE_SHA256="A" * 64)),
            (["smoke", "extra"], self.smoke),
        ):
            with (
                self.subTest(args=args, env=env),
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["supervise.py", *args]),
                self.assertRaises(SystemExit),
            ):
                gate.main()
        self.guard.assert_not_called()

    def test_changed_reviewed_binary(self):
        (gate.ARCH / "runtime").mkdir()
        (gate.ARCH / "runtime/kfd_consts.inc").write_bytes(b"")
        (self.build / "smoke").write_bytes(b"changed after review")
        for name in ("k_index.bin", "k_index.so", "host.json", "llvm.json"):
            (self.build / name).write_bytes(b"{}")
        digest = hashlib.sha256(b"{}").hexdigest()
        (self.build / "k_index.json").write_text(json.dumps({"blob_sha256": digest, "elf_sha256": digest}))
        self.smoke["PLASM_SMOKE_SHA256"] = hashlib.sha256(b"reviewed").hexdigest()
        with (
            patch.dict(os.environ, self.smoke, clear=True),
            patch.object(sys, "argv", ["supervise.py", "smoke"]),
            redirect_stdout(None),  # Do not advertise the fixture directory as live hardware evidence.
            self.assertRaisesRegex(RuntimeError, "PLASM_SMOKE_SHA256"),
        ):
            gate.main()


if __name__ == "__main__":
    unittest.main()
