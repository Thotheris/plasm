import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ARCH = Path(__file__).resolve().parents[1]
OUTPUTS = ("kernels.mk", "kernels.inc", "kernels.s.inc", "layout.hpp")


class ManifestTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = json.loads((ARCH / "abi/kernels.json").read_text())
        self.ops = self.manifest["ops"]
        self.stages = next(op["kernels"] for op in self.ops if op["name"] == "Argmax")

    def generate(self, out):
        # Keep source resolution relative to the same directory Make uses.
        manifest = self.root / "kernels.json"
        manifest.write_text(json.dumps(self.manifest))
        out.mkdir()
        return subprocess.run(
            [sys.executable, "-I", "tools/genabi.py", "--manifest", manifest, "--out", out],
            cwd=ARCH,
            check=False,
            capture_output=True,
            text=True,
        )

    def assertRejected(self):
        result = self.generate(self.root / "out")
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Traceback (most recent call last)", result.stderr)

    def test_deterministic_generation(self):
        first, second = self.root / "first", self.root / "second"
        for out in (first, second):
            result = self.generate(out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for name in OUTPUTS:
            with self.subTest(output=name):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

    def test_duplicate_id(self):
        self.ops[1]["id"] = self.ops[0]["id"]
        self.assertRejected()

    def test_unknown_operation(self):
        self.ops[0]["name"] = "Unknown"
        self.assertRejected()

    def test_shifted_offsets(self):
        args = self.manifest["args"]
        args[0], args[1] = args[1], args[0]
        self.assertRejected()

    def test_renamed_field(self):
        self.manifest["args"][-1] = "padding"
        self.assertRejected()

    def test_missing_source(self):
        self.ops[0]["kernels"][0]["source"] = "tests/missing_kernel.s"
        self.assertRejected()

    def test_unimplemented_dense_kernel(self):
        self.ops[0]["kernels"][0]["source"] = None
        self.assertRejected()

    def test_missing_argmax_source(self):
        self.stages[1]["source"] = None
        self.assertRejected()

    def test_swapped_argmax_sources(self):
        first, second = self.stages
        first["source"], second["source"] = second["source"], first["source"]
        self.assertRejected()

    def test_missing_smoke(self):
        del self.manifest["smoke"]
        self.assertRejected()

    def test_unimplemented_smoke(self):
        self.manifest["smoke"]["source"] = None
        self.assertRejected()

    def test_wrong_smoke_source(self):
        self.manifest["smoke"]["source"] = "tests/layout.asm"
        self.assertRejected()

    def test_wrong_smoke_symbol(self):
        self.manifest["smoke"]["symbol"] = "k_embed"
        self.assertRejected()

    def test_missing_argmax_stage(self):
        self.stages.pop()
        self.assertRejected()

    def test_extra_argmax_stage(self):
        self.stages.append(dict(self.stages[-1], symbol="k_argmax_s3"))
        self.assertRejected()

    def test_reversed_argmax_stages(self):
        self.stages.reverse()
        self.assertRejected()


if __name__ == "__main__":
    unittest.main()
