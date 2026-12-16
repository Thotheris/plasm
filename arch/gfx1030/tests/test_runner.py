"""Offline N7 CLI checks. Only an explicit MODEL argument enables GGUF tests."""

import os
import resource
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf_cases as gguf

BUILD = Path(__file__).resolve().parents[1] / "build"
RUNNER = BUILD / "qwen3_kfd"
FIXTURE = BUILD / "q3_cli_fixture"
MODEL = None

HELP = b"""Usage: qwen3_kfd -m MODEL -p PROMPT [-n COUNT] [-c CONTEXT] [--chat] [--ids]
  -m MODEL       Qwen3-0.6B Q8_0 GGUF file
  -p PROMPT      Nonempty prompt, raw by default
  -n COUNT       Maximum new tokens (default 32, 0 for tokenization only)
  -c CONTEXT     Token positions available for input and decoding (1..2048, default 2048)
  --chat         Format one non-thinking chat turn
  --ids          Print prompt and generated token IDs to stderr, including stop tokens
  -h, --help     Show this help
"""
RAW = b"prompt: 16 17 18\n"
CHAT = b"prompt: 151644 872 198 0 151645 198 151644 77091 198 151667 271 151668 271\n"


def limit_files():
    # Static ELF: stdio and at most one file descriptor for the GGUF.
    resource.setrlimit(resource.RLIMIT_NOFILE, (4, 4))


def budget(n):
    return f"prompt ({n} tokens) and requested decoding exceed context; reduce -n or increase -c"


class CLI(unittest.TestCase):
    def check_cli(self, *args, exe=FIXTURE, stdout=b"", stderr=b"", error=None):
        result = subprocess.run(
            [exe, *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            env={},
            preexec_fn=limit_files,
            timeout=15,
            check=False,
        )
        self.assertEqual(result.returncode, 0 if error is None else 1, result.stderr)
        self.assertEqual(result.stdout, stdout)
        if error is not None:
            stderr = f"qwen3_kfd: {error}\nTry qwen3_kfd --help for usage.\n".encode()
        self.assertEqual(result.stderr, stderr)


class Arguments(CLI):
    def test_help(self):
        for option in ("-h", "--help"):
            with self.subTest(option=option):
                self.check_cli(option, exe=RUNNER, stdout=HELP)

    def test_options(self):
        for flag in ("-m", "-p", "-c", "-n"):
            with self.subTest(flag=flag):
                self.check_cli(flag, error="missing argument for " + flag)
        for flag in ("--backend", "--bogus", "-n0", "--idsx", "--chatty", "--helpful", "-"):
            with self.subTest(flag=flag):
                self.check_cli(flag, "cpu", error="unknown option: " + flag)

    def test_inputs(self):
        for args in ((), ("-p", "!"), ("-m", "", "-p", "!")):
            with self.subTest(args=args):
                self.check_cli(*args, error="-m requires a model path")
        for args in ((), ("-p", ""), ("--chat", "-p", "")):
            with self.subTest(args=args):
                self.check_cli("-m", "missing", *args, error="-p requires a nonempty prompt")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.gguf"
            for data in (None, b"", b"GGUF\x03\x00\x00\x00"):
                with self.subTest(data=data):
                    if data is not None:
                        path.write_bytes(data)
                    self.check_cli("-m", path, "-p", "!", error="cannot load model")

    def test_numbers(self):
        for flag in ("-n", "-c"):
            for text in ("", "-1", "+1", " 1", "1 ", "1.5", "1a", "4294967296", "18446744073709551616"):
                with self.subTest(flag=flag, text=text):
                    self.check_cli(flag, text, error=flag + " requires a nonnegative integer")
        for text in ("0", "2049", "4294967295"):
            with self.subTest(text=text):
                self.check_cli("-m", "missing", "-p", "!", "-c", text, error="-c must be between 1 and 2048")


class ModelCLI(CLI):
    @classmethod
    def setUpClass(cls):
        if MODEL is None:
            raise unittest.SkipTest("supply MODEL for tokenizer, generation and malformed GGUF tests")

    def test_native_tokenization_only(self):
        # The only real runner invocations with a model. All positive counts,
        # including defaults and possibly invalid argv, use the session fixture.
        self.check_cli("-m", MODEL, "-p", "!", "-n", "0", exe=RUNNER)
        self.check_cli("-m", MODEL, "-p", "123", "--ids", "-c", "3", "-n", "0", exe=RUNNER, stderr=RAW)
        self.check_cli("-m", MODEL, "-p", "!", "--chat", "--ids", "-n", "0", exe=RUNNER, stderr=CHAT)

    def test_first_prediction_stops(self):
        # Leave room for feedback: the fixture rejects any step after a stop.
        for prompt, token, stop in (("2", 17, 151643), ("3", 18, 151645)):
            with self.subTest(stop=stop):
                self.check_cli(
                    "-m",
                    MODEL,
                    "-p",
                    prompt,
                    "--ids",
                    stdout=b"",
                    stderr=f"prompt: {token}\ngenerated: {stop}\n".encode(),
                )

    def test_stops_and_feedback(self):
        self.check_cli(
            "-m",
            MODEL,
            "-p",
            "123",
            "--ids",
            "-n",
            "6",
            "-c",
            "8",
            stdout=b"The capital\n",
            stderr=RAW + b"generated: 785 6722 198 151645\n",
        )
        self.check_cli(
            "-p",
            "!",
            "--chat",
            "--ids",
            "-m",
            MODEL,
            "-n",
            "5",
            "-c",
            "17",
            stdout=b"<|im_start|>!",
            stderr=CHAT + b"generated: 151644 0 151643\n",
        )
        self.check_cli("-m", MODEL, "-p", "123", "-n", "6", stdout=b"The capital\n")

    def test_defaults_and_boundaries(self):
        one = ("-m", MODEL, "-p", "!")
        self.check_cli(*one, stdout=b"!" * 32)
        self.check_cli(*one, "-c", "32", stdout=b"!" * 32)
        self.check_cli(*one, "-c", "31", error=budget(1))
        self.check_cli(*one, "-n", "0001", "-c", "1", "--ids", stdout=b"!", stderr=b"prompt: 0\ngenerated: 0\n")
        self.check_cli(*one, "-n", "2", "-c", "1", error=budget(1))
        self.check_cli(*one, "-n", "2048", stdout=b"!" * 2048)
        for count in ("2049", "4294967295"):
            with self.subTest(count=count):
                self.check_cli(*one, "-n", count, error=budget(1))
        three = ("-m", MODEL, "-p", "123", "--ids")
        self.check_cli(*three, "-n", "0", "-c", "2", error=budget(3))
        self.check_cli(*three, "-n", "1", "-c", "3", stdout=b"The", stderr=RAW + b"generated: 785\n")
        self.check_cli(*three, "-n", "2", "-c", "3", error=budget(3))
        self.check_cli(*one, "--chat", "-n", "5", "-c", "16", error=budget(13))
        self.check_cli(
            "-m", MODEL, "-p", "1" * 2048, "-c", "2048", "-n", "0", "--ids", stderr=b"prompt:" + b" 16" * 2048 + b"\n"
        )

    def test_invalid_prompt(self):
        for prompt in (b"\x80", b"x\xc0\xaf", b"\xed\xa0\x80", b"\xf4\x90\x80\x80", b"\xe2\x82", b"1" * 2049):
            with self.subTest(prompt=prompt[:8]):
                self.check_cli("-m", MODEL, "-p", prompt, "--ids", error="cannot encode prompt")

    def test_malformed_gguf(self):
        h = gguf.header(MODEL)
        size = len(h) + gguf.PAYLOAD
        with tempfile.NamedTemporaryFile() as tmp:
            tmp.write(h)
            tmp.flush()
            args = ("-m", tmp.name, "-p", "123", "--ids", "-n", "0")
            for length in (len(h), size - 1, size + 1, gguf.HEADER_LIMIT + gguf.PAYLOAD + 1):
                with self.subTest(length=length):
                    tmp.truncate(length)
                    self.check_cli(*args, error="cannot load model")
            tmp.truncate(size)
            # Positive control: optional records and the zero-filled sparse
            # payload must be valid before testing individual corruptions.
            self.check_cli(*args, stderr=RAW)
            fd = tmp.fileno()
            for edits, error in (
                (gguf.mutations, "cannot load model"),
                (gguf.tokenizer_mutations, "invalid tokenizer"),
            ):
                for reason, at, data in edits(h):
                    with self.subTest(reason=reason):
                        original = os.pread(fd, len(data), at)
                        self.assertEqual(len(original), len(data))
                        self.assertNotEqual(data, original)
                        self.assertEqual(os.pwrite(fd, data, at), len(data))
                        try:
                            self.check_cli(*args, error=error)
                        finally:
                            self.assertEqual(os.pwrite(fd, original, at), len(original))


if __name__ == "__main__":
    if len(sys.argv) > 2:
        sys.exit("usage: test_runner.py [MODEL]")
    if len(sys.argv) == 2:
        MODEL = Path(sys.argv.pop()).resolve(strict=True)
        if not MODEL.is_file():
            sys.exit("MODEL must be a regular GGUF file")
    unittest.main()
