"""Offline N7 wire and output checks. Only an isolated pipe sender runs as a child."""

import hashlib
import json
import struct
import sys
import tempfile
import unittest
from contextlib import nullcontext
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reference
import replay
import supervise as gate
from test_ops import BLOBS, SEQ, acquired
from test_parity import proof, replace
from test_supervise import BDF, GPU, MINOR

# Unrelated to the production prompt spellings, but with the same feedback edges.
GREEDY = (50, 51, 52, 60, 61, 62, 63, 64)
IDS = (*range(10, 15), *GREEDY[:2], *range(20, 35), *GREEDY[3:7])
PIECES = (b" Paris", b".", b"\n", b"Hello", b", ", b"\xc3", b"\xa9", b"!")

# Specify the NASM wire order independently of the supervisor's decoder.
HEADER = [
    "seq",
    "launches",
    "calls",
    "pad",
    "resident_kib",
    "requested_kib",
    "hdp_va",
    "signal_va",
    "signal",
    "ticket",
    "wptr",
    "rptr",
    "ptrs_va",
    "args_va",
    "eop_va",
    "cwsr_va",
    "ring_va",
    "ring_bytes",
    "queue_id",
    "gpu_id",
    "minor",
    "cwsr_size",
    "ctl_stack_size",
    "cwsr_total",
    "kfd_major",
    "kfd_minor",
    "doorbell_va",
    "weights_va",
    "arena_va",
    "weight_bytes",
    "arena_floats",
]


def before(header, body):
    return struct.pack("<49Q", *(header[key] for key in HEADER), *header["code"], *header["blobs"]) + body


def after(record):
    fields = ("seq", "signal", "ticket", "wptr", "tail", "rptr", "guards_ok")
    return struct.pack("<7Q", *(record[key] for key in fields))


def frame(index, tail, pos, context, greedy, token, *, swap=False, **changes):
    def edit(calls):
        replace(calls, 0, 7, token)
        if swap:
            key, value = calls[3][4], calls[4][4]
            replace(calls, 3, 4, value)
            replace(calls, 4, 4, key)

    return proof(pos, context=context, greedy=greedy, seq=SEQ + index, tail=tail, edit=edit, **changes)


def transcript(case):
    if case == "replay":
        context, positions, tokens, prefill = 128, (*range(7), *range(19)), IDS, 26
    elif case == "raw":
        context, positions, tokens, prefill = 7, range(7), IDS[:7], 4
    else:
        context, positions, tokens, prefill = 19, range(19), IDS[7:], 14
    tail = 0
    previous = b""
    chunks, records, bodies = [], [], []
    for i, (pos, token) in enumerate(zip(positions, tokens, strict=True)):
        greedy = i >= prefill
        header, body = frame(i, tail, pos, context, greedy, token)
        chunks.append(previous + before(header, body))
        bodies.append(body)
        tail += header["pad"] + (27425 if greedy else 27311)
        result = dict(acquired(SEQ + i, tail), ticket=481 if greedy else 479)
        previous = after(result)
        records.extend((header, result))
    records.append({"phase": "closed", "batches": len(tokens)})
    chunks.append(previous + struct.pack("<Q", len(tokens)))
    return chunks, records, bodies


# A chunk is exactly the output permitted by one A (and optional forced IDs) or G.
# Keep stdout open on rejected complete frames: EOF itself would veto a grant.
# Watch stdin while writing large frames so an early rejection cannot deadlock.
SENDER = """
import os, select, sys
expected = bytes.fromhex(sys.argv[1])
paths = sys.argv[3:-2]
for index, path in enumerate(paths):
    for byte in expected:
        if os.read(0, 1) != bytes([byte]):
            sys.exit(2)
    expected = b'G'
    with open(path, 'rb') as stream:
        while data := stream.read(select.PIPE_BUF):
            if index + 1 < len(paths) or sys.argv[2] == 'wait':
                readable, _, _ = select.select([0], [1], [])
                if readable:
                    sys.exit(3 if os.read(0, 1) or index + 1 < len(paths) else 0)
            if os.write(1, data) != len(data):
                sys.exit(4)
if sys.argv[2] == 'eof':
    os.close(1)
if os.read(0, 1):
    sys.exit(5)
"""


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        path = root / "reference.bin"
        result = root / "vectors.bin"
        with path.open("wb") as reference_file, result.open("wb") as output:
            reference_file.write(reference.HEADER.pack(reference.MAGIC, *IDS, *GREEDY, *map(len, PIECES)))
            reference_file.write(b"".join(PIECES))
            for token in GREEDY:
                vector = bytearray(151936 * 4)
                struct.pack_into("<f", vector, 4 * token, 10.0)
                output.write(vector)
                for _ in range(3):
                    reference_file.write(vector)
        with path.open("rb") as stream:
            cls.ref = reference.load(path, hashlib.file_digest(stream, "sha256").hexdigest())
        cls.result = result

    def exchange(self, *chunks, case="raw", accept=False, eof=False, log=lambda: None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / "001"
            start = b"A" + (struct.pack("<26I", *IDS) if case == "replay" else b"")
            command = [sys.executable, "-I", "-c", SENDER, start.hex(), "eof" if eof or accept else "wait"]
            for index, chunk in enumerate(chunks):
                path = root / str(index)
                path.write_bytes(chunk)
                command.append(str(path))
            with nullcontext() if accept else self.assertRaises(RuntimeError):
                gate.run_one(
                    command,
                    directory,
                    BDF,
                    SEQ,
                    GPU,
                    MINOR,
                    log,
                    gate.Cancellation(),
                    exchange_fn=partial(replay.exchange, blobs=BLOBS, case=case, ref=self.ref),
                    timeout=5,
                    binary=True,
                )
            status = json.loads((directory / "status.json").read_bytes())
            self.assertEqual(status["exit"], 0, status)
            if accept:
                records = [json.loads(line) for line in (directory / "stdout.jsonl").read_bytes().splitlines()]
                return records, (directory / "batches.bin").read_bytes()

    def test_full_transcripts_and_evidence(self):
        for case in ("replay", "raw", "chat"):
            with self.subTest(case=case):
                chunks, records, bodies = transcript(case)
                actual, binary = self.exchange(*chunks, case=case, accept=True)
                self.assertEqual(actual, records)
                self.assertEqual(binary, b"".join(bodies))

    def test_invalid_frames_never_receive_a_grant(self):
        header, body = frame(0, 0, 0, 7, False, IDS[0])
        for change in (
            {"calls": 1 << 63},
            {"launches": 481},
            {"seq": SEQ + 1},
            {"resident_kib": 1},
            {"ring_bytes": 131072},
            {"ctl_stack_size": header["cwsr_size"] + 1},
            {"pad": 1},
            {"blobs": [*BLOBS[:-1], 0]},
        ):
            with self.subTest(change=change):
                self.exchange(before({**header, **change}, body))
        for offset in (0, 479 * 36, 479 * (36 + 64), len(body) - 1):
            damaged = bytearray(body)
            damaged[offset] ^= 1
            with self.subTest(offset=offset):
                self.exchange(before(header, damaged))
        request = before(header, body)
        for size in (48 * 8, len(request) - 1):
            self.exchange(request[:size], eof=True)
        self.exchange(request + after(dict(acquired(SEQ, 27311), ticket=479)))

    def test_valid_graph_but_wrong_schedule_or_binding(self):
        chunks, records, _ = transcript("raw")
        for index, changes in (
            (0, {"context": 8}),
            (1, {"pos": 0}),
            (1, {"queue_id": 6}),
            (1, {"swap": True}),
            (3, {"greedy": True}),
            (4, {"greedy": False}),
            (5, {"token": IDS[6]}),
        ):
            with self.subTest(index=index, changes=changes):
                args = {"pos": index, "context": 7, "greedy": index >= 4, "token": IDS[index]}
                previous = after(records[2 * index - 1]) if index else b""
                bad = frame(index, records[2 * index]["wptr"], **{**args, **changes})
                self.exchange(*chunks[:index], previous + before(*bad))
        chunks, records, _ = transcript("replay")
        for pos, token in ((7, IDS[7]), (0, IDS[0])):
            bad = frame(7, records[14]["wptr"], pos, 128, False, token)
            self.exchange(*chunks[:7], after(records[13]) + before(*bad), case="replay")

    def test_acquisition_must_precede_next_grant(self):
        chunks, records, _ = transcript("raw")
        for field, value in (("signal", 0), ("ticket", 478), ("tail", 0), ("guards_ok", 0), ("guards_ok", 2)):
            with self.subTest(field=field, value=value):
                damaged = after({**records[1], field: value})
                self.exchange(chunks[0], damaged + chunks[1][len(damaged) :])
        self.exchange(chunks[0], after(records[1])[:-1], eof=True)

    def test_journal_failure_stops_before_publication(self):
        checks = 0

        def log():
            nonlocal checks
            checks += 1
            if checks == 2:
                raise RuntimeError("journal fault")

        self.exchange(before(*frame(0, 0, 0, 7, False, IDS[0])), log=log)

    def test_exact_close_and_eof(self):
        chunks, records, _ = transcript("raw")
        self.exchange(chunks[0], after(records[1]) + struct.pack("<Q", 1), eof=True)
        last = chunks[-1]
        for end in (last[:-9], last[:-1], last[:-8] + struct.pack("<Q", 6), last + b"!"):
            with self.subTest(end=end):
                self.exchange(*chunks[:-1], end, eof=True)

    def test_exact_cli_text_and_ids(self):
        for case, text, ids in (
            ("raw", b" Paris.\n", b"prompt: 10 11 12 13 14\ngenerated: 50 51 52\n"),
            (
                "chat",
                b"Hello, \xc3\xa9!",
                b"prompt: 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34\ngenerated: 60 61 62 63 64\n",
            ),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                result, tokens = root / "result", root / "ids"
                result.write_bytes(text)
                tokens.write_bytes(ids)
                replay.check_output(case, self.ref, result, tokens, root / "report")
                for i, (wrong_text, wrong_ids) in enumerate(
                    (
                        (text + b"\n", ids),
                        (text[:-1], ids),
                        (text, ids.replace(b": ", b": 0 ", 1)),
                        (text, ids[:-2] + b"9\n"),
                    )
                ):
                    result.write_bytes(wrong_text)
                    tokens.write_bytes(wrong_ids)
                    with self.subTest(i=i), self.assertRaises(RuntimeError):
                        replay.check_output(case, self.ref, result, tokens, root / f"bad-{i}")

    def test_replay_checks_final_vector_and_empty_stderr(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tokens = root / "ids"
            tokens.write_bytes(b"")
            replay.check_output("replay", self.ref, self.result, tokens, root / "report")
            tokens.write_bytes(b"!")
            with self.assertRaises(RuntimeError):
                replay.check_output("replay", self.ref, self.result, tokens, root / "unexpected-ids")
            tokens.write_bytes(b"")
            damaged = root / "result"
            damaged.write_bytes(self.result.read_bytes())
            with damaged.open("r+b") as stream:
                stream.seek(-4, 2)
                stream.write(struct.pack("<f", 11.0))
            with self.assertRaises(RuntimeError):
                replay.check_output("replay", self.ref, damaged, tokens, root / "wrong-argmax")
            with damaged.open("r+b") as stream:
                stream.truncate(damaged.stat().st_size - 4)
            with self.assertRaises(RuntimeError):
                replay.check_output("replay", self.ref, damaged, tokens, root / "truncated")


if __name__ == "__main__":
    unittest.main()
