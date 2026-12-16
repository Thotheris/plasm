"""Offline model batches: no model, native client, or hardware required."""

import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph
import oracle
import parity
import supervise as gate
from test_ops import BLOBS, SEQ, acquired, batch, closed, done, line
from test_supervise import BDF, GPU, MINOR

# One grid per stage, independently of ops._grids and graph.validate.
BLOCK = (1, 2048, 1024, 1024, 16, 16, 8, 8, 16, 1024, 32, 1, 3072, 3072, 96, 1024, 32)
FULL = (32,) + BLOCK * 28 + (1, 151936)
GREEDY = FULL + (128, 1)


def model(pos=0, context=128, greedy=False):
    # Pack a synthetic GGUF payload in consumption order, not file order.
    end = 0

    def tensor(cols, rows=0):
        nonlocal end
        start = end
        end += cols // 32 * 34 * rows if rows else cols * 4
        return start

    embedding = tensor(1024, 151936)
    calls = [(0, 0, 0, 0, embedding, 1024, 0, 151935, 0)]
    for layer in range(28):
        keys = 153984 + layer * context * 2048
        values = keys + context * 1024
        key = keys + pos * 1024
        value = values + pos * 1024
        calls.extend(
            [
                (2, 1024, 0, 0, tensor(1024), 1024, 1, 0, 0),
                (1, 2048, 1024, 0, tensor(1024, 2048), 1024, 2048, 0, 0),
                (1, key, 1024, 0, tensor(1024, 1024), 1024, 1024, 0, 0),
                (1, value, 1024, 0, tensor(1024, 1024), 1024, 1024, 0, 0),
                (2, 2048, 2048, 0, tensor(128), 128, 16, 0, 0),
                (3, 2048, 2048, 0, 0, 128, 16, pos, 0),
                (2, key, key, 0, tensor(128), 128, 8, 0, 0),
                (3, key, key, 0, 0, 128, 8, pos, 0),
                (4, 4096, 2048, keys, values, 128, 16, pos, 8),
                (1, 1024, 4096, 0, tensor(2048, 1024), 2048, 1024, 0, 0),
                (5, 0, 0, 1024, 0, 1024, 0, 0, 0),
                (2, 1024, 0, 0, tensor(1024), 1024, 1, 0, 0),
                (1, 2048, 1024, 0, tensor(1024, 3072), 1024, 3072, 0, 0),
                (1, 5120, 1024, 0, tensor(1024, 3072), 1024, 3072, 0, 0),
                (6, 2048, 2048, 5120, 0, 3072, 0, 0, 0),
                (1, 1024, 2048, 0, tensor(3072, 1024), 3072, 1024, 0, 0),
                (5, 0, 0, 1024, 0, 1024, 0, 0, 0),
            ]
        )
    calls.extend(
        [
            (2, 1024, 0, 0, tensor(1024), 1024, 1, 0, 0),
            (1, 2048, 1024, 0, embedding, 1024, 151936, 0, 0),
        ]
    )
    if greedy:
        calls.append((7, 0, 2048, 0, 0, 151936, 128, 0, 0))
    return calls, end, 153984 + context * 57344


def replace(calls, index, field, value):
    row = calls[index]
    calls[index] = (*row[:field], value, *row[field + 1 :])


def proof(pos=0, *, context=128, greedy=False, seq=SEQ, tail=0, edit=None, **changes):
    calls, weights, arena = model(pos, context, greedy)
    if edit:
        edit(calls)
    grids = GREEDY if greedy else FULL
    remaining = 131072 - tail % 131072
    kib = ((weights + 4095) // 4096 + (arena + 1023) // 1024 + 4) * 4
    # Reuse only N5's synthetic placement, not its one-call binary.
    header, _ = batch(
        seq=seq,
        tail=tail,
        calls=len(calls),
        launches=len(grids),
        weight_bytes=weights,
        arena_floats=arena,
        resident_kib=kib,
        requested_kib=kib,
        pad=remaining if remaining < len(grids) * 64 + 16 else 0,
    )
    header.update(changes)
    raw = bytearray()
    for call in calls:
        raw.extend(struct.pack("<9I", *call))
    packet = []
    for i, groups in enumerate(grids):
        op, *args = calls[min(i, len(calls) - 1)]
        raw.extend(struct.pack("<QQ8I16x", header["weights_va"], header["arena_va"], *args))
        queue = dict(header, code_va=header["code"][8 if i == 480 else op])
        packet.extend(
            gate._dispatch(queue, groups=groups, record=i, ticket=i + 1, local=32, resource=64, rsrc1=0x60AC0003)
        )
    packet.extend(gate._fence(header, seq))
    raw.extend(struct.pack(f"<{len(packet)}I", *packet))
    return header, bytes(raw)


def check(header, raw, tail=0, case="sessions"):
    return parity.check_before(header, raw, SEQ, GPU, MINOR, tail, BLOBS, case)


class BatchTests(unittest.TestCase):
    def test_final_cache_vector_and_reservation(self):
        for greedy, count, launches in ((False, 479, 479), (True, 480, 481)):
            calls, weights, arena = model(2047, 2048, greedy)
            self.assertEqual(calls[27 * 17 + 4][1] + 1024, arena)
            self.assertEqual(graph.validate(calls, weights, arena), (2047, 2048))
            reserve = 64 * launches + 16
            for remaining in (reserve, reserve - 1, 1):
                tail = 3 * 131072 - remaining
                header, raw = proof(2047, context=2048, greedy=greedy, tail=tail)
                self.assertEqual((header["calls"], header["launches"]), (count, launches))
                words = launches * 57 + 8
                self.assertEqual(len(raw), count * 36 + (30784 if greedy else 30656) + words * 4)
                pad = 0 if remaining == reserve else remaining
                self.assertEqual(check(header, raw, tail), tail + pad + words)
                with self.assertRaises(RuntimeError):
                    check(dict(header, pad=pad + 1), raw, tail)

    def test_graph_rejects_aliases_shapes_and_out_of_bounds(self):
        calls, weights, arena = model(1, 2, True)
        for index, field, value in (
            (0, 7, 151936),
            (1, 4, weights - 32),
            (2, 6, 1024),
            (3, 1, 153984),
            (4, 1, calls[3][1]),
            (4, 4, calls[3][4]),
            (5, 4, calls[7][4] + 32),
            (6, 7, 0),
            (8, 4, 1),
            (9, 1, 2048),
            (9, 4, 153984),
            (9, 8, 16),
            (17 + 9, 3, 153984),
            (14, 1, 2048),
            (15, 3, 2048),
            (16, 5, 2048),
            (27 * 17 + 4, 1, arena - 1023),
            (-2, 4, calls[2][4]),
            (-2, 6, 151935),
            (-1, 1, 2048 - 128),
            (-1, 1, 153984),
            (-1, 6, 127),
            (-1, 8, 1),
        ):
            changed = calls.copy()
            replace(changed, index, field, value)
            with self.subTest(index=index, field=field, value=value), self.assertRaises(RuntimeError):
                graph.validate(changed, weights, arena)
        for bad in (
            model(2, 2),
            model(0, 0),
            model(0, 2049),
            (calls, weights - 32, arena),
            (calls, weights, arena + 1),
            (calls[:-2], weights, arena),
            (calls + calls[-1:], weights, arena),
        ):
            with self.assertRaises(RuntimeError):
                graph.validate(*bad)

    def test_expansion_and_packet_faults(self):
        header, raw = proof(greedy=True)
        slots = 480 * 36
        packets = slots + 30784
        for offset in (
            slots,
            slots + 240 * 64 + 20,
            packets - 1,
            *(
                packets + (57 * stage + word) * 4
                for stage, word in ((0, 28), (201, 12), (478, 53), (479, 53), (480, 33), (480, 5), (480, 53))
            ),
            len(raw) - 8,
        ):
            damaged = bytearray(raw)
            damaged[offset] ^= 1
            with self.subTest(offset=offset), self.assertRaises(RuntimeError):
                check(header, bytes(damaged))
        # Same Argmax slot contents but stage two points at stage one's address.
        damaged = bytearray(raw)
        struct.pack_into("<Q", damaged, packets + (480 * 57 + 50) * 4, header["args_va"] + 479 * 64)
        with self.assertRaises(RuntimeError):
            check(header, bytes(damaged))
        for bad in (raw[:-1], raw + b"\0"):
            with self.assertRaises(RuntimeError):
                check(header, bad)
        for case in ("logits", "all"):
            with self.assertRaises(RuntimeError):
                check(header, raw, case=case)


# A model batch exceeds Linux's single-argument limit. Replay files over a real
# pipe, exiting nonzero on a missing, out-of-order, or leaked publication grant.
REPLAY = """
import os, select, sys
for i, path in enumerate(sys.argv[2:-2]):
    if os.read(0, 1) != (b'G' if i else b'A'):
        sys.exit(2)
    with open(path, 'rb') as stream:
        # A rejected header can close stdin before the payload fits the pipe.
        while data := stream.read(select.PIPE_BUF):
            readable, _, _ = select.select([0], [1], [])
            if readable:
                sys.exit(3 if os.read(0, 1) else 0)
            if os.write(1, data) != len(data):
                sys.exit(3)
if sys.argv[1] != 'eof' and os.read(0, 1):
    sys.exit(4)
"""


def request(header, raw):
    return line(**header) + raw


def completion(seq=SEQ, tail=27311, launches=479, **changes):
    record = acquired(seq, tail)
    record.update(ticket=launches)
    record.update(changes)
    return line(**record)


def schedule(queues):
    # Independent wire transcript. Each chunk starts after a single A or G;
    # only the final reply in each queue includes a teardown.
    chunks = []
    records = []
    payloads = []
    previous = b""
    for queue_id, (context, positions, greedy_steps) in enumerate(queues, 5):
        tail = 0
        for step, pos in enumerate(positions):
            seq = SEQ + len(chunks)
            greedy = step in greedy_steps
            header, raw = proof(pos, context=context, greedy=greedy, seq=seq, tail=tail, queue_id=queue_id)
            records.append(line(**header))
            payloads.append(raw)
            chunks.append(previous + records[-1] + raw)
            remaining = 131072 - tail % 131072
            if remaining < (30800 if greedy else 30672):
                tail += remaining
            tail += 27425 if greedy else 27311
            previous = completion(seq, tail, 481 if greedy else 479)
            if step == len(positions) - 1:
                previous += closed(len(positions))
            records.append(previous)
    end = done(len(chunks), len(queues))
    chunks.append(previous + end)
    return chunks, records, payloads, end


SESSIONS = ((6, (0, 1, 2, 3, 4, 5, 0, 1, 0, 1, 2), {8, 10}), (6, (0, 1), set()))
LOGITS = ((128, (*range(7), *range(19)), set()),)


class ExchangeTests(unittest.TestCase):
    def replay(self, *chunks, case="sessions", reject=True, log=lambda: None, eof=False):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        directory = root / "001"
        command = [sys.executable, "-I", "-c", REPLAY, "eof" if eof else "wait"]
        for i, chunk in enumerate(chunks):
            path = root / f"chunk-{i}"
            path.write_bytes(chunk)
            command.append(str(path))
        with self.assertRaises(RuntimeError) if reject else nullcontext():
            gate.run_one(
                command,
                directory,
                BDF,
                SEQ,
                GPU,
                MINOR,
                log,
                gate.Cancellation(),
                exchange_fn=partial(parity.exchange, blobs=BLOBS, case=case),
                timeout=4,
                binary=True,
            )
        status = json.loads((directory / "status.json").read_bytes())
        self.assertEqual(status["exit"], 0, status)
        return directory

    def test_exact_schedules_and_evidence(self):
        for case, queues in (("sessions", SESSIONS), ("logits", LOGITS)):
            with self.subTest(case=case):
                chunks, records, payloads, end = schedule(queues)
                directory = self.replay(*chunks, case=case, reject=False)
                self.assertEqual((directory / "batches.bin").read_bytes(), b"".join(payloads))
                self.assertEqual((directory / "stdout.jsonl").read_bytes(), b"".join(records) + end)

    def test_abbreviated_or_extra_queues(self):
        chunks, records, _, _ = schedule(SESSIONS)
        # The first queue includes both modes and resets even without its last step.
        self.replay(*chunks[:10], records[19] + closed(10) + done(10))
        self.replay(*chunks[:10], records[19] + closed(10) + request(*proof(context=6, seq=SEQ + 10, queue_id=6)))
        acquired_last = records[21].splitlines(keepends=True)[0]
        extra = proof(3, context=6, seq=SEQ + 11, tail=json.loads(acquired_last)["tail"])
        self.replay(*chunks[:11], acquired_last + request(*extra))
        self.replay(*chunks[:11], records[21] + done(11))
        self.replay(*chunks[:12], records[23] + closed(1) + done(12, 2))
        self.replay(*chunks[:-1], records[-1] + request(*proof(context=6, seq=SEQ + 13, queue_id=7)))
        chunks, records, _, _ = schedule(LOGITS)
        self.replay(*chunks[:12], records[23] + closed(12) + done(12), case="logits")
        self.replay(*chunks[:-1], records[-1] + done(25), case="logits")
        self.replay(*chunks[:-1], chunks[-1] + b"!", case="logits")

    def test_schedule_violation_withholds_grant(self):
        # Each replacement is a complete valid token with the right sequence,
        # queue and absolute tail; only the approved schedule distinguishes it.
        transcripts = {}
        for case, queues, index, pos, greedy in (
            ("sessions", SESSIONS, 0, 0, True),
            ("sessions", SESSIONS, 1, 0, False),
            ("sessions", SESSIONS, 8, 0, False),
            ("sessions", SESSIONS, 9, 1, True),
            ("sessions", SESSIONS, 12, 1, True),
            ("logits", LOGITS, 6, 0, False),
            ("logits", LOGITS, 7, 7, False),
        ):
            with self.subTest(case=case, index=index):
                if case not in transcripts:
                    chunks, records, _, _ = schedule(queues)
                    transcripts[case] = chunks, records
                chunks, records = transcripts[case]
                header = json.loads(records[2 * index])
                replacement = proof(
                    pos,
                    context=queues[0][0],
                    greedy=greedy,
                    seq=SEQ + index,
                    tail=header["wptr"],
                    queue_id=header["queue_id"],
                )
                previous = records[2 * index - 1] if index else b""
                self.replay(*chunks[:index], previous + request(*replacement), case=case)
        self.replay(request(*proof(context=7)))

    def test_no_grant_for_malformed_or_aliased_batch(self):
        header, raw = proof(context=6)
        for changes in (
            {"calls": True},
            {"calls": 1 << 63},
            {"launches": 513},
            {"calls": 478},
            {"launches": 480},
            {"ticket": 1},
            {"pad": 1},
            {"resident_kib": 1},
            {"extra": 0},
        ):
            with self.subTest(changes=changes):
                payload = b"" if changes.keys() & {"calls", "launches"} else raw
                self.replay(request({**header, **changes}, payload))
        self.replay(request(header, raw[:-1]), eof=True)
        self.replay(request(header, raw) + completion())
        self.replay(request(*proof(1, context=6)))
        self.replay(request(*proof(greedy=True)), case="logits")
        self.replay(request(*proof(context=127)), case="logits")
        # All bytes (calls, slots and PM4) agree; only the graph is wrong.
        self.replay(request(*proof(context=6, edit=lambda calls: replace(calls, 14, 1, 2048))))
        chunks, records, _, _ = schedule(SESSIONS)
        greedy = proof(
            context=6,
            greedy=True,
            seq=SEQ + 8,
            tail=json.loads(records[16])["wptr"],
            edit=lambda calls: replace(calls, -1, 1, 1920),
        )
        self.replay(*chunks[:8], records[15] + request(*greedy))
        self.replay(request(header, raw[:-4] + b"bad!"))

    def test_no_second_grant_on_replay_or_substitution(self):
        first = request(*proof(context=6))

        def swap_weights(calls):
            k, v = calls[3][4], calls[4][4]
            replace(calls, 3, 4, v)
            replace(calls, 4, 4, k)

        for changes in (
            {"pos": 2},
            {"seq": SEQ},
            {"tail": 0},
            {"queue_id": 6},
            {"weights_va": 0x500001000},
            {"edit": swap_weights},
        ):
            args = {"pos": 1, "context": 6, "seq": SEQ + 1, "tail": 27311, **changes}
            with self.subTest(changes=changes):
                self.replay(first, completion() + request(*proof(**args)))
        for changes in ({"guards_ok": False}, {"signal": SEQ - 1}, {"ticket": 478}, {"wptr": 0}):
            with self.subTest(changes=changes):
                self.replay(first, completion(**changes))

    def test_journal_interrupt_before_publication(self):
        checks = 0

        def journal():
            nonlocal checks
            checks += 1
            if checks == 2:
                raise RuntimeError("journal fault")

        directory = self.replay(request(*proof(context=6)), log=journal)
        self.assertIn("journal fault", (directory / "status.json").read_text())


class OracleApprovalTests(unittest.TestCase):
    def test_missing_or_stale_library_approval(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bindir = root / "bin"
        bindir.mkdir()
        model_path = root / "model"
        model_path.write_bytes(b"fixture")
        manifest = []
        for name in sorted(oracle.LIBRARIES):
            library = bindir / name
            library.write_bytes(name.encode())
            (bindir / name.removesuffix(".1")).symlink_to(name)
            manifest.append(f"{hashlib.sha256(library.read_bytes()).hexdigest()}  {name}\n")
        approved = hashlib.sha256("".join(manifest).encode()).hexdigest()
        self.enterContext(patch.object(oracle, "MODEL_SHA256", hashlib.sha256(b"fixture").hexdigest()))
        # Only ELF inspection is outside this test: measure real files and links.
        self.enterContext(patch.object(oracle, "_dynamic", return_value={}))
        self.enterContext(patch.dict(os.environ, clear=True))
        with (
            self.assertRaisesRegex(RuntimeError, "PLASM_PARITY_ORACLE_SHA256"),
            oracle.inputs(root, model_path, root, "logits"),
        ):
            self.fail("missing oracle approval admitted")
        os.environ["PLASM_PARITY_ORACLE_SHA256"] = approved
        reviewed = root / "reviewed"
        reviewed.mkdir()
        with oracle.inputs(reviewed, model_path, root, "logits") as pinned:
            self.assertTrue(pinned.samefile(model_path))
        (bindir / "libllama.so.1").write_bytes(b"changed")
        with (
            self.assertRaisesRegex(RuntimeError, "PLASM_PARITY_ORACLE_SHA256"),
            oracle.inputs(root, model_path, root, "logits"),
        ):
            self.fail("stale oracle approval admitted")


if __name__ == "__main__":
    unittest.main()
