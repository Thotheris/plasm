"""Read the pinned CPU-only parity capture and compare the NASM replay.

Q3N7REF1 is little endian: header (magic, inputs, greedy IDs, piece lengths),
eight concatenated byte pieces, then eight triples of CPU/F32/Q8 float32
vectors. No padding or trailer. Only the externally reviewed SHA is trusted.
"""

import hashlib
import math
import os
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import oracle

MAGIC = b"Q3N7REF1"
HEADER = struct.Struct("<8s26I8I8I")
VOCAB = 151936
PIECE_MAX = 4096
CHECKPOINTS = (("raw", 4), ("raw", 5), ("raw", 6), *(("chat", pos) for pos in range(14, 19)))
RESULT_BYTES = len(CHECKPOINTS) * VOCAB * 4
# Same order and inclusive peak/RMSE ceilings as rdna2/tests/parity.cpp.
LIMITS = (("CPU", 0.005, 0.005), ("F32", 0.01, 0.01), ("Q8", 2.0, 0.25))


def _read(path, minimum, maximum):
    with oracle._regular(path) as stream:
        before = oracle._identity(os.fstat(stream.fileno()))
        size = before["size"]
        if not minimum <= size <= maximum:
            raise RuntimeError(f"unexpected file size {size}: {path}")
        data = stream.read(size)
        if (
            len(data) != size
            or stream.read(1)
            or before != oracle._identity(os.fstat(stream.fileno()))
            or before != oracle._identity(os.stat(path))
        ):
            raise RuntimeError(f"input changed during read: {path}")
        return data


def _prediction(where, scores):
    # Strict improvement preserves the first (lowest ID) maximum on ties.
    best = second = -math.inf
    token = 0
    for i, value in enumerate(scores):
        if not math.isfinite(value):
            raise RuntimeError(f"{where} nonfinite logit {i}")
        if value > best:
            token, best, second = i, value, best
        elif value > second:
            second = value
    return token, best - second


def _compare(where, limits, target, ref, actual, expected, token, gap):
    name, peak_limit, rms_limit = limits
    peak = total = 0.0
    worst = 0
    for i, (x, y) in enumerate(zip(ref, actual, strict=True)):
        delta = abs(x - y)
        if delta > peak:
            worst, peak = i, delta
        total += delta * delta
    rms = math.sqrt(total / VOCAB)
    stats = (
        f"{name}/{target} max_abs={peak:.9g} rmse={rms:.9g} worst={worst} "
        f"ref={ref[worst]:.9g} actual={actual[worst]:.9g} ref_gap={gap:.9g}"
    )
    if expected != token or peak > peak_limit or rms > rms_limit:
        raise RuntimeError(f"{where} greedy={expected}/{token} {stats}")
    return stats


def _vectors(data, offset):
    values = memoryview(data)[offset:].cast("f")
    for start in range(0, len(values), VOCAB):
        yield values[start : start + VOCAB]


@dataclass(frozen=True, slots=True)
class Reference:
    ids: tuple[int, ...]
    greedy: tuple[int, ...]
    pieces: tuple[bytes, ...]
    _data: bytes = field(repr=False)
    _gaps: tuple[float, ...]

    def compare(self, result_path, report_path):
        with Path(report_path).open("x", encoding="utf-8") as report:
            try:
                result = _read(result_path, RESULT_BYTES, RESULT_BYTES)
                refs = _vectors(self._data, -len(LIMITS) * RESULT_BYTES)
                gaps = iter(self._gaps)
                for (case, pos), expected, values in zip(CHECKPOINTS, self.greedy, _vectors(result, 0), strict=True):
                    where = f"{case} position={pos}"
                    token, _ = _prediction(f"{where} gfx1030", values)
                    print(f"{where} greedy={token}", file=report)
                    for limits in LIMITS:
                        stats = _compare(where, limits, "gfx1030", next(refs), values, expected, token, next(gaps))
                        print(f"  {stats}", file=report)
            except RuntimeError as error:
                print(f"FAILED: {error}", file=report)
                raise
            print("replay parity passed", file=report)


def load(path, sha):
    if sys.byteorder != "little" or struct.calcsize("f") != 4:
        raise RuntimeError("replay requires a little-endian float32 host")
    fixed = HEADER.size + len(LIMITS) * RESULT_BYTES
    data = _read(path, fixed + len(CHECKPOINTS), fixed + len(CHECKPOINTS) * PIECE_MAX)
    if hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError("PLASM_REPLAY_REFERENCE_SHA256 must match the reviewed reference")
    fields = HEADER.unpack_from(data)
    ids, greedy, lengths = fields[1:27], fields[27:35], fields[35:]
    if fields[0] != MAGIC or max(ids) >= VOCAB or max(greedy) >= VOCAB:
        raise RuntimeError("invalid replay reference header or token ID")
    if 151643 in greedy or 151645 in greedy or ids[5:7] != greedy[:2] or ids[22:] != greedy[3:7]:
        raise RuntimeError("reference inputs do not match uninterrupted greedy feedback")
    if min(lengths) < 1 or max(lengths) > PIECE_MAX or len(data) != fixed + sum(lengths):
        raise RuntimeError("invalid replay reference piece lengths or file size")
    pieces = []
    offset = HEADER.size
    for length in lengths:
        pieces.append(data[offset : offset + length])
        offset += length

    # Validate all three sources before the supervisor can grant a batch.
    vectors = _vectors(data, offset)
    gaps = []
    for (case, pos), expected in zip(CHECKPOINTS, greedy, strict=True):
        where = f"{case} position={pos}"
        cpu = next(vectors)
        token, gap = _prediction(f"{where} CPU", cpu)
        if token != expected:
            raise RuntimeError(f"{where} CPU greedy={expected}/{token} ref_gap={gap:.9g}")
        gaps.append(gap)
        for limits in LIMITS[1:]:
            ref = next(vectors)
            best, gap = _prediction(f"{where} {limits[0]}", ref)
            _compare(where, limits, "CPU", ref, cpu, best, token, gap)
            gaps.append(gap)
    return Reference(ids, greedy, tuple(pieces), data, tuple(gaps))
