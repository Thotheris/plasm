"""Bind N8 to the reviewed Qwen3 panel, independently of all three engines."""

import hashlib
import json
import struct
import subprocess
from functools import cache
from pathlib import Path

from graph import VOCAB
from parity import FULL, GREEDY

PRIOR = Path(__file__).resolve().parents[4] / "rdna2/benchmarks/qwen3-0.6b-q8_0-argmax.json"
PRIOR_SHA256 = "2ed45b5b6915ac3089a15161343d384fa58dd9db529b47e260a924f400d109da"
RAW = (785, 6722, 315, 9625, 374)
RAIN = (151644, 872, 198, 3838, 374, 11174, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271)
CONTEXT = 512
EOT, EOS = 151643, 151645
U64 = 1 << 64
PANEL = {"index", "topic", "user", "raw_ids", "rain_ids", "prompt_ids", "serial_ids", "input_hash"}
RESULT = {"engine", "index", "input_hash", "pp_id", "tg_id", "short_ids", "prompt_ids", "generated", "timings_ns"}
TIMERS = {"load", "pp", "tg", "ttft", "first_step", "greedy", "decode"}
PROFILE = {"submit_ns", "wait_ns", "record_ns", "upload_ns", "readback_ns", "tickets_ns"}


def prior():
    data = PRIOR.read_bytes()
    if hashlib.sha256(data).hexdigest() != PRIOR_SHA256:
        raise RuntimeError("N8 historical comparison data changed")
    return json.loads(data)


@cache
def _pins():
    archive = prior()
    serial = archive["measurements"]["vulkan-plasm"]["results"]["samples"]
    return tuple(
        (chat["topic"], chat["prompt_tokens"], chat["prompt_ids_sha256"], sample["input_hash"])
        for chat, sample in zip(archive["sustained"], serial, strict=True)
    )


def _uint(value, limit, name):
    if type(value) is not int or not 0 <= value < limit:
        raise RuntimeError(f"invalid N8 {name}: expected unsigned integer below {limit}")


def _array(values, length, name, limit=VOCAB):
    if type(values) is not list or len(values) != length:
        raise RuntimeError(f"expected {length} N8 {name} entries")
    for value in values:
        _uint(value, limit, name)


def _identity(row):
    if type(row) is not dict:
        raise RuntimeError("expected N8 input object")
    index = row.get("index")
    _uint(index, 6, "index")
    topic, length, digest, seed_hash = _pins()[index]
    prompt = row.get("prompt_ids")
    _array(prompt, length, "prompt_ids")
    if length + 128 > CONTEXT or hashlib.sha256(struct.pack(f"<{length}I", *prompt)).hexdigest() != digest:
        raise RuntimeError(f"N8 prompt mismatch at index {index}")
    if row.get("input_hash") != seed_hash:
        raise RuntimeError(f"N8 seed mismatch at index {index}")
    return topic


def validate_panel(rows: list[dict]):
    if type(rows) is not list or len(rows) != 6:
        raise RuntimeError("expected six N8 samples")
    for index, row in enumerate(rows):
        if type(row) is not dict or row.keys() != PANEL or row["index"] != index:
            raise RuntimeError(f"invalid N8 panel row at index {index}")
        topic = _identity(row)
        user = f"Write a detailed 500-word explanation of {topic} for a curious student. Use concrete examples."
        if row["topic"] != topic or row["user"] != user:
            raise RuntimeError(f"N8 topic or user text mismatch at index {index}")
        for key, expected in (("raw_ids", RAW), ("rain_ids", RAIN)):
            _array(row[key], len(expected), key)
            if tuple(row[key]) != expected:
                raise RuntimeError(f"N8 {key} mismatch at index {index}")
        # bench.cpp folds each ordinary ID as one word, not four bytes.
        _array(row["serial_ids"], CONTEXT + 128, "serial_ids", EOT)
        digest = 14695981039346656037
        for token in row["serial_ids"]:
            digest = ((digest ^ token) * 1099511628211) % U64
        if f"{digest:016x}" != row["input_hash"]:
            raise RuntimeError(f"N8 serial IDs mismatch at index {index}")


def _unique(pairs):
    row = dict(pairs)
    if len(row) != len(pairs):
        raise RuntimeError("duplicate N8 panel field")
    return row


def load_panel(adapter: Path, model: Path):
    panel = subprocess.run(
        [adapter, model, "panel"],
        env={"LC_ALL": "C", "OMP_NUM_THREADS": "8"},
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
        timeout=60,
    )
    rows = json.loads(panel.stdout, object_pairs_hook=_unique)
    validate_panel(rows)
    return rows


def _full(tokens, start, count):
    for pos in range(count):
        yield pos, FULL, tokens[start + pos]


def _greedy(prompt, feedback):
    if not prompt or len(prompt) + feedback > CONTEXT:
        raise RuntimeError("invalid N8 greedy section length")
    yield from _full(prompt, 0, len(prompt) - 1)
    yield len(prompt) - 1, GREEDY, prompt[-1]
    for pos in range(len(prompt), len(prompt) + feedback):
        yield pos, GREEDY, None


def schedule(row):
    """Each section resets position. None requires the preceding live greedy ID."""
    raw, serial = row["raw_ids"], row["serial_ids"]
    yield from _full(raw, 0, len(raw))
    yield from _greedy(raw, 0)
    yield from _full(serial, 0, CONTEXT)
    yield from _full(serial, CONTEXT, 128)
    yield from _greedy(raw, 4)
    yield from _greedy(row["rain_ids"], 4)
    yield from _greedy(row["prompt_ids"], 128)
    yield from _greedy(raw, 0)  # Separate native ticket profile.


def _durations(values, keys):
    if type(values) is not dict or values.keys() != keys:
        raise RuntimeError("invalid N8 timing fields")
    for key, value in values.items():
        if key == "tickets_ns":
            continue
        _uint(value, U64, key)
        if not value:
            raise RuntimeError(f"zero N8 duration: {key}")
    if keys == TIMERS and values["first_step"] > values["ttft"]:
        raise RuntimeError("N8 first step exceeds TTFT")


def _native_times(result):
    active, wall, profile = result["timings_ns"], result["wall_ns"], result["profile"]
    _durations(wall, TIMERS)
    _durations(profile, PROFILE)
    if any(active[key] > wall[key] for key in TIMERS):
        raise RuntimeError("N8 active time exceeds wall time")
    if profile["upload_ns"] > wall["load"]:
        raise RuntimeError("N8 upload exceeds load time")
    if profile["submit_ns"] + profile["wait_ns"] + profile["record_ns"] > active["decode"]:
        raise RuntimeError("N8 profiled work exceeds decode time")
    tickets = profile["tickets_ns"]
    _array(tickets, GREEDY + 1, "tickets_ns", U64)
    if not tickets[0]:
        raise RuntimeError("missing N8 profiled wait duration")
    previous = 0
    for i in range(1, len(tickets)):
        if tickets[i]:  # A missed ticket provides no timestamp.
            if not previous <= tickets[i] <= tickets[0]:
                raise RuntimeError(f"invalid N8 ticket timestamp at {i}")
            previous = tickets[i]


def check_result(row, result):
    """Reject protocol faults, leaving numerical comparisons to bench_stats."""
    _identity(row)
    if type(result) is not dict or result.get("engine") not in ("native", "llama", "plasm"):
        raise RuntimeError("invalid N8 engine")
    native = result["engine"] == "native"
    if result.keys() != (RESULT | {"wall_ns", "profile"} if native else RESULT):
        raise RuntimeError("invalid N8 result fields")
    _uint(result["index"], 6, "index")
    _array(result["prompt_ids"], len(row["prompt_ids"]), "prompt_ids")
    if any(result[key] != row[key] for key in ("index", "input_hash", "prompt_ids")):
        raise RuntimeError("N8 result input mismatch")
    for key in ("pp_id", "tg_id"):
        _uint(result[key], VOCAB, key)
    for key, count in (("short_ids", 5), ("generated", 129)):
        ids = result[key]
        _array(ids, count, key)
        if ids.count(ids[0]) == count or any(ids[i] in (EOT, EOS) for i in range(count - 1)):
            raise RuntimeError(f"degenerate or interrupted N8 {key}")
    _durations(result["timings_ns"], TIMERS)
    if native:
        _native_times(result)
