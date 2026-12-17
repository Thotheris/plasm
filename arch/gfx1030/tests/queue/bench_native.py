"""One supervised N8 invocation, with N7 packet proof and live greedy feedback."""

import secrets
import struct

import graph
import replay
import supervise as gate
from bench_panel import check_result, schedule

PREDICTION = struct.Struct("<I")
RESULT = struct.Struct("<7Q7Q5Q482Q2I5I129I")
TIMERS = ("load", "pp", "tg", "ttft", "first_step", "greedy", "decode")
PROFILE = ("submit_ns", "wait_ns", "record_ns", "upload_ns", "readback_ns")


def decode_result(data: bytes, row):
    if len(data) != RESULT.size:
        raise RuntimeError(f"native result: expected {RESULT.size} bytes, got {len(data)}")
    values = RESULT.unpack(data)
    profile = dict(zip(PROFILE, values[14:19], strict=True))
    profile["tickets_ns"] = list(values[19:501])
    result = {
        "engine": "native",
        "index": row["index"],
        "input_hash": row["input_hash"],
        "timings_ns": dict(zip(TIMERS, values[:7], strict=True)),
        "wall_ns": dict(zip(TIMERS, values[7:14], strict=True)),
        "profile": profile,
        "pp_id": values[501],
        "tg_id": values[502],
        "short_ids": list(values[503:508]),
        # Every prompt input is checked against the actual Embed call before grant.
        "prompt_ids": row["prompt_ids"].copy(),
        "generated": list(values[508:]),
    }
    check_result(row, result)
    return result


def check_predictions(result, observed):
    # Wire order: raw warmup, short, rain warmup, topic, profiled first step.
    if len(observed) != 1 + 5 + 5 + 129 + 1:
        raise RuntimeError("wrong native prediction count")
    if observed[1:6] != result["short_ids"] or observed[11:-1] != result["generated"]:
        raise RuntimeError("native result IDs differ from acquired predictions")


def exchange(child, evidence, seq, gpu_id, minor, check_log, *, blobs, row, watch):
    observed = []

    def preflight():
        check_log()
        watch.check()

    def prediction(completed):
        (token,) = replay._frame(child, evidence, PREDICTION)
        replay._record(evidence, "greedy", seq=completed, token=token)
        if token >= graph.VOCAB:
            raise RuntimeError(f"invalid greedy prediction {token}")
        observed.append(token)

    def steps():
        # Resume only after the preceding batch has been acquired. A divergent
        # prediction is data, not a reason to substitute a reference trajectory.
        for position, launches, token in schedule(row):
            if token is None:
                token = observed[-1]
                if token in (151643, 151645):
                    raise RuntimeError(f"premature stop before position {position}")
            yield position, launches, token

    watch.attach(child.pid)
    payload = struct.pack("<640I", *row["serial_ids"])
    replay._exchange(
        child, evidence, seq, gpu_id, minor, preflight, blobs, "sessions", 512, steps(), payload, prediction
    )
    watch.check()
    return observed


def run_native(exe, run, model, row, bdf, gpu_id, minor, check_log, cancel, blobs, watch):
    result_path, err = run / "result", run / "err"

    def supervise(child, evidence, seq, gpu_id, minor, preflight):
        nonlocal observed
        observed = exchange(child, evidence, seq, gpu_id, minor, preflight, blobs=blobs, row=row, watch=watch)

    observed = None
    seq = ((secrets.randbits(32) or 1) << 32) | 1
    gate.run_one(
        [exe, model, row["user"], result_path, err],
        run,
        bdf,
        seq,
        gpu_id,
        minor,
        check_log,
        cancel,
        exchange_fn=supervise,
        timeout=540,
        binary=True,
        env={"PLASM_N7_SUPERVISED": "1"},
    )
    cancel.check()
    replay._private_outputs(result_path, err)
    replay._exact(err, b"")
    with result_path.open("rb") as stream:
        result = decode_result(stream.read(RESULT.size + 1), row)
    check_predictions(result, observed)
    return result
