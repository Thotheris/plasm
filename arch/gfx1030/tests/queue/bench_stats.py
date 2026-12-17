"""Paired N8 measurements and offline publication of completed campaigns."""

import hashlib
import json
import math
import random
import re
import struct
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median

import bench_controls
import bench_native
import bench_panel
import bench_watch
import fence_host
import graph
import ops
import parity
import supervise as gate

ENGINES = ("llama", "native", "plasm")
TOKENS = {"pp": 512, "tg": 128, "greedy": 4, "decode": 128}
SEED, DRAWS = 1030, 20_000


def _metrics(times):
    return {
        **{name + "_ts": count * 1e9 / times[name] for name, count in TOKENS.items()},
        **{name + "_ms": times[name] / 1e6 for name in ("load", "ttft", "first_step")},
    }


def _bootstrap(series):
    # Only 462 distinct multisets of six pairs. Keep the empirical weights,
    # using the same draws for every engine and both native clocks.
    rng = random.Random(SEED)
    draws = Counter(tuple(sorted(rng.choices(range(6), k=6))) for _ in range(DRAWS))

    def estimate(native, reference):
        def ratio(indices):
            return median(native[i] for i in indices) / median(reference[i] for i in indices)

        ranks = [DRAWS // 40, DRAWS * 39 // 40]
        bounds = []
        cumulative = 0
        for value, weight in sorted((ratio(ids), weight) for ids, weight in draws.items()):
            cumulative += weight
            while len(bounds) < 2 and cumulative >= ranks[len(bounds)]:
                bounds.append(value)
        return {"ratio": ratio(range(6)), "ci95": bounds}

    def compare(native, reference):
        return {
            key: estimate(reference[key], values) if key.endswith("_ms") else estimate(values, reference[key])
            for key, values in native.items()
        }

    return {
        clock: {ref: compare(series[clock], series[ref]) for ref in ("llama", "plasm")}
        for clock in ("native", "native_wall")
    }


def _hash_ids(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def _agreement(results):
    prior = bench_panel.prior()
    endpoints = prior["measurements"]["vulkan-plasm"]["results"]["samples"]
    differences = []
    hashes = []
    matches = Counter()

    def check(index, engine, reference, field, actual, expected, position=None):
        if actual != expected:
            differences.append(
                {
                    "index": index,
                    "engine": engine,
                    "reference": reference,
                    "field": field,
                    "position": position,
                    "actual": actual,
                    "expected": expected,
                }
            )

    def compare(index, engine, reference, other):
        sample = results[engine][index]
        for field in ("input_hash", "pp_id", "tg_id"):
            check(index, engine, reference, field, sample[field], other[field])
        for field in ("short_ids", "generated"):
            if field not in other:
                continue
            for pos, (a, b) in enumerate(zip(sample[field], other[field], strict=True)):
                check(index, engine, reference, field, a, b, pos)
                if field == "generated":
                    matches[f"{engine}_vs_{reference}"] += int(a == b)

    for index, topic in enumerate(prior["sustained"]):
        for a, b in combinations(("native", "plasm", "llama"), 2):
            compare(index, a, b, results[b][index])
        # The prior run published hashes, not individual long-reply IDs.
        old = endpoints[index]
        baseline = {
            "input_hash": old["input_hash"],
            "pp_id": old["pp_id"],
            "tg_id": old["tg_id"],
            "short_ids": old["generated"],
        }
        for engine in ENGINES:
            compare(index, engine, "prior", baseline)
            sample = results[engine][index]
            digests = {key + "_sha256": _hash_ids(sample[key]) for key in ("prompt_ids", "generated")}
            for key, value in digests.items():
                check(index, engine, "prior", key, value, topic[key])
            hashes.append({"index": index, "engine": engine, **digests})
    return {
        "differences": differences,
        "hashes": hashes,
        "matched_generated": dict(matches),
        "compared_generated_per_pair": 6 * 129,
    }


# One greedy graph, in launch (not call) order. The second reduction has
# no following ticket, so it cannot be separated from the fence.
_LAYER = (
    graph.NORM,
    graph.GEMV,
    graph.GEMV,
    graph.GEMV,
    graph.NORM,
    graph.ROPE,
    graph.NORM,
    graph.ROPE,
    graph.ATTENTION,
    graph.GEMV,
    graph.ADD,
    graph.NORM,
    graph.GEMV,
    graph.GEMV,
    graph.SWIGLU,
    graph.GEMV,
    graph.ADD,
)
_CALLS = (graph.EMBED,) + _LAYER * graph.LAYERS + (graph.NORM, graph.GEMV, graph.ARGMAX)
_LAUNCHES = tuple(ops.KERNELS[op].removeprefix("k_") for op in (*_CALLS, graph.ARGMAX + 1))


def _profile(sample):
    profile = sample["profile"]
    tickets = profile["tickets_ns"]
    total = tickets[0]
    groups = dict.fromkeys(_LAUNCHES, 0)
    counts = groups.copy()
    head = gap = last = stamp = observed = 0
    for ticket, current in enumerate(tickets[1:], 1):
        if not current:
            continue
        observed += 1
        if not last:
            head = current
        elif ticket == last + 1:
            label = _LAUNCHES[last - 1]
            groups[label] += current - stamp
            counts[label] += 1
        else:
            # Charge the entire observed span once, regardless of gap length.
            gap += current - stamp
        last, stamp = ticket, current
    if not observed:
        gap = total
    tail = total - stamp if observed else 0
    decode = {key: profile[key] for key in ("submit_ns", "wait_ns", "record_ns")}
    other = sample["timings_ns"]["decode"] - sum(decode.values())
    if other < 0 or head + gap + tail + sum(groups.values()) != total:
        raise RuntimeError("inconsistent native timing breakdown")
    decode["other_ns"] = other
    decode["wire_ns"] = sample["wall_ns"]["decode"] - sample["timings_ns"]["decode"]
    return {
        "index": sample["index"],
        "total_ns": total,
        "head_ns": head,
        "tail_ns": tail,
        "gap_ns": gap,
        "groups_ns": groups,
        "intervals": counts,
        "missed": len(_LAUNCHES) - observed,
        "upload_ns": profile["upload_ns"],
        "readback_ns": profile["readback_ns"],
        "decode": decode,
    }


def _resources(samples):
    def active_median(key):
        values = [s[key] for s in samples if s[key] is not None]
        return median(values) if values else None

    peaks = ("rss_bytes", "vram_bytes", "gtt_bytes", "board_vram_bytes", "board_gtt_bytes")
    return {
        **{key: max(s[key] for s in samples) for key in peaks},
        **{key: active_median(key) for key in ("sclk_hz", "mclk_hz", "busy_pct", "idle_pct")},
        "min_available_bytes": min(s["min_available_bytes"] for s in samples),
        "duty_pct": 100 * sum(s["active_samples"] for s in samples) / sum(s["samples"] for s in samples),
        "low_duty_indices": [i for i, sample in enumerate(samples) if sample["low_duty"]],
    }


def summarize(rows):
    """Report all six triplets, including numerical disagreements and slow runs."""
    if len(rows) != 18:
        raise RuntimeError("expected six complete benchmark triplets")
    results = {engine: [] for engine in ENGINES}
    telemetry = {engine: [] for engine in ENGINES}
    for ordinal, row in enumerate(rows):
        index, slot = divmod(ordinal, 3)
        engine = ENGINES[2 - slot if index % 2 else slot]
        if not isinstance(row, dict) or not isinstance(row.get("result"), dict):
            raise TypeError("invalid measurement row")
        result = row["result"]
        gate.expect(result, engine=engine, index=index)
        bench_panel.check_result(result, result)
        bench_watch.validate_summary(row.get("telemetry"))
        results[engine].append(result)
        telemetry[engine].append(row["telemetry"])

    series = {}
    for engine in (*ENGINES, "native_wall"):
        wall = engine == "native_wall"
        values = [_metrics(r["wall_ns" if wall else "timings_ns"]) for r in results["native" if wall else engine]]
        series[engine] = {key: [sample[key] for sample in values] for key in values[0]}
    medians = {e: {k: median(v) for k, v in metrics.items()} for e, metrics in series.items()}
    drift = {
        e: {k: 100 * (median(v[3:]) / median(v[:3]) - 1) for k, v in metrics.items()} for e, metrics in series.items()
    }
    return {
        **_agreement(results),
        "medians": medians,
        "drift_pct": drift,
        "speedup": _bootstrap(series),
        "resources": {e: _resources(samples) for e, samples in telemetry.items()},
        "profile": [_profile(r) for r in results["native"]],
        "bootstrap": {
            "seed": SEED,
            "draws": DRAWS,
            "pairs": 6,
            "method": "Paired nearest-rank percentile 95%, ratio of medians; inverse for ms.",
        },
        "limitations": [
            "Six paired seeds/topics on one host. Drift is second-half vs first-half median, not causal.",
            "Only decode_ts measures sustained feedback. Four-step greedy repeats the same short prompt.",
            "Differences use zero-based positions. Divergent feedback changes later inputs; all timings retained.",
            "Native subtracts timed wire I/O only; native_wall includes it. Supervision can lower duty and clocks.",
            "Polling can miss peaks. Active clock/busy medians exclude runs without active samples.",
            (
                "Kernel groups use adjacent host ticket observations in an extra short run, not GPU timestamps. "
                "Head, gaps and tail including the fence are unattributed. Upload spans q3_load return "
                "through session open return, including remaining setup."
            ),
        ],
    }


def _json(raw):
    return json.loads(raw, object_pairs_hook=gate.unique_fields)


def _host(directory, metadata):
    """Resolve the captured topology without consulting the analyzer's host."""
    host = _json((directory / "host-guard.json").read_bytes())
    bdf = metadata["bdf"]
    gate.expect(host, bdf=bdf, kernel=metadata["kernel"], recovery="ssh")
    if not (
        re.fullmatch("[0-9a-f]{32}", host["boot"])
        and re.fullmatch("[a-zA-Z0-9]+", host["ssh_session"])
        and isinstance(host["baseline_cursor"], str)
        and host["baseline_cursor"]
    ):
        raise RuntimeError("missing recovery session or journal baseline")
    domain, bus, device, function = (int(x, 16) for x in fence_host.BDF.fullmatch(bdf).groups())
    location = bus << 8 | device << 3 | function
    topology = host["topology"]
    nodes = topology["nodes"].values()
    targets = [n for n in nodes if (int(n["domain"]), int(n["location_id"])) == (domain, location)]
    if len(targets) != 1:
        raise RuntimeError("ambiguous benchmark PCI slot")
    target = targets[0]
    gpu_id = gate.unsigned(target, "gpu_id")
    minor = int(target["drm_render_minor"])
    pci_id = int(target["device_id"])
    if (
        not gpu_id
        or not 128 <= minor <= 0xFFFFF
        or not 0 < pci_id <= 0xFFFF
        or int(target["vendor_id"]) != 0x1002
        or int(target["gfx_target_version"]) != 100300
        or any(n is not target and (int(n["gpu_id"]) == gpu_id or int(n["drm_render_minor"]) == minor) for n in nodes)
    ):
        raise RuntimeError("invalid archived gfx1030 identity")
    drm = topology["drm"]
    gate.expect(drm, PCI_SLOT_NAME=bdf, DRIVER="amdgpu")
    if drm["PCI_ID"].lower() != f"1002:{pci_id:04x}":
        raise RuntimeError("archived DRM device differs from KFD")
    return gpu_id, minor, host


def _journal(directory, host, minimum):
    # host_guard drops the verified overlap entry before archiving each delta.
    # Empty files therefore count as checks; absent files do not.
    count = sum(1 for _ in directory.glob("journal-*.jsonl"))
    if count < minimum:
        raise RuntimeError("insufficient journal checks for scheduled starts and grants")
    cursors = {host["baseline_cursor"]}
    for index in range(1, count + 1):
        records = []
        with (directory / f"journal-{index:04d}.jsonl").open("rb") as stream:
            for line in stream:
                entry = _json(line)
                cursor = entry["__CURSOR"]
                if (
                    entry["_BOOT_ID"] != host["boot"]
                    or entry["_TRANSPORT"] not in ("kernel", "driver")
                    or not isinstance(entry["MESSAGE"], str)
                    or not isinstance(cursor, str)
                    or not cursor
                    or cursor in cursors
                    or entry["PRIORITY"] not in ("0", "1", "2", "3", "4", "5", "6", "7")
                    or not entry["__MONOTONIC_TIMESTAMP"].isdecimal()
                    or len(records) >= fence_host.LIMIT - 2
                ):
                    raise RuntimeError("invalid journal delta or cursor gap")
                cursors.add(cursor)
                records.append(entry)
        try:
            fence_host._inspect(records, False)
        except RuntimeError:
            raise RuntimeError("archived journal contains a fault or gap") from None
    return {"journal_checks": count, "faults": 0, "resets": 0}


def _blobs(directory, executable):
    images = [(directory / f"{name}.bin").read_bytes() for name in ops.KERNELS]
    lengths = [len(image) for image in images]
    ops._check_sizes(lengths)
    ops._verify_embedded(executable, images)
    return lengths


def _read_native(run, panel_row, gpu_id, minor, blobs):
    status = _json((run / "status.json").read_bytes())
    if set(status) != {"seq", "pid", "exit"} or any((run / name).stat().st_size for name in ("err", "stderr")):
        raise RuntimeError("unclean native run")
    gate.expect(status, exit=0)
    seq = gate.unsigned(status, "seq", ops.U64)
    result = bench_native.decode_result((run / "result").read_bytes(), panel_row)
    observed = _replay(run, panel_row, seq, gpu_id, minor, blobs)
    bench_native.check_predictions(result, observed)
    return result


def _replay(run, panel_row, seq, gpu_id, minor, blobs):
    observed = []
    fixed = weights = None
    with (run / "stdout.jsonl").open("rb") as records, (run / "batches.bin").open("rb") as batches:
        tail = count = 0
        for position, launches, token in bench_panel.schedule(panel_row):
            calls = len(_CALLS) if launches == bench_panel.GREEDY else len(_CALLS) - 1
            before = _json(records.readline())
            gate.expect(before, phase="before", seq=seq, calls=calls, launches=launches)
            raw = batches.read(ops._batch_size(calls, launches))
            tail, pos, capacity, offsets = parity._prove(before, raw, seq, gpu_id, minor, tail, blobs, "sessions")
            if (pos, capacity) != (position, bench_panel.CONTEXT):
                raise RuntimeError("archived native position or capacity differs from schedule")
            if fixed is None:
                fixed = {key: before[key] for key in ops.FIXED}
                weights = offsets
            else:
                gate.expect(before, **fixed)
                if offsets != weights:
                    raise RuntimeError("archived native tensor offsets changed")
            expected = observed[-1] if token is None else token
            if ops.CALL.unpack_from(raw)[7] != expected:
                raise RuntimeError("archived native input differs from benchmark schedule")
            ops.check_acquired(_json(records.readline()), seq, launches, tail)
            if launches == bench_panel.GREEDY:
                prediction = _json(records.readline())
                gate.expect(prediction, phase="greedy", seq=seq)
                observed.append(gate.unsigned(prediction, "token", graph.VOCAB - 1))
            seq += 1
            count += 1
        gate.expect(_json(records.readline()), phase="closed", batches=count)
        if records.read(1) or batches.read(1) or not count or launches != bench_panel.GREEDY:
            raise RuntimeError("unexpected native evidence size or missing profiling batch")
        # The independent profiling step is the last greedy batch. Bind each
        # label to its actual call before publishing even a partial interval.
        span = memoryview(raw)[: len(_CALLS) * ops.CALL.size]
        if any(call[0] != op for call, op in zip(ops.CALL.iter_unpack(span), _CALLS, strict=True)):
            raise RuntimeError("profiled kernel order differs from archived calls")
    return observed


def _export(directory):
    import compare

    if (directory / "status").read_bytes() != b"passed 18/18\n":
        raise RuntimeError("publication requires a passed 18/18 campaign")
    metadata = compare.public_metadata(_json((directory / "metadata.json").read_bytes()))
    for name, digest in (
        ("sources.json", metadata["source_sha256"]),
        ("bench", metadata["adapter"]["adapter_sha256"]),
    ):
        with (directory / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError(f"archived {name} digest mismatch")
    panel = _json((directory / "panel.json").read_bytes())
    bench_panel.validate_panel(panel)
    executable = (directory / compare.CLIENT).read_bytes()
    if hashlib.sha256(executable).hexdigest() != metadata["client_sha256"]:
        raise RuntimeError("archived native executable digest mismatch")
    blobs = _blobs(directory, executable)
    gpu_id, minor, host = _host(directory, metadata)
    # One pre-start check per child, one per native G and the delayed final check.
    grants = sum(1 for inputs in panel for _ in bench_panel.schedule(inputs))
    guard = _journal(directory, host, 18 + grants + 1)
    completed = _json((directory / "journal-count.json").read_bytes())
    if type(completed) is not int or completed != guard["journal_checks"]:
        raise RuntimeError("archived journal differs from final host check count")
    with (directory / "ledger.jsonl").open("rb") as stream:
        rows = [_json(line) for line in stream]
    summary = summarize(rows)
    if summary != _json((directory / "summary.json").read_bytes()):
        raise RuntimeError("summary differs from recomputed ledger")
    for ordinal, row in enumerate(rows, 1):
        if row.keys() != {"result", "telemetry", "command", "started_unix"}:
            raise RuntimeError("unexpected benchmark ledger fields")
        started = row["started_unix"]
        if type(started) not in (int, float) or not math.isfinite(started) or started <= 0:
            raise RuntimeError("invalid benchmark start time")
        sample = row["result"]
        engine = sample["engine"]
        inputs = panel[sample["index"]]
        run = directory / f"{ordinal:03}"
        config = directory / "configs" / run.name
        command = compare.commands(inputs, engine)
        if row["command"] != command or _json((config / "command.json").read_bytes()) != command:
            raise RuntimeError("unexpected archived command")
        if bench_watch.replay_summary(config) != row["telemetry"]:
            raise RuntimeError("archived telemetry differs from raw observations")
        if engine == "native":
            actual = _read_native(run, inputs, gpu_id, minor, blobs)
        else:
            actual = bench_controls.read_control(run, inputs, engine, metadata["bdf"])
        if sample != actual:
            raise RuntimeError("ledger differs from raw benchmark output")
    # Only exact, validated schemas above. Never include private logs, packet
    # addresses, file names, process identifiers or arbitrary host metadata.
    return {"metadata": metadata, "panel": panel, "rows": rows, "summary": summary, "guard": guard}


def export(directory):
    """Recompute and verify a completed archive without invoking any executable."""
    try:
        return _export(Path(directory))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError) as exc:
        raise RuntimeError("incomplete or malformed benchmark archive") from exc
