"""Run one supervised N8 panel, or inspect inputs/results without opening a GPU."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from functools import partial
from pathlib import Path

TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS / "queue"), str(TESTS)]
import bench_controls
import bench_panel
import ops
import oracle
import supervise as gate
from bench_native import run_native
from bench_watch import Watch
from fence_host import BDF, host_guard

ROOT = gate.ARCH.parents[1]
RUNS = ROOT / "build/gfx1030-bench"
ADAPTER = ROOT / "rdna2/build/bench"
CLIENT = "qwen3_bench"
CPUS = set(range(8))
SETTINGS = {
    "affinity": sorted(CPUS),
    "omp_threads": 8,
    "context": 512,
    "kv": "f32",
    "flash": False,
    "serial_pp": 512,
    "serial_tg": 128,
    "feedback": 128,
    "device": "RX 6900 XT (gfx1030)",
    "native": "supervised KFD",
    "controls": "Vulkan",
}


def commands(row, engine):
    if engine == "native":
        return [CLIENT, "MODEL", row["user"], "RESULT", "ERR", "BDF", "SEQ"]
    if engine not in ("llama", "plasm"):
        raise RuntimeError("unknown control")
    return ["bench", "MODEL", engine, "vulkan", "512", "128", "1", str(row["index"]), "--n8"]


def _save(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sources():
    # HEAD alone does not identify an uncommitted client, shader or supervisor.
    manifest = {}
    for root in (gate.ARCH, ROOT / "rdna2"):
        for folder, children, names in root.walk():
            children[:] = [n for n in children if n not in ("build", "__pycache__") and not n.startswith(".")]
            for name in names:
                path = folder / name
                if not name.startswith(".") and path.is_file():
                    manifest[str(path.relative_to(ROOT))] = _digest(path)
    return manifest


def _version(*argv):
    return subprocess.check_output(argv, cwd=ROOT, env={"LC_ALL": "C"}, text=True, timeout=10).strip()


def public_metadata(data):
    """Do not export arbitrary environment, host manifests or paths from an archive."""
    patterns = {
        "bdf": BDF,
        "kernel": r"[0-9]+\.[0-9]+[0-9a-zA-Z.+_-]*",
        "driver": r"amdgpu; vulkan-radeon [0-9][0-9a-zA-Z.+_:~-]*",
        "revision": r"[0-9a-f]{40}",
        "source_sha256": r"[0-9a-f]{64}",
        "client_sha256": r"[0-9a-f]{64}",
        "model_sha256": oracle.MODEL_SHA256,
    }
    if type(data) is not dict or data.keys() != patterns.keys() | {"adapter", "settings"}:
        raise RuntimeError("unexpected N8 metadata fields")
    for key, pattern in patterns.items():
        if type(data[key]) is not str or not re.fullmatch(pattern, data[key]):
            raise RuntimeError(f"invalid N8 metadata: {key}")
    if json.dumps(data["settings"], sort_keys=True) != json.dumps(SETTINGS, sort_keys=True):
        raise RuntimeError("unexpected N8 settings")
    bench_controls.public_adapter(data["adapter"])
    return data


def _snapshot(directory, bdf, llama, sha):
    adapter = bench_controls.verify_adapter(ADAPTER, llama, sha)
    copy = directory / "bench"
    shutil.copyfile(ADAPTER, copy)
    copy.chmod(0o500)
    if bench_controls.verify_adapter(copy, llama, sha) != adapter:
        raise RuntimeError("adapter snapshot mismatch")
    sources = _sources()
    _save(directory / "sources.json", sources)
    metadata = public_metadata(
        {
            "bdf": bdf,
            "kernel": os.uname().release,
            "driver": "amdgpu; " + _version("/usr/bin/pacman", "-Q", "vulkan-radeon"),
            "revision": _version("/usr/bin/git", "rev-parse", "--verify", "HEAD"),
            "source_sha256": _digest(directory / "sources.json"),
            "client_sha256": os.environ["PLASM_BENCH_SHA256"],
            "model_sha256": oracle.MODEL_SHA256,
            "adapter": adapter,
            "settings": SETTINGS,
        }
    )
    _save(directory / "metadata.json", metadata)
    return sources, metadata


def _append(stream, text):
    stream.write(text + "\n")
    stream.flush()
    os.fsync(stream.fileno())


@contextmanager
def _guard(bdf, recovery, directory):
    # Include failures before the first start and the guard's delayed journal check.
    with (directory / "PLAN.md").open("x") as plan:
        _append(plan, "# N8: six fresh triples, native bracketed by alternating controls; stop on first failure.\n")
        try:
            with host_guard(bdf, recovery, directory) as identity:
                yield identity
            # The last delta is produced by host_guard itself, after the last client.
            journals = {path.name for path in directory.glob("journal-*.jsonl") if path.is_file()}
            count = len(journals)
            if not count or any(f"journal-{i:04d}.jsonl" not in journals for i in range(1, count + 1)):
                raise RuntimeError("incomplete N8 journal sequence")
            _save(directory / "journal-count.json", count)
        except BaseException as exc:
            _append(plan, f"- Failed: {exc!r}")
            raise
        _append(plan, "- Final host check complete. See status for gate verdict.")


def qualify(command, directory, bdf, gpu_id, minor, check_log, cancel, *, model, llama, sha):
    from bench_stats import summarize

    if command != [directory / CLIENT]:
        raise RuntimeError("wrong N8 executable")
    os.sched_setaffinity(0, CPUS)
    if os.sched_getaffinity(0) != CPUS:
        raise RuntimeError("N8 requires CPUs 0-7")
    configs = directory / "configs"
    configs.mkdir()
    device = Path(f"/sys/class/drm/renderD{minor}/device")
    blobs = [(directory / f"{name}.bin").stat().st_size for name in ops.KERNELS]
    sources, metadata = _snapshot(directory, bdf, llama, sha)
    adapter = directory / "bench"
    rows = []
    with (
        oracle.inputs(directory, model, "", "sessions") as pinned,
        (directory / "PLAN.md").open("a") as plan,
        (directory / "ledger.jsonl").open("x") as ledger,
    ):
        cancel.check()
        panel = bench_panel.load_panel(adapter, pinned)
        _save(directory / "panel.json", panel)
        for row in panel:
            order = ("llama", "native", "plasm") if row["index"] % 2 == 0 else ("plasm", "native", "llama")
            for engine in order:
                ordinal = f"{len(rows) + 1:03}"
                run = directory / ordinal
                folder = configs / ordinal
                folder.mkdir()
                argv = commands(row, engine)
                _append(plan, f"- {ordinal}: seed {row['index']} {engine}, starting")
                _save(folder / "command.json", argv)
                cancel.check()
                check_log()
                with Watch(device, folder) as watch:
                    cancel.check()
                    started = time.time()
                    if engine == "native":
                        result = run_native(
                            command[0], run, pinned, row, bdf, gpu_id, minor, check_log, cancel, blobs, watch
                        )
                    else:
                        result = bench_controls.run_control(
                            adapter, run, pinned, row, engine, bdf, check_log, cancel, watch
                        )
                cancel.check()
                bench_panel.check_result(row, result)
                if result["engine"] != engine:
                    raise RuntimeError("unexpected benchmark engine")
                entry = {"result": result, "telemetry": watch.summary, "command": argv, "started_unix": started}
                _append(ledger, json.dumps(entry, allow_nan=False))
                rows.append(entry)
                _append(plan, f"- {ordinal}: recorded")
    for executable in (adapter, ADAPTER):
        if bench_controls.verify_adapter(executable, llama, sha) != metadata["adapter"]:
            raise RuntimeError("benchmark adapter or llama libraries changed")
    if _digest(command[0]) != metadata["client_sha256"] or _sources() != sources:
        raise RuntimeError("benchmark client or sources changed")
    cancel.check()
    _save(directory / "summary.json", summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--analyze", type=Path, metavar="RUN_DIR")
    mode.add_argument("--panel", action="store_true")
    parser.add_argument("model", nargs="?", type=Path)
    parser.add_argument("llama", nargs="?", type=Path)
    args = parser.parse_args()
    if args.analyze is not None:
        if args.model or args.llama:
            parser.error("--analyze accepts only RUN_DIR")
        from bench_stats import export

        print(json.dumps(export(args.analyze), indent=2, allow_nan=False))
        return
    if not all(p and p.is_absolute() for p in (args.model, args.llama)):
        parser.error("absolute MODEL and LLAMA required")
    if args.panel:
        bench_controls.verify_panel(ADAPTER, args.llama)
        with (
            tempfile.TemporaryDirectory() as folder,
            oracle.inputs(Path(folder), args.model, "", "sessions") as pinned,
        ):
            panel = bench_panel.load_panel(ADAPTER, pinned)
        print(json.dumps(panel, indent=2, allow_nan=False))
        return
    if os.environ.get("PLASM_RECOVERY") != "ssh":
        parser.error("hw-bench requires PLASM_RECOVERY=ssh")
    sha = os.environ.get("PLASM_BENCH_ADAPTER_SHA256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", sha):
        parser.error("reviewed lowercase PLASM_BENCH_ADAPTER_SHA256 required")
    gate.supervise(
        "bench",
        "qwen3-0.6b",
        RUNS,
        18,
        _guard,
        partial(qualify, model=args.model, llama=args.llama, sha=sha),
        snapshot_fn=ops.snapshot,
        executable_name=CLIENT,
    )


if __name__ == "__main__":
    main()
