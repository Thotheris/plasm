"""Pin the Vulkan reference adapter and supervise one fresh N8 control."""

import json
import os
import pwd
import re
import signal
import subprocess
import time
from pathlib import Path

import bench_panel
import oracle
import supervise as gate

REVISION = "08c00f2becc85024ef5cb4d705e402bf9a65b0a0"
LIBRARIES = (*oracle.LIBRARIES, "libggml-vulkan.so.1")
SYSTEM = oracle.SYSTEM | {"libvulkan.so.1"}
CARD = "AMD Radeon RX 6900 XT (RADV NAVI21)"


def _check_cache(llama):
    # The reference may be an extracted archive, and the source and build
    # directories in the cache may use different aliases for the same tree.
    build = llama / "build"
    expected = {
        "LLAMA_BUILD_COMMIT": REVISION,
        "CMAKE_HOME_DIRECTORY": llama,
        "CMAKE_CACHEFILE_DIR": build,
        "BUILD_SHARED_LIBS": "ON",
        "GGML_CPU": "ON",
        "GGML_VULKAN": "ON",
        "GGML_BACKEND_DL": "OFF",
    }
    found = set()
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        key, sep, value = line.partition("=")
        name, colon, kind = key.partition(":")
        if name not in expected:
            continue
        target = expected[name]
        if isinstance(target, Path):
            matches = Path(value).is_absolute() and Path(value).resolve() == target.resolve()
        else:
            matches = value == target
        if not (sep and colon and kind and matches) or name in found:
            raise RuntimeError(f"unexpected llama.cpp CMake setting: {name}")
        found.add(name)
    if found != expected.keys():
        raise RuntimeError(f"missing llama.cpp CMake settings: {sorted(expected.keys() - found)}")


def _dependencies(path, bindir, soname=None):
    # As in the CPU oracle, inspect metadata without executing an interpreter
    # or using ldd. Check each object's own search path: RUNPATH isn't inherited.
    result = subprocess.run(
        ["/usr/bin/readelf", "-Wd", path],
        env={"LC_ALL": "C"},
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    tags = {key: [] for key in ("NEEDED", "SONAME", "RPATH", "RUNPATH")}
    if result.stderr or re.search(r"\((FILTER|AUXILIARY|AUDIT|DEPAUDIT)\)", result.stdout):
        raise RuntimeError(f"unexpected dynamic loader metadata: {path}")
    for key, value in re.findall(r"\((NEEDED|SONAME|RPATH|RUNPATH)\)[^\n[]*\[([^\n\]]*)\]", result.stdout):
        tags[key].append(value)
    needed = set(tags["NEEDED"])
    if not needed or needed.difference(SYSTEM, LIBRARIES) or len(needed) != len(tags["NEEDED"]):
        raise RuntimeError(f"unexpected Vulkan dependencies: {path}: {tags['NEEDED']}")
    if tags["SONAME"] != ([] if soname is None else [soname]):
        raise RuntimeError(f"unexpected SONAME for {path}")
    local = needed.intersection(LIBRARIES)
    search = tags["RPATH"] + tags["RUNPATH"]
    if search or local:
        # CMake reserves a trailing colon in build-tree libraries. Launch in
        # a fresh private directory so that entry cannot shadow a dependency.
        if len(search) != 1:
            raise RuntimeError(f"expected one pinned Vulkan library path for {path}: {search}")
        directory = search[0].removesuffix(":") if soname else search[0]
        if (
            not Path(directory).is_absolute()
            or any(c in directory for c in ":;$")
            or Path(directory).resolve(strict=True) != bindir
        ):
            raise RuntimeError(f"expected one pinned Vulkan library path for {path}: {search}")
    return needed


def public_adapter(data):
    if (
        not isinstance(data, dict)
        or set(data) != {"adapter_sha256", "llama_revision", "libraries"}
        or data["llama_revision"] != REVISION
        or not isinstance(data["libraries"], dict)
        or data["libraries"].keys() != set(LIBRARIES)
    ):
        raise RuntimeError("invalid Vulkan adapter provenance")
    for digest in (data["adapter_sha256"], *data["libraries"].values()):
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise RuntimeError("invalid Vulkan adapter digest")
    return data


def _digest(path):
    with oracle._regular(path) as stream:
        return oracle._measure(path, stream)["sha256"]


def verify_adapter(adapter: Path, llama: Path, sha: str) -> dict:
    if not isinstance(sha, str) or _digest(adapter) != sha:
        raise RuntimeError("PLASM_BENCH_ADAPTER_SHA256 must match the reviewed adapter")
    return _provenance(adapter, llama, sha)


def verify_panel(adapter, llama):
    """Offline tokenization only: check linkage without requiring live approval."""
    return _provenance(adapter, llama, _digest(adapter))


def _provenance(adapter, llama, sha):
    if not adapter.is_absolute() or not llama.is_absolute() or any(c in str(llama) for c in ":;$"):
        raise RuntimeError("expected absolute adapter and LLAMA paths")
    _check_cache(llama)
    bindir = (llama / "build/bin").resolve(strict=True)
    if not bindir.is_relative_to(llama.resolve(strict=True)):
        raise RuntimeError("Vulkan libraries outside pinned LLAMA tree")
    for name in (*SYSTEM, "glibc-hwcaps"):
        if os.path.lexists(bindir / name) or os.path.lexists(name):
            raise RuntimeError(f"Vulkan loader search collision: {name}")
    needed = _dependencies(adapter, bindir)
    if not {"libllama.so.1", "libvulkan.so.1"} <= needed:
        raise RuntimeError("adapter missing Vulkan or llama.cpp dependency")
    # Only count libraries actually reachable from the adapter, including
    # backends linked transitively by libggml rather than the executable.
    hashes = {}
    pending = needed.intersection(LIBRARIES)
    while pending:
        name = pending.pop()
        path = (bindir / name).resolve(strict=True)
        if path.parent != bindir or not (bindir / name.removesuffix(".1")).samefile(path):
            raise RuntimeError(f"link-time and runtime Vulkan libraries differ: {name}")
        hashes[name] = _digest(path)
        deps = _dependencies(path, bindir, name)
        pending.update(deps.intersection(LIBRARIES).difference(hashes))
    return public_adapter({"adapter_sha256": sha, "llama_revision": REVISION, "libraries": hashes})


def _check_bdf(bdf):
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", bdf):
        raise RuntimeError("invalid control PCI address")


def check_topology(bdf, devices=Path("/sys/bus/pci/devices")):
    # Both Vulkan paths select the first eligible card. Before spawn, require
    # that even the broader sysfs-only candidate set is unambiguous.
    _check_bdf(bdf)
    candidates = [
        device.name
        for device in devices.iterdir()
        if int((device / "vendor").read_text(), 16) == 0x1002 and int((device / "device").read_text(), 16) == 0x73AF
    ]
    if candidates != [bdf]:
        raise RuntimeError(f"expected only the approved 1002:73af device at {bdf}, found {candidates}")


def check_placement(engine: str, bdf: str, stderr: str):
    _check_bdf(bdf)
    if engine == "plasm":
        if stderr.splitlines() != [f"Vulkan: {CARD} at {bdf} (PCI 1002:73af, Vulkan 1002:73af)"]:
            raise RuntimeError("unexpected Plasm Vulkan device or diagnostic")
        return
    if engine != "llama" or re.search(r"\b(error|failed|fallback|falling back|warning)\b", stderr, re.IGNORECASE):
        raise RuntimeError("unexpected Vulkan control or diagnostic")
    # Compare complete groups, not just presence of a successful line: a
    # duplicate or later CPU allocation must not pass alongside the first.
    lines = [" ".join(line.split()) for line in stderr.splitlines()]

    def require(prefix, expected):
        if [line for line in lines if line.startswith(prefix)] != expected:
            raise RuntimeError(f"unexpected llama.cpp placement: {prefix}")

    require("libllama Q8_0:", [f"libllama Q8_0: Vulkan0 {CARD} at {bdf}"])
    device = f"llama_prepare_model_devices: using device Vulkan0 ({CARD}) ({bdf})"
    reports = [line for line in lines if line.startswith("llama_prepare_model_devices:")]
    if len(reports) != 1 or not re.fullmatch(re.escape(device) + r" - [0-9]+ MiB free", reports[0]):
        raise RuntimeError("llama.cpp selected a different PCI device")
    require(
        "load_tensors: layer ", [f"load_tensors: layer {i} assigned to device Vulkan0, is_swa = 0" for i in range(29)]
    )
    require("load_tensors: offloaded", ["load_tensors: offloaded 29/29 layers to GPU"])
    # The offload count describes requested layers. Check the loader's actual
    # buffer substitutions and allocations independently of that count.
    substitutions = [line for line in lines if line.startswith("done_getting_tensors:") or " instead" in line]
    if substitutions != [
        (
            "done_getting_tensors: tensor 'token_embd.weight' (q8_0) (and 0 others) cannot be used with preferred "
            "buffer type Vulkan_Host, using CPU instead"
        )
    ]:
        raise RuntimeError("expected only the input embedding on CPU")
    if [line for line in lines if "model buffer size" in line] != [
        "load_tensors: CPU_Mapped model buffer size = 157.65 MiB",
        "load_tensors: Vulkan0 model buffer size = 604.15 MiB",
    ]:
        raise RuntimeError("unexpected llama.cpp model buffer placement")
    require("llama_context: n_ctx ", ["llama_context: n_ctx = 512"])
    require("llama_context: flash_attn", ["llama_context: flash_attn = disabled"])
    require("llama_kv_cache: layer ", [f"llama_kv_cache: layer {i}: dev = Vulkan0" for i in range(28)])
    if [line for line in lines if "KV buffer size" in line] != ["llama_kv_cache: Vulkan0 KV buffer size = 112.00 MiB"]:
        raise RuntimeError("expected the full KV buffer on Vulkan0")
    require(
        "llama_kv_cache: size",
        ["llama_kv_cache: size = 112.00 MiB ( 512 cells, 28 layers, 1/1 seqs), K (f32): 56.00 MiB, V (f32): 56.00 MiB"],
    )


def read_control(run, row, engine, bdf):
    check_placement(engine, bdf, (run / "stderr").read_text())
    result = json.loads((run / "stdout.json").read_text(), object_pairs_hook=gate.unique_fields)
    if not isinstance(result, dict) or result.get("engine") != engine:
        raise RuntimeError("unexpected control result engine")
    bench_panel.check_result(row, result)
    return result


def _vulkan_env():
    # Preserve the normal Mesa shader cache and session runtime, but never
    # inherit loader, layer, device-selection or driver overrides.
    uid = os.getuid()
    home = Path(pwd.getpwuid(uid).pw_dir)
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{uid}")
    if not home.is_absolute() or not home.is_dir():
        raise RuntimeError("expected an absolute account home directory")
    if not runtime.is_absolute() or not runtime.is_dir() or runtime.stat().st_uid != uid:
        raise RuntimeError("expected an absolute user-owned XDG_RUNTIME_DIR")
    env = {"LC_ALL": "C", "OMP_NUM_THREADS": "8", "HOME": str(home), "XDG_RUNTIME_DIR": str(runtime)}
    cache = os.environ.get("XDG_CACHE_HOME")
    if cache:
        if not Path(cache).is_absolute():
            raise RuntimeError("expected an absolute XDG_CACHE_HOME")
        env["XDG_CACHE_HOME"] = cache
    return env


def run_control(adapter, run, model, row, engine, bdf, check_log, cancel, watch):
    if engine not in ("plasm", "llama") or not adapter.is_absolute() or not model.is_absolute():
        raise RuntimeError("invalid Vulkan control invocation")
    command = [adapter, model, engine, "vulkan", "512", "128", "1", str(row["index"]), "--n8"]
    run.mkdir(mode=0o700)
    env = _vulkan_env()
    with (run / "stdout.json").open("xb") as out, (run / "stderr").open("xb") as err:
        cancel.check()
        check_log()
        check_topology(bdf)
        watch.check()
        cancel.check()
        deadline = time.monotonic() + 540
        child = subprocess.Popen(
            command,
            cwd=run,
            env=env,
            start_new_session=True,
            stdin=subprocess.PIPE,
            stdout=out,
            stderr=err,
        )
        try:
            previous = signal.signal(signal.SIGALRM, gate.expired)
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Vulkan startup deadline exceeded")
                signal.setitimer(signal.ITIMER_REAL, remaining)
                cancel.check()
                watch.attach(child.pid)
                while True:
                    cancel.check()
                    watch.check()
                    check_log()
                    cancel.check()
                    try:
                        child.wait(timeout=0.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
        finally:
            try:
                # Vulkan controls never read stdin. Skip the native EOF grace
                # so a live child gets TERM immediately, then bounded KILL/reap.
                gate.stop(child, 0)
            finally:
                check_log()
                cancel.check()
                watch.check()
        if child.returncode:
            raise RuntimeError(f"{engine} Vulkan control exit {child.returncode}")
    return read_control(run, row, engine, bdf)
