"""Pin the reviewed Qwen3 inputs for one supervised native comparison."""

import hashlib
import json
import os
import re
import stat
import subprocess
from contextlib import contextmanager
from pathlib import Path

MODEL_SHA256 = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
LIBRARIES = ("libllama.so.1", "libggml.so.1", "libggml-base.so.1", "libggml-cpu.so.1")
SYSTEM = {
    "ld-linux-x86-64.so.2",
    "libc.so.6",
    "libgcc_s.so.1",
    "libgomp.so.1",
    "libm.so.6",
    "libpcre2-8.so.0",
    "libstdc++.so.6",
}


def _identity(info):
    return {
        "dev": info.st_dev,
        "ino": info.st_ino,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
    }


@contextmanager
def _regular(path):
    # In particular, never block the supervisor opening a FIFO as a model.
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NONBLOCK)) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RuntimeError(f"not a regular input: {path}")
        yield stream


def _measure(path, stream):
    before = _identity(os.fstat(stream.fileno()))
    resolved = path.resolve(strict=True)
    stream.seek(0)
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if before != _identity(os.fstat(stream.fileno())) or before != _identity(path.stat()):
        raise RuntimeError(f"input changed during hashing: {path}")
    return dict(path=str(path), resolved=str(resolved), sha256=digest, **before)


def _dynamic(path, bindir, soname=None):
    # Inspect ELF metadata only. Never run ldd or invoke the target interpreter.
    result = subprocess.run(
        ["/usr/bin/readelf", "-Wd", path], env={"LC_ALL": "C"}, capture_output=True, text=True, check=True
    )
    if result.stderr or re.search(r"\((FILTER|AUXILIARY|AUDIT|DEPAUDIT)\)", result.stdout):
        raise RuntimeError(f"unexpected dynamic loader metadata for {path}: {result.stderr}")
    tags = {name: [] for name in ("NEEDED", "SONAME", "RPATH", "RUNPATH")}
    for key, value in re.findall(r"\((NEEDED|SONAME|RPATH|RUNPATH)\)[^\n[]*\[([^\n\]]*)\]", result.stdout):
        tags[key].append(value)

    needed = set(tags["NEEDED"])
    unexpected = needed.difference(SYSTEM, LIBRARIES)
    if not needed or unexpected or len(needed) != len(tags["NEEDED"]):
        raise RuntimeError(f"unexpected CPU oracle dependencies for {path}: {tags['NEEDED']}")
    if soname is None:
        if tags["RPATH"] != [str(bindir)] or tags["RUNPATH"] or not needed.issuperset(LIBRARIES):
            raise RuntimeError(f"native-parity must link all CPU libraries with sole RPATH {bindir}: {tags}")
    else:
        if tags["SONAME"] != [soname]:
            raise RuntimeError(f"wrong CPU library SONAME: {path}: {tags['SONAME']}")
        # CMake reserves a trailing colon for the install path. Check the
        # resulting current-directory search for collisions in _libraries.
        search = tags["RPATH"] + tags["RUNPATH"]
        if search not in ([], [str(bindir)], [f"{bindir}:"]):
            raise RuntimeError(f"unexpected CPU library search path: {path}: {search}")
    return tags


def _libraries(directory, cpu):
    bindir = Path(cpu) / "bin"
    if not bindir.is_absolute() or any(c in str(bindir) for c in ":;$"):
        raise RuntimeError("LLAMA_CPU must specify one absolute CPU-only build directory")
    executable = _dynamic(directory / "native-parity", bindir)
    libraries = {}
    allowed = set()
    for name in LIBRARIES:
        path = bindir / name
        link = bindir / name.removesuffix(".1")
        with _regular(path) as stream:
            record = _measure(path, stream)
        resolved = Path(record["resolved"])
        if resolved.parent != bindir.resolve() or not link.samefile(resolved):
            raise RuntimeError(f"link-time and runtime CPU libraries must match in {bindir}: {name}")
        record["dynamic"] = _dynamic(resolved, bindir, name)
        libraries[name] = record
        allowed.update((name, link.name, resolved.name))

    # A local substitute for a system dependency, a second backend or a
    # glibc-hwcaps override would invalidate the identities recorded above.
    for entry in bindir.iterdir():
        if entry.name == "glibc-hwcaps" or (".so" in entry.name and entry.name not in allowed):
            raise RuntimeError(f"unexpected CPU oracle library entry: {entry}")
    for name in (*LIBRARIES, *SYSTEM, "glibc-hwcaps"):
        if os.path.lexists(name):
            raise RuntimeError(f"oracle loader search collides with {Path.cwd() / name}")
    # Match sha256sum's two-space text format in sorted SONAME order.
    manifest = "".join(f"{libraries[name]['sha256']}  {name}\n" for name in sorted(LIBRARIES))
    digest = hashlib.sha256(manifest.encode("ascii")).hexdigest()
    if os.environ.get("PLASM_PARITY_ORACLE_SHA256") != digest:
        raise RuntimeError("PLASM_PARITY_ORACLE_SHA256 must match the reviewed CPU library manifest")
    return {"executable": executable, "libraries": libraries, "oracle_sha256": digest}


@contextmanager
def inputs(directory, model, cpu, case):
    model = Path(model)
    if case not in ("sessions", "logits") or not model.is_absolute():
        raise RuntimeError("native parity requires sessions or logits and an absolute MODEL")
    with _regular(model) as source:
        # Popen closes inherited descriptors. Let every loader reopen the same
        # inode via the live supervisor instead of copying the GGUF or relying
        # on the user-supplied pathname remaining bound to the same file.
        pinned = Path(f"/proc/{os.getpid()}/fd/{source.fileno()}")
        before = _measure(model, source)
        if before["sha256"] != MODEL_SHA256 or not pinned.samefile(model):
            raise RuntimeError(f"expected pinned Qwen3-0.6B Q8_0 MODEL, got {before}")
        oracle = _libraries(directory, cpu) if case == "logits" else {}
        with (directory / "oracle.json").open("x") as evidence:
            json.dump(dict(case=case, model=before, **oracle), evidence, indent=2)
            evidence.write("\n")
        try:
            yield pinned
        finally:
            if _measure(model, source) != before:
                raise RuntimeError("MODEL changed during native parity")
            if case == "logits" and _libraries(directory, cpu) != oracle:
                raise RuntimeError("CPU oracle libraries changed during native parity")
