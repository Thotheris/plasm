"""Host interlocks for the supervised gfx1030 fence diagnostic."""

import fcntl
import ipaddress
import json
import os
import re
import stat
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

LOCK = Path("/tmp/qwen4-gpu.lock")
BOOT = Path("/proc/sys/kernel/random/boot_id")
SYS = Path("/sys")
DEV = Path("/dev")
BDF = re.compile(r"([0-9a-f]{4}):([0-9a-f]{2}):([01][0-9a-f])\.([0-7])")


def _command(*args):
    try:
        result = subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=3,
            env={"LC_ALL": "C", "PATH": "/usr/bin"},
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{args[0]} timed out") from exc
    if result.returncode or result.stderr:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}): {result.stderr[:512]!r}")
    return result.stdout.decode("utf-8")


def _remote(host):
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False  # Require an observed peer address, not an unverified DNS name.
    if address.version == 6 and address.ipv4_mapped:
        address = address.ipv4_mapped
    if address.is_loopback or address.is_unspecified or address.is_multicast:
        return False
    # A login to the machine's own non-loopback IP is still not independent.
    route = _command("/usr/bin/ip", "route", "get", str(address))
    return bool(route.strip()) and not route.startswith("local ")


def _ssh(session):
    info = _command(
        "/usr/bin/loginctl",
        "show-session",
        session,
        "--no-pager",
        "--property=Remote",
        "--property=RemoteHost",
        "--property=Service",
        "--property=Class",
        "--property=State",
    )
    fields = dict(line.split("=", 1) for line in info.splitlines())
    return (
        fields.get("Remote") == "yes"
        and fields.get("Service") == "sshd"
        and fields.get("Class") in ("user", "user-light")
        and fields.get("State") == "active"
        and _remote(fields.get("RemoteHost"))
    )


def _recovery(mode):
    if mode == "out-of-band":
        return None  # Explicit attestation by the operator, never an automatic fallback.
    if mode != "ssh":
        raise RuntimeError("PLASM_RECOVERY must be ssh or out-of-band")
    sessions = _command("/usr/bin/loginctl", "list-sessions", "--no-legend", "--no-pager")
    for row in sessions.splitlines():
        session = row.strip().partition(" ")[0]
        if re.fullmatch(r"[a-zA-Z0-9]+", session) and _ssh(session):
            return session
    raise RuntimeError("no active remote SSH user session")


def _device(path, major, minor):
    device = path.stat()
    if not stat.S_ISCHR(device.st_mode) or device.st_rdev != os.makedev(major, minor):
        raise RuntimeError(f"{path} device identity mismatch")


def _topology(slot):
    domain, bus, device, function = (int(x, 16) for x in slot.groups())
    location = bus << 8 | device << 3 | function
    kfd = SYS / "class/kfd/kfd"
    major, kfd_minor = map(int, (kfd / "dev").read_text().split(":"))
    _device(DEV / "kfd", major, kfd_minor)
    root = kfd / "topology"
    generation = (root / "generation_id").read_text().strip()
    gpus: dict[str, dict[str, str | int]] = {}
    for node in (root / "nodes").iterdir():
        gpu_id = int((node / "gpu_id").read_text())
        if not gpu_id:
            continue
        fields = dict(line.split(maxsplit=1) for line in (node / "properties").read_text().splitlines())
        gpus[node.name] = {**fields, "gpu_id": gpu_id}
    matches = [p for p in gpus.values() if (int(p["domain"]), int(p["location_id"])) == (domain, location)]
    if len(matches) != 1:
        raise RuntimeError("expected exactly one KFD node for requested PCI slot")
    target = matches[0]
    gpu_id = int(target["gpu_id"])
    minor = int(target["drm_render_minor"])
    pci_id = int(target["device_id"])
    if (
        int(target["gfx_target_version"]) != 100300
        or int(target["vendor_id"]) != 0x1002
        or not 0 < pci_id <= 0xFFFF
        or not 0 < gpu_id <= 0xFFFFFFFF
        or not 128 <= minor <= 0xFFFFF
        or any(
            p is not target and (p["gpu_id"] == gpu_id or int(p["drm_render_minor"]) == minor) for p in gpus.values()
        )
    ):
        raise RuntimeError("invalid or ambiguous gfx1030 topology")
    _device(DEV / f"dri/renderD{minor}", 226, minor)
    uevent = (SYS / f"dev/char/226:{minor}/device/uevent").read_text()
    drm = dict(line.split("=", 1) for line in uevent.splitlines())
    if (
        drm["DRIVER"] != "amdgpu"
        or drm["PCI_SLOT_NAME"] != slot[0]
        or drm["PCI_ID"].lower() != f"1002:{pci_id:04x}"
        or not generation.isdecimal()
        or (root / "generation_id").read_text().strip() != generation
    ):
        raise RuntimeError("stale or inconsistent KFD/DRM identity")
    return gpu_id, minor, {"generation": generation, "kfd": f"{major}:{kfd_minor}", "nodes": gpus, "drm": drm}


# journald itself reports missed /dev/kmsg records via the driver transport,
# not the kernel transport. Include both in one ordered, overlapping stream.
LIMIT = 4096
GAP = re.compile(
    r"(?:missed|lost|dropped|suppressed) .*message|(?:messages?|callbacks?) .*?(?:lost|dropped|suppressed)"
    r"|journal.*(?:corrupt|overrun|truncat)|ratelimit.*suppress",
    re.IGNORECASE,
)
GPU = re.compile(r"amdgpu|\bgpu\b|\bdrm\b|\bkfd\b|\bring\b|\bmes\b|vm_l2|\bqueue\b", re.IGNORECASE)
FAULT = re.compile(
    r"(?<!de)fault|reset|\bhang|hung|timeout|timed[ _-]?out|\bstall|fail|error|lockup|unresponsive|not responding",
    re.IGNORECASE,
)


def _entries(boot, cursor):
    # A stopped journal can still serve a perfectly matching, stale cursor.
    _command("/usr/bin/systemctl", "is-active", "--quiet", "systemd-journald.service")
    args = [
        "/usr/bin/journalctl",
        "-b",
        "-q",
        "--no-pager",
        "--all",
        "-o",
        "json",
        "-n",
        str(LIMIT),
        "--output-fields=MESSAGE,PRIORITY,_TRANSPORT,_BOOT_ID",
        "_TRANSPORT=kernel",
        "_TRANSPORT=driver",
    ]
    if cursor:
        args.insert(1, f"--cursor={cursor}")
    entries = []
    for line in _command(*args).splitlines():
        entry = json.loads(line)
        if (
            not isinstance(entry, dict)
            or entry.get("_BOOT_ID") != boot
            or entry.get("_TRANSPORT") not in ("kernel", "driver")
            or not isinstance(entry.get("MESSAGE"), str)
            or not isinstance(entry.get("__CURSOR"), str)
            or not entry["__CURSOR"]
            or entry.get("PRIORITY") not in ("0", "1", "2", "3", "4", "5", "6", "7")
            or not isinstance(entry.get("__MONOTONIC_TIMESTAMP"), str)
            or not entry["__MONOTONIC_TIMESTAMP"].isdecimal()
        ):
            raise RuntimeError("unreadable or wrong-boot journal entry")
        entries.append(entry)
    if not entries or (cursor and (entries[0]["__CURSOR"] != cursor or len(entries) >= LIMIT)):
        raise RuntimeError("kernel journal unavailable or cursor gap")
    if len({entry["__CURSOR"] for entry in entries}) != len(entries):
        raise RuntimeError("duplicate journal cursor")
    if int(entries[-1]["__MONOTONIC_TIMESTAMP"]) > time.monotonic_ns() // 1000:
        raise RuntimeError("journal clock mismatch")
    return entries


def _inspect(entries, baseline):
    cutoff = time.monotonic_ns() // 1000 - 300_000_000
    if baseline and (
        not any(e["_TRANSPORT"] == "kernel" for e in entries)
        or (len(entries) >= LIMIT and int(entries[0]["__MONOTONIC_TIMESTAMP"]) >= cutoff)
    ):
        raise RuntimeError("insufficient kernel journal history")
    for entry in entries:
        if baseline and int(entry["__MONOTONIC_TIMESTAMP"]) < cutoff:
            continue
        message = entry["MESSAGE"]
        error = int(entry["PRIORITY"]) <= 3
        if (
            GAP.search(message)
            or (error and not baseline)
            or (GPU.search(message) and (error or FAULT.search(message)))
        ):
            raise RuntimeError(f"kernel journal fault or gap: {message[:512]}")


@contextmanager
def _evidence():
    try:
        yield
    except (ValueError, KeyError, OverflowError) as exc:
        raise RuntimeError(f"malformed host evidence: {exc}") from exc


@contextmanager
def host_guard(bdf: str, recovery: str, directory: Path):
    slot = BDF.fullmatch(bdf)
    if not slot:
        raise RuntimeError("expected canonical PCI BDF")
    fd = os.open(LOCK, os.O_CREAT | os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, 0o600)
    try:
        lock = os.fstat(fd)
        if not stat.S_ISREG(lock.st_mode) or lock.st_nlink != 1 or lock.st_uid not in (0, os.geteuid()):
            raise RuntimeError("unsafe GPU lock")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with _evidence():
            session = _recovery(recovery)
            gpu_id, minor, topology = _topology(slot)
            boot = BOOT.read_text().strip().replace("-", "")
            if not re.fullmatch("[0-9a-f]{32}", boot):
                raise RuntimeError("invalid boot ID")
            entries = _entries(boot, None)
            _inspect(entries, True)
        cursor = entries[-1]["__CURSOR"]
        host = {
            "kernel": os.uname().release,
            "boot": boot,
            "bdf": bdf,
            "recovery": recovery,
            "ssh_session": session,
            "topology": topology,
            "baseline_cursor": cursor,
        }
        (directory / "host-guard.json").write_text(json.dumps(host, indent=2) + "\n")
        index = 0

        @_evidence()
        def check_log():
            nonlocal cursor, index
            if not os.path.samestat(lock, LOCK.lstat()):
                raise RuntimeError("GPU lock replaced")
            records = _entries(boot, cursor)
            cursor = records[-1]["__CURSOR"]
            del records[0]  # Verified overlap, not part of this delta.
            index += 1
            with (directory / f"journal-{index:04d}.jsonl").open("x") as stream:
                for record in records:
                    stream.write(json.dumps(record) + "\n")
            _inspect(records, False)
            if session and not _ssh(session):
                raise RuntimeError("lost remote SSH recovery session")

        try:
            yield gpu_id, minor, check_log
        finally:
            first = sys.exc_info()[1]
            time.sleep(1)
            try:
                check_log()
            except (OSError, RuntimeError) as late:
                if first is not None:
                    raise first from late
                raise
    finally:
        os.close(fd)
