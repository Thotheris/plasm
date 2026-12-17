"""Per-process N8 telemetry. The supervisor alone owns the child and its grants."""

import json
import os
import re
import select
import threading
import time
from pathlib import Path
from statistics import median

import fence_host
from supervise import unique_fields, unsigned

PROC = Path("/proc")
CPU = Path("/sys/devices/system/cpu")
MIB = 1 << 20
INTERVAL = 0.1
MAX_GAP_NS = 1_000_000_000  # Allow ten polling intervals, including startup.
POWER = {"governor": "performance", "profile": "performance"}
BOARD = {"board_vram_bytes", "board_gtt_bytes", "available_bytes"}
PEAKS = {"rss_bytes", "vram_bytes", "gtt_bytes", "board_vram_bytes", "board_gtt_bytes"}
ACTIVE = {"sclk_hz", "mclk_hz", "busy_pct"}


def _fields(text, names):
    fields = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name in names:
            if name in fields:
                raise RuntimeError(f"duplicate {name}")
            fields[name] = value.strip()
    return fields


def _bytes(fields, name, unit="KiB"):
    match = re.fullmatch(r"([0-9]+)\s+" + unit, fields.get(name, ""))
    if not match:
        raise RuntimeError(f"missing or malformed {name}")
    return int(match[1]) * 1024


DRM = {"drm-driver", "drm-pdev", "drm-client-id", "drm-memory-vram", "drm-memory-gtt", "amd-evicted-vram"}


def drm_bytes(fdinfo: Path, bdf: str):
    """Count each target VM once, even when the render descriptor was dup'ed."""
    seen = set()
    vram = gtt = 0
    for fd in fdinfo.iterdir():
        try:
            text = fd.read_text()
        except (FileNotFoundError, ProcessLookupError):  # Closed between readdir, open and read.
            continue
        fields = _fields(text, DRM)
        if fields.get("drm-pdev") != bdf:
            continue
        if fields.get("drm-driver") != "amdgpu":
            raise RuntimeError("unexpected target DRM driver")
        client = fields.get("drm-client-id", "")
        if not client.isdecimal():
            raise RuntimeError("invalid drm-client-id")
        if _bytes(fields, "amd-evicted-vram"):
            raise RuntimeError("target DRM VRAM eviction")
        ident = int(client)
        if ident not in seen:
            vram += _bytes(fields, "drm-memory-vram")
            gtt += _bytes(fields, "drm-memory-gtt")
            seen.add(ident)
    return vram, gtt


def _power():
    governors = {(CPU / f"cpu{i}/cpufreq/scaling_governor").read_text().strip() for i in range(8)}
    profile = fence_host._command("/usr/bin/powerprofilesctl", "get").strip()
    return {"governor": ",".join(sorted(governors)), "profile": profile}


def _cpu_ticks():
    with (PROC / "stat").open() as status:
        name, *ticks = status.readline().split()
    if name != "cpu" or len(ticks) < 8:
        raise RuntimeError("invalid /proc/stat")
    # guest and guest_nice are already included in user and nice.
    values = list(map(int, ticks[:8]))
    return sum(values), values[3] + values[4]


def _board(device):
    mem = _fields((PROC / "meminfo").read_text(), {"MemAvailable"})
    return {
        "board_vram_bytes": int((device / "mem_info_vram_used").read_text()),
        "board_gtt_bytes": int((device / "mem_info_gtt_used").read_text()),
        "available_bytes": _bytes(mem, "MemAvailable", "kB"),
    }


def _busy(device):
    return int((device / "gpu_busy_percent").read_text())


def _baseline(device):
    power = _power()
    time.sleep(0.5)  # Let the preceding process and the board's busy window settle.
    total, idle = _cpu_ticks()
    gpu = []
    for _ in range(3):
        time.sleep(INTERVAL)
        gpu.append(_busy(device))
    end, idle_end = _cpu_ticks()
    if end <= total:
        raise RuntimeError("no elapsed CPU ticks")
    cpu = 100 * (end - total - (idle_end - idle)) / (end - total)
    return dict(_board(device), power_start=power, cpu_busy_pct=cpu, gpu_before_pct=gpu)


def validate_idle(cpu_pct, gpu_pct):
    for label, value, limit in (("CPU", cpu_pct, 50), ("GPU", gpu_pct, 45)):
        if type(value) not in (int, float) or not 0 <= value < limit:
            raise RuntimeError(f"invalid or busy {label} baseline: {value!r}%")


def _limits(record, available):
    for key in ("board_vram_bytes", "board_gtt_bytes", available):
        unsigned(record, key, (1 << 64) - 1)
    if record["board_vram_bytes"] >= 14848 * MIB or record[available] < 2048 * MIB:
        raise RuntimeError("board VRAM or host RAM headroom limit")


def _check_rss(rss):
    if rss >= 8192 * MIB:
        raise RuntimeError("process RSS limit")


def _memory(record, available):
    _limits(record, available)
    for key in ("rss_bytes", "vram_bytes", "gtt_bytes"):
        unsigned(record, key, (1 << 64) - 1)
    _check_rss(record["rss_bytes"])


def validate_sample(sample):
    _memory(sample, "available_bytes")
    unsigned(sample, "busy_pct", 100)
    for key in ("sclk_hz", "mclk_hz"):
        unsigned(sample, key, (1 << 64) - 1)


def _validate_start(start):
    if start.keys() != BOARD | {"power_start", "gpu_before_pct", "cpu_busy_pct"} or start["power_start"] != POWER:
        raise RuntimeError("invalid baseline or non-performance power state")
    _limits(start, "available_bytes")
    gpu = start["gpu_before_pct"]
    if type(gpu) is not list or len(gpu) != 3:
        raise RuntimeError("expected three GPU baseline samples")
    total = 0
    for busy in gpu:
        if type(busy) is not int or not 0 <= busy <= 100:
            raise RuntimeError("invalid GPU baseline sample")
        total += busy
    idle = total / len(gpu)
    validate_idle(start["cpu_busy_pct"], idle)
    return idle


def validate_summary(data):
    fields = {
        "power_start",
        "power_end",
        "cpu_busy_pct",
        "idle_pct",
        "min_available_bytes",
        "samples",
        "active_samples",
        "low_duty",
    }
    if type(data) is not dict or data.keys() != PEAKS | ACTIVE | fields:
        raise RuntimeError("invalid telemetry summary")
    if data["power_start"] != POWER or data["power_end"] != POWER:
        raise RuntimeError("non-performance power state")
    validate_idle(data["cpu_busy_pct"], data["idle_pct"])
    _memory(data, "min_available_bytes")
    if not data["rss_bytes"] or not 600 * MIB < data["vram_bytes"] <= data["board_vram_bytes"]:
        raise RuntimeError("missing process RSS or target GPU placement")
    samples = unsigned(data, "samples")
    active = unsigned(data, "active_samples", samples)
    if not samples or data["low_duty"] is not (2 * active < samples):
        raise RuntimeError("invalid duty cycle")
    for key in ACTIVE:
        value = data[key]
        if active:
            if type(value) not in (int, float) or not 0 <= value < 1 << 64:
                raise RuntimeError(f"invalid active {key}")
        elif value is not None:
            raise RuntimeError("active median without active samples")
    if active and not data["idle_pct"] + 5 < data["busy_pct"] <= 100:
        raise RuntimeError("invalid active GPU busy median")


def _check_gap(previous, now):
    if now - previous > MAX_GAP_NS:
        raise RuntimeError("benchmark telemetry stalled")


def replay_summary(folder: Path):
    """Reduce the same private observations after a run and during offline export."""
    with (folder / "watch.jsonl").open() as log:
        rows = [json.loads(line, object_pairs_hook=unique_fields) for line in log]
    if len(rows) < 3 or any(type(row) is not dict for row in rows):
        raise RuntimeError("incomplete telemetry log")
    end = rows.pop()
    start = rows.pop(0)
    idle = _validate_start(start)
    if end.keys() != BOARD | {"power_end", "attached_ns", "stopped_ns"}:
        raise RuntimeError("invalid final telemetry")
    _limits(end, "available_bytes")
    previous = unsigned(end, "attached_ns", (1 << 64) - 1)
    stopped = unsigned(end, "stopped_ns", (1 << 64) - 1)
    active = []
    for sample in rows:
        if sample.keys() != PEAKS | ACTIVE | {"available_bytes", "monotonic_ns"}:
            raise RuntimeError("invalid telemetry sample")
        validate_sample(sample)
        stamp = unsigned(sample, "monotonic_ns", (1 << 64) - 1)
        if not previous < stamp <= stopped:
            raise RuntimeError("invalid telemetry clock sequence")
        _check_gap(previous, stamp)
        previous = stamp
        if sample["busy_pct"] > idle + 5:
            active.append(sample)
    _check_gap(previous, stopped)
    summary = {key: max(row[key] for row in rows) for key in PEAKS}
    for key in ("board_vram_bytes", "board_gtt_bytes"):
        summary[key] = max(summary[key], start[key], end[key])
    for key in ACTIVE:
        summary[key] = median(row[key] for row in active) if active else None
    summary.update(
        min_available_bytes=min(
            start["available_bytes"], end["available_bytes"], min(row["available_bytes"] for row in rows)
        ),
        idle_pct=idle,
        cpu_busy_pct=start["cpu_busy_pct"],
        samples=len(rows),
        active_samples=len(active),
        low_duty=2 * len(active) < len(rows),
        power_start=start["power_start"],
        power_end=end["power_end"],
    )
    validate_summary(summary)
    return summary


class Watch:
    def __init__(self, device: Path, folder: Path):
        self.device = device
        self.folder = folder
        self._stop = threading.Event()
        self._thread = None
        self._attached_ns = None
        self._progress_ns = None
        self._stopped_ns = None
        self._error = None
        self.summary = None

    def __enter__(self):
        self._bdf = self.device.resolve(strict=True).name
        if not fence_host.BDF.fullmatch(self._bdf):
            raise RuntimeError("render device does not resolve to PCI")
        (self._hwmon,) = (self.device / "hwmon").glob("hwmon*")
        start = _baseline(self.device)
        with (self.folder / "watch.jsonl").open("x") as log:
            print(json.dumps(start), file=log)
        _validate_start(start)
        return self

    def attach(self, pid):
        if self._thread is not None or self._stop.is_set():
            raise RuntimeError("watch already attached or closed")
        self._attached_ns = time.monotonic_ns()
        self._thread = threading.Thread(target=self._poll, args=(pid,), daemon=True)
        self._thread.start()

    def _sample(self, proc):
        try:
            status = _fields((proc / "status").read_text(), {"VmRSS", "VmHWM"})
            # exit_mm drops both counters before the task becomes a zombie.
            if "VmRSS" not in status and "VmHWM" not in status:
                return None
            rss = max(_bytes(status, key, "kB") for key in ("VmRSS", "VmHWM"))
            _check_rss(rss)
            vram, gtt = drm_bytes(proc / "fdinfo", self._bdf)
        except (FileNotFoundError, ProcessLookupError):
            # Process teardown can also race enumeration of the fdinfo directory.
            # The caller requires pidfd exit evidence; never mask a sysfs failure.
            return None
        return dict(
            _board(self.device),
            rss_bytes=rss,
            vram_bytes=vram,
            gtt_bytes=gtt,
            busy_pct=_busy(self.device),
            sclk_hz=int((self._hwmon / "freq1_input").read_text()),
            mclk_hz=int((self._hwmon / "freq2_input").read_text()),
        )

    def _poll(self, pid):
        finished = False
        try:
            proc = PROC / str(pid)
            with (self.folder / "watch.jsonl").open("a", buffering=1) as log:
                pidfd = os.pidfd_open(pid)
                try:
                    exited = select.poll()
                    exited.register(pidfd, select.POLLIN)
                    while not self._stop.is_set() and not exited.poll(0):
                        sample = self._sample(proc)
                        if sample is None:
                            if exited.poll(100):
                                break
                            raise RuntimeError("missing /proc telemetry for live child")
                        validate_sample(sample)
                        sample["monotonic_ns"] = time.monotonic_ns()
                        print(json.dumps(sample), file=log)
                        # Publish only after the line-buffered write. A late result
                        # must not erase a stall between two supervisor checks.
                        completed = time.monotonic_ns()
                        self._check_progress(completed)
                        self._progress_ns = completed
                        self._stop.wait(INTERVAL)
                finally:
                    os.close(pidfd)
            self._stopped_ns = time.monotonic_ns()
            finished = True
        except (OSError, RuntimeError, ValueError) as exc:
            self._error = exc
        finally:
            # Unexpected exceptions still reach threading.excepthook and deny grants.
            if not finished and self._error is None:
                self._error = RuntimeError("benchmark telemetry thread crashed")

    def _check_progress(self, now):
        previous = self._progress_ns
        if previous is None:
            previous = self._attached_ns
        if previous is not None:
            _check_gap(previous, now)

    def check(self):
        if self._error is not None:
            raise RuntimeError(f"benchmark telemetry failed: {self._error}") from self._error
        self._check_progress(self._stopped_ns if self._stopped_ns is not None else time.monotonic_ns())

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
            if self._thread.is_alive():
                raise RuntimeError("benchmark telemetry stalled")
        self.check()
        if exc_type is None:
            end = dict(
                _board(self.device), power_end=_power(), attached_ns=self._attached_ns, stopped_ns=self._stopped_ns
            )
            with (self.folder / "watch.jsonl").open("a") as log:
                print(json.dumps(end), file=log)
            self.summary = replay_summary(self.folder)
