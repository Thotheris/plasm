import hashlib
import io
import json
import os
import re
import secrets
import select
import signal
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

QUEUE = Path(__file__).resolve().parent
ARCH = QUEUE.parents[1]
BUILD = ARCH / "build"
RUNS = ARCH.parents[1] / "build/gfx1030-fence"
SMOKE_RUNS = ARCH.parents[1] / "build/gfx1030-smoke"
sys.path.insert(0, str(QUEUE))
from fence_host import host_guard

TIMEOUT = 30
GRACE = 5
MAX_LINE = 4096
U32 = (1 << 32) - 1


def unique_fields(pairs):
    record = {}
    for key, value in pairs:
        if key in record:
            raise RuntimeError(f"duplicate {key}")
        record[key] = value
    return record


def expect(record, **fields):
    for key, value in fields.items():
        actual = record.get(key)
        if type(actual) is not type(value) or actual != value:
            raise RuntimeError(f"{key}: got {actual!r}, expected {value!r}")


def unsigned(record, key, maximum=U32):
    value = record.get(key)
    if type(value) is not int or not 0 <= value <= maximum:
        raise RuntimeError(f"invalid {key}: {value!r}")
    return value


def _words(record, key, expected):
    words = record.get(key)
    if type(words) is not list:
        raise RuntimeError(f"invalid {key}: expected dword array")
    if len(words) != len(expected):
        raise RuntimeError(f"{key} length: got {len(words)}, expected {len(expected)}")
    for i, (word, value) in enumerate(zip(words, expected)):
        if type(word) is not int or word != value:
            raise RuntimeError(f"{key}[{i}]: got {word!r}, expected {value:#x}")


def _shader_spans(record, payloads):
    stack = record["ctl_stack_size"]
    size = record["cwsr_size"]
    # gfx1030, one XCC: workgroup context per CU, 32 waves per CU.
    cus, remainder = divmod(size - stack, 0x55000)
    if not cus or remainder:
        raise RuntimeError(f"invalid cwsr_size {size} for ctl_stack_size {stack}")
    expect(
        record,
        ctl_stack_size=min(0x7000, (cus * 384 + 48 + 4095) & -4096),
        cwsr_total=(size + cus * 1024 + 4095) & -4096,
    )

    # Page-rounded BO reservations, not just bytes touched by this launch.
    # Only the addressed doorbell slot (not the mmap base) is reported.
    spans = []
    for key, offset, length in (
        ("ring_va", 0, record["ring_bytes"]),
        ("ptrs_va", 0, 4096),
        ("signal_va", 0, 4096),
        ("args_va", 0, 512 * 64),
        ("eop_va", 0, 4096),
        ("cwsr_va", 0, record["cwsr_total"]),
        ("code_va", 0, 8192),
        *payloads,
        ("doorbell_va", 0, 8),
    ):
        base = unsigned(record, key, (1 << 47) - 1) - offset
        end = base + length
        if base <= 0 or base % (8 if key == "doorbell_va" else 4096) or end > 1 << 47:
            raise RuntimeError(f"invalid {key} span: {base:#x}..{end:#x}")
        for other, start, limit in spans:
            if base < limit and start < end:
                raise RuntimeError(f"{key} overlaps {other}")
        spans.append((key, base, end))


def _dispatch(queue, *, groups=4, record=0, ticket=1, local=64, resource=0, rsrc1=0x60AC0000):
    # Independent gfx1030 PM4 golden (Linux GC 10.3 / Mesa pins in golden.h).
    address = queue["signal_va"] + 64
    program = (queue["code_va"] + 256) >> 8
    args = queue["args_va"] + 64 * record
    return [
        0xC0064900,
        0x0070F528,
        0x23000000,
        address & U32,
        address >> 32,
        ticket,
        0,
        0,
        0xC0053C00,
        0x13,
        address & U32,
        address >> 32,
        ticket,
        U32,
        4,
        0xC0065800,
        0,
        U32,
        0xFF,
        0,
        0,
        10,
        0xC3B1,
        0xC0067602,
        0x204,
        0,
        0,
        0,
        local,
        1,
        1,
        0xC0027602,
        0x20C,
        program & U32,
        program >> 32,
        0xC0027602,
        0x212,
        rsrc1,
        0x84,
        0xC0017602,
        0x215,
        resource,
        0xC0017602,
        0x218,
        0,
        0xC0017602,
        0x228,
        0,
        0xC0027602,
        0x240,
        args & U32,
        args >> 32,
        0xC0031502,
        groups,
        1,
        1,
        0x8045,
    ]


def _queue(record, seq, gpu_id, minor, ring_bytes):
    expect(record, phase="before", seq=seq, gpu_id=gpu_id, minor=minor, signal=0)
    expect(record, ring_bytes=ring_bytes, kfd_major=1)
    if unsigned(record, "kfd_minor") < 23:
        raise RuntimeError("old KFD UAPI")
    unsigned(record, "queue_id")
    stack = unsigned(record, "ctl_stack_size")
    size = unsigned(record, "cwsr_size")
    if not 0 < stack <= size <= unsigned(record, "cwsr_total"):
        raise RuntimeError("invalid CWSR geometry")
    for key in ("ring_va", "ptrs_va", "signal_va", "args_va", "eop_va", "cwsr_va", "doorbell_va"):
        align = 8 if key == "doorbell_va" else 4096
        va = unsigned(record, key, (1 << 64) - 1)
        if not va or va % align:
            raise RuntimeError(f"invalid {key}: {va:#x}")


def _fence(record, seq):
    addr = record["signal_va"]
    return [0xC0064900, 0x0070F528, 0x43000000, addr & U32, addr >> 32, seq & U32, seq >> 32, 0]


def check_before(record, seq, gpu_id, minor, *, smoke=False):
    _queue(record, seq, gpu_id, minor, 524288)
    expect(record, wptr=0, rptr=0)
    packet = _fence(record, seq)
    if smoke:
        expect(record, blob_bytes=316, ticket=0)
        _shader_spans(record, (("output_va", 1536, 4096),))
        output = record["output_va"]
        args = [0] * 16
        args[2], args[3], args[11] = output & U32, output >> 32, 0x1000
        _words(record, "kernarg", args)
        packet = _dispatch(record) + packet
    _words(record, "packet", packet)


_INDEX_OUTPUT = tuple(3 * i + 0x1000 for i in range(256))


def check_result(record, seq, *, smoke=False):
    count = 65 if smoke else 8
    expect(record, phase="result", seq=seq, signal=seq, wptr=count, tail=count)
    unsigned(record, "rptr")  # Diagnostic only; progress is not completion.
    if smoke:
        # Report the actual bad word before the client's aggregate error.
        expect(record, ticket=1)
        _words(record, "output", _INDEX_OUTPUT)
        expect(record, guards_ok=True)
    expect(record, rc=0, close_rc=0, stage=0, cleanup_stage=0, cleanup_errno=0)


def read_record(child, evidence):
    line = child.stdout.readline(MAX_LINE)
    evidence.write(line)
    evidence.flush()
    if len(line) >= MAX_LINE or not line.endswith(b"\n"):
        raise RuntimeError("missing or incomplete record")
    record = json.loads(line.decode("ascii"), object_pairs_hook=unique_fields)
    if not isinstance(record, dict):
        raise TypeError("expected JSON object")
    return record


def authorize(child, check_log, token):
    check_log()
    # A line read may have prefetched early output. Inspect both that buffer
    # and the pipe (including EOF) without ever waiting for an ungranted batch.
    fd = child.stdout.fileno()
    os.set_blocking(fd, False)
    try:
        if child.stdout.peek(1) or select.select([fd], [], [], 0)[0]:
            raise RuntimeError(f"unexpected output or exit before {token!r}")
    finally:
        os.set_blocking(fd, True)
    if child.stdin.write(token) != 1:
        raise RuntimeError(f"authorization failed for {token!r}")


class _Cancelled(BaseException):
    """Escape even I/O and subprocess internals that retry InterruptedError."""


class Cancellation:
    """Latch termination across spawn and cleanup; interrupt only a live exchange."""

    pending: signal.Signals | None = None
    active = False

    def __enter__(self):
        signals = (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)
        self.previous = {sig: signal.signal(sig, self.request) for sig in signals}
        return self

    def __exit__(self, *_exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)

    def request(self, signum, _frame):
        if self.pending is None:
            self.pending = signal.Signals(signum)
            if self.active:
                raise _Cancelled(self.pending.name)

    def check(self):
        if self.pending is not None:
            raise InterruptedError(self.pending.name)


def expired(_signum, _frame):
    raise TimeoutError("child deadline exceeded")


def exchange(child, evidence, seq, gpu_id, minor, check_log, *, smoke=False):
    authorize(child, check_log, b"A")
    check_before(read_record(child, evidence), seq, gpu_id, minor, smoke=smoke)
    os.fsync(evidence.fileno())
    authorize(child, check_log, b"G")
    child.stdin.close()
    check_result(read_record(child, evidence), seq, smoke=smoke)
    finish(child, evidence)


def _unexpected(evidence, extra, binary):
    # After a failed exchange the next bytes need not be JSON, or even
    # begin at a record boundary. Keep the mixed protocol's logs replayable.
    if binary:
        with Path(evidence.name).with_name("unexpected.bin").open("ab") as stream:
            stream.write(extra)
    else:
        evidence.write(extra)


def finish(child, evidence, *, binary=False):
    extra = child.stdout.read(1)
    if extra:
        _unexpected(evidence, extra, binary)
        raise RuntimeError("unexpected trailing output")
    if child.wait() != 0:
        raise RuntimeError(f"child exit {child.returncode}")


def stop(child, deadline):
    # EOF rejects a pending authorization and lets the client close its queue.
    # Never extend the submission deadline for voluntary cleanup.
    child.stdin.close()
    remaining = deadline - time.monotonic()
    if remaining > 0:
        try:
            child.wait(timeout=min(1, remaining))
        except subprocess.TimeoutExpired:
            pass
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=GRACE)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=GRACE)


def run_one(
    command,
    directory,
    bdf,
    seq,
    gpu_id,
    minor,
    check_log,
    cancel,
    *,
    smoke=False,
    exchange_fn=None,
    timeout=None,
    env=None,
    binary=False,
):
    cancel.check()
    directory.mkdir()
    status = {"seq": seq}
    with (directory / "stdout.jsonl").open("xb") as evidence, (directory / "stderr").open("xb") as err:
        deadline = time.monotonic() + (TIMEOUT if timeout is None else timeout)
        child = subprocess.Popen(
            [*command, bdf, str(seq)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            bufsize=0,
            start_new_session=True,
            env=env,
        )
        assert child.stdin is not None and child.stdout is not None
        status["pid"] = child.pid
        try:
            # Keep stdin unbuffered for single-byte grants, but do not read
            # thousands of individual bytes per record under the deadline.
            assert isinstance(child.stdout, io.FileIO)
            child.stdout = io.BufferedReader(child.stdout, MAX_LINE)
            # Cover both journal checks and fsync, not just reads from the child.
            previous = signal.signal(signal.SIGALRM, expired)
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("child startup deadline exceeded")
                signal.setitimer(signal.ITIMER_REAL, remaining)
                try:
                    cancel.active = True
                    cancel.check()  # Includes signals delivered during Popen.

                    def preflight():
                        check_log()
                        cancel.check()
                        if os.fstat(err.fileno()).st_size:
                            raise RuntimeError("unexpected child stderr")

                    if exchange_fn is None:
                        exchange(child, evidence, seq, gpu_id, minor, check_log, smoke=smoke)
                    else:
                        exchange_fn(child, evidence, seq, gpu_id, minor, preflight)
                    if os.fstat(err.fileno()).st_size:
                        raise RuntimeError("unexpected child stderr")
                except _Cancelled as exc:
                    raise InterruptedError(str(exc)) from None
                finally:
                    cancel.active = False
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
        except BaseException as exc:
            status["error"] = repr(exc)
            stop(child, deadline)
            # Preserve the client's cancellation result or unexpected bytes.
            os.set_blocking(child.stdout.fileno(), False)
            extra = child.stdout.read(MAX_LINE)
            if extra:
                _unexpected(evidence, extra, binary)
            raise
        finally:
            # Popen.__exit__ waits indefinitely, even after a failed SIGKILL.
            child.stdin.close()
            child.stdout.close()
            status["exit"] = child.returncode
            try:
                check_log()
            except BaseException as exc:
                status["log_error"] = repr(exc)
                raise
            finally:
                (directory / "status.json").write_text(json.dumps(status) + "\n")


def qualify(command, directory, bdf, gpu_id, minor, check_log, cancel, *, smoke=False):
    prefix = (secrets.randbits(32) or 1) << 32
    for n in range(1, 101):
        run_one(command, directory / f"{n:03}", bdf, prefix | n, gpu_id, minor, check_log, cancel, smoke=smoke)
        cancel.check()


def snapshot_system(directory, bdf, recovery):
    host = {"bdf": bdf, "recovery": recovery, "uname": list(os.uname())}
    (directory / "system.json").write_text(json.dumps(host) + "\n")
    (directory / "kfd_consts.inc").write_bytes((ARCH / "runtime/kfd_consts.inc").read_bytes())


def snapshot(directory, bdf, recovery, client):
    snapshot_system(directory, bdf, recovery)
    hashes = {}
    kernel = "k_vram" if client == "vram" else "k_index"
    for name in (client, f"{kernel}.bin", f"{kernel}.so", "host.json", "llvm.json", f"{kernel}.json"):
        data = (BUILD / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        if name in ("smoke", "vram") or name.endswith(".json"):
            (directory / name).write_bytes(data)
    (directory / "sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    manifest = json.loads((directory / f"{kernel}.json").read_bytes(), object_pairs_hook=unique_fields)
    expect(manifest, blob_sha256=hashes[f"{kernel}.bin"], elf_sha256=hashes[f"{kernel}.so"])
    return hashes[client]


def supervise(client, approval, runs, starts, guard, run, *, snapshot_fn=None, executable_name=None):
    prefix = f"PLASM_{client.upper()}"
    executable_name = executable_name or client
    if os.environ.get(f"{prefix}_APPROVAL") != approval:
        raise SystemExit(f"hw-{client} requires {prefix}_APPROVAL={approval}")
    reviewed = os.environ.get(f"{prefix}_SHA256", "")
    if client != "fence" and not re.fullmatch(r"[0-9a-f]{64}", reviewed):
        raise SystemExit(f"reviewed lowercase {prefix}_SHA256 required")
    bdf = os.environ.get(f"{prefix}_BDF", "")
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", bdf):
        raise SystemExit(f"canonical {prefix}_BDF required")
    recovery = os.environ.get("PLASM_RECOVERY", "")
    if recovery not in ("ssh", "out-of-band"):
        raise SystemExit("PLASM_RECOVERY=ssh or out-of-band required")
    runs.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(dir=runs))
    print(f"hw-{client} evidence: {directory}", flush=True)
    status = directory / "status"
    status.write_text("running\n")
    with Cancellation() as cancel:
        try:
            with guard(bdf, recovery, directory) as identity:
                digest = (snapshot_fn or snapshot)(directory, bdf, recovery, executable_name)
                executable = BUILD / executable_name
                if client != "fence":
                    if digest != reviewed:
                        raise RuntimeError(f"{prefix}_SHA256 mismatch: built {digest}, reviewed {reviewed}")
                    # A concurrent rebuild must not change any of the starts.
                    executable = directory / executable_name
                    executable.chmod(0o500)
                run([executable], directory, bdf, *identity, cancel)
            cancel.check()
        except BaseException as exc:
            status.write_text(f"failed: {exc!r}\n")
            raise
        status.write_text(f"passed {starts}/{starts}\n")


def main():
    if sys.argv[1:] not in ([], ["smoke"]):
        raise SystemExit("usage: supervise.py [smoke]")
    if sys.argv[1:]:
        supervise("smoke", "gtt-smoke", SMOKE_RUNS, 100, host_guard, partial(qualify, smoke=True))
    else:
        supervise("fence", "fence-only", RUNS, 100, host_guard, qualify)


if __name__ == "__main__":
    main()
