"""Offline interlock tests: synthetic sysfs, device metadata, logind and journal."""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fence_host as host

BDF = "0001:04:00.0"
BOOT = "ab" * 16
SSH = "Remote=yes\nRemoteHost=192.0.2.3\nClass=user\nService=sshd\nState=active\n"


def record(cursor, message="private baseline message", **fields):
    return {
        "__CURSOR": cursor,
        "__MONOTONIC_TIMESTAMP": "890000000",
        "_BOOT_ID": BOOT,
        "_TRANSPORT": "kernel",
        "MESSAGE": message,
        "PRIORITY": "6",
        **fields,
    }


class HostTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.out = root / "run"
        self.out.mkdir()
        self.replace(host, "SYS", root / "sys")
        self.replace(host, "DEV", root / "dev")
        self.replace(host, "BOOT", root / "boot_id")
        self.replace(host, "LOCK", root / "lock")
        self.replace(host.time, "sleep", lambda _: None)
        self.replace(host.time, "monotonic_ns", lambda: 900_000_000_000)
        self.replace(host.subprocess, "run", self.command)
        host.BOOT.write_text(BOOT)
        kfd = host.SYS / "class/kfd/kfd"
        self.nodes = kfd / "topology/nodes"
        (self.nodes / "0").mkdir(parents=True)
        (self.nodes / "0/gpu_id").write_text("0\n")
        (kfd / "dev").write_text("234:0\n")
        (kfd / "topology/generation_id").write_text("2\n")
        self.node(5)
        self.uevent = host.SYS / "dev/char/226:137/device/uevent"
        self.uevent.parent.mkdir(parents=True)
        self.uevent.write_text(f"DRIVER=amdgpu\nPCI_ID=1002:73AF\nPCI_SLOT_NAME={BDF}\n")
        devices = {host.DEV / "kfd": (234, 0), host.DEV / "dri/renderD137": (226, 137)}
        original = Path.stat

        def metadata(path, **kwargs):
            if path in devices:
                return SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=os.makedev(*devices[path]))
            return original(path, **kwargs)

        self.devices = devices
        self.replace(Path, "stat", metadata)
        self.session = SSH
        self.route = "192.0.2.3 dev eth0"
        self.journal = [record("first")]

    def replace(self, obj, name, value):
        change = patch.object(obj, name, value)
        change.start()
        self.addCleanup(change.stop)

    def node(self, number, gpu_id=0x8ACD, location=1024, minor=137, gfx=100300):
        path = self.nodes / str(number)
        path.mkdir(exist_ok=True)
        (path / "gpu_id").write_text(f"{gpu_id}\n")
        (path / "properties").write_text(
            f"domain 1\nlocation_id {location}\ndrm_render_minor {minor}\ngfx_target_version {gfx}\n"
            f"vendor_id 4098\ndevice_id {0x73AF}\n"
        )

    def command(self, args, *, timeout, **_kwargs):
        self.assertTrue(0 < timeout <= 5)
        if args[0] == "/usr/bin/loginctl":
            text = "  3 1000 user\n" if args[1] == "list-sessions" else self.session
        elif args[0] == "/usr/bin/ip":
            text = self.route
        elif args[0] == "/usr/bin/systemctl":
            text = ""
        else:
            self.assertEqual(args[0], "/usr/bin/journalctl")
            self.assertIn("_TRANSPORT=driver", args)
            self.assertIn("_TRANSPORT=kernel", args)
            cursor = next((arg[9:] for arg in args if arg.startswith("--cursor=")), None)
            start = next((i for i, e in enumerate(self.journal) if e["__CURSOR"] == cursor), 0)
            text = "".join(json.dumps(e) + "\n" for e in self.journal[start:])
        return subprocess.CompletedProcess(args, 0, stdout=text.encode(), stderr=b"")

    def guard(self, bdf=BDF, mode="out-of-band"):
        return host.host_guard(bdf, mode, self.out)

    def rejected(self, **kwargs):
        with self.assertRaises(RuntimeError), self.guard(**kwargs):
            self.fail("admitted unsafe host")

    def test_identity_exclusion_and_private_deltas(self):
        self.node(8, 90, 2048, 128, 100306)
        self.journal.insert(0, record("old", "GPU reset", __MONOTONIC_TIMESTAMP="1"))
        with self.guard(mode="ssh") as (gpu, minor, check):
            self.assertEqual((gpu, minor), (0x8ACD, 137))
            with self.assertRaises(BlockingIOError), self.guard():
                self.fail("concurrent launch")
            check()
            self.journal.append(record("next", "device added"))
            check()
            self.journal.append(record("last", "device removed"))
        self.assertEqual((self.out / "journal-0001.jsonl").read_text(), "")
        for index, message in [(2, "device added"), (3, "device removed")]:
            entry = json.loads((self.out / f"journal-{index:04d}.jsonl").read_text())
            self.assertEqual(entry["MESSAGE"], message)
        evidence = (self.out / "host-guard.json").read_text()
        self.assertNotIn("private baseline message", evidence)
        self.assertEqual(json.loads(evidence)["topology"]["drm"]["PCI_SLOT_NAME"], BDF)

    def test_lock_symlink_and_replacement(self):
        host.LOCK.symlink_to(self.out / "target")
        with self.assertRaises(OSError), self.guard():
            self.fail("followed symlink")
        self.assertFalse((self.out / "target").exists())
        host.LOCK.unlink()
        with self.assertRaisesRegex(RuntimeError, "lock replaced"), self.guard():
            host.LOCK.unlink()
            host.LOCK.touch()

    def test_explicit_recovery_and_live_remote_session(self):
        for mode in ["", "local", "SSH", "yes"]:
            self.rejected(mode=mode)
        for field in ["Remote=no", "Service=login", "Class=greeter", "State=closing", "RemoteHost=::ffff:127.0.0.1"]:
            key = field.partition("=")[0]
            self.session = "\n".join(field if line.startswith(key + "=") else line for line in SSH.splitlines())
            self.rejected(mode="ssh")
        self.session = SSH
        self.route = "local 192.0.2.3 dev lo"
        self.rejected(mode="ssh")
        self.route = "192.0.2.3 dev eth0"
        with self.assertRaisesRegex(RuntimeError, "lost remote"), self.guard(mode="ssh") as (_, _, check):
            self.session = ""
            check()
            self.fail("continued without recovery")

    def test_wrong_or_ambiguous_topology(self):
        for bdf in ["0001:04:00.8", "0001:04:20.0", "0001:0A:00.0", "0000:04:00.0", BDF + "\n"]:
            self.rejected(bdf=bdf)
        self.node(5, gfx=100306)
        self.rejected()
        self.node(5)
        for values in [(1, 1024, 138), (0x8ACD, 1025, 138), (2, 1025, 137)]:
            self.node(7, *values)
            self.rejected()

    def test_stale_or_swapped_device(self):
        for path, pair in self.devices.items():
            self.devices[path] = (pair[0], pair[1] + 1)
            self.rejected()
            self.devices[path] = pair
        ue = self.uevent.read_text()
        for key, bad in [(BDF, "0001:04:00.1"), ("amdgpu", "vfio"), ("73AF", "73AB")]:
            self.uevent.write_text(ue.replace(key, bad))
            self.rejected()

    def test_inadequate_baseline(self):
        for rows in [
            [],
            [record("x", _BOOT_ID="0" * 32)],
            [record("x", _TRANSPORT="driver")],
            [record("x", "amdgpu: GPU reset begin!")],
            [record("x", "ring gfx_0.0.0 timeout")],
            [record("x", "VM_L2_PROTECTION_FAULT_STATUS")],
            [record("x", "callbacks suppressed")],
            [record("x", PRIORITY="invalid")],
            [record("x", MESSAGE=None)],
        ]:
            with self.subTest(rows=rows):
                self.journal = rows
                self.rejected()

    def test_journal_failure_and_timeout(self):
        refused = subprocess.CompletedProcess([], 1, stdout=b"", stderr=b"permission denied")
        active = subprocess.CompletedProcess([], 0, stdout=b"", stderr=b"")
        results = [refused, active, refused, active, subprocess.TimeoutExpired("journalctl", 3)]
        with patch.object(host.subprocess, "run", side_effect=results):
            self.rejected()
            self.rejected()
            self.rejected()

    def test_cursor_must_overlap_exactly(self):
        with self.assertRaisesRegex(RuntimeError, "cursor gap"), self.guard() as (_, _, check):
            self.journal = [record("nearest")]
            check()
            self.fail("accepted substituted cursor")

    def test_missed_kernel_records_retained_on_failure(self):
        with self.assertRaisesRegex(RuntimeError, "Missed"), self.guard() as (_, _, check):
            self.journal.append(record("gap", "Missed 3 kernel messages", _TRANSPORT="driver"))
            check()
            self.fail("missed kernel drops")
        self.assertIn("Missed 3", (self.out / "journal-0001.jsonl").read_text())

    def test_late_gpu_fault_during_settling(self):
        with self.assertRaisesRegex(RuntimeError, "page fault"), self.guard() as (_, _, check):
            check()
            self.journal.append(record("late", "amdgpu: [gfxhub] page fault"))

    def test_kernel_error_during_run(self):
        with self.assertRaisesRegex(RuntimeError, "I/O error"), self.guard():
            self.journal.append(record("error", "I/O error", PRIORITY="3"))


if __name__ == "__main__":
    unittest.main()
