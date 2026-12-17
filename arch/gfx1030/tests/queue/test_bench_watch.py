"""Offline N8 telemetry and Vulkan admission checks. Only a CPU signal fixture runs."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_controls as controls
import bench_watch as watch

BDF = "0000:03:00.0"
OTHER = "0000:04:00.0"
MIB = 1 << 20


def client(number, vram, gtt, bdf=BDF):
    return (
        "pos:\t0\ndrm-driver:\tamdgpu\n"
        f"drm-pdev:\t{bdf}\ndrm-client-id:\t{number}\n"
        f"drm-memory-vram:\t{vram} KiB\ndrm-memory-gtt:\t{gtt} KiB\n"
        "amd-evicted-vram:\t0 KiB\n"
    )


class Telemetry(unittest.TestCase):
    def test_residency_per_client_on_selected_board(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "0").write_text("pos:\t0\nflags:\t0100000\n")
            (folder / "3").write_text(client(7, 800000, 5000, OTHER))
            self.assertEqual(watch.drm_bytes(folder, BDF), (0, 0))
            # IDs are local to a device; duplicate file descriptors share a client.
            for fd in (5, 6):
                (folder / str(fd)).write_text(client(7, 350000, 1234))
            (folder / "8").write_text(client(9, 4000, 50))
            self.assertEqual(watch.drm_bytes(folder, BDF), (354000 * 1024, 1284 * 1024))

    def test_corrupt_or_evicted_client_cannot_hide_behind_another(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "5").write_text(client(7, 720000, 2048))
            info = client(8, 4096, 4)
            for old, new in (
                ("amd-evicted-vram:\t0", "amd-evicted-vram:\t1"),
                ("amd-evicted-vram:\t0 KiB\n", ""),
                ("4096 KiB", "4096 bytes"),
                ("drm-memory-gtt:\t4 KiB\n", ""),
            ):
                with self.subTest(old=old), self.assertRaises(RuntimeError):
                    (folder / "6").write_text(info.replace(old, new))
                    watch.drm_bytes(folder, BDF)

    def test_resource_limits_and_bad_readings(self):
        sample = {
            "rss_bytes": 8192 * MIB - 1,
            "available_bytes": 2048 * MIB,
            "board_vram_bytes": 14848 * MIB - 1,
            "board_gtt_bytes": 900 * MIB,
            "vram_bytes": 717 * MIB,
            "gtt_bytes": 2 * MIB,
            "sclk_hz": 2646000000,
            "mclk_hz": 1000000000,
            "busy_pct": 98,
        }
        watch.validate_sample(sample)
        for key, value in (
            ("rss_bytes", 8192 * MIB),
            ("board_vram_bytes", 14848 * MIB),
            ("available_bytes", 2048 * MIB - 1),
            ("gtt_bytes", -1),
            ("busy_pct", 101),
            ("sclk_hz", "2646"),
        ):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                watch.validate_sample({**sample, key: value})
        del sample["mclk_hz"]
        with self.assertRaises(RuntimeError):
            watch.validate_sample(sample)

    def test_rss_limit_survives_fdinfo_teardown(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            monitor = watch.Watch(proc / BDF, proc)
            monitor._bdf = BDF
            # The child vanished between reading status and opening fdinfo.
            (proc / "status").write_text("VmRSS:\t32 kB\nVmHWM:\t8388608 kB\n")
            with self.assertRaisesRegex(RuntimeError, "RSS"):
                monitor._sample(proc)

    def test_missing_first_sample_and_stalled_polling_deny_grants(self):
        monitor = watch.Watch(Path(BDF), Path("."))
        start = 10000000000
        monitor._attached_ns = start
        for progress in (None, start + watch.MAX_GAP_NS):
            monitor._progress_ns = progress
            last = progress or start
            with self.subTest(progress=progress), patch.object(watch.time, "monotonic_ns") as clock:
                clock.return_value = last + watch.MAX_GAP_NS // 2
                monitor.check()
                clock.return_value = last + watch.MAX_GAP_NS + 1
                with self.assertRaises(RuntimeError):
                    monitor.check()

    def test_archive_requires_uninterrupted_telemetry(self):
        board = {"board_vram_bytes": 1000 * MIB, "board_gtt_bytes": 500 * MIB, "available_bytes": 4096 * MIB}
        power = {"governor": "performance", "profile": "performance"}
        start = {**board, "power_start": power, "cpu_busy_pct": 12, "gpu_before_pct": [1, 2, 3]}
        end = {**board, "power_end": power, "attached_ns": 100000000, "stopped_ns": 1600000000}
        sample = {
            **board,
            "rss_bytes": 700 * MIB,
            "vram_bytes": 717 * MIB,
            "gtt_bytes": 2 * MIB,
            "busy_pct": 98,
            "sclk_hz": 2646000000,
            "mclk_hz": 1000000000,
        }
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def replay(*times):
                rows = [start, *({**sample, "monotonic_ns": t} for t in times), end]
                (folder / "watch.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                return watch.replay_summary(folder)

            self.assertEqual(replay(200000000, 800000000, 1500000000)["active_samples"], 3)
            for times in ((), (200000000,), (1500000000,), (200000000, 1500000000)):
                with self.subTest(times=times), self.assertRaises(RuntimeError):
                    replay(*times)

    def test_idle_thresholds(self):
        watch.validate_idle(49.9, 44.9)
        for cpu, gpu in ((50.0, 0.0), (0.0, 45.0)):
            with self.subTest(cpu=cpu, gpu=gpu), self.assertRaises(RuntimeError):
                watch.validate_idle(cpu, gpu)


# Placement lines from the 512-token Vulkan controls, eliding tokenizer and tensor dumps.
CARD = "AMD Radeon RX 6900 XT (RADV NAVI21)"
PLASM = f"Vulkan: {CARD} at {BDF} (PCI 1002:73af, Vulkan 1002:73af)\n"
LLAMA = "\n".join(
    [
        f"libllama Q8_0: Vulkan0 {CARD} at {BDF}",
        f"llama_prepare_model_devices: using device Vulkan0 ({CARD}) ({BDF}) - 12800 MiB free",
        *(f"load_tensors: layer {i:3} assigned to device Vulkan0, is_swa = 0" for i in range(29)),
        (
            "done_getting_tensors: tensor 'token_embd.weight' (q8_0) (and 0 others) cannot be used "
            "with preferred buffer type Vulkan_Host, using CPU instead"
        ),
        "load_tensors: offloaded 29/29 layers to GPU",
        "load_tensors:   CPU_Mapped model buffer size =   157.65 MiB",
        "load_tensors:      Vulkan0 model buffer size =   604.15 MiB",
        "llama_context: n_ctx                 = 512",
        "llama_context: flash_attn            = disabled",
        *(f"llama_kv_cache: layer {i:3}: dev = Vulkan0" for i in range(28)),
        "llama_kv_cache:    Vulkan0 KV buffer size =   112.00 MiB",
        (
            "llama_kv_cache: size =  112.00 MiB (   512 cells,  28 layers,  1/1 seqs), "
            "K (f32):   56.00 MiB, V (f32):   56.00 MiB"
        ),
        "",
    ]
)


class Controls(unittest.TestCase):
    def test_topology_requires_one_eligible_device_at_approved_address(self):
        with tempfile.TemporaryDirectory() as tmp:
            devices = Path(tmp)
            for bdf, device in ((BDF, "0x73af"), (OTHER, "0x164e")):
                (devices / bdf).mkdir()
                (devices / bdf / "vendor").write_text("0x1002\n")
                (devices / bdf / "device").write_text(device + "\n")
            controls.check_topology(BDF, devices)
            with self.assertRaises(RuntimeError):
                controls.check_topology(OTHER, devices)
            (devices / OTHER / "device").write_text("0x73af\n")
            with self.assertRaises(RuntimeError):
                controls.check_topology(BDF, devices)

    def test_journal_fault_immediately_terminates_then_kills_and_reaps_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            run = folder / "run"
            script = folder / "ignore_term.py"
            script.write_text(
                "import signal, pathlib\n"
                "signal.alarm(6)\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "pathlib.Path('ready').touch()\n"
                "signal.pause()\n"
            )

            # Observe the real child's shutdown order, independent of scheduler latency.
            shutdown = []
            fault = False

            def check_log():
                nonlocal fault
                if (run / "ready").exists():
                    fault = True
                    raise RuntimeError("journal fault")

            class ObservedChild(subprocess.Popen):
                def wait(self, timeout=None):
                    if fault:
                        shutdown.append("wait")
                    return super().wait(timeout=timeout)

                def send_signal(self, sig):
                    if fault:
                        shutdown.append(sig)
                    return super().send_signal(sig)

            monitor = watch.Watch(folder / BDF, run)
            pids = []
            with (
                patch.object(controls, "_vulkan_env", return_value={"PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1"}),
                patch.object(controls, "check_topology"),
                patch.object(controls.subprocess, "Popen", ObservedChild),
                patch.object(controls.gate, "GRACE", 0.5),
                patch.object(monitor, "attach", pids.append),
                self.assertRaisesRegex(RuntimeError, "journal fault"),
            ):
                controls.run_control(
                    Path(sys.executable),
                    run,
                    script,
                    {"index": 0},
                    "llama",
                    BDF,
                    check_log,
                    controls.gate.Cancellation(),
                    monitor,
                )
            with self.assertRaises(ChildProcessError):
                os.waitpid(pids[0], os.WNOHANG)
            # The control never reads stdin: any voluntary wait before TERM is unsafe.
            self.assertEqual(shutdown[0], signal.SIGTERM)
            self.assertIn(signal.SIGKILL, shutdown)

    def test_plasm_pci_identity(self):
        controls.check_placement("plasm", BDF, PLASM)
        for log in ("", PLASM.replace(BDF, OTHER), PLASM.replace("Vulkan 1002:73af", "Vulkan 1002:164e")):
            with self.subTest(log=log), self.assertRaises(RuntimeError):
                controls.check_placement("plasm", BDF, log)

    def test_llama_requires_consistent_evidence(self):
        controls.check_placement("llama", BDF, LLAMA)
        for old, new in (
            (f"at {BDF}", f"at {OTHER}"),
            (f"({BDF})", f"({OTHER})"),
            ("29/29", "28/29"),
            ("and 0 others", "and 1 others"),
            ("token_embd.weight", "blk.0.attn_q.weight"),
            ("157.65 MiB", "158.65 MiB"),
            ("604.15 MiB", "603.15 MiB"),
            ("using CPU instead", "using CPU instead\ncreate_tensor: using CPU instead"),
            ("layer  28 assigned", "layer  27 assigned"),
            ("assigned to device Vulkan0", "assigned to device CPU"),
            ("dev = Vulkan0", "dev = CPU"),
            ("= 512", "= 256"),
            ("disabled", "enabled"),
            ("K (f32)", "K (f16)"),
            ("V (f32)", "V (f16)"),
        ):
            with self.subTest(old=old), self.assertRaises(RuntimeError):
                controls.check_placement("llama", BDF, LLAMA.replace(old, new, 1))

    def test_adapter_and_build_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            llama = Path(tmp).resolve()
            build = llama / "build"
            build.mkdir()
            cache = build / "CMakeCache.txt"
            revision = "08c00f2becc85024ef5cb4d705e402bf9a65b0a0"
            config = (
                f"LLAMA_BUILD_COMMIT:UNINITIALIZED={revision}\n"
                f"CMAKE_HOME_DIRECTORY:INTERNAL={llama}\n"
                f"CMAKE_CACHEFILE_DIR:INTERNAL={build}\n"
                "GGML_CPU:BOOL=ON\nGGML_VULKAN:BOOL=ON\n"
                "BUILD_SHARED_LIBS:BOOL=ON\nGGML_BACKEND_DL:BOOL=OFF\n"
            )
            cache.write_text(config)
            controls._check_cache(llama)
            adapter = build / "bench"
            adapter.write_bytes(b"unreviewed adapter")
            adapter.chmod(0o700)
            with self.assertRaisesRegex(RuntimeError, "PLASM_BENCH_ADAPTER_SHA256"):
                controls.verify_adapter(adapter, llama, "0" * 64)
            for old, new in ((revision, "0" * 40), ("GGML_VULKAN:BOOL=ON", "GGML_VULKAN:BOOL=OFF")):
                cache.write_text(config.replace(old, new))
                with self.subTest(old=old), self.assertRaises(RuntimeError):
                    controls._check_cache(llama)


if __name__ == "__main__":
    unittest.main()
