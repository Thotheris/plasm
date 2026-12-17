"""Model-free N8 comparisons using the original six tokenized prompts."""

import random
import sys
import unittest
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_panel
from bench_stats import summarize

PREFIX = (151644, 872, 198, 7985, 264, 11682, 220, 20, 15, 15, 37328, 16148, 315)
TOPICS = (
    (279, 3015, 10775),
    (1246, 72861, 975),
    (7249, 73667),
    (279, 34430, 315, 279, 17788),
    (1246, 16002, 37168),
    (279, 3840, 315, 18484),
)
SUFFIX = (369, 264, 22208, 5458, 13, 5443, 14175, 10295, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271)
NATIVE_MS = (1, 2, 4, 5, 8, 10)
LLAMA_MS = (2, 5, 1, 8, 10, 20)
POWER = {"governor": "performance", "profile": "performance"}


def campaign():
    samples = bench_panel.prior()["measurements"]["vulkan-plasm"]["results"]["samples"]
    rows = []
    for i, old in enumerate(samples):
        engines = ("llama", "native", "plasm")
        for engine in reversed(engines) if i % 2 else engines:
            ms = {"native": NATIVE_MS[i], "llama": LLAMA_MS[i], "plasm": 2 * NATIVE_MS[i]}[engine]
            step = ms * 1_000_000
            times = {
                "load": 100 * step,
                "pp": 512 * step,
                "tg": 128 * step,
                "ttft": 5 * step,
                "first_step": step,
                "greedy": 4 * step,
                "decode": 128 * step,
            }
            result = {
                "engine": engine,
                "index": i,
                "prompt_ids": [*PREFIX, *TOPICS[i], *SUFFIX],
                "input_hash": old["input_hash"],
                "pp_id": old["pp_id"],
                "tg_id": old["tg_id"],
                "short_ids": old["generated"].copy(),
                "generated": list(range(129)),
                "timings_ns": times,
            }
            if engine == "native":
                result["wall_ns"] = {key: 2 * value for key, value in times.items()}
                result["profile"] = {
                    "submit_ns": 100,
                    "wait_ns": 200,
                    "record_ns": 50,
                    "upload_ns": 500,
                    "readback_ns": 30,
                    "tickets_ns": [100] + [0] * 481,
                }
            telemetry = {
                "rss_bytes": 1 << 30,
                "vram_bytes": 1 << 30,
                "board_vram_bytes": 2 << 30,
                "gtt_bytes": 1 << 20,
                "board_gtt_bytes": 2 << 20,
                "min_available_bytes": 4 << 30,
                "power_start": POWER,
                "power_end": POWER,
                "samples": 10,
                "active_samples": 8,
                "low_duty": False,
                "cpu_busy_pct": 10,
                "idle_pct": 5,
                "busy_pct": 90,
                "sclk_hz": 2_000_000_000,
                "mclk_hz": 10**9,
            }
            rows.append({"result": result, "telemetry": telemetry})
    return rows


class PairedStatistics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = campaign()
        tickets = rows[1]["result"]["profile"]["tickets_ns"]
        tickets[1] = 5
        tickets[6:11] = [20, 21, 24, 31, 42]
        tickets[480:] = [75, 90]
        # The changed run is central to the median; dropping it changes the estimate.
        native = rows[7]["result"]
        native["generated"][0] = 301
        native["generated"][128] = 302
        cls.old_pp = native["pp_id"]
        native["pp_id"] ^= 1
        cls.report = summarize(rows)

    def test_paired_speedups(self):
        report = self.report
        self.assertEqual(report["medians"]["native"]["decode_ts"], 225)
        self.assertEqual(report["medians"]["native_wall"]["decode_ts"], 112.5)
        speed = report["speedup"]["native"]
        self.assertEqual(speed["llama"]["decode_ts"]["ratio"], 225 / 162.5)
        self.assertEqual(speed["llama"]["first_step_ms"]["ratio"], 6.5 / 4.5)
        for metric in ("decode_ts", "ttft_ms"):
            self.assertEqual(speed["plasm"][metric]["ci95"], [2, 2])
            self.assertEqual(report["speedup"]["native_wall"]["plasm"][metric]["ratio"], 1)

        # Direct paired resampling, independent of compressed draw weights.
        rng = random.Random(1030)
        rates, latency = [], []
        pairs = list(zip(NATIVE_MS, LLAMA_MS))
        for _ in range(20_000):
            native, llama = zip(*rng.choices(pairs, k=6))
            rates.append(median(1000 / n for n in native) / median(1000 / n for n in llama))
            latency.append(median(llama) / median(native))
        for metric, draws in (("decode_ts", rates), ("first_step_ms", latency)):
            draws.sort()
            self.assertEqual(speed["llama"][metric]["ci95"], [draws[499], draws[19499]])

    def test_disagreements_include_first_and_last_prediction(self):
        differences = self.report["differences"]
        for ref in ("llama", "plasm", "prior"):
            self.assertIn(
                {
                    "index": 2,
                    "engine": "native",
                    "reference": ref,
                    "field": "pp_id",
                    "position": None,
                    "actual": self.old_pp ^ 1,
                    "expected": self.old_pp,
                },
                differences,
            )
        for ref in ("llama", "plasm"):
            self.assertEqual(self.report["matched_generated"]["native_vs_" + ref], 772)
            for pos, actual in ((0, 301), (128, 302)):
                self.assertIn(
                    {
                        "index": 2,
                        "engine": "native",
                        "reference": ref,
                        "field": "generated",
                        "position": pos,
                        "actual": actual,
                        "expected": pos,
                    },
                    differences,
                )
        self.assertEqual(self.report["matched_generated"]["plasm_vs_llama"], 774)

    def test_only_adjacent_observations_are_attributed(self):
        sparse, missed = self.report["profile"][:2]
        self.assertEqual((sparse["head_ns"], sparse["gap_ns"], sparse["tail_ns"]), (5, 48, 10))
        self.assertEqual(sparse["missed"], 473)
        self.assertEqual({k: v for k, v in sparse["groups_ns"].items() if v}, {"norm": 8, "rope": 14, "argmax_s1": 15})
        self.assertEqual(sparse["decode"]["other_ns"], 128_000_000 - 350)
        self.assertEqual(sparse["decode"]["wire_ns"], 128_000_000)
        self.assertEqual((missed["head_ns"], missed["gap_ns"], missed["tail_ns"]), (0, 100, 0))
        self.assertEqual(sum(missed["groups_ns"].values()), 0)

    def test_invalid_times(self):
        for field, key, value in (
            ("timings_ns", "pp", 0),
            ("timings_ns", "tg", True),
            ("timings_ns", "greedy", -1),
            ("timings_ns", "load", 1.5),
            ("wall_ns", "decode", 1),
            ("profile", "wait_ns", 128_000_000),
            ("profile", "tickets_ns", [100, 30, 0, 20] + [0] * 478),
        ):
            with self.subTest(field=field, key=key), self.assertRaises(RuntimeError):
                rows = campaign()
                rows[1]["result"][field][key] = value
                summarize(rows)

    def test_incomplete_or_mispaired(self):
        rows = campaign()
        with self.assertRaises(RuntimeError):
            summarize(rows[:-1])
        for a, b in ((0, 1), (3, 5), (1, 4)):
            with self.subTest(a=a, b=b), self.assertRaises(RuntimeError):
                swapped = rows.copy()
                swapped[a], swapped[b] = rows[b], rows[a]
                summarize(swapped)


if __name__ == "__main__":
    unittest.main()
