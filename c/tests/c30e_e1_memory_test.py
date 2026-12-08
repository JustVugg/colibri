"""Positive/negative observer controls using only small owned processes."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from c30e_e1_memory import DarwinMemory, run_monitored
from c30e_e1_observation_profile import CPU, FIXED, INFRA


@unittest.skipUnless(sys.platform == "darwin", "Darwin native observations")
class MemoryObserverTest(unittest.TestCase):
    def run_case(self, program, **options):
        with tempfile.TemporaryDirectory(prefix="c30e-memory-") as tmp:
            root = Path(tmp)
            # Exact non-inherited CPU target profile, with only capture-path
            # placeholders redirected to this model-free private fixture.
            env = {**INFRA, **FIXED, **CPU,
                   "SNAP": "/Users/creemac/.lmstudio/models/unsloth/"
                           "Qwen3.6-35B-A3B-MTP-GGUF/"
                           "Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri",
                   "C30E_QUAL_CAPTURE": str(root / "unused-capture"),
                   "C30E_QUAL_END": "8", "C30E_MEMORY_PHASES": "1"}
            result = run_monitored([sys.executable, "-c", program], env=env,
                                   log=root / "fixture.log", observations=root / "memory.jsonl",
                                   arm="fixture", interval=0.5, admission_swap=3400,
                                   swap_growth=256, **options)
            return result, [json.loads(line) for line in (root / "memory.jsonl").read_text().splitlines()]

    def test_phase_process_samples_and_recovery(self):
        program = """
import os, subprocess, time
child = subprocess.Popen(['/bin/sleep', '1'])
print(f'C30E_MEM {time.clock_gettime_ns(time.CLOCK_MONOTONIC)} {os.getpid()} prefill 4096', flush=True)
child.wait()
"""
        result, records = self.run_case(program, timeout=4, fast_loading=True)
        self.assertIsNone(result["stop"])
        self.assertEqual(result["exit"], 0)
        self.assertEqual(result["peaks"]["metal_allocated_boundary_bytes"], 4096)
        self.assertEqual(result["cleanup"]["live_children_after_signals"], [])
        prefill = [r for r in records if r["kind"] == "sample" and r["phase"] == "prefill"]
        self.assertTrue(any(len(r["processes"]) == 2 and
                            all(p["start_abstime"] and p["rss_bytes"] and
                                p["physical_footprint_bytes"] for p in r["processes"]) for r in prefill))
        self.assertEqual(sum(r["kind"] == "sample" and r["phase"] == "recovery"
                             for r in records), 3)
        self.assertEqual(sorted(r["monotonic_ns"] for r in records),
                         [r["monotonic_ns"] for r in records])

    def test_missing_runtime_measurement_stops_child_group(self):
        native = DarwinMemory()
        self.addCleanup(native.close)
        calls = 0

        def host():
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError("injected native swap read failure")
            return native.host()

        result, records = self.run_case(
            "import subprocess, time; subprocess.Popen(['/bin/sleep', '5']); time.sleep(5)",
            timeout=4, host=host)
        self.assertIn("injected native swap read failure", result["stop"])
        self.assertIn("SIGTERM", result["cleanup"]["signals"])
        self.assertTrue(result["cleanup"]["children_before_cleanup"])
        self.assertEqual(result["cleanup"]["live_children_after_signals"], [])
        self.assertTrue(any(r["kind"] == "measurement_error" for r in records))
        self.assertEqual(sum(r["kind"] == "sample" and r["phase"] == "recovery"
                             for r in records), 3)

    def test_missing_baseline_launches_nothing(self):
        result, _ = self.run_case("raise RuntimeError('must not launch')", timeout=4,
                                  host=lambda: {"free": 90, "swap": None})
        self.assertIn("baseline failed", result["stop"])
        self.assertFalse(result["cleanup"]["launched"])

    def test_missing_waitid_refuses_before_any_child(self):
        with tempfile.TemporaryDirectory(prefix="c30e-memory-refusal-") as tmp:
            root = Path(tmp)
            marker = root / "child-launched"
            with patch("c30e_e1_memory.os.waitid", None):
                with self.assertRaisesRegex(RuntimeError, "refused before launch"):
                    run_monitored([sys.executable, "-c",
                                   f"from pathlib import Path; Path({str(marker)!r}).touch()"],
                                  env=os.environ, log=root / "log",
                                  observations=root / "observations",
                                  arm="fixture", timeout=3)
            self.assertFalse(marker.exists())

    def test_resource_limit_and_timeout_contain_owned_group(self):
        native = DarwinMemory()
        self.addCleanup(native.close)
        calls = 0

        def low_free():
            nonlocal calls
            calls += 1
            reading = native.host()
            if calls >= 3:
                reading["free"] = 19
            return reading

        program = "import subprocess,time; subprocess.Popen(['/bin/sleep','8']); time.sleep(8)"
        limited, _ = self.run_case(program, timeout=4, host=low_free)
        self.assertIn("free<20%", limited["stop"])
        self.assertEqual(limited["cleanup"]["live_children_after_signals"], [])
        self.assertTrue(limited["cleanup"]["signals"])
        calls = 0

        def high_swap():
            nonlocal calls
            calls += 1
            reading = native.host()
            if calls >= 3:
                reading["swap"] = 2901
            return reading

        swapped, _ = self.run_case(program, timeout=4, host=high_swap, swap_limit=2900)
        self.assertIn("swap>2900", swapped["stop"])
        self.assertEqual(swapped["cleanup"]["live_children_after_signals"], [])
        self.assertTrue(swapped["cleanup"]["signals"])
        timed, _ = self.run_case(program, timeout=0.35)
        self.assertIn("timeout", timed["stop"])
        self.assertEqual(timed["cleanup"]["live_children_after_signals"], [])
        self.assertTrue(timed["cleanup"]["signals"])

    def test_unexpected_post_spawn_exception_and_broken_waitid_contained(self):
        program = "import subprocess,time; subprocess.Popen(['/bin/sleep','8']); time.sleep(8)"
        native = DarwinMemory()
        self.addCleanup(native.close)
        calls = 0

        def unexpected():
            nonlocal calls
            calls += 1
            if calls >= 3:
                raise RuntimeError("injected unexpected sampler exception")
            return native.host()

        result, _ = self.run_case(program, timeout=4, host=unexpected)
        self.assertIn("RuntimeError: injected unexpected sampler exception", result["stop"])
        self.assertEqual(result["cleanup"]["live_children_after_signals"], [])
        self.assertTrue(result["cleanup"]["signals"])

        with patch("c30e_e1_memory.os.waitid", side_effect=RuntimeError("waitid broke after spawn")):
            broken, _ = self.run_case(program, timeout=4)
        self.assertIn("waitid broke after spawn", broken["stop"])
        self.assertEqual(broken["cleanup"]["live_children_after_signals"], [])
        self.assertTrue(broken["cleanup"]["signals"])
