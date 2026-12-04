"""Positive/negative observer controls using only small owned processes."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from c30e_e1_memory import DarwinMemory, run_monitored


@unittest.skipUnless(sys.platform == "darwin", "Darwin native observations")
class MemoryObserverTest(unittest.TestCase):
    def run_case(self, program, **options):
        with tempfile.TemporaryDirectory(prefix="c30e-memory-") as tmp:
            root = Path(tmp)
            result = run_monitored([sys.executable, "-c", program], env=os.environ,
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
