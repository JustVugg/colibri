"""Benchmark guardrails, without a model, a Mac, or a running engine."""
from io import BytesIO
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_metal_experts as bench


class MetalBenchmarkTests(unittest.TestCase):
    def test_streamed_checkpoint_keeps_eight_gib_free(self):
        with patch.object(bench, "memory_available", return_value=32*bench.GIB), \
                patch.object(bench.subprocess, "check_output", return_value="1"):
            with self.assertRaisesRegex(RuntimeError, "Skipping inference"):
                bench.check_memory(0, 24, working_set=25)
            # A working-set override cannot shrink the default pool estimate.
            with self.assertRaisesRegex(RuntimeError, "Skipping inference"):
                bench.check_memory(20, 24, working_set=1)

    def test_wait_for_previous_process_to_release_ram(self):
        with patch.object(bench, "memory_available", side_effect=[24*bench.GIB, 39*bench.GIB]), \
                patch.object(bench.subprocess, "check_output", side_effect=["1", "1"]), \
                patch.object(bench.time, "sleep") as pause:
            bench.check_memory(0, 256, working_set=26, retries=1)
            pause.assert_called_once_with(2)

    def test_recheck_never_waives_memory_floor_or_pressure(self):
        for readings, count in ((["1", "1"], 1), (["2"], 0), (["1", "2"], 1)):
            with patch.object(bench, "memory_available", return_value=24*bench.GIB), \
                    patch.object(bench.subprocess, "check_output", side_effect=readings), \
                    patch.object(bench.time, "sleep") as pause:
                with self.assertRaisesRegex(RuntimeError, "Skipping inference"):
                    bench.check_memory(0, 256, working_set=26, retries=1)
                self.assertEqual(pause.call_count, count)

    def test_dedicated_build_comparison_keeps_the_chain_off(self):
        args = SimpleNamespace(model=Path("."), reference=Path("saved"), engine=Path("new"),
                               threads=1, slots=16, gb=1.5, out=Path("."), family="qwen38",
                               dedicated=True, compare_builds=True)
        with patch.object(bench, "check_memory") as guard, \
                patch.object(bench, "ServeEngine", side_effect=RuntimeError("stop")) as launch:
            for mode in ("reference", "trial"):
                with self.assertRaisesRegex(RuntimeError, "stop"):
                    bench.run(args, mode, 1, [])
                env = launch.call_args.args[2]
                self.assertEqual(env["COLI_VULKAN"], "0")
                self.assertEqual(env["Q38_METAL_DEC"], "1")
                self.assertNotIn("COLI_METAL_PROGRESSIVE", env)
            self.assertEqual(guard.call_count, 2)
            self.assertEqual(launch.call_args_list[0].args[1:], launch.call_args_list[1].args[1:])

    def test_memory_checked_before_each_launch(self):
        args = SimpleNamespace(model=Path("."), reference=Path("saved"), engine=Path("new"),
                               threads=1, slots=16, gb=1.5, out=Path("."))
        with patch.object(bench, "ServeEngine") as launch, \
                patch.object(bench, "memory_available", side_effect=[None, 9*bench.GIB, 40*bench.GIB]), \
                patch.object(bench.subprocess, "check_output", side_effect=["1", "1", "2"]):
            for mode in ("reference", "control", "combined"):
                with self.assertRaisesRegex(RuntimeError, "Skipping inference"):
                    bench.run(args, mode, 1, [])
            launch.assert_not_called()

    def test_equal_bytes_do_not_hide_token_differences(self):
        reference = [dict(ids=[7, 8], pieces=["20", "61"])]
        for ids, pieces in (([7, 9], ["20", "61"]), ([7, 8], ["20", "62"]),
                            ([7], ["20"]), ([7, 8, 9], ["20", "61", "62"])):
            self.assertTrue(bench.compare([dict(ids=ids, pieces=pieces)], reference))
        self.assertFalse(bench.compare(reference, reference))

    def test_qwen_trailing_utf8_frame_is_not_an_extra_token(self):
        data = (b"DATA 0 1 0 1 42 0\na\nDATA 0 0 0 1 17 0\n\n"
                b"DATA 0 3\n\xef\xbf\xbd\nDONE 0 2\nPROF 0 5 2\n")
        proc = SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(data))
        response = bench.query(proc, 0, "text", 2)
        self.assertEqual(response["ids"], [42, 17])
        self.assertEqual(response["pieces"], ["61", "efbfbd"])
        self.assertTrue(bench.compare([response], []))

    def test_missing_wait_counter_is_distinct_from_zero(self):
        self.assertIsNone(bench.counters("old engine")["waits"])
        self.assertEqual(bench.counters("chain: 0 waits")["waits"], 0)

    def test_final_cumulative_counters(self):
        stats = bench.counters("""
[VK] olmoe chain: 5 waits
[Metal] adaptive: 124 borrowed, 62 returned, 53 hits
[Metal] progressive: 21 decode layers, 40 reads
[VK] tier olmoe turn: disk loads 102 | deferred: 44 joins | progressive: 6 early submits, 24 loads with outstanding batches
[VK] olmoe chain: 54 waits""")
        self.assertEqual(stats, dict(waits=54, loads=102, deferred=44, overlapped=24,
                                     async_reads=40, borrowed_hits=53))


if __name__ == "__main__":
    unittest.main()
