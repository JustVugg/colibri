"""Bounded real CPU MoE capture with synthetic packed weights and no model load."""
import contextlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from c30e_e1_dump_oracle import compare_prefill, parse_prefill, REPO_C
from c30e_e1_memory import run_monitored


@unittest.skipUnless(sys.platform == "darwin", "Darwin bounded fixture")
class PrefillCaptureTest(unittest.TestCase):
    def test_selection_exclusive_creation_and_oracle(self):
        with tempfile.TemporaryDirectory(prefix="c30e-prefill-") as tmp:
            root = Path(tmp)
            fixture = root / "fixture"
            subprocess.run([
                "clang", "-O1", "-Wno-deprecated-declarations", "-Xpreprocessor", "-fopenmp",
                "-I/opt/homebrew/opt/libomp/include", str(REPO_C / "tests/c30e_e1_prefill_fixture.c"),
                "-Wl,-dead_strip", "-L/opt/homebrew/opt/libomp/lib", "-lomp", "-framework",
                "Accelerate", "-lc++", "-lm", "-o", str(fixture),
            ], check=True, timeout=90)
            capture = root / "prefill"

            def run(name, path, selection, **extra):
                result = run_monitored([str(fixture), str(path), selection],
                                       env={**os.environ, "OMP_NUM_THREADS": "1", **extra},
                                       log=root / f"{name}.log", observations=root / f"{name}.jsonl",
                                       arm=name, timeout=10, admission_swap=3400, swap_growth=256)
                self.assertIsNone(result["stop"], result)
                return result["exit"]

            self.assertEqual(run("positive", capture, "0,0,3,8"), 0)
            c = parse_prefill(capture)
            self.assertEqual(c["selection"], (0, 0, 3, 8))
            batch = c["batches"][1]
            self.assertEqual(batch["rows"], (1, 3, 5, 7))
            self.assertEqual(batch["local_row"], 1)
            self.assertLess(min(batch["q"][1]), 0)
            self.assertTrue(any(batch["gate"][1]))
            self.assertTrue(any(batch["down"][1]))

            data = capture.read_bytes()
            self.assertEqual(run("existing", capture, "0,0,3,8"), 2)
            self.assertEqual(capture.read_bytes(), data)
            repeat = root / "repeat"
            self.assertEqual(run("repeat", repeat, "0,0,3,8", C30E_FIXTURE_REPEAT="1"), 2)
            self.assertEqual(repeat.read_bytes(), data)
            invalid = root / "invalid"
            self.assertEqual(run("invalid", invalid, "0,0,8,8"), 2)
            self.assertFalse(invalid.exists())
            invalid.write_bytes(data[:-8])
            with self.assertRaisesRegex(ValueError, "completion footer"):
                parse_prefill(invalid)

            gguf = root / "synthetic.gguf"
            tensors = []
            payload = bytearray()
            for matrix, m in (("gate", 0), ("up", 1)):
                name = f"blk.0.ffn_{matrix}_exps.weight".encode()
                tensors.append(struct.pack("<Q", len(name)) + name +
                               struct.pack("<I3QIQ", 3, 256, 256, 2, 16, len(payload)))
                for e in range(2):
                    payload.extend((bytes((0, 0x28 + m + e)) + bytes(64)) * 256)
            header = b"GGUF" + struct.pack("<IQQ", 3, 2, 0) + b"".join(tensors)
            gguf.write_bytes(header + bytes(-len(header) % 32) + payload)
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                compare_prefill(c, c, gguf, REPO_C / "ggml_grids.h")
            self.assertEqual(report.getvalue().count("outside indicative FP32 rounding envelope: 0/256"), 16)
            batch["gate"] = tuple(tuple(v + 0.5 for v in r) for r in batch["gate"])
            report = io.StringIO()
            with contextlib.redirect_stdout(report):
                compare_prefill(c, c, gguf, REPO_C / "ggml_grids.h")
            self.assertIn("outside indicative FP32 rounding envelope: 256/256", report.getvalue())
