"""Small isolated roundtrip and fail-closed controls, no weights or backend."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from c30e_e1_qual_capture import HEADER, STORAGE_RESERVE, expected_size, preflight, validate


class Capture(unittest.TestCase):
    def test_roundtrip_and_refusals(self):
        # This fixture uses only a few bytes; it has no model, Metal or service.
        with tempfile.TemporaryDirectory(prefix="c30e-e1-qual-") as tmp:
            dest = Path(tmp)
            subprocess.run(["clang", "-O0", str(Path(__file__).with_suffix(".c")),
                            "-o", str(dest / "fixture")], check=True, timeout=30)
            env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                   "C30E_QUAL_CAPTURE": str(dest / "capture.bin"),
                   "C30E_QUAL_END": "2"}
            subprocess.run([str(dest / "fixture")], env=env, check=True, timeout=30)
            spec = dict(end=2, layers=2, attention_layers=[1], routed_layers=[0, 1],
                        rows=2, logit_rows=1, topk=2, kv_heads=1, head_dim=2,
                        kv_bytes=2, rec_cells=2, conv_cells=2, vocab=3, experts=4)
            first = validate(dest / "capture.bin", spec)
            self.assertTrue(first["complete"])
            self.assertEqual(first["records"], 18)
            self.assertEqual(first["bytes"], (dest / "capture.bin").stat().st_size)
            self.assertGreater(preflight(dest / "second.bin", spec)["free_bytes"],
                               first["bytes"] + STORAGE_RESERVE)
            with patch("c30e_e1_qual_capture.shutil.disk_usage") as usage:
                usage.return_value.free = first["bytes"] + STORAGE_RESERVE - 1
                with self.assertRaisesRegex(ValueError, "insufficient storage"):
                    preflight(dest / "second.bin", spec)
            # No overwrite, duplicate, truncation, wrong dimensions or stray
            # bytes can be mistaken for a successful checkpoint.
            self.assertNotEqual(subprocess.run([str(dest / "fixture")], env=env,
                                               capture_output=True, timeout=30).returncode, 0)
            for data in ((dest / "capture.bin").read_bytes()[:-1],
                         (dest / "capture.bin").read_bytes() + b"x"):
                (dest / "bad.bin").write_bytes(data)
                with self.assertRaises(ValueError):
                    validate(dest / "bad.bin", spec)
            with self.assertRaises(ValueError):
                validate(dest / "capture.bin", spec | {"vocab": 4})
            raw = (dest / "capture.bin").read_bytes()
            # Change a header to repeat the first route IDs, preserving file
            # length; replacing one record also leaves its original key absent.
            duplicate = bytearray(raw)
            second_header = HEADER.size + 8
            duplicate[second_header:second_header + HEADER.size] = raw[:HEADER.size]
            (dest / "bad.bin").write_bytes(duplicate)
            with self.assertRaisesRegex(ValueError, "duplicate or out-of-order"):
                validate(dest / "bad.bin", spec)
            (dest / "bad.bin").write_bytes(raw[:HEADER.size + 8] + raw[2 * HEADER.size + 16:])
            with self.assertRaises(ValueError):
                validate(dest / "bad.bin", spec)
            # Two independently written, valid files, not a file compared to
            # itself. Alter one finite logit, preserving structure and size.
            env["C30E_QUAL_CAPTURE"] = str(dest / "second.bin")
            subprocess.run([str(dest / "fixture")], env=env, check=True, timeout=30)
            second = dest / "second.bin"
            self.assertEqual(first["file_sha256"], validate(second, spec)["file_sha256"])
            with self.assertRaisesRegex(ValueError, "distinct capture"):
                # CLI rejects same-file comparisons.
                spec_file = dest / "spec.json"
                spec_file.write_text(json.dumps(spec))
                result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] /
                                         "tools/c30e_e1_qual_capture.py"), "--capture",
                                         str(second), "--compare", str(second), "--spec",
                                         str(spec_file)], capture_output=True, text=True)
                if result.returncode:
                    raise ValueError(json.loads(result.stdout)["error"])
            changed = bytearray(second.read_bytes())
            changed[-HEADER.size - 4] ^= 1  # final logit's finite low mantissa bit
            second.write_bytes(changed)
            self.assertNotEqual(first["file_sha256"], validate(second, spec)["file_sha256"])
            result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] /
                                     "tools/c30e_e1_qual_capture.py"), "--capture",
                                     str(dest / "capture.bin"), "--compare", str(second),
                                     "--spec", str(spec_file)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("repeatability mismatch", result.stdout)


if __name__ == "__main__":
    unittest.main()
