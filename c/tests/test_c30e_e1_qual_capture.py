"""Small isolated roundtrip and fail-closed controls, no weights or backend."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from c30e_e1_qual_capture import validate

ROOT = Path(__file__).resolve().parents[2]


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
            self.assertEqual(first["payloads"], validate(dest / "capture.bin", spec)["payloads"])


if __name__ == "__main__":
    unittest.main()
