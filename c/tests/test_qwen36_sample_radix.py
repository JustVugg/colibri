"""All startup modes of the shared native rank/RNG oracle (no model/GPU)."""
import os
from pathlib import Path
import subprocess
import unittest


class SharedRadix(unittest.TestCase):
    def test_all_startup_modes(self):
        suffix = ".exe" if os.name == "nt" else ""
        binary = Path(__file__).with_name("test_qwen36_sample_radix" + suffix)
        if not binary.exists():
            message = "Build tests/test_qwen36_sample_radix first (make test-python does this)"
            if os.environ.get("QWEN36_RADIX_REQUIRED") == "1":
                self.fail(message)
            self.skipTest(message)
        for selector in (None, "1", "other"):
            with self.subTest(selector=selector):
                env = dict(os.environ)
                env.pop("COLI_LOGIT_DUMP", None)
                env.pop("DORY_CPU_SAMPLE_RADIX", None)
                if selector is not None:
                    env["DORY_CPU_SAMPLE_RADIX"] = selector
                p = subprocess.run([str(binary), "radix" if selector == "1" else "qsort"],
                                   env=env, capture_output=True, timeout=60)
                self.assertEqual(p.returncode, 0, p.stdout.decode(errors="replace"))
                self.assertIn(b"0 failures", p.stdout)


if __name__ == "__main__":
    unittest.main()
