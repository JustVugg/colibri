"""Pure admission/stop policy controls; no process or model is launched."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from c30e_e1_supervised_runner import FIXTURE_GATE, TARGET_GATE, admission_ok, stop_reason


class Policy(unittest.TestCase):
    def test_fixture_admission_boundaries(self):
        self.assertTrue(admission_ok({"free": 40, "swap": 3400}, FIXTURE_GATE, []))
        self.assertFalse(admission_ok({"free": 39, "swap": 3400}, FIXTURE_GATE, []))
        self.assertFalse(admission_ok({"free": 86, "swap": 3400.1}, FIXTURE_GATE, []))
        self.assertFalse(admission_ok({"free": 86, "swap": 0}, FIXTURE_GATE, ["qwen36"]))
        self.assertFalse(admission_ok({"free": None, "swap": 0}, FIXTURE_GATE, []))

    def test_target_admission_boundaries(self):
        self.assertTrue(admission_ok({"free": 40, "swap": 2600}, TARGET_GATE, []))
        self.assertFalse(admission_ok({"free": 86, "swap": 2600.1}, TARGET_GATE, []))

    def test_stop_boundaries(self):
        base = {"swap": 10}
        self.assertEqual(stop_reason({"free": 86, "swap": 10}, base, FIXTURE_GATE), None)
        self.assertIsNotNone(stop_reason({"free": 19, "swap": 10}, base, FIXTURE_GATE))
        self.assertIn("swap increase", stop_reason({"free": 86, "swap": 266.1}, base, FIXTURE_GATE))
        self.assertIsNone(stop_reason({"free": 86, "swap": 266}, base, FIXTURE_GATE))
        self.assertIn("absolute swap", stop_reason({"free": 86, "swap": 2900.1}, base, TARGET_GATE))
        self.assertIsNone(stop_reason({"free": 86, "swap": 2900}, base, TARGET_GATE))
        self.assertIn("missing", stop_reason({"free": 86, "swap": None}, base, FIXTURE_GATE))
        self.assertIn("missing", stop_reason({"free": 86, "swap": 10}, {}, FIXTURE_GATE))


if __name__ == "__main__":
    unittest.main()
