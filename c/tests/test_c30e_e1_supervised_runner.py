"""Pure admission/stop policy controls; no process or model is launched."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from c30e_e1_supervised_runner import (
    FIXTURE_GATE, TARGET_GATE, admission_ok, campaign_decision,
    effective_execution, rank_margin_ok, sha256, stop_reason,
)
from c30e_e1_observation_profile import (
    FIXED, INFRA, METAL, REQUIRED_CAPABILITIES,
)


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

    def test_rank_margin_uses_two_independent_bounds(self):
        self.assertFalse(rank_margin_ok(0.002, 0.001))
        self.assertTrue(rank_margin_ok(0.0021, 0.001))

    def test_campaign_abort_blocks_every_later_arm(self):
        ledger = {"aborted": False, "arms": []}
        self.assertIsNone(campaign_decision(ledger, "a", "/private/evidence/a"))
        ledger["arms"].append({"run_id": "a", "evidence_dir": "/private/evidence/a",
                               "status": "invalid", "problems": ["exit=1"]})
        self.assertIsNotNone(campaign_decision(ledger, "b", "/private/evidence/b"))
        self.assertIsNotNone(campaign_decision(ledger, "b", "/private/evidence/b"))
        ledger2 = {"aborted": True, "abort_reason": "device error", "failed_arm": "a", "arms": []}
        self.assertIsNotNone(campaign_decision(ledger2, "b", "/private/evidence/b"))

    def test_effective_execution_rejects_silent_fallback_and_device_error(self):
        env = dict(INFRA)
        env.update(FIXED)
        env.update(METAL)
        env["SNAP"] = "/private/var/tmp/control-snapshot"
        binary = Path("/usr/bin/false")
        bsha, ssha = sha256(binary), "0" * 64
        profile = {"arm": "metal", "env": env, "binary": str(binary),
                   "binary_sha256": bsha,
                   "build_features": {"metal": True, "cuda": False, "vulkan": False,
                                      "segment_adapter": False, "edge_adapter": False,
                                      "qpack": True},
                   "retained_capabilities": sorted(REQUIRED_CAPABILITIES),
                   "model_format": "gguf_text_iq2_gate_up_cpu_down",
                   "snapshot": env["SNAP"], "snapshot_sha256": ssha,
                   "qpack_dispatch_prohibited": True}
        base = {"bound_to_binary_and_snapshot": {"binary_sha256": bsha, "snapshot_sha256": ssha,
                                                 "run_id": "r", "capture_sha256": "c"},
                "dispatches": ["iq2_gemv", "iq2_gathered_multi", "cpu_kv"],
                "registration": "mapped_active", "completed": 1, "published": 1,
                "consumed": 1, "completed_published_consumed_iq2": 1,
                "refusals": [], "prohibited_paths": [],
                "device_errors": 0, "silent_fallback": False}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "events.json"
            path.write_text(json.dumps(base))
            qualified, problems, device_error = effective_execution(profile, path, "c", "r")
            self.assertTrue(qualified, problems)
            self.assertFalse(device_error)
            silent = dict(base, silent_fallback=True, consumed=0)
            path.write_text(json.dumps(silent))
            qualified, problems, device_error = effective_execution(profile, path, "c", "r")
            self.assertFalse(qualified)
            self.assertTrue(any("silent" in p or "consumed" in p for p in problems))
            fault = dict(base, device_errors=1)
            path.write_text(json.dumps(fault))
            _, _, device_error = effective_execution(profile, path, "c", "r")
            self.assertTrue(device_error)


if __name__ == "__main__":
    unittest.main()
