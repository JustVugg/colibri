#!/usr/bin/env python3
"""Focused, model-free controls for the Darwin observer and resource policy."""
import copy
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "tools"))
import c30e_e1_resource_policy as policy
from c30e_e1_memory import DarwinMemoryPressure, UnavailablePressure


class ObserverControls(unittest.TestCase):
    def test_initial_state_is_a_validated_native_observation(self):
        observer = DarwinMemoryPressure()
        try:
            self.assertTrue(observer.available)
            self.assertFalse(observer.closed)
            self.assertIn(observer.state, ("normal", "warn", "critical"))
            self.assertIn("sysctlbyname", observer._initial_method)
            started = [event for event in observer.drain()
                       if event["kind"] == "observer_start"]
            self.assertEqual(len(started), 1)
            self.assertEqual(started[0]["subscribed"], ["normal", "warn", "critical"])
            self.assertEqual(started[0]["state"], observer._initial_state)
        finally:
            observer.close()

    def test_timestamped_transitions_and_state_priority(self):
        observer = DarwinMemoryPressure()
        try:
            for flags, expected in ((0x02, "warn"), (0x04, "critical"), (0x01, "normal")):
                observer.record_event(flags)
                self.assertEqual(observer.state, expected)
            events = [event for event in observer.drain()
                      if event["kind"] == "pressure_transition"]
            self.assertEqual([event["flags"] for event in events], [0x02, 0x04, 0x01])
            self.assertEqual([event["state"] for event in events],
                             ["warn", "critical", "normal"])
            for event in events:
                self.assertGreater(event["monotonic_ns"], 0)
                self.assertGreater(event["wall_ns"], 0)
        finally:
            observer.close()

    def test_cleanup_is_idempotent_and_spawns_no_process(self):
        observer = DarwinMemoryPressure()
        first = observer.close()
        second = observer.close()
        self.assertTrue(first["closed"] and second["closed"])
        self.assertTrue(first["cancel_observed"])
        self.assertTrue(first["callback_lifetime_verified"])
        self.assertTrue(first["cleanup_verified"])
        self.assertEqual(first["spawned_processes"], [])
        self.assertEqual(observer.state, "unknown")
        self.assertFalse(observer.available)
        stop = [event for event in observer.drain() if event["kind"] == "observer_stop"]
        self.assertEqual(len(stop), 1)

    def test_unavailable_observation_is_never_normal(self):
        unavailable = UnavailablePressure("injected failure")
        self.assertFalse(unavailable.available)
        self.assertEqual(unavailable.state, "unknown")
        self.assertEqual(unavailable.drain(), [])
        self.assertEqual(unavailable.close()["unavailable"], "injected failure")

    def test_native_facility_refuses_non_darwin(self):
        with patch.object(sys, "platform", "linux"), \
             patch("platform.system", return_value="Linux"):
            with self.assertRaises(OSError):
                DarwinMemoryPressure()


class PolicyControls(unittest.TestCase):
    def test_strict_profiles_are_unchanged(self):
        self.assertEqual(policy.STRICT_FIXTURE, {
            "name": "strict-fixture", "admission_free": 40, "admission_swap": 3400,
            "execution_free": 20, "stop_free": 20, "swap_growth": 256, "timeout": 30})
        self.assertEqual(policy.STRICT_TARGET, {
            "name": "strict-target", "admission_free": 40, "admission_swap": 2600,
            "execution_free": 20, "stop_free": 20, "swap_limit": 2900, "timeout": 120})

    def test_relaxed_limits_and_admission_boundaries(self):
        self.assertEqual(policy.relaxed_swap_limit(4320), 4620)
        self.assertEqual(policy.relaxed_swap_limit(1000), 2900)
        self.assertEqual(policy.relaxed_swap_limit(99999), 4620)
        gate = policy.relaxed_profile(2600)
        gate["admission_swap"] = policy.RELAXED_DARWIN["admission_swap"]
        gate["swap_limit"] = policy.relaxed_swap_limit(gate["admission_swap"])
        self.assertTrue(policy.admission_pass({"free": 30, "swap": 4320}, gate, [], "normal"))
        self.assertFalse(policy.admission_pass({"free": 29, "swap": 4320}, gate, [], "normal"))
        self.assertFalse(policy.admission_pass({"free": 35, "swap": 4320.1}, gate, [], "normal"))
        self.assertFalse(policy.admission_pass({"free": 35, "swap": 4000}, gate, [], "unknown"))
        self.assertFalse(policy.admission_pass({"free": 35, "swap": 4000}, gate, [], "warn"))
        self.assertFalse(policy.admission_pass({"free": 35, "swap": 4000}, gate, ["qwen36"],
                                               "normal"))

    def test_stable_and_unstable_pre_admission_swap(self):
        stable_gate = dict(policy.relaxed_profile(), pre_admission_interval_s=0.01)
        readings = iter([
            {"free": 35, "swap": 4310}, {"free": 35, "swap": 4315},
            {"free": 35, "swap": 4312}])
        result = policy.stable_pre_admission(lambda: next(readings),
                                             FakePressure("normal"), stable_gate)
        self.assertTrue(result["ok"] and result["stable"] and result["pressure_ok"])
        self.assertEqual(result["swap_delta_mib"], 5)
        rising = iter([
            {"free": 35, "swap": 4300}, {"free": 35, "swap": 4360},
            {"free": 35, "swap": 4300}])
        result = policy.stable_pre_admission(lambda: next(rising),
                                             FakePressure("normal"), stable_gate)
        self.assertFalse(result["ok"])
        self.assertFalse(result["stable"])
        result = policy.stable_pre_admission(
            lambda: {"free": 35, "swap": 4310}, FakePressure("warn"), stable_gate)
        self.assertFalse(result["pressure_ok"] or result["ok"])

    def test_selection_prefers_strict_and_refuses_unobserved_relaxed(self):
        strict_gate, decision = policy.select("target", lambda: {"free": 81, "swap": 2600},
                                              FakePressure("unknown"))
        self.assertEqual(decision["selected"], "strict-target")
        self.assertEqual(strict_gate["admission_swap"], 2600)
        host = lambda: {"free": 35, "swap": 4000}
        gate, decision = policy.select("target", host, FakePressure("normal"))
        self.assertEqual(decision["selected"], "relaxed-darwin-experimental-20261209")
        self.assertEqual(gate["admission_swap"], 4320)
        self.assertEqual(decision["baseline_swap_mib"], 4000)
        self.assertEqual(gate["swap_limit"], 4300)
        self.assertEqual(decision["execution_swap_limit_mib"], 4300)
        self.assertEqual(decision["swap_limit_basis"], "measured pre-launch baseline")
        self.assertTrue(gate["dynamic_swap_limit"])
        self.assertEqual(gate["swap_growth"], 300)
        self.assertEqual(gate["warn_sustained_ns"], 5_000_000_000)
        for unavailable in (FakePressure("unknown"), UnavailablePressure("missing")):
            gate, decision = policy.select("target", host, unavailable)
            self.assertIsNone(gate)
            self.assertIn("NORMAL", decision["reason"])

    def test_execution_thresholds_pressure_stop_and_recovery(self):
        gate = policy.relaxed_profile(4320)
        gate["admission_swap"] = 4320
        gate["swap_limit"] = 4620
        baseline = {"swap": 4300}
        reason, _ = policy.execution_stop({"free": 20, "swap": 4600}, baseline, gate, "normal")
        self.assertIsNone(reason)
        for values, state, label in (
            ({"free": 19, "swap": 4600}, "normal", "free"),
            ({"free": 30, "swap": 4601}, "normal", "swap"),
            ({"free": 30, "swap": 4600}, "critical", "critical"),
        ):
            reason, _ = policy.execution_stop(values, baseline, gate, state)
            self.assertIsNotNone(reason, label)
        fast = dict(gate, warn_sustained_ns=1000)
        reason, since = policy.execution_stop({"free": 30, "swap": 4300}, baseline,
                                              fast, "warn", now=1000)
        self.assertIsNone(reason)
        self.assertEqual(since, 1000)
        reason, _ = policy.execution_stop({"free": 30, "swap": 4300}, baseline,
                                          fast, "warn", warn_since=1000, now=2001)
        self.assertIn("sustained", reason)
        reason, since = policy.execution_stop({"free": 30, "swap": 4300}, baseline,
                                              fast, "normal", warn_since=1000, now=2001)
        self.assertIsNone(reason)
        self.assertIsNone(since)

    def test_execution_ceiling_uses_measured_baseline_not_admission_max(self):
        gate = policy.relaxed_profile()
        gate["admission_swap"] = 4320
        gate["swap_growth"] = 1000
        baseline = {"swap": 4310}
        verdict = policy.evaluate_execution({"free": 35, "swap": 4610}, baseline, gate,
                                            "normal", now=10, pressure_available=True)
        self.assertIsNone(verdict["reason"])
        self.assertEqual(verdict["swap_limit"], 4610)
        over = policy.evaluate_execution({"free": 35, "swap": 4610.1}, baseline, gate,
                                         "normal", now=10, pressure_available=True)
        self.assertIn("absolute swap", over["reason"])
        self.assertNotEqual(verdict["swap_limit"], 4620)

    def test_unknown_or_unavailable_pressure_is_mandatory_stop(self):
        gate = policy.relaxed_profile(4000)
        values, baseline = {"free": 35, "swap": 4000}, {"swap": 4000}
        for state, available, expected in (
            ("unknown", True, "unavailable or unknown"),
            ("warn", False, "unavailable or unknown"),
            ("normal", False, "unavailable or unknown"),
        ):
            verdict = policy.evaluate_execution(values, baseline, gate, state,
                                                pressure_available=available)
            self.assertIn(expected, verdict["reason"])

    def test_recorded_transitions_outrank_latest_sample(self):
        gate = dict(policy.relaxed_profile(4000), warn_sustained_ns=1000)
        values, baseline = {"free": 35, "swap": 4000}, {"swap": 4000}
        critical_then_normal = [{"state": "critical", "monotonic_ns": 100},
                                {"state": "normal", "monotonic_ns": 200}]
        verdict = policy.evaluate_execution(values, baseline, gate, "normal",
                                            pressure_events=critical_then_normal,
                                            pressure_available=True, now=300)
        self.assertIn("critical", verdict["reason"])
        self.assertTrue(verdict["critical_seen"])
        warn_events = [{"state": "warn", "monotonic_ns": 100},
                       {"state": "normal", "monotonic_ns": 200},
                       {"state": "warn", "monotonic_ns": 300}]
        verdict = policy.evaluate_execution(values, baseline, gate, "warn", now=1200,
                                            pressure_events=warn_events,
                                            pressure_available=True)
        self.assertIsNone(verdict["reason"])
        self.assertEqual(verdict["warn_since"], 300)
        verdict = policy.evaluate_execution(values, baseline, gate, "warn", now=1400,
                                            pressure_events=warn_events,
                                            pressure_available=True)
        self.assertIn("sustained", verdict["reason"])

    def test_pressure_observation_context_closes(self):
        with policy.pressure_observation() as observer:
            self.assertIn(observer.state, ("normal", "warn", "critical", "unknown"))
        self.assertTrue(observer.closed)
        self.assertEqual(observer.close()["spawned_processes"], [])


class FakePressure:
    def __init__(self, state):
        self.available = True
        self.state = state

    def close(self):
        return {"closed": True, "spawned_processes": []}


if __name__ == "__main__":
    unittest.main()
