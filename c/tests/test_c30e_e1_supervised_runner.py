"""Model-free campaign and accounting controls."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import c30e_e1_supervised_runner as runner
from c30e_e1_execution import PINNED_BINARIES, V2_COUNTS, execution_evidence, parse_d3_line
from c30e_e1_supervised_runner import (
    FIXTURE_GATE, TARGET_GATE, admission_ok, campaign_decision,
    observer_cleanup_problem, rank_margin_ok, resolve_campaign_policy, stop_reason,
)


class Policy(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "Darwin runtime")
    def test_exact_target_interpreter_and_real_wnowait_probe(self):
        bound = runner.target_runtime()
        self.assertEqual(bound["sha256"], runner.PINNED_PYTHON_SHA256)
        self.assertIn("two non-reaping observations", bound["darwin_waitid_wnowait"])
        with patch.object(runner.os, "waitid", None), \
             patch.object(runner.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "waitid/WNOWAIT unavailable"):
                runner.target_runtime()
            spawn.assert_not_called()
        with patch.object(runner.os, "WNOWAIT", None), \
             patch.object(runner.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "waitid/WNOWAIT unavailable"):
                runner.target_runtime()
            spawn.assert_not_called()
        with patch.object(runner.sys, "executable", "/usr/bin/python3"), \
             patch.object(runner.subprocess, "Popen") as spawn:
            with self.assertRaisesRegex(RuntimeError, "interpreter identity"):
                runner.target_runtime()
            spawn.assert_not_called()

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
        identity = {"campaign_id": "campaign", "mode": "control", "directory": "/private/campaign"}
        ledger = {**identity, "aborted": False, "arms": []}
        self.assertIsNone(campaign_decision(ledger, identity, "a", "/private/evidence/a"))
        for state in ("invalid", "device_error", "started", "interrupted", "unknown"):
            ledger["arms"] = [{"run_id": "a", "evidence_dir": "/private/evidence/a", "status": state}]
            self.assertIn("unresolved or failed",
                          campaign_decision(ledger, identity, "b", "/private/evidence/b"))
        ledger["aborted"] = True
        self.assertIn("aborted", campaign_decision(ledger, identity, "b", "/private/evidence/b"))

    def test_uncertain_cleanup_cannot_advance_campaign(self):
        identity = {"campaign_id": "campaign", "mode": "control", "directory": "/private/campaign"}
        for state in ("started", "invalid"):
            ledger = {**identity, "aborted": state == "invalid",
                      "abort_reason": "owned group cleanup unverified",
                      "arms": [{"run_id": "a", "evidence_dir": "/private/evidence/a",
                                "status": state, "problems": ["owned group cleanup unverified"]}]}
            self.assertIsNotNone(campaign_decision(ledger, identity, "b", "/private/evidence/b"))


class CampaignControls(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.campaign = self.root / "campaign"
        self.campaign.mkdir(mode=0o700)
        self.ledger, self.lock = runner.campaign_files(self.campaign)
        self.spec = self.root / "spec.json"
        self.output = self.root / "arm-a"

    def run_cli(self, run_id="a", campaign_id="control"):
        self.spec.write_text(json.dumps({"run_id": run_id, "campaign_id": campaign_id}))
        argv = ["runner", "--spec", str(self.spec), "--campaign", str(self.campaign),
                "--evidence-dir", str(self.root / f"arm-{run_id}"), "--mode", "control"]
        stderr = io.StringIO()
        with patch.object(sys, "argv", argv), contextlib.redirect_stderr(stderr):
            return runner.main(), stderr.getvalue()

    def test_campaign_dependency_requires_settled_prior_arms(self):
        identity = {"campaign_id": "control", "mode": "control",
                    "directory": str(self.campaign)}
        dependency = {"requires_all": ["cpu-prefill64-r1", "metal-prefill64-r1"]}
        verdict = "a" * 64

        def arm(run_id, status="valid"):
            return {"run_id": run_id, "evidence_dir": str(self.root / run_id),
                    "arm": "metal", "status": status, "problems": [],
                    "verdict_sha256": verdict}

        base = {**identity, "aborted": False, "arms": [arm(x) for x in dependency["requires_all"]]}
        out = self.root / "arm-end192"
        self.assertIsNone(runner.campaign_decision(base, identity, "metal-end192-r1", out,
                                                   dependency))
        for label, ledger in (
            ("missing", {**base, "arms": base["arms"][:1]}),
            ("unresolved", {**base, "arms": [arm(base["arms"][0]["run_id"]),
                                             arm(base["arms"][1]["run_id"], "started")]}),
            ("no verdict", {**base, "arms": [dict(arm(x), verdict_sha256=None)
                                             for x in dependency["requires_all"]]}),
            ("malformed", {**base, "arms": [], "aborted": True}),
        ):
            with self.subTest(label=label):
                self.assertIsNotNone(runner.campaign_decision(
                    ledger, identity, "metal-end192-r1", out, dependency))
        self.assertIsNotNone(runner.campaign_decision(
            base, identity, "metal-end192-r1", out, {"requires_all": ["metal-end192-r1"]}))

    def test_campaign_policy_is_frozen_across_arms(self):
        class Pressure:
            available = True
            state = "normal"

        ledger, persisted = {}, []

        def host():
            return {"free": 35, "swap": 4000, "pressure_level": 1}

        gate, decision = resolve_campaign_policy(ledger, "target", host, Pressure(),
                                                 lambda: persisted.append(True))
        self.assertEqual(gate["name"], "relaxed-darwin-experimental-20261209")
        self.assertEqual(len(persisted), 1)
        # A later arm that would pass strict must not switch campaign policy.
        again, reused = resolve_campaign_policy(
            ledger, "target", lambda: {"free": 90, "swap": 0}, Pressure(),
            lambda: persisted.append(True))
        self.assertEqual(again, gate)
        self.assertTrue(reused["campaign_frozen"])
        self.assertEqual(len(persisted), 1)
        bad, decision = resolve_campaign_policy(
            {"resource_policy": {"gate": "broken"}}, "target", host, Pressure(),
            lambda: None)
        self.assertIsNone(bad)
        self.assertIn("malformed", decision["reason"])

    def test_observer_cleanup_must_be_verified(self):
        self.assertIsNone(observer_cleanup_problem(
            {"observer_cleanup": {"cleanup_verified": True, "closed": True,
                                  "cancel_observed": True,
                                  "callback_lifetime_verified": True}}))
        self.assertIn("observer", observer_cleanup_problem(
            {"observer_cleanup": {"cleanup_verified": False}}))
        self.assertIn("observer", observer_cleanup_problem(
            {"observer_cleanup": {"cancel_observed": True}}))
        self.assertIn("observer", observer_cleanup_problem({}))

    def test_lock_precedes_ledger_and_contender_does_not_write(self):
        self.ledger.write_text("unreadable ledger")
        with runner.campaign_lock(self.lock, "owner"):
            code, message = self.run_cli()
            self.assertEqual(code, 2)
            self.assertIn("campaign lock exists", message)
            self.assertEqual(set(self.campaign.iterdir()), {self.ledger, self.lock})
        self.assertEqual(self.ledger.read_text(), "unreadable ledger")
        code, message = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("FAILED CLOSED", message)
        self.assertTrue(self.lock.exists())

    def test_ledger_identity_mismatch_refuses_before_spec_validation(self):
        identity = {"campaign_id": "control", "mode": "control", "directory": str(self.campaign)}
        for key in identity:
            runner.save(self.ledger, {**identity, key: "different", "aborted": False, "arms": []})
            with patch.object(runner, "validate_spec") as validate_spec:
                code, message = self.run_cli()
            self.assertEqual(code, 2)
            self.assertIn("identity mismatch", message)
            validate_spec.assert_not_called()

    def test_target_cannot_repoint_campaign_to_a_fresh_directory(self):
        self.spec.write_text(json.dumps({"run_id": "a", "campaign_id": "proposed",
                                         "campaign_dir": str(self.campaign)}))
        other_dir = self.root / "alternate"
        argv = ["runner", "--spec", str(self.spec), "--campaign", str(other_dir),
                "--evidence-dir", str(self.output), "--mode", "target", "--target-authorized"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as exc:
                runner.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("directory bound in the target spec", err.getvalue())
        self.assertFalse(other_dir.exists())

    def test_unexpected_exception_leaves_lock_and_durable_started_arm(self):
        with patch.object(runner, "validate_spec", return_value=({"arm": "cpu"}, [])), \
             patch.object(runner, "host", side_effect=RuntimeError("injected interruption")):
            code, message = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("injected interruption", message)
        self.assertTrue((self.output / "interrupted.json").is_file())
        self.assertEqual(self.run_cli("b")[0], 2)
        self.lock.unlink()  # Simulate an operator clearing just the lock.
        code, message = self.run_cli("b")
        self.assertEqual(code, 2)
        self.assertIn("unresolved", message)

    def test_failed_atomic_verdict_preserves_started_record(self):
        runner.save(self.ledger, {"arms": [{"status": "started"}]})
        with patch.object(runner.os, "replace", side_effect=OSError("injected write failure")):
            with self.assertRaises(OSError), runner.campaign_lock(self.lock, "owner"):
                runner.save(self.ledger, {"arms": [{"status": "valid"}]})
        self.assertEqual(json.loads(self.ledger.read_text())["arms"], [{"status": "started"}])
        self.assertTrue(self.lock.exists())
        self.assertEqual(set(self.campaign.iterdir()), {self.ledger, self.lock})


class D3Controls(unittest.TestCase):
    def test_path_specific_record_accepts_reconciled_gathered_multi(self):
        line = ("[qwen36 c30e-e1-d3] phase=prefill layer=4 expert=17 rows=2 "
                "matrices=2 inner=512 commands=1 dispatches=2 submitted_units=2048 "
                "completed_units=2048 published_units=2048 consumed_units=2048 cpu_fallback_units=0")
        result = parse_d3_line(line)
        self.assertEqual(result["commands"], 1)
        self.assertEqual(result["dispatches"], 2)
        self.assertEqual(result["consumed_units"], 2048)

    def test_path_specific_record_rejects_invalid_or_unreconciled_evidence(self):
        base = ("[qwen36 c30e-e1-d3] phase=prefill layer=4 expert=17 rows=2 "
                "matrices=2 inner=512 commands=1 dispatches=2 submitted_units=2048 "
                "completed_units=2048 published_units=2048 consumed_units=2048 cpu_fallback_units=0")
        mutations = (
            base.replace("commands=1", "commands=0"),
            base.replace("dispatches=2", "dispatches=1"),
            base.replace("consumed_units=2048", "consumed_units=1024"),
            base.replace("cpu_fallback_units=0", "cpu_fallback_units=1"),
            base.replace("phase=prefill", "phase=decode"),
            base.replace("layer=4", "layer=40"),
            base.replace("expert=17", "expert=256"),
            base.replace("rows=2", "rows=1"),
            base + " extra=1",
        )
        for line in mutations:
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    parse_d3_line(line)


class AccountingControls(unittest.TestCase):
    # Parser controls only. No target CLI accepts these files as evidence.
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "arm.log"
        self.markers = ["loading", "registration", "registered", "prefill",
                        "prefill_complete", "decode", "teardown"]
        self.monitor = {"cleanup": {"pid": 123, "launched": True, "signals": [], "signal_errors": [],
                                    "children_before_cleanup": [], "live_children_after_signals": []},
                        "exit": 0, "stop": None, "engine_phases": self.markers}
        self.core = {"mode": "target", "arm": "metal",
                     "prefix": {"positions": 38, "prompt_positions": 8}}
        self.binding = {"binary_sha256": PINNED_BINARIES["metal"], "capture_sha256": "capture"}
        phase = dict.fromkeys(V2_COUNTS, 0)
        phase.update(SUBMITTED=4, COMPLETED=4, PUBLISHED=4, CONSUMED=4,
                     CPU_DONE=2, CPU_DIRECT=2, COMMANDS=1)
        terminal = "/".join(f"{k}:{v}" for k, v in phase.items())
        marks = [f"C30E_MEM {i + 1} 123 {name} -" for i, name in enumerate(self.markers)]
        self.text = "\n".join([
            *marks[:3], "[qwen36] KV cache: float16, 0.02 GiB at 1024 positions",
            *marks[3:-1],
            "[qwen36 iq2] requested=1 backend_initialized=1 registration_state=1 "
            "eligible_matrices=4 confirmed_dispatched_completed_host_matrices=4 "
            "eligible_cpu_fallback_completed_matrices=0 pending_cpu=0 discarded_completed_gpu_row_dots=0",
            "[qwen36 c30e-e1-iq2] operations=4 invalid=0 registration_state=1 "
            "registration_intervals=2 registration_failed=0 registration_bytes=16384 "
            "prefill=GPU:4/CPU:2/DISCARDED_GPU:0 decode=GPU:4/CPU:2/DISCARDED_GPU:0 "
            "units=output_row_dot_products",
            "[qwen36 c30e-e1-iq2-v2] operations=4 invalid=0 pending=0 pending_published=0 "
            "pending_consumer_unknown=0 coverage=bound_qwen_iq2_operations units=output_row_dot_products "
            f"prefill={terminal} decode={terminal}", marks[-1],
            "[qwen36] IQ2 expert path: attempts=4 gpu=2 type-ineligible=1",
            "TF-NLL: 1.0 nats/token over 30 tokens | ppl = 2.7",
        ]) + "\n"

    def parse(self, text=None):
        self.log.write_text(self.text if text is None else text)
        return execution_evidence(self.log, self.monitor, self.core, self.binding)

    def test_accounting_conservation_and_process_binding(self):
        result = self.parse()
        self.assertTrue(result["qualified"], result["problems"])
        for before, after in [
            ("123 prefill ", "456 prefill "), ("123 decode ", "123 verify "),
            ("positions", "positions\n[qpack] projections: metal=1"),
            ("CONSUMED:4", "CONSUMED:0"), ("COMPLETED:4", "COMPLETED:5"),
            ("CPU_DIRECT:2", "CPU_DIRECT:1"), ("pending=0 ", "pending=1 "),
            ("UNKNOWN:0/", "UNKNOWN:1/"), ("gpu=2", "gpu=0"),
            ("gpu=2", "gpu=2 dispatch-failed=1"),
        ]:
            with self.subTest(after=after):
                self.assertFalse(self.parse(self.text.replace(before, after))["qualified"])

    def test_path_specific_d3_evidence_binding(self):
        # Both Metal workload groups begin with S=64 gathered prefill.
        line = ("[qwen36 c30e-e1-d3] phase=prefill layer=0 expert=0 rows=2 "
                "matrices=2 inner=1 commands=1 dispatches=2 submitted_units=4 "
                "completed_units=4 published_units=4 consumed_units=4 cpu_fallback_units=0")
        def insert_before(marker):
            return self.text.replace(marker, line + "\n" + marker)

        text = insert_before("C30E_MEM 5 123 prefill_complete -")
        after_prefill = text.replace(line + "\nC30E_MEM 5 123 prefill_complete -",
                                     "C30E_MEM 5 123 prefill_complete -\n" + line)
        during_decode = text.replace(line + "\nC30E_MEM 5 123 prefill_complete -",
                                     "C30E_MEM 5 123 prefill_complete -\n")
        during_decode = during_decode.replace("C30E_MEM 6 123 decode -",
                                              "C30E_MEM 6 123 decode -\n" + line)
        for shape in ({"end": 64, "rows": 64}, {"end": 192, "rows": 1}):
            with self.subTest(shape=shape):
                self.core["shape"] = shape
                result = self.parse(text)
                self.assertTrue(result["qualified"], result["problems"])
                self.assertEqual(result["gathered_d3"]["total_consumed_units"], 4)
                for label, bad in (
                    ("missing", self.text),
                    ("duplicate", text.replace(line + "\n", line + "\n" + line + "\n")),
                    ("inconsistent", text.replace("consumed_units=4", "consumed_units=2")),
                    ("before_prefill", insert_before("C30E_MEM 4 123 prefill -")),
                    ("after_prefill_complete", after_prefill),
                    ("during_decode", during_decode),
                ):
                    with self.subTest(label=label):
                        verdict = self.parse(bad)
                        self.assertFalse(verdict["qualified"], verdict["problems"])

    def test_incomplete_phase_markers_fail_closed_without_exception(self):
        line = ("[qwen36 c30e-e1-d3] phase=prefill layer=0 expert=0 rows=2 "
                "matrices=2 inner=1 commands=1 dispatches=2 submitted_units=4 "
                "completed_units=4 published_units=4 consumed_units=4 cpu_fallback_units=0")
        text = self.text.replace("C30E_MEM 7 123 teardown -\n", "")
        text = text.replace("C30E_MEM 5 123 prefill_complete -",
                            line + "\nC30E_MEM 5 123 prefill_complete -")
        verdict = self.parse(text)
        self.assertFalse(verdict["qualified"])
        self.assertTrue(any("phase markers" in p for p in verdict["problems"]))
        self.assertTrue(any("interval unavailable" in p for p in verdict["problems"]))

    def test_device_errors_and_synthetic_declarations(self):
        for text in (
            self.text + "[metal] IQ2_XXS GEMV failed: command buffer error\n",
            self.text.replace("/ERROR:0/", "/ERROR:1/"),
        ):
            result = self.parse(text)
            self.assertTrue(result["device_errors"])
            self.assertFalse(result["qualified"])
        self.assertFalse(self.parse('{"qualified": true, "consumed": 4}')["qualified"])
        self.binding["binary_sha256"] = "fixture"
        self.assertFalse(self.parse()["qualified"])

    def test_cpu_only_build_uses_its_actual_report_shape(self):
        self.core["arm"] = "cpu"
        self.binding["binary_sha256"] = PINNED_BINARIES["cpu"]
        self.monitor["engine_phases"] = [m for m in self.markers if not m.startswith("regist")]
        text = "\n".join(line for line in self.text.splitlines()
                         if not any(word in line for word in (
                             "registration", "registered", "iq2-v2", "IQ2 expert path:")))
        text += ("\n[qwen36 iq2] requested=0 backend=unavailable in this build\n"
                 "[qwen36 c30e-e1-iq2] operations=0 invalid=0 units=output_row_dot_products\n")
        text = text.replace("C30E_MEM 7 123 teardown -\n", "") + "C30E_MEM 7 123 teardown -\n"
        result = self.parse(text)
        self.assertTrue(result["qualified"], result["problems"])


if __name__ == "__main__":
    unittest.main()
