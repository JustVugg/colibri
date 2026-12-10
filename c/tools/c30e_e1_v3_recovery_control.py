#!/usr/bin/env python3
"""Model-free V3 recovery controls. Write only in disposable fixture directories."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import c30e_e1_cache_accounting as accounting
import c30e_e1_cache_execution as execution
import c30e_e1_cache_runner as runner


ROOT = Path("/Users/creemac/colibri/c30e-e1-evidence/r2-r3a-phasefix-20261210")
SOURCE = runner.run_id_for("metal", 1)


def read(path):
    return json.loads(path.read_text())


def retained(rid):
    directory = ROOT / "arms" / rid
    verdict = read(directory / "verdict.json")
    log = directory / "arm.log"
    evidence = execution.evidence(
        log, verdict["monitor"], arm=verdict["arm"], kind=verdict["kind"],
        binary_sha256=verdict["execution"]["binary_sha256"],
        captures=verdict["execution"]["capture_sha256"])
    return log.read_text(), evidence


def reconcile(text, evidence, regions=None):
    enabled, parsed = accounting.parse_exec(text)
    return accounting.reconcile(
        evidence["kind"], enabled, parsed if regions is None else regions,
        accounting.parse_events(text), arm=evidence["arm"],
        iq2_present=execution.V1 in text, execution_qualified=evidence["qualified"],
        bypass_evidence=accounting.parse_metal_bypass(text),
        decode_gpu_layer_calls=evidence.get("decode_gpu_layer_calls"))


def warm_log():
    # Only fixed diagnostic records. One unfused command per 512-row matrix,
    # eight gate/up pairs per eligible layer, 39 eligible layers, two steps.
    terminal = dict.fromkeys(execution.V2_COUNTS, 0)
    for key in ("SUBMITTED", "COMPLETED", "PUBLISHED", "CONSUMED"):
        terminal[key] = 638976
    terminal["COMMANDS"] = 1248
    return "\n".join([
        "C30E_MEM 1 123 loading -", "C30E_MEM 2 123 registration -",
        "C30E_MEM 3 123 registered -", "[qwen36] KV cache: float16, 0.1 GiB at 1024 positions",
        "C30E_CACHE_QUAL restore_done 64 64", "C30E_CACHE_QUAL post_restore_captured 64 64",
        "C30E_MEM 4 123 decode -", "C30E_CACHE_QUAL end65_captured 65 65",
        "C30E_CACHE_QUAL end66_captured 66 66",
        execution.VERBOSE + "requested=1 backend_initialized=1 registration_state=1 "
        "eligible_matrices=1248 confirmed_dispatched_completed_host_matrices=1248 "
        "discarded_completed_gpu_row_dots=0 eligible_cpu_fallback_completed_matrices=0 "
        "gq_moe_iq2_gu_matrices_read=1248 pending_cpu=0",
        execution.V1 + "operations=624 invalid=0 registration_state=1 registration_intervals=78 "
        "registration_bytes=5399347200 registration_failed=0 decode=GPU:638976/CPU:0/"
        "DISCARDED_GPU:0 units=output_row_dot_products",
        execution.V2 + "operations=624 invalid=0 pending=0 pending_published=0 "
        "pending_consumer_unknown=0 coverage=bound_qwen_iq2_operations units=output_row_dot_products "
        "decode=" + "/".join(f"{key}:{value}" for key, value in terminal.items()),
        "C30E_MEM 5 123 teardown -",
        execution.EXPERT + " attempts=1280 type-ineligible=2 down-type=80",
    ])


class RecoveryControl(unittest.TestCase):
    def test_all_retained_arms(self):
        for item in runner.expected_sequence()[:7]:
            rid = item["run_id"]
            text, evidence = retained(rid)
            self.assertTrue(evidence["qualified"], rid + ": execution")
            self.assertTrue(reconcile(text, evidence)["pass"], rid + ": accounting")
            print("PASS retained execution and accounting:", rid, flush=True)

    def test_phase_accounting(self):
        for rid in (runner.run_id_for("cpu", 1), SOURCE):
            text, ev = retained(rid)
            self.assertTrue(ev["qualified"])
            self.assertTrue(reconcile(text, ev)["pass"])
            _, regions = accounting.parse_exec(text)
            for missing in ("dec_moe_down", "dec_moe_gu"):
                incomplete = dict(regions)
                del incomplete[missing]
                self.assertFalse(reconcile(text, ev, incomplete)["pass"])
            wrong_down = dict(regions, dec_moe_down=dict(regions["dec_moe_down"], calls=79))
            self.assertFalse(reconcile(text, ev, wrong_down)["pass"])
            if ev["arm"] == "cpu":
                regions["pre_moe"]["calls"] -= 1
                self.assertFalse(reconcile(text, ev, regions)["pass"])
            else:
                # Preserve the old sum but allow more bypasses than holds.
                holds = regions["pre_moe_hold"]["calls"]
                regions["pre_moe"]["calls"] = holds - 1
                report = accounting.reconcile(
                    "cold_on", True, regions, accounting.parse_events(text), arm="metal",
                    execution_qualified=True, decode_gpu_layer_calls=78,
                    bypass_evidence={"valid": True, "verified_bypassed_experts": holds + 1})
                self.assertFalse(report["pass"])

    def test_warm_decode(self):
        monitor = {"exit": 0, "stop": None,
                   "engine_phases": ["loading", "registration", "registered", "decode", "teardown"],
                   "cleanup": {"pid": 123, "launched": True, "signals": [], "signal_errors": [],
                               "children_before_cleanup": [], "live_children_after_signals": []}}
        text = warm_log()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "arm.log"

            def check(data):
                log.write_text(data)
                return execution.evidence(log, monitor, arm="metal", kind="warm_on",
                                          binary_sha256="1" * 64, captures={"post": "2" * 64})

            ev = check(text)
            self.assertTrue(ev["qualified"], ev["problems"])
            self.assertEqual(ev["decode_gpu_layer_calls"], 78)
            cold, _ = retained(SOURCE)
            _, regions = accounting.parse_exec(cold)
            decode = {key: value for key, value in regions.items() if key.startswith("dec_")}
            self.assertTrue(reconcile(text + "\nexec_profile=1", ev, decode)["pass"])
            for before, after in (("COMMANDS:1248", "COMMANDS:0"),
                                  ("CONSUMED:638976", "CONSUMED:638975"),
                                  ("decode=GPU:638976", "decode=GPU:0"),
                                  ("confirmed_dispatched_completed_host_matrices=1248",
                                   "confirmed_dispatched_completed_host_matrices=0")):
                self.assertFalse(check(text.replace(before, after))["qualified"])

    def test_import_and_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = read(ROOT / "campaign/campaign.json")
            ready = read(ROOT / "readiness.json")
            arms = original["arms"]
            self.assertEqual(len(arms), 7)
            # Read-only links for inputs; comparison output and all tamper
            # fixtures are private copies. Never change the retained evidence.
            (root / "arms").mkdir()
            (root / "specs").symlink_to(ROOT / "specs")
            shutil.copytree(ROOT / "comparisons", root / "comparisons")
            shutil.copytree(ROOT / "cache" / SOURCE, root / "cache" / SOURCE)
            for arm in arms:
                rid = arm["run_id"]
                directory = root / "arms" / rid
                if rid == SOURCE:
                    shutil.copytree(ROOT / "arms" / rid, directory)
                else:
                    directory.symlink_to(ROOT / "arms" / rid)
                arm["evidence_dir"] = str(directory)
            directory = root / "arms" / SOURCE
            rv = directory / "revalidation-verdict.json"
            imported = arms[-1]
            imported.update(imported=True, status="valid", recovery_verdict_path=str(rv),
                            original_verdict_sha256=imported["verdict_sha256"],
                            verdict_sha256=runner.sha256(rv))
            ledger = dict(original, arms=arms, aborted=False, abort_reason=None, directory=str(root))
            cache = {"dir": str(root / "cache" / SOURCE), "source_run_id": SOURCE}

            def admitted():
                return runner.warm_source_ok(root, "metal", cache, ledger)

            self.assertTrue(all(runner.arm_verdict_ok(root, arm) for arm in arms))
            self.assertTrue(admitted())
            duplicate = dict(ledger, arms=arms + [dict(imported)])
            inconsistent = dict(ledger, arms=arms[:-1] + [
                dict(imported, original_verdict_sha256="0" * 64)])
            for invalid in (duplicate, inconsistent):
                self.assertFalse(runner.warm_source_ok(root, "metal", cache, invalid))
            for artifact in (directory / "verdict.json", directory / "manifest.json", rv,
                             directory / "memory.jsonl", directory / "arm.log",
                             directory / "captures/pre.bin", next(Path(cache["dir"]).iterdir())):
                # Both file and parent are temporary copies, never links.
                saved = root / "saved-artifact"
                artifact.rename(saved)
                artifact.write_bytes(b"{}")
                self.assertFalse(admitted())
                saved.replace(artifact)
            self.assertEqual(len(ledger["comparisons"]), 16)
            self.assertEqual(len(runner.due_comparison_problems(root, ledger)), 3)
            self.assertEqual(runner.run_due_comparisons(root, ledger, root / "ledger.json",
                                                       lambda: None), 0)
            self.assertEqual(len(ledger["comparisons"]), 19)
            self.assertEqual(runner.due_comparison_problems(root, ledger), [])
            identity = {key: ledger[key] for key in ("directory", "mode", "campaign_id")}
            for order in (7, 8):
                rid = ready["order"][order]["run_id"]
                spec = read(root / "specs" / f"{rid}.json")
                dependency = {"requires_all": spec["requires_all"]}
                blocked = runner.campaign_decision(ledger, identity, rid, root / "arms" / rid,
                                                   dependency)
                self.assertEqual(bool(blocked), order != 7)
                self.assertEqual(bool(runner.next_arm_problems(ledger, order)), order != 7)
            self.assertTrue(runner.finalize_problems(root, ledger, ready))
            # Synthetic terminal entries for lifecycle tests only. Advancing
            # an ordinal does not settle the outstanding comparisons.
            for order in (7, 8, 9):
                rid = ready["order"][order]["run_id"]
                spec = read(root / "specs" / f"{rid}.json")
                directory = root / "arms" / rid
                self.assertEqual(runner.next_arm_problems(ledger, order), [])
                self.assertIsNone(runner.campaign_decision(
                    ledger, identity, rid, directory, {"requires_all": spec["requires_all"]}))
                directory.mkdir()
                path = directory / "verdict.json"
                path.write_text(json.dumps({"run_id": rid, "valid": True, "fixture": True}))
                arms.append({"run_id": rid, "status": "valid", "evidence_dir": str(directory),
                             "verdict_sha256": runner.sha256(path)})
            problems = runner.finalize_problems(root, ledger, ready)
            self.assertEqual(sum(p.startswith("comparison missing or unequal:") for p in problems), 13)


if __name__ == "__main__":
    unittest.main(failfast=True)
