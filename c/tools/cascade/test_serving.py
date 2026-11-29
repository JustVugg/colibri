"""CPU-only harness tests. They do not qualify GPU/model execution."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from build_serving import instrument
from run_serving import Engine, atomic, validate_environment


class ServingHarnessTests(unittest.TestCase):
    def test_instrumentation_does_not_replace_probability_equations(self):
        source = "static int serve_sample(const float *lo, int V, float temp, float top_p) {\n" \
                 "float p=expf((lo[0]-lo[1])/temp); double r=rand(); return p+r; }\n"
        result = instrument(source)
        self.assertIn("float p=expf((lo[0]-lo[1])/temp);", result)
        self.assertIn("double r=cascade_rand();", result)
        self.assertIn("int token = cascade_sample_impl(lo,V,temp,top_p);", result)
        self.assertEqual(result.count("static int serve_sample("), 1)
        self.assertEqual(result.count("static int cascade_sample_impl("), 1)

    def test_native_result_parsing_and_diagnostics(self):
        e = Engine.__new__(Engine)
        class Proc:
            stdin = io.BytesIO()
        e.proc = Proc()
        e.deadline = 100.
        e.diagnostics = {"r1": {"profile": 1, "prefill_s": .5,
                              "sampler_s": .1, "decode_s": 1., "radix": 0}}
        events = iter([
            ("ACCEPT", ["ACCEPT", "r1", "100"], None, 1.1),
            ("DATA", ["DATA", "r1", "2"], b"ok", 1.5),
            ("DATA", ["DATA", "r1", "1"], b"!", 2.),
            ("PROF", ["PROF", "1", "100", "2"], None, 2.1),
            ("DONE", ["DONE", "r1", "STAT", "2", "2.0", "0", "1.0", "100", "1"], None, 2.5)])
        e.event = lambda: next(events)
        with patch("run_serving.time.perf_counter", return_value=1.):
            r = e.ask("r1", "test", 32, .7)
        self.assertEqual(r["prompt_tokens"], 100)
        self.assertEqual(r["generated_tokens"], 2)
        self.assertEqual(r["wall_s"], 1.5)
        self.assertEqual(r["ttft_s"], .5)
        self.assertEqual(r["inter_DATA_s"], [.5])
        self.assertEqual(r["output_bytes"], 3)
        self.assertAlmostEqual(r["sampler_fraction_request_wall"], .1 / 1.5)

    def test_error_cannot_be_success(self):
        e = Engine.__new__(Engine)
        class Proc:
            stdin = io.BytesIO()
        e.proc = Proc()
        e.event = lambda: ("ERROR", ["ERROR", "r", "CANCELLED"], None, 1.)
        with self.assertRaisesRegex(RuntimeError, "native request error"):
            e.ask("r", "test", 1, .7)

    def test_admission_receipt_is_explicit(self):
        root = Path(__file__).resolve().parents[3]
        auth = json.loads((root / "docs/experiments/cascade/autonomous-approval.json").read_text())
        self.assertEqual(auth["verbatim"], "Appproved all for authonomous development")
        self.assertIn("No termination of unowned processes or interruption of applications", auth["preservation"])

    def test_cuda_enable_is_distinct_from_chain_selector(self):
        root = Path(__file__).resolve().parents[3]
        plan = json.loads((root / "docs/experiments/cascade/serving-admission.json").read_text())
        self.assertEqual(plan["environment"]["COLI_CUDA"], "1")
        self.assertEqual(plan["environment"]["COLI_CUDA_CHAIN"], "1")
        env = dict(plan["environment"])
        validate_environment(env)
        del env["COLI_CUDA"]
        with self.assertRaisesRegex(ValueError, "COLI_CUDA=1"):
            validate_environment(env)

    def test_model_pair_receipts_and_cost_bounds(self):
        root = Path(__file__).resolve().parents[3]
        out = root / "docs/experiments/cascade"
        screen = json.loads((out / "serving-screen.json").read_text())
        self.assertTrue(screen["complete"])
        self.assertEqual(len(screen["runs"]), 8)
        self.assertEqual(len(screen["complete_pairs"]), 4)
        for pair in screen["complete_pairs"]:
            group = [r for r in screen["runs"] if r["block"] == pair["block"] and r["repeat"] == pair["repeat"]]
            self.assertEqual(len(group), 2)
            off = next(r for r in group if r["radix"] == 0)
            on = next(r for r in group if r["radix"] == 1)
            for a, b in zip(off["requests"], on["requests"]):
                for key in ("output_sha256", "prompt_tokens", "generated_tokens", "limit_reached"):
                    self.assertEqual(a[key], b[key])
                for key in ("token_hash", "rng_calls", "calls"):
                    self.assertEqual(a["diagnostic"][key], b["diagnostic"][key])
                self.assertEqual(a["diagnostic"]["profile"], 0)
                self.assertEqual(b["diagnostic"]["profile"], 0)
            effect = 100 * (off["requests"][1]["wall_s"] / on["requests"][1]["wall_s"] - 1)
            self.assertEqual(effect, pair["sampled_request_rate_change_pct"])
            for run in group:
                self.assertTrue(run["owned_process_exited"])
                self.assertEqual(run["exit_code"], 0)
        ledger = json.loads((out / "serving-start-ledger.json").read_text())
        self.assertEqual(len(ledger["attempts"]), 11)
        self.assertLessEqual(len(ledger["attempts"]), ledger["maximum_starts"])
        rejected = json.loads((out / "serving-diagnostic-setup-rejected.json").read_text())
        self.assertFalse(rejected["complete"])
        self.assertEqual(rejected["runs"][0]["requests"], [])

    def test_serving_identity_edges_and_preservation(self):
        root = Path(__file__).resolve().parents[3]
        out = root / "docs/experiments/cascade"
        build = json.loads((out / "serving-build.json").read_text())
        self.assertTrue(build["complete"])
        for phase in ("diagnostic", "screen"):
            receipt = json.loads((out / f"serving-{phase}.json").read_text())
            for run in receipt["runs"]:
                for name, module in run["loaded_modules"].items():
                    self.assertEqual(module["sha256"], build["artifacts"][name]["sha256"])
        edges = json.loads((out / "serving-edges.json").read_text())
        self.assertEqual(edges["flags"], build["flags"])
        self.assertEqual(edges["link_flags"], build["link_flags"])
        for run in edges["runs"]:
            self.assertIn("609 checks, 0 failures", run["output"])
        preservation = json.loads((out / "serving-preservation.json").read_text())
        self.assertTrue(preservation["passed"])
        self.assertTrue(all(preservation["checks"].values()))


if __name__ == "__main__":
    unittest.main()
