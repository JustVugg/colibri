#!/usr/bin/env python3
"""Small synthetic controls for offline trace selection; no model or service."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import c30e_e1_offline_analysis as analysis


class OfflineAnalysisTest(unittest.TestCase):
    def test_router_ignores_discarded_verify_row(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "routes"
            p.write_text("34 2 0 0 1:0.5 2:0.5\n"
                         "34 2 1 0 7:0.5 8:0.5\n"
                         "35 1 0 0 3:0.5 4:0.5\n")
            r = analysis.routes(p)
            self.assertEqual(set(r), {(34, 0), (35, 0)})
            self.assertEqual([i for i, _ in r[(35, 0)]], [3, 4])

    def test_expert_order_and_set_are_distinct(self):
        a = {(0, 0): [(1, .5), (2, .5)], (0, 1): [(1, .5), (2, .5)]}
        b = {(0, 0): [(2, .5), (1, .5)], (0, 1): [(1, .5), (3, .5)]}
        result = analysis.compare_routes(a, b)
        self.assertEqual(result["ordered_differences"], 2)
        self.assertEqual(result["set_differences"], 1)

    def test_settled_numeric_excludes_two_row_forward(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "ordinary", Path(td) / "reject"
            header = "forward pos=34 rows=1 kv_len=35 prefix_len=35 ncap=1\n"
            row = "forward pos=34 layer=0 kind=rec n=1 1\n"
            a.write_text(header + row)
            b.write_text("forward pos=34 rows=2 kv_len=36 prefix_len=36 ncap=1\n"
                         "forward pos=34 layer=0 kind=rec n=1 9\n"
                         "controlled_reject pos=34 rows=1 kv_len=35 prefix_len=35 ncap=1\n"
                         "controlled_reject pos=34 layer=0 kind=rec n=1 1\n")
            result = analysis.state_numeric(a, b, False, True)
            self.assertEqual(result["different"], 0)
            self.assertEqual(result["missing_keys"], 0)

    def test_token_comparison_uses_shared_ids_only(self):
        a = {1: {"top1": 1, "logit1": 4, "top2": 2, "logit2": 3, "margin": 1}}
        b = {1: {"top1": 2, "logit1": 5, "top2": 3, "logit2": 4, "margin": 1}}
        r = analysis.compare_tokens(a, b)
        self.assertEqual(r["rows"][0]["matched_top2_logits"], {"2": 2})
        self.assertEqual(len(r["top1_changes"]), 1)


if __name__ == "__main__":
    unittest.main()
