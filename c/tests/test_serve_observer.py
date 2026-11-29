"""Passive real-agent serving observer tests; no model or external packages."""
import json
from pathlib import Path
import tempfile
import unittest

from tools import serve_observer as observer


class ObserverTests(unittest.TestCase):
    def test_parse_record_keeps_timings_not_payload(self):
        raw = json.dumps({
            "ts": "2026-11-19T12:00:00",
            "stream": False,
            "completion_tokens": 42,
            "prompt": "must not be copied",
            "timings": {
                "engine_ttft_s": 3.2,
                "decode_attention_s": 1.1,
                "prefix_reuse_source": "live_state",
                "completion_text": "must not be copied",
                "bad_number": float("nan"),
                "flag": True,
            },
        })
        record = observer.parse_record(raw)
        self.assertEqual(record["timings"], {
            "engine_ttft_s": 3.2,
            "decode_attention_s": 1.1,
            "prefix_reuse_source": "live_state",
        })
        self.assertNotIn("prompt", record)
        self.assertNotIn("completion_text", record["timings"])

    def test_follower_handles_partial_jsonl_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "timings.jsonl"
            path.write_text("", encoding="utf-8")
            tail = observer.JsonlFollower(path)
            self.assertEqual(tail.read(), [])
            with path.open("ab") as f:
                f.write(b'{"timings":')
            self.assertEqual(tail.read(), [])
            with path.open("ab") as f:
                f.write(b'{"engine_ttft_s":1}}\n')
            self.assertEqual(tail.read(), ['{"timings":{"engine_ttft_s":1}}'])

    def test_summary_reports_request_and_host_distributions(self):
        requests = [
            {"timings": {"engine_ttft_s": 2.0, "decode_attention_s": 1.0}},
            {"timings": {"engine_ttft_s": 4.0, "decode_attention_s": 3.0}},
        ]
        samples = [{"pid": 101, "rss_bytes": 100}, {"pid": 101, "rss_bytes": 300}]
        report = observer.summarize(requests, samples, {"label": "smoke"})
        self.assertEqual(report["request_metrics"]["engine_ttft_s"],
                         {"count": 2, "p50": 2.0, "p95": 4.0})
        self.assertEqual(report["host_metrics"]["101"]["rss_bytes"],
                         {"count": 2, "p50": 100, "p95": 300})
        self.assertFalse(any("No decode phase counters" in d
                             for d in report["diagnostics"]))

    def test_summary_warns_when_decode_phase_timers_missing(self):
        report = observer.summarize([{"timings": {"engine_ttft_s": 2.0}}],
                                    [], {"label": "smoke"})
        self.assertTrue(any("No decode phase counters" in d
                            for d in report["diagnostics"]))

    def test_tags_reject_duplicates_and_malformed_values(self):
        self.assertEqual(observer.parse_tags(["omp_threads=6", "mtp=off"]),
                         {"omp_threads": "6", "mtp": "off"})
        for values in (["x=1", "x=2"], ["missing"], ["x="]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                observer.parse_tags(values)

    def test_vmmap_resident_size_parser(self):
        self.assertEqual(observer._size_bytes("231.1M"), int(231.1 * 1024**2))
        self.assertEqual(observer._size_bytes("8108K"), 8108 * 1024)
        self.assertIsNone(observer._size_bytes("unknown"))


if __name__ == "__main__":
    unittest.main()
