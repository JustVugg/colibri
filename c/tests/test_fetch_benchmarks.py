"""Failed benchmark conversion must not publish an empty completion marker."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


class FetchBenchmarksTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "bench"
        self.output.mkdir()
        # Replace only the optional network dataset boundary; execute the real
        # CLI, formatters, filtering, publication, and per-task failure logic.
        (self.root / "datasets.py").write_text(
            "import json, os\n"
            "def load_dataset(path, config, split):\n"
            "    return json.loads(os.environ['COLIBRI_OWNED_DATASETS'])[path]\n",
            encoding="utf-8",
        )
        self.script = Path(__file__).resolve().parents[1] / "tools" / "fetch_benchmarks.py"

    def run_fetch(self, datasets, tasks="hellaswag"):
        environment = dict(os.environ, PYTHONPATH=str(self.root),
                           COLIBRI_OWNED_DATASETS=json.dumps(datasets))
        return subprocess.run(
            [sys.executable, str(self.script), "--out", str(self.output),
             "--tasks", tasks, "--limit", "2", "--tries", "1"],
            env=environment, capture_output=True, text=True, timeout=10,
        )

    @staticmethod
    def hellaswag(label):
        return dict(activity_label="Fixture", ctx_a="A person", ctx_b="looks around",
                    endings=["walks away", "sits down"], label=label)

    def test_empty_or_unusable_dataset_is_not_published(self):
        for rows in ([], [self.hellaswag(-1)], [{"unrecognized": "schema"}]):
            with self.subTest(rows=rows):
                result = self.run_fetch({"Rowan/hellaswag": rows})
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertFalse((self.output / "hellaswag.jsonl").exists())
                self.assertFalse((self.output / "hellaswag.jsonl.part").exists())

    def test_failed_conversion_preserves_existing_dataset_and_continues(self):
        original = b'{"ctx":"existing","choices":["valid"],"gold":0}\n'
        existing = self.output / "hellaswag.jsonl"
        existing.write_bytes(original)
        result = self.run_fetch(
            {"Rowan/hellaswag": [], "ybisk/piqa": [
                dict(goal="Fixture goal", sol1="first", sol2="second", label=1)
            ]}, "hellaswag,piqa",
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertEqual(existing.read_bytes(), original)
        rows = [json.loads(line) for line in (self.output / "piqa.jsonl").read_text().splitlines()]
        self.assertEqual(rows, [dict(ctx="Question: Fixture goal\nAnswer:",
                                     choices=[" first", " second"], gold=1)])

    def test_valid_rows_still_publish_and_skip_invalid_rows(self):
        result = self.run_fetch({"Rowan/hellaswag": [
            self.hellaswag(1), self.hellaswag(-1), {"bad": "row"}
        ]})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = [json.loads(line) for line in (self.output / "hellaswag.jsonl").read_text().splitlines()]
        self.assertEqual(rows, [dict(ctx="Fixture: A person Looks around",
                                     choices=[" walks away", " sits down"], gold=1)])


def load_fetch():
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "tools" / "fetch_benchmarks.py"
    spec = importlib.util.spec_from_file_location("fetch_benchmarks_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ViewerFallbackTest(unittest.TestCase):
    """Without `datasets` the split comes from the Hub's dataset viewer, a page of 100
    rows at a time: the same rows in the same order, so the seeded pick is the same."""

    def setUp(self):
        self.fetch = load_fetch()
        self.fetch.VIEWER_GAP_S = 0.0
        self.rows = [dict(activity_label="Fixture", ctx_a=f"Person {i}", ctx_b="looks around",
                          endings=["walks away", "sits down"], label=str(i % 2)) for i in range(250)]
        self.asked = []

    def viewer(self, truncated=(), shift=0, refuse=()):
        from urllib.error import HTTPError
        from urllib.parse import parse_qs, urlsplit
        refusals = list(refuse)

        def urlopen(request, timeout=None):
            if refusals:
                raise HTTPError(request.full_url, refusals.pop(0), "refused", {}, None)
            query = parse_qs(urlsplit(request.full_url).query)
            self.assertEqual(query["dataset"], ["Rowan/hellaswag"])
            self.assertEqual(query["config"], ["default"])
            self.assertEqual(query["split"], ["validation"])
            self.assertIsNone(request.get_header("Authorization"))
            offset, length = int(query["offset"][0]), int(query["length"][0])
            self.asked.append(offset)
            body = {"rows": [{"row_idx": i + shift, "row": self.rows[i],
                              "truncated_cells": ["ctx_a"] if i in truncated else []}
                             for i in range(offset, min(offset + length, len(self.rows)))],
                    "num_rows_total": len(self.rows)}
            return io.BytesIO(json.dumps(body).encode())
        return mock.patch("urllib.request.urlopen", urlopen)

    def test_rows_are_read_a_page_at_a_time_as_they_are_asked_for(self):
        with self.viewer():
            ds = self.fetch.ViewerRows("Rowan/hellaswag", None, "validation", tries=1)
            self.assertEqual(len(ds), 250)
            self.assertEqual(ds[123]["ctx_a"], "Person 123")
            self.assertEqual(ds[249]["ctx_a"], "Person 249")
            self.assertEqual(ds[101]["ctx_a"], "Person 101")
        self.assertEqual(self.asked, [0, 100, 200])

    def test_a_truncated_or_misplaced_row_is_refused(self):
        with self.viewer(truncated={7}):
            ds = self.fetch.ViewerRows("Rowan/hellaswag", None, "validation", tries=1)
            self.assertEqual(ds[6]["ctx_a"], "Person 6")
            with self.assertRaisesRegex(RuntimeError, "truncated row 7"):
                ds[7]
        with self.viewer(shift=1):
            ds = self.fetch.ViewerRows("Rowan/hellaswag", None, "validation", tries=1)
            with self.assertRaisesRegex(RuntimeError, "returned row 6 for 5"):
                ds[5]

    def test_requests_are_spaced_and_a_rate_limit_is_waited_out(self):
        sleeps = []
        with self.viewer(refuse=(429, 429)), mock.patch.object(self.fetch.time, "sleep", sleeps.append), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            ds = self.fetch.ViewerRows("Rowan/hellaswag", None, "validation", tries=1, gap=2.0)
            ds[150]
        # two 429s waited out (they spend no retry: tries=1), then two pages two seconds apart
        self.assertEqual(out.getvalue().count("rate limiting (429)"), 2)
        self.assertEqual(sleeps.count(60), 2)
        self.assertEqual(self.asked, [0, 100])
        self.assertGreater(sleeps[-1], 1.9)

    def test_an_error_spends_the_tries_and_the_task_fails_cleanly(self):
        with self.viewer(refuse=(500, 500)), mock.patch.object(self.fetch.time, "sleep"), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(Exception, "500"):
                self.fetch.ViewerRows("Rowan/hellaswag", None, "validation", tries=2)
        # a page that cannot be read part way through: the task is skipped by name, no traceback
        with tempfile.TemporaryDirectory() as root, self.viewer(truncated=set(range(250))), \
                mock.patch.dict(sys.modules, {"datasets": None}), \
                mock.patch.object(sys, "argv", ["fetch_benchmarks.py", "--out", root, "--tasks", "hellaswag",
                                                "--limit", "5", "--tries", "1"]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as exited:
                self.fetch.main()
            self.assertEqual(exited.exception.code, 1)
            self.assertIn("hellaswag: FAILED reading its rows", out.getvalue())
            self.assertFalse(Path(root, "hellaswag.jsonl").exists())

    def test_the_same_questions_as_through_datasets(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "datasets.py").write_text(
                "import json, os\n"
                "def load_dataset(path, config, split):\n"
                "    return json.loads(os.environ['COLIBRI_OWNED_DATASETS'])[path]\n",
                encoding="utf-8")
            script = Path(__file__).resolve().parents[1] / "tools" / "fetch_benchmarks.py"
            subprocess.run([sys.executable, str(script), "--out", str(root / "a"), "--tasks", "hellaswag",
                            "--limit", "20", "--tries", "1"], check=True, capture_output=True, timeout=30,
                           env=dict(os.environ, PYTHONPATH=str(root),
                                    COLIBRI_OWNED_DATASETS=json.dumps({"Rowan/hellaswag": self.rows})))
            argv = ["fetch_benchmarks.py", "--out", str(root / "b"), "--tasks", "hellaswag",
                    "--limit", "20", "--tries", "1"]
            with self.viewer(), mock.patch.dict(sys.modules, {"datasets": None}), \
                    mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()) as out:
                self.fetch.main()
            self.assertIn("reading the split through the Hub's dataset viewer", out.getvalue())
            expected = (root / "a" / "hellaswag.jsonl").read_text()
            self.assertEqual(len(expected.splitlines()), 20)
            self.assertEqual((root / "b" / "hellaswag.jsonl").read_text(), expected)


if __name__ == "__main__":
    unittest.main()
