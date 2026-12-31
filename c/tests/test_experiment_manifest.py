import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiment_manifest import input_digest, main, validate


def run(config, speeds):
    return {
        "config": config,
        "samples": {"tok_s": speeds},
        "median_tok_s": sorted(speeds)[1],
        "quality": {"method": "token-exact oracle", "passed": True},
        "evidence": {"uri": "https://example.invalid/raw.log",
                     "sha256": "ab" * 32},
    }


def manifest():
    return {
        "version": 1,
        "hypothesis": "two loader lanes improve cold decode",
        "commit": "12" * 20,
        "model": "GLM-5.2 int4",
        "command": "NGEN=16 PROF=1 ./coli run ...",
        "prompt_hash": "sha256:example",
        "hardware": {"cpu": "example", "ram": "128 GB",
                     "storage": "NVMe ext4", "os": "Linux"},
        "warmup_runs": 1,
        "changed_variables": ["PIPE_WORKERS"],
        "baseline": run({"PIPE_WORKERS": "1", "DIRECT": "1"}, [1.0, 1.1, 1.2]),
        "trial": run({"PIPE_WORKERS": "2", "DIRECT": "1"}, [1.2, 1.3, 1.4]),
        "outcome": "improvement",
    }


class InputDigestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.roles = ("source", "executable", "config", "fixture", "environment", "header")
        self.inputs = [f"{name}={self.root / name}" for name in self.roles]
        for name in self.roles:
            (self.root / name).write_bytes(name.encode())

    def test_digest_ignores_location_order_and_unrelated_edits(self):
        expected = input_digest(self.inputs)
        (self.root / "README.md").write_text("unrelated", encoding="utf-8")
        moved = self.root / "other=checkout"
        moved.mkdir()
        bindings = []
        for name in reversed(self.roles):
            (self.root / name).rename(moved / name)
            bindings.append(f"{name}={moved / name}")
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(["--input-digest", *bindings]), 0)
        self.assertEqual(out.getvalue(), expected + "\n")

    def test_digest_binds_each_file_and_its_role(self):
        before = input_digest(self.inputs)
        self.assertRegex(before, r"^[0-9a-f]{64}$")
        for name in self.roles:
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"\x00")
                self.assertNotEqual(input_digest(self.inputs), before)
                path.write_bytes(original)
        self.assertNotEqual(input_digest(self.inputs[:-1] + [f"other={self.root / 'header'}"]), before)

    def test_incomplete_or_ambiguous_inputs_do_not_produce_a_digest(self):
        for inputs in (self.inputs[1:], self.inputs + self.inputs[:1],
                       self.inputs + ["broken"], self.inputs + [f"dir={self.root}"],
                       self.inputs + [f"extra={self.root / 'absent'}"]):
            with self.subTest(inputs=inputs), self.assertRaises(ValueError):
                input_digest(inputs)


class ExperimentManifestTest(unittest.TestCase):
    def test_accepts_reproducible_one_variable_record(self):
        result = validate(manifest())
        self.assertEqual(result["variable"], "PIPE_WORKERS")

    def test_config_diff_distinguishes_missing_null_and_booleans(self):
        cases = (
            ({}, {'EXTRA': None}),
            ({'EXTRA': True}, {'EXTRA': 1}),
            ({'EXTRA': {'flags': [True]}}, {'EXTRA': {'flags': [1]}}),
        )
        for baseline, trial in cases:
            with self.subTest(baseline=baseline, trial=trial):
                record = manifest()
                record['baseline']['config'].update(baseline)
                record['trial']['config'].update(trial)
                with self.assertRaisesRegex(ValueError, 'config diff'):
                    validate(record)

    def test_identical_nested_config_and_numeric_values_are_unchanged(self):
        record = manifest()
        record['baseline']['config']['EXTRA'] = {'flags': [True, None], 'scale': 1}
        record['trial']['config']['EXTRA'] = {'scale': 1.0, 'flags': [True, None]}
        self.assertEqual(validate(record)['variable'], 'PIPE_WORKERS')

    def test_rejects_hidden_second_variable(self):
        record = manifest()
        record["trial"]["config"]["DIRECT"] = "0"
        with self.assertRaisesRegex(ValueError, "config diff"):
            validate(record)

    def test_rejects_claimed_median_not_backed_by_samples(self):
        record = manifest()
        record["trial"]["median_tok_s"] = 9.9
        with self.assertRaisesRegex(ValueError, "sample median"):
            validate(record)

    def test_rejects_unrepresentable_sample_and_median(self):
        for field in ("samples", "median"):
            with self.subTest(field=field):
                record = manifest()
                if field == "samples":
                    record["baseline"]["samples"]["tok_s"][0] = 10 ** 400
                    message = "baseline.samples.tok_s"
                else:
                    record["baseline"]["median_tok_s"] = 10 ** 400
                    message = "baseline.median_tok_s"
                with self.assertRaisesRegex(ValueError, message):
                    validate(record)

    def test_cli_continues_after_unrepresentable_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "bad.json"
            good = Path(directory) / "good.json"
            record = manifest()
            record["baseline"]["samples"]["tok_s"][0] = 10 ** 400
            bad.write_text(json.dumps(record), encoding="utf-8")
            good.write_text(json.dumps(manifest()), encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve().parent.parent / "experiment_manifest.py"),
                                     str(bad), str(good)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn(f"{bad}: baseline.samples.tok_s", result.stdout)
        self.assertIn(f"{good}: ok", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_rejects_missing_quality_gate(self):
        record = manifest()
        record["trial"]["quality"]["passed"] = False
        with self.assertRaisesRegex(ValueError, "passed must be true"):
            validate(record)

    def test_rejects_unhashed_raw_evidence(self):
        record = copy.deepcopy(manifest())
        record["baseline"]["evidence"]["sha256"] = "unknown"
        with self.assertRaisesRegex(ValueError, "64 hex"):
            validate(record)

    def test_rejects_a_document_that_is_not_an_object(self):
        # A list, string, or null document escaped as AttributeError, which
        # main() does not report by name.
        for record in ([manifest()], "manifest", None):
            with self.assertRaisesRegex(ValueError, "manifest must be an object"):
                validate(record)

    def test_cli_names_a_document_that_is_not_an_object(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text("[]\n", encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                status = main([str(path)])
        self.assertEqual(status, 1)
        self.assertEqual(out.getvalue(), f"{path}: manifest must be an object\n")


    def test_rejects_whitespace_inside_hash_identities(self):
        for space in (" ", "\t", "\n"):
            for field in ("commit", "baseline", "trial"):
                with self.subTest(space=repr(space), field=field):
                    record = manifest()
                    if field == "commit":
                        record[field] = "aa" + space * 38
                    else:
                        record[field]["evidence"]["sha256"] = "aa" + space * 62
                    with self.assertRaisesRegex(ValueError, "hexadecimal"):
                        validate(record)

    def test_accepts_uppercase_hex_identities(self):
        record = manifest()
        record["commit"] = "AB" * 20
        record["baseline"]["evidence"]["sha256"] = "CD" * 32
        record["trial"]["evidence"]["sha256"] = "EF" * 32
        validate(record)

    def test_cli_rejects_malformed_hash_identity(self):
        for field in ("commit", "baseline", "trial"):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as directory:
                record = manifest()
                if field == "commit":
                    record[field] = "aa" + " " * 38
                else:
                    record[field]["evidence"]["sha256"] = "aa" + " " * 62
                path = Path(directory) / "manifest.json"
                path.write_text(json.dumps(record), encoding="utf-8")
                result = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve().parent.parent / "experiment_manifest.py"), str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn("hexadecimal", result.stdout)
                self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
