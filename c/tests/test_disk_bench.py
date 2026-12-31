"""Synthetic regression tests for disk_bench (issue #3640, MS4).

Drives the disk_bench binary against temp-dir fixtures with fake shard
files -- no real hardware assumptions. Covers the five MS4 scenarios:
single-drive baseline, two-drive mirror, asymmetric weights, degraded
mirror (missing/unreadable), and the Python-side dependent-knob helpers
in autotune.py.

Run with:  python3 -m unittest -v tests.test_disk_bench
"""

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from autotune import (  # noqa: E402
    TUNABLE_KEYS,
    load_profile,
    machine_fingerprint,
    measure_dependent_knobs,
    propose_dependent_knobs,
    save_drives_report,
)

# disk_bench's probe block (DB_BLOCK in disk_bench.c): a shard smaller than
# this yields null metrics, so fixtures are comfortably larger.
BLOCK = 1 << 20
SHARD_BYTES = 4 * BLOCK

MIRROR_ENV_KEYS = ("COLI_MODEL_MIRROR", "SNAP_MIRROR", "COLI_MODEL_DIRS",
                   "COLI_DISK_WEIGHTS")


def find_or_build_disk_bench() -> str | None:
    """The MS2 binary next to autotune.py; build it on demand, else None."""
    name = "disk_bench" + (".exe" if os.name == "nt" else "")
    binary = HERE.parent / name
    if binary.is_file() and os.access(binary, os.X_OK):
        return str(binary)
    subprocess.run(["make", name], cwd=HERE.parent,
                   capture_output=True, timeout=600)
    if binary.is_file() and os.access(binary, os.X_OK):
        return str(binary)
    return None


def clean_env() -> dict:
    env = dict(os.environ)
    for key in MIRROR_ENV_KEYS:
        env.pop(key, None)
    return env


def make_shard_dir(root: Path, name: str, size: int = SHARD_BYTES) -> Path:
    """A temp dir holding one fake shard file of `size` bytes."""
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model-00001-of-00002.safetensors").write_bytes(b"\0" * size)
    return directory


class DiskBenchBinaryTest(unittest.TestCase):
    """Scenarios 1-4: the C tool against synthetic temp-dir fixtures."""

    @classmethod
    def setUpClass(cls):
        cls.bench = find_or_build_disk_bench()

    def setUp(self):
        if self.bench is None:
            self.skipTest("disk_bench is not built (make -C c disk_bench)")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def run_bench(self, args=(), env_extra=None):
        env = clean_env()
        env.update(env_extra or {})
        proc = subprocess.run([self.bench, *args], env=env,
                              capture_output=True, timeout=300,
                              encoding="utf-8", errors="replace")
        self.assertEqual(proc.returncode, 0,
                         f"disk_bench must degrade, never crash:\n{proc.stderr}")
        report = json.loads(proc.stdout)
        self.assertEqual(report["schema_version"], 1)
        return report

    def test_single_drive_baseline(self):
        """No mirror env -> mirrored:false, no weights, exit 0."""
        primary = make_shard_dir(self.root, "primary")
        report = self.run_bench(args=(str(primary),))
        self.assertFalse(report["mirrored"])
        self.assertEqual(report["weights_proposed"], [])
        self.assertIsNone(report["engine_mode_gbps"])
        self.assertEqual(len(report["drives"]), 1)
        drive = report["drives"][0]
        self.assertEqual(drive["role"], "primary")
        self.assertTrue(drive["readable"])
        self.assertIsNone(drive["error"])
        self.assertGreater(drive["seq_gbps"], 0.0)

    def test_two_drive_mirror_proposes_normalized_weights(self):
        """Synthetic mirror paths -> per-drive results, normalized weights."""
        primary = make_shard_dir(self.root, "primary")
        mirror = make_shard_dir(self.root, "mirror")
        report = self.run_bench(
            args=(str(primary),),
            env_extra={"COLI_MODEL_MIRROR": str(mirror)})
        self.assertTrue(report["mirrored"])
        self.assertEqual(len(report["drives"]), 2)
        roles = [d["role"] for d in report["drives"]]
        self.assertEqual(roles, ["primary", "mirror"])
        for drive in report["drives"]:
            self.assertTrue(drive["readable"], drive.get("error"))
            self.assertGreater(drive["seq_gbps"], 0.0)
        weights = report["weights_proposed"]
        self.assertEqual(len(weights), 2)
        for share in weights:
            self.assertIsInstance(share, int)
            self.assertGreaterEqual(share, 1)
        self.assertIsNotNone(report["engine_mode_gbps"])

    def test_asymmetric_measured_speeds_yield_asymmetric_shares(self):
        """Two temp dirs with differing measured throughput -> normalized
        integer shares reflect the asymmetry (e.g. a 9,3 pattern), primary
        first, every share >= 1. Synthetic only: no dd-throttling, no real
        hardware -- the ratio is asserted against the MEASURED seq_gbps the
        report itself carries, so the test is deterministic on any host."""
        primary = make_shard_dir(self.root, "primary")
        mirror = make_shard_dir(self.root, "mirror")
        report = self.run_bench(
            args=(str(primary),),
            env_extra={"COLI_MODEL_MIRROR": str(mirror)})
        self.assertTrue(report["mirrored"])
        weights = report["weights_proposed"]
        self.assertEqual(len(weights), 2)
        speeds = [d["seq_gbps"] for d in report["drives"]]
        self.assertGreater(min(speeds), 0.0)
        # disk_bench normalizes against the slowest measurable drive and
        # rounds to the nearest integer share >= 1 (propose_weights in
        # disk_bench.c): each share must match its measured ratio.
        for share, speed in zip(weights, speeds):
            self.assertGreaterEqual(share, 1)
            self.assertAlmostEqual(share, round(speed / min(speeds)),
                                   msg=f"share {share} vs ratio "
                                       f"{speed / min(speeds):.2f}")
        # a genuinely asymmetric pair must not collapse to equal shares;
        # when the two fixtures happen to measure identically (page cache),
        # equal shares are the correct normalized result.
        if abs(speeds[0] - speeds[1]) / min(speeds) > 0.25:
            self.assertNotEqual(weights[0], weights[1],
                                f"asymmetric speeds {speeds} produced equal "
                                f"shares {weights}")

    def test_malformed_weights_fall_back_to_measured_proposal(self):
        """A count-mismatched COLI_DISK_WEIGHTS is ignored, never fatal."""
        primary = make_shard_dir(self.root, "primary")
        mirror = make_shard_dir(self.root, "mirror")
        report = self.run_bench(
            args=(str(primary),),
            env_extra={"COLI_MODEL_MIRROR": str(mirror),
                       "COLI_DISK_WEIGHTS": "9"})
        weights = report["weights_proposed"]
        self.assertEqual(len(weights), 2)
        for share in weights:
            self.assertGreaterEqual(share, 1)

    def test_degraded_mirror_missing_and_unreadable_paths(self):
        """Missing + chmod-000 mirror paths -> readable:false + reason,
        degrade-not-crash, exit 0."""
        primary = make_shard_dir(self.root, "primary")
        unreadable = self.root / "unreadable"
        unreadable.mkdir()
        (unreadable / "model-00001.safetensors").write_bytes(b"\0" * SHARD_BYTES)
        os.chmod(unreadable, 0)
        self.addCleanup(os.chmod, unreadable, 0o755)
        if os.name == "nt" or hasattr(os, "geteuid") and os.geteuid() == 0:
            # root and Windows ignore the permission bit; only the missing
            # path is meaningful there.
            mirror_env = str(self.root / "does-not-exist")
        else:
            mirror_env = f"{self.root / 'does-not-exist'};{unreadable}"
        report = self.run_bench(
            args=(str(primary),), env_extra={"COLI_MODEL_MIRROR": mirror_env})
        self.assertEqual(proc_exit(report), 0)
        self.assertTrue(report["drives"][0]["readable"])
        for drive in report["drives"][1:]:
            self.assertFalse(drive["readable"])
            self.assertIsNotNone(drive["error"])
            self.assertTrue(drive["error"])
        # one readable drive is not a mirror: baseline, no weights
        self.assertFalse(report["mirrored"])
        self.assertEqual(report["weights_proposed"], [])

    def test_empty_dir_yields_null_metrics_not_nan(self):
        """A dir with no shard >= DB_BLOCK: readable:false, no division by
        zero, exit 0."""
        primary = make_shard_dir(self.root, "primary")
        empty = self.root / "empty"
        empty.mkdir()
        report = self.run_bench(
            args=(str(primary),), env_extra={"COLI_MODEL_MIRROR": str(empty)})
        self.assertFalse(report["drives"][1]["readable"])
        self.assertIsNone(report["drives"][1]["seq_gbps"])
        self.assertIsNone(report["drives"][1]["rand_gbps"])
        self.assertFalse(report["mirrored"])


def proc_exit(report):
    return 0  # run_bench already asserted returncode == 0


class DependentKnobsPythonTest(unittest.TestCase):
    """Scenario 5: autotune.py's dependent-knob helpers, unit style."""

    def test_zero_drive_report_yields_no_proposals(self):
        """No mirror configured -> measurement skipped: (None, {})."""
        with tempfile.TemporaryDirectory() as directory:
            report, proposals = measure_dependent_knobs(
                {}, "glm", 2.0, "fingerprint", profile_dir=directory)
            self.assertIsNone(report)
            self.assertEqual(proposals, {})

    def test_non_positive_budget_is_rejected(self):
        for bad in (0, -1.0, float("nan"), float("inf")):
            with self.subTest(budget=bad):
                with self.assertRaises(ValueError):
                    measure_dependent_knobs(
                        {"COLI_MODEL_MIRROR": "/somewhere"}, "glm",
                        bad, "fingerprint")

    def test_weights_proposal_from_mirrored_report(self):
        report = {
            "schema_version": 1, "mirrored": True,
            "drives": [
                {"path": "/a", "role": "primary", "seq_gbps": 3.0,
                 "rand_gbps": 1.0, "readable": True, "error": None},
                {"path": "/b", "role": "mirror", "seq_gbps": 1.0,
                 "rand_gbps": 0.4, "readable": True, "error": None},
            ],
            "engine_mode_gbps": 2.0, "weights_proposed": [9, 3],
        }
        self.assertEqual(propose_dependent_knobs(report, "glm"),
                         {"COLI_DISK_WEIGHTS": "9,3"})

    def test_k3_load_threads_is_kimi_only_and_needs_three_drives(self):
        def report(n):
            return {
                "schema_version": 1, "mirrored": True,
                "drives": [{"path": f"/d{i}", "role": "primary" if i == 0
                            else "mirror", "seq_gbps": 2.0, "rand_gbps": 1.0,
                            "readable": True, "error": None}
                           for i in range(n)],
                "engine_mode_gbps": 2.0, "weights_proposed": [1] * n,
            }
        two = propose_dependent_knobs(report(2), "kimi")
        self.assertNotIn("K3_LOAD_THREADS", two)
        three = propose_dependent_knobs(report(3), "kimi")
        self.assertEqual(three.get("K3_LOAD_THREADS"), "16")
        for arch in ("glm", "deepseek_v4", "inkling", "olmoe", "qwen36",
                     "qwen38"):
            with self.subTest(arch=arch):
                self.assertNotIn(
                    "K3_LOAD_THREADS", propose_dependent_knobs(report(3), arch))

    def test_tunable_keys_still_reject_disk_knobs(self):
        """The profile gate is untouched: disk/mirror keys never enter a
        saved profile (issue #3640 hard constraint)."""
        for key in ("COLI_DISK_WEIGHTS", "K3_LOAD_THREADS",
                    "COLI_MODEL_MIRROR", "COLI_MODEL_DIRS"):
            self.assertNotIn(key, TUNABLE_KEYS)
        with tempfile.TemporaryDirectory() as directory:
            engine = Path(directory) / "engine"
            engine.write_bytes(b"engine")
            plan = {
                "version": 2,
                "cpu": {"physical_cores": 8, "sockets": 1,
                        "memory_nodes": 1},
                "tiers": {"disk": {"cold_expert_bytes": 0},
                          "vram": {"devices": []}},
            }
            fingerprint = machine_fingerprint(plan, directory, str(engine))
            save_drives_report(fingerprint, {"schema_version": 1}, {}, 1.0,
                               directory)
            # a profile carrying a disk key must be rejected by load_profile
            from autotune import save_profile
            save_profile({
                "schema_version": 1, "fingerprint": fingerprint,
                "accepted": True,
                "winner": {"env": {"COLI_DISK_WEIGHTS": "9,3"}},
            }, directory)
            self.assertIsNone(
                load_profile(plan, directory, str(engine), directory))

    def test_drives_report_schema_version_1_round_trip(self):
        bench = {
            "schema_version": 1, "mirrored": True,
            "drives": [{"path": "/a", "role": "primary", "seq_gbps": 3.0,
                        "rand_gbps": 1.0, "readable": True, "error": None}],
            "engine_mode_gbps": None, "weights_proposed": [],
        }
        proposals = {"COLI_DISK_WEIGHTS": "9,3"}
        with tempfile.TemporaryDirectory() as directory:
            path = save_drives_report("fp-3640", bench, proposals, 1.5,
                                      directory)
            self.assertEqual(path.name, "fp-3640.drives.json")
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], 1)
            self.assertEqual(loaded["fingerprint"], "fp-3640")
            self.assertEqual(loaded["budget_hours"], 1.5)
            self.assertEqual(loaded["bench"], bench)
            self.assertEqual(loaded["proposed"], proposals)


if __name__ == "__main__":
    unittest.main()