"""coli tune writes RAM_GB in decimal GB, the unit every RAM_GB reader uses (#3372).

colibri.c, the planner (resource_plan.RAM_GB = budget_bytes / 1e9) and coli --ram all
read RAM_GB as 10^9 bytes; GiB candidates made "cache-75" keep ~68% of the cache.
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from autotune import (  # noqa: E402
    load_profile, machine_fingerprint, resource_candidate_steps, save_profile,
)


def plan(budget, cache, slots=100):
    return {
        "version": 2,
        "cpu": {"physical_cores": 8, "sockets": 1},
        "tiers": {
            "disk": {"cold_expert_bytes": 1},
            "vram": {"devices": []},
            "ram": {"budget_bytes": budget, "expert_cache_bytes": cache,
                    "cache_slots_per_layer": slots},
        },
    }


class AutotuneRamGbUnit(unittest.TestCase):
    def test_candidate_ram_gb_is_the_labelled_budget_in_decimal_gb(self):
        budget, cache = 200_000_000_000, 150_000_000_000
        p = plan(budget, cache)
        for arch, prefix in (("glm", "cache"), ("deepseek_v4", "ram-cache")):
            steps = resource_candidate_steps(p, {}, arch, 100)
            self.assertEqual(len(steps), 2, arch)
            for name, overlay, _ in steps:
                fraction = int(name.rsplit("-", 1)[1]) / 100
                expected = (budget - cache + cache * fraction) / 1e9
                with self.subTest(arch=arch, name=name):
                    self.assertTrue(name.startswith(prefix))
                    # The engine reads atof(RAM_GB) * 1e9 bytes.
                    self.assertAlmostEqual(float(overlay["RAM_GB"]) * 1e9,
                                           expected * 1e9, delta=1e6)
        glm = dict((name, overlay["RAM_GB"])
                   for name, overlay, _ in resource_candidate_steps(p, {}, "glm", 100))
        self.assertEqual(glm, {"cache-75": "162.500", "cache-50": "125.000"})

    def test_profile_admits_a_ram_gb_equal_to_the_plan_budget(self):
        # The admission gate divides by the same unit it writes: a winner at the full
        # 200e9 budget is "200.000", which GiB division (186.265) used to reject.
        with tempfile.TemporaryDirectory() as directory:
            engine = Path(directory) / "engine"
            engine.write_bytes(b"engine")
            p = plan(200_000_000_000, 150_000_000_000)
            fingerprint = machine_fingerprint(p, directory, str(engine))
            save_profile({"schema_version": 1, "fingerprint": fingerprint, "accepted": True,
                          "gain": 0.1, "winner": {"env": {"RAM_GB": "200.000"}, "cap": 100}},
                         directory)
            self.assertIsNotNone(load_profile(p, directory, str(engine), directory))
            p["tiers"]["ram"]["budget_bytes"] = 199_000_000_000
            self.assertIsNone(load_profile(p, directory, str(engine), directory))


if __name__ == "__main__":
    unittest.main()
