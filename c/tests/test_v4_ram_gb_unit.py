"""deepseek_v4.c reads RAM_GB and --memory-gb as 10^9 bytes, the unit the planner
(resource_plan.RAM_GB = budget_bytes / 1e9), coli --ram and every other engine use (#3372).
"""
import re
import unittest
from pathlib import Path

SRC = (Path(__file__).resolve().parent.parent / "deepseek_v4.c").read_text(encoding="utf-8")


class V4RamGbUnit(unittest.TestCase):
    def test_both_limits_are_decimal_gb(self):
        self.assertIn("(uint64_t)(atof(ram) * 1e9)", SRC)        # SERVE: RAM_GB
        self.assertIn("(uint64_t)(cli.memory_gb * 1e9)", SRC)    # CLI: --memory-gb
        self.assertIsNone(re.search(r"(atof\(ram\)|memory_gi?b)\s*\*\s*1073741824", SRC))

    def test_help_says_gb(self):
        self.assertRegex(SRC, r'"  --memory-gb GB ')


if __name__ == "__main__":
    unittest.main()
