"""Which cores are the performance ones, and the OMP_PLACES that puts a team on them first.

omp_tune.h (the engines) and resource_plan.py (the launcher) read the same /sys and must agree:
the launcher sizes the team from its count and the engines bind it. Both are run here on the
same fake trees: an Intel hybrid (P-cores with SMT numbered first), one with the SoC tile's LP
E-cores (cpu_lowpower), an ARM big.LITTLE board numbering its little cores first (cpu_capacity),
an AMD part with Zen 5c cores (cpuinfo_max_freq only), and CPUs of one kind, one of them with a
favoured core a few percent faster than the others.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

C = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(C))
import resource_plan  # noqa: E402

HARNESS = r'''
#include "omp_tune.h"
int main(void)
{
    char places[4096];
    printf("%d %s\n", coli_performance_cores(), coli_omp_places(places, sizeof places));
    return 0;
}
'''


def tree(root, siblings, pmu=None, capacity=None, max_freq=None):
    """siblings: each CPU's thread_siblings_list; pmu: {"cpu_core": "0-3", ...}"""
    for cpu, sib in enumerate(siblings):
        d = root / f"devices/system/cpu/cpu{cpu}"
        (d / "topology").mkdir(parents=True)
        (d / "topology/thread_siblings_list").write_text(sib + "\n")
        if capacity:
            (d / "cpu_capacity").write_text(f"{capacity[cpu]}\n")
        if max_freq:
            (d / "cpufreq").mkdir()
            (d / "cpufreq/cpuinfo_max_freq").write_text(f"{max_freq[cpu]}\n")
    for name, cpus in (pmu or {}).items():
        (root / f"devices/{name}").mkdir(parents=True)
        (root / f"devices/{name}/cpus").write_text(cpus + "\n")
    return root


def intel(lp=False):
    # 6 P-cores with SMT (CPUs 0-11), 8 E-cores (12-19), and with lp 2 LP E-cores (20-21)
    sib = [f"{2 * (i // 2)}-{2 * (i // 2) + 1}" for i in range(12)] + [str(i) for i in range(12, 22 if lp else 20)]
    pmu = {"cpu_core": "0-11", "cpu_atom": "12-19"}
    if lp:
        pmu["cpu_lowpower"] = "20-21"
    return sib, dict(pmu=pmu)


CASES = {
    # name: (tree, performance cores (None: one kind), places)
    "intel": (intel(), 6, "{0,1},{2,3},{4,5},{6,7},{8,9},{10,11}," + ",".join("{%d}" % i for i in range(12, 20))),
    "intel_lp": (intel(lp=True), 6, "{0,1},{2,3},{4,5},{6,7},{8,9},{10,11}," + ",".join("{%d}" % i for i in range(12, 22))),
    # a Meteor Lake whose cpu_core list also names the LP E-cores: cpu_lowpower takes them out
    "intel_lp_in_core": (([f"{2 * (i // 2)}-{2 * (i // 2) + 1}" for i in range(4)] + ["4", "5"],
                          dict(pmu={"cpu_core": "0-5", "cpu_lowpower": "4-5"})), 2, "{0,1},{2,3},{4},{5}"),
    "arm_little_first": (([str(i) for i in range(8)], dict(capacity=[446] * 4 + [1024] * 4)), 4,
                         "{4},{5},{6},{7},{0},{1},{2},{3}"),
    "amd_zen5c": (([f"{i},{i + 8}" for i in range(8)] + [f"{i - 8},{i}" for i in range(8, 16)],
                   dict(max_freq=[5100000] * 4 + [3300000] * 4 + [5100000] * 4 + [3300000] * 4)), 4,
                  "{0,8},{1,9},{2,10},{3,11},{4,12},{5,13},{6,14},{7,15}"),
    "one_kind": (([str(i) for i in range(8)], dict(capacity=[1024] * 8)), None, "cores"),
    "favoured_core": (([str(i) for i in range(8)], dict(max_freq=[5700000, 5500000] + [5400000] * 6)), None, "cores"),
    "no_pmu": (([str(i) for i in range(4)], {}), None, "cores"),
}


class PythonSide(unittest.TestCase):
    def test_cases(self):
        for name, ((sib, kw), perf, places) in CASES.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                root = tree(Path(d), sib, **kw)
                self.assertEqual(resource_plan._linux_performance_cores(root), perf)
                self.assertEqual(resource_plan.omp_places(root), places)

    def test_no_sys(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(resource_plan._linux_performance_cores(Path(d)))
            self.assertEqual(resource_plan.omp_places(Path(d)), "cores")


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cc"), "a C compiler on Linux")
class EngineSide(unittest.TestCase):
    """The engines' omp_tune.h on the same trees: what resource_plan.py says, byte for byte."""

    def test_cases(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "h.c"
            src.write_text(HARNESS)
            for name, ((sib, kw), perf, places) in CASES.items():
                with self.subTest(name):
                    root = tree(Path(d) / name, sib, **kw)
                    exe = Path(d) / f"h_{name}"
                    subprocess.run(["cc", "-O1", "-w", f'-DCOLI_SYSFS="{root}"', "-I", str(C), str(src), "-o", str(exe)],
                                   check=True, capture_output=True)
                    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.split()
                    self.assertEqual(out, [str(perf or 0), places])


if __name__ == "__main__":
    unittest.main()
