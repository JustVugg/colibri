#!/usr/bin/env python3
"""Build and run a selected synthetic IQ2 fixture under the E1 monitor."""
import argparse
import json
import re
import shlex
import subprocess
from pathlib import Path

from c30e_e1_memory import run_monitored
from c30e_e1_resource_runner import digest, free_pct, git_head, swap_mib

REPO = Path(__file__).resolve().parents[2]
OMP = Path("/opt/homebrew/opt/libomp").resolve()
EXPECTED = {
    "dense-gemv": (1, 1, 0),
    "second-gemv": (1, 2, 1),
    "later-multi-chunk": (2, 130, 128),
    "standalone-gemm": (1, 0, 0),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory outside the checkout")
    parser.add_argument("--fixture", choices=("terminal", "pre-submit", "dense-refusal",
                                               "overhead"),
                        default="terminal")
    parser.add_argument("--accounting", choices=("0", "1"), default="1",
                        help="overhead fixture only; all other controls require 1")
    args = parser.parse_args()
    if args.fixture != "overhead" and args.accounting != "1":
        parser.error("only overhead may disable V2 accounting")
    out = args.out.resolve()
    if out.is_relative_to(REPO):
        parser.error("--out must be outside the checkout")
    if not (OMP / "include/omp.h").is_file():
        parser.error("Homebrew libomp is required")
    out.mkdir(parents=True, exist_ok=False)
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "OMP_NUM_THREADS": "1",
           "Q36_IQ2_VERBOSE": "1", "Q36_E1_ACCOUNTING": args.accounting}

    def capture(*cmd):
        return subprocess.check_output(cmd, cwd=REPO, env=env, text=True, timeout=10).strip()

    free, swap = free_pct(), swap_mib()
    processes = capture("ps", "-axo", "pid,comm")
    stale = [line for line in processes.splitlines()
             if Path(line.strip().split(maxsplit=1)[-1]).name.startswith(
                 ("qwen36", "c30e-iq2-terminal", "c30e-iq2-pre-submit",
                  "c30e-iq2-dense-refusal", "c30e-iq2-overhead"))]
    admitted = free is not None and swap is not None and free >= 40 and swap <= 3400 and not stale
    manifest = {
        "base_git_head": git_head(),
        "admission": {"ok": admitted, "free_pct": free, "swap_mib": swap, "stale": stale},
        "environment": env,
        "tracked_diff": "source.patch",
        "clang": capture("clang", "--version"),
        "clangxx": capture("clang++", "--version"),
        "sdk": capture("xcrun", "--sdk", "macosx", "--show-sdk-version"),
        "os": capture("sw_vers"),
        "arch": capture("uname", "-m"),
    }
    (out / "source.patch").write_bytes(subprocess.check_output(
        ["git", "diff", "--binary", "HEAD"], cwd=REPO, env=env, timeout=10))
    result = out / "result.json"

    def save():
        result.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    save()
    if not admitted:
        raise SystemExit(f"fixture admission denied: {manifest['admission']}")
    obj, exe = out / "backend.o", out / f"c30e-iq2-{args.fixture}"
    backend_deps, fixture_deps = out / "backend.d", out / "fixture.d"
    common = ["-O1", "-Wno-deprecated-declarations", "-DCOLI_METAL_LIFETIME_TEST"]
    fixture_src = {
        "terminal": "c/tests/test_qwen36_iq2_terminal.c",
        "pre-submit": "c/tests/test_qwen36_iq2_fault_accounting.c",
        "dense-refusal": "c/tests/test_qwen36_iq2_dispatch_fallback.c",
        "overhead": "c/tests/test_qwen36_iq2_overhead.c",
    }[args.fixture]
    commands = [
        ["clang++", "-std=gnu++17", "-fobjc-arc", *common,
         "-MMD", "-MF", str(backend_deps), "-c", "c/backend_metal.mm", "-o", str(obj)],
        ["clang", *common, "-DCOLI_METAL", "-ffunction-sections", "-fdata-sections",
         "-Xpreprocessor", "-fopenmp", "-I" + str(OMP / "include"),
          "-MMD", "-MF", str(fixture_deps),
          fixture_src, str(obj),
         "-Wl,-dead_strip", "-L" + str(OMP / "lib"), "-lomp",
         "-framework", "Metal", "-framework", "Foundation", "-framework", "Accelerate",
         "-lc++", "-o", str(exe)],
    ]
    manifest["commands"] = commands
    save()
    with (out / "build.log").open("x") as log:
        for cmd in commands:
            print(shlex.join(cmd), file=log, flush=True)
            subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=120)
    inputs = {OMP / "lib/libomp.dylib", Path(__file__).resolve(),
              REPO / "c/tools/c30e_e1_memory.py", REPO / "c/tools/c30e_e1_resource_runner.py"}
    for dep in (backend_deps, fixture_deps):
        dependencies = dep.read_text().replace("\\\n", " ").split(": ", 1)[1]
        inputs.update(REPO / name for name in shlex.split(dependencies))
    manifest["input_sha256"] = {str(p): digest(p) for p in sorted(inputs)}
    manifest["runtime_libraries"] = capture("otool", "-L", str(exe))
    manifest["build_sha256"] = {p.name: digest(p) for p in
                                (obj, exe, backend_deps, fixture_deps, out / "build.log", out / "source.patch")}
    save()

    log, observations = out / "fixture.log", out / "memory.jsonl"
    manifest["launch"] = [str(exe)]
    manifest["contract"] = {"timeout_s": 30, "interval_s": 0.5, "admission_swap_mib": 3400,
                            "max_swap_growth_mib": 256}
    save()
    memory = run_monitored(manifest["launch"], env=env, log=log, observations=observations,
                            arm=f"iq2-{args.fixture}-fixture", timeout=30,
                            swap_growth=256, admission_swap=3400)
    if args.fixture == "terminal":
        expected_lines = [
            f"TERMINAL {name} submitted_pending=1 completed=1 device_errors=0 releases={releases} "
            f"simulated=1 cpu={cpu} gpu=0 discarded={discarded}"
            for name, (releases, cpu, discarded) in EXPECTED.items()
        ]
        lines = [line for line in log.read_text().splitlines() if line.startswith("TERMINAL ")]
    elif args.fixture == "pre-submit":
        expected_lines = [
            "second GEMV refusal: CPU-completed=2 discarded-GPU=1 outputs-identical=yes",
            "later chunk refusal: CPU-completed=130 discarded-GPU=128 outputs-identical=yes",
        ]
        lines = [line for line in log.read_text().splitlines() if line in expected_lines]
    elif args.fixture == "dense-refusal":
        expected_lines = [
            "registered IQ2 backend dispatch failure -> CPU fallback drains before free: ok"
        ]
        lines = [line for line in log.read_text().splitlines() if line in expected_lines]
    else:
        expected_lines = None
        lines = [line for line in log.read_text().splitlines() if line.startswith("OVERHEAD ")]
        if len(lines) != 1 or not re.fullmatch(
                rf"OVERHEAD enabled={args.accounting} op_bytes=\d+ pool_bytes=\d+ "
                r"init_ns=\d+ cpu_ns_per_op=\d+ accept_ns_per_op=\d+ "
                r"tail_ns_per_accept=\d+ invalid=0",
                lines[0] if lines else ""):
            lines = []
    manifest["memory"], manifest["terminal_results"] = memory, lines
    manifest["run_sha256"] = {p.name: digest(p) for p in (log, observations)}
    pending_ok = args.fixture != "terminal" or any(
        "[qwen36 c30e-e1-iq2-v2]" in line and "pending=1" in line and
        "pending_published=2" in line and "pending_consumer_unknown=2" in line
        for line in log.read_text().splitlines())
    manifest["valid"] = (memory["exit"] == 0 and memory["stop"] is None and pending_ok and
                         memory["cleanup"].get("children_before_cleanup") == [] and
                         memory["cleanup"].get("live_children_after_signals") == [] and
                          memory["cleanup"].get("signals") == [] and
                          (len(lines)==1 if expected_lines is None else lines == expected_lines) and
                         all(digest(Path(p)) == sha for p, sha in manifest["input_sha256"].items()) and
                         all(digest(out / p) == sha for p, sha in manifest["build_sha256"].items()))
    save()
    print("\n".join(lines))
    print(f"VALID={manifest['valid']} evidence={out}")
    return 0 if manifest["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
