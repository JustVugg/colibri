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
import c30e_e1_resource_policy as resource_policy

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
                                               "overhead", "profile"),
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
    if args.fixture == "profile":
        env.update({"PPL": "1", "Q36_KV": "f16", "COLI_LOOKUP": "0", "Q36_MTP": "0",
                    "Q36_EXP_I8": "0", "COLI_METAL_IQ2_FUSE_GU": "0",
                    "COLI_PROMPT_CACHE": "0", "COLI_METAL_RESSET": "0",
                    "COLI_METAL_UNTRACKED": "0", "COLI_METAL_IQ2_XXS": "1",
                    "COLI_METAL_IQ2_ZC_REG": "1", "Q36_GQ_ZC": "1",
                    "COLI_METAL_IQ2_XXS_BATCH": "1"})

    def capture(*cmd):
        return subprocess.check_output(cmd, cwd=REPO, env=env, text=True, timeout=10).strip()

    free, swap = free_pct(), swap_mib()
    processes = capture("ps", "-axo", "pid,comm")
    stale = [line for line in processes.splitlines()
             if Path(line.strip().split(maxsplit=1)[-1]).name.startswith(
                 ("qwen36", "c30e-iq2-terminal", "c30e-iq2-pre-submit",
                  "c30e-iq2-dense-refusal", "c30e-iq2-overhead",
                   "c30e-iq2-profile"))]
    with resource_policy.pressure_observation() as observation:
        gate, selection = resource_policy.select(
            "fixture", lambda: {"free": free_pct(), "swap": swap_mib()}, observation)
        selected_pressure = observation.state
    admitted = gate is not None and not stale
    manifest = {
        "base_git_head": git_head(),
        "admission": {"ok": admitted, "free_pct": free, "swap_mib": swap, "stale": stale,
                      "policy": selection, "pressure_state": selected_pressure},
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
        "profile": "c/tests/test_qwen36_iq2_profile.c",
    }[args.fixture]
    linked = []
    extra_commands = []
    if args.fixture == "profile":
        for source in ("qwen36_qpack.c", "qpack.c"):
            linked.append(out / (source.removesuffix(".c") + ".o"))
            extra_commands.append(["clang", *common, "-DCOLI_METAL", "-DQWEN36_QPACK",
                                   "-MMD", "-MF", str(out / (source + ".d")),
                                   "-c", "c/" + source, "-o", str(linked[-1])])
    commands = [
        ["clang++", "-std=gnu++17", "-fobjc-arc", *common,
         "-MMD", "-MF", str(backend_deps), "-c", "c/backend_metal.mm", "-o", str(obj)],
        *extra_commands,
        ["clang", *common, "-DCOLI_METAL",
         *(["-DQWEN36_QPACK"] if args.fixture == "profile" else []),
         *( ["-DC30E_FIRST_DIVERGENCE"] if args.fixture == "profile" else []),
         "-ffunction-sections", "-fdata-sections",
         "-Xpreprocessor", "-fopenmp", "-I" + str(OMP / "include"),
          "-MMD", "-MF", str(fixture_deps),
           fixture_src, str(obj), *(str(p) for p in linked),
          *(["-Wl,-dead_strip"] if args.fixture != "profile" else []),
          "-L" + str(OMP / "lib"), "-lomp",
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
    deps = [backend_deps, fixture_deps]
    if args.fixture == "profile":
        deps.extend(out / (s + ".d") for s in ("qwen36_qpack.c", "qpack.c"))
    for dep in deps:
        dependencies = dep.read_text().replace("\\\n", " ").split(": ", 1)[1]
        inputs.update(REPO / name for name in shlex.split(dependencies))
    manifest["input_sha256"] = {str(p): digest(p) for p in sorted(inputs)}
    manifest["runtime_libraries"] = capture("otool", "-L", str(exe))
    if args.fixture == "profile":
        symbols = capture("nm", "-g", str(exe))
        (out / "linked-symbols.txt").write_text(symbols + "\n")
        required = {"_coli_qpack_open", "_coli_metal_matmul_affine",
                    "_coli_metal_iq2_xxs_gemv", "_coli_metal_iq2_xxs_multi"}
        manifest["required_link_symbols"] = {
            symbol: any(line.endswith(" " + symbol) for line in symbols.splitlines())
            for symbol in sorted(required)}
    manifest["build_sha256"] = {p.name: digest(p) for p in
                                 (obj, exe, backend_deps, fixture_deps, *linked,
                                  out / "build.log", out / "source.patch",
                                  *((out / "linked-symbols.txt",) if args.fixture == "profile" else ()))}
    if args.fixture == "profile":
        manifest["link_contract"] = {
            "qwen_source_with_QWEN36_QPACK": fixture_src,
            "stock_metal_backend": str(obj),
            "stock_metal_qpack_objects": [str(p) for p in linked],
            "cuda_vulkan_adapter_objects": [],
            "no_model_or_service": True,
            "runtime_exclusions_require_source_and_observation_review": True}
    save()

    log, observations = out / "fixture.log", out / "memory.jsonl"
    manifest["launch"] = [str(exe)]
    manifest["contract"] = {"timeout_s": 30, "interval_s": 0.5,
                            "admission_swap_mib": gate["admission_swap"],
                            "max_swap_growth_mib": gate["swap_growth"],
                            "policy": gate["name"]}
    save()
    memory = run_monitored(manifest["launch"], env=env, log=log, observations=observations,
                            arm=f"iq2-{args.fixture}-fixture", timeout=30,
                            swap_growth=gate["swap_growth"], swap_limit=gate.get("swap_limit"),
                            admission_swap=gate["admission_swap"], policy=gate)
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
    elif args.fixture == "overhead":
        expected_lines = None
        lines = [line for line in log.read_text().splitlines() if line.startswith("OVERHEAD ")]
        if len(lines) != 1 or not re.fullmatch(
                rf"OVERHEAD enabled={args.accounting} op_bytes=\d+ pool_bytes=\d+ "
                r"init_ns=\d+ cpu_ns_per_op=\d+ accept_ns_per_op=\d+ "
                r"tail_ns_per_accept=\d+ invalid=0",
                lines[0] if lines else ""):
            lines = []
    else:
        accounting_header = (REPO / "c/c30e_e1_iq2_accounting.h").read_text()
        max_slices_match = re.search(r"E1_V2_MAX_SLICES\s*=\s*(\d+)", accounting_header)
        if not max_slices_match:
            raise RuntimeError("could not read E1_V2_MAX_SLICES from accounting header")
        max_slices = int(max_slices_match.group(1))
        expected_lines = [
            "PROFILE decode=gemv commands=2 published_consumed=64 down=cpu",
            "[qwen36 c30e-e1-d3] phase=prefill layer=0 expert=0 rows=2 matrices=2 inner=32 commands=1 dispatches=2 submitted_units=128 completed_units=128 published_units=128 consumed_units=128 cpu_fallback_units=0",
            "PROFILE gathered=multi commands=1 dispatches=2 rows=2 submitted=128 completed=128 published=128 consumed=128 cpu_fallback=0",
            "PROFILE uncovered=first_completed_second_pre_submit submitted_delta=32 discarded=32 cpu_recomputed=64",
            "PROFILE ineligible=cpu no_iq2_submission=1",
            "PROFILE abandoned_reuse=invalid stale_consumed=0 distinct_pending=unresolved",
            "PROFILE slices=disjoint+multi cpu_direct=actual_intervals abandoned_overlap=invalid",
            f"PROFILE slice_capacity=128,129,{max_slices} excessive={max_slices+1}_rejected",
            "PROFILE cpu_scratch=interleaved_gate_up early_refusal_stale_consumed=0",
            "PROFILE cpu_kv=roundtrip gpu_kv=refused",
            "PROFILE ownership=drained metadata=zero qpack=linked_not_entered",
        ]
        lines = [line for line in log.read_text().splitlines()
                 if line.startswith(("PROFILE ", "[qwen36 c30e-e1-d3]"))]
    manifest["memory"], manifest["terminal_results"] = memory, lines
    manifest["run_sha256"] = {p.name: digest(p) for p in (log, observations)}
    pending_ok = args.fixture != "terminal" or any(
        "[qwen36 c30e-e1-iq2-v2]" in line and "pending=1" in line and
        "pending_published=2" in line and "pending_consumer_unknown=2" in line
        for line in log.read_text().splitlines())
    link_ok = args.fixture != "profile" or all(manifest["required_link_symbols"].values())
    manifest["valid"] = (memory["exit"] == 0 and memory["stop"] is None and pending_ok and link_ok and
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
