#!/usr/bin/env python3
"""Monitored model-free C30e E1 qualification capture fixture run."""
import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/Users/creemac/colibri/colibri")
BASE = Path("/private/var/folders/fg/jzz5sdhx72j1b9stwwz3jkyh0000gn/T/opencode")
ARM_SCRIPT = BASE / "c30e_qual_evidence_arm.py"
sys.path.insert(0, str(REPO))
from c.tools.c30e_e1_memory import DarwinMemory, run_monitored

SOURCES = {
    "test_py": REPO / "c/tests/test_c30e_e1_qual_capture.py",
    "test_c": REPO / "c/tests/test_c30e_e1_qual_capture.c",
    "writer_header": REPO / "c/c30e_e1_qual_capture.h",
    "validator": REPO / "c/tools/c30e_e1_qual_capture.py",
    "monitor": REPO / "c/tools/c30e_e1_memory.py",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, check=True, timeout=10).stdout.strip()


def host():
    native = DarwinMemory()
    try:
        return native.host()
    finally:
        native.close()


def competing():
    out = subprocess.run(["ps", "-axo", "pid,ppid,etime,command"],
                         capture_output=True, text=True, timeout=10).stdout
    needles = ("qwen36", "c30e_e1_", "brewer", "serve_one_turn", "llama")
    return [ln.strip() for ln in out.splitlines()
            if any(n in ln for n in needles) and "ps -axo" not in ln]


def status():
    out = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"],
                         cwd=REPO, capture_output=True, text=True, check=True,
                         timeout=10).stdout
    return {"entries": len(out.splitlines()), "sha256": hashlib.sha256(out.encode()).hexdigest()}


def main():
    os.chdir(REPO)
    run_id = time.strftime("c30e-e1-qual-%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)
    outdir = BASE / run_id
    outdir.mkdir(exist_ok=False)
    before, stale, st0 = host(), competing(), status()
    admitted = before["free"] >= 40 and before["swap"] <= 3400 and not stale
    manifest = {
        "purpose": "model-free qualification capture fixture and offline validator only",
        "run_id": run_id,
        "git": {"head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
                "upstream": git("rev-parse", "@{upstream}"),
                "fork_remote_ref": git("rev-parse", "fork/feature-IQ2_XXS")},
        "workspace_before": st0,
        "platform": {"system": platform.system(), "release": platform.release(),
                     "machine": platform.machine(), "python": sys.version.split()[0]},
        "source_sha256": {k: sha(v) for k, v in SOURCES.items()},
        "admission": {"ok": admitted, "free_pct": before["free"], "swap_mib": before["swap"],
                      "pressure_level": before.get("pressure_level"),
                      "competing_processes": stale,
                      "gate": "free>=40%, swap<=3400MiB, no competing inference process"},
        "envelope": {"stop": "free<20%, swap growth>256MiB, missing readings, runtime>30s",
                     "timeout_s": 30, "interval_s": 0.5, "admission_swap_mib": 3400},
        "arms": {},
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if not admitted:
        print(f"ADMISSION FAIL free={before['free']}% swap={before['swap']}MiB stale={stale}", file=sys.stderr)
        return 2
    print(f"ADMISSION OK free={before['free']}% swap={before['swap']}MiB", flush=True)

    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
           "HOME": os.environ.get("HOME", "/Users/creemac"), "LANG": "C",
           "TMPDIR": str(outdir)}

    def arm(name, subdir, cmd_builder):
        dest = outdir / subdir
        dest.mkdir(exist_ok=False)
        log, obs = dest / "stdout.log", dest / "memory.jsonl"
        result = run_monitored(cmd_builder(dest), env=env, log=log, observations=obs,
                               arm=name, timeout=30, interval=0.5, swap_growth=256,
                               admission_swap=3400)
        manifest["arms"][name] = {
            "memory": result,
            "stdout": log.read_text(errors="replace"),
            "evidence_dir": str(dest),
        }
        (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(f"ARM {name}: exit={result['exit']} stop={result['stop']} "
              f"elapsed_s={round(result['elapsed_ns'] / 1e9, 2)} "
              f"free={result['baseline'].get('free')}->{result['after'].get('free')} "
              f"swap={result['baseline'].get('swap')}->{result['after'].get('swap')} "
              f"samples={result['samples']} min_free={result['minimum_free']}", flush=True)
        return dest, result

    u_dir, u = arm("unittest", "unittest",
                   lambda d: [sys.executable, "-m", "unittest",
                              "c.tests.test_c30e_e1_qual_capture", "-v"])
    e_dir, e = arm("offline_validator_evidence", "evidence",
                   lambda d: [sys.executable, str(ARM_SCRIPT), str(REPO), str(d)])

    # Independent parsing of the evidence arm's JSON output.
    lines = [ln for ln in (e_dir / "stdout.log").read_text(errors="replace").splitlines()
             if ln.startswith("{")]
    ev = json.loads(lines[-1]) if lines else {}
    manifest["evidence"] = ev

    def ok(result):
        return result["exit"] == 0 and result["stop"] is None and \
            result["baseline"].get("free") is not None and \
            result["after"].get("free") is not None and \
            result["after"].get("swap") is not None

    final, stale_end, st1 = host(), competing(), status()

    checks = {
        "admission_open": admitted,
        "unittest_exit_zero_no_stop": ok(u),
        "unittest_ran_one_test_ok": "Ran 1 test" in manifest["arms"]["unittest"]["stdout"]
        and "\nOK" in manifest["arms"]["unittest"]["stdout"],
        "evidence_arm_exit_zero_no_stop": ok(e),
        "runtime_within_30s": all(r["elapsed_ns"] / 1e9 <= 30 for r in (u, e)),
        "swap_growth_within_256mib": all(
            r["after"].get("swap") is not None and
            r["after"]["swap"] - r["baseline"]["swap"] <= 256 for r in (u, e)),
        "exclusive_creation": ev.get("first_write_rc") == 0 and ev.get("exclusive_rewrite_rc") not in (0, None),
        "second_distinct_write": ev.get("second_write_rc") == 0,
        "storage_preflight": (ev.get("preflight_third", {}).get("json") or {}).get("storage_admissible") is True,
        "canonical_coverage": all(
            (ev.get(k, {}).get("json") or {}).get("complete") is True and
            (ev.get(k, {}).get("json") or {}).get("records") == 18
            for k in ("validate_first", "validate_second")),
        "repeatability_identical_hashes": ev.get("capture_sha256") is not None and
            (ev.get("validate_first", {}).get("json") or {}).get("file_sha256") ==
            (ev.get("validate_second", {}).get("json") or {}).get("file_sha256"),
        "distinct_file_compare_pass": (ev.get("compare_distinct", {}).get("rc") == 0 and
                                       (ev.get("compare_distinct", {}).get("json") or {}).get("byte_identical") is True),
        "same_file_compare_rejected": (ev.get("compare_same", {}).get("rc") != 0 and
                                       "distinct capture" in str((ev.get("compare_same", {}).get("json") or {}).get("error"))),
        "altered_payload_detected": (ev.get("compare_altered", {}).get("rc") != 0 and
                                     "repeatability mismatch" in str((ev.get("compare_altered", {}).get("json") or {}).get("error")) and
                                     ev.get("altered_sha256") != ev.get("capture_sha256")),
        "owned_group_cleanup": all(
            r["cleanup"].get("launched") and not r["cleanup"].get("live_children_after_signals")
            and not r["stop"] for r in (u, e)),
        "workspace_unchanged": st0 == st1,
    }
    manifest["resource_after"] = dict(final)
    manifest["competing_processes_after"] = stale_end
    manifest["workspace_after"] = st1
    manifest["checks"] = checks
    manifest["all_checks_pass"] = all(checks.values())
    manifest["cleanup"] = {
        "owned_processes_terminated": all(
            r["cleanup"].get("launched") and not r["cleanup"].get("live_children_after_signals")
            for r in (u, e)),
        "no_competing_inference_process": not stale_end,
        "evidence_retained_outside_checkout": str(outdir),
        "temporary_fixture_dirs": "auto-removed by tempfile.TemporaryDirectory / left in evidence dir",
    }
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("CHECKS " + json.dumps(checks, sort_keys=True), flush=True)
    print(f"EVIDENCE {outdir}", flush=True)
    return 0 if manifest["all_checks_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
