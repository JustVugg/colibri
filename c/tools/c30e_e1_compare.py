#!/usr/bin/env python3
"""Bounded matched-prefix backend/state comparison (versioned, parameterized).

Diagnostic only, NOT E1 qualification. Launches one isolated instrumented
binary sequentially across selected arms. One model instance at a time; targeted
termination via each arm's own Popen handle. Admission and stop conditions are
those in docs/experiments/C30E_E1_REPRODUCIBILITY.md and were defined before the
original run. Raw evidence goes to <--evidence-dir>/<--run-id>, outside Git.

A run directory is never reused or overwritten. All inference-affecting
environment variables, including COLI_METAL_IQ2_XXS_BATCH, are set explicitly
and recorded per arm. Metal arms report backend evidence from the engine log;
an arm without confirmed backend execution is classified backend_unverified,
not completed. --no-backend-check is for bounded harness self-tests with a stub
binary and is recorded in the manifest.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

from c30e_e1_dump_oracle import parse_prefill
from c30e_e1_memory import run_monitored

REPO = pathlib.Path(__file__).resolve().parents[2]
STATE_COMPARE = pathlib.Path(__file__).with_name("c30e_e1_state_compare.py")
EVIDENCE = REPO.parent / "c30e-e1-evidence"
DEFAULT_EVIDENCE = EVIDENCE / "probe-20261204" / "comparison"
DEFAULT_BIN = EVIDENCE / "first-divergence" / "qwen36-trace-v16"
DEFAULT_PREFIX = EVIDENCE / "first-divergence" / "prefix36.json"
BIN_SHA = "157916f9d222201b92a4df1db09d63cb3f6207de060828ff900637deca19c95d"
PREFIX_SHA = "6441dd9832a140f78bda0c51f377fdecf2aa405815dcb32b341f9031fa99964d"
DEFAULT_SNAP = ("/Users/creemac/.lmstudio/models/unsloth/"
                "Qwen3.6-35B-A3B-MTP-GGUF/Qwen3.6-35B-A3B-UD-IQ2_XXS.colibri")
ARMS = {
    "cpu-ordinary": ("0", "0", None),
    "metal-ordinary": ("1", "1", None),
    "cpu-reject": ("0", "0", "34"),
    "metal-reject": ("1", "1", "34"),
}
TRACE_KEYS = ("log", "tokens", "layers", "ops", "routes", "state")
ENV_KEYS = ("PPL", "OMP_NUM_THREADS", "Q36_KV", "COLI_LOOKUP", "Q36_MTP",
            "Q36_E1_ACCOUNTING", "Q36_IQ2_VERBOSE", "COLI_PROMPT_CACHE",
            "COLI_METAL_IQ2_XXS", "COLI_METAL_IQ2_ZC_REG",
            "COLI_METAL_IQ2_XXS_BATCH", "C30E_VERIFY_AT", "C30E_VERIFY_ACCEPT",
            "C30E_FORCE_CPU_AT", "C30E_STATE_NUMERIC", "C30E_TRACE_FROM",
             "C30E_STATE_LAYERS", "C30E_STATE_NUMERIC_N", "C30E_PREFILL_CAPTURE",
             "C30E_PREFILL_SELECT", "C30E_MEMORY_PHASES")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sh(*a, timeout=10):
    r = subprocess.run(list(a), capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def free_pct():
    rc, t = sh("memory_pressure", "-Q")
    m = re.search(r"free percentage:\s*(\d+)%", t)
    return int(m.group(1)) if rc == 0 and m else None


def swap_mib():
    rc, t = sh("sysctl", "vm.swapusage")
    m = re.search(r"used\s*=\s*([\d.]+)M", t)
    return float(m.group(1)) if rc == 0 and m else None


def git_head():
    rc, out = sh("git", "-C", str(REPO), "rev-parse", "HEAD")
    return out.strip() if rc == 0 else None


def ollama_has_models(text):
    return any(ln.strip() and not ln.strip().startswith("NAME")
               for ln in text.splitlines())


def experimental_processes(text):
    """Exclude this harness's own command line, which names the binary."""
    me, parent = str(os.getpid()), str(os.getppid())
    out = []
    for ln in text.splitlines():
        parts = ln.split(None, 2)
        if len(parts) < 2 or parts[0] in (me, parent):
            continue
        if "c30e_e1_compare.py" in ln:
            continue
        if "qwen36-trace" in ln or "/qwen36 " in ln:
            out.append(ln)
    return out


def backend_evidence(logtext):
    ev = {"verbose_line": None, "accounting_line": None}
    for ln in logtext.splitlines():
        if "[qwen36 iq2]" in ln:
            ev["verbose_line"] = ln.strip()
        if "[qwen36 c30e-e1-iq2]" in ln:
            ev["accounting_line"] = ln.strip()
    for source, fields in (
        ("verbose_line", ("requested", "backend_initialized", "registration_state",
                          "eligible_matrices", "confirmed_dispatched_completed_host_matrices",
                          "pending_cpu")),
        ("accounting_line", ("operations", "invalid", "registration_intervals",
                             "registration_failed", "registration_bytes")),
    ):
        for field in fields:
            m = re.search(r"(?:^|\s)" + field + r"=(\d+)(?=\s|$)", ev[source] or "")
            ev[field] = int(m.group(1)) if m else None
    m = re.search(r"(?:^|\s)registration_state=(\d+)(?=\s|$)",
                  ev["accounting_line"] or "")
    ev["accounting_registration_state"] = int(m.group(1)) if m else None
    ev["phases"] = {}
    for phase in ("prefill", "decode", "verify"):
        m = re.search(r"(?:^|\s)" + phase +
                      r"=GPU:(\d+)/CPU:(\d+)/DISCARDED_GPU:(\d+)(?=\s|$)",
                      ev["accounting_line"] or "")
        ev["phases"][phase] = (dict(zip(("gpu", "cpu", "discarded_gpu"),
                                         map(int, m.groups()))) if m else None)
    return ev


def expected_coverage(prefix_path, verify):
    """Explicit numeric checkpoint/record coverage for one selected arm.

    Positions are derived from the frozen prefix, so the contract is recorded
    rather than inferred from whatever an arm happened to produce. Ordinary arms
    must have no speculative checkpoints; reject arms must have the settle and
    rollback photographs at the configured verify position and no accept path.
    """
    data = json.loads(pathlib.Path(prefix_path).read_text())
    np, nfull = len(data["prompt_ids"]), len(data["full_ids"])
    if np < 1 or nfull <= np:
        raise ValueError("prefix must contain a prompt and scored tokens")
    forward = [0] + list(range(np, nfull - 1))
    records = [{"layer": layer, "kind": kind, "n": 4}
               for layer in (0, 1) for kind in ("rec", "conv")]
    records += [{"layer": 3, "kind": kind, "n": 4} for kind in ("kvK", "kvV")]
    spec = {
        "checkpoints": [{"event": "forward", "positions": forward,
                         "records": records}],
        "exact_checkpoints": True,
        "forbidden_events": ["before_settle_first_row_kv", "controlled_reject",
                             "controlled_accept"],
    }
    if verify:
        pos = int(verify)
        if pos < np or pos >= nfull - 1:
            raise ValueError("verify position is not fed by teacher forcing")
        spec["checkpoints"].extend([
            {"event": "before_settle_first_row_kv", "positions": [pos],
             "records": records},
            {"event": "controlled_reject", "positions": [pos],
             "records": records},
        ])
        spec["forbidden_events"] = ["controlled_accept"]
    return spec


def verify_backend(ev, metal, verify, batch="1", capture=False):
    phases = ("prefill",) if capture else (
        ("prefill", "decode", "verify") if verify else ("prefill", "decode"))
    checks = {"accounting_valid": ev["invalid"] == 0 and (ev["operations"] or 0) > 0,
              "no_discarded_gpu": all(p["discarded_gpu"] == 0
                                      for p in ev["phases"].values() if p),
              "pending_cpu_clear": ev["pending_cpu"] == 0,
              "registration_reports_agree": (
                  ev["registration_state"] is not None and
                  ev["registration_state"] == ev["accounting_registration_state"]),
              "registration": (ev["registration_state"] == 1 and
                               (ev["registration_intervals"] or 0) > 0 and
                               (ev["registration_bytes"] or 0) > 0 and
                               ev["registration_failed"] == 0) if metal else
                              (ev["requested"] == 0 and ev["registration_state"] == 0 and
                               ev["registration_intervals"] == 0 and
                               ev["registration_bytes"] == 0 and
                               ev["registration_failed"] == 0)}
    if metal:
        checks["metal_initialized"] = ev["requested"] == 1 and ev["backend_initialized"] == 1
    for phase in phases:
        p = ev["phases"][phase]
        if not metal:
            checks[phase] = bool(p and p["cpu"] > 0 and p["gpu"] == 0)
        elif batch == "0" and phase in ("prefill", "verify"):
            checks[phase] = bool(p and p["cpu"] + p["gpu"] > 0)
        else:
            checks[phase] = bool(p and p["gpu"] > 0)
    if not verify:
        checks["no_unexpected_verify"] = ev["phases"]["verify"] is None
    if capture:
        checks["no_unexpected_decode"] = ev["phases"]["decode"] is None
        checks["prefill_exclusive"] = (
            bool(ev["phases"]["prefill"]) and ev["phases"]["prefill"]["cpu" if metal else "gpu"] == 0)
    return checks


def write_result(path, result):
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", type=pathlib.Path, default=DEFAULT_EVIDENCE)
    ap.add_argument("--run-id", default=time.strftime("run-%Y%m%dT%H%M%S"))
    ap.add_argument("--binary", type=pathlib.Path, default=DEFAULT_BIN)
    ap.add_argument("--prefix", type=pathlib.Path, default=DEFAULT_PREFIX)
    ap.add_argument("--snap", default=DEFAULT_SNAP)
    ap.add_argument("--binary-sha", default=BIN_SHA)
    ap.add_argument("--prefix-sha", default=PREFIX_SHA)
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="comma-separated subset of: " + ",".join(ARMS))
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--numeric-trace", action="store_true",
                    help="also set C30E_STATE_NUMERIC per arm (needs gated rebuild)")
    ap.add_argument("--batch", choices=("0", "1"), default="0",
                    help="explicit COLI_METAL_IQ2_XXS_BATCH value (default 0)")
    ap.add_argument("--first-prefill-capture", action="store_true",
                    help="capture position 0, layer 0, row 0 in S=8; stop after prefill")
    ap.add_argument("--memory-interval", type=float, default=0.5, choices=(0.5, 1.0))
    ap.add_argument("--fast-loading-memory", action="store_true",
                    help="use at most 250 ms in loading/registration/prefill")
    ap.add_argument("--no-backend-check", action="store_true",
                    help="stub/harness tests only: do not require backend log evidence")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="check admission without launching an engine")
    mode.add_argument("--execute", action="store_true", help="explicitly authorize engine execution")
    args = ap.parse_args(argv)
    selected = [x.strip() for x in args.arms.split(",")]
    if (not selected or any(name not in ARMS for name in selected)
            or len(set(selected)) != len(selected)):
        ap.error("arms must be a non-duplicated subset of the supported arms")
    if not 1 <= args.timeout <= 120:
        ap.error("timeout must be between 1 and 120 seconds")
    if args.first_prefill_capture and (any(ARMS[a][2] for a in selected) or
                                       args.batch != "1" or args.numeric_trace or args.no_backend_check):
        ap.error("first prefill capture requires ordinary arms and --batch 1 with backend checks")
    try:
        EV = args.evidence_dir / args.run_id
        EV.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(f"EVIDENCE REFUSED (run id already exists): {args.run_id}: {exc}",
              file=sys.stderr)
        return 2
    RESULT = {
        "purpose": "diagnostic matched-prefix comparison; not E1 qualification",
        "status": "not_run", "outcome": "not_run",
        "run_id": args.run_id,
        "binary": str(args.binary), "prefix": str(args.prefix), "snap": args.snap,
        "arms": {}, "stops": [], "terminated_pids": [],
        "args": {k: str(v) for k, v in vars(args).items()},
    }
    manifest = {
        "git_head": git_head(), "env_keys_controlled": list(ENV_KEYS),
        "batch": args.batch, "numeric_trace": args.numeric_trace,
        "backend_check": not args.no_backend_check, "execution_authorized": args.execute,
        "expected_arms": [x.strip() for x in args.arms.split(",")],
        "admission_gate": "free>=40%, swap<=2600MiB, no experimental process",
        "stop_conditions": ["free<20%", "swap>2900MiB", f"runtime>{args.timeout}s"],
    }
    RESULT["manifest"] = manifest
    result_path = EV / "comparison-result.json"
    write_result(result_path, RESULT)
    (EV / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    bsha, psha = sha(args.binary), sha(args.prefix)
    RESULT["provenance"] = {"binary_sha256": bsha, "prefix_sha256": psha,
                            "expected_binary_sha256": args.binary_sha,
                            "expected_prefix_sha256": args.prefix_sha}
    if bsha != args.binary_sha or psha != args.prefix_sha:
        RESULT["outcome"] = "provenance_failed"
        print(f"PROVENANCE FAIL binary={bsha} prefix={psha}", file=sys.stderr)
        write_result(result_path, RESULT)
        return 2
    if args.first_prefill_capture and len(json.loads(args.prefix.read_text())["prompt_ids"]) != 8:
        ap.error("first prefill capture requires an eight-token prompt")
    f0, s0 = free_pct(), swap_mib()
    ps_rc, plist = sh("ps", "-axo", "pid,command")
    stale0 = experimental_processes(plist)
    admitted = (f0 is not None and f0 >= 40 and s0 is not None and s0 <= 2600
                and ps_rc == 0 and not stale0)
    print(f"ADMISSION free={f0}% swap={s0} MiB stale={len(stale0)}", flush=True)
    RESULT["admission"] = {"ok": admitted, "free": f0, "swap": s0,
                           "stale_experimental_processes": stale0, "ps_exit": ps_rc,
                           "gate": manifest["admission_gate"]}
    if not admitted:
        RESULT["outcome"] = "not_admitted"
        print("ADMISSION FAIL - no launch", file=sys.stderr)
        write_result(result_path, RESULT)
        return 2
    if not args.execute:
        RESULT["status"] = RESULT["outcome"] = "check_only"
        write_result(result_path, RESULT)
        print("CHECK ONLY - admission open; no engine launched", flush=True)
        return 0

    for name in selected:
        if name not in ARMS:
            print(f"unknown arm: {name}", file=sys.stderr)
            RESULT["outcome"] = "invalid_arms"
            write_result(result_path, RESULT)
            return 2
        metal, reg, verify = ARMS[name]
        keys = TRACE_KEYS + (("numeric",) if args.numeric_trace else ())
        if args.first_prefill_capture:
            keys = tuple(k for k in keys if k != "ops") + ("prefill-op",)
        paths = {k: EV / f"{name}.{k}" for k in keys}
        env = dict(os.environ)
        for key in ("C30E_VERIFY_AT", "C30E_VERIFY_ACCEPT", "C30E_FORCE_CPU_AT",
                     "C30E_STATE_NUMERIC", "C30E_TRACE_FROM", "C30E_STATE_LAYERS",
                     "C30E_STATE_NUMERIC_N", "C30E_PREFILL_CAPTURE", "C30E_PREFILL_SELECT",
                     "C30E_OP_DUMP"):
            env.pop(key, None)
        env.update({
            "SNAP": args.snap, "PPL": "1", "OMP_NUM_THREADS": "1", "Q36_KV": "f16",
            "COLI_LOOKUP": "0", "Q36_MTP": "0", "Q36_E1_ACCOUNTING": "1",
            "Q36_IQ2_VERBOSE": "1", "COLI_PROMPT_CACHE": "0",
            "COLI_METAL_IQ2_XXS": metal,
            "COLI_METAL_IQ2_ZC_REG": reg,
            "COLI_METAL_IQ2_XXS_BATCH": args.batch,
            "C30E_TOKEN_TRACE": str(paths["tokens"]),
            "C30E_LAYER_TRACE": str(paths["layers"]), "C30E_LAYER_FIRST_ROW": "1",
            "C30E_MEMORY_PHASES": "1",
            "C30E_ROUTER_TRACE": str(paths["routes"]),
            "C30E_STATE_TRACE": str(paths["state"]),
        })
        if args.first_prefill_capture:
            env.update(C30E_PREFILL_CAPTURE=str(paths["prefill-op"]), C30E_PREFILL_SELECT="0,0,0,8")
        else:
            # Historical instrumented binaries only.
            env["C30E_OP_DUMP"] = str(paths["ops"])
        coverage_path = EV / f"{name}.coverage.json"
        if args.numeric_trace:
            env["C30E_STATE_NUMERIC"] = str(paths["numeric"])
            env["C30E_STATE_LAYERS"] = "0,1,3"
            env["C30E_STATE_NUMERIC_N"] = "4"
            coverage_path.write_text(json.dumps(expected_coverage(args.prefix, verify),
                                                indent=2, sort_keys=True) + "\n")
        if verify:
            env["C30E_VERIFY_AT"] = verify
        cmd = [str(args.binary), "16", "4", str(args.prefix)]
        rec = {"cmd": cmd, "env": {k: env.get(k) for k in ENV_KEYS},
                "pid": None, "exit": None, "stop": None,
               "status": "running", "backend_evidence": None, "backend_verified": None}
        paths["memory.jsonl"] = EV / f"{name}.memory.jsonl"
        memory = run_monitored(cmd, env=env, log=paths["log"], observations=paths["memory.jsonl"],
                               arm=name, timeout=args.timeout, interval=args.memory_interval,
                               fast_loading=args.fast_loading_memory, swap_limit=2900)
        stop = memory["stop"]
        rec["pid"] = memory["cleanup"].get("pid")
        if memory["cleanup"].get("signals"):
            RESULT["terminated_pids"].append(rec["pid"])
        logtext = paths["log"].read_text(errors="replace") if paths["log"].exists() else ""
        bev = backend_evidence(logtext)
        checks = verify_backend(bev, metal == "1", bool(verify), args.batch, args.first_prefill_capture)
        if args.first_prefill_capture and not stop and memory["exit"] == 0:
            try:
                capture = parse_prefill(paths["prefill-op"])
                checks["prefill_capture"] = (capture["selection"] == (0, 0, 0, 8) and
                                             all(b["metal"] == (metal == "1")
                                                 for b in capture["batches"].values()))
                checks["memory_phase_coverage"] = memory["engine_phases"] == [
                    "loading", "registration", "registered", "prefill",
                    "prefill_complete", "teardown"]
            except (OSError, ValueError) as exc:
                checks["prefill_capture"] = False
                rec["capture_error"] = str(exc)
        verified = all(checks.values())
        missing_artifacts = [k for k, p in paths.items()
                             if (k != "ops" or bsha == BIN_SHA) and
                             (not p.is_file() or p.stat().st_size == 0)]
        coverage = None
        if args.numeric_trace and not stop and memory["exit"] == 0:
            cp = subprocess.run(
                [sys.executable, str(STATE_COMPARE), "--cpu", str(paths["numeric"]),
                 "--other", str(paths["numeric"]), "--expect-coverage",
                 str(coverage_path), "--out", str(EV / f"{name}.coverage-check.json")],
                capture_output=True, text=True, timeout=30)
            try:
                coverage = json.loads((EV / f"{name}.coverage-check.json").read_text())
            except (OSError, ValueError):
                coverage = {"clean": False, "failures": ["coverage check unreadable"]}
            coverage["self_check_exit"] = cp.returncode
        if stop:
            status = "resource_aborted"
        elif memory["exit"] != 0:
            status = "failed"
        elif verified is False and not args.no_backend_check:
            status = "backend_unverified"
        elif missing_artifacts or (coverage is not None and not coverage.get("clean")):
            status = "incomplete"
        else:
            status = "completed"
        rec.update(exit=memory["exit"], elapsed=round(memory["elapsed_ns"] / 1e9, 2),
                    stop=stop, status=status, backend_evidence=bev, memory=memory,
                   backend_verified=verified, backend_checks=checks,
                   missing_artifacts=missing_artifacts, coverage=coverage,
                    resource_before={k: memory["baseline"].get(k) for k in ("free", "swap")},
                    resource_after={k: memory["after"].get(k) for k in ("free", "swap")},
                   files={k: {"bytes": p.stat().st_size if p.exists() else 0,
                              "sha256": sha(p) if p.exists() and p.stat().st_size else None}
                          for k, p in paths.items()})
        rec["engine_reports"] = [ln for ln in logtext.splitlines()
                                 if "[qwen36 iq2]" in ln or
                                 "[qwen36 c30e-e1-iq2]" in ln]
        RESULT["arms"][name] = rec
        if stop:
            RESULT["stops"].append({"arm": name, "reason": stop})
        write_result(result_path, RESULT)
        print(f"{name}: status={status} exit={rec['exit']} "
              f"backend_verified={verified} stop={rec['stop']} "
              f"free={rec['resource_after']['free']}% "
              f"swap={rec['resource_after']['swap']}MiB", flush=True)
        if stop or (args.first_prefill_capture and status != "completed"):
            break
        f0, s0 = rec["resource_after"]["free"], rec["resource_after"]["swap"]
        if f0 is None or f0 < 40 or s0 is None or s0 > 2600:
            RESULT["stops"].append({"arm": name, "reason": "post-arm admission fail"})
            RESULT["arms"][name]["status"] = "resource_aborted"
            write_result(result_path, RESULT)
            break

    ps_rc, procs = sh("ps", "-axo", "pid,command")
    stale = experimental_processes(procs)
    ollama_rc, ollama = sh("ollama", "ps")
    RESULT["cleanup"] = {"stale_trace_procs": stale, "ollama_ps": ollama.strip(),
                         "terminated_pids": RESULT["terminated_pids"],
                         "ok": ps_rc == 0 and ollama_rc == 0 and not stale
                               and not ollama_has_models(ollama)}
    statuses = [r["status"] for r in RESULT["arms"].values()]
    if "resource_aborted" in statuses:
        RESULT["outcome"] = "resource_aborted"
    elif "failed" in statuses:
        RESULT["outcome"] = "failed"
    elif "backend_unverified" in statuses:
        RESULT["outcome"] = "backend_unverified"
    elif (RESULT["cleanup"]["ok"] and len(statuses) == len(selected)
          and all(s == "completed" for s in statuses)):
        RESULT["outcome"] = "completed"
    else:
        RESULT["outcome"] = "incomplete"
    RESULT["status"] = RESULT["outcome"]
    write_result(result_path, RESULT)
    print(f"COMPARISON {RESULT['outcome'].upper()} (diagnostic)", flush=True)
    return 0 if RESULT["outcome"] == "completed" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"comparison harness failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
