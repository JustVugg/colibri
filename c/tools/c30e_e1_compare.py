#!/usr/bin/env python3
"""Bounded matched-prefix backend/state comparison (versioned, parameterized).

Diagnostic only, NOT E1 qualification. Launches one isolated instrumented
binary sequentially across selected arms. One model instance at a time; targeted
termination via each arm's own Popen handle. Admission and stop conditions are
those in docs/experiments/C30E_E1_REPRODUCIBILITY.md and were defined before the
original run. Raw evidence goes to --evidence-dir, outside version control.

--numeric-trace sets C30E_STATE_NUMERIC per arm; it only has effect with a
binary rebuilt from a source that contains the gated numeric capture.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import threading
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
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
    _, t = sh("memory_pressure", "-Q")
    m = re.search(r"free percentage:\s*(\d+)%", t)
    return int(m.group(1)) if m else None


def swap_mib():
    _, t = sh("sysctl", "vm.swapusage")
    m = re.search(r"used\s*=\s*([\d.]+)M", t)
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-dir", type=pathlib.Path, default=DEFAULT_EVIDENCE)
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
    args = ap.parse_args()
    EV = args.evidence_dir
    EV.mkdir(parents=True, exist_ok=True)
    RESULT = {
        "purpose": "diagnostic matched-prefix comparison; not E1 qualification",
        "binary": str(args.binary), "prefix": str(args.prefix), "snap": args.snap,
        "arms": {}, "stops": [], "args": {k: str(v) for k, v in vars(args).items()},
    }
    (EV / "comparison-result.json").write_text(json.dumps(RESULT, indent=2))

    bsha, psha = sha(args.binary), sha(args.prefix)
    RESULT["provenance"] = {"binary_sha256": bsha, "prefix_sha256": psha,
                            "expected_binary_sha256": args.binary_sha,
                            "expected_prefix_sha256": args.prefix_sha}
    if bsha != args.binary_sha or psha != args.prefix_sha:
        print(f"PROVENANCE FAIL binary={bsha} prefix={psha}", file=sys.stderr)
        return 2
    f0, s0 = free_pct(), swap_mib()
    print(f"ADMISSION free={f0}% swap={s0} MiB", flush=True)
    RESULT["admission"] = {"ok": f0 is not None and f0 >= 40 and s0 is not None and s0 <= 2600,
                           "free": f0, "swap": s0, "gate": "free>=40%, swap<=2600MiB"}
    (EV / "comparison-result.json").write_text(json.dumps(RESULT, indent=2))
    if not RESULT["admission"]["ok"]:
        print("ADMISSION FAIL - no launch", file=sys.stderr)
        return 2

    for name in args.arms.split(","):
        name = name.strip()
        if name not in ARMS:
            print(f"unknown arm: {name}", file=sys.stderr)
            return 2
        metal, reg, verify = ARMS[name]
        keys = TRACE_KEYS + (("numeric",) if args.numeric_trace else ())
        paths = {k: EV / f"{name}.{k}" for k in keys}
        env = dict(os.environ)
        env.update({
            "SNAP": args.snap, "PPL": "1", "OMP_NUM_THREADS": "1", "Q36_KV": "f16",
            "COLI_LOOKUP": "0", "Q36_MTP": "0", "Q36_E1_ACCOUNTING": "1",
            "COLI_PROMPT_CACHE": "0", "COLI_METAL_IQ2_XXS": metal,
            "COLI_METAL_IQ2_ZC_REG": reg,
            "C30E_TOKEN_TRACE": str(paths["tokens"]),
            "C30E_LAYER_TRACE": str(paths["layers"]), "C30E_LAYER_FIRST_ROW": "1",
            "C30E_OP_DUMP": str(paths["ops"]),
            "C30E_ROUTER_TRACE": str(paths["routes"]),
            "C30E_STATE_TRACE": str(paths["state"]),
        })
        if args.numeric_trace:
            env["C30E_STATE_NUMERIC"] = str(paths["numeric"])
        if verify:
            env["C30E_VERIFY_AT"] = verify
        cmd = [str(args.binary), "16", "4", str(args.prefix)]
        rec = {"cmd": cmd, "env": {k: env[k] for k in
               ("PPL", "OMP_NUM_THREADS", "Q36_KV", "COLI_LOOKUP", "Q36_MTP",
                "Q36_E1_ACCOUNTING", "COLI_PROMPT_CACHE", "COLI_METAL_IQ2_XXS",
                "COLI_METAL_IQ2_ZC_REG", "C30E_VERIFY_AT", "C30E_STATE_NUMERIC") if k in env},
               "pid": None, "exit": None, "samples": [], "stop": None}
        logf = open(paths["log"], "wb")
        t0 = time.time()
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        rec["pid"] = proc.pid
        stop = {"reason": None}
        def sampler():
            while proc.poll() is None:
                fr, sw = free_pct(), swap_mib()
                rec["samples"].append({"t": round(time.time() - t0, 1), "free": fr, "swap": sw})
                if fr is not None and fr < 20:
                    stop["reason"] = f"free<20% ({fr}%)"
                    proc.terminate(); break
                if sw is not None and sw > 2900:
                    stop["reason"] = f"swap>2900MiB ({sw})"
                    proc.terminate(); break
                time.sleep(1.0)
        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        try:
            proc.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            stop["reason"] = f"timeout>{args.timeout}s"
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=10)
        th.join(timeout=5)
        logf.close()
        rec.update(exit=proc.returncode, elapsed=round(time.time() - t0, 2),
                   stop=stop["reason"],
                   resource_before={"free": f0, "swap": s0},
                   resource_after={"free": free_pct(), "swap": swap_mib()},
                   files={k: {"bytes": p.stat().st_size if p.exists() else 0,
                              "sha256": sha(p) if p.exists() and p.stat().st_size else None}
                          for k, p in paths.items()})
        logtext = paths["log"].read_text(errors="replace") if paths["log"].exists() else ""
        rec["engine_reports"] = [ln for ln in logtext.splitlines() if
                                 "RSS after load" in ln or "PEAK RSS" in ln or
                                 "iq2]" in ln or "TF-NLL" in ln]
        RESULT["arms"][name] = rec
        (EV / "comparison-result.json").write_text(json.dumps(RESULT, indent=2))
        print(f"{name}: exit={rec['exit']} elapsed={rec['elapsed']}s stop={rec['stop']} "
              f"free={rec['resource_after']['free']}% "
              f"swap={rec['resource_after']['swap']}MiB", flush=True)
        if stop["reason"]:
            RESULT["stops"].append({"arm": name, "reason": stop["reason"]})
            break
        f0, s0 = rec["resource_after"]["free"], rec["resource_after"]["swap"]
        if f0 is None or f0 < 40 or s0 is None or s0 > 2600:
            RESULT["stops"].append({"arm": name, "reason": "post-arm admission fail"})
            break
    _, procs = sh("ps", "-axo", "pid,command")
    stale = [ln for ln in procs.splitlines() if "qwen36-trace" in ln]
    _, ollama = sh("ollama", "ps")
    RESULT["cleanup"] = {"stale_trace_procs": stale, "ollama_ps": ollama.strip()}
    (EV / "comparison-result.json").write_text(json.dumps(RESULT, indent=2))
    print("COMPARISON DONE (diagnostic)", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"comparison harness failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
