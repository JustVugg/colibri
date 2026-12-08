#!/usr/bin/env python3
"""Supervised clean-environment runner for C30e E1 qualification captures.

This runner does not authorize a target launch. ``--mode control`` exercises the
complete procedure with a model-free command; ``--mode target`` additionally
requires an explicit ``--target-authorized`` decision and a fully reviewed spec.

Every launch uses an exact, non-inherited environment, an owned process group,
the existing E1 resource monitor, a fresh private capture path and immediate
storage preflight. No threshold is relaxed between the fixture and target gates.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from c30e_e1_memory import DarwinMemory, run_monitored
from c30e_e1_observation_profile import CPU, FIXED, INFRA, METAL, check as profile_check
from c30e_e1_qual_capture import expected_size, preflight, validate

FIXTURE_GATE = {"admission_free": 40, "admission_swap": 3400,
                "stop_free": 20, "swap_growth": 256, "timeout": 30}
TARGET_GATE = {"admission_free": 40, "admission_swap": 2600,
               "stop_free": 20, "swap_limit": 2900, "timeout": 120}
CAPTURE_KEYS = ("C30E_QUAL_CAPTURE", "C30E_QUAL_END")
STALE_NAMES = ("qwen36", "c30e-e1-supervised", "c30e-iq2-", "brewer", "serve_one_turn")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_digest(path):
    """Bind a file snapshot or a whole snapshot directory deterministically."""
    path = Path(path)
    if path.is_file():
        return sha256(path)
    if not path.is_dir():
        raise OSError(f"snapshot path does not exist: {path}")
    h = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        rel = str(item.relative_to(path))
        if item.is_symlink():
            h.update(f"L {rel} {os.readlink(item)}\n".encode())
        elif item.is_file():
            h.update(f"F {rel} {item.stat().st_size} {sha256(item)}\n".encode())
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, check=True, timeout=10).stdout.strip()


def status():
    out = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=all"],
                         cwd=REPO, capture_output=True, text=True, check=True,
                         timeout=10).stdout
    return {"entries": len(out.splitlines()), "sha256": hashlib.sha256(out.encode()).hexdigest()}


def stale_processes():
    out = subprocess.run(["ps", "-axo", "pid,ppid,etime,command"],
                         capture_output=True, text=True, timeout=10).stdout
    return [ln.strip() for ln in out.splitlines()
            if any(name in ln for name in STALE_NAMES)
            and "ps -axo" not in ln and "c30e_e1_supervised_runner" not in ln]


def host():
    native = DarwinMemory()
    try:
        return native.host()
    finally:
        native.close()


def admission_ok(values, gate, stale):
    """Pure admission decision; negative inputs never relax the gate."""
    if not stale and values.get("free") is not None and values.get("swap") is not None:
        return values["free"] >= gate["admission_free"] and \
            values["swap"] <= gate["admission_swap"]
    return False


def stop_reason(values, baseline, gate):
    """Pure stop decision for a host reading; mirrors the monitor thresholds."""
    if values.get("free") is None or values.get("swap") is None or \
       baseline.get("swap") is None:
        return "missing safety readings"
    if values["free"] < 20:
        return f"free<20% ({values['free']}%)"
    if "swap_growth" in gate and values["swap"] - baseline["swap"] > gate["swap_growth"]:
        return f"swap increase>{gate['swap_growth']}MiB"
    if "swap_limit" in gate and values["swap"] > gate["swap_limit"]:
        return f"absolute swap>{gate['swap_limit']}MiB ({values['swap']})"
    return None


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def outside(path):
    path = Path(path).resolve()
    return path.is_absolute() and not path.is_relative_to(REPO)


def validate_spec(spec, mode):
    """Return (manifest_core, errors). No process or weight is opened."""
    errors = []
    profile = spec.get("profile")
    if not isinstance(profile, dict):
        return None, ["profile object missing"]
    errors.extend(profile_check(profile))
    arm = profile.get("arm")
    if arm not in ("cpu", "metal"):
        errors.append("profile arm must be cpu or metal")
    base = dict(INFRA)
    base.update(FIXED)
    base.update(METAL if arm == "metal" else CPU)
    base["SNAP"] = profile.get("snapshot", "")
    if profile.get("env") != base:
        errors.append("profile environment is not the exact reviewed allowlist")
    if base.get("OMP_NUM_THREADS") != "1" or str(spec.get("threads", "1")) != "1":
        errors.append("thread count must be the reviewed pinned value 1")
    snap = Path(profile.get("snapshot", ""))
    if not outside(snap) or not snap.exists():
        errors.append("snapshot must be an existing absolute path outside the checkout")
    elif snapshot_digest(snap) != profile.get("snapshot_sha256"):
        errors.append("snapshot hash mismatch")
    binary = Path(profile.get("binary", ""))
    if not outside(binary) or not binary.is_file() or \
       sha256(binary) != profile.get("binary_sha256"):
        errors.append("binary identity mismatch")
    capture = spec.get("capture")
    if not isinstance(capture, dict):
        return None, errors + ["capture object missing"]
    cap_path = Path(capture.get("path", ""))
    if not outside(cap_path) or not cap_path.parent.is_dir() or cap_path.exists():
        errors.append("capture path must be fresh, absolute and outside the checkout")
    try:
        count, size = expected_size(capture.get("spec", {}))
    except (KeyError, ValueError, TypeError) as exc:
        errors.append(f"invalid capture shape: {exc}")
        count = size = None
    argv = spec.get("argv")
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        errors.append("argv must be a non-empty string list")
    elif argv[0] != str(binary):
        errors.append("argv[0] must be the hash-bound binary")
    if mode == "target":
        prefix = Path(argv[3]) if len(argv) == 4 else None
        if prefix is None or not outside(prefix) or not prefix.is_file():
            errors.append("target argv must be [binary, cache_layers, expert_bits, prefix]")
        elif spec.get("prefix_sha256") and sha256(prefix) != spec["prefix_sha256"]:
            errors.append("prefix hash mismatch")
        if len(argv) == 4 and (argv[1], argv[2]) != ("16", "4"):
            errors.append("cache/layer and expert bits must be the pre-registered 16 and 4")
    env = dict(base)
    env.update({"C30E_QUAL_CAPTURE": str(cap_path),
                "C30E_QUAL_END": str(capture.get("spec", {}).get("end", ""))})
    core = {"mode": mode, "arm": arm, "profile": profile, "argv": argv,
            "env": env, "env_sha256": hashlib.sha256(
                json.dumps(env, sort_keys=True).encode()).hexdigest(),
            "capture_path": str(cap_path), "shape": capture.get("spec"),
            "expected_records": count, "expected_bytes": size,
            "gate": FIXTURE_GATE if mode == "control" else TARGET_GATE,
            "binary": str(binary), "snapshot": str(snap)}
    return core, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--evidence-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("control", "target"), default="control")
    ap.add_argument("--target-authorized", action="store_true",
                    help="required, separately, for --mode target")
    args = ap.parse_args()
    if args.mode == "target" and not args.target_authorized:
        ap.error("target mode requires an explicit separate --target-authorized decision")
    outdir = args.evidence_dir.resolve()
    if not outside(outdir):
        ap.error("--evidence-dir must be outside the checkout")
    if outdir.exists() and (
            (outdir / "abort.json").exists() or any(
                p.name.startswith("arm-") and not json.loads(p.read_text()).get("valid")
                for p in outdir.glob("arm-*.json"))):
        save(outdir / "refusal.json", {"reason": "previous arm aborted; no further launch",
                                       "engine_started": False})
        print("REFUSED: previous arm aborted in this evidence directory", file=sys.stderr)
        return 2
    try:
        outdir.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        ap.error(f"fresh evidence directory required: {exc}")
    spec = json.loads(args.spec.read_text())
    core, errors = validate_spec(spec, args.mode)
    if errors:
        save(outdir / "spec_refusal.json", {"errors": errors, "engine_started": False})
        print("SPEC REFUSED: " + json.dumps(errors, sort_keys=True), file=sys.stderr)
        return 2
    if (outdir / "abort.json").exists() or any(
            p.name.startswith("arm-") and not json.loads(p.read_text()).get("valid")
            for p in outdir.glob("arm-*.json")):
        save(outdir / "refusal.json", {"reason": "previous arm aborted; no further launch",
                                       "engine_started": False})
        print("REFUSED: previous arm aborted in this evidence directory", file=sys.stderr)
        return 2

    before, stale, st0 = host(), stale_processes(), status()
    gate = core["gate"]
    admitted = admission_ok(before, gate, stale)
    result = {"purpose": "supervised E1 capture arm; control mode is model-free",
              "run_id": spec.get("run_id"), "mode": args.mode, "core": core,
              "platform": {"system": platform.system(), "release": platform.release(),
                           "machine": platform.machine(), "python": sys.version.split()[0]},
              "git": {"head": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
                      "status": st0, "tracked_diff": git("diff", "--name-only")},
              "compiler": {"clang": subprocess.run(["clang", "--version"], capture_output=True,
                           text=True, timeout=10).stdout.splitlines()[0]},
              "provenance": {"runner_sha256": sha256(__file__),
                             "profile_checker_sha256": sha256(HERE / "c30e_e1_observation_profile.py"),
                             "memory_monitor_sha256": sha256(HERE / "c30e_e1_memory.py"),
                             "validator_sha256": sha256(HERE / "c30e_e1_qual_capture.py"),
                             "binary_sha256": sha256(core["binary"]),
                             "snapshot_sha256": snapshot_digest(core["snapshot"])},
              "prelaunch": {"admission": admitted, "free_pct": before["free"],
                            "swap_mib": before["swap"], "stale_processes": stale},
              "command": [str(x) for x in core["argv"]],
              "contract": {"timeout_s": gate["timeout"], "interval_s": 0.5,
                           "admission_swap_mib": gate["admission_swap"],
                           "stop": "free<20%, swap growth>256MiB (control) or absolute>2900MiB "
                                   "(target), missing readings, timeout, captured mismatch"},
              "engine_started": False}
    save(outdir / "manifest.json", result)
    if not admitted:
        save(outdir / "abort.json", {"reason": "admission denied", "engine_started": False})
        print(f"ADMISSION DENIED free={before['free']}% swap={before['swap']}MiB stale={stale}",
              file=sys.stderr)
        return 2
    try:
        pf = preflight(Path(core["capture_path"]), core["shape"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        save(outdir / "abort.json", {"reason": f"storage preflight refused: {exc}",
                                     "engine_started": False})
        print(f"PREFLIGHT REFUSED: {exc}", file=sys.stderr)
        return 2
    result["preflight"] = pf
    save(outdir / "manifest.json", result)

    log, obs = outdir / "arm.log", outdir / "memory.jsonl"
    monitor = run_monitored(core["argv"], env=core["env"], log=log, observations=obs,
                            arm=f"e1-{args.mode}-{core['arm']}", timeout=gate["timeout"],
                            interval=0.5,
                            swap_growth=gate.get("swap_growth"),
                            swap_limit=gate.get("swap_limit"),
                            admission_swap=gate["admission_swap"])
    result["engine_started"] = True
    result["monitor"] = monitor
    result["arm_log"] = log.read_text(errors="replace")

    problems = []
    if monitor["exit"] != 0:
        problems.append(f"exit={monitor['exit']}")
    if monitor["stop"]:
        problems.append(f"stop={monitor['stop']}")
    if monitor["baseline"].get("free") is None or monitor["after"].get("free") is None or \
       monitor["after"].get("swap") is None:
        problems.append("missing safety readings")
    if monitor["elapsed_ns"] / 1e9 > gate["timeout"]:
        problems.append("runtime exceeded gate")
    if not monitor["cleanup"].get("launched") or \
       monitor["cleanup"].get("live_children_after_signals") or \
       monitor["cleanup"].get("signals"):
        problems.append("owned group cleanup not verified")
    cap = Path(core["capture_path"])
    if not cap.is_file():
        problems.append("capture missing")
    else:
        try:
            checked = validate(cap, core["shape"])
            result["capture"] = checked
            if checked["records"] != core["expected_records"] or \
               checked["bytes"] != core["expected_bytes"]:
                problems.append("capture coverage mismatch")
        except (OSError, ValueError, KeyError, TypeError, re.error) as exc:
            problems.append(f"capture invalid: {exc}")
            result["capture_error"] = str(exc)
    compare = spec.get("compare")
    if compare:
        other = Path(compare)
        if not outside(other) or other.resolve() == cap.resolve() or not other.is_file():
            problems.append("compare requires a distinct validated private file")
        else:
            try:
                other_checked = validate(other, core["shape"])
                result["compare"] = other_checked
                if other_checked["file_sha256"] != result.get("capture", {}).get("file_sha256"):
                    problems.append("pinned repeatability mismatch")
            except (OSError, ValueError, KeyError, TypeError, re.error) as exc:
                problems.append(f"compare capture invalid: {exc}")
    after, stale_end, st1 = host(), stale_processes(), status()
    result["resource_after"] = {"free_pct": after["free"], "swap_mib": after["swap"]}
    post_stop = stop_reason(after, monitor["baseline"], gate)
    result["post_arm_stop_check"] = post_stop
    if post_stop:
        problems.append(f"post-arm stop check: {post_stop}")
    result["stale_after"] = stale_end
    result["workspace_after"] = st1
    if st0 != st1:
        problems.append("workspace changed during arm")
    if stale_end:
        problems.append("stale experimental process after arm")
    if sha256(core["binary"]) != result["provenance"]["binary_sha256"] or \
       snapshot_digest(core["snapshot"]) != result["provenance"]["snapshot_sha256"]:
        problems.append("identity changed during arm")
    result["valid"] = not problems
    result["problems"] = problems
    save(outdir / f"arm-{args.mode}-{time.strftime('%Y%m%dT%H%M%S')}.json", result)
    save(outdir / "manifest.json", result)
    if problems:
        save(outdir / "abort.json", {"reason": problems, "engine_started": True,
                                     "partial_evidence_retained": True})
        print("ARM INVALID: " + json.dumps(problems, sort_keys=True), file=sys.stderr)
        return 1
    print("ARM VALID " + json.dumps({"exit": monitor["exit"], "stop": monitor["stop"],
          "capture_sha256": result.get("capture", {}).get("file_sha256"),
          "evidence": str(outdir)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
