#!/usr/bin/env python3
"""Supervised clean-environment runner for C30e E1 qualification captures.

This runner does not authorize a target launch. ``--mode control`` exercises the
complete procedure with a model-free command; ``--mode target`` additionally
requires an explicit ``--target-authorized`` decision and a fully reviewed spec.

Every launch uses an exact, non-inherited environment, an owned process group,
the existing E1 resource monitor, a fresh private capture path and immediate
storage preflight. No threshold is relaxed between the fixture and target gates.

A campaign ledger spans fresh per-arm evidence directories: one active arm owns
the campaign lock, and any failed arm aborts every later arm in that campaign.
Structural capture validity is reported separately from effective execution
qualification; a silent CPU fallback or a device error cannot qualify a Metal
arm.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from c30e_e1_memory import DarwinMemory, run_monitored
from c30e_e1_execution import PINNED_BINARIES, device_error_line, execution_evidence
from c30e_e1_observation_profile import (
    CPU, FIXED, INFRA, METAL, check as profile_check,
)
from c30e_e1_qual_capture import expected_size, preflight, validate
import c30e_e1_resource_policy as resource_policy

FIXTURE_GATE = resource_policy.STRICT_FIXTURE
TARGET_GATE = resource_policy.STRICT_TARGET
STALE_NAMES = ("qwen36", "c30e-e1-supervised", "c30e-iq2-", "brewer", "serve_one_turn")
# Exact interpreter for the already approved Darwin target host. Never select
# it from PATH: the system Python 3.9 lacks os.waitid and cannot contain a
# post-spawn monitor failure safely.
PINNED_PYTHON = Path("/opt/homebrew/Cellar/python@3.14/3.14.8_1/Frameworks/"
                     "Python.framework/Versions/3.14/bin/python3.14")
PINNED_PYTHON_SHA256 = "1860df605473e659fb393abbec47ef75a187b07777c0acf4322b9a1a1f057a08"
PINNED_PYTHON_VERSION = (3, 14, 8)


def target_runtime():
    """Refuse wrong interpreters first; prove Darwin non-reaping wait behavior."""
    actual = Path(sys.executable).resolve(strict=True)
    if (sys.platform != "darwin" or actual != PINNED_PYTHON
            or sys.version_info[:3] != PINNED_PYTHON_VERSION
            or sha256(actual) != PINNED_PYTHON_SHA256):
        raise RuntimeError("target interpreter identity/version mismatch")
    if not callable(getattr(os, "waitid", None)) or any(
        not isinstance(getattr(os, name, None), int)
        for name in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT")
    ):
        raise RuntimeError("Darwin waitid/WNOWAIT unavailable before target launch")
    # Model-free executable child; keep its PID unreaped until the second
    # WNOWAIT observation and verify wait() still owns the same exit.
    probe = subprocess.Popen([str(actual), "-c", "pass"],
                             env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                                  "HOME": "/nonexistent"},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
    try:
        first = os.waitid(os.P_PID, probe.pid, os.WEXITED | os.WNOWAIT)
        second = os.waitid(os.P_PID, probe.pid, os.WEXITED | os.WNOWAIT)
        if (first is None or second is None or first.si_pid != probe.pid
                or second.si_pid != probe.pid or first.si_status != 0
                or second.si_status != 0 or probe.wait(timeout=5) != 0):
            raise RuntimeError("Darwin waitid/WNOWAIT behavioral probe failed")
    finally:
        # On probe exceptions, kill only its still-owned group before reaping.
        # Never use poll() here: it can reap the leader and permit PID reuse.
        if probe.returncode is None:
            try:
                os.killpg(probe.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            probe.wait(timeout=5)
    return {"executable": str(actual), "sha256": PINNED_PYTHON_SHA256,
            "version": ".".join(map(str, PINNED_PYTHON_VERSION)),
            "darwin_waitid_wnowait": "two non-reaping observations and wait verified"}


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


# Fixed classification labels for stale-process proof. The raw command line
# is inspected privately in memory (so interpreter/wrapper-launched
# conflicts are still detected) but never serialized: only pid/ppid/etime
# and one of these fixed labels reach normal evidence.
STALE_CLASSES = {
    "qwen36": "engine",
    "c30e-e1-supervised": "supervised",
    "c30e-iq2-": "iq2_fixture",
    "brewer": "brewer",
    "serve_one_turn": "serve_one_turn",
}


def stale_processes():
    out = subprocess.run(["ps", "-axo", "pid,ppid,etime,comm,command"],
                         capture_output=True, text=True, check=True, timeout=10).stdout
    found = []
    for ln in out.splitlines()[1:]:
        fields = ln.split(None, 4)
        if len(fields) < 5:
            continue
        pid_s, ppid_s, etime, _comm, command = fields
        if "ps -axo" in command or "c30e_e1_supervised_runner" in command:
            continue
        label = next((STALE_CLASSES[name] for name in STALE_NAMES
                      if name in _comm or name in command), None)
        if label is None:
            continue
        try:
            pid, ppid = int(pid_s), int(ppid_s)
        except ValueError:
            continue
        found.append({"pid": pid, "ppid": ppid,
                      "etime": etime if re.fullmatch(r"[\d:-]+", etime) else "unknown",
                      "class": label})
    return found


def host():
    native = DarwinMemory()
    try:
        return native.host()
    finally:
        native.close()


def admission_ok(values, gate, stale, pressure_state=None):
    """Pure admission decision; negative inputs never relax the gate."""
    return resource_policy.admission_pass(values, gate, stale, pressure_state)


def stop_reason(values, baseline, gate, pressure_state=None, warn_since=None, pressure=None):
    """Pure stop decision; uses the same authoritative evaluator as the monitor."""
    pressure = pressure or {}
    verdict = resource_policy.evaluate_execution(
        values, baseline, gate, pressure_state or pressure.get("state") or "unknown",
        warn_since or pressure.get("warn_since_ns"),
        pressure_events=pressure.get("events") or pressure.get("transitions") or [],
        pressure_available=pressure.get("available"),
        critical_seen=bool(pressure.get("critical_seen")))
    return verdict["reason"]


def observer_cleanup_problem(monitor):
    cleanup = monitor.get("observer_cleanup")
    if not isinstance(cleanup, dict) or not all(cleanup.get(k) is True for k in (
            "closed", "cancel_observed", "callback_lifetime_verified", "cleanup_verified")):
        return "observer cancellation or callback lifetime not verified"
    return None


def rank_margin_ok(margin, bound):
    """Sufficient top-two decision rule when B bounds each logit independently."""
    return margin is not None and bound is not None and margin > 2 * bound


def campaign_files(root):
    root = Path(root)
    return root / "campaign.json", root / "active.lock"


def campaign_decision(ledger, identity, run_id, evidence_dir, dependency=None):
    """Only a matching ledger with settled, valid history may advance.

    A spec-declared dependency names run_ids that must already be settled valid
    in this same ledger; it cannot be satisfied by a fresh or foreign campaign.
    """
    if not isinstance(ledger, dict) or any(ledger.get(k) != v for k, v in identity.items()):
        return "campaign identity mismatch"
    if ledger.get("aborted") is True:
        return f"campaign aborted by {ledger.get('failed_arm')}: {ledger.get('abort_reason')}"
    arms = ledger.get("arms")
    if ledger.get("aborted") is not False or not isinstance(arms, list) or any(
        not isinstance(arm, dict) or not valid_id(arm.get("run_id"))
        or not isinstance(arm.get("evidence_dir"), str) for arm in arms
    ):
        return "malformed campaign ledger"
    if any(arm.get("status") != "valid" for arm in arms):
        return "campaign has an unresolved or failed arm"
    if any(not re.fullmatch(r"[0-9a-f]{64}", str(arm.get("verdict_sha256"))) for arm in arms):
        return "campaign has a terminal arm without a valid verdict digest"
    if any(arm["run_id"] == run_id for arm in arms):
        return "run_id already owned by this campaign"
    if any(arm["evidence_dir"] == str(evidence_dir) for arm in arms):
        return "evidence directory already owned by this campaign"
    if dependency is not None:
        required = dependency.get("requires_all") if isinstance(dependency, dict) else None
        if (not isinstance(required, list) or not required or
                any(not valid_id(item) for item in required) or
                len(set(required)) != len(required) or run_id in required):
            return "malformed campaign arm dependency"
        by_id = {arm["run_id"]: arm for arm in arms}
        missing = [item for item in required if item not in by_id]
        if missing:
            return f"campaign dependency not yet settled: {missing}"
        invalid = [item for item in required
                   if by_id[item].get("status") != "valid" or
                   not re.fullmatch(r"[0-9a-f]{64}", str(by_id[item].get("verdict_sha256")))]
        if invalid:
            return f"campaign dependency not qualified: {invalid}"
    return None


def resolve_campaign_policy(ledger, kind, host, pressure, persist):
    """Select once per campaign, then reuse the frozen identity for every arm."""
    frozen = ledger.get("resource_policy")
    if frozen is None:
        gate, decision = resource_policy.select(kind, host, pressure)
        if gate is not None:
            ledger["resource_policy"] = {
                "kind": kind, "gate": gate, "decision": decision,
                "frozen_at": "campaign", "campaign_frozen": True,
                "observation_contract": "native-sysctl-dispatch-conservative-union-v1",
                "policy_source_sha256": sha256(HERE / "c30e_e1_resource_policy.py"),
            }
            persist()
        return gate, decision
    if not isinstance(frozen, dict) or not isinstance(frozen.get("gate"), dict) \
            or not isinstance(frozen.get("decision"), dict):
        return None, {"reason": "malformed frozen campaign policy"}
    if (frozen.get("kind") != kind or frozen.get("observation_contract") !=
            "native-sysctl-dispatch-conservative-union-v1" or
            frozen.get("policy_source_sha256") != sha256(HERE / "c30e_e1_resource_policy.py")):
        return None, {"reason": "frozen campaign supervision contract mismatch"}
    return frozen["gate"], {**frozen["decision"], "campaign_frozen": True,
                            "reused_from": frozen.get("frozen_at")}


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, data):
    """Publish a complete, durable record before allowing the next arm."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(pending, path)
            sync_directory(path.parent)
        finally:
            pending.unlink(missing_ok=True)


class CampaignBusy(Exception):
    pass


@contextmanager
def campaign_lock(path, run_id):
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise CampaignBusy("campaign lock exists (active or interrupted owner)") from exc
    with os.fdopen(fd, "w") as stream:
        json.dump({"pid": os.getpid(), "run_id": run_id}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(path.parent)
    # Any exception deliberately leaves the lock in place for independent
    # reconciliation, even if the ledger write or process cleanup was interrupted.
    yield
    path.unlink()
    sync_directory(path.parent)


def valid_id(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value)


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
    if not outside(cap_path) or not cap_path.parent.is_dir() or os.path.lexists(cap_path):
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
    prefix_info = None
    if mode == "target":
        if profile.get("binary_sha256") != PINNED_BINARIES.get(arm):
            errors.append("target needs the retained accounting-enabled gated binary")
        features = profile.get("build_features")
        if not isinstance(features, dict) or features.get("qpack") is not (arm == "metal"):
            errors.append("target qpack linkage must match the retained binary")
        prefix = Path(argv[3]) if isinstance(argv, list) and len(argv) == 4 \
            and isinstance(argv[3], str) else None
        if prefix is None or not outside(prefix) or not prefix.is_file():
            errors.append("target argv must be [binary, cache_layers, expert_bits, prefix]")
        else:
            raw_prefix = prefix.read_bytes()
            digest = hashlib.sha256(raw_prefix).hexdigest()
            if digest != spec.get("prefix_sha256"):
                errors.append("prefix hash mismatch")
            try:
                ids = json.loads(raw_prefix)
                prompt, full = ids["prompt_ids"], ids["full_ids"]
                end, rows = capture["spec"]["end"], capture["spec"]["rows"]
                if not (0 < len(prompt) <= end < len(full)
                        and full[:len(prompt)] == prompt
                        and rows == (len(prompt) if end == len(prompt) else 1)):
                    errors.append("capture checkpoint unreachable or shape disagrees with teacher forcing")
                prefix_info = {"path": str(prefix), "sha256": digest,
                               "positions": len(full), "prompt_positions": len(prompt)}
            except (ValueError, KeyError, TypeError):
                errors.append("invalid teacher-forced prefix or capture checkpoint")
        if prefix is not None and (argv[1], argv[2]) != ("16", "4"):
            errors.append("cache/layer and expert bits must be the pre-registered 16 and 4")
        if "execution_evidence" in spec:
            errors.append("target cannot supply execution evidence; runner derives it from the owned log")
    env = dict(base)
    env.update({"C30E_QUAL_CAPTURE": str(cap_path),
                 "C30E_QUAL_END": str(capture.get("spec", {}).get("end", ""))})
    if mode == "target":
        env["C30E_MEMORY_PHASES"] = "1"
    core = {"mode": mode, "arm": arm, "profile": profile, "argv": argv,
            "env": env, "env_sha256": hashlib.sha256(
                json.dumps(env, sort_keys=True).encode()).hexdigest(),
            "capture_path": str(cap_path), "shape": capture.get("spec"),
            "expected_records": count, "expected_bytes": size,
            "gate": FIXTURE_GATE if mode == "control" else TARGET_GATE,
            "binary": str(binary), "snapshot": str(snap),
            "prefix": prefix_info,
            "campaign_id": spec.get("campaign_id")}
    return core, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--evidence-dir", type=Path, required=True)
    ap.add_argument("--campaign", type=Path, required=True,
                    help="shared private campaign ledger spanning all fresh per-arm directories")
    ap.add_argument("--mode", choices=("control", "target"), default="control")
    ap.add_argument("--target-authorized", action="store_true",
                    help="required, separately, for --mode target")
    args = ap.parse_args()
    if args.mode == "target" and not args.target_authorized:
        ap.error("target mode requires an explicit separate --target-authorized decision")
    outdir = args.evidence_dir.resolve()
    campaign = args.campaign.resolve()
    if not outside(outdir):
        ap.error("--evidence-dir must be outside the checkout")
    if not outside(campaign):
        ap.error("--campaign must be outside the checkout")
    spec = json.loads(args.spec.read_text())
    run_id, campaign_id = spec.get("run_id"), spec.get("campaign_id")
    if not valid_id(run_id) or not valid_id(campaign_id):
        ap.error("run_id and campaign_id must be explicit safe identifiers")
    if args.mode == "target" and spec.get("campaign_dir") != str(campaign):
        ap.error("--campaign must match the canonical directory bound in the target spec")
    if args.mode == "target":
        try:
            runtime = target_runtime()
        except BaseException as exc:
            print(f"TARGET RUNTIME REFUSED BEFORE ENGINE LAUNCH: {exc!r}", file=sys.stderr)
            return 2
    else:
        runtime = None
    identity = {"campaign_id": campaign_id, "mode": args.mode, "directory": str(campaign)}
    campaign.mkdir(mode=0o700, exist_ok=True)
    if campaign.stat().st_mode & 0o077 or campaign.stat().st_uid != os.getuid():
        ap.error("--campaign must be a private directory owned by the runner user")
    ledger_path, lock_path = campaign_files(campaign)
    try:
        with campaign_lock(lock_path, run_id):
            sync_directory(campaign.parent)
            return run_arm(args, spec, identity, run_id, outdir, campaign, ledger_path,
                           runtime=runtime)
    except CampaignBusy as exc:
        # A contender cannot modify either the ledger or the owner's evidence.
        print(f"CAMPAIGN REFUSED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"CAMPAIGN FAILED CLOSED: {exc!r}; verify ledger and lock before recovery",
              file=sys.stderr)
        return 1


def run_arm(args, spec, identity, run_id, outdir, campaign, ledger_path, runtime=None):
    if os.path.lexists(ledger_path):
        ledger = json.loads(ledger_path.read_text())
    else:
        ledger = {**identity, "aborted": False, "abort_reason": None,
                  "failed_arm": None, "arms": []}
        save(ledger_path, ledger)
    dependency = spec.get("campaign_dependency")
    reason = campaign_decision(ledger, identity, run_id, outdir, dependency)
    if reason:
        print("CAMPAIGN REFUSED: " + reason, file=sys.stderr)
        return 2
    core, errors = validate_spec(spec, args.mode)
    if errors:
        save(campaign / f"refusal-{run_id}.json",
             {"errors": errors, "engine_started": False, "campaign": str(campaign)})
        print("SPEC REFUSED: " + json.dumps(errors, sort_keys=True), file=sys.stderr)
        return 2
    try:
        outdir.mkdir(mode=0o700, parents=True, exist_ok=False)
    except FileExistsError:
        print("REFUSED: fresh evidence directory required", file=sys.stderr)
        return 2
    sync_directory(outdir.parent)
    arm_record = {"run_id": run_id, "evidence_dir": str(outdir),
                  "arm": core["arm"], "status": "started", "problems": [],
                  "campaign_dependency": dependency}
    ledger["arms"].append(arm_record)
    save(ledger_path, ledger)

    def abort_campaign(reason, engine_started=False, partial=False, device_error=False):
        ledger["aborted"] = True
        ledger["abort_reason"] = reason
        ledger["failed_arm"] = run_id
        arm_record["status"] = "device_error" if device_error else "invalid"
        arm_record["problems"] = reason if isinstance(reason, list) else [str(reason)]
        save(outdir / "abort.json", {"reason": reason, "engine_started": engine_started,
                                     "partial_evidence_retained": partial,
                                     "campaign": str(campaign)})
        save(ledger_path, ledger)

    try:
        before, stale, st0 = host(), stale_processes(), status()
        kind = "target" if args.mode == "target" else "fixture"
        with resource_policy.pressure_observation() as observation:
            selected_gate, selection = resolve_campaign_policy(
                ledger, kind, host, observation, lambda: save(ledger_path, ledger))
            selected_pressure = observation.state if observation.available else "unknown"
        admission_cleanup = observation.close()
        gate = selected_gate or core["gate"]
        admitted = selected_gate is not None and admission_ok(before, gate, stale,
                                                              selected_pressure)
        if gate.get("require_pressure_normal") and observer_cleanup_problem(
                {"observer_cleanup": admission_cleanup}):
            admitted = False
        result = {"purpose": "supervised E1 capture arm; control mode is model-free",
                  "run_id": run_id, "campaign": str(campaign),
                  "campaign_id": core["campaign_id"], "mode": args.mode, "core": core,
                   "platform": {"system": platform.system(), "release": platform.release(),
                                "machine": platform.machine(), "python": sys.version.split()[0]},
                   "interpreter": runtime,
                  "git": {"head": git("rev-parse", "HEAD"),
                          "branch": git("branch", "--show-current"),
                          "status": st0, "tracked_diff": git("diff", "--name-only")},
                  "compiler": {"clang": subprocess.run(["clang", "--version"],
                               capture_output=True, text=True, timeout=10).stdout.splitlines()[0]},
                  "provenance": {"runner_sha256": sha256(__file__),
                                  "resource_policy_sha256": sha256(HERE / "c30e_e1_resource_policy.py"),
                                  "execution_parser_sha256": sha256(HERE / "c30e_e1_execution.py"),
                                 "profile_checker_sha256": sha256(HERE / "c30e_e1_observation_profile.py"),
                                 "memory_monitor_sha256": sha256(HERE / "c30e_e1_memory.py"),
                                 "validator_sha256": sha256(HERE / "c30e_e1_qual_capture.py"),
                                 "binary_sha256": sha256(core["binary"]),
                                 "snapshot_sha256": snapshot_digest(core["snapshot"])},
                  "prelaunch": {"admission": admitted, "free_pct": before["free"],
                                "swap_mib": before["swap"], "stale_processes": stale,
                                "policy": selection, "pressure_state": selected_pressure,
                                "observer_cleanup": admission_cleanup},
                  "command": [str(x) for x in core["argv"]],
                  "contract": {"timeout_s": gate["timeout"], "interval_s": 0.5,
                               "admission_swap_mib": gate["admission_swap"],
                               "stop": "free<20%, swap growth>256MiB (control) or absolute>2900MiB "
                                       "(target), missing readings, timeout, captured mismatch"},
                  "engine_started": False,
                  "resource_policy_gate": dict(gate),
                  "structural_capture_valid": False, "effective_execution_qualified": None}
        save(outdir / "manifest.json", result)
        if not admitted:
            abort_campaign("admission denied")
            print(f"ADMISSION DENIED free={before['free']}% swap={before['swap']}MiB stale={stale}",
                  file=sys.stderr)
            return 2
        try:
            pf = preflight(Path(core["capture_path"]), core["shape"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            abort_campaign(f"storage preflight refused: {exc}")
            print(f"PREFLIGHT REFUSED: {exc}", file=sys.stderr)
            return 2
        result["preflight"] = pf
        save(outdir / "manifest.json", result)
        if any(result["provenance"][key] != core["profile"][key]
               for key in ("binary_sha256", "snapshot_sha256")) or (
            core["prefix"] and sha256(core["prefix"]["path"]) != core["prefix"]["sha256"]
        ):
            abort_campaign("identity changed before launch")
            return 2

        log, obs = outdir / "arm.log", outdir / "memory.jsonl"
        immediate_stale = stale_processes()
        if immediate_stale:
            abort_campaign(["process isolation failed immediately before launch", immediate_stale])
            return 2
        monitor = run_monitored(core["argv"], env=core["env"], log=log, observations=obs,
                                arm=f"e1-{args.mode}-{core['arm']}", timeout=gate["timeout"],
                                interval=0.5, swap_growth=gate.get("swap_growth"),
                                swap_limit=gate.get("swap_limit"),
                                admission_swap=gate["admission_swap"],
                                policy=gate,
                                stop_on_log=device_error_line if args.mode == "target" else None)
        result["engine_started"] = monitor["cleanup"]["launched"]
        result["monitor"] = monitor
        result["arm_log"] = log.read_text(errors="replace")

        problems = []
        structural_problems = []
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
        problem = observer_cleanup_problem(monitor)
        if problem:
            problems.append(problem)
        cap = Path(core["capture_path"])
        if not cap.is_file():
            structural_problems.append("capture missing")
        else:
            try:
                checked = validate(cap, core["shape"])
                result["capture"] = checked
                if checked["records"] != core["expected_records"] or \
                   checked["bytes"] != core["expected_bytes"]:
                    structural_problems.append("capture coverage mismatch")
            except (OSError, ValueError, KeyError, TypeError, re.error) as exc:
                structural_problems.append(f"capture invalid: {exc}")
                result["capture_error"] = str(exc)
        compare = spec.get("compare")
        if compare:
            other = Path(compare)
            if not outside(other) or other.resolve() == cap.resolve() or not other.is_file():
                structural_problems.append("compare requires a distinct validated private file")
            else:
                try:
                    other_checked = validate(other, core["shape"])
                    result["compare"] = other_checked
                    if other_checked["file_sha256"] != result.get("capture", {}).get("file_sha256"):
                        structural_problems.append("pinned repeatability mismatch")
                except (OSError, ValueError, KeyError, TypeError, re.error) as exc:
                    structural_problems.append(f"compare capture invalid: {exc}")
        result["structural_capture_valid"] = not structural_problems
        problems.extend(structural_problems)

        device_error = False
        if args.mode == "target":
            exec_path = outdir / "execution.json"
            observed = execution_evidence(log, monitor, core, {
                "run_id": run_id, "campaign_id": core["campaign_id"],
                "binary_sha256": result["provenance"]["binary_sha256"],
                "snapshot_sha256": result["provenance"]["snapshot_sha256"],
                "prefix_sha256": core["prefix"]["sha256"], "env_sha256": core["env_sha256"],
                "capture_sha256": result.get("capture", {}).get("file_sha256"),
                "observations_sha256": sha256(obs),
            })
            save(exec_path, observed)
            result["effective_execution"] = {"path": str(exec_path), "sha256": sha256(exec_path)}
            result["effective_execution_qualified"] = observed["qualified"]
            device_error = bool(observed["device_errors"])
            problems.extend(observed["problems"])
        after, stale_end, st1 = host(), stale_processes(), status()
        result["resource_after"] = {"free_pct": after["free"], "swap_mib": after["swap"]}
        post_stop = stop_reason(after, monitor["baseline"], gate,
                                pressure=monitor.get("pressure", {}))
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
           snapshot_digest(core["snapshot"]) != result["provenance"]["snapshot_sha256"] or (
               core["prefix"] and sha256(core["prefix"]["path"]) != core["prefix"]["sha256"]):
            problems.append("identity changed during arm")
        result["valid"] = not problems and (args.mode == "control" or
                                            result["effective_execution_qualified"] is True)
        result["problems"] = problems
        if result["valid"]:
            for path in (log, obs, cap):
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
            sync_directory(cap.parent)
        verdict_path = outdir / f"arm-{args.mode}-{time.strftime('%Y%m%dT%H%M%S')}.json"
        save(verdict_path, result)
        save(outdir / "manifest.json", result)
        arm_record["verdict_sha256"] = sha256(verdict_path)
        if problems or not result["valid"]:
            abort_campaign(problems or ["effective execution not qualified"],
                           result["engine_started"], True, device_error)
            print("ARM INVALID: " + json.dumps(problems, sort_keys=True), file=sys.stderr)
            return 1
        arm_record["status"] = "valid"
        arm_record["capture_sha256"] = result.get("capture", {}).get("file_sha256")
        save(ledger_path, ledger)
        print("ARM VALID " + json.dumps({"exit": monitor["exit"], "stop": monitor["stop"],
              "capture_sha256": result.get("capture", {}).get("file_sha256"),
              "structural_capture_valid": result["structural_capture_valid"],
              "effective_execution_qualified": result["effective_execution_qualified"],
              "campaign": str(campaign), "evidence": str(outdir)}, sort_keys=True))
        return 0
    except BaseException as exc:
        # The lock stays held even if this diagnostic cannot be saved. The
        # durable started record also blocks a retry if the lock is removed.
        try:
            save(outdir / "interrupted.json", {"error": repr(exc), "run_id": run_id,
                                               "cleanup_verified_by_runner": False})
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
